//! Dedicated GPU verification suite and negative control for model-agnostic
//! grouped RMSNorm, gated multi-stream hyper-connections, signed-sqrt
//! broadcast gating, dilated causal depthwise Conv1d + SiLU, scalar-gated
//! residual add, and compressed block-sparse GQA attention
//! (`nn_gated_hc.metal`).

use metal::kv_pool::KvFormat;
use metal::nn::gated_hc::{
    block_sparse_split_meta_bytes, block_sparse_split_partial_bytes,
    encode_bf16_router_shared_gate_f16x, encode_block_indexer_score, encode_block_indexer_topk,
    encode_block_pool_mean, encode_block_sparse_gqa, encode_block_sparse_gqa_split,
    encode_block_sparse_gqa_tensor, encode_block_sparse_gqa_tree_buf_direct,
    encode_dilated_conv1d_silu_add, encode_gated_broadcast_mul,
    encode_gdn_deferred_prep_bf16_batched8, encode_gdn_step_deferred_batched8,
    encode_grouped_rmsnorm, encode_hc_gated_mix, encode_hc_inject_gate, encode_hc_inject_scale_add,
    encode_hc_silu_scale, encode_ngram_hash_splitmix64_u32,
    encode_qsa_multirow_prep_bf16_batched4_f32, encode_row_cache_gather_q4g64_f32,
    encode_scalar_sigmoid_gate_add, encode_tree_verify_prep_gpu, gdn_deferred_slab_bytes,
    required_gated_hc_kernels, BlockIndexerScoreShape, BlockIndexerTopkShape, BlockPoolMeanShape,
    BlockSparseGqaDirectShape, BlockSparseGqaShape, DilatedConvShape, GatedBroadcastMulShape,
    GdnDeferredLaneArg, GroupedRmsNormShape, HcGatedMixShape, NgramHashLaneDesc, NgramHashShape,
    QsaDecodePrepShape, QsaMultirowLaneArg, RowCacheGatherQ4G64Shape, RowCacheScaleDtype,
    StridedUnaryScaleShape, TreeVerifyPrepShape, NGRAM_HASH_SPLITMIX64_U32_KERNEL,
    ROW_CACHE_GATHER_Q4G64_F32_KERNEL, ROW_CACHE_SENTINEL_SLOT,
};
use metal::nn::state_codec::{
    encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
    state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, StateCodecShape,
    STATE_CODEC_KERNELS,
};
use metal::nn::{build_interleaved_mrope_selector, Buffer};

use super::{
    bf16_bits, check_parity, f32_bytes, gpu_err, open_device, prng_f32, u16_bytes, SuiteOutcome,
};

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32_vec(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * 4)
        .map_err(|e| gpu_err("read_f32_vec", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16_rne_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let round = b.wrapping_add(0x7FFF + ((b >> 16) & 1));
    (round >> 16) as u16
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | ((e as u32) << 23) | ((m & 0x03FF) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn read_u16_vec(buf: &Buffer, count: usize) -> Result<Vec<u16>, String> {
    let raw = buf
        .read_range(0, count * 2)
        .map_err(|e| gpu_err("read_u16_vec", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

pub(super) fn verify_gated_hc_block_sparse(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-4;
    const TOL_REL: f32 = 1.0e-4;

    let mut kernels = required_gated_hc_kernels();
    kernels.extend_from_slice(STATE_CODEC_KERNELS);
    let device = open_device(&kernels)?;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut inject = inject_perturbation;

    let mut check = |label: &str, expected: &[f32], got: &mut [f32]| -> Result<(), String> {
        let (a, r) = check_parity(label, expected, got, TOL_ABS, TOL_REL, inject)?;
        inject = false;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
        Ok(())
    };

    // 1. grouped_rmsnorm_f32
    let tokens = 4usize;
    let num_streams = 4usize;
    let hidden_size = 256usize;
    let eps = 1e-6f32;
    let x = prng_f32(tokens * num_streams * hidden_size, 0xA401_0001, 1.2);
    let w: Vec<f32> = prng_f32(num_streams * hidden_size, 0xA401_0002, 0.25)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let mut ref_norm = vec![0.0f32; x.len()];
    for t in 0..tokens {
        for g in 0..num_streams {
            let row = (t * num_streams + g) * hidden_size;
            let sum_sq: f64 = x[row..row + hidden_size]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let inv_rms = 1.0 / (sum_sq / (hidden_size as f64) + f64::from(eps)).sqrt();
            for d in 0..hidden_size {
                ref_norm[row + d] =
                    (f64::from(x[row + d]) * inv_rms * f64::from(w[g * hidden_size + d])) as f32;
            }
        }
    }
    let x_buf = device
        .buffer_from_bytes(&f32_bytes(&x))
        .map_err(|e| gpu_err("x_buf", e))?;
    let w_buf = device
        .buffer_from_bytes(&f32_bytes(&w))
        .map_err(|e| gpu_err("w_buf", e))?;
    let norm_buf = device
        .buffer(x.len() * 4)
        .map_err(|e| gpu_err("norm_buf", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode norm", e))?;
    encode_grouped_rmsnorm(
        &enc,
        GroupedRmsNormShape::new(tokens, num_streams, hidden_size, eps)
            .map_err(|e| gpu_err("GroupedRmsNormShape", e))?,
        &x_buf,
        &w_buf,
        &norm_buf,
    )
    .map_err(|e| gpu_err("grouped_rmsnorm", e))?;
    enc.finish().map_err(|e| gpu_err("finish norm", e))?;
    let mut got_norm = read_f32_vec(&norm_buf, x.len())?;
    check("grouped_rmsnorm_f32", &ref_norm, &mut got_norm)?;

    // 2. hc_silu_scale_f32 + hc_inject_gate_f32
    let rank = 64usize;
    let stride = rank + num_streams;
    let folded = prng_f32(tokens * stride, 0xA402_0001, 1.5);
    let folded_buf = device
        .buffer_from_bytes(&f32_bytes(&folded))
        .map_err(|e| gpu_err("folded_buf", e))?;
    let lo_buf = device
        .buffer(tokens * rank * 4)
        .map_err(|e| gpu_err("lo_buf", e))?;
    let inj_buf = device
        .buffer(tokens * num_streams * 4)
        .map_err(|e| gpu_err("inj_buf", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode hc unary", e))?;
    encode_hc_silu_scale(
        &enc,
        StridedUnaryScaleShape::new(tokens, rank, stride, 0, 1.0 / num_streams as f32)
            .map_err(|e| gpu_err("StridedUnaryScaleShape lo", e))?,
        &folded_buf,
        &lo_buf,
    )
    .map_err(|e| gpu_err("hc_silu_scale", e))?;
    encode_hc_inject_gate(
        &enc,
        StridedUnaryScaleShape::new(tokens, num_streams, stride, rank, 1.0 / num_streams as f32)
            .map_err(|e| gpu_err("StridedUnaryScaleShape inj", e))?,
        &folded_buf,
        &inj_buf,
    )
    .map_err(|e| gpu_err("hc_inject_gate", e))?;
    enc.finish().map_err(|e| gpu_err("finish hc unary", e))?;
    let mut got_lo = read_f32_vec(&lo_buf, tokens * rank)?;
    let mut got_inj = read_f32_vec(&inj_buf, tokens * num_streams)?;
    let mut ref_lo = vec![0.0f32; tokens * rank];
    let mut ref_inj = vec![0.0f32; tokens * num_streams];
    for t in 0..tokens {
        for r in 0..rank {
            ref_lo[t * rank + r] =
                silu_f64(f64::from(folded[t * stride + r]) / num_streams as f64) as f32;
        }
        for s in 0..num_streams {
            ref_inj[t * num_streams + s] = (2.0
                * sigmoid_f64(f64::from(folded[t * stride + rank + s]) / num_streams as f64))
                as f32;
        }
    }
    check("hc_silu_scale_f32", &ref_lo, &mut got_lo)?;
    check("hc_inject_gate_f32", &ref_inj, &mut got_inj)?;

    // 3. hc_gated_mix_f32 + hc_inject_scale_add_f32
    let up_gate = prng_f32(tokens * num_streams * hidden_size, 0xA403_0001, 1.3);
    let branch = prng_f32(tokens * hidden_size, 0xA403_0002, 1.1);
    let up_buf = device
        .buffer_from_bytes(&f32_bytes(&up_gate))
        .map_err(|e| gpu_err("up_buf", e))?;
    let branch_buf = device
        .buffer_from_bytes(&f32_bytes(&branch))
        .map_err(|e| gpu_err("branch_buf", e))?;
    let mixed_buf = device
        .buffer(tokens * hidden_size * 4)
        .map_err(|e| gpu_err("mixed_buf", e))?;
    let hyper_out_buf = device
        .buffer(x.len() * 4)
        .map_err(|e| gpu_err("hyper_out_buf", e))?;
    let hc_shape = HcGatedMixShape::new(tokens, num_streams, hidden_size)
        .map_err(|e| gpu_err("HcGatedMixShape", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode hc mix", e))?;
    encode_hc_gated_mix(&enc, hc_shape, &norm_buf, &up_buf, &mixed_buf)
        .map_err(|e| gpu_err("hc_gated_mix", e))?;
    encode_hc_inject_scale_add(
        &enc,
        hc_shape,
        &x_buf,
        &branch_buf,
        &inj_buf,
        &hyper_out_buf,
    )
    .map_err(|e| gpu_err("hc_inject_scale_add", e))?;
    enc.finish().map_err(|e| gpu_err("finish hc mix", e))?;
    let mut got_mixed = read_f32_vec(&mixed_buf, tokens * hidden_size)?;
    let mut got_hyper = read_f32_vec(&hyper_out_buf, x.len())?;
    let mut ref_mixed = vec![0.0f32; tokens * hidden_size];
    let mut ref_hyper = vec![0.0f32; x.len()];
    for t in 0..tokens {
        for d in 0..hidden_size {
            let mut acc = 0.0f64;
            for s in 0..num_streams {
                let idx = (t * num_streams + s) * hidden_size + d;
                acc += sigmoid_f64(f64::from(up_gate[idx])) * f64::from(ref_norm[idx]);
                ref_hyper[idx] = (f64::from(x[idx])
                    + f64::from(branch[t * hidden_size + d])
                        * f64::from(ref_inj[t * num_streams + s]))
                    as f32;
            }
            ref_mixed[t * hidden_size + d] = (acc / num_streams as f64) as f32;
        }
    }
    check("hc_gated_mix_f32", &ref_mixed, &mut got_mixed)?;
    check("hc_inject_scale_add_f32", &ref_hyper, &mut got_hyper)?;

    // 4. gated_broadcast_mul_f32
    let keys = prng_f32(tokens * num_streams * hidden_size, 0xA404_0001, 1.0);
    let values = prng_f32(tokens * hidden_size, 0xA404_0002, 1.0);
    let keys_buf = device
        .buffer_from_bytes(&f32_bytes(&keys))
        .map_err(|e| gpu_err("keys_buf", e))?;
    let values_buf = device
        .buffer_from_bytes(&f32_bytes(&values))
        .map_err(|e| gpu_err("values_buf", e))?;
    let gated_buf = device
        .buffer(x.len() * 4)
        .map_err(|e| gpu_err("gated_buf", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode gated_broadcast_mul", e))?;
    encode_gated_broadcast_mul(
        &enc,
        GatedBroadcastMulShape::new(tokens, num_streams, hidden_size, 1e-6)
            .map_err(|e| gpu_err("GatedBroadcastMulShape", e))?,
        &keys_buf,
        &norm_buf,
        &values_buf,
        &gated_buf,
    )
    .map_err(|e| gpu_err("gated_broadcast_mul", e))?;
    enc.finish()
        .map_err(|e| gpu_err("finish gated_broadcast_mul", e))?;
    let mut got_gated = read_f32_vec(&gated_buf, x.len())?;
    let mut ref_gated = vec![0.0f32; x.len()];
    for t in 0..tokens {
        for s in 0..num_streams {
            let row = (t * num_streams + s) * hidden_size;
            let dot: f64 = keys[row..row + hidden_size]
                .iter()
                .zip(&ref_norm[row..row + hidden_size])
                .map(|(&k, &q)| f64::from(k) * f64::from(q))
                .sum::<f64>()
                / (hidden_size as f64).sqrt();
            let sgn = if dot > 0.0 {
                1.0
            } else if dot < 0.0 {
                -1.0
            } else {
                0.0
            };
            let g = sigmoid_f64(sgn * dot.abs().max(1e-6).sqrt());
            for d in 0..hidden_size {
                ref_gated[row + d] = (g * f64::from(values[t * hidden_size + d])) as f32;
            }
        }
    }
    check("gated_broadcast_mul_f32", &ref_gated, &mut got_gated)?;

    // 5. dilated_conv1d_silu_add_f32 across two sequential chunks (K=4, dilation=3)
    let channels = 128usize;
    let kernel_size = 4usize;
    let dilation = 3usize;
    let state_len = (kernel_size - 1) * dilation;
    let total_toks = 13usize;
    let split = 6usize;
    let conv_x = prng_f32(total_toks * channels, 0xA405_0001, 1.0);
    let conv_w = prng_f32(channels * kernel_size, 0xA405_0002, 0.5);
    let res_a = prng_f32(total_toks * channels, 0xA405_0003, 1.0);
    let res_b = prng_f32(total_toks * channels, 0xA405_0004, 1.0);
    let mut ref_conv = vec![0.0f32; total_toks * channels];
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
            ref_conv[t * channels + c] = (f64::from(res_a[t * channels + c])
                + f64::from(res_b[t * channels + c])
                + silu_f64(acc)) as f32;
        }
    }
    let cw_buf = device
        .buffer_from_bytes(&f32_bytes(&conv_w))
        .map_err(|e| gpu_err("cw_buf", e))?;
    let state_buf = device
        .buffer_from_bytes(&vec![0u8; state_len * channels * 4])
        .map_err(|e| gpu_err("state_buf", e))?;
    let x1 = device
        .buffer_from_bytes(&f32_bytes(&conv_x[..split * channels]))
        .map_err(|e| gpu_err("x1", e))?;
    let ra1 = device
        .buffer_from_bytes(&f32_bytes(&res_a[..split * channels]))
        .map_err(|e| gpu_err("ra1", e))?;
    let rb1 = device
        .buffer_from_bytes(&f32_bytes(&res_b[..split * channels]))
        .map_err(|e| gpu_err("rb1", e))?;
    let o1 = device
        .buffer(split * channels * 4)
        .map_err(|e| gpu_err("o1", e))?;
    let x2 = device
        .buffer_from_bytes(&f32_bytes(&conv_x[split * channels..]))
        .map_err(|e| gpu_err("x2", e))?;
    let ra2 = device
        .buffer_from_bytes(&f32_bytes(&res_a[split * channels..]))
        .map_err(|e| gpu_err("ra2", e))?;
    let rb2 = device
        .buffer_from_bytes(&f32_bytes(&res_b[split * channels..]))
        .map_err(|e| gpu_err("rb2", e))?;
    let o2 = device
        .buffer((total_toks - split) * channels * 4)
        .map_err(|e| gpu_err("o2", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode conv", e))?;
    encode_dilated_conv1d_silu_add(
        &enc,
        DilatedConvShape::new(split, channels, kernel_size, dilation)
            .map_err(|e| gpu_err("DilatedConvShape 1", e))?,
        &x1,
        &cw_buf,
        &state_buf,
        &ra1,
        &rb1,
        &o1,
    )
    .map_err(|e| gpu_err("dilated_conv 1", e))?;
    encode_dilated_conv1d_silu_add(
        &enc,
        DilatedConvShape::new(total_toks - split, channels, kernel_size, dilation)
            .map_err(|e| gpu_err("DilatedConvShape 2", e))?,
        &x2,
        &cw_buf,
        &state_buf,
        &ra2,
        &rb2,
        &o2,
    )
    .map_err(|e| gpu_err("dilated_conv 2", e))?;
    enc.finish().map_err(|e| gpu_err("finish conv", e))?;
    let mut got_conv = read_f32_vec(&o1, split * channels)?;
    got_conv.extend_from_slice(&read_f32_vec(&o2, (total_toks - split) * channels)?);
    check("dilated_conv1d_silu_add_f32", &ref_conv, &mut got_conv)?;

    // 6. scalar_sigmoid_gate_add_f32
    let mut ref_dst = prng_f32(tokens * hidden_size, 0xA406_0001, 1.0);
    let src_vec = prng_f32(tokens * hidden_size, 0xA406_0002, 1.0);
    let gate_vec = prng_f32(tokens, 0xA406_0003, 1.5);
    let dst_buf = device
        .buffer_from_bytes(&f32_bytes(&ref_dst))
        .map_err(|e| gpu_err("dst_buf", e))?;
    let src_buf = device
        .buffer_from_bytes(&f32_bytes(&src_vec))
        .map_err(|e| gpu_err("src_buf", e))?;
    let gate_buf = device
        .buffer_from_bytes(&f32_bytes(&gate_vec))
        .map_err(|e| gpu_err("gate_buf", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode scalar gate", e))?;
    encode_scalar_sigmoid_gate_add(&enc, tokens, hidden_size, &dst_buf, &src_buf, &gate_buf)
        .map_err(|e| gpu_err("scalar_sigmoid_gate_add", e))?;
    enc.finish().map_err(|e| gpu_err("finish scalar gate", e))?;
    for t in 0..tokens {
        let g = sigmoid_f64(f64::from(gate_vec[t]));
        for d in 0..hidden_size {
            ref_dst[t * hidden_size + d] = (f64::from(ref_dst[t * hidden_size + d])
                + f64::from(src_vec[t * hidden_size + d]) * g)
                as f32;
        }
    }
    let mut got_dst = read_f32_vec(&dst_buf, ref_dst.len())?;
    check("scalar_sigmoid_gate_add_f32", &ref_dst, &mut got_dst)?;

    // 7. block_pool_mean_f32 + block_indexer_score_f32 + block_sparse_gqa_f32
    let cache_len = 27usize;
    let block_size = 4usize;
    let num_blocks = cache_len / block_size;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let q_tokens = 3usize;
    let query_offset = 24usize;
    let raw_k = prng_f32(cache_len * idx_dim, 0xA407_0001, 1.0);
    let q_idx = prng_f32(q_tokens * idx_heads * idx_dim, 0xA407_0002, 1.0);
    let raw_k_buf = device
        .buffer_from_bytes(&f32_bytes(&raw_k))
        .map_err(|e| gpu_err("raw_k_buf", e))?;
    let pooled_k_buf = device
        .buffer(num_blocks * idx_dim * 4)
        .map_err(|e| gpu_err("pooled_k_buf", e))?;
    let q_idx_buf = device
        .buffer_from_bytes(&f32_bytes(&q_idx))
        .map_err(|e| gpu_err("q_idx_buf", e))?;
    let scores_buf = device
        .buffer(q_tokens * num_blocks * 4)
        .map_err(|e| gpu_err("scores_buf", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode indexer", e))?;
    encode_block_pool_mean(
        &enc,
        BlockPoolMeanShape::new(num_blocks, block_size, idx_dim, 0, 0)
            .map_err(|e| gpu_err("BlockPoolMeanShape", e))?,
        &raw_k_buf,
        &pooled_k_buf,
    )
    .map_err(|e| gpu_err("block_pool_mean", e))?;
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
        .map_err(|e| gpu_err("BlockIndexerScoreShape", e))?,
        &q_idx_buf,
        &pooled_k_buf,
        &scores_buf,
    )
    .map_err(|e| gpu_err("block_indexer_score", e))?;
    enc.finish().map_err(|e| gpu_err("finish indexer", e))?;
    let mut got_pooled = read_f32_vec(&pooled_k_buf, num_blocks * idx_dim)?;
    let mut got_scores = read_f32_vec(&scores_buf, q_tokens * num_blocks)?;

    let mut ref_pooled = vec![0.0f32; num_blocks * idx_dim];
    for b in 0..num_blocks {
        for d in 0..idx_dim {
            let sum: f64 = (0..block_size)
                .map(|j| f64::from(raw_k[(b * block_size + j) * idx_dim + d]))
                .sum();
            ref_pooled[b * idx_dim + d] = (sum / block_size as f64) as f32;
        }
    }
    check("block_pool_mean_f32", &ref_pooled, &mut got_pooled)?;

    let mut ref_scores = vec![0.0f32; q_tokens * num_blocks];
    for t in 0..q_tokens {
        let complete = (query_offset + t + 1) / block_size;
        for b in 0..num_blocks {
            if b >= complete {
                if !got_scores[t * num_blocks + b].is_infinite()
                    || got_scores[t * num_blocks + b].is_sign_positive()
                {
                    return Err(format!(
                        "block_indexer_score_f32 masked slot ({t}, {b}) expected -inf, got {}",
                        got_scores[t * num_blocks + b]
                    ));
                }
                got_scores[t * num_blocks + b] = 0.0;
                continue;
            }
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
    check("block_indexer_score_f32", &ref_scores, &mut got_scores)?;

    let num_q_heads = 16usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let topk_blocks = 3usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let q = prng_f32(q_tokens * num_q_heads * head_dim, 0xA408_0001, 0.8);
    let k_cache = prng_f32(cache_len * num_kv_heads * head_dim, 0xA408_0002, 0.8);
    let v_cache = prng_f32(cache_len * num_kv_heads * head_dim, 0xA408_0003, 0.8);
    let block_indices: Vec<i32> = vec![0, 2, -1, 1, 3, 5, 0, 2, 5];
    let query_ends: Vec<i32> = vec![25, 26, 27];
    let q_buf = device
        .buffer_from_bytes(&f32_bytes(&q))
        .map_err(|e| gpu_err("q_buf", e))?;
    let k_buf = device
        .buffer_from_bytes(&f32_bytes(&k_cache))
        .map_err(|e| gpu_err("k_buf", e))?;
    let v_buf = device
        .buffer_from_bytes(&f32_bytes(&v_cache))
        .map_err(|e| gpu_err("v_buf", e))?;
    let blk_buf = device
        .buffer_from_bytes(&i32_bytes(&block_indices))
        .map_err(|e| gpu_err("blk_buf", e))?;
    let qe_buf = device
        .buffer_from_bytes(&i32_bytes(&query_ends))
        .map_err(|e| gpu_err("qe_buf", e))?;
    let out_buf = device
        .buffer(q.len() * 4)
        .map_err(|e| gpu_err("out_buf", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode block_sparse_gqa", e))?;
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
        .map_err(|e| gpu_err("BlockSparseGqaShape", e))?,
        &q_buf,
        &k_buf,
        &v_buf,
        &blk_buf,
        &qe_buf,
        &out_buf,
    )
    .map_err(|e| gpu_err("block_sparse_gqa", e))?;
    enc.finish()
        .map_err(|e| gpu_err("finish block_sparse_gqa", e))?;
    let mut got_attn = read_f32_vec(&out_buf, q.len())?;

    let mut ref_attn = vec![0.0f32; q.len()];
    let gqa_factor = num_q_heads / num_kv_heads;
    for t in 0..q_tokens {
        let qe = query_ends[t] as usize;
        let tail_start = (qe / block_size) * block_size;
        let mut active = Vec::new();
        for slot in 0..topk_blocks {
            let blk = block_indices[t * topk_blocks + slot];
            if blk >= 0 {
                for off in 0..block_size {
                    let pos = (blk as usize) * block_size + off;
                    if pos < qe && pos < cache_len {
                        active.push(pos);
                    }
                }
            }
        }
        for pos in tail_start..qe.min(cache_len) {
            active.push(pos);
        }
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_factor;
            let q_base = (t * num_q_heads + qh) * head_dim;
            let mut logits = Vec::with_capacity(active.len());
            let mut max_l = f64::NEG_INFINITY;
            for &pos in &active {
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
                for (&pos, &w) in active.iter().zip(&exps) {
                    let v_base = (pos * num_kv_heads + kvh) * head_dim;
                    acc += (w / sum_exp) * f64::from(v_cache[v_base + d]);
                }
                ref_attn[q_base + d] = acc as f32;
            }
        }
    }
    check("block_sparse_gqa_f32", &ref_attn, &mut got_attn)?;

    // 8. Zero-sync GPU top-K causal block selector (`block_indexer_topk_i32`).
    {
        let topk_tokens = 3usize;
        let topk_blocks_sel = 4usize;
        let topk_num_blocks = 12usize;
        let topk_offset = 24usize;
        // Include exact ties and negative scores so ascending tie-break & causal masking are tested.
        let mut topk_scores = vec![0.0f32; topk_tokens * topk_num_blocks];
        for t in 0..topk_tokens {
            for b in 0..topk_num_blocks {
                topk_scores[t * topk_num_blocks + b] = match (t, b) {
                    (0, 1 | 3) => 2.5f32,
                    (1, 2 | 4) => -0.0f32,
                    _ => ((b * 7 + t * 3) % 11) as f32 * 0.25 - 1.0,
                };
            }
        }
        let sc_buf = device
            .buffer_from_bytes(&f32_bytes(&topk_scores))
            .map_err(|e| gpu_err("topk sc_buf", e))?;
        let sel_blk_buf = device
            .buffer(topk_tokens * topk_blocks_sel * 4)
            .map_err(|e| gpu_err("topk sel_blk_buf", e))?;
        let sel_qe_buf = device
            .buffer(topk_tokens * 4)
            .map_err(|e| gpu_err("topk sel_qe_buf", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode block_indexer_topk", e))?;
        encode_block_indexer_topk(
            &enc,
            BlockIndexerTopkShape::new(
                topk_tokens,
                topk_num_blocks,
                topk_blocks_sel,
                block_size,
                topk_offset,
                false,
            )
            .map_err(|e| gpu_err("BlockIndexerTopkShape", e))?,
            &sc_buf,
            &sel_blk_buf,
            &sel_qe_buf,
        )
        .map_err(|e| gpu_err("block_indexer_topk", e))?;
        enc.finish()
            .map_err(|e| gpu_err("finish block_indexer_topk", e))?;

        let got_blk_bytes = sel_blk_buf
            .read_range(0, topk_tokens * topk_blocks_sel * 4)
            .map_err(|e| gpu_err("read topk blk", e))?;
        let mut got_blk_f32: Vec<f32> = got_blk_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32)
            .collect();
        let mut ref_blk_f32 = Vec::with_capacity(topk_tokens * topk_blocks_sel);
        for t in 0..topk_tokens {
            let complete = (topk_offset + t + 1) / block_size;
            let avail = complete.min(topk_num_blocks);
            let mut ranked: Vec<(usize, f32)> = (0..avail)
                .map(|b| (b, topk_scores[t * topk_num_blocks + b]))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut chosen: Vec<usize> = ranked
                .into_iter()
                .take(topk_blocks_sel)
                .map(|(b, _)| b)
                .collect();
            chosen.sort_unstable();
            for s in 0..topk_blocks_sel {
                ref_blk_f32.push(chosen.get(s).map_or(-1.0f32, |&b| b as f32));
            }
        }
        check("block_indexer_topk_i32", &ref_blk_f32, &mut got_blk_f32)?;
    }

    // 9. Direct-KV (`Fp32`, `Bf16`, `Int8`) Split-KV SIMD + Apple10 Metal 4 TensorOps
    //    block-sparse GQA (`block_sparse_gqa_split_*`, `block_sparse_gqa_split_combine`,
    //    `block_sparse_gqa_tensor_hd{128,256}_{bf16,int8}`).
    {
        let kv_dim = num_kv_heads * head_dim;
        let bf16_rb = kv_dim * 2;
        let i8_rb = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
        let i8_sc = state_codec_i8_b32_scales_offset(kv_dim);
        let k_bf16 = device
            .buffer(cache_len * bf16_rb)
            .map_err(|e| gpu_err("k_bf16", e))?;
        let v_bf16 = device
            .buffer(cache_len * bf16_rb)
            .map_err(|e| gpu_err("v_bf16", e))?;
        let k_i8 = device
            .buffer(cache_len * i8_rb)
            .map_err(|e| gpu_err("k_i8", e))?;
        let v_i8 = device
            .buffer(cache_len * i8_rb)
            .map_err(|e| gpu_err("v_i8", e))?;
        {
            let enc = device.encode().map_err(|e| gpu_err("encode kv_codec", e))?;
            let bf16_sh = StateCodecShape::packed_bf16(cache_len, kv_dim)
                .map_err(|e| gpu_err("bf16_sh", e))?;
            encode_state_codec_f32_to_bf16(&enc, bf16_sh, &k_buf, 0, &k_bf16, 0)
                .map_err(|e| gpu_err("enc k_bf16", e))?;
            encode_state_codec_f32_to_bf16(&enc, bf16_sh, &v_buf, 0, &v_bf16, 0)
                .map_err(|e| gpu_err("enc v_bf16", e))?;
            let i8_sh = StateCodecShape {
                layers: cache_len,
                elements_per_layer: kv_dim,
                state_layer_bytes: kv_dim * 4,
                encoded_layer_bytes: i8_rb,
            };
            encode_state_codec_quantize_i8_b32(&enc, i8_sh, &k_buf, 0, &k_i8, 0)
                .map_err(|e| gpu_err("enc k_i8", e))?;
            encode_state_codec_quantize_i8_b32(&enc, i8_sh, &v_buf, 0, &v_i8, 0)
                .map_err(|e| gpu_err("enc v_i8", e))?;
            enc.finish().map_err(|e| gpu_err("finish kv_codec", e))?;
        }

        let max_slots = 4 * q_tokens * num_q_heads;
        let partial_buf = device
            .buffer(block_sparse_split_partial_bytes(max_slots, head_dim))
            .map_err(|e| gpu_err("partial_buf", e))?;
        let meta_buf = device
            .buffer(block_sparse_split_meta_bytes(max_slots))
            .map_err(|e| gpu_err("meta_buf", e))?;

        for &(label, fmt, rb, sc_off, kb, vb, tol_abs, tol_rel) in &[
            (
                "block_sparse_gqa_split_fp32",
                KvFormat::Fp32,
                kv_dim * 4,
                0usize,
                &k_buf,
                &v_buf,
                TOL_ABS,
                TOL_REL,
            ),
            (
                "block_sparse_gqa_split_bf16",
                KvFormat::Bf16,
                bf16_rb,
                0usize,
                &k_bf16,
                &v_bf16,
                3.0e-3f32,
                3.0e-3f32,
            ),
            (
                "block_sparse_gqa_split_int8",
                KvFormat::Int8,
                i8_rb,
                i8_sc,
                &k_i8,
                &v_i8,
                6.0e-3f32,
                6.0e-3f32,
            ),
        ] {
            let direct_shape = BlockSparseGqaDirectShape::new(
                q_tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                topk_blocks,
                block_size,
                cache_len,
                fmt,
                rb,
                sc_off,
                scale,
            )
            .map_err(|e| gpu_err("BlockSparseGqaDirectShape", e))?;

            for splits in [1usize, 2usize] {
                let bps = topk_blocks.div_ceil(splits).max(1);
                let enc = device.encode().map_err(|e| gpu_err(label, e))?;
                encode_block_sparse_gqa_split(
                    &enc,
                    direct_shape,
                    &q_buf,
                    kb,
                    vb,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    splits,
                    bps,
                )
                .map_err(|e| gpu_err(label, e))?;
                enc.finish().map_err(|e| gpu_err(label, e))?;
                let mut got = read_f32_vec(&out_buf, q.len())?;
                let (a, r) = check_parity(label, &ref_attn, &mut got, tol_abs, tol_rel, false)?;
                if fmt == KvFormat::Fp32 {
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                }
                cases += 1;
            }

            if device.supports_block_sparse_tensor()
                && matches!(fmt, KvFormat::Bf16 | KvFormat::Int8)
            {
                let tlabel = if fmt == KvFormat::Bf16 {
                    "block_sparse_gqa_tensor_hd256_bf16"
                } else {
                    "block_sparse_gqa_tensor_hd256_int8"
                };
                for splits in [1usize, 2usize] {
                    let bps = topk_blocks.div_ceil(splits).max(1);
                    let enc = device.encode().map_err(|e| gpu_err(tlabel, e))?;
                    encode_block_sparse_gqa_tensor(
                        &enc,
                        direct_shape,
                        &q_buf,
                        kb,
                        vb,
                        &blk_buf,
                        &qe_buf,
                        &out_buf,
                        &partial_buf,
                        &meta_buf,
                        splits,
                        bps,
                    )
                    .map_err(|e| gpu_err(tlabel, e))?;
                    enc.finish().map_err(|e| gpu_err(tlabel, e))?;
                    let mut got = read_f32_vec(&out_buf, q.len())?;
                    check_parity(tlabel, &ref_attn, &mut got, tol_abs, tol_rel, false)?;
                    cases += 1;
                }
            }
        }
    }

    // 8. bf16_router_shared_gate_f16x_f32 (both rows <= 8 register path and rows > 8 Split-K MMA)
    {
        let dummy = device.buffer(4096).map_err(|e| gpu_err("dummy", e))?;
        let bad_enc = device.encode().map_err(|e| gpu_err("bad_enc", e))?;
        if encode_bf16_router_shared_gate_f16x(
            &bad_enc, 4, 16, 66, &dummy, &dummy, &dummy, &dummy, None,
        )
        .is_ok()
        {
            return Err("bf16_router_shared_gate_f16x accepted non-4-aligned in_features".into());
        }
        let _ = bad_enc.finish();

        let num_experts = 37usize;
        let in_features = 136usize;
        let total_out = num_experts + 1;
        let w_f32 = prng_f32(total_out * in_features, 0xA408_0001, 0.35);
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| bf16_bits(v)).collect();
        let w_buf = device
            .buffer_from_bytes(&u16_bytes(&w_bf16))
            .map_err(|e| gpu_err("router_w", e))?;

        for &rows in &[1usize, 5, 14, 16, 19] {
            let mut x_in = prng_f32(rows * in_features, 0xA408_0100 ^ rows as u64, 1.4);
            let mut ref_router = vec![0.0f32; rows * num_experts];
            let mut ref_shared = vec![0.0f32; rows];
            for r in 0..rows {
                for c in 0..total_out {
                    let mut acc = 0.0f64;
                    for k in 0..in_features {
                        acc += f64::from(x_in[r * in_features + k])
                            * f64::from(bf16_to_f32(w_bf16[c * in_features + k]));
                    }
                    if c < num_experts {
                        ref_router[r * num_experts + c] = acc as f32;
                    } else {
                        ref_shared[r] = acc as f32;
                    }
                }
            }
            let x_buf = device
                .buffer_from_bytes(&f32_bytes(&x_in))
                .map_err(|e| gpu_err("router_x", e))?;
            let r_buf = device
                .buffer(rows * num_experts * 4)
                .map_err(|e| gpu_err("router_out", e))?;
            let sg_buf = device
                .buffer(rows * 4)
                .map_err(|e| gpu_err("shared_gate_out", e))?;
            let xh_buf = device
                .buffer(rows * in_features * 2)
                .map_err(|e| gpu_err("x_half_out", e))?;

            let enc = device.encode().map_err(|e| gpu_err("encode router", e))?;
            encode_bf16_router_shared_gate_f16x(
                &enc,
                rows,
                num_experts,
                in_features,
                &x_buf,
                &w_buf,
                &r_buf,
                &sg_buf,
                Some(&xh_buf),
            )
            .map_err(|e| gpu_err("bf16_router_shared_gate_f16x", e))?;
            enc.finish().map_err(|e| gpu_err("finish router", e))?;

            let mut got_router = read_f32_vec(&r_buf, rows * num_experts)?;
            let mut got_shared = read_f32_vec(&sg_buf, rows)?;
            let (a1, r1) = check_parity(
                &format!("bf16_router_shared_gate_f16x.router(rows={rows})"),
                &ref_router,
                &mut got_router,
                5.0e-4,
                5.0e-4,
                false,
            )?;
            let (a2, r2) = check_parity(
                &format!("bf16_router_shared_gate_f16x.shared(rows={rows})"),
                &ref_shared,
                &mut got_shared,
                5.0e-4,
                5.0e-4,
                false,
            )?;
            worst_abs = worst_abs.max(a1).max(a2);
            worst_rel = worst_rel.max(r1).max(r2);
            cases += 2;

            // Verify x_half_out saturation on +/-80_000.0 (must clamp to +/-65504.0, never Inf).
            x_in[0] = 80_000.0;
            x_in[1] = -80_000.0;
            let x_sat_buf = device
                .buffer_from_bytes(&f32_bytes(&x_in))
                .map_err(|e| gpu_err("x_sat_buf", e))?;
            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode router sat", e))?;
            encode_bf16_router_shared_gate_f16x(
                &enc,
                rows,
                num_experts,
                in_features,
                &x_sat_buf,
                &w_buf,
                &r_buf,
                &sg_buf,
                Some(&xh_buf),
            )
            .map_err(|e| gpu_err("bf16_router_shared_gate_f16x sat", e))?;
            enc.finish().map_err(|e| gpu_err("finish router sat", e))?;
            let got_xh_bits = read_u16_vec(&xh_buf, rows * in_features)?;
            let v0 = f16_to_f32(got_xh_bits[0]);
            let v1 = f16_to_f32(got_xh_bits[1]);
            if (v0 - 65504.0).abs() > 1e-3 || (v1 + 65504.0).abs() > 1e-3 {
                return Err(format!(
                    "bf16_router_shared_gate_f16x x_half saturation failed: got ({v0}, {v1})"
                ));
            }
            cases += 1;
        }
    }

    // 9. qsa_multirow_prep_bf16_batched4_f32 (3 lanes with mixed rows = [3, 1, 4])
    {
        let qsa_shape = QsaDecodePrepShape::new(4, 2, 64, 32, 64, 10_000.0)
            .map_err(|e| gpu_err("QsaDecodePrepShape", e))?;
        let lane_rows = [3usize, 1, 4];
        let lane_olds = [5usize, 11, 2];
        let total_rows: usize = lane_rows.iter().sum();
        let q_dim = qsa_shape.num_q_heads * qsa_shape.head_dim;
        let kv_dim = qsa_shape.num_kv_heads * qsa_shape.head_dim;
        let idx_dim = qsa_shape.idx_head_dim;

        let selector_vec = build_interleaved_mrope_selector([6, 5, 5], qsa_shape.rotary_dim)
            .map_err(|e| gpu_err("selector", e))?;
        let selector_buf = device
            .buffer_from_bytes(&selector_vec)
            .map_err(|e| gpu_err("selector_buf", e))?;

        let q_in = prng_f32(total_rows * q_dim, 0xA409_0001, 1.1);
        let k_in = prng_f32(total_rows * kv_dim, 0xA409_0002, 1.1);
        let v_in = prng_f32(total_rows * kv_dim, 0xA409_0003, 1.1);
        let idx_in = prng_f32(total_rows * idx_dim, 0xA409_0004, 1.1);

        let q_in_buf = device
            .buffer_from_bytes(&f32_bytes(&q_in))
            .map_err(|e| gpu_err("q_in", e))?;
        let k_in_buf = device
            .buffer_from_bytes(&f32_bytes(&k_in))
            .map_err(|e| gpu_err("k_in", e))?;
        let v_in_buf = device
            .buffer_from_bytes(&f32_bytes(&v_in))
            .map_err(|e| gpu_err("v_in", e))?;
        let idx_in_buf = device
            .buffer_from_bytes(&f32_bytes(&idx_in))
            .map_err(|e| gpu_err("idx_in", e))?;
        let q_rot_buf = device
            .buffer(total_rows * q_dim * 4)
            .map_err(|e| gpu_err("q_rot", e))?;

        let max_seq = 20usize;
        let mut pos_vecs = Vec::new();
        let mut pos_bufs = Vec::new();
        let mut k_caches = Vec::new();
        let mut v_caches = Vec::new();
        let mut idx_caches = Vec::new();
        for l in 0..3i32 {
            let mut pv = Vec::with_capacity(max_seq * 3);
            for p in 0..max_seq {
                let base = (p as i32) + l * 7;
                pv.extend_from_slice(&[base, base + 1, base + 2]);
            }
            pos_bufs.push(
                device
                    .buffer_from_bytes(&i32_bytes(&pv))
                    .map_err(|e| gpu_err("pos_buf", e))?,
            );
            pos_vecs.push(pv);
            k_caches.push(
                device
                    .buffer(max_seq * kv_dim * 2)
                    .map_err(|e| gpu_err("k_cache", e))?,
            );
            v_caches.push(
                device
                    .buffer(max_seq * kv_dim * 2)
                    .map_err(|e| gpu_err("v_cache", e))?,
            );
            idx_caches.push(
                device
                    .buffer(max_seq * idx_dim * 4)
                    .map_err(|e| gpu_err("idx_cache", e))?,
            );
        }

        // Negative validation gate: overlapping lane row slices must be rejected.
        {
            let bad_enc = device.encode().map_err(|e| gpu_err("bad_qsa", e))?;
            let bad_lanes = [
                QsaMultirowLaneArg {
                    row_offset: 0,
                    rows: 3,
                    old_len: 5,
                    positions_buf: &pos_bufs[0],
                    k_cache: &k_caches[0],
                    v_cache: &v_caches[0],
                    idx_raw_cache: &idx_caches[0],
                },
                QsaMultirowLaneArg {
                    row_offset: 2,
                    rows: 2,
                    old_len: 5,
                    positions_buf: &pos_bufs[1],
                    k_cache: &k_caches[1],
                    v_cache: &v_caches[1],
                    idx_raw_cache: &idx_caches[1],
                },
            ];
            if encode_qsa_multirow_prep_bf16_batched4_f32(
                &bad_enc,
                qsa_shape,
                &bad_lanes,
                total_rows,
                &q_in_buf,
                &k_in_buf,
                &v_in_buf,
                &idx_in_buf,
                &selector_buf,
                &q_rot_buf,
            )
            .is_ok()
            {
                return Err(
                    "qsa_multirow_prep_bf16_batched4_f32 accepted overlapping lanes".into(),
                );
            }
            let _ = bad_enc.finish();
        }

        let mut row_off = 0usize;
        let mut lane_args = Vec::with_capacity(3);
        for l in 0..3 {
            lane_args.push(QsaMultirowLaneArg {
                row_offset: row_off,
                rows: lane_rows[l],
                old_len: lane_olds[l],
                positions_buf: &pos_bufs[l],
                k_cache: &k_caches[l],
                v_cache: &v_caches[l],
                idx_raw_cache: &idx_caches[l],
            });
            row_off += lane_rows[l];
        }

        let enc = device.encode().map_err(|e| gpu_err("encode qsa", e))?;
        encode_qsa_multirow_prep_bf16_batched4_f32(
            &enc,
            qsa_shape,
            &lane_args,
            total_rows,
            &q_in_buf,
            &k_in_buf,
            &v_in_buf,
            &idx_in_buf,
            &selector_buf,
            &q_rot_buf,
        )
        .map_err(|e| gpu_err("qsa_multirow_prep_bf16_batched4_f32", e))?;
        enc.finish().map_err(|e| gpu_err("finish qsa", e))?;

        let mut ref_q = vec![0.0f32; total_rows * q_dim];
        let rot_half = qsa_shape.rotary_dim / 2;
        let hd = qsa_shape.head_dim;
        let mut got_q = read_f32_vec(&q_rot_buf, total_rows * q_dim)?;
        let mut cur_off = 0usize;
        for l in 0..3 {
            let got_k_bits = read_u16_vec(&k_caches[l], max_seq * kv_dim)?;
            let got_v_bits = read_u16_vec(&v_caches[l], max_seq * kv_dim)?;
            let got_idx = read_f32_vec(&idx_caches[l], max_seq * idx_dim)?;
            for r in 0..lane_rows[l] {
                let row = cur_off + r;
                let dst_pos = lane_olds[l] + r;
                let pxyz = &pos_vecs[l][dst_pos * 3..dst_pos * 3 + 3];
                for h in 0..qsa_shape.num_q_heads {
                    let base = row * q_dim + h * hd;
                    for u in 0..rot_half {
                        let axis = usize::from(selector_vec[u]);
                        let coord = pxyz[axis] as f64;
                        let freq = coord
                            * (qsa_shape.theta_base as f64)
                                .powf(-2.0 * (u as f64) / (qsa_shape.rotary_dim as f64));
                        let (s, c) = freq.sin_cos();
                        let x0 = f64::from(q_in[base + u]);
                        let x1 = f64::from(q_in[base + u + rot_half]);
                        ref_q[base + u] = (x0 * c - x1 * s) as f32;
                        ref_q[base + u + rot_half] = (x0 * s + x1 * c) as f32;
                    }
                    ref_q[base + qsa_shape.rotary_dim..base + hd]
                        .copy_from_slice(&q_in[base + qsa_shape.rotary_dim..base + hd]);
                }

                let mut ref_k_row = vec![0.0f32; kv_dim];
                for h in 0..qsa_shape.num_kv_heads {
                    let sbase = row * kv_dim + h * hd;
                    let dbase = h * hd;
                    for u in 0..rot_half {
                        let axis = usize::from(selector_vec[u]);
                        let coord = pxyz[axis] as f64;
                        let freq = coord
                            * (qsa_shape.theta_base as f64)
                                .powf(-2.0 * (u as f64) / (qsa_shape.rotary_dim as f64));
                        let (s, c) = freq.sin_cos();
                        let x0 = f64::from(k_in[sbase + u]);
                        let x1 = f64::from(k_in[sbase + u + rot_half]);
                        ref_k_row[dbase + u] = bf16_to_f32(bf16_rne_bits((x0 * c - x1 * s) as f32));
                        ref_k_row[dbase + u + rot_half] =
                            bf16_to_f32(bf16_rne_bits((x0 * s + x1 * c) as f32));
                    }
                    for col in qsa_shape.rotary_dim..hd {
                        ref_k_row[dbase + col] = bf16_to_f32(bf16_rne_bits(k_in[sbase + col]));
                    }
                }
                let mut got_k_row: Vec<f32> = got_k_bits[dst_pos * kv_dim..(dst_pos + 1) * kv_dim]
                    .iter()
                    .copied()
                    .map(bf16_to_f32)
                    .collect();
                check_parity(
                    "qsa_multirow_prep_bf16.k_cache",
                    &ref_k_row,
                    &mut got_k_row,
                    1.0e-2,
                    1.0e-2,
                    false,
                )?;

                let ref_v_row: Vec<f32> = v_in[row * kv_dim..(row + 1) * kv_dim]
                    .iter()
                    .map(|&v| bf16_to_f32(bf16_rne_bits(v)))
                    .collect();
                let mut got_v_row: Vec<f32> = got_v_bits[dst_pos * kv_dim..(dst_pos + 1) * kv_dim]
                    .iter()
                    .copied()
                    .map(bf16_to_f32)
                    .collect();
                check_parity(
                    "qsa_multirow_prep_bf16.v_cache",
                    &ref_v_row,
                    &mut got_v_row,
                    0.0,
                    0.0,
                    false,
                )?;

                let mut got_idx_row = got_idx[dst_pos * idx_dim..(dst_pos + 1) * idx_dim].to_vec();
                check_parity(
                    "qsa_multirow_prep_bf16.idx_cache",
                    &idx_in[row * idx_dim..(row + 1) * idx_dim],
                    &mut got_idx_row,
                    0.0,
                    0.0,
                    false,
                )?;
                cases += 3;
            }
            cur_off += lane_rows[l];
        }
        let (aq, rq) = check_parity(
            "qsa_multirow_prep_bf16.q_rot",
            &ref_q,
            &mut got_q,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(aq);
        worst_rel = worst_rel.max(rq);
        cases += 1;
    }

    // 10. gdn_deferred_prep_bf16_batched8_f32 + gdn_step_deferred_batched8_f32
    // Verify multi-round speculative partial-accept commit + step on both dk=128 multirow and general fallback.
    for &(k_heads, k_dim, v_heads, v_dim, prep_k_heads) in &[
        (2usize, 128usize, 4usize, 32usize, 2usize),
        (2, 16, 4, 8, 0),
    ] {
        let key_total = k_heads * k_dim;
        let val_total = v_heads * v_dim;
        let conv_dim = 2 * key_total + val_total;
        let z_cols = val_total;
        let row_stride = conv_dim + z_cols + 2 * v_heads;
        let cap_rows = 16usize;

        let conv_w_f32 = prng_f32(conv_dim * 4, 0xA410_0001 ^ k_dim as u64, 0.35);
        let conv_w_bf16: Vec<u16> = conv_w_f32.iter().map(|&v| bf16_bits(v)).collect();
        let a_log = prng_f32(v_heads, 0xA410_0002, 0.4);
        let dt_bias = prng_f32(v_heads, 0xA410_0003, 0.3);

        let conv_w_buf = device
            .buffer_from_bytes(&u16_bytes(&conv_w_bf16))
            .map_err(|e| gpu_err("conv_w_buf", e))?;
        let a_log_buf = device
            .buffer_from_bytes(&f32_bytes(&a_log))
            .map_err(|e| gpu_err("a_log_buf", e))?;
        let dt_bias_buf = device
            .buffer_from_bytes(&f32_bytes(&dt_bias))
            .map_err(|e| gpu_err("dt_bias_buf", e))?;

        let mut conv_states_gpu = Vec::new();
        let mut rec_states_gpu = Vec::new();
        let mut slabs_gpu = Vec::new();
        let mut cpu_conv_states = vec![vec![0.0f32; 3 * conv_dim]; 3];
        let mut cpu_rec_states = vec![vec![0.0f64; v_heads * v_dim * k_dim]; 3];
        let mut cur_slots = [0usize; 3];
        let mut pending_counts = [0usize; 3];
        for _ in 0..3 {
            conv_states_gpu.push(
                device
                    .buffer(3 * conv_dim * 4)
                    .map_err(|e| gpu_err("conv_st", e))?,
            );
            rec_states_gpu.push(
                device
                    .buffer(v_heads * v_dim * k_dim * 4)
                    .map_err(|e| gpu_err("rec_st", e))?,
            );
            slabs_gpu.push(
                device
                    .buffer(gdn_deferred_slab_bytes(cap_rows, conv_dim, v_heads))
                    .map_err(|e| gpu_err("slab", e))?,
            );
        }

        // Negative validation gate: tokens > 16 must be rejected.
        if k_dim == 128 {
            let dummy_qzba = device
                .buffer(20 * row_stride * 2)
                .map_err(|e| gpu_err("dummy_qzba", e))?;
            let bad_enc = device.encode().map_err(|e| gpu_err("bad_gdn", e))?;
            let bad_lane = [GdnDeferredLaneArg {
                row_offset: 0,
                tokens: 17,
                pending_tokens: 0,
                cap_rows,
                cur_slot: 0,
                conv_state: &conv_states_gpu[0],
                recurrent_state: &rec_states_gpu[0],
                pending_slab: &slabs_gpu[0],
            }];
            if encode_gdn_deferred_prep_bf16_batched8(
                &bad_enc,
                &bad_lane,
                20,
                conv_dim,
                z_cols,
                v_heads,
                prep_k_heads,
                k_dim,
                &dummy_qzba,
                &conv_w_buf,
                &a_log_buf,
                &dt_bias_buf,
            )
            .is_ok()
            {
                return Err("gdn_deferred_prep_bf16_batched8 accepted tokens > 16".into());
            }
            let _ = bad_enc.finish();
        }

        let rounds: &[([usize; 3], [usize; 3])] = &[([5, 3, 6], [2, 3, 1]), ([4, 2, 5], [3, 1, 4])];
        for (round_idx, &(toks_per_lane, accept_per_lane)) in rounds.iter().enumerate() {
            let total_rows: usize = toks_per_lane.iter().sum();
            let qzba_f32 = prng_f32(
                total_rows * row_stride,
                0xA410_1000 ^ ((round_idx as u64) * 37 + k_dim as u64),
                0.45,
            );
            let qzba_bf16: Vec<u16> = qzba_f32.iter().map(|&v| bf16_bits(v)).collect();
            let qzba_buf = device
                .buffer_from_bytes(&u16_bytes(&qzba_bf16))
                .map_err(|e| gpu_err("qzba_buf", e))?;
            let out_buf = device
                .buffer(total_rows * val_total * 4)
                .map_err(|e| gpu_err("gdn_out", e))?;

            let mut off = 0usize;
            let mut lane_args = Vec::with_capacity(3);
            for l in 0..3 {
                lane_args.push(GdnDeferredLaneArg {
                    row_offset: off,
                    tokens: toks_per_lane[l],
                    pending_tokens: pending_counts[l],
                    cap_rows,
                    cur_slot: cur_slots[l],
                    conv_state: &conv_states_gpu[l],
                    recurrent_state: &rec_states_gpu[l],
                    pending_slab: &slabs_gpu[l],
                });
                off += toks_per_lane[l];
            }

            let enc = device.encode().map_err(|e| gpu_err("encode gdn_b8", e))?;
            encode_gdn_deferred_prep_bf16_batched8(
                &enc,
                &lane_args,
                total_rows,
                conv_dim,
                z_cols,
                v_heads,
                prep_k_heads,
                k_dim,
                &qzba_buf,
                &conv_w_buf,
                &a_log_buf,
                &dt_bias_buf,
            )
            .map_err(|e| gpu_err("gdn_deferred_prep_bf16_batched8", e))?;
            encode_gdn_step_deferred_batched8(
                &enc, &lane_args, total_rows, v_heads, v_dim, k_dim, k_heads, &out_buf,
            )
            .map_err(|e| gpu_err("gdn_step_deferred_batched8", e))?;
            enc.finish().map_err(|e| gpu_err("finish gdn_b8", e))?;

            let got_all = read_f32_vec(&out_buf, total_rows * val_total)?;
            let mut ref_all = vec![0.0f32; total_rows * val_total];
            let mut row_cursor = 0usize;
            for l in 0..3 {
                let n_tok = toks_per_lane[l];
                let mut temp_conv = cpu_conv_states[l].clone();
                let mut temp_rec = cpu_rec_states[l].clone();

                for r in 0..n_tok {
                    let src = &qzba_bf16
                        [(row_cursor + r) * row_stride..(row_cursor + r + 1) * row_stride];
                    let mut x_qkv = vec![0.0f32; conv_dim];
                    let mut conv_row = vec![0.0f64; conv_dim];
                    for c in 0..conv_dim {
                        let x3 = bf16_to_f32(src[c]);
                        x_qkv[c] = x3;
                        let s0 = f64::from(temp_conv[c]);
                        let s1 = f64::from(temp_conv[conv_dim + c]);
                        let s2 = f64::from(temp_conv[2 * conv_dim + c]);
                        let w0 = f64::from(bf16_to_f32(conv_w_bf16[c * 4]));
                        let w1 = f64::from(bf16_to_f32(conv_w_bf16[c * 4 + 1]));
                        let w2 = f64::from(bf16_to_f32(conv_w_bf16[c * 4 + 2]));
                        let w3 = f64::from(bf16_to_f32(conv_w_bf16[c * 4 + 3]));
                        let acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * f64::from(x3);
                        conv_row[c] = silu_f64(acc);
                        temp_conv[c] = s1 as f32;
                        temp_conv[conv_dim + c] = s2 as f32;
                        temp_conv[2 * conv_dim + c] = x3;
                    }
                    if prep_k_heads > 0 {
                        let inv_sqrt = 1.0 / (k_dim as f64).sqrt();
                        for h in 0..(2 * prep_k_heads) {
                            let base = h * k_dim;
                            let mean_sq: f64 = conv_row[base..base + k_dim]
                                .iter()
                                .map(|&v| v * v)
                                .sum::<f64>()
                                / (k_dim as f64);
                            let inv_rms = 1.0 / (mean_sq + 1e-6 / (k_dim as f64)).sqrt();
                            let factor = if h < prep_k_heads {
                                1.0 / (k_dim as f64)
                            } else {
                                inv_sqrt
                            };
                            for d in 0..k_dim {
                                conv_row[base + d] *= inv_rms * factor;
                            }
                        }
                    }

                    let a_off = conv_dim + z_cols;
                    let b_off = a_off + v_heads;
                    let heads_per_k = v_heads / k_heads;
                    for vh in 0..v_heads {
                        let kh = vh / heads_per_k;
                        let a_val =
                            f64::from(bf16_to_f32(src[a_off + vh])) + f64::from(dt_bias[vh]);
                        let sp = if a_val > 20.0 {
                            a_val
                        } else {
                            (1.0 + a_val.exp()).ln()
                        };
                        let g_val = (-f64::from(a_log[vh]).exp() * sp).exp();
                        let beta_val = sigmoid_f64(f64::from(bf16_to_f32(src[b_off + vh])));

                        let q_slice = &conv_row[kh * k_dim..(kh + 1) * k_dim];
                        let k_slice =
                            &conv_row[key_total + kh * k_dim..key_total + (kh + 1) * k_dim];
                        let v_slice =
                            &conv_row[2 * key_total + vh * v_dim..2 * key_total + (vh + 1) * v_dim];
                        let st_head = &mut temp_rec[vh * v_dim * k_dim..(vh + 1) * v_dim * k_dim];

                        for vd in 0..v_dim {
                            let st_row = &mut st_head[vd * k_dim..(vd + 1) * k_dim];
                            let mut kv_mem = 0.0f64;
                            for kd in 0..k_dim {
                                st_row[kd] *= g_val;
                                kv_mem += st_row[kd] * k_slice[kd];
                            }
                            let delta = (v_slice[vd] - kv_mem) * beta_val;
                            let mut out_acc = 0.0f64;
                            for kd in 0..k_dim {
                                st_row[kd] += k_slice[kd] * delta;
                                out_acc += st_row[kd] * q_slice[kd];
                            }
                            ref_all[(row_cursor + r) * val_total + vh * v_dim + vd] =
                                out_acc as f32;
                        }
                    }

                    if r + 1 == accept_per_lane[l] {
                        cpu_conv_states[l] = temp_conv.clone();
                        cpu_rec_states[l] = temp_rec.clone();
                    }
                }

                cur_slots[l] = 1 - cur_slots[l];
                pending_counts[l] = accept_per_lane[l];
                row_cursor += n_tok;
            }

            let mut got_mut = got_all;
            let (ag, rg) = check_parity(
                &format!("gdn_deferred_batched8(k_dim={k_dim},round={round_idx})"),
                &ref_all,
                &mut got_mut,
                5.0e-4,
                5.0e-4,
                false,
            )?;
            worst_abs = worst_abs.max(ag);
            worst_rel = worst_rel.max(rg);
            cases += 1;
        }
    }

    // 11. GPU tree-verify metadata prep (`tree_verify_prep_gpu`) + validation gate.
    {
        let src_offset = 16usize;
        let tokens = 7usize;
        let old_seq_len = 25usize;
        let ple_kernel_size = 4usize;
        let ple_dilation = 2usize;
        let ple_state_len = (ple_kernel_size - 1) * ple_dilation;
        // Branching tree: 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5, 1 -> 6
        let tree_parents = [-1i32, 0, 1, 2, 0, 4, 1];
        let tree_depths = [0u32, 1, 2, 3, 1, 2, 2];
        let mut src_par = vec![-1i32; src_offset + tokens];
        let mut src_dep = vec![0u32; src_offset + tokens];
        src_par[src_offset..].copy_from_slice(&tree_parents);
        src_dep[src_offset..].copy_from_slice(&tree_depths);

        let src_par_buf = device
            .buffer_from_bytes(&i32_bytes(&src_par))
            .map_err(|e| gpu_err("tree_prep.src_par", e))?;
        let src_dep_buf = device
            .buffer_from_bytes(
                &src_dep
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .map_err(|e| gpu_err("tree_prep.src_dep", e))?;
        let dst_par_buf = device
            .buffer(tokens * 4)
            .map_err(|e| gpu_err("tree_prep.dst_par", e))?;
        let dst_pos_buf = device
            .buffer((old_seq_len + tokens) * 3 * 4)
            .map_err(|e| gpu_err("tree_prep.dst_pos", e))?;
        let dst_gdn_buf = device
            .buffer(tokens * 4 * 4)
            .map_err(|e| gpu_err("tree_prep.dst_gdn", e))?;
        let dst_ple_buf = device
            .buffer(tokens * ple_kernel_size * 4)
            .map_err(|e| gpu_err("tree_prep.dst_ple", e))?;

        // Negative validation gate: tokens = 0 and tokens = 17 must be rejected.
        for &bad_tokens in &[0usize, 17usize] {
            let bad_enc = device.encode().map_err(|e| gpu_err("bad_tree_prep", e))?;
            if encode_tree_verify_prep_gpu(
                &bad_enc,
                TreeVerifyPrepShape {
                    src_offset,
                    tokens: bad_tokens,
                    old_seq_len,
                    ple_kernel_size,
                    ple_dilation,
                    ple_state_len,
                },
                &src_par_buf,
                &src_dep_buf,
                &dst_par_buf,
                &dst_pos_buf,
                &dst_gdn_buf,
                &dst_ple_buf,
            )
            .is_ok()
            {
                return Err(format!(
                    "tree_verify_prep_gpu accepted invalid tokens={bad_tokens}"
                ));
            }
            let _ = bad_enc.finish();
        }

        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode tree_prep", e))?;
        encode_tree_verify_prep_gpu(
            &enc,
            TreeVerifyPrepShape {
                src_offset,
                tokens,
                old_seq_len,
                ple_kernel_size,
                ple_dilation,
                ple_state_len,
            },
            &src_par_buf,
            &src_dep_buf,
            &dst_par_buf,
            &dst_pos_buf,
            &dst_gdn_buf,
            &dst_ple_buf,
        )
        .map_err(|e| gpu_err("tree_verify_prep_gpu", e))?;
        enc.finish().map_err(|e| gpu_err("finish tree_prep", e))?;

        let read_i32_vec = |buf: &Buffer, count: usize| -> Result<Vec<i32>, String> {
            let raw = buf
                .read_range(0, count * 4)
                .map_err(|e| gpu_err("read_i32_vec", e))?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect())
        };
        let got_par = read_i32_vec(&dst_par_buf, tokens)?;
        let got_pos = read_i32_vec(&dst_pos_buf, (old_seq_len + tokens) * 3)?;
        let got_gdn = read_i32_vec(&dst_gdn_buf, tokens * 4)?;
        let got_ple = read_i32_vec(&dst_ple_buf, tokens * ple_kernel_size)?;

        let mut ref_all = Vec::new();
        let mut got_all = Vec::new();
        for t in 0..tokens {
            ref_all.push(tree_parents[t] as f32);
            got_all.push(got_par[t] as f32);
            let exp_pos = (old_seq_len + tree_depths[t] as usize) as i32;
            for c in 0..3 {
                ref_all.push(exp_pos as f32);
                got_all.push(got_pos[(old_seq_len + t) * 3 + c] as f32);
            }
            for k in 0..4usize {
                let dist = 3 - k;
                let mut cur = t as i32;
                let mut past = 0i32;
                for _ in 0..dist {
                    if cur >= 0 {
                        cur = tree_parents[cur as usize];
                        if cur < 0 {
                            past = 1;
                        }
                    } else {
                        past += 1;
                    }
                }
                let exp_idx = if cur >= 0 { 3 + cur } else { 3 - past };
                ref_all.push(exp_idx as f32);
                got_all.push(got_gdn[t * 4 + k] as f32);
            }
            for k in 0..ple_kernel_size {
                let dist = (ple_kernel_size - 1 - k) * ple_dilation;
                let mut cur = t as i32;
                let mut past = 0i32;
                for _ in 0..dist {
                    if cur >= 0 {
                        cur = tree_parents[cur as usize];
                        if cur < 0 {
                            past = 1;
                        }
                    } else {
                        past += 1;
                    }
                }
                let exp_idx = if cur >= 0 {
                    ple_state_len as i32 + cur
                } else {
                    ple_state_len as i32 - past
                };
                ref_all.push(exp_idx as f32);
                got_all.push(got_ple[t * ple_kernel_size + k] as f32);
            }
        }
        let (ag, rg) = check_parity(
            "tree_verify_prep_gpu",
            &ref_all,
            &mut got_all,
            0.0,
            0.0,
            false,
        )?;
        worst_abs = worst_abs.max(ag);
        worst_rel = worst_rel.max(rg);
        cases += 1;
    }

    // 12. GPU-buffer ancestor-mask block-sparse tree GQA (`block_sparse_gqa_tree_buf_*`).
    {
        let t_tokens = 6usize;
        let t_q_heads = 16usize;
        let t_kv_heads = 2usize;
        let t_hd = 256usize;
        let t_blk_sz = 16usize;
        let t_topk = 2usize;
        let tree_base = 34usize;
        let t_cache_len = tree_base + t_tokens;
        let t_scale = 1.0f32 / (t_hd as f32).sqrt();
        // Branching tree masks: 0 -> 1 -> 2, 0 -> 3 -> 4, 1 -> 5
        let anc_masks: [u32; 6] = [
            0b00_0001, 0b00_0011, 0b00_0111, 0b00_1001, 0b01_1001, 0b10_0011,
        ];
        let anc_offset = 16usize;
        let mut padded_masks = vec![0u32; anc_offset + t_tokens];
        padded_masks[anc_offset..].copy_from_slice(&anc_masks);
        let mask_buf = device
            .buffer_from_bytes(
                &padded_masks
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .map_err(|e| gpu_err("tree_buf.masks", e))?;

        let t_q = prng_f32(t_tokens * t_q_heads * t_hd, 0xA412_0001, 0.7);
        let t_k = prng_f32(t_cache_len * t_kv_heads * t_hd, 0xA412_0002, 0.7);
        let t_v = prng_f32(t_cache_len * t_kv_heads * t_hd, 0xA412_0003, 0.7);
        let t_blks: Vec<i32> = (0..t_tokens).flat_map(|_| [0i32, 1i32]).collect();
        let t_qends: Vec<i32> = vec![t_cache_len as i32; t_tokens];

        let t_q_buf = device
            .buffer_from_bytes(&f32_bytes(&t_q))
            .map_err(|e| gpu_err("tree_buf.q", e))?;
        let t_blk_buf = device
            .buffer_from_bytes(&i32_bytes(&t_blks))
            .map_err(|e| gpu_err("tree_buf.blks", e))?;
        let t_qe_buf = device
            .buffer_from_bytes(&i32_bytes(&t_qends))
            .map_err(|e| gpu_err("tree_buf.qe", e))?;
        let t_out_buf = device
            .buffer(t_q.len() * 4)
            .map_err(|e| gpu_err("tree_buf.out", e))?;
        let max_slots = t_tokens * t_q_heads * 4;
        let t_part_buf = device
            .buffer(block_sparse_split_partial_bytes(max_slots, t_hd))
            .map_err(|e| gpu_err("tree_buf.part", e))?;
        let t_meta_buf = device
            .buffer(block_sparse_split_meta_bytes(max_slots))
            .map_err(|e| gpu_err("tree_buf.meta", e))?;

        let t_kv_dim = t_kv_heads * t_hd;
        let t_k_f32 = device
            .buffer_from_bytes(&f32_bytes(&t_k))
            .map_err(|e| gpu_err("tree_buf.k_f32", e))?;
        let t_v_f32 = device
            .buffer_from_bytes(&f32_bytes(&t_v))
            .map_err(|e| gpu_err("tree_buf.v_f32", e))?;
        let bf16_rb = t_kv_dim * 2;
        let i8_rb = state_codec_i8_b32_layer_bytes(t_kv_dim);
        let i8_sc = state_codec_i8_b32_scales_offset(t_kv_dim);
        let t_k_bf16 = device
            .buffer(t_cache_len * bf16_rb)
            .map_err(|e| gpu_err("tree_buf.k_bf16", e))?;
        let t_v_bf16 = device
            .buffer(t_cache_len * bf16_rb)
            .map_err(|e| gpu_err("tree_buf.v_bf16", e))?;
        let t_k_i8 = device
            .buffer(t_cache_len * i8_rb)
            .map_err(|e| gpu_err("tree_buf.k_i8", e))?;
        let t_v_i8 = device
            .buffer(t_cache_len * i8_rb)
            .map_err(|e| gpu_err("tree_buf.v_i8", e))?;
        {
            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode tree_buf kv_codec", e))?;
            let bf_sh = StateCodecShape {
                layers: t_cache_len,
                elements_per_layer: t_kv_dim,
                state_layer_bytes: t_kv_dim * 4,
                encoded_layer_bytes: bf16_rb,
            };
            encode_state_codec_f32_to_bf16(&enc, bf_sh, &t_k_f32, 0, &t_k_bf16, 0)
                .map_err(|e| gpu_err("tree_buf.enc_k_bf16", e))?;
            encode_state_codec_f32_to_bf16(&enc, bf_sh, &t_v_f32, 0, &t_v_bf16, 0)
                .map_err(|e| gpu_err("tree_buf.enc_v_bf16", e))?;
            let i8_sh = StateCodecShape {
                layers: t_cache_len,
                elements_per_layer: t_kv_dim,
                state_layer_bytes: t_kv_dim * 4,
                encoded_layer_bytes: i8_rb,
            };
            encode_state_codec_quantize_i8_b32(&enc, i8_sh, &t_k_f32, 0, &t_k_i8, 0)
                .map_err(|e| gpu_err("tree_buf.enc_k_i8", e))?;
            encode_state_codec_quantize_i8_b32(&enc, i8_sh, &t_v_f32, 0, &t_v_i8, 0)
                .map_err(|e| gpu_err("tree_buf.enc_v_i8", e))?;
            enc.finish()
                .map_err(|e| gpu_err("finish tree_buf kv_codec", e))?;
        }

        // Exact f64 CPU reference with non-linear tree ancestor masking.
        let mut reference = vec![0.0f32; t_q.len()];
        let gqa_f = t_q_heads / t_kv_heads;
        for (t, &anc_mask) in anc_masks.iter().enumerate().take(t_tokens) {
            let mut active = Vec::new();
            for pos in 0..tree_base {
                active.push(pos);
            }
            for node in 0..t_tokens {
                if (anc_mask & (1u32 << node)) != 0 {
                    active.push(tree_base + node);
                }
            }
            for qh in 0..t_q_heads {
                let kvh = qh / gqa_f;
                let q_base = (t * t_q_heads + qh) * t_hd;
                let mut logits = Vec::with_capacity(active.len());
                let mut max_l = f64::NEG_INFINITY;
                for &pos in &active {
                    let k_base = (pos * t_kv_heads + kvh) * t_hd;
                    let mut dot = 0.0f64;
                    for d in 0..t_hd {
                        dot += f64::from(t_q[q_base + d]) * f64::from(t_k[k_base + d]);
                    }
                    let s = dot * f64::from(t_scale);
                    max_l = max_l.max(s);
                    logits.push(s);
                }
                let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
                let sum_exp: f64 = exps.iter().sum();
                for d in 0..t_hd {
                    let mut acc = 0.0f64;
                    for (&pos, &w) in active.iter().zip(&exps) {
                        let v_base = (pos * t_kv_heads + kvh) * t_hd;
                        acc += (w / sum_exp) * f64::from(t_v[v_base + d]);
                    }
                    reference[q_base + d] = acc as f32;
                }
            }
        }

        for &(fmt, kv_row_bytes, kv_scales_offset, k_buf, v_buf, tol) in &[
            (
                KvFormat::Fp32,
                t_kv_dim * 4,
                0usize,
                &t_k_f32,
                &t_v_f32,
                2.0e-4f32,
            ),
            (
                KvFormat::Bf16,
                bf16_rb,
                0usize,
                &t_k_bf16,
                &t_v_bf16,
                3.0e-3f32,
            ),
            (KvFormat::Int8, i8_rb, i8_sc, &t_k_i8, &t_v_i8, 6.0e-3f32),
        ] {
            let shape = BlockSparseGqaDirectShape::new(
                t_tokens,
                t_q_heads,
                t_kv_heads,
                t_hd,
                t_topk,
                t_blk_sz,
                t_cache_len,
                fmt,
                kv_row_bytes,
                kv_scales_offset,
                t_scale,
            )
            .map_err(|e| gpu_err("tree_buf.shape", e))?;
            let enc = device.encode().map_err(|e| gpu_err("encode tree_buf", e))?;
            encode_block_sparse_gqa_tree_buf_direct(
                &enc,
                shape,
                tree_base,
                &mask_buf,
                anc_offset,
                &t_q_buf,
                k_buf,
                v_buf,
                &t_blk_buf,
                &t_qe_buf,
                &t_out_buf,
                &t_part_buf,
                &t_meta_buf,
                max_slots,
            )
            .map_err(|e| gpu_err("block_sparse_gqa_tree_buf_direct", e))?;
            enc.finish().map_err(|e| gpu_err("finish tree_buf", e))?;
            let mut got = read_f32_vec(&t_out_buf, t_q.len())?;
            let (ag, rg) = check_parity(
                &format!("block_sparse_gqa_tree_buf({fmt:?})"),
                &reference,
                &mut got,
                tol,
                tol,
                false,
            )?;
            worst_abs = worst_abs.max(ag);
            worst_rel = worst_rel.max(rg);
            cases += 1;
        }
    }

    // 13. Long-context `block_indexer_topk_i32` (`avail = 12_347`, `topk = 1024`,
    //     unaligned `num_blocks`) + exact tie-breaking against CPU reference,
    //     verifying `packed_uint4` scan + SIMD-register bitonic sort.
    {
        for &(tokens, num_blocks, topk_blocks, all_equal) in &[
            (4usize, 12_347usize, 1024usize, false),
            (2usize, 9_001usize, 512usize, true),
        ] {
            let scores = if all_equal {
                vec![1.5f32; tokens * num_blocks]
            } else {
                prng_f32(tokens * num_blocks, 0xA413_0001 ^ (num_blocks as u64), 4.0)
            };
            let query_offset = num_blocks * 4;
            let shape =
                BlockIndexerTopkShape::new(tokens, num_blocks, topk_blocks, 4, query_offset, false)
                    .map_err(|e| gpu_err("topk_long.shape", e))?;
            let sc_buf = device
                .buffer_from_bytes(&f32_bytes(&scores))
                .map_err(|e| gpu_err("topk_long.scores", e))?;
            let idx_buf = device
                .buffer(tokens * topk_blocks * 4)
                .map_err(|e| gpu_err("topk_long.idx", e))?;
            let qe_buf = device
                .buffer(tokens * 4)
                .map_err(|e| gpu_err("topk_long.qe", e))?;

            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode topk_long", e))?;
            encode_block_indexer_topk(&enc, shape, &sc_buf, &idx_buf, &qe_buf)
                .map_err(|e| gpu_err("block_indexer_topk", e))?;
            enc.finish().map_err(|e| gpu_err("finish topk_long", e))?;

            let got_bytes = idx_buf
                .read_range(0, tokens * topk_blocks * 4)
                .map_err(|e| gpu_err("read got_idx", e))?;
            let got_idx: Vec<i32> = got_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            for t in 0..tokens {
                let row = &scores[t * num_blocks..(t + 1) * num_blocks];
                let mut pairs: Vec<(f32, i32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (v, i as i32))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut expected: Vec<i32> = pairs[..topk_blocks].iter().map(|&(_, i)| i).collect();
                expected.sort_unstable();
                let got_tok = &got_idx[t * topk_blocks..(t + 1) * topk_blocks];
                if got_tok != expected.as_slice() {
                    return Err(format!(
                        "block_indexer_topk_i32 long-context mismatch (t={t}, num_blocks={num_blocks}, all_equal={all_equal})"
                    ));
                }
            }
            cases += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

/// Dedicated verification and negative-control suite for GPU SplitMix64 n-gram
/// hashing (`ngram_hash_splitmix64_u32`) and 2-buffer SoA raw Q4G64 row-cache
/// gather (`row_cache_gather_q4g64_f32`, BF16/F16 scales + OOB sentinel guard).
pub(super) fn verify_ngram_row_cache(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-5;
    const TOL_REL: f32 = 1.0e-5;

    fn f32_to_f16_bits(v: f32) -> u16 {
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
    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as i32;
        let mant = (h & 0x03FF) as u32;
        if exp == 0 {
            f32::from_bits(sign)
        } else {
            f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
        }
    }

    let device = open_device(&[
        NGRAM_HASH_SPLITMIX64_U32_KERNEL,
        ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
    ])?;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // 1. ngram_hash_splitmix64_u32 (linear + tree + EOS reset + packing)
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

    let tokens = [11u32, 22, eos as u32, 44, 55, 66];
    let parents = [-1i32, 0, 0, 1, 2, 3];
    let prior = [901i64, 902];
    let ngram_heads = 8usize;
    let tok_bytes: Vec<u8> = tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tok_buf = device
        .buffer_from_bytes(&tok_bytes)
        .map_err(|e| gpu_err("ngram_row_cache.tok", e))?;
    let par_buf = device
        .buffer_from_bytes(&i32_bytes(&parents))
        .map_err(|e| gpu_err("ngram_row_cache.par", e))?;
    let out_rows = device
        .buffer(tokens.len() * ngram_heads * 8)
        .map_err(|e| gpu_err("ngram_row_cache.out_rows", e))?;
    let out_packed = device
        .buffer(tokens.len() * 4)
        .map_err(|e| gpu_err("ngram_row_cache.out_packed", e))?;

    for &use_tree in &[false, true] {
        let shape = NgramHashShape {
            ngram_size: 3,
            heads_per_ngram: 4,
            ngram_heads,
            eos_token_id: eos,
            layer_multipliers: mults.clone(),
            head_vocab_sizes: sizes.clone(),
            head_offsets: offsets.clone(),
            use_tree_parents: use_tree,
            pack_tokens: true,
        };
        let descs = vec![NgramHashLaneDesc::new(0, 0, tokens.len(), &prior)
            .map_err(|e| gpu_err("ngram_row_cache.desc", e))?];
        let enc = device
            .encode()
            .map_err(|e| gpu_err("ngram_row_cache.enc", e))?;
        encode_ngram_hash_splitmix64_u32(
            &enc,
            &shape,
            &descs,
            &tok_buf,
            use_tree.then_some(&par_buf),
            &out_rows,
            Some(&out_packed),
        )
        .map_err(|e| gpu_err("ngram_hash_splitmix64_u32", e))?;
        enc.finish()
            .map_err(|e| gpu_err("ngram_row_cache.finish", e))?;

        let raw = out_rows.read_bytes();
        let mut ref_vals = Vec::with_capacity(tokens.len() * ngram_heads * 2);
        let mut got_vals = Vec::with_capacity(tokens.len() * ngram_heads * 2);
        for (ti, &tok) in tokens.iter().enumerate() {
            let mut window = [eos; 3];
            window[0] = i64::from(tok);
            let mut cur = if use_tree { parents[ti] } else { ti as i32 - 1 };
            let mut past = 0usize;
            for slot in &mut window[1..] {
                let t = if cur >= 0 {
                    let u = cur as usize;
                    let v = i64::from(tokens[u]);
                    cur = if use_tree { parents[u] } else { cur - 1 };
                    v
                } else {
                    past += 1;
                    if past <= 2 {
                        prior[2 - past]
                    } else {
                        eos
                    }
                };
                if t == eos {
                    break;
                }
                *slot = t;
            }
            for ngram in 2..=3 {
                let mut mixed = window[0].wrapping_mul(mults[0]);
                for s in 1..ngram {
                    mixed ^= window[s].wrapping_mul(mults[s]);
                }
                let hb = (ngram - 2) * 4;
                for g in 0..4 {
                    let h = hb + g;
                    let l = mixed.rem_euclid(sizes[h]) as u32;
                    let gl = (i64::from(l) + offsets[h]) as u32;
                    ref_vals.push(l as f32);
                    ref_vals.push(gl as f32);
                }
            }
        }
        for c in raw.as_chunks::<4>().0 {
            got_vals.push(u32::from_le_bytes(*c) as f32);
        }
        let (ag, rg) = check_parity(
            &format!("ngram_hash_splitmix64_u32(tree={use_tree})"),
            &ref_vals,
            &mut got_vals,
            0.0,
            0.0,
            false,
        )?;
        worst_abs = worst_abs.max(ag);
        worst_rel = worst_rel.max(rg);
        cases += 1;
    }

    // 2. row_cache_gather_q4g64_f32 (BF16 & F16 scales + OOB/sentinel safety + negative control)
    let row_width = 128usize;
    let allocated_slots = 4usize;
    let words_per_row = row_width / 8;
    let groups_per_row = row_width / 64;
    let packed_u32: Vec<u32> = (0..allocated_slots * words_per_row)
        .map(|i| {
            (i as u32)
                .wrapping_mul(0x2468_ACE1)
                .wrapping_add(0x1357_9BDF)
        })
        .collect();
    let slot_ids = [
        0u32,
        3,
        ROW_CACHE_SENTINEL_SLOT,
        1,
        allocated_slots as u32 + 7,
        2,
    ];
    let slot_buf = device
        .buffer_from_bytes(
            &slot_ids
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| gpu_err("row_cache.slots", e))?;
    let packed_buf = device
        .buffer_from_bytes(
            &packed_u32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| gpu_err("row_cache.packed", e))?;
    let out_f32 = device
        .buffer(slot_ids.len() * row_width * 4)
        .map_err(|e| gpu_err("row_cache.out", e))?;

    let mut inject = inject_perturbation;
    for &scale_dtype in &[RowCacheScaleDtype::Bf16, RowCacheScaleDtype::F16] {
        let mut meta_u16 = vec![0u16; allocated_slots * groups_per_row * 2];
        for s in 0..allocated_slots {
            for g in 0..groups_per_row {
                let sc = 0.0625f32 * ((s * groups_per_row + g + 1) as f32);
                let bi = -0.125f32 * ((s + g + 1) as f32);
                let (sb, bb) = match scale_dtype {
                    RowCacheScaleDtype::Bf16 => (bf16_bits(sc), bf16_bits(bi)),
                    RowCacheScaleDtype::F16 => (f32_to_f16_bits(sc), f32_to_f16_bits(bi)),
                };
                let idx = (s * groups_per_row + g) * 2;
                meta_u16[idx] = sb;
                meta_u16[idx + 1] = bb;
            }
        }
        let meta_buf = device
            .buffer_from_bytes(&u16_bytes(&meta_u16))
            .map_err(|e| gpu_err("row_cache.meta", e))?;
        let shape =
            RowCacheGatherQ4G64Shape::new(slot_ids.len(), row_width, allocated_slots, scale_dtype)
                .map_err(|e| gpu_err("row_cache.shape", e))?;
        let enc = device.encode().map_err(|e| gpu_err("row_cache.enc", e))?;
        encode_row_cache_gather_q4g64_f32(&enc, shape, &slot_buf, &packed_buf, &meta_buf, &out_f32)
            .map_err(|e| gpu_err("row_cache_gather_q4g64_f32", e))?;
        enc.finish().map_err(|e| gpu_err("row_cache.finish", e))?;

        let mut got = read_f32_vec(&out_f32, slot_ids.len() * row_width)?;
        let mut reference = vec![0.0f32; slot_ids.len() * row_width];
        for (r, &slot) in slot_ids.iter().enumerate() {
            if slot == ROW_CACHE_SENTINEL_SLOT || (slot as usize) >= allocated_slots {
                continue;
            }
            let s = slot as usize;
            for col in 0..row_width {
                let g = col / 64;
                let word = packed_u32[s * words_per_row + col / 8];
                let q = ((word >> ((col & 7) * 4)) & 0xF) as f32;
                let m = (s * groups_per_row + g) * 2;
                let (sc, bi) = match scale_dtype {
                    RowCacheScaleDtype::Bf16 => (
                        f32::from_bits((meta_u16[m] as u32) << 16),
                        f32::from_bits((meta_u16[m + 1] as u32) << 16),
                    ),
                    RowCacheScaleDtype::F16 => (
                        f16_bits_to_f32(meta_u16[m]),
                        f16_bits_to_f32(meta_u16[m + 1]),
                    ),
                };
                reference[r * row_width + col] = q.mul_add(sc, bi);
            }
        }
        let do_inject = inject;
        inject = false;
        let (ag, rg) = check_parity(
            &format!("row_cache_gather_q4g64_f32(dtype={scale_dtype:?})"),
            &reference,
            &mut got,
            TOL_ABS,
            TOL_REL,
            do_inject,
        )?;
        worst_abs = worst_abs.max(ag);
        worst_rel = worst_rel.max(rg);
        cases += 1;
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

fn read_f16_as_f32_vec(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * 2)
        .map_err(|e| gpu_err("read_f16_as_f32_vec", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
        .collect())
}

fn pack_q6_bytes(vals: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for c in vals.as_chunks::<4>().0 {
        let w: u32 = u32::from(c[0])
            | (u32::from(c[1]) << 6)
            | (u32::from(c[2]) << 12)
            | (u32::from(c[3]) << 18);
        out.push((w & 0xFF) as u8);
        out.push(((w >> 8) & 0xFF) as u8);
        out.push(((w >> 16) & 0xFF) as u8);
    }
    out
}

/// Verify shipped Apple Silicon Metal kernels for mixed-precision (`Q6G64`/`Q8G64`)
/// small-M & prefill hyper-connections, fused `Q6G64` `gate+up+SwiGLU -> raw FP16`,
/// and multi-lane separate-FP32 GDN deferred prep + raw-FP16 output gating:
/// - `gdn_norm_sigmoid_to_f16`
/// - `gdn_deferred_prep_f32_batched8_f32`
/// - `hc_inject_scale_add_rmsnorm_f16`
/// - `q8_matmul_sg_tensor_m16_sk8_part`
/// - `hc_split_silu_inject_to_f16`
/// - `hc_up_gated_mix_q8_g64_m16` (decode `M = 14` and 2D-tiled prefill `M = 35`)
/// - `q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` (aligned & unaligned `N`)
pub(super) fn verify_q6_q8_small_m_and_gdn_f32(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    use metal::nn::gated_hc::{
        encode_gdn_deferred_prep_f32_batched8, encode_gdn_norm_sigmoid_f32,
        encode_gdn_norm_sigmoid_to_f16, encode_hc_inject_scale_add_rmsnorm_f16,
        encode_hc_split_silu_inject_to_f16_splitk, HcInjectRmsNormShape,
    };
    use metal::nn::moe::{
        encode_hc_up_gated_mix_q8_g64_m16,
        encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16,
        encode_q8_matmul_sg_tensor_m16_sk8_part, HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    };
    use metal::nn::{encode_f32_to_f16, q4_tensor_padded_rows};

    const TOL_ABS: f32 = 8e-3;
    const TOL_REL: f32 = 8e-3;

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
    let device = open_device(&kernels)?;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;
    let inject = inject_perturbation;

    // 1. `gdn_norm_sigmoid_to_f16` vs `gdn_norm_sigmoid_f32` + `f32_to_f16`.
    {
        let rows = 14usize;
        let hv = 8usize;
        let dv = 128usize;
        let cols = hv * dv;
        let delta = prng_f32(rows * cols, 0x9101, 0.8);
        let z = prng_f32(rows * cols, 0x9102, 0.8);
        let nw = prng_f32(dv, 0x9103, 0.5);
        let delta_b = device
            .buffer_from_bytes(&f32_bytes(&delta))
            .map_err(|e| gpu_err("gdn_norm_f16.delta", e))?;
        let z_b = device
            .buffer_from_bytes(&f32_bytes(&z))
            .map_err(|e| gpu_err("gdn_norm_f16.z", e))?;
        let nw_b = device
            .buffer_from_bytes(&f32_bytes(&nw))
            .map_err(|e| gpu_err("gdn_norm_f16.nw", e))?;
        let out_f32 = device
            .buffer(rows * cols * 4)
            .map_err(|e| gpu_err("gdn_norm_f16.out_f32", e))?;
        let ref_f16 = device
            .buffer(q4_tensor_padded_rows(rows) * cols * 2)
            .map_err(|e| gpu_err("gdn_norm_f16.ref_f16", e))?;
        let got_f16 = device
            .buffer(rows * cols * 2)
            .map_err(|e| gpu_err("gdn_norm_f16.got_f16", e))?;

        let enc = device
            .encode()
            .map_err(|e| gpu_err("gdn_norm_f16.enc", e))?;
        encode_gdn_norm_sigmoid_f32(
            &enc, rows, hv, dv, 1e-6, &delta_b, &z_b, None, &nw_b, &out_f32,
        )
        .map_err(|e| gpu_err("gdn_norm_sigmoid_f32", e))?;
        encode_f32_to_f16(&enc, &out_f32, &ref_f16, rows, cols)
            .map_err(|e| gpu_err("f32_to_f16", e))?;
        encode_gdn_norm_sigmoid_to_f16(
            &enc, rows, hv, dv, 1e-6, &delta_b, &z_b, None, &nw_b, &got_f16,
        )
        .map_err(|e| gpu_err("gdn_norm_sigmoid_to_f16", e))?;
        enc.finish()
            .map_err(|e| gpu_err("gdn_norm_f16.finish", e))?;

        let ref_vals = read_f16_as_f32_vec(&ref_f16, rows * cols)?;
        let mut got_vals = read_f16_as_f32_vec(&got_f16, rows * cols)?;
        let (ag, rg) = check_parity(
            "gdn_norm_sigmoid_to_f16",
            &ref_vals,
            &mut got_vals,
            1e-3,
            1e-3,
            inject,
        )?;
        worst_abs = worst_abs.max(ag);
        worst_rel = worst_rel.max(rg);
        cases += 1;
    }

    // 2. `gdn_deferred_prep_f32_batched8_f32` vs `gdn_deferred_prep_bf16_batched8_f32` (2 lanes).
    {
        let conv_dim = 1024usize;
        let hk = 2usize;
        let dk = 128usize;
        let hv = 4usize;
        let cap_rows = 16usize;
        let rows0 = 7usize;
        let rows1 = 6usize;
        let total_rows = rows0 + rows1;
        let z_cols = 512usize;
        let qzba_stride = conv_dim + z_cols + 2 * hv;

        let qkv_raw: Vec<f32> = prng_f32(total_rows * conv_dim, 0x9201, 0.7)
            .into_iter()
            .map(|v| bf16_to_f32(bf16_rne_bits(v)))
            .collect();
        let a_raw: Vec<f32> = prng_f32(total_rows * hv, 0x9202, 0.7)
            .into_iter()
            .map(|v| bf16_to_f32(bf16_rne_bits(v)))
            .collect();
        let b_raw: Vec<f32> = prng_f32(total_rows * hv, 0x9203, 0.7)
            .into_iter()
            .map(|v| bf16_to_f32(bf16_rne_bits(v)))
            .collect();
        let mut qzba_bf16 = vec![0u16; total_rows * qzba_stride];
        for r in 0..total_rows {
            let base = r * qzba_stride;
            for c in 0..conv_dim {
                qzba_bf16[base + c] = bf16_rne_bits(qkv_raw[r * conv_dim + c]);
            }
            for h in 0..hv {
                qzba_bf16[base + conv_dim + z_cols + h] = bf16_rne_bits(b_raw[r * hv + h]);
                qzba_bf16[base + conv_dim + z_cols + hv + h] = bf16_rne_bits(a_raw[r * hv + h]);
            }
        }
        let cw_bf16: Vec<u16> = prng_f32(conv_dim * 4, 0x9204, 0.5)
            .into_iter()
            .map(bf16_rne_bits)
            .collect();
        let a_log = prng_f32(hv, 0x9205, 0.5);
        let dt_bias = prng_f32(hv, 0x9206, 0.5);
        let slab_floats = gdn_deferred_slab_bytes(cap_rows, conv_dim, hv) / 4;
        let init_cs0 = prng_f32(3 * conv_dim, 0x9207, 0.5);
        let init_cs1 = prng_f32(3 * conv_dim, 0x9208, 0.5);
        let init_slab0 = prng_f32(slab_floats, 0x9209, 0.5);
        let init_slab1 = prng_f32(slab_floats, 0x920a, 0.5);

        let qkv_b = device
            .buffer_from_bytes(&f32_bytes(&qkv_raw))
            .map_err(|e| gpu_err("gdn_f32.qkv", e))?;
        let a_b = device
            .buffer_from_bytes(&f32_bytes(&a_raw))
            .map_err(|e| gpu_err("gdn_f32.a", e))?;
        let b_b = device
            .buffer_from_bytes(&f32_bytes(&b_raw))
            .map_err(|e| gpu_err("gdn_f32.b", e))?;
        let qzba_b = device
            .buffer_from_bytes(&u16_bytes(&qzba_bf16))
            .map_err(|e| gpu_err("gdn_f32.qzba", e))?;
        let cw_b = device
            .buffer_from_bytes(&u16_bytes(&cw_bf16))
            .map_err(|e| gpu_err("gdn_f32.cw", e))?;
        let alog_b = device
            .buffer_from_bytes(&f32_bytes(&a_log))
            .map_err(|e| gpu_err("gdn_f32.alog", e))?;
        let dt_b = device
            .buffer_from_bytes(&f32_bytes(&dt_bias))
            .map_err(|e| gpu_err("gdn_f32.dt", e))?;
        let dummy_rec = device
            .buffer(64)
            .map_err(|e| gpu_err("gdn_f32.dummy_rec", e))?;

        let cs0_ref = device
            .buffer_from_bytes(&f32_bytes(&init_cs0))
            .map_err(|e| gpu_err("gdn_f32.cs0_ref", e))?;
        let cs1_ref = device
            .buffer_from_bytes(&f32_bytes(&init_cs1))
            .map_err(|e| gpu_err("gdn_f32.cs1_ref", e))?;
        let slab0_ref = device
            .buffer_from_bytes(&f32_bytes(&init_slab0))
            .map_err(|e| gpu_err("gdn_f32.slab0_ref", e))?;
        let slab1_ref = device
            .buffer_from_bytes(&f32_bytes(&init_slab1))
            .map_err(|e| gpu_err("gdn_f32.slab1_ref", e))?;
        let cs0_got = device
            .buffer_from_bytes(&f32_bytes(&init_cs0))
            .map_err(|e| gpu_err("gdn_f32.cs0_got", e))?;
        let cs1_got = device
            .buffer_from_bytes(&f32_bytes(&init_cs1))
            .map_err(|e| gpu_err("gdn_f32.cs1_got", e))?;
        let slab0_got = device
            .buffer_from_bytes(&f32_bytes(&init_slab0))
            .map_err(|e| gpu_err("gdn_f32.slab0_got", e))?;
        let slab1_got = device
            .buffer_from_bytes(&f32_bytes(&init_slab1))
            .map_err(|e| gpu_err("gdn_f32.slab1_got", e))?;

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

        let enc = device.encode().map_err(|e| gpu_err("gdn_f32.enc", e))?;
        encode_gdn_deferred_prep_bf16_batched8(
            &enc, &lanes_ref, total_rows, conv_dim, z_cols, hv, hk, dk, &qzba_b, &cw_b, &alog_b,
            &dt_b,
        )
        .map_err(|e| gpu_err("gdn_deferred_prep_bf16_batched8", e))?;
        encode_gdn_deferred_prep_f32_batched8(
            &enc, &lanes_got, total_rows, conv_dim, hv, hk, dk, &qkv_b, &a_b, &b_b, &cw_b, &alog_b,
            &dt_b,
        )
        .map_err(|e| gpu_err("gdn_deferred_prep_f32_batched8", e))?;
        enc.finish().map_err(|e| gpu_err("gdn_f32.finish", e))?;

        for (label, r_buf, g_buf, cnt) in [
            ("gdn_f32.cs0", &cs0_ref, &cs0_got, 3 * conv_dim),
            ("gdn_f32.cs1", &cs1_ref, &cs1_got, 3 * conv_dim),
            ("gdn_f32.slab0", &slab0_ref, &slab0_got, slab_floats),
            ("gdn_f32.slab1", &slab1_ref, &slab1_got, slab_floats),
        ] {
            let rv = read_f32_vec(r_buf, cnt)?;
            let mut gv = read_f32_vec(g_buf, cnt)?;
            let (ag, rg) = check_parity(label, &rv, &mut gv, 1e-5, 1e-5, false)?;
            worst_abs = worst_abs.max(ag);
            worst_rel = worst_rel.max(rg);
            cases += 1;
        }
    }

    // 3. Apple10 Metal 4 TensorOps kernels: Q8 HC chain (decode M=14 & prefill M=35) +
    //    fused Q6 gate+up+SwiGLU -> raw FP16 (`M = 1, 14, 16`, aligned & unaligned `N`).
    if device
        .max_threads_per_threadgroup(Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL)
        .is_some()
        && device
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
            .is_some()
        && device
            .max_threads_per_threadgroup(Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL)
            .is_some()
    {
        // 3a. End-to-end Q8 HC Fast Path 2b (`M = 14`, `k_splits = 8`, `N = 260` unaligned).
        {
            let rows = 14usize;
            let hc_count = 4usize;
            let hidden = 256usize;
            let hc_hidden = hc_count * hidden;
            let lowrank = 256usize;
            let down_out = lowrank + hc_count;
            let inv_scale = 0.25f32;
            let eps = 1e-6f32;

            let hyper = prng_f32(rows * hc_hidden, 0x9301, 0.6);
            let branch = prng_f32(rows * hidden, 0x9302, 0.5);
            let inj_in = prng_f32(rows * hc_count, 0x9303, 0.5);
            let norm_w: Vec<f32> = prng_f32(hc_hidden, 0x9304, 0.1)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();

            let mut cpu_normed = vec![0.0f32; rows * hc_hidden];
            for r in 0..rows {
                for s in 0..hc_count {
                    let w = f64::from(inj_in[r * hc_count + s]);
                    let mut h_stream = vec![0.0f64; hidden];
                    let mut sq = 0.0f64;
                    for d in 0..hidden {
                        let idx = s * hidden + d;
                        let v = f64::from(hyper[r * hc_hidden + idx])
                            + f64::from(branch[r * hidden + d]) * w;
                        h_stream[d] = v;
                        sq += v * v;
                    }
                    let inv_rms = 1.0 / (sq / (hidden as f64) + f64::from(eps)).sqrt();
                    for (d, &hv) in h_stream.iter().enumerate() {
                        let idx = s * hidden + d;
                        cpu_normed[r * hc_hidden + idx] =
                            (hv * inv_rms * f64::from(norm_w[idx])) as f32;
                    }
                }
            }

            let q8_down: Vec<u8> = (0..down_out * hc_hidden)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % 256) as u8)
                .collect();
            let down_groups = hc_hidden / 64;
            let down_scales: Vec<u16> = prng_f32(down_out * down_groups, 0x9305, 0.004)
                .into_iter()
                .map(|v| bf16_rne_bits(v.abs() + 1e-4))
                .collect();
            let down_biases: Vec<u16> = prng_f32(down_out * down_groups, 0x9306, 0.02)
                .into_iter()
                .map(bf16_rne_bits)
                .collect();

            let mut cpu_down = vec![0.0f64; rows * lowrank];
            let mut cpu_inj = vec![0.0f32; rows * hc_count];
            for r in 0..rows {
                for c in 0..down_out {
                    let mut acc = 0.0f64;
                    for g in 0..down_groups {
                        let s = f64::from(bf16_to_f32(down_scales[c * down_groups + g]));
                        let b = f64::from(bf16_to_f32(down_biases[c * down_groups + g]));
                        for j in 0..64 {
                            let k = g * 64 + j;
                            acc += f64::from(cpu_normed[r * hc_hidden + k])
                                * (f64::from(q8_down[c * hc_hidden + k]) * s + b);
                        }
                    }
                    let scaled = acc * f64::from(inv_scale);
                    if c < lowrank {
                        cpu_down[r * lowrank + c] = silu_f64(scaled);
                    } else {
                        cpu_inj[r * hc_count + (c - lowrank)] = (2.0 * sigmoid_f64(scaled)) as f32;
                    }
                }
            }

            let q8_up: Vec<u8> = (0..hc_hidden * lowrank)
                .map(|i| ((i.wrapping_mul(53).wrapping_add(7)) % 256) as u8)
                .collect();
            let up_groups = lowrank / 64;
            let up_scales: Vec<u16> = prng_f32(hc_hidden * up_groups, 0x9307, 0.004)
                .into_iter()
                .map(|v| bf16_rne_bits(v.abs() + 1e-4))
                .collect();
            let up_biases: Vec<u16> = prng_f32(hc_hidden * up_groups, 0x9308, 0.02)
                .into_iter()
                .map(bf16_rne_bits)
                .collect();
            let mut cpu_mixed = vec![0.0f32; rows * hidden];
            for r in 0..rows {
                for d in 0..hidden {
                    let mut acc = 0.0f64;
                    for s in 0..hc_count {
                        let rw = s * hidden + d;
                        let mut u = 0.0f64;
                        for g in 0..up_groups {
                            let sc = f64::from(bf16_to_f32(up_scales[rw * up_groups + g]));
                            let bi = f64::from(bf16_to_f32(up_biases[rw * up_groups + g]));
                            for j in 0..64 {
                                let k = g * 64 + j;
                                u += cpu_down[r * lowrank + k]
                                    * (f64::from(q8_up[rw * lowrank + k]) * sc + bi);
                            }
                        }
                        acc += sigmoid_f64(u) * f64::from(cpu_normed[r * hc_hidden + rw]);
                    }
                    cpu_mixed[r * hidden + d] = (acc * f64::from(inv_scale)) as f32;
                }
            }

            let hyper_b = device
                .buffer_from_bytes(&f32_bytes(&hyper))
                .map_err(|e| gpu_err("q8_hc.hyper", e))?;
            let branch_b = device
                .buffer_from_bytes(&f32_bytes(&branch))
                .map_err(|e| gpu_err("q8_hc.branch", e))?;
            let inj_in_b = device
                .buffer_from_bytes(&f32_bytes(&inj_in))
                .map_err(|e| gpu_err("q8_hc.inj_in", e))?;
            let norm_w_b = device
                .buffer_from_bytes(&f32_bytes(&norm_w))
                .map_err(|e| gpu_err("q8_hc.norm_w", e))?;
            let hyper_out_b = device
                .buffer(rows * hc_hidden * 4)
                .map_err(|e| gpu_err("q8_hc.hyper_out", e))?;
            let normed_b = device
                .buffer(rows * hc_hidden * 4)
                .map_err(|e| gpu_err("q8_hc.normed", e))?;
            let normed_f16_b = device
                .buffer(rows * hc_hidden * 2)
                .map_err(|e| gpu_err("q8_hc.normed_f16", e))?;
            let q8_down_b = device
                .buffer_from_bytes(&q8_down)
                .map_err(|e| gpu_err("q8_hc.down_w", e))?;
            let down_s_b = device
                .buffer_from_bytes(&u16_bytes(&down_scales))
                .map_err(|e| gpu_err("q8_hc.down_s", e))?;
            let down_b_b = device
                .buffer_from_bytes(&u16_bytes(&down_biases))
                .map_err(|e| gpu_err("q8_hc.down_b", e))?;
            let part_b = device
                .buffer(8 * rows * down_out * 4)
                .map_err(|e| gpu_err("q8_hc.part", e))?;
            let down_f16_b = device
                .buffer(rows * lowrank * 2)
                .map_err(|e| gpu_err("q8_hc.down_f16", e))?;
            let inj_out_b = device
                .buffer(rows * hc_count * 4)
                .map_err(|e| gpu_err("q8_hc.inj_out", e))?;
            let q8_up_b = device
                .buffer_from_bytes(&q8_up)
                .map_err(|e| gpu_err("q8_hc.up_w", e))?;
            let up_s_b = device
                .buffer_from_bytes(&u16_bytes(&up_scales))
                .map_err(|e| gpu_err("q8_hc.up_s", e))?;
            let up_b_b = device
                .buffer_from_bytes(&u16_bytes(&up_biases))
                .map_err(|e| gpu_err("q8_hc.up_b", e))?;
            let mixed_b = device
                .buffer(rows * hidden * 4)
                .map_err(|e| gpu_err("q8_hc.mixed", e))?;
            let mixed_f16_b = device
                .buffer(rows * hidden * 2)
                .map_err(|e| gpu_err("q8_hc.mixed_f16", e))?;

            let enc = device.encode().map_err(|e| gpu_err("q8_hc.enc", e))?;
            encode_hc_inject_scale_add_rmsnorm_f16(
                &enc,
                HcInjectRmsNormShape::new(rows, hc_count, hidden, eps)
                    .map_err(|e| gpu_err("q8_hc.shape", e))?,
                &hyper_b,
                &branch_b,
                &inj_in_b,
                &norm_w_b,
                &hyper_out_b,
                &normed_b,
                &normed_f16_b,
            )
            .map_err(|e| gpu_err("hc_inject_scale_add_rmsnorm_f16", e))?;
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
            .map_err(|e| gpu_err("q8_matmul_sg_tensor_m16_sk8_part", e))?;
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
            .map_err(|e| gpu_err("hc_split_silu_inject_to_f16", e))?;
            encode_hc_up_gated_mix_q8_g64_m16(
                &enc,
                rows,
                hidden,
                lowrank,
                inv_scale,
                &down_f16_b,
                &q8_up_b,
                &up_s_b,
                &up_b_b,
                &normed_b,
                &mixed_b,
                Some(&mixed_f16_b),
            )
            .map_err(|e| gpu_err("hc_up_gated_mix_q8_g64_m16", e))?;
            enc.finish().map_err(|e| gpu_err("q8_hc.finish", e))?;

            let mut got_inj = read_f32_vec(&inj_out_b, rows * hc_count)?;
            let mut got_mixed = read_f32_vec(&mixed_b, rows * hidden)?;
            let mut got_mixed_f16 = read_f16_as_f32_vec(&mixed_f16_b, rows * hidden)?;
            for (label, rv, gv) in [
                ("q8_hc.inject_out", &cpu_inj, &mut got_inj),
                ("q8_hc.mixed_out", &cpu_mixed, &mut got_mixed),
                ("q8_hc.mixed_half", &cpu_mixed, &mut got_mixed_f16),
            ] {
                let (ag, rg) = check_parity(label, rv, gv, TOL_ABS, TOL_REL, false)?;
                worst_abs = worst_abs.max(ag);
                worst_rel = worst_rel.max(rg);
                cases += 1;
            }
        }

        // 3b. 2D-tiled prefill `hc_up_gated_mix_q8_g64_m16` (`M = 35`, spans 3 `BM=16` tiles).
        {
            let rows = 35usize;
            let hc_count = 4usize;
            let hidden = 128usize;
            let hc_hidden = hc_count * hidden;
            let lowrank = 128usize;
            let up_groups = lowrank / 64;
            let down_x = prng_f32(rows * lowrank, 0x9401, 0.5);
            let normed_x = prng_f32(rows * hc_hidden, 0x9402, 0.5);
            let q8_up: Vec<u8> = (0..hc_hidden * lowrank)
                .map(|i| ((i.wrapping_mul(47).wrapping_add(19)) % 256) as u8)
                .collect();
            let up_scales: Vec<u16> = prng_f32(hc_hidden * up_groups, 0x9403, 0.005)
                .into_iter()
                .map(|v| bf16_rne_bits(v.abs() + 1e-4))
                .collect();
            let up_biases: Vec<u16> = prng_f32(hc_hidden * up_groups, 0x9404, 0.02)
                .into_iter()
                .map(bf16_rne_bits)
                .collect();
            let mut cpu_mixed = vec![0.0f32; rows * hidden];
            for r in 0..rows {
                for d in 0..hidden {
                    let mut acc = 0.0f64;
                    for s in 0..hc_count {
                        let rw = s * hidden + d;
                        let mut u = 0.0f64;
                        for g in 0..up_groups {
                            let sc = f64::from(bf16_to_f32(up_scales[rw * up_groups + g]));
                            let bi = f64::from(bf16_to_f32(up_biases[rw * up_groups + g]));
                            for j in 0..64 {
                                let k = g * 64 + j;
                                u += f64::from(down_x[r * lowrank + k])
                                    * (f64::from(q8_up[rw * lowrank + k]) * sc + bi);
                            }
                        }
                        acc += sigmoid_f64(u) * f64::from(normed_x[r * hc_hidden + rw]);
                    }
                    cpu_mixed[r * hidden + d] = (acc * 0.25) as f32;
                }
            }
            let down_b = device
                .buffer_from_bytes(&f32_bytes(&down_x))
                .map_err(|e| gpu_err("q8_hc_pf.down", e))?;
            let down_f16 = device
                .buffer(q4_tensor_padded_rows(rows) * lowrank * 2)
                .map_err(|e| gpu_err("q8_hc_pf.down_f16", e))?;
            let normed_b = device
                .buffer_from_bytes(&f32_bytes(&normed_x))
                .map_err(|e| gpu_err("q8_hc_pf.normed", e))?;
            let q8_up_b = device
                .buffer_from_bytes(&q8_up)
                .map_err(|e| gpu_err("q8_hc_pf.up_w", e))?;
            let up_s_b = device
                .buffer_from_bytes(&u16_bytes(&up_scales))
                .map_err(|e| gpu_err("q8_hc_pf.up_s", e))?;
            let up_b_b = device
                .buffer_from_bytes(&u16_bytes(&up_biases))
                .map_err(|e| gpu_err("q8_hc_pf.up_b", e))?;
            let mixed_b = device
                .buffer(rows * hidden * 4)
                .map_err(|e| gpu_err("q8_hc_pf.mixed", e))?;

            let enc = device.encode().map_err(|e| gpu_err("q8_hc_pf.enc", e))?;
            encode_f32_to_f16(&enc, &down_b, &down_f16, rows, lowrank)
                .map_err(|e| gpu_err("q8_hc_pf.f32_to_f16", e))?;
            encode_hc_up_gated_mix_q8_g64_m16(
                &enc, rows, hidden, lowrank, 0.25, &down_f16, &q8_up_b, &up_s_b, &up_b_b,
                &normed_b, &mixed_b, None,
            )
            .map_err(|e| gpu_err("hc_up_gated_mix_q8_g64_m16(prefill)", e))?;
            enc.finish().map_err(|e| gpu_err("q8_hc_pf.finish", e))?;

            let mut got_mixed = read_f32_vec(&mixed_b, rows * hidden)?;
            let (ag, rg) = check_parity(
                "hc_up_gated_mix_q8_g64_m16(M=35)",
                &cpu_mixed,
                &mut got_mixed,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ag);
            worst_rel = worst_rel.max(rg);
            cases += 1;
        }

        // 3c. `q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` (aligned & unaligned N).
        for &(m, n, k) in &[
            (1usize, 512usize, 1024usize),
            (14, 130, 1024),
            (16, 512, 2048),
        ] {
            let x = prng_f32(m * k, 0x9501 + m as u64, 0.5);
            let groups = k / 64;
            let q6_g: Vec<u8> = (0..n * k)
                .map(|i| ((i.wrapping_mul(29).wrapping_add(5)) % 64) as u8)
                .collect();
            let q6_u: Vec<u8> = (0..n * k)
                .map(|i| ((i.wrapping_mul(41).wrapping_add(11)) % 64) as u8)
                .collect();
            let gs: Vec<u16> = prng_f32(n * groups, 0x9502 + n as u64, 0.008)
                .into_iter()
                .map(|v| bf16_rne_bits(v.abs() + 1e-4))
                .collect();
            let gb: Vec<u16> = prng_f32(n * groups, 0x9503 + n as u64, 0.02)
                .into_iter()
                .map(bf16_rne_bits)
                .collect();
            let us: Vec<u16> = prng_f32(n * groups, 0x9504 + n as u64, 0.008)
                .into_iter()
                .map(|v| bf16_rne_bits(v.abs() + 1e-4))
                .collect();
            let ub: Vec<u16> = prng_f32(n * groups, 0x9505 + n as u64, 0.02)
                .into_iter()
                .map(bf16_rne_bits)
                .collect();

            let mut cpu_y = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut ag = 0.0f64;
                    let mut au = 0.0f64;
                    for g in 0..groups {
                        let s_g = f64::from(bf16_to_f32(gs[c * groups + g]));
                        let b_g = f64::from(bf16_to_f32(gb[c * groups + g]));
                        let s_u = f64::from(bf16_to_f32(us[c * groups + g]));
                        let b_u = f64::from(bf16_to_f32(ub[c * groups + g]));
                        for j in 0..64 {
                            let ki = g * 64 + j;
                            let xv = f64::from(x[r * k + ki]);
                            ag += xv * (f64::from(q6_g[c * k + ki]) * s_g + b_g);
                            au += xv * (f64::from(q6_u[c * k + ki]) * s_u + b_u);
                        }
                    }
                    cpu_y[r * n + c] = (silu_f64(ag) * au) as f32;
                }
            }

            let x_b = device
                .buffer_from_bytes(&f32_bytes(&x))
                .map_err(|e| gpu_err("q6_gu.x", e))?;
            let x_f16 = device
                .buffer(q4_tensor_padded_rows(m) * k * 2)
                .map_err(|e| gpu_err("q6_gu.x_f16", e))?;
            let gp_b = device
                .buffer_from_bytes(&pack_q6_bytes(&q6_g))
                .map_err(|e| gpu_err("q6_gu.gp", e))?;
            let gs_b = device
                .buffer_from_bytes(&u16_bytes(&gs))
                .map_err(|e| gpu_err("q6_gu.gs", e))?;
            let gb_b = device
                .buffer_from_bytes(&u16_bytes(&gb))
                .map_err(|e| gpu_err("q6_gu.gb", e))?;
            let up_b = device
                .buffer_from_bytes(&pack_q6_bytes(&q6_u))
                .map_err(|e| gpu_err("q6_gu.up", e))?;
            let us_b = device
                .buffer_from_bytes(&u16_bytes(&us))
                .map_err(|e| gpu_err("q6_gu.us", e))?;
            let ub_b = device
                .buffer_from_bytes(&u16_bytes(&ub))
                .map_err(|e| gpu_err("q6_gu.ub", e))?;
            let out_f16 = device
                .buffer(m * n * 2)
                .map_err(|e| gpu_err("q6_gu.out", e))?;

            let enc = device.encode().map_err(|e| gpu_err("q6_gu.enc", e))?;
            encode_f32_to_f16(&enc, &x_b, &x_f16, m, k)
                .map_err(|e| gpu_err("q6_gu.f32_to_f16", e))?;
            encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16(
                &enc, m, n, k, &x_f16, &gp_b, &gs_b, &gb_b, &up_b, &us_b, &ub_b, &out_f16,
            )
            .map_err(|e| gpu_err("q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16", e))?;
            enc.finish().map_err(|e| gpu_err("q6_gu.finish", e))?;

            let mut got_y = read_f16_as_f32_vec(&out_f16, m * n)?;
            let (ag, rg) = check_parity(
                &format!("q6_matmul_gate_up_swiglu({m}x{n}x{k})"),
                &cpu_y,
                &mut got_y,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ag);
            worst_rel = worst_rel.max(rg);
            cases += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}
