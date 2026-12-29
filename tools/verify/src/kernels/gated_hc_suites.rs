//! Dedicated GPU verification suite and negative control for model-agnostic
//! grouped RMSNorm, gated multi-stream hyper-connections, signed-sqrt
//! broadcast gating, dilated causal depthwise Conv1d + SiLU, scalar-gated
//! residual add, and compressed block-sparse GQA attention
//! (`nn_gated_hc.metal`).

use metal::kv_pool::KvFormat;
use metal::nn::gated_hc::{
    block_sparse_r8_partial_bytes, block_sparse_split_meta_bytes, block_sparse_split_partial_bytes,
    block_sparse_tree_r8_partial_bytes, encode_bf16_router_shared_gate_f16x,
    encode_block_indexer_q_f32_mrope_bf16_batched8, encode_block_indexer_q_f32_rmsnorm_mrope_bf16,
    encode_block_indexer_q_rmsnorm_mrope_bf16, encode_block_indexer_score,
    encode_block_indexer_score_bf16, encode_block_indexer_score_bf16_batched8,
    encode_block_indexer_topk, encode_block_indexer_topk_batched8, encode_block_pool_mean,
    encode_block_pool_rmsnorm_mrope_bf16, encode_block_sparse_gqa, encode_block_sparse_gqa_direct,
    encode_block_sparse_gqa_split, encode_block_sparse_gqa_tensor,
    encode_block_sparse_gqa_tensor_r8, encode_block_sparse_gqa_tree_buf_direct,
    encode_block_sparse_gqa_tree_buf_tensor_r8,
    encode_block_sparse_gqa_tree_buf_tensor_r8_batched8, encode_block_sparse_gqa_tree_direct,
    encode_capture_compact_tree_rows_batched8, encode_dilated_conv1d_silu_add,
    encode_gated_broadcast_mul, encode_gdn_compact_tree_pending_batched30,
    encode_gdn_decode_deferred_f32_batched8_into,
    encode_gdn_decode_tree_wy_deferred_f32_batched8_into, encode_gdn_deferred_prep_bf16_batched8,
    encode_gdn_deferred_prep_f32_batched8, encode_gdn_deferred_prep_tree_f32_batched8,
    encode_gdn_norm_sigmoid_to_f16_into, encode_gdn_step_deferred_batched8,
    encode_gdn_step_tree_wy_deferred_batched8, encode_grouped_rmsnorm,
    encode_hc_down_inject_q8_g64_r1, encode_hc_gated_mix, encode_hc_inject_gate,
    encode_hc_inject_scale_add, encode_hc_silu_scale, encode_hc_up_gated_mix_q8_g64_r1,
    encode_ngram_hash_splitmix64_u32, encode_qsa_compact_tree_kv,
    encode_qsa_compact_tree_kv_batched10, encode_qsa_multirow_prep_bf16_batched4_f32,
    encode_row_cache_gather_affine_g64_f32, encode_row_cache_gather_q4g64_f32,
    encode_scalar_sigmoid_gate_add, encode_tree_verify_prep_gpu, gdn_conv_state_slab_bytes,
    gdn_deferred_slab_bytes, plan_block_sparse_splits_r8, required_gated_hc_kernels,
    select_block_sparse_tree_r8_batched8_splits, BlockIndexerQPrepLane, BlockIndexerQPrepShape,
    BlockIndexerScoreBf16Lane, BlockIndexerScoreShape, BlockIndexerTopkLane, BlockIndexerTopkShape,
    BlockPoolMeanShape, BlockPoolRmsNormMropeShape, BlockSparseGqaDirectShape, BlockSparseGqaShape,
    BlockSparseTreeBufR8Batched8Config, BlockSparseTreeBufR8Lane, CaptureCompactTreeLane,
    DilatedConvShape, GatedBroadcastMulShape, GdnCompactTreeSlabArg, GdnDecodeDeferredLaneArg,
    GdnDecodeDeferredTreeLaneArg, GdnDecodeWarpSchedule, GdnDeferredLaneArg,
    GdnDeferredTreeLaneArg, GroupedRmsNormShape, HcGatedMixShape, HcUpGatedMixQ8Shape,
    NgramHashLaneDesc, NgramHashShape, QsaCompactTreeKvLayerArg, QsaDecodePrepShape,
    QsaMultirowLaneArg, RowCacheAffineBits, RowCacheAffineG64Format, RowCacheGatherAffineG64Shape,
    RowCacheGatherQ4G64Shape, RowCacheScaleDtype, StridedUnaryScaleShape, TreeVerifyPrepShape,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_KERNEL, BLOCK_SPARSE_MAX_SPLITS,
    NGRAM_HASH_SPLITMIX64_U32_KERNEL, ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL,
    ROW_CACHE_GATHER_Q4G64_F32_KERNEL, ROW_CACHE_SENTINEL_SLOT,
};
use metal::nn::state_codec::{
    encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
    state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, StateCodecShape,
    STATE_CODEC_KERNELS,
};
use metal::nn::{
    build_interleaved_mrope_selector, encode_gdn_compact_tree_pending, encode_gdn_copy_f32,
    encode_gdn_gather_rows_f32, Buffer, F32Act, RawBf16Act,
};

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
    kernels.push("gdn_gather_rows_f32");
    kernels.push("gdn_copy_f32");
    kernels.push("gdn_compact_tree_pending");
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

        for &rows in &[1usize, 5, 14, 16, 19, 32] {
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

        // 8b. `bf16_router_shared_gate_mma_f32` (`rows in 2..=16`, `in_features % 64 == 0`,
        //     8-col/TG register-direct `simdgroup_float8x8` exact-FP32 router + shared gate +
        //     optional `x_half`), covering `steps < 8` (`K = 64, 128, 256`) and non-multiple-of-8
        //     `steps = 10` (`K = 640`) across both even and odd `total_out`.
        for &(num_experts_mma, in_features_mma) in &[
            (37usize, 64usize),
            (37usize, 256usize),
            (256usize, 128usize),
            (256usize, 640usize),
        ] {
            let total_out_mma = num_experts_mma + 1;
            let w_f32_mma = prng_f32(
                total_out_mma * in_features_mma,
                0xA408_8B01 ^ (num_experts_mma as u64),
                0.35,
            );
            let w_bf16_mma: Vec<u16> = w_f32_mma.iter().map(|&v| bf16_bits(v)).collect();
            let w_buf_mma = device
                .buffer_from_bytes(&u16_bytes(&w_bf16_mma))
                .map_err(|e| gpu_err("router_mma_w", e))?;

            for &rows in &[2usize, 7, 8, 9, 16] {
                let mut x_in = prng_f32(
                    rows * in_features_mma,
                    0xA408_8B10 ^ ((rows as u64) << 8) ^ (num_experts_mma as u64),
                    1.2,
                );
                let mut ref_router = vec![0.0f32; rows * num_experts_mma];
                let mut ref_shared = vec![0.0f32; rows];
                for r in 0..rows {
                    for c in 0..total_out_mma {
                        let mut acc = 0.0f64;
                        for k in 0..in_features_mma {
                            acc += f64::from(x_in[r * in_features_mma + k])
                                * f64::from(bf16_to_f32(w_bf16_mma[c * in_features_mma + k]));
                        }
                        if c < num_experts_mma {
                            ref_router[r * num_experts_mma + c] = acc as f32;
                        } else {
                            ref_shared[r] = acc as f32;
                        }
                    }
                }
                let x_buf = device
                    .buffer_from_bytes(&f32_bytes(&x_in))
                    .map_err(|e| gpu_err("router_mma_x", e))?;
                let r_buf = device
                    .buffer(rows * num_experts_mma * 4)
                    .map_err(|e| gpu_err("router_mma_out", e))?;
                let sg_buf = device
                    .buffer(rows * 4)
                    .map_err(|e| gpu_err("router_mma_shared", e))?;
                let xh_buf = device
                    .buffer(rows * in_features_mma * 2)
                    .map_err(|e| gpu_err("router_mma_xh", e))?;

                for &with_xh in &[false, true] {
                    let enc = device
                        .encode()
                        .map_err(|e| gpu_err("encode router_mma", e))?;
                    encode_bf16_router_shared_gate_f16x(
                        &enc,
                        rows,
                        num_experts_mma,
                        in_features_mma,
                        &x_buf,
                        &w_buf_mma,
                        &r_buf,
                        &sg_buf,
                        with_xh.then_some(&xh_buf),
                    )
                    .map_err(|e| gpu_err("bf16_router_shared_gate_mma_f32", e))?;
                    enc.finish().map_err(|e| gpu_err("finish router_mma", e))?;

                    let mut got_router = read_f32_vec(&r_buf, rows * num_experts_mma)?;
                    let mut got_shared = read_f32_vec(&sg_buf, rows)?;
                    let (a1, r1) = check_parity(
                        &format!(
                            "bf16_router_shared_gate_mma_f32.router(E={num_experts_mma},K={in_features_mma},rows={rows},xh={with_xh})"
                        ),
                        &ref_router,
                        &mut got_router,
                        1.0e-4,
                        1.0e-4,
                        false,
                    )?;
                    let (a2, r2) = check_parity(
                        &format!(
                            "bf16_router_shared_gate_mma_f32.shared(E={num_experts_mma},K={in_features_mma},rows={rows},xh={with_xh})"
                        ),
                        &ref_shared,
                        &mut got_shared,
                        1.0e-4,
                        1.0e-4,
                        false,
                    )?;
                    worst_abs = worst_abs.max(a1).max(a2);
                    worst_rel = worst_rel.max(r1).max(r2);
                    cases += 2;

                    if rows == 8 && with_xh && num_experts_mma == 256 && in_features_mma == 640 {
                        let mut pert_router = read_f32_vec(&r_buf, rows * num_experts_mma)?;
                        if check_parity(
                            "bf16_router_shared_gate_mma_f32_neg_ctrl",
                            &ref_router,
                            &mut pert_router,
                            1.0e-4,
                            1.0e-4,
                            true,
                        )
                        .is_ok()
                        {
                            return Err(
                                "bf16_router_shared_gate_mma_f32 negative control was not rejected"
                                    .into(),
                            );
                        }
                    }
                }

                // Saturation check on `x_half_out` from `bf16_router_shared_gate_mma_f32`.
                x_in[0] = 80_000.0;
                x_in[1] = -80_000.0;
                let x_sat_buf = device
                    .buffer_from_bytes(&f32_bytes(&x_in))
                    .map_err(|e| gpu_err("router_mma_x_sat", e))?;
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("encode router_mma sat", e))?;
                encode_bf16_router_shared_gate_f16x(
                    &enc,
                    rows,
                    num_experts_mma,
                    in_features_mma,
                    &x_sat_buf,
                    &w_buf_mma,
                    &r_buf,
                    &sg_buf,
                    Some(&xh_buf),
                )
                .map_err(|e| gpu_err("bf16_router_shared_gate_mma_f32 sat", e))?;
                enc.finish()
                    .map_err(|e| gpu_err("finish router_mma sat", e))?;
                let got_xh_bits = read_u16_vec(&xh_buf, rows * in_features_mma)?;
                let v0 = f16_to_f32(got_xh_bits[0]);
                let v1 = f16_to_f32(got_xh_bits[1]);
                if (v0 - 65504.0).abs() > 1e-3 || (v1 + 65504.0).abs() > 1e-3 {
                    return Err(format!(
                        "bf16_router_shared_gate_mma_f32 x_half saturation failed: got ({v0}, {v1})"
                    ));
                }
                cases += 1;
            }
        }

        // 8c. `hc_inject_scale_add_rmsnorm_f16` single-output (`write_norm_f32 = false`):
        //     must leave FP32 `norm_out` untouched while writing exact `hyper_out` and `norm_half`.
        {
            let tokens_f16 = 7usize;
            let streams_f16 = 4usize;
            let hidden_f16 = 128usize;
            let eps_f16 = 1e-6f32;
            let total_elems = tokens_f16 * streams_f16 * hidden_f16;
            let hyper_in = prng_f32(total_elems, 0xA408_8C01, 0.7);
            let branch = prng_f32(tokens_f16 * hidden_f16, 0xA408_8C02, 0.5);
            let inject_w = prng_f32(tokens_f16 * streams_f16, 0xA408_8C03, 0.8);
            let norm_w = prng_f32(streams_f16 * hidden_f16, 0xA408_8C04, 0.4);
            let sentinel = 77.25f32;
            let sentinel_vec = vec![sentinel; total_elems];

            let h_in_buf = device
                .buffer_from_bytes(&f32_bytes(&hyper_in))
                .map_err(|e| gpu_err("hc_f16_only h_in", e))?;
            let b_buf = device
                .buffer_from_bytes(&f32_bytes(&branch))
                .map_err(|e| gpu_err("hc_f16_only branch", e))?;
            let iw_buf = device
                .buffer_from_bytes(&f32_bytes(&inject_w))
                .map_err(|e| gpu_err("hc_f16_only inject_w", e))?;
            let nw_buf = device
                .buffer_from_bytes(&f32_bytes(&norm_w))
                .map_err(|e| gpu_err("hc_f16_only norm_w", e))?;
            let h_out_buf = device
                .buffer(total_elems * 4)
                .map_err(|e| gpu_err("hc_f16_only h_out", e))?;
            let n_out_buf = device
                .buffer_from_bytes(&f32_bytes(&sentinel_vec))
                .map_err(|e| gpu_err("hc_f16_only n_out", e))?;
            let n_half_buf = device
                .buffer(total_elems * 2)
                .map_err(|e| gpu_err("hc_f16_only n_half", e))?;

            let shape =
                metal::nn::HcInjectRmsNormShape::new(tokens_f16, streams_f16, hidden_f16, eps_f16)
                    .map_err(|e| gpu_err("hc_f16_only shape", e))?;
            let enc = device.encode().map_err(|e| gpu_err("hc_f16_only enc", e))?;
            let _ = metal::nn::gated_hc::encode_hc_inject_scale_add_rmsnorm_f16_only_into(
                &enc,
                shape,
                &h_in_buf,
                &b_buf,
                &iw_buf,
                &nw_buf,
                &h_out_buf,
                &n_out_buf,
                &n_half_buf,
            )
            .map_err(|e| gpu_err("hc_f16_only encode", e))?;
            enc.finish().map_err(|e| gpu_err("hc_f16_only finish", e))?;

            let got_n_out = read_f32_vec(&n_out_buf, total_elems)?;
            if got_n_out.iter().any(|&v| v != sentinel) {
                return Err(
                    "hc_inject_scale_add_rmsnorm_f16_only unexpectedly wrote FP32 norm_out".into(),
                );
            }
            let mut ref_hyper = vec![0.0f32; total_elems];
            let mut ref_nh = vec![0.0f32; total_elems];
            for t in 0..tokens_f16 {
                for s in 0..streams_f16 {
                    let row = t * streams_f16 + s;
                    let w = f64::from(inject_w[row]);
                    let mut sq = 0.0f64;
                    for d in 0..hidden_f16 {
                        let u = f64::from(hyper_in[row * hidden_f16 + d])
                            + w * f64::from(branch[t * hidden_f16 + d]);
                        ref_hyper[row * hidden_f16 + d] = u as f32;
                        sq += u * u;
                    }
                    let inv_rms = 1.0 / (sq / hidden_f16 as f64 + f64::from(eps_f16)).sqrt();
                    for d in 0..hidden_f16 {
                        let n = f64::from(ref_hyper[row * hidden_f16 + d])
                            * inv_rms
                            * f64::from(norm_w[s * hidden_f16 + d]);
                        ref_nh[row * hidden_f16 + d] = n as f32;
                    }
                }
            }
            let mut got_hyper = read_f32_vec(&h_out_buf, total_elems)?;
            let got_nh_bits = read_u16_vec(&n_half_buf, total_elems)?;
            let mut got_nh: Vec<f32> = got_nh_bits.into_iter().map(f16_to_f32).collect();
            let (ah, rh) = check_parity(
                "hc_inject_scale_add_rmsnorm_f16_only.hyper",
                &ref_hyper,
                &mut got_hyper,
                1.0e-5,
                1.0e-5,
                false,
            )?;
            let (an, rn) = check_parity(
                "hc_inject_scale_add_rmsnorm_f16_only.norm_half",
                &ref_nh,
                &mut got_nh,
                2.0e-3,
                2.0e-3,
                false,
            )?;
            worst_abs = worst_abs.max(ah).max(an);
            worst_rel = worst_rel.max(rh).max(rn);
            cases += 2;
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

    // 13. Apple10+ Metal 4 8-row tile-union block-sparse GQA
    //     (`block_sparse_gqa_tensor_hd256_{bf16,int8}_r8`) + BF16 block indexer
    //     (`block_pool_rmsnorm_mrope_bf16`, `block_indexer_q_{,f32_}rmsnorm_mrope_bf16`,
    //      `block_indexer_score_bf16`, `block_indexer_score_tensor_bf16`).
    if device.supports_block_sparse_tensor() {
        // 13a. 8-row tile-union `bf16_r8` & `int8_r8`: verify exact FP64 CPU parity AND
        //      per-row softmax masking equivalence to `M_tok = 1` across both coherent
        //      and 100% disjoint incoherent prompts (`rows = 11` = 8-row tile + 3-row tail,
        //      plus `rows = 5 < 8` fallback in `encode_block_sparse_gqa_direct`).
        let r8_q_heads = 16usize;
        let r8_kv_heads = 2usize;
        let r8_hd = 256usize;
        let r8_kv_dim = r8_kv_heads * r8_hd;
        let r8_bs = 4usize;
        let r8_topk = 16usize;
        let r8_cache_len = 640usize; // 160 blocks > 8 * 16 = 128 blocks (allows disjoint 8-row union)
        let r8_total_blks = r8_cache_len / r8_bs;
        let r8_scale = 1.0f32 / (r8_hd as f32).sqrt();

        let r8_k_f32 = prng_f32(r8_cache_len * r8_kv_dim, 0xA413_0001, 0.75);
        let r8_v_f32 = prng_f32(r8_cache_len * r8_kv_dim, 0xA413_0002, 0.75);
        let r8_k_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&r8_k_f32))
            .map_err(|e| gpu_err("r8_k_f32", e))?;
        let r8_v_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&r8_v_f32))
            .map_err(|e| gpu_err("r8_v_f32", e))?;

        let r8_bf16_rb = r8_kv_dim * 2;
        let r8_i8_rb = state_codec_i8_b32_layer_bytes(r8_kv_dim).next_multiple_of(4);
        let r8_i8_sc = state_codec_i8_b32_scales_offset(r8_kv_dim);
        let r8_k_bf16 = device
            .buffer(r8_cache_len * r8_bf16_rb)
            .map_err(|e| gpu_err("r8_k_bf16", e))?;
        let r8_v_bf16 = device
            .buffer(r8_cache_len * r8_bf16_rb)
            .map_err(|e| gpu_err("r8_v_bf16", e))?;
        let r8_k_i8 = device
            .buffer(r8_cache_len * r8_i8_rb)
            .map_err(|e| gpu_err("r8_k_i8", e))?;
        let r8_v_i8 = device
            .buffer(r8_cache_len * r8_i8_rb)
            .map_err(|e| gpu_err("r8_v_i8", e))?;
        {
            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode r8 kv_codec", e))?;
            let bf16_sh = StateCodecShape::packed_bf16(r8_cache_len, r8_kv_dim)
                .map_err(|e| gpu_err("r8 bf16_sh", e))?;
            encode_state_codec_f32_to_bf16(&enc, bf16_sh, &r8_k_f32_buf, 0, &r8_k_bf16, 0)
                .map_err(|e| gpu_err("r8 enc k_bf16", e))?;
            encode_state_codec_f32_to_bf16(&enc, bf16_sh, &r8_v_f32_buf, 0, &r8_v_bf16, 0)
                .map_err(|e| gpu_err("r8 enc v_bf16", e))?;
            let i8_sh = StateCodecShape {
                layers: r8_cache_len,
                elements_per_layer: r8_kv_dim,
                state_layer_bytes: r8_kv_dim * 4,
                encoded_layer_bytes: r8_i8_rb,
            };
            encode_state_codec_quantize_i8_b32(&enc, i8_sh, &r8_k_f32_buf, 0, &r8_k_i8, 0)
                .map_err(|e| gpu_err("r8 enc k_i8", e))?;
            encode_state_codec_quantize_i8_b32(&enc, i8_sh, &r8_v_f32_buf, 0, &r8_v_i8, 0)
                .map_err(|e| gpu_err("r8 enc v_i8", e))?;
            enc.finish().map_err(|e| gpu_err("finish r8 kv_codec", e))?;
        }

        for &(r8_rows, incoherent) in &[(5usize, false), (11usize, false), (11usize, true)] {
            let q_offset = r8_cache_len - r8_rows;
            let r8_q = prng_f32(
                r8_rows * r8_q_heads * r8_hd,
                0xA413_0100 ^ (r8_rows as u64) ^ (u64::from(incoherent) << 8),
                0.7,
            );
            let mut r8_blks = vec![-1i32; r8_rows * r8_topk];
            let mut r8_qe = Vec::with_capacity(r8_rows);
            for t in 0..r8_rows {
                let qe = q_offset + t + 1;
                r8_qe.push(qe as i32);
                let dst = &mut r8_blks[t * r8_topk..(t + 1) * r8_topk];
                if incoherent {
                    // Disjoint block selection across the 8 rows of the tile.
                    let lane = t % 8;
                    for (s, slot) in dst.iter_mut().enumerate() {
                        *slot = (s * 8 + lane) as i32;
                    }
                } else {
                    for (s, slot) in dst.iter_mut().enumerate().take(r8_topk - 2) {
                        *slot = (s * 5) as i32;
                    }
                    dst[r8_topk - 2] = (100 + t) as i32;
                    dst[r8_topk - 1] = (120 + t) as i32;
                    dst.sort_unstable();
                }
            }

            let mut ref_r8 = vec![0.0f32; r8_q.len()];
            let gqa_f = r8_q_heads / r8_kv_heads;
            for t in 0..r8_rows {
                let qe = (r8_qe[t] as usize).min(r8_cache_len);
                let tail_start = (qe / r8_bs) * r8_bs;
                let mut active = Vec::new();
                for s in 0..r8_topk {
                    let b = r8_blks[t * r8_topk + s];
                    if b >= 0 {
                        for off in 0..r8_bs {
                            let pos = (b as usize) * r8_bs + off;
                            if pos < qe {
                                active.push(pos);
                            }
                        }
                    }
                }
                for pos in tail_start..qe {
                    active.push(pos);
                }
                for qh in 0..r8_q_heads {
                    let kvh = qh / gqa_f;
                    let q_base = (t * r8_q_heads + qh) * r8_hd;
                    let mut logits = Vec::with_capacity(active.len());
                    let mut max_l = f64::NEG_INFINITY;
                    for &pos in &active {
                        let k_base = (pos * r8_kv_heads + kvh) * r8_hd;
                        let mut dot = 0.0f64;
                        for d in 0..r8_hd {
                            dot += f64::from(r8_q[q_base + d]) * f64::from(r8_k_f32[k_base + d]);
                        }
                        let sc = dot * f64::from(r8_scale);
                        max_l = max_l.max(sc);
                        logits.push(sc);
                    }
                    let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
                    let sum_exp: f64 = exps.iter().sum();
                    for d in 0..r8_hd {
                        let mut acc = 0.0f64;
                        for (&pos, &w) in active.iter().zip(&exps) {
                            let v_base = (pos * r8_kv_heads + kvh) * r8_hd;
                            acc += (w / sum_exp) * f64::from(r8_v_f32[v_base + d]);
                        }
                        ref_r8[q_base + d] = acc as f32;
                    }
                }
            }

            let r8_q_buf = device
                .buffer_from_bytes(&f32_bytes(&r8_q))
                .map_err(|e| gpu_err("r8_q_buf", e))?;
            let r8_blk_buf = device
                .buffer_from_bytes(&i32_bytes(&r8_blks))
                .map_err(|e| gpu_err("r8_blk_buf", e))?;
            let r8_qe_buf = device
                .buffer_from_bytes(&i32_bytes(&r8_qe))
                .map_err(|e| gpu_err("r8_qe_buf", e))?;
            let r8_out_m1 = device
                .buffer(r8_q.len() * 4)
                .map_err(|e| gpu_err("r8_out_m1", e))?;
            let r8_out = device
                .buffer(r8_q.len() * 4)
                .map_err(|e| gpu_err("r8_out", e))?;
            let r8_max_slots = 4 * r8_rows * r8_q_heads;
            let probe_shape = BlockSparseGqaDirectShape::new(
                r8_rows,
                r8_q_heads,
                r8_kv_heads,
                r8_hd,
                r8_topk,
                r8_bs,
                r8_cache_len,
                KvFormat::Int8,
                r8_i8_rb,
                r8_i8_sc,
                r8_scale,
            )
            .map_err(|e| gpu_err("r8_probe_shape", e))?;
            let r8_partial_bytes = block_sparse_split_partial_bytes(r8_max_slots, r8_hd)
                .max(block_sparse_r8_partial_bytes(probe_shape, 2));
            let r8_partial = device
                .buffer(r8_partial_bytes)
                .map_err(|e| gpu_err("r8_partial", e))?;
            let r8_meta = device
                .buffer(block_sparse_split_meta_bytes(r8_max_slots))
                .map_err(|e| gpu_err("r8_meta", e))?;

            for &(label, fmt, rb, sc_off, kb, vb, tol) in &[
                (
                    "block_sparse_gqa_tensor_hd256_bf16_r8",
                    KvFormat::Bf16,
                    r8_bf16_rb,
                    0usize,
                    &r8_k_bf16,
                    &r8_v_bf16,
                    3.0e-3f32,
                ),
                (
                    "block_sparse_gqa_tensor_hd256_int8_r8",
                    KvFormat::Int8,
                    r8_i8_rb,
                    r8_i8_sc,
                    &r8_k_i8,
                    &r8_v_i8,
                    6.0e-3f32,
                ),
            ] {
                let dshape = BlockSparseGqaDirectShape::new(
                    r8_rows,
                    r8_q_heads,
                    r8_kv_heads,
                    r8_hd,
                    r8_topk,
                    r8_bs,
                    r8_cache_len,
                    fmt,
                    rb,
                    sc_off,
                    r8_scale,
                )
                .map_err(|e| gpu_err(label, e))?;

                // Verify `encode_block_sparse_gqa_direct` (`rows = 5 < 8` fallback + `rows = 11 >= 8` r8)
                // and `M_tok = 1` reference.
                let enc = device.encode().map_err(|e| gpu_err(label, e))?;
                encode_block_sparse_gqa_direct(
                    &enc,
                    dshape,
                    &r8_q_buf,
                    kb,
                    vb,
                    &r8_blk_buf,
                    &r8_qe_buf,
                    &r8_out,
                    &r8_partial,
                    &r8_meta,
                    r8_max_slots,
                )
                .map_err(|e| gpu_err(label, e))?;
                encode_block_sparse_gqa_tensor(
                    &enc,
                    dshape,
                    &r8_q_buf,
                    kb,
                    vb,
                    &r8_blk_buf,
                    &r8_qe_buf,
                    &r8_out_m1,
                    &r8_partial,
                    &r8_meta,
                    1,
                    r8_topk,
                )
                .map_err(|e| gpu_err(label, e))?;
                enc.finish().map_err(|e| gpu_err(label, e))?;

                let mut got_direct = read_f32_vec(&r8_out, r8_q.len())?;
                let got_m1 = read_f32_vec(&r8_out_m1, r8_q.len())?;
                let (ad, rd) = check_parity(label, &ref_r8, &mut got_direct, tol, tol, false)?;
                worst_abs = worst_abs.max(ad);
                worst_rel = worst_rel.max(rd);
                cases += 1;

                // Explicitly test `r8` across `splits = [1, 2]` and check exact equivalence to `M_tok = 1`!
                for splits in [1usize, 2usize] {
                    let bps = r8_total_blks.div_ceil(splits).max(1);
                    let enc = device.encode().map_err(|e| gpu_err(label, e))?;
                    encode_block_sparse_gqa_tensor_r8(
                        &enc,
                        dshape,
                        &r8_q_buf,
                        kb,
                        vb,
                        &r8_blk_buf,
                        &r8_qe_buf,
                        &r8_out,
                        &r8_partial,
                        &r8_meta,
                        splits,
                        bps,
                    )
                    .map_err(|e| gpu_err(label, e))?;
                    enc.finish().map_err(|e| gpu_err(label, e))?;
                    let mut got_r8 = read_f32_vec(&r8_out, r8_q.len())?;
                    let (ag, rg) = check_parity(label, &ref_r8, &mut got_r8, tol, tol, false)?;
                    worst_abs = worst_abs.max(ag);
                    worst_rel = worst_rel.max(rg);
                    // Per-row masking equivalence to `M_tok = 1` (`BN=32` vs `BN=16` step-max
                    // BF16 `P` rounding differs by at most ~1 BF16 ULP * P, well within 5e-4).
                    let m1_tol = 5.0e-4;
                    let (am, rm) =
                        check_parity(label, &got_m1, &mut got_r8.clone(), m1_tol, m1_tol, false)?;
                    worst_abs = worst_abs.max(am);
                    worst_rel = worst_rel.max(rm);
                    // Explicit negative-control probe: perturbed r8 output must be rejected!
                    let mut perturbed = got_r8;
                    if check_parity(label, &ref_r8, &mut perturbed, tol, tol, true).is_ok() {
                        return Err(format!(
                            "{label} negative-control perturbation was not rejected"
                        ));
                    }
                    cases += 1;
                }
            }
        }

        // 13a-ii. Unbounded tile-union (> 928 disjoint blocks: 8 * 160 = 1,280 blocks)
        //         and `block_size = 8` general-stride coverage against `M_tok = 1`.
        for &(lu_bs, lu_topk, lu_cache_len) in &[
            (4usize, 160usize, 5_200usize),
            (8usize, 16usize, 1_280usize),
        ] {
            let lu_rows = 8usize;
            let lu_total_blks = lu_cache_len / lu_bs;
            let lu_k_f32 = prng_f32(lu_cache_len * r8_kv_dim, 0xA413_0301 ^ lu_bs as u64, 0.5);
            let lu_v_f32 = prng_f32(lu_cache_len * r8_kv_dim, 0xA413_0302 ^ lu_bs as u64, 0.5);
            let lu_k_f32_buf = device
                .buffer_from_bytes(&f32_bytes(&lu_k_f32))
                .map_err(|e| gpu_err("lu_k_f32", e))?;
            let lu_v_f32_buf = device
                .buffer_from_bytes(&f32_bytes(&lu_v_f32))
                .map_err(|e| gpu_err("lu_v_f32", e))?;
            let lu_k_i8 = device
                .buffer(lu_cache_len * r8_i8_rb)
                .map_err(|e| gpu_err("lu_k_i8", e))?;
            let lu_v_i8 = device
                .buffer(lu_cache_len * r8_i8_rb)
                .map_err(|e| gpu_err("lu_v_i8", e))?;
            {
                let enc = device.encode().map_err(|e| gpu_err("encode lu kv", e))?;
                let i8_sh = StateCodecShape {
                    layers: lu_cache_len,
                    elements_per_layer: r8_kv_dim,
                    state_layer_bytes: r8_kv_dim * 4,
                    encoded_layer_bytes: r8_i8_rb,
                };
                encode_state_codec_quantize_i8_b32(&enc, i8_sh, &lu_k_f32_buf, 0, &lu_k_i8, 0)
                    .map_err(|e| gpu_err("lu enc k_i8", e))?;
                encode_state_codec_quantize_i8_b32(&enc, i8_sh, &lu_v_f32_buf, 0, &lu_v_i8, 0)
                    .map_err(|e| gpu_err("lu enc v_i8", e))?;
                enc.finish().map_err(|e| gpu_err("finish lu kv", e))?;
            }
            let lu_q = prng_f32(
                lu_rows * r8_q_heads * r8_hd,
                0xA413_0303 ^ lu_bs as u64,
                0.6,
            );
            let lu_q_off = lu_cache_len - lu_rows - 1;
            let mut lu_blks = vec![0i32; lu_rows * lu_topk];
            let mut lu_qe = Vec::with_capacity(lu_rows);
            for t in 0..lu_rows {
                lu_qe.push((lu_q_off + t + 1) as i32);
                let dst = &mut lu_blks[t * lu_topk..(t + 1) * lu_topk];
                for (s, slot) in dst.iter_mut().enumerate() {
                    *slot = (s * 8 + t) as i32;
                }
            }
            let lu_q_buf = device
                .buffer_from_bytes(&f32_bytes(&lu_q))
                .map_err(|e| gpu_err("lu_q_buf", e))?;
            let lu_blk_buf = device
                .buffer_from_bytes(&i32_bytes(&lu_blks))
                .map_err(|e| gpu_err("lu_blk_buf", e))?;
            let lu_qe_buf = device
                .buffer_from_bytes(&i32_bytes(&lu_qe))
                .map_err(|e| gpu_err("lu_qe_buf", e))?;
            let lu_out_m1 = device
                .buffer(lu_q.len() * 4)
                .map_err(|e| gpu_err("lu_out_m1", e))?;
            let lu_out_r8 = device
                .buffer(lu_q.len() * 4)
                .map_err(|e| gpu_err("lu_out_r8", e))?;
            let lu_shape = BlockSparseGqaDirectShape::new(
                lu_rows,
                r8_q_heads,
                r8_kv_heads,
                r8_hd,
                lu_topk,
                lu_bs,
                lu_cache_len,
                KvFormat::Int8,
                r8_i8_rb,
                r8_i8_sc,
                r8_scale,
            )
            .map_err(|e| gpu_err("lu_shape", e))?;
            let lu_partial = device
                .buffer(block_sparse_r8_partial_bytes(lu_shape, 1).max(lu_q.len() * 4))
                .map_err(|e| gpu_err("lu_partial", e))?;
            let lu_meta = device
                .buffer(block_sparse_split_meta_bytes(lu_rows * r8_q_heads))
                .map_err(|e| gpu_err("lu_meta", e))?;
            let enc = device.encode().map_err(|e| gpu_err("lu encode", e))?;
            encode_block_sparse_gqa_tensor(
                &enc,
                lu_shape,
                &lu_q_buf,
                &lu_k_i8,
                &lu_v_i8,
                &lu_blk_buf,
                &lu_qe_buf,
                &lu_out_m1,
                &lu_partial,
                &lu_meta,
                1,
                lu_topk,
            )
            .map_err(|e| gpu_err("lu m1", e))?;
            encode_block_sparse_gqa_tensor_r8(
                &enc,
                lu_shape,
                &lu_q_buf,
                &lu_k_i8,
                &lu_v_i8,
                &lu_blk_buf,
                &lu_qe_buf,
                &lu_out_r8,
                &lu_partial,
                &lu_meta,
                1,
                lu_total_blks,
            )
            .map_err(|e| gpu_err("lu r8", e))?;
            enc.finish().map_err(|e| gpu_err("lu finish", e))?;
            let lu_got_m1 = read_f32_vec(&lu_out_m1, lu_q.len())?;
            let mut lu_got_r8 = read_f32_vec(&lu_out_r8, lu_q.len())?;
            let (al, rl) = check_parity(
                "block_sparse_gqa_tensor_hd256_int8_r8_large_union",
                &lu_got_m1,
                &mut lu_got_r8,
                5.0e-4,
                5.0e-4,
                false,
            )?;
            worst_abs = worst_abs.max(al);
            worst_rel = worst_rel.max(rl);
            cases += 1;
        }

        // 13a-tree. `block_sparse_gqa_tree_buf_tensor_hd256_{bf16,int8}_r8` vs `M_tok = 1`
        //           tree reference across `tokens in {2, 5, 8, 16}` (aligned & unaligned
        //           `tree_base`, branching ancestor bitmasks, `splits = 1` & Split-KV `splits = 4`,
        //           plus auto-routing via `encode_block_sparse_gqa_tree_buf_direct` and negative
        //           controls for misalignment / undersized partial / `tokens > 16`).
        if device
            .max_threads_per_threadgroup(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_KERNEL)
            .is_some()
            && device
                .max_threads_per_threadgroup(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_KERNEL)
                .is_some()
        {
            const ALL_TREE_MASKS: [u32; 16] = [
                0b0000_0000_0000_0001, // 0: root
                0b0000_0000_0000_0011, // 1: {0, 1}
                0b0000_0000_0000_0101, // 2: {0, 2}
                0b0000_0000_0000_1011, // 3: {0, 1, 3}
                0b0000_0000_0001_0101, // 4: {0, 2, 4}
                0b0000_0000_0010_1011, // 5: {0, 1, 3, 5}
                0b0000_0000_0100_0011, // 6: {0, 1, 6}
                0b0000_0000_1001_0101, // 7: {0, 2, 4, 7}
                0b0000_0001_0010_1011, // 8: {0, 1, 3, 5, 8}
                0b0000_0010_0000_0101, // 9: {0, 2, 9}
                0b0000_0100_0100_0011, // 10: {0, 1, 6, 10}
                0b0000_1001_0010_1011, // 11: {0, 1, 3, 5, 8, 11}
                0b0001_0000_1001_0101, // 12: {0, 2, 4, 7, 12}
                0b0010_0010_0000_0101, // 13: {0, 2, 9, 13}
                0b0100_1001_0010_1011, // 14: {0, 1, 3, 5, 8, 11, 14}
                0b1000_0000_0000_0001, // 15: {0, 15}
            ];
            let tr_nq = 16usize;
            let tr_nkv = 2usize;
            let tr_hd = 256usize;
            let tr_kv_dim = tr_nkv * tr_hd;
            let tr_bs = 4usize;
            let tr_scale = 1.0f32 / (tr_hd as f32).sqrt();
            let tr_bf16_rb = tr_kv_dim * 2;
            let tr_i8_sc = state_codec_i8_b32_scales_offset(tr_kv_dim);
            let tr_i8_rb = state_codec_i8_b32_layer_bytes(tr_kv_dim).next_multiple_of(16);

            for &(tr_tokens, tr_base, tr_topk, tr_splits) in &[
                (2usize, 22usize, 3usize, 1usize),
                (5, 22, 4, 1),
                (8, 26, 5, 1),
                (16, 30, 6, 1),
                (16, 502, 96, 4),
            ] {
                let tr_cache_len = tr_base + tr_tokens;
                let complete_blks = tr_base / tr_bs;
                let tr_q = prng_f32(
                    tr_tokens * tr_nq * tr_hd,
                    0xA413_7001 ^ (tr_tokens as u64) ^ ((tr_base as u64) << 8),
                    0.9,
                );
                let tr_k_f32 = prng_f32(
                    tr_cache_len * tr_kv_dim,
                    0xA413_7002 ^ (tr_cache_len as u64),
                    0.8,
                );
                let tr_v_f32 = prng_f32(
                    tr_cache_len * tr_kv_dim,
                    0xA413_7003 ^ (tr_cache_len as u64),
                    0.8,
                );
                // Distinct per-row prefix selections with ~75% overlap and occasional `-1` pads.
                let mut tr_blks = vec![-1i32; tr_tokens * tr_topk];
                for t in 0..tr_tokens {
                    let mut chosen = Vec::with_capacity(tr_topk);
                    for s in 0..tr_topk {
                        if tr_topk <= 6 && s + 1 == tr_topk && (t % 3 == 1) {
                            chosen.push(-1i32);
                        } else {
                            let cand = if s % 4 == 0 {
                                ((s * 3 + t) % complete_blks) as i32
                            } else {
                                (s % complete_blks) as i32
                            };
                            chosen.push(cand);
                        }
                    }
                    // Deduplicate positive block IDs per query row to match top-k uniqueness.
                    chosen.sort_unstable();
                    let mut uniq: Vec<i32> = Vec::with_capacity(tr_topk);
                    for b in chosen {
                        if b >= 0 && uniq.last().copied() != Some(b) {
                            uniq.push(b);
                        }
                    }
                    for (slot, &b) in uniq.iter().take(tr_topk).enumerate() {
                        tr_blks[t * tr_topk + slot] = b;
                    }
                }
                let tr_qe = vec![tr_cache_len as i32; tr_tokens];
                let anc_off = 4usize;
                let mut masks_padded = vec![0u32; anc_off + tr_tokens];
                masks_padded[anc_off..anc_off + tr_tokens]
                    .copy_from_slice(&ALL_TREE_MASKS[..tr_tokens]);
                let masks_bytes: Vec<u8> =
                    masks_padded.iter().flat_map(|v| v.to_le_bytes()).collect();

                let q_b = device
                    .buffer_from_bytes(&f32_bytes(&tr_q))
                    .map_err(|e| gpu_err("tree_r8.q", e))?;
                let kf_b = device
                    .buffer_from_bytes(&f32_bytes(&tr_k_f32))
                    .map_err(|e| gpu_err("tree_r8.kf", e))?;
                let vf_b = device
                    .buffer_from_bytes(&f32_bytes(&tr_v_f32))
                    .map_err(|e| gpu_err("tree_r8.vf", e))?;
                let blk_b = device
                    .buffer_from_bytes(&i32_bytes(&tr_blks))
                    .map_err(|e| gpu_err("tree_r8.blks", e))?;
                let qe_b = device
                    .buffer_from_bytes(&i32_bytes(&tr_qe))
                    .map_err(|e| gpu_err("tree_r8.qe", e))?;
                let mask_b = device
                    .buffer_from_bytes(&masks_bytes)
                    .map_err(|e| gpu_err("tree_r8.masks", e))?;

                let k_bf16 = device
                    .buffer(tr_cache_len * tr_bf16_rb)
                    .map_err(|e| gpu_err("tree_r8.k_bf16", e))?;
                let v_bf16 = device
                    .buffer(tr_cache_len * tr_bf16_rb)
                    .map_err(|e| gpu_err("tree_r8.v_bf16", e))?;
                let k_i8 = device
                    .buffer(tr_cache_len * tr_i8_rb)
                    .map_err(|e| gpu_err("tree_r8.k_i8", e))?;
                let v_i8 = device
                    .buffer(tr_cache_len * tr_i8_rb)
                    .map_err(|e| gpu_err("tree_r8.v_i8", e))?;
                let enc_q = device.encode().map_err(|e| gpu_err("tree_r8.enc_q", e))?;
                let bf16_sh = StateCodecShape {
                    layers: tr_cache_len,
                    elements_per_layer: tr_kv_dim,
                    state_layer_bytes: tr_kv_dim * 4,
                    encoded_layer_bytes: tr_bf16_rb,
                };
                encode_state_codec_f32_to_bf16(&enc_q, bf16_sh, &kf_b, 0, &k_bf16, 0)
                    .map_err(|e| gpu_err("tree_r8.q_k_bf16", e))?;
                encode_state_codec_f32_to_bf16(&enc_q, bf16_sh, &vf_b, 0, &v_bf16, 0)
                    .map_err(|e| gpu_err("tree_r8.q_v_bf16", e))?;
                let i8_sh = StateCodecShape {
                    layers: tr_cache_len,
                    elements_per_layer: tr_kv_dim,
                    state_layer_bytes: tr_kv_dim * 4,
                    encoded_layer_bytes: tr_i8_rb,
                };
                encode_state_codec_quantize_i8_b32(&enc_q, i8_sh, &kf_b, 0, &k_i8, 0)
                    .map_err(|e| gpu_err("tree_r8.q_k_i8", e))?;
                encode_state_codec_quantize_i8_b32(&enc_q, i8_sh, &vf_b, 0, &v_i8, 0)
                    .map_err(|e| gpu_err("tree_r8.q_v_i8", e))?;
                enc_q.finish().map_err(|e| gpu_err("tree_r8.fin_q", e))?;

                let out_m1 = device
                    .buffer(tr_q.len() * 4)
                    .map_err(|e| gpu_err("tree_r8.out_m1", e))?;
                let out_r8 = device
                    .buffer(tr_q.len() * 4)
                    .map_err(|e| gpu_err("tree_r8.out_r8", e))?;
                let out_direct = device
                    .buffer(tr_q.len() * 4)
                    .map_err(|e| gpu_err("tree_r8.out_direct", e))?;
                let max_slots = (128 * tr_nq).max(tr_tokens * tr_nq * tr_splits.max(4));

                for (fmt, row_b, sc_off, kb, vb) in [
                    (KvFormat::Bf16, tr_bf16_rb, 0usize, &k_bf16, &v_bf16),
                    (KvFormat::Int8, tr_i8_rb, tr_i8_sc, &k_i8, &v_i8),
                ] {
                    let shape = BlockSparseGqaDirectShape::new(
                        tr_tokens,
                        tr_nq,
                        tr_nkv,
                        tr_hd,
                        tr_topk,
                        tr_bs,
                        tr_cache_len,
                        fmt,
                        row_b,
                        sc_off,
                        tr_scale,
                    )
                    .map_err(|e| gpu_err("tree_r8.shape", e))?;
                    let part_bytes = block_sparse_tree_r8_partial_bytes(shape, tr_splits.max(4))
                        .max(block_sparse_split_partial_bytes(max_slots, tr_hd));
                    let part_b = device
                        .buffer(part_bytes)
                        .map_err(|e| gpu_err("tree_r8.partial", e))?;
                    let meta_b = device
                        .buffer(block_sparse_split_meta_bytes(max_slots))
                        .map_err(|e| gpu_err("tree_r8.meta", e))?;

                    let enc = device.encode().map_err(|e| gpu_err("tree_r8.enc", e))?;
                    // Reference: M_tok = 1 tree kernel (`encode_block_sparse_gqa_tree_direct`).
                    encode_block_sparse_gqa_tree_direct(
                        &enc,
                        shape,
                        tr_base,
                        &ALL_TREE_MASKS[..tr_tokens],
                        &q_b,
                        kb,
                        vb,
                        &blk_b,
                        &qe_b,
                        &out_m1,
                        &part_b,
                        &meta_b,
                        max_slots,
                    )
                    .map_err(|e| gpu_err("tree_r8.m1_ref", e))?;
                    // Explicit r8 tree-buf kernel.
                    encode_block_sparse_gqa_tree_buf_tensor_r8(
                        &enc, shape, tr_base, &mask_b, anc_off, &q_b, kb, vb, &blk_b, &qe_b,
                        &out_r8, &part_b, &meta_b, tr_splits,
                    )
                    .map_err(|e| gpu_err("tree_r8.r8", e))?;
                    // Auto-routed `encode_block_sparse_gqa_tree_buf_direct` (hits r8).
                    encode_block_sparse_gqa_tree_buf_direct(
                        &enc,
                        shape,
                        tr_base,
                        &mask_b,
                        anc_off,
                        &q_b,
                        kb,
                        vb,
                        &blk_b,
                        &qe_b,
                        &out_direct,
                        &part_b,
                        &meta_b,
                        max_slots,
                    )
                    .map_err(|e| gpu_err("tree_r8.direct", e))?;
                    enc.finish().map_err(|e| gpu_err("tree_r8.finish", e))?;

                    // Per-row masking equivalence to `M_tok = 1` (`BN = 32` vs `BN = 16` step-max
                    // BF16 `P` rounding differs by at most ~1 BF16 ULP * P * |V|, within 1e-3).
                    let m1_tol = 1.0e-3;
                    let ref_m1 = read_f32_vec(&out_m1, tr_q.len())?;
                    let mut got_r8 = read_f32_vec(&out_r8, tr_q.len())?;
                    let (a1, r1) = check_parity(
                        &format!("tree_buf_r8({fmt:?},t={tr_tokens},s={tr_splits})"),
                        &ref_m1,
                        &mut got_r8,
                        m1_tol,
                        m1_tol,
                        false,
                    )?;
                    worst_abs = worst_abs.max(a1);
                    worst_rel = worst_rel.max(r1);
                    cases += 1;

                    let mut got_direct = read_f32_vec(&out_direct, tr_q.len())?;
                    let (a2, r2) = check_parity(
                        &format!("tree_buf_direct_r8({fmt:?},t={tr_tokens},s={tr_splits})"),
                        &ref_m1,
                        &mut got_direct,
                        m1_tol,
                        m1_tol,
                        false,
                    )?;
                    worst_abs = worst_abs.max(a2);
                    worst_rel = worst_rel.max(r2);
                    cases += 1;

                    let mut perturbed = got_r8;
                    if check_parity(
                        &format!("tree_buf_r8_neg({fmt:?},t={tr_tokens},s={tr_splits})"),
                        &ref_m1,
                        &mut perturbed,
                        m1_tol,
                        m1_tol,
                        true,
                    )
                    .is_ok()
                    {
                        return Err(format!(
                            "tree_buf_r8({fmt:?},t={tr_tokens},s={tr_splits}) negative-control perturbation was not rejected"
                        ));
                    }

                    // Negative controls on the smallest case: reject misaligned k_cache,
                    // undersized partial, and `tokens > 16`.
                    if tr_tokens == 2 && fmt == KvFormat::Int8 {
                        let bad_k = kb
                            .byte_slice(4, kb.len() - 4)
                            .map_err(|e| gpu_err("tree_r8.bad_k", e))?;
                        let tiny_p = device
                            .buffer(64)
                            .map_err(|e| gpu_err("tree_r8.tiny_p", e))?;
                        let enc_bad = device.encode().map_err(|e| gpu_err("tree_r8.enc_bad", e))?;
                        if encode_block_sparse_gqa_tree_buf_tensor_r8(
                            &enc_bad, shape, tr_base, &mask_b, anc_off, &q_b, &bad_k, vb, &blk_b,
                            &qe_b, &out_r8, &part_b, &meta_b, 1,
                        )
                        .is_ok()
                        {
                            return Err(
                                "tree_buf_tensor_r8 accepted 4-byte misaligned k_cache".to_owned()
                            );
                        }
                        if encode_block_sparse_gqa_tree_buf_tensor_r8(
                            &enc_bad, shape, tr_base, &mask_b, anc_off, &q_b, kb, vb, &blk_b,
                            &qe_b, &out_r8, &tiny_p, &meta_b, 1,
                        )
                        .is_ok()
                        {
                            return Err("tree_buf_tensor_r8 accepted undersized partial workspace"
                                .to_owned());
                        }
                        drop(enc_bad);
                    }
                }
            }
        }

        // 13b. BF16 block indexer (`block_pool_rmsnorm_mrope_bf16`,
        //      `block_indexer_q_rmsnorm_mrope_bf16`, `block_indexer_q_f32_rmsnorm_mrope_bf16`,
        //      `block_indexer_score_bf16`, `block_indexer_score_tensor_bf16`), including
        //      long-context 100K+ MRoPE coordinates.
        for &(idx_tokens, idx_blocks, pos_base) in
            &[(1usize, 17usize, 0usize), (19usize, 131usize, 100_000usize)]
        {
            let idx_heads = 4usize;
            let idx_hd = 128usize;
            let idx_rot = 64usize;
            let idx_bs = 4usize;
            let idx_eps = 1e-6f32;
            let idx_theta = 1e7f32;
            let mrope_sec = [11u32, 11, 10];
            let raw_tok_count = idx_blocks * idx_bs;
            let query_off = raw_tok_count - idx_tokens;

            let raw_k_f32 = prng_f32(raw_tok_count * idx_hd, 0xA413_0201 ^ idx_blocks as u64, 1.1);
            let raw_k_bf16: Vec<u16> = raw_k_f32.iter().map(|&v| bf16_rne_bits(v)).collect();
            let k_norm_w: Vec<f32> = prng_f32(idx_hd, 0xA413_0202, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let q_norm_w: Vec<f32> = prng_f32(idx_hd, 0xA413_0203, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let q_in_raw = prng_f32(
                idx_tokens * idx_heads * idx_hd,
                0xA413_0204 ^ idx_tokens as u64,
                1.1,
            );
            let q_in_bf16: Vec<u16> = q_in_raw.iter().map(|&v| bf16_rne_bits(v)).collect();
            let q_in_f32_quant: Vec<f32> = q_in_bf16.iter().map(|&u| bf16_to_f32(u)).collect();

            let selector = build_interleaved_mrope_selector(mrope_sec, idx_rot)
                .map_err(|e| format!("mrope selector: {e}"))?;
            let mut all_pos = Vec::with_capacity(raw_tok_count * 3);
            for p in 0..raw_tok_count {
                let c = (pos_base + p) as i32;
                all_pos.extend_from_slice(&[c, c + 3, c + 7]);
            }
            let mut blk_pos = Vec::with_capacity(idx_blocks * 3);
            for b in 0..idx_blocks {
                let c = (pos_base + b * idx_bs) as i32;
                blk_pos.extend_from_slice(&[c, c + 3, c + 7]);
            }

            // Exact FP64 CPU reference for BF16 pooled keys, BF16 rotated queries, and FP64 ReLU scores.
            let rot_half = idx_rot / 2;
            let mut ref_pooled_f32 = vec![0.0f32; idx_blocks * idx_hd];
            for b in 0..idx_blocks {
                let mut mean = [0.0f64; 128];
                let mut sq = 0.0f64;
                for d in 0..idx_hd {
                    let mut s = 0.0f64;
                    for j in 0..idx_bs {
                        s += f64::from(bf16_to_f32(raw_k_bf16[(b * idx_bs + j) * idx_hd + d]));
                    }
                    mean[d] = s / (idx_bs as f64);
                    sq += mean[d] * mean[d];
                }
                let inv_rms = 1.0 / (sq / (idx_hd as f64) + f64::from(idx_eps)).sqrt();
                let mut normed = [0.0f64; 128];
                for d in 0..idx_hd {
                    normed[d] = mean[d] * inv_rms * f64::from(k_norm_w[d]);
                }
                for i in 0..rot_half {
                    let axis = usize::from(selector[i]);
                    let coord = f64::from(blk_pos[b * 3 + axis]);
                    let freq =
                        coord * f64::from(idx_theta).powf(-2.0 * (i as f64) / (idx_rot as f64));
                    let (sf, cf) = freq.sin_cos();
                    let x0 = normed[i];
                    let x1 = normed[i + rot_half];
                    ref_pooled_f32[b * idx_hd + i] =
                        bf16_to_f32(bf16_rne_bits((x0 * cf - x1 * sf) as f32));
                    ref_pooled_f32[b * idx_hd + i + rot_half] =
                        bf16_to_f32(bf16_rne_bits((x0 * sf + x1 * cf) as f32));
                }
                for d in idx_rot..idx_hd {
                    ref_pooled_f32[b * idx_hd + d] = bf16_to_f32(bf16_rne_bits(normed[d] as f32));
                }
            }

            let mut ref_q_rot_f32 = vec![0.0f32; idx_tokens * idx_heads * idx_hd];
            for t in 0..idx_tokens {
                let p_row = query_off + t;
                for h in 0..idx_heads {
                    let base = (t * idx_heads + h) * idx_hd;
                    let mut sq = 0.0f64;
                    for d in 0..idx_hd {
                        let v = f64::from(q_in_f32_quant[base + d]);
                        sq += v * v;
                    }
                    let inv_rms = 1.0 / (sq / (idx_hd as f64) + f64::from(idx_eps)).sqrt();
                    let mut normed = [0.0f64; 128];
                    for d in 0..idx_hd {
                        normed[d] =
                            f64::from(q_in_f32_quant[base + d]) * inv_rms * f64::from(q_norm_w[d]);
                    }
                    for i in 0..rot_half {
                        let axis = usize::from(selector[i]);
                        let coord = f64::from(all_pos[p_row * 3 + axis]);
                        let freq =
                            coord * f64::from(idx_theta).powf(-2.0 * (i as f64) / (idx_rot as f64));
                        let (sf, cf) = freq.sin_cos();
                        let x0 = normed[i];
                        let x1 = normed[i + rot_half];
                        ref_q_rot_f32[base + i] =
                            bf16_to_f32(bf16_rne_bits((x0 * cf - x1 * sf) as f32));
                        ref_q_rot_f32[base + i + rot_half] =
                            bf16_to_f32(bf16_rne_bits((x0 * sf + x1 * cf) as f32));
                    }
                    for d in idx_rot..idx_hd {
                        ref_q_rot_f32[base + d] = bf16_to_f32(bf16_rne_bits(normed[d] as f32));
                    }
                }
            }

            let raw_k_act = RawBf16Act::unpadded(
                device
                    .buffer_from_bytes(&u16_bytes(&raw_k_bf16))
                    .map_err(|e| gpu_err("bf16 raw_k", e))?,
                raw_tok_count,
                idx_hd,
            )
            .map_err(|e| gpu_err("RawBf16Act raw_k", e))?;
            let pooled_k_act = RawBf16Act::unpadded(
                device
                    .buffer(idx_blocks * idx_hd * 2)
                    .map_err(|e| gpu_err("bf16 pooled_k", e))?,
                idx_blocks,
                idx_hd,
            )
            .map_err(|e| gpu_err("RawBf16Act pooled_k", e))?;
            let q_in_bf16_act = RawBf16Act::unpadded(
                device
                    .buffer_from_bytes(&u16_bytes(&q_in_bf16))
                    .map_err(|e| gpu_err("bf16 q_in", e))?,
                idx_tokens,
                idx_heads * idx_hd,
            )
            .map_err(|e| gpu_err("RawBf16Act q_in", e))?;
            let q_in_f32_act = F32Act::new(
                device
                    .buffer_from_bytes(&f32_bytes(&q_in_f32_quant))
                    .map_err(|e| gpu_err("f32 q_in", e))?,
                idx_tokens,
                idx_heads * idx_hd,
            )
            .map_err(|e| gpu_err("F32Act q_in", e))?;
            let q_rot_bf16_act = RawBf16Act::unpadded(
                device
                    .buffer(idx_tokens * idx_heads * idx_hd * 2)
                    .map_err(|e| gpu_err("q_rot_bf16", e))?,
                idx_tokens,
                idx_heads * idx_hd,
            )
            .map_err(|e| gpu_err("RawBf16Act q_rot", e))?;
            let q_rot_f32q_act = RawBf16Act::unpadded(
                device
                    .buffer(idx_tokens * idx_heads * idx_hd * 2)
                    .map_err(|e| gpu_err("q_rot_f32q", e))?,
                idx_tokens,
                idx_heads * idx_hd,
            )
            .map_err(|e| gpu_err("RawBf16Act q_rot_f32q", e))?;

            let k_norm_buf = device
                .buffer_from_bytes(&f32_bytes(&k_norm_w))
                .map_err(|e| gpu_err("k_norm_buf", e))?;
            let q_norm_buf = device
                .buffer_from_bytes(&f32_bytes(&q_norm_w))
                .map_err(|e| gpu_err("q_norm_buf", e))?;
            let pos_buf = device
                .buffer_from_bytes(&i32_bytes(&all_pos))
                .map_err(|e| gpu_err("pos_buf", e))?;
            let blk_pos_buf = device
                .buffer_from_bytes(&i32_bytes(&blk_pos))
                .map_err(|e| gpu_err("blk_pos_buf", e))?;
            let sel_buf = device
                .buffer_from_bytes(&selector)
                .map_err(|e| gpu_err("sel_buf", e))?;
            let scores_out_buf = device
                .buffer(idx_tokens * idx_blocks * 4)
                .map_err(|e| gpu_err("scores_out_buf", e))?;

            let pool_shape = BlockPoolRmsNormMropeShape::new(
                idx_blocks, idx_bs, idx_hd, idx_rot, 0, 0, 0, idx_eps, idx_theta,
            )
            .map_err(|e| gpu_err("BlockPoolRmsNormMropeShape", e))?;
            let qprep_shape = BlockIndexerQPrepShape::new(
                idx_tokens, idx_heads, idx_hd, idx_rot, query_off, false, true, idx_eps, idx_theta,
            )
            .map_err(|e| gpu_err("BlockIndexerQPrepShape", e))?;
            let score_shape = BlockIndexerScoreShape::new(
                idx_tokens, idx_heads, idx_hd, idx_blocks, idx_bs, query_off,
            )
            .map_err(|e| gpu_err("BlockIndexerScoreShape bf16", e))?;

            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode bf16 indexer", e))?;
            encode_block_pool_rmsnorm_mrope_bf16(
                &enc,
                pool_shape,
                &raw_k_act,
                &k_norm_buf,
                &blk_pos_buf,
                &sel_buf,
                &pooled_k_act,
            )
            .map_err(|e| gpu_err("block_pool_rmsnorm_mrope_bf16", e))?;
            encode_block_indexer_q_rmsnorm_mrope_bf16(
                &enc,
                qprep_shape,
                &q_in_bf16_act,
                &q_norm_buf,
                &pos_buf,
                &sel_buf,
                &q_rot_bf16_act,
            )
            .map_err(|e| gpu_err("block_indexer_q_rmsnorm_mrope_bf16", e))?;
            encode_block_indexer_q_f32_rmsnorm_mrope_bf16(
                &enc,
                qprep_shape,
                &q_in_f32_act,
                &q_norm_buf,
                &pos_buf,
                &sel_buf,
                &q_rot_f32q_act,
            )
            .map_err(|e| gpu_err("block_indexer_q_f32_rmsnorm_mrope_bf16", e))?;
            encode_block_indexer_score_bf16(
                &enc,
                score_shape,
                &q_rot_bf16_act,
                &pooled_k_act,
                &scores_out_buf,
            )
            .map_err(|e| gpu_err("encode_block_indexer_score_bf16", e))?;
            enc.finish()
                .map_err(|e| gpu_err("finish bf16 indexer", e))?;

            let mut got_pooled: Vec<f32> = read_u16_vec(pooled_k_act.buf(), idx_blocks * idx_hd)?
                .into_iter()
                .map(bf16_to_f32)
                .collect();
            let mut got_q_bf16: Vec<f32> =
                read_u16_vec(q_rot_bf16_act.buf(), idx_tokens * idx_heads * idx_hd)?
                    .into_iter()
                    .map(bf16_to_f32)
                    .collect();
            let mut got_q_f32q: Vec<f32> =
                read_u16_vec(q_rot_f32q_act.buf(), idx_tokens * idx_heads * idx_hd)?
                    .into_iter()
                    .map(bf16_to_f32)
                    .collect();

            let (ap, rp) = check_parity(
                "block_pool_rmsnorm_mrope_bf16",
                &ref_pooled_f32,
                &mut got_pooled,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            let (aq1, rq1) = check_parity(
                "block_indexer_q_rmsnorm_mrope_bf16",
                &ref_q_rot_f32,
                &mut got_q_bf16,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            let (aq2, rq2) = check_parity(
                "block_indexer_q_f32_rmsnorm_mrope_bf16",
                &ref_q_rot_f32,
                &mut got_q_f32q,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            worst_abs = worst_abs.max(ap).max(aq1).max(aq2);
            worst_rel = worst_rel.max(rp).max(rq1).max(rq2);

            let mut got_scores = read_f32_vec(&scores_out_buf, idx_tokens * idx_blocks)?;
            let mut ref_scores = vec![0.0f32; idx_tokens * idx_blocks];
            let inv_sqrt = 1.0 / (idx_hd as f64).sqrt();
            for t in 0..idx_tokens {
                let complete = (query_off + t + 1) / idx_bs;
                for b in 0..idx_blocks {
                    if b >= complete {
                        if !got_scores[t * idx_blocks + b].is_infinite()
                            || got_scores[t * idx_blocks + b].is_sign_positive()
                        {
                            return Err(format!(
                                "block_indexer_score_bf16 masked slot ({t}, {b}) expected -inf, got {}",
                                got_scores[t * idx_blocks + b]
                            ));
                        }
                        got_scores[t * idx_blocks + b] = 0.0;
                        continue;
                    }
                    let mut total = 0.0f64;
                    for h in 0..idx_heads {
                        let q_base = (t * idx_heads + h) * idx_hd;
                        let mut dot = 0.0f64;
                        for d in 0..idx_hd {
                            dot += f64::from(ref_q_rot_f32[q_base + d])
                                * f64::from(ref_pooled_f32[b * idx_hd + d]);
                        }
                        if dot > 0.0 {
                            total += dot;
                        }
                    }
                    ref_scores[t * idx_blocks + b] = (total * inv_sqrt) as f32;
                }
            }
            let score_label = if idx_tokens >= 2 && idx_blocks >= 64 {
                "block_indexer_score_tensor_bf16"
            } else {
                "block_indexer_score_bf16"
            };
            let (asc, rsc) = check_parity(
                score_label,
                &ref_scores,
                &mut got_scores,
                2.5e-2,
                2.5e-2,
                false,
            )?;
            worst_abs = worst_abs.max(asc);
            worst_rel = worst_rel.max(rsc);
            let mut perturbed_scores = got_scores;
            if check_parity(
                score_label,
                &ref_scores,
                &mut perturbed_scores,
                2.5e-2,
                2.5e-2,
                true,
            )
            .is_ok()
            {
                return Err(format!(
                    "{score_label} negative-control perturbation was not rejected"
                ));
            }
            cases += 4;
        }
    }

    // 12. Multi-lane batched QSA verify (`block_indexer_q_f32_mrope_bf16_batched8` +
    //     `block_indexer_score_bf16_batched8` + `block_indexer_topk_batched8` +
    //     `block_sparse_gqa_tree_buf_tensor_hd256_{bf16,int8}_r8_batched8`) vs single-lane
    //     reference (`lanes = 2`, heterogeneous sparse+dense KV lengths & tree masks).
    if device.supports_block_sparse_tensor() {
        let nq = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let kv_dim = nkv * hd;
        let idx_heads = 4usize;
        let idx_hd = 128usize;
        let idx_q_cols = idx_heads * idx_hd;
        let idx_rot = 64usize;
        let block_size = 16usize;
        let topk_blocks = 8usize;
        let theta = 10_000_000.0f32;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let lane_tokens = [8usize, 5usize];
        let lane_old_lens = [256usize, 96usize];
        let lane_active_blocks = [lane_old_lens[0] / block_size, lane_old_lens[1] / block_size];
        let lane_sparse = [
            lane_active_blocks[0] > topk_blocks,
            lane_active_blocks[1] > topk_blocks,
        ];
        let total_rows = lane_tokens[0] + lane_tokens[1];
        let max_ctx = 320usize;
        let max_blocks = max_ctx / block_size;
        let score_stride = lane_active_blocks[0].max(lane_active_blocks[1]);

        let selector_bytes = build_interleaved_mrope_selector([11, 11, 10], idx_rot)
            .map_err(|e| gpu_err("batched8.selector_build", e))?;
        let selector_buf = device
            .buffer_from_bytes(&selector_bytes)
            .map_err(|e| gpu_err("batched8.selector", e))?;
        let q_idx_norm_host = prng_f32(total_rows * idx_q_cols, 0xB801_0001, 0.5);
        let q_idx_norm_buf = device
            .buffer_from_bytes(&f32_bytes(&q_idx_norm_host))
            .map_err(|e| gpu_err("batched8.q_idx_norm", e))?;
        let q_idx_norm_act = F32Act::new(q_idx_norm_buf.clone(), total_rows, idx_q_cols)
            .map_err(|e| gpu_err("batched8.q_idx_norm_act", e))?;
        let q_attn_host = prng_f32(total_rows * nq * hd, 0xB801_0002, 0.25);
        let q_attn_buf = device
            .buffer_from_bytes(&f32_bytes(&q_attn_host))
            .map_err(|e| gpu_err("batched8.q_attn", e))?;
        let anc0_vals: Vec<u8> = [
            0b0000_0001u32,
            0b0000_0011,
            0b0000_0111,
            0b0000_1011,
            0b0001_0001,
            0b0011_0001,
            0b0111_0001,
            0b1011_0001,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let anc1_vals: Vec<u8> = [
            0b0000_0001u32,
            0b0000_0011,
            0b0000_0101,
            0b0000_1101,
            0b0001_0011,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let anc0_buf = device
            .buffer_from_bytes(&anc0_vals)
            .map_err(|e| gpu_err("batched8.anc0", e))?;
        let anc1_buf = device
            .buffer_from_bytes(&anc1_vals)
            .map_err(|e| gpu_err("batched8.anc1", e))?;

        let mut pos_bufs = Vec::new();
        let mut pooled_acts = Vec::new();
        let mut k_f32_host = Vec::new();
        let mut v_f32_host = Vec::new();
        for lane in 0..2 {
            let mut pos = vec![0i32; max_ctx * 3];
            for r in 0..max_ctx {
                let p = (r + lane * 17) as i32;
                pos[r * 3] = p;
                pos[r * 3 + 1] = p;
                pos[r * 3 + 2] = p;
            }
            pos_bufs.push(
                device
                    .buffer_from_bytes(&i32_bytes(&pos))
                    .map_err(|e| gpu_err("batched8.pos", e))?,
            );
            let pk_u16: Vec<u16> = prng_f32(max_blocks * idx_hd, 0xB802 + lane as u64, 0.5)
                .into_iter()
                .map(bf16_rne_bits)
                .collect();
            let pk_buf = device
                .buffer_from_bytes(&u16_bytes(&pk_u16))
                .map_err(|e| gpu_err("batched8.pk", e))?;
            pooled_acts.push(
                RawBf16Act::unpadded(pk_buf, max_blocks, idx_hd)
                    .map_err(|e| gpu_err("batched8.pk_act", e))?,
            );
            k_f32_host.push(prng_f32(
                (lane_old_lens[lane] + lane_tokens[lane]) * kv_dim,
                0xB803 + lane as u64,
                0.3,
            ));
            v_f32_host.push(prng_f32(
                (lane_old_lens[lane] + lane_tokens[lane]) * kv_dim,
                0xB804 + lane as u64,
                0.3,
            ));
        }

        let partial_cap = 8 * 1024 * 1024usize;
        let meta_cap = 512 * 1024usize;
        let row_offsets = [0usize, lane_tokens[0]];
        let ancs = [&anc0_buf, &anc1_buf];

        for kv_format in [KvFormat::Bf16, KvFormat::Int8] {
            let (kv_row_bytes, kv_scales_offset) = match kv_format {
                KvFormat::Bf16 => (kv_dim * 2, 0usize),
                KvFormat::Int8 => (
                    state_codec_i8_b32_layer_bytes(kv_dim),
                    state_codec_i8_b32_scales_offset(kv_dim),
                ),
                KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
            };
            let mut k_caches = Vec::new();
            let mut v_caches = Vec::new();
            for lane in 0..2 {
                let rows = lane_old_lens[lane] + lane_tokens[lane];
                let kf_buf = device
                    .buffer_from_bytes(&f32_bytes(&k_f32_host[lane]))
                    .map_err(|e| gpu_err("batched8.kf", e))?;
                let vf_buf = device
                    .buffer_from_bytes(&f32_bytes(&v_f32_host[lane]))
                    .map_err(|e| gpu_err("batched8.vf", e))?;
                let kc = device
                    .buffer(rows * kv_row_bytes)
                    .map_err(|e| gpu_err("batched8.kc", e))?;
                let vc = device
                    .buffer(rows * kv_row_bytes)
                    .map_err(|e| gpu_err("batched8.vc", e))?;
                let enc = device.encode().map_err(|e| gpu_err("batched8.kv_enc", e))?;
                match kv_format {
                    KvFormat::Bf16 => {
                        let s = StateCodecShape::packed_bf16(rows, kv_dim)
                            .map_err(|e| gpu_err("batched8.bf16_shape", e))?;
                        encode_state_codec_f32_to_bf16(&enc, s, &kf_buf, 0, &kc, 0)
                            .map_err(|e| gpu_err("batched8.k_bf16", e))?;
                        encode_state_codec_f32_to_bf16(&enc, s, &vf_buf, 0, &vc, 0)
                            .map_err(|e| gpu_err("batched8.v_bf16", e))?;
                    }
                    KvFormat::Int8 => {
                        let s = StateCodecShape {
                            layers: rows,
                            elements_per_layer: kv_dim,
                            state_layer_bytes: kv_dim * 4,
                            encoded_layer_bytes: kv_row_bytes,
                        };
                        encode_state_codec_quantize_i8_b32(&enc, s, &kf_buf, 0, &kc, 0)
                            .map_err(|e| gpu_err("batched8.k_i8", e))?;
                        encode_state_codec_quantize_i8_b32(&enc, s, &vf_buf, 0, &vc, 0)
                            .map_err(|e| gpu_err("batched8.v_i8", e))?;
                    }
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                }
                enc.finish().map_err(|e| gpu_err("batched8.kv_fin", e))?;
                k_caches.push(kc);
                v_caches.push(vc);
            }

            let q_rot_b = device
                .buffer(total_rows * idx_q_cols * 2)
                .map_err(|e| gpu_err("batched8.q_rot", e))?;
            let q_rot_act = RawBf16Act::unpadded(q_rot_b, total_rows, idx_q_cols)
                .map_err(|e| gpu_err("batched8.q_rot_act", e))?;
            let scores_b = device
                .buffer(total_rows * score_stride * 4)
                .map_err(|e| gpu_err("batched8.scores", e))?;
            let topk_b = device
                .buffer(total_rows * topk_blocks * 4)
                .map_err(|e| gpu_err("batched8.topk", e))?;
            let qends_b = device
                .buffer(total_rows * 4)
                .map_err(|e| gpu_err("batched8.qends", e))?;
            let out_b = device
                .buffer(total_rows * nq * hd * 4)
                .map_err(|e| gpu_err("batched8.out", e))?;
            let partial_b = device
                .buffer(partial_cap)
                .map_err(|e| gpu_err("batched8.partial", e))?;
            let meta_b = device
                .buffer(meta_cap)
                .map_err(|e| gpu_err("batched8.meta", e))?;

            let cfg = BlockSparseTreeBufR8Batched8Config {
                num_q_heads: nq,
                num_kv_heads: nkv,
                head_dim: hd,
                block_size,
                topk_stride: topk_blocks,
                kv_format,
                kv_row_bytes,
                kv_scales_offset,
                scale,
            };
            let attn_lanes = [
                BlockSparseTreeBufR8Lane {
                    row_offset: 0,
                    tokens: lane_tokens[0],
                    topk_blocks: if lane_sparse[0] {
                        topk_blocks
                    } else {
                        lane_active_blocks[0]
                    },
                    cache_len: lane_old_lens[0] + lane_tokens[0],
                    tree_base: lane_old_lens[0],
                    anc_mask_offset: 0,
                    k_cache: &k_caches[0],
                    v_cache: &v_caches[0],
                    anc_masks_buf: &anc0_buf,
                },
                BlockSparseTreeBufR8Lane {
                    row_offset: lane_tokens[0],
                    tokens: lane_tokens[1],
                    topk_blocks: if lane_sparse[1] {
                        topk_blocks
                    } else {
                        lane_active_blocks[1]
                    },
                    cache_len: lane_old_lens[1] + lane_tokens[1],
                    tree_base: lane_old_lens[1],
                    anc_mask_offset: 0,
                    k_cache: &k_caches[1],
                    v_cache: &v_caches[1],
                    anc_masks_buf: &anc1_buf,
                },
            ];
            let splits = select_block_sparse_tree_r8_batched8_splits(
                cfg,
                &attn_lanes,
                partial_cap,
                meta_cap,
            );
            let enc = device.encode().map_err(|e| gpu_err("batched8.enc", e))?;
            encode_block_indexer_q_f32_mrope_bf16_batched8(
                &enc,
                idx_heads,
                idx_hd,
                idx_rot,
                theta,
                &q_idx_norm_act,
                &selector_buf,
                &q_rot_act,
                &[
                    BlockIndexerQPrepLane {
                        row_offset: 0,
                        tokens: lane_tokens[0],
                        pos_offset: lane_old_lens[0],
                        positions: &pos_bufs[0],
                    },
                    BlockIndexerQPrepLane {
                        row_offset: lane_tokens[0],
                        tokens: lane_tokens[1],
                        pos_offset: lane_old_lens[1],
                        positions: &pos_bufs[1],
                    },
                ],
            )
            .map_err(|e| gpu_err("batched8.q_prep", e))?;
            encode_block_indexer_score_bf16_batched8(
                &enc,
                idx_heads,
                idx_hd,
                block_size,
                score_stride,
                &q_rot_act,
                &scores_b,
                &[
                    BlockIndexerScoreBf16Lane {
                        row_offset: 0,
                        tokens: lane_tokens[0],
                        num_blocks: lane_active_blocks[0],
                        query_offset: lane_old_lens[0],
                        pooled_k: &pooled_acts[0],
                    },
                    BlockIndexerScoreBf16Lane {
                        row_offset: lane_tokens[0],
                        tokens: lane_tokens[1],
                        num_blocks: 0,
                        query_offset: lane_old_lens[1],
                        pooled_k: &pooled_acts[1],
                    },
                ],
            )
            .map_err(|e| gpu_err("batched8.score", e))?;
            encode_block_indexer_topk_batched8(
                &enc,
                block_size,
                score_stride,
                topk_blocks,
                &scores_b,
                &topk_b,
                &qends_b,
                &[
                    BlockIndexerTopkLane {
                        row_offset: 0,
                        tokens: lane_tokens[0],
                        num_blocks: lane_active_blocks[0],
                        topk_blocks,
                        query_offset: lane_old_lens[0],
                        dense_only: false,
                    },
                    BlockIndexerTopkLane {
                        row_offset: lane_tokens[0],
                        tokens: lane_tokens[1],
                        num_blocks: 0,
                        topk_blocks: lane_active_blocks[1],
                        query_offset: lane_old_lens[1],
                        dense_only: true,
                    },
                ],
            )
            .map_err(|e| gpu_err("batched8.topk", e))?;
            encode_block_sparse_gqa_tree_buf_tensor_r8_batched8(
                &enc,
                cfg,
                &attn_lanes,
                &q_attn_buf,
                &topk_b,
                &qends_b,
                &out_b,
                &partial_b,
                &meta_b,
                splits,
            )
            .map_err(|e| gpu_err("batched8.attn", e))?;
            enc.finish().map_err(|e| gpu_err("batched8.fin", e))?;

            let out_b_host = read_f32_vec(&out_b, total_rows * nq * hd)?;
            for lane in 0..2 {
                let rows = lane_tokens[lane];
                let old_len = lane_old_lens[lane];
                let active_blocks = lane_active_blocks[lane];
                let eff_topk = if lane_sparse[lane] {
                    topk_blocks
                } else {
                    active_blocks
                };
                let qn_lane = device
                    .buffer_view(
                        &q_idx_norm_buf,
                        row_offsets[lane] * idx_q_cols * 4,
                        rows * idx_q_cols * 4,
                    )
                    .map_err(|e| gpu_err("batched8.ref_qn", e))?;
                let qr_ref = device
                    .buffer(rows * idx_q_cols * 2)
                    .map_err(|e| gpu_err("batched8.ref_qr", e))?;
                let sc_ref = device
                    .buffer(rows * active_blocks.max(1) * 4)
                    .map_err(|e| gpu_err("batched8.ref_sc", e))?;
                let tk_ref = device
                    .buffer(rows * eff_topk * 4)
                    .map_err(|e| gpu_err("batched8.ref_tk", e))?;
                let qe_ref = device
                    .buffer(rows * 4)
                    .map_err(|e| gpu_err("batched8.ref_qe", e))?;
                let qa_lane = device
                    .buffer_view(
                        &q_attn_buf,
                        row_offsets[lane] * nq * hd * 4,
                        rows * nq * hd * 4,
                    )
                    .map_err(|e| gpu_err("batched8.ref_qa", e))?;
                let out_ref = device
                    .buffer(rows * nq * hd * 4)
                    .map_err(|e| gpu_err("batched8.ref_out", e))?;
                let p_ref = device
                    .buffer(partial_cap)
                    .map_err(|e| gpu_err("batched8.ref_p", e))?;
                let m_ref = device
                    .buffer(meta_cap)
                    .map_err(|e| gpu_err("batched8.ref_m", e))?;

                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("batched8.ref_enc", e))?;
                if lane_sparse[lane] {
                    let qn_act = F32Act::new(qn_lane, rows, idx_q_cols)
                        .map_err(|e| gpu_err("batched8.ref_qn_act", e))?;
                    let qr_act = RawBf16Act::unpadded(qr_ref, rows, idx_q_cols)
                        .map_err(|e| gpu_err("batched8.ref_qr_act", e))?;
                    encode_block_indexer_q_f32_mrope_bf16_batched8(
                        &enc,
                        idx_heads,
                        idx_hd,
                        idx_rot,
                        theta,
                        &qn_act,
                        &selector_buf,
                        &qr_act,
                        &[BlockIndexerQPrepLane {
                            row_offset: 0,
                            tokens: rows,
                            pos_offset: old_len,
                            positions: &pos_bufs[lane],
                        }],
                    )
                    .map_err(|e| gpu_err("batched8.ref_qprep", e))?;
                    encode_block_indexer_score_bf16(
                        &enc,
                        BlockIndexerScoreShape::new(
                            rows,
                            idx_heads,
                            idx_hd,
                            active_blocks,
                            block_size,
                            old_len,
                        )
                        .map_err(|e| gpu_err("batched8.ref_sc_shape", e))?,
                        &qr_act,
                        &pooled_acts[lane],
                        &sc_ref,
                    )
                    .map_err(|e| gpu_err("batched8.ref_score", e))?;
                    encode_block_indexer_topk(
                        &enc,
                        BlockIndexerTopkShape::new(
                            rows,
                            active_blocks,
                            eff_topk,
                            block_size,
                            old_len,
                            false,
                        )
                        .map_err(|e| gpu_err("batched8.ref_tk_shape", e))?,
                        &sc_ref,
                        &tk_ref,
                        &qe_ref,
                    )
                    .map_err(|e| gpu_err("batched8.ref_topk", e))?;
                } else {
                    encode_block_indexer_topk(
                        &enc,
                        BlockIndexerTopkShape::new(rows, 0, eff_topk, block_size, old_len, true)
                            .map_err(|e| gpu_err("batched8.ref_tk_d_shape", e))?,
                        &sc_ref,
                        &tk_ref,
                        &qe_ref,
                    )
                    .map_err(|e| gpu_err("batched8.ref_topk_d", e))?;
                }
                let direct_shape = BlockSparseGqaDirectShape::new(
                    rows,
                    nq,
                    nkv,
                    hd,
                    eff_topk,
                    block_size,
                    old_len + rows,
                    kv_format,
                    kv_row_bytes,
                    kv_scales_offset,
                    scale,
                )
                .map_err(|e| gpu_err("batched8.ref_dir_shape", e))?;
                let ref_splits =
                    plan_block_sparse_splits_r8(direct_shape, BLOCK_SPARSE_MAX_SPLITS).0;
                encode_block_sparse_gqa_tree_buf_tensor_r8(
                    &enc,
                    direct_shape,
                    old_len,
                    ancs[lane],
                    0,
                    &qa_lane,
                    &k_caches[lane],
                    &v_caches[lane],
                    &tk_ref,
                    &qe_ref,
                    &out_ref,
                    &p_ref,
                    &m_ref,
                    ref_splits,
                )
                .map_err(|e| gpu_err("batched8.ref_attn", e))?;
                enc.finish().map_err(|e| gpu_err("batched8.ref_fin", e))?;

                let ref_out = read_f32_vec(&out_ref, rows * nq * hd)?;
                let mut got_lane = out_b_host
                    [row_offsets[lane] * nq * hd..(row_offsets[lane] + rows) * nq * hd]
                    .to_vec();
                let label = format!("qsa_verify_batched8({kv_format:?},lane={lane})");
                let (a, r) = check_parity(&label, &ref_out, &mut got_lane, 1.0e-3, 1.0e-3, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                let mut pert = got_lane;
                if check_parity(&label, &ref_out, &mut pert, 1.0e-3, 1.0e-3, true).is_ok() {
                    return Err(format!(
                        "{label} negative-control perturbation was not rejected"
                    ));
                }
                cases += 1;
            }
        }
    }

    // 13. Batched Phase-0 tree compaction (`capture_compact_tree_rows_batched8`,
    //     `gdn_compact_tree_pending_batched30`, `qsa_compact_tree_kv_batched10`)
    //     vs single-lane reference (bit-exact + negative-control).
    {
        let path0: &[usize] = &[0, 2, 4, 6];
        let path1: &[usize] = &[0, 1, 3, 5, 7];
        let paths: [&[usize]; 2] = [path0, path1];

        let hidden = 512usize;
        let cap_rows_total = 20usize;
        let cap_offs = [0usize, 10usize];
        let mut cap_b = Vec::new();
        let mut cap_r = Vec::new();
        for s in 0..3 {
            let init = prng_f32(cap_rows_total * hidden, 0xC001 + s as u64, 1.0);
            cap_b.push(
                device
                    .buffer_from_bytes(&f32_bytes(&init))
                    .map_err(|e| gpu_err("p0.cap_b", e))?,
            );
            cap_r.push(
                device
                    .buffer_from_bytes(&f32_bytes(&init))
                    .map_err(|e| gpu_err("p0.cap_r", e))?,
            );
        }
        let slot_refs: Vec<&Buffer> = cap_b.iter().collect();
        let enc = device.encode().map_err(|e| gpu_err("p0.cap_enc", e))?;
        encode_capture_compact_tree_rows_batched8(
            &enc,
            hidden,
            &slot_refs,
            &[
                CaptureCompactTreeLane {
                    row_offset: cap_offs[0],
                    path: path0,
                },
                CaptureCompactTreeLane {
                    row_offset: cap_offs[1],
                    path: path1,
                },
            ],
        )
        .map_err(|e| gpu_err("p0.cap_batched", e))?;
        enc.finish().map_err(|e| gpu_err("p0.cap_fin", e))?;

        let tmp_cap = device
            .buffer(8 * hidden * 4)
            .map_err(|e| gpu_err("p0.tmp_cap", e))?;
        for (lane, path) in paths.iter().enumerate() {
            let p_i32: Vec<i32> = path.iter().map(|&x| x as i32).collect();
            let pbuf = device
                .buffer_from_bytes(&i32_bytes(&p_i32))
                .map_err(|e| gpu_err("p0.pbuf", e))?;
            let max_node = path.iter().copied().max().unwrap_or(0);
            let row_bytes = hidden * 4;
            let enc = device.encode().map_err(|e| gpu_err("p0.cap_ref_enc", e))?;
            for slot in &cap_r {
                let src = device
                    .buffer_view(slot, cap_offs[lane] * row_bytes, (max_node + 1) * row_bytes)
                    .map_err(|e| gpu_err("p0.cap_src", e))?;
                let dst = device
                    .buffer_view(slot, cap_offs[lane] * row_bytes, path.len() * row_bytes)
                    .map_err(|e| gpu_err("p0.cap_dst", e))?;
                encode_gdn_gather_rows_f32(&enc, &src, &tmp_cap, &pbuf, path.len(), hidden)
                    .map_err(|e| gpu_err("p0.cap_gather", e))?;
                encode_gdn_copy_f32(&enc, &tmp_cap, &dst, path.len() * hidden)
                    .map_err(|e| gpu_err("p0.cap_copy", e))?;
            }
            enc.finish().map_err(|e| gpu_err("p0.cap_ref_fin", e))?;
        }
        for s in 0..3 {
            let expected = read_f32_vec(&cap_r[s], cap_rows_total * hidden)?;
            let mut got = read_f32_vec(&cap_b[s], cap_rows_total * hidden)?;
            let (a, r) = check_parity(
                "capture_compact_tree_rows_batched8",
                &expected,
                &mut got,
                0.0,
                0.0,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            if s == 0 {
                let mut pert = got;
                if check_parity(
                    "capture_compact_tree_rows_batched8",
                    &expected,
                    &mut pert,
                    1.0e-5,
                    1.0e-5,
                    true,
                )
                .is_ok()
                {
                    return Err(
                        "capture_compact_tree_rows_batched8 negative-control was not rejected"
                            .into(),
                    );
                }
            }
            cases += 1;
        }

        let conv_dim = 512usize;
        let hv = 16usize;
        let cap_rows = 16usize;
        let conv_elems = cap_rows * conv_dim;
        let gate_elems = cap_rows * hv;
        let slot_elems = 2 * conv_elems + 2 * gate_elems;
        let mut gdn_b = Vec::new();
        let mut gdn_r = Vec::new();
        let cur_slots = [0usize, 1usize];
        for i in 0..2 {
            let init = prng_f32(2 * slot_elems, 0xC010 + i as u64, 1.0);
            gdn_b.push(
                device
                    .buffer_from_bytes(&f32_bytes(&init))
                    .map_err(|e| gpu_err("p0.gdn_b", e))?,
            );
            gdn_r.push(
                device
                    .buffer_from_bytes(&f32_bytes(&init))
                    .map_err(|e| gpu_err("p0.gdn_r", e))?,
            );
        }
        let gdn_args = [
            GdnCompactTreeSlabArg {
                slab: &gdn_b[0],
                cap_rows,
                cur_slot: cur_slots[0],
                path_idx: 0,
            },
            GdnCompactTreeSlabArg {
                slab: &gdn_b[1],
                cap_rows,
                cur_slot: cur_slots[1],
                path_idx: 1,
            },
        ];
        let enc = device.encode().map_err(|e| gpu_err("p0.gdn_enc", e))?;
        encode_gdn_compact_tree_pending_batched30(&enc, conv_dim, hv, &gdn_args, &paths)
            .map_err(|e| gpu_err("p0.gdn_batched", e))?;
        enc.finish().map_err(|e| gpu_err("p0.gdn_fin", e))?;
        for i in 0..2 {
            let path = paths[i];
            let p_i32: Vec<i32> = path.iter().map(|&x| x as i32).collect();
            let pbuf = device
                .buffer_from_bytes(&i32_bytes(&p_i32))
                .map_err(|e| gpu_err("p0.gdn_pbuf", e))?;
            let base = cur_slots[i] * slot_elems * 4;
            let qkv = device
                .buffer_view(&gdn_r[i], base, conv_elems * 4)
                .map_err(|e| gpu_err("p0.gdn_qkv", e))?;
            let conv = device
                .buffer_view(&gdn_r[i], base + conv_elems * 4, conv_elems * 4)
                .map_err(|e| gpu_err("p0.gdn_conv", e))?;
            let g = device
                .buffer_view(&gdn_r[i], base + 2 * conv_elems * 4, gate_elems * 4)
                .map_err(|e| gpu_err("p0.gdn_g", e))?;
            let beta = device
                .buffer_view(
                    &gdn_r[i],
                    base + (2 * conv_elems + gate_elems) * 4,
                    gate_elems * 4,
                )
                .map_err(|e| gpu_err("p0.gdn_beta", e))?;
            let enc = device.encode().map_err(|e| gpu_err("p0.gdn_ref_enc", e))?;
            encode_gdn_compact_tree_pending(
                &enc,
                &qkv,
                &qkv,
                &conv,
                &conv,
                &g,
                &g,
                &beta,
                &beta,
                &pbuf,
                path.len(),
                conv_dim,
                hv,
            )
            .map_err(|e| gpu_err("p0.gdn_ref", e))?;
            enc.finish().map_err(|e| gpu_err("p0.gdn_ref_fin", e))?;
            let expected = read_f32_vec(&gdn_r[i], 2 * slot_elems)?;
            let mut got = read_f32_vec(&gdn_b[i], 2 * slot_elems)?;
            let (a, r) = check_parity(
                "gdn_compact_tree_pending_batched30",
                &expected,
                &mut got,
                0.0,
                0.0,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }

        let old_lens = [32usize, 48usize];
        let kv_row_bytes = 576usize;
        let idx_row_bytes = 256usize;
        let qsa_rows = 64usize;
        let mut qk_b = Vec::new();
        let mut qv_b = Vec::new();
        let mut qi_b = Vec::new();
        let mut qk_r = Vec::new();
        let mut qv_r = Vec::new();
        let mut qi_r = Vec::new();
        for i in 0..2 {
            let kf = prng_f32(qsa_rows * (kv_row_bytes / 4), 0xC020 + i as u64, 1.0);
            let vf = prng_f32(qsa_rows * (kv_row_bytes / 4), 0xC030 + i as u64, 1.0);
            let idf = prng_f32(qsa_rows * (idx_row_bytes / 4), 0xC040 + i as u64, 1.0);
            qk_b.push(
                device
                    .buffer_from_bytes(&f32_bytes(&kf))
                    .map_err(|e| gpu_err("p0.qkb", e))?,
            );
            qk_r.push(
                device
                    .buffer_from_bytes(&f32_bytes(&kf))
                    .map_err(|e| gpu_err("p0.qkr", e))?,
            );
            qv_b.push(
                device
                    .buffer_from_bytes(&f32_bytes(&vf))
                    .map_err(|e| gpu_err("p0.qvb", e))?,
            );
            qv_r.push(
                device
                    .buffer_from_bytes(&f32_bytes(&vf))
                    .map_err(|e| gpu_err("p0.qvr", e))?,
            );
            qi_b.push(
                device
                    .buffer_from_bytes(&f32_bytes(&idf))
                    .map_err(|e| gpu_err("p0.qib", e))?,
            );
            qi_r.push(
                device
                    .buffer_from_bytes(&f32_bytes(&idf))
                    .map_err(|e| gpu_err("p0.qir", e))?,
            );
        }
        let qsa_args = [
            QsaCompactTreeKvLayerArg {
                old_len: old_lens[0],
                kv_row_bytes,
                idx_row_bytes,
                path_idx: 0,
                k_cache: &qk_b[0],
                v_cache: &qv_b[0],
                idx_raw_keys: &qi_b[0],
            },
            QsaCompactTreeKvLayerArg {
                old_len: old_lens[1],
                kv_row_bytes,
                idx_row_bytes,
                path_idx: 1,
                k_cache: &qk_b[1],
                v_cache: &qv_b[1],
                idx_raw_keys: &qi_b[1],
            },
        ];
        let enc = device.encode().map_err(|e| gpu_err("p0.qsa_enc", e))?;
        encode_qsa_compact_tree_kv_batched10(&enc, &qsa_args, &paths)
            .map_err(|e| gpu_err("p0.qsa_batched", e))?;
        enc.finish().map_err(|e| gpu_err("p0.qsa_fin", e))?;
        for i in 0..2 {
            let enc = device.encode().map_err(|e| gpu_err("p0.qsa_ref_enc", e))?;
            encode_qsa_compact_tree_kv(
                &enc,
                old_lens[i],
                paths[i],
                kv_row_bytes,
                idx_row_bytes,
                &qk_r[i],
                &qv_r[i],
                &qi_r[i],
            )
            .map_err(|e| gpu_err("p0.qsa_ref", e))?;
            enc.finish().map_err(|e| gpu_err("p0.qsa_ref_fin", e))?;
            for (tag, got_b, ref_b, count) in [
                (
                    "qsa_compact_k_batched10",
                    &qk_b[i],
                    &qk_r[i],
                    qsa_rows * (kv_row_bytes / 4),
                ),
                (
                    "qsa_compact_v_batched10",
                    &qv_b[i],
                    &qv_r[i],
                    qsa_rows * (kv_row_bytes / 4),
                ),
                (
                    "qsa_compact_idx_batched10",
                    &qi_b[i],
                    &qi_r[i],
                    qsa_rows * (idx_row_bytes / 4),
                ),
            ] {
                let expected = read_f32_vec(ref_b, count)?;
                let mut got = read_f32_vec(got_b, count)?;
                let (a, r) = check_parity(tag, &expected, &mut got, 0.0, 0.0, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }
    }

    // Fused single-token (`r = 1`) Q8G64 HC kernels:
    // `hc_down_inject_q8_g64_r1_f32` (Separate Q8 + BF16 inject, Folded Q8, MixOnly Q8)
    // and `hc_up_gated_mix_q8_g64_r1_f32` against FP64 reference.
    {
        let num_streams = 4usize;
        let hidden = 128usize;
        let lowrank = 64usize;
        let in_f = num_streams * hidden;
        let inv_scale = 1.0f32 / (num_streams as f32);
        let groups_in = in_f / 64;
        let groups_lr = lowrank / 64;
        let normed = prng_f32(in_f, 9701, 0.5);
        let normed_b = device
            .buffer_from_bytes(&f32_bytes(&normed))
            .map_err(|e| gpu_err("q8_r1.normed", e))?;

        struct Q8Fixture {
            codes: Vec<u8>,
            scales: Vec<u16>,
            biases: Vec<u16>,
            packed_buf: Buffer,
            scales_buf: Buffer,
            biases_buf: Buffer,
        }
        let make_q8_bufs = |rows: usize, cols: usize, seed: u64| -> Result<Q8Fixture, String> {
            let groups = cols / 64;
            let codes: Vec<u8> = (0..rows * cols)
                .map(|i| ((i.wrapping_mul(37 + seed as usize).wrapping_add(13)) & 0xFF) as u8)
                .collect();
            let scales: Vec<u16> = prng_f32(rows * groups, seed + 1, 0.002)
                .into_iter()
                .map(|v| bf16_bits(v.abs() + 0.0004))
                .collect();
            let biases: Vec<u16> = prng_f32(rows * groups, seed + 2, 0.015)
                .into_iter()
                .map(bf16_bits)
                .collect();
            let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
            let packed_buf = device
                .buffer_from_bytes(&codes)
                .map_err(|e| gpu_err("q8_r1.packed", e))?;
            let scales_buf = device
                .buffer_from_bytes(&s_bytes)
                .map_err(|e| gpu_err("q8_r1.scales", e))?;
            let biases_buf = device
                .buffer_from_bytes(&b_bytes)
                .map_err(|e| gpu_err("q8_r1.biases", e))?;
            Ok(Q8Fixture {
                codes,
                scales,
                biases,
                packed_buf,
                scales_buf,
                biases_buf,
            })
        };

        let down_fix = make_q8_bufs(lowrank, in_f, 9710)?;
        let inj_bf16: Vec<u16> = prng_f32(num_streams * in_f, 9720, 0.05)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let inj_bf16_bytes: Vec<u8> = inj_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let inj_bf16_b = device
            .buffer_from_bytes(&inj_bf16_bytes)
            .map_err(|e| gpu_err("q8_r1.inj_bf16", e))?;
        let up_fix = make_q8_bufs(in_f, lowrank, 9730)?;

        let down_out_b = device
            .buffer(lowrank * 4)
            .map_err(|e| gpu_err("q8_r1.down_out", e))?;
        let inj_out_b = device
            .buffer(num_streams * 4)
            .map_err(|e| gpu_err("q8_r1.inj_out", e))?;
        let mixed_out_b = device
            .buffer(hidden * 4)
            .map_err(|e| gpu_err("q8_r1.mixed_out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("q8_r1.enc", e))?;
        encode_hc_down_inject_q8_g64_r1(
            &enc,
            lowrank,
            num_streams,
            in_f,
            inv_scale,
            &normed_b,
            &down_fix.packed_buf,
            &down_fix.scales_buf,
            &down_fix.biases_buf,
            Some(&inj_bf16_b),
            &down_out_b,
            Some(&inj_out_b),
        )
        .map_err(|e| gpu_err("hc_down_inject_q8_g64_r1", e))?;
        encode_hc_up_gated_mix_q8_g64_r1(
            &enc,
            HcUpGatedMixQ8Shape::new(num_streams, hidden, lowrank)
                .map_err(|e| gpu_err("q8_r1.up_shape", e))?,
            &down_out_b,
            &normed_b,
            &up_fix.packed_buf,
            &up_fix.scales_buf,
            &up_fix.biases_buf,
            &mixed_out_b,
        )
        .map_err(|e| gpu_err("hc_up_gated_mix_q8_g64_r1", e))?;
        enc.finish().map_err(|e| gpu_err("q8_r1.fin", e))?;

        let mut want_down = vec![0.0f32; lowrank];
        for (r, slot) in want_down.iter_mut().enumerate() {
            let mut dot = 0.0f64;
            for g in 0..groups_in {
                let sc = f32::from_bits(u32::from(down_fix.scales[r * groups_in + g]) << 16) as f64;
                let bi = f32::from_bits(u32::from(down_fix.biases[r * groups_in + g]) << 16) as f64;
                for j in 0..64 {
                    let q = f64::from(down_fix.codes[r * in_f + g * 64 + j]);
                    dot += (q * sc + bi) * (normed[g * 64 + j] as f64);
                }
            }
            let v = dot * (inv_scale as f64);
            *slot = (v / (1.0 + (-v).exp())) as f32;
        }
        let mut want_inj = vec![0.0f32; num_streams];
        for (s, slot) in want_inj.iter_mut().enumerate() {
            let mut dot = 0.0f64;
            for (k, &x_val) in normed.iter().enumerate() {
                let wv = f32::from_bits(u32::from(inj_bf16[s * in_f + k]) << 16) as f64;
                dot += wv * (x_val as f64);
            }
            let v = dot * (inv_scale as f64);
            *slot = (2.0 / (1.0 + (-v).exp())) as f32;
        }
        let mut want_mixed = vec![0.0f32; hidden];
        for (d, slot) in want_mixed.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for s in 0..num_streams {
                let row = s * hidden + d;
                let mut dot = 0.0f64;
                for g in 0..groups_lr {
                    let sc =
                        f32::from_bits(u32::from(up_fix.scales[row * groups_lr + g]) << 16) as f64;
                    let bi =
                        f32::from_bits(u32::from(up_fix.biases[row * groups_lr + g]) << 16) as f64;
                    for j in 0..64 {
                        let q = f64::from(up_fix.codes[row * lowrank + g * 64 + j]);
                        dot += (q * sc + bi) * (want_down[g * 64 + j] as f64);
                    }
                }
                let gate = 1.0 / (1.0 + (-dot).exp());
                acc += gate * (normed[row] as f64);
            }
            *slot = (acc * (inv_scale as f64)) as f32;
        }

        let mut got_down = read_f32_vec(&down_out_b, lowrank)?;
        let mut got_inj = read_f32_vec(&inj_out_b, num_streams)?;
        let mut got_mixed = read_f32_vec(&mixed_out_b, hidden)?;
        for (tag, want, got) in [
            ("hc_down_inject_q8_g64_r1.down", &want_down, &mut got_down),
            ("hc_down_inject_q8_g64_r1.inject", &want_inj, &mut got_inj),
            ("hc_up_gated_mix_q8_g64_r1", &want_mixed, &mut got_mixed),
        ] {
            let (a, r) = check_parity(tag, want, got, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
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
/// hashing (`ngram_hash_splitmix64_u32`) and 2-buffer SoA raw affine `G64`
/// row-cache gather (`row_cache_gather_q4g64_f32` and
/// `row_cache_gather_affine_g64_f32` across `Q4/Q5/Q6/Q8`, BF16/F16 scales,
/// unaligned `192`-dim rows, and OOB/sentinel guard).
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
        ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL,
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
        // In normal verify mode (`do_inject == false`), also run a clean self-check
        // negative-control probe on a perturbed clone (never double-perturbing `got`).
        if !do_inject {
            let mut perturbed = got;
            if check_parity(
                &format!("row_cache_gather_q4g64_f32(dtype={scale_dtype:?})"),
                &reference,
                &mut perturbed,
                TOL_ABS,
                TOL_REL,
                true,
            )
            .is_ok()
            {
                return Err(
                    "row_cache_gather_q4g64_f32 negative-control perturbation was not rejected"
                        .to_owned(),
                );
            }
        }
        worst_abs = worst_abs.max(ag);
        worst_rel = worst_rel.max(rg);
        cases += 1;
    }

    // 3. row_cache_gather_affine_g64_f32 across Q4/Q5/Q6/Q8, BF16/F16 scales,
    //    row_width in {64, 128, 192, 256}, sentinel/OOB guards, and negative control.
    if RowCacheGatherAffineG64Shape::new(
        4,
        96,
        4,
        RowCacheAffineG64Format::new(RowCacheAffineBits::Q5, RowCacheScaleDtype::Bf16),
    )
    .is_ok()
    {
        return Err("RowCacheGatherAffineG64Shape accepted non-64-aligned row_width=96".into());
    }

    let affine_slots = 5usize;
    let affine_slot_ids = [
        0u32,
        4,
        ROW_CACHE_SENTINEL_SLOT,
        1,
        affine_slots as u32,
        affine_slots as u32 + 7,
        2,
        3,
    ];
    let affine_slot_buf = device
        .buffer_from_bytes(
            &affine_slot_ids
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| gpu_err("row_cache_affine.slots", e))?;

    let mut affine_inject = inject_perturbation;
    for &bits in &[
        RowCacheAffineBits::Q5,
        RowCacheAffineBits::Q6,
        RowCacheAffineBits::Q8,
        RowCacheAffineBits::Q4,
    ] {
        let b_width = bits.bits() as usize;
        let b_mask = (1u64 << b_width) - 1;
        for &row_width in &[192usize, 128, 256, 64] {
            let groups = row_width / 64;
            let words_per_row = (row_width / 64) * bits.words_per_group();
            let packed_u32: Vec<u32> = (0..affine_slots * words_per_row)
                .map(|i| {
                    (i as u32)
                        .wrapping_mul(0x2468_ACE1 ^ ((b_width as u32) << 24))
                        .wrapping_add(0x1357_9BDF ^ (row_width as u32))
                })
                .collect();
            let packed_buf = device
                .buffer_from_bytes(
                    &packed_u32
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .map_err(|e| gpu_err("row_cache_affine.packed", e))?;
            let out_f32 = device
                .buffer(affine_slot_ids.len() * row_width * 4)
                .map_err(|e| gpu_err("row_cache_affine.out", e))?;

            for &scale_dtype in &[RowCacheScaleDtype::Bf16, RowCacheScaleDtype::F16] {
                let format = RowCacheAffineG64Format::new(bits, scale_dtype);
                let mut meta_u16 = vec![0u16; affine_slots * groups * 2];
                for s in 0..affine_slots {
                    for g in 0..groups {
                        let sc = 0.03125f32 * ((s * groups + g + 1) as f32);
                        let bi = -0.1875f32 + 0.0625f32 * ((s + g * 2) as f32);
                        let (sb, bb) = match scale_dtype {
                            RowCacheScaleDtype::Bf16 => (bf16_bits(sc), bf16_bits(bi)),
                            RowCacheScaleDtype::F16 => (f32_to_f16_bits(sc), f32_to_f16_bits(bi)),
                        };
                        let idx = (s * groups + g) * 2;
                        meta_u16[idx] = sb;
                        meta_u16[idx + 1] = bb;
                    }
                }
                let meta_buf = device
                    .buffer_from_bytes(&u16_bytes(&meta_u16))
                    .map_err(|e| gpu_err("row_cache_affine.meta", e))?;
                let shape = RowCacheGatherAffineG64Shape::new(
                    affine_slot_ids.len(),
                    row_width,
                    affine_slots,
                    format,
                )
                .map_err(|e| gpu_err("row_cache_affine.shape", e))?;
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("row_cache_affine.enc", e))?;
                encode_row_cache_gather_affine_g64_f32(
                    &enc,
                    shape,
                    &affine_slot_buf,
                    &packed_buf,
                    &meta_buf,
                    &out_f32,
                )
                .map_err(|e| gpu_err("row_cache_gather_affine_g64_f32", e))?;
                enc.finish()
                    .map_err(|e| gpu_err("row_cache_affine.finish", e))?;

                let mut got = read_f32_vec(&out_f32, affine_slot_ids.len() * row_width)?;
                let mut reference = vec![0.0f32; affine_slot_ids.len() * row_width];
                for (r, &slot) in affine_slot_ids.iter().enumerate() {
                    if slot == ROW_CACHE_SENTINEL_SLOT || (slot as usize) >= affine_slots {
                        continue;
                    }
                    let s = slot as usize;
                    let row_words = &packed_u32[s * words_per_row..(s + 1) * words_per_row];
                    for col in 0..row_width {
                        let bit_pos = col * b_width;
                        let w_idx = bit_pos >> 5;
                        let sh = bit_pos & 31;
                        let w0 = u64::from(row_words[w_idx]);
                        let w1 = if sh + b_width > 32 {
                            u64::from(row_words[w_idx + 1])
                        } else {
                            0
                        };
                        let q = (((w0 | (w1 << 32)) >> sh) & b_mask) as f32;
                        let g = col / 64;
                        let m = (s * groups + g) * 2;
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
                let do_inject = affine_inject;
                affine_inject = false;
                let (ag, rg) = check_parity(
                    &format!(
                        "row_cache_gather_affine_g64_f32(bits={bits:?},dtype={scale_dtype:?},w={row_width})"
                    ),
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
        HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
        Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    };
    use metal::nn::{
        encode_conv1d_silu_deferred, encode_conv1d_silu_tree_deferred, encode_f32_to_f16,
        encode_gdn_step_deferred, encode_gdn_step_tree_deferred, encode_normalize_qk_warp_any_rows,
        q4_tensor_padded_rows, GdnDeferredShape, GdnTreeDeferredShape, GDN_TREE_KERNELS,
        NORMALIZE_QK_WARP_KERNEL,
    };

    const TOL_ABS: f32 = 8e-3;
    const TOL_REL: f32 = 8e-3;

    let probe = open_device(&[])?;
    let is_tensor_ops =
        metal::nn::HardwareTier::from_device(&probe) == metal::nn::HardwareTier::TensorOps;
    drop(probe);

    let mut kernels = required_gated_hc_kernels();
    kernels.extend_from_slice(GDN_TREE_KERNELS);
    for k in [
        "gdn_gates",
        "conv1d_silu_deferred",
        "gdn_step_deferred",
        "normalize_qk",
        NORMALIZE_QK_WARP_KERNEL,
    ] {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    if is_tensor_ops {
        for k in [
            "f32_to_f16",
            Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
            HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
            HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
            Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        ] {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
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
        if is_tensor_ops {
            encode_f32_to_f16(&enc, &out_f32, &ref_f16, rows, cols)
                .map_err(|e| gpu_err("f32_to_f16", e))?;
        }
        encode_gdn_norm_sigmoid_to_f16(
            &enc, rows, hv, dv, 1e-6, &delta_b, &z_b, None, &nw_b, &got_f16,
        )
        .map_err(|e| gpu_err("gdn_norm_sigmoid_to_f16", e))?;
        enc.finish()
            .map_err(|e| gpu_err("gdn_norm_f16.finish", e))?;

        let ref_vals = if is_tensor_ops {
            read_f16_as_f32_vec(&ref_f16, rows * cols)?
        } else {
            read_f32_vec(&out_f32, rows * cols)?
                .into_iter()
                .map(|v| f16_to_f32(f32_to_f16_bits(v)))
                .collect()
        };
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

    // 2b. `gdn_deferred_prep_tree_f32_batched8` + `gdn_step_tree_wy_deferred_batched8`
    //     vs single-lane tree/chain reference (`gdn_gates` + `conv1d_silu_tree_deferred` +
    //     `normalize_qk_warp` + `gdn_step_tree_deferred`) across:
    //     - `c = 1` single branching tree with pending commit (`pending = 3, tokens = 7`),
    //     - `c = 2` concurrent trees with mixed accepted/rewound states (`pending = 4, tokens = 8`
    //       + `pending = 0, tokens = 12` covering both `HalfTree = true` and `HalfTree = false`),
    //     - `c = 2` mixed tree lane + linear-chain lane (`conv_idx = None, parents = None`),
    //     plus pre-dispatch negative-control rejection checks.
    {
        let build_tree_conv_idx = |parents: &[i32]| -> Vec<i32> {
            let mut out = Vec::with_capacity(parents.len() * 4);
            for i in 0..parents.len() {
                let mut chain = [0i32; 4];
                let mut cur = i as i32;
                let mut depth = 0usize;
                let mut seq = [-1i32; 4];
                while depth < 4 && cur >= 0 {
                    seq[depth] = cur;
                    depth += 1;
                    cur = if cur == 0 { -1 } else { parents[cur as usize] };
                }
                // `seq[0]` is newest (`i`), `seq[depth - 1]` is oldest in tree.
                // Older taps before tree root map to conv_state slots `2, 1, 0` (newest->oldest).
                for (k, slot) in chain.iter_mut().enumerate() {
                    let ago = 3 - k; // 3 -> oldest tap, 0 -> newest (current node)
                    if ago < depth {
                        *slot = 3 + seq[ago];
                    } else {
                        let state_ago = ago - depth; // 0 -> s2 (idx 2), 1 -> s1 (idx 1), 2 -> s0 (idx 0)
                        *slot = 2 - (state_ago as i32);
                    }
                }
                out.extend_from_slice(&chain);
            }
            out
        };

        let hk = 2usize;
        let hv = 4usize;
        let dk = 128usize;
        let dv = 128usize;
        let key_total = hk * dk;
        let val_total = hv * dv;
        let conv_dim = 2 * key_total + val_total;
        let cap_rows = 16usize;
        let slab_floats = gdn_deferred_slab_bytes(cap_rows, conv_dim, hv) / 4;
        let slot_floats = slab_floats / 2;
        let state_floats = hv * dv * dk;

        struct LaneSpec<'a> {
            tokens: usize,
            pending: usize,
            cur_slot: usize,
            parents: Option<&'a [i32]>,
        }
        let tree7: [i32; 7] = [-1, 0, 1, 0, 3, 1, 5];
        let tree8: [i32; 8] = [-1, 0, 1, 0, 3, 2, 4, 5];
        let tree12: [i32; 12] = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 3, 6, 8];
        let tree6: [i32; 6] = [-1, 0, 1, 0, 2, 4];

        let scenarios: [(&str, &[LaneSpec<'_>]); 3] = [
            (
                "c1_tree",
                &[LaneSpec {
                    tokens: 7,
                    pending: 3,
                    cur_slot: 0,
                    parents: Some(&tree7),
                }],
            ),
            (
                "c2_accepted_and_rewound_trees",
                &[
                    LaneSpec {
                        tokens: 8,
                        pending: 4,
                        cur_slot: 0,
                        parents: Some(&tree8),
                    },
                    LaneSpec {
                        tokens: 12,
                        pending: 0,
                        cur_slot: 1,
                        parents: Some(&tree12),
                    },
                ],
            ),
            (
                "c2_mixed_tree_and_chain",
                &[
                    LaneSpec {
                        tokens: 6,
                        pending: 2,
                        cur_slot: 1,
                        parents: Some(&tree6),
                    },
                    LaneSpec {
                        tokens: 5,
                        pending: 3,
                        cur_slot: 0,
                        parents: None,
                    },
                ],
            ),
        ];

        let cw_bf16: Vec<u16> = prng_f32(conv_dim * 4, 0x92B1, 0.4)
            .into_iter()
            .map(bf16_rne_bits)
            .collect();
        let a_log = prng_f32(hv, 0x92B2, 0.4);
        let dt_bias = prng_f32(hv, 0x92B3, 0.4);
        let cw_b = device
            .buffer_from_bytes(&u16_bytes(&cw_bf16))
            .map_err(|e| gpu_err("gdn_tree_b8.cw", e))?;
        let alog_b = device
            .buffer_from_bytes(&f32_bytes(&a_log))
            .map_err(|e| gpu_err("gdn_tree_b8.alog", e))?;
        let dt_b = device
            .buffer_from_bytes(&f32_bytes(&dt_bias))
            .map_err(|e| gpu_err("gdn_tree_b8.dt", e))?;

        for (s_idx, (sc_name, specs)) in scenarios.iter().enumerate() {
            let total_rows: usize = specs.iter().map(|s| s.tokens).sum();
            let qkv_raw = prng_f32(total_rows * conv_dim, 0x92C0 + s_idx as u64, 0.6);
            let a_raw = prng_f32(total_rows * hv, 0x92D0 + s_idx as u64, 0.5);
            let b_raw = prng_f32(total_rows * hv, 0x92E0 + s_idx as u64, 0.5);
            let qkv_b = device
                .buffer_from_bytes(&f32_bytes(&qkv_raw))
                .map_err(|e| gpu_err("gdn_tree_b8.qkv", e))?;
            let a_b = device
                .buffer_from_bytes(&f32_bytes(&a_raw))
                .map_err(|e| gpu_err("gdn_tree_b8.a", e))?;
            let b_b = device
                .buffer_from_bytes(&f32_bytes(&b_raw))
                .map_err(|e| gpu_err("gdn_tree_b8.b", e))?;

            let ref_g_all = device
                .buffer(total_rows * hv * 4)
                .map_err(|e| gpu_err("gdn_tree_b8.ref_g", e))?;
            let ref_beta_all = device
                .buffer(total_rows * hv * 4)
                .map_err(|e| gpu_err("gdn_tree_b8.ref_beta", e))?;
            let ref_conv_all = device
                .buffer(total_rows * conv_dim * 4)
                .map_err(|e| gpu_err("gdn_tree_b8.ref_conv", e))?;
            let ref_out = device
                .buffer(total_rows * val_total * 4)
                .map_err(|e| gpu_err("gdn_tree_b8.ref_out", e))?;
            let got_out = device
                .buffer(total_rows * val_total * 4)
                .map_err(|e| gpu_err("gdn_tree_b8.got_out", e))?;

            let mut cs_ref = Vec::with_capacity(specs.len());
            let mut cs_got = Vec::with_capacity(specs.len());
            let mut st_ref = Vec::with_capacity(specs.len());
            let mut st_got = Vec::with_capacity(specs.len());
            let mut slab_got = Vec::with_capacity(specs.len());
            let mut p_conv_ref = Vec::with_capacity(specs.len());
            let mut p_qkv_ref = Vec::with_capacity(specs.len());
            let mut p_g_ref = Vec::with_capacity(specs.len());
            let mut p_beta_ref = Vec::with_capacity(specs.len());
            let mut cidx_bufs: Vec<Option<Buffer>> = Vec::with_capacity(specs.len());
            let mut par_bufs: Vec<Option<Buffer>> = Vec::with_capacity(specs.len());

            for (l_idx, sp) in specs.iter().enumerate() {
                let seed = 0x92F0 + ((s_idx as u64) << 4) + l_idx as u64;
                let init_cs = prng_f32(3 * conv_dim, seed + 1, 0.5);
                let init_st = prng_f32(state_floats, seed + 2, 0.2);
                let mut init_slab = vec![0.0f32; slab_floats];
                // Fill cur_slot with valid pending qkv / conv / g / beta.
                let cur_base = sp.cur_slot * slot_floats;
                let pq = prng_f32(cap_rows * conv_dim, seed + 3, 0.5);
                let pc = prng_f32(cap_rows * conv_dim, seed + 4, 0.25);
                let pg: Vec<f32> = prng_f32(cap_rows * hv, seed + 5, 0.3)
                    .into_iter()
                    .map(|v| 0.5 + 0.4 * v)
                    .collect();
                let pb: Vec<f32> = prng_f32(cap_rows * hv, seed + 6, 0.3)
                    .into_iter()
                    .map(|v| 0.3 + 0.2 * v)
                    .collect();
                let qkv_off = cur_base;
                let conv_off = qkv_off + cap_rows * conv_dim;
                let g_off = conv_off + cap_rows * conv_dim;
                let beta_off = g_off + cap_rows * hv;
                init_slab[qkv_off..qkv_off + pq.len()].copy_from_slice(&pq);
                init_slab[conv_off..conv_off + pc.len()].copy_from_slice(&pc);
                init_slab[g_off..g_off + pg.len()].copy_from_slice(&pg);
                init_slab[beta_off..beta_off + pb.len()].copy_from_slice(&pb);

                cs_ref.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&init_cs))
                        .map_err(|e| gpu_err("gdn_tree_b8.cs_ref", e))?,
                );
                cs_got.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&init_cs))
                        .map_err(|e| gpu_err("gdn_tree_b8.cs_got", e))?,
                );
                st_ref.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&init_st))
                        .map_err(|e| gpu_err("gdn_tree_b8.st_ref", e))?,
                );
                st_got.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&init_st))
                        .map_err(|e| gpu_err("gdn_tree_b8.st_got", e))?,
                );
                slab_got.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&init_slab))
                        .map_err(|e| gpu_err("gdn_tree_b8.slab_got", e))?,
                );
                p_qkv_ref.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&pq))
                        .map_err(|e| gpu_err("gdn_tree_b8.pq", e))?,
                );
                p_conv_ref.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&pc))
                        .map_err(|e| gpu_err("gdn_tree_b8.pc", e))?,
                );
                p_g_ref.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&pg))
                        .map_err(|e| gpu_err("gdn_tree_b8.pg", e))?,
                );
                p_beta_ref.push(
                    device
                        .buffer_from_bytes(&f32_bytes(&pb))
                        .map_err(|e| gpu_err("gdn_tree_b8.pb", e))?,
                );
                if let Some(parents) = sp.parents {
                    let cidx = build_tree_conv_idx(parents);
                    cidx_bufs.push(Some(
                        device
                            .buffer_from_bytes(&i32_bytes(&cidx))
                            .map_err(|e| gpu_err("gdn_tree_b8.cidx", e))?,
                    ));
                    par_bufs.push(Some(
                        device
                            .buffer_from_bytes(&i32_bytes(parents))
                            .map_err(|e| gpu_err("gdn_tree_b8.par", e))?,
                    ));
                } else {
                    cidx_bufs.push(None);
                    par_bufs.push(None);
                }
            }

            // Reference pass: single-lane `gdn_gates` + `conv1d_silu_{tree_,}deferred` +
            // `normalize_qk_warp_any_rows` + `gdn_step_{tree_,}deferred`.
            let enc = device.encode().map_err(|e| gpu_err("gdn_tree_b8.enc", e))?;
            enc.bind(0, &a_b);
            enc.bind(1, &b_b);
            enc.bind(2, &alog_b);
            enc.bind(3, &dt_b);
            enc.bind(4, &ref_g_all);
            enc.bind(5, &ref_beta_all);
            enc.set_u32x2(6, [total_rows as u32, hv as u32]);
            enc.dispatch("gdn_gates", total_rows * hv, 1, 1)
                .map_err(|e| gpu_err("gdn_tree_b8.gates", e))?;

            let mut row_off = 0usize;
            for (l_idx, sp) in specs.iter().enumerate() {
                let qkv_v = qkv_b
                    .byte_slice(row_off * conv_dim * 4, sp.tokens * conv_dim * 4)
                    .map_err(|e| gpu_err("gdn_tree_b8.qkv_v", e))?;
                let conv_v = ref_conv_all
                    .byte_slice(row_off * conv_dim * 4, sp.tokens * conv_dim * 4)
                    .map_err(|e| gpu_err("gdn_tree_b8.conv_v", e))?;
                let g_v = ref_g_all
                    .byte_slice(row_off * hv * 4, sp.tokens * hv * 4)
                    .map_err(|e| gpu_err("gdn_tree_b8.g_v", e))?;
                let beta_v = ref_beta_all
                    .byte_slice(row_off * hv * 4, sp.tokens * hv * 4)
                    .map_err(|e| gpu_err("gdn_tree_b8.beta_v", e))?;
                let out_v = ref_out
                    .byte_slice(row_off * val_total * 4, sp.tokens * val_total * 4)
                    .map_err(|e| gpu_err("gdn_tree_b8.out_v", e))?;

                if let (Some(cidx_b), Some(par_b)) = (&cidx_bufs[l_idx], &par_bufs[l_idx]) {
                    encode_conv1d_silu_tree_deferred(
                        &enc,
                        sp.pending,
                        sp.tokens,
                        conv_dim,
                        &p_qkv_ref[l_idx],
                        &qkv_v,
                        &cw_b,
                        cidx_b,
                        &conv_v,
                        &cs_ref[l_idx],
                    )
                    .map_err(|e| gpu_err("gdn_tree_b8.ref_conv_tree", e))?;
                    if !encode_normalize_qk_warp_any_rows(
                        &enc, &conv_v, sp.tokens, hk, dk, conv_dim, key_total,
                    )
                    .map_err(|e| gpu_err("gdn_tree_b8.ref_norm", e))?
                    {
                        enc.bind(0, &conv_v);
                        enc.bind_at(1, &conv_v, key_total * 4);
                        enc.set_u32x4(2, [sp.tokens as u32, hk as u32, dk as u32, conv_dim as u32]);
                        enc.set_f32x2(3, [(dk as f32).powf(-0.5), 1e-6]);
                        enc.dispatch("normalize_qk", sp.tokens, hk, 1)
                            .map_err(|e| gpu_err("gdn_tree_b8.ref_norm_fallback", e))?;
                    }
                    let tshape =
                        GdnTreeDeferredShape::new(sp.pending, sp.tokens, hv, dv, dk, hk, key_total)
                            .map_err(|e| gpu_err("gdn_tree_b8.tshape", e))?;
                    encode_gdn_step_tree_deferred(
                        &enc,
                        tshape,
                        &p_conv_ref[l_idx],
                        &p_g_ref[l_idx],
                        &p_beta_ref[l_idx],
                        &conv_v,
                        &g_v,
                        &beta_v,
                        par_b,
                        &st_ref[l_idx],
                        &out_v,
                    )
                    .map_err(|e| gpu_err("gdn_tree_b8.ref_step_tree", e))?;
                } else {
                    encode_conv1d_silu_deferred(
                        &enc,
                        sp.pending,
                        sp.tokens,
                        conv_dim,
                        &p_qkv_ref[l_idx],
                        &qkv_v,
                        &cw_b,
                        &conv_v,
                        &cs_ref[l_idx],
                    )
                    .map_err(|e| gpu_err("gdn_tree_b8.ref_conv_chain", e))?;
                    if !encode_normalize_qk_warp_any_rows(
                        &enc, &conv_v, sp.tokens, hk, dk, conv_dim, key_total,
                    )
                    .map_err(|e| gpu_err("gdn_tree_b8.ref_norm_chain", e))?
                    {
                        enc.bind(0, &conv_v);
                        enc.bind_at(1, &conv_v, key_total * 4);
                        enc.set_u32x4(2, [sp.tokens as u32, hk as u32, dk as u32, conv_dim as u32]);
                        enc.set_f32x2(3, [(dk as f32).powf(-0.5), 1e-6]);
                        enc.dispatch("normalize_qk", sp.tokens, hk, 1)
                            .map_err(|e| gpu_err("gdn_tree_b8.ref_norm_chain_fallback", e))?;
                    }
                    let dshape =
                        GdnDeferredShape::new(sp.pending, sp.tokens, hv, dv, dk, hk, key_total)
                            .map_err(|e| gpu_err("gdn_tree_b8.dshape", e))?;
                    encode_gdn_step_deferred(
                        &enc,
                        dshape,
                        &p_conv_ref[l_idx],
                        &p_g_ref[l_idx],
                        &p_beta_ref[l_idx],
                        &conv_v,
                        &g_v,
                        &beta_v,
                        &st_ref[l_idx],
                        &out_v,
                    )
                    .map_err(|e| gpu_err("gdn_tree_b8.ref_step_chain", e))?;
                }
                row_off += sp.tokens;
            }

            // Batched fused tree GDN pass (`gdn_deferred_prep_tree_f32_batched8` +
            // `gdn_step_tree_wy_deferred_batched8`, 2 dispatches total for all lanes).
            let mut tree_lanes = Vec::with_capacity(specs.len());
            let mut r_off = 0usize;
            for (l_idx, sp) in specs.iter().enumerate() {
                tree_lanes.push(GdnDeferredTreeLaneArg {
                    lane: GdnDeferredLaneArg {
                        row_offset: r_off,
                        tokens: sp.tokens,
                        pending_tokens: sp.pending,
                        cap_rows,
                        cur_slot: sp.cur_slot,
                        conv_state: &cs_got[l_idx],
                        recurrent_state: &st_got[l_idx],
                        pending_slab: &slab_got[l_idx],
                    },
                    conv_idx: cidx_bufs[l_idx].as_ref(),
                    parents: par_bufs[l_idx].as_ref(),
                });
                r_off += sp.tokens;
            }
            encode_gdn_deferred_prep_tree_f32_batched8(
                &enc,
                &tree_lanes,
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
                &dt_b,
            )
            .map_err(|e| gpu_err("gdn_deferred_prep_tree_f32_batched8", e))?;
            encode_gdn_step_tree_wy_deferred_batched8(
                &enc,
                &tree_lanes,
                total_rows,
                hv,
                dv,
                dk,
                hk,
                &got_out,
            )
            .map_err(|e| gpu_err("gdn_step_tree_wy_deferred_batched8", e))?;
            enc.finish().map_err(|e| gpu_err("gdn_tree_b8.finish", e))?;

            let ref_out_v = read_f32_vec(&ref_out, total_rows * val_total)?;
            let mut got_out_v = read_f32_vec(&got_out, total_rows * val_total)?;
            let (ao, ro) = check_parity(
                &format!("gdn_tree_b8.{sc_name}.out"),
                &ref_out_v,
                &mut got_out_v,
                1.0e-4,
                1.0e-4,
                false,
            )?;
            worst_abs = worst_abs.max(ao);
            worst_rel = worst_rel.max(ro);
            cases += 1;

            let mut perturbed_out = got_out_v;
            if check_parity(
                &format!("gdn_tree_b8.{sc_name}.out_neg"),
                &ref_out_v,
                &mut perturbed_out,
                1.0e-4,
                1.0e-4,
                true,
            )
            .is_ok()
            {
                return Err(format!(
                    "gdn_tree_b8.{sc_name}.out negative-control perturbation was not rejected"
                ));
            }

            let ref_conv_v = read_f32_vec(&ref_conv_all, total_rows * conv_dim)?;
            let ref_g_v = read_f32_vec(&ref_g_all, total_rows * hv)?;
            let ref_beta_v = read_f32_vec(&ref_beta_all, total_rows * hv)?;
            let mut r_chk = 0usize;
            for (l_idx, sp) in specs.iter().enumerate() {
                let cs_r = read_f32_vec(&cs_ref[l_idx], 3 * conv_dim)?;
                let mut cs_g = read_f32_vec(&cs_got[l_idx], 3 * conv_dim)?;
                let (ac, rc) = check_parity(
                    &format!("gdn_tree_b8.{sc_name}.cs{l_idx}"),
                    &cs_r,
                    &mut cs_g,
                    1.0e-5,
                    1.0e-5,
                    false,
                )?;
                worst_abs = worst_abs.max(ac);
                worst_rel = worst_rel.max(rc);
                cases += 1;

                let st_r = read_f32_vec(&st_ref[l_idx], state_floats)?;
                let mut st_g = read_f32_vec(&st_got[l_idx], state_floats)?;
                let (as_, rs) = check_parity(
                    &format!("gdn_tree_b8.{sc_name}.st{l_idx}"),
                    &st_r,
                    &mut st_g,
                    1.0e-4,
                    1.0e-4,
                    false,
                )?;
                worst_abs = worst_abs.max(as_);
                worst_rel = worst_rel.max(rs);
                cases += 1;

                // Verify `nxt_slot` slab sections (`qkv`, `conv`, `g`, `beta`).
                let slab_v = read_f32_vec(&slab_got[l_idx], slab_floats)?;
                let nxt_base = (sp.cur_slot ^ 1) * slot_floats;
                let mut got_qkv = slab_v[nxt_base..nxt_base + sp.tokens * conv_dim].to_vec();
                let (aq, rq) = check_parity(
                    &format!("gdn_tree_b8.{sc_name}.slab_qkv{l_idx}"),
                    &qkv_raw[r_chk * conv_dim..(r_chk + sp.tokens) * conv_dim],
                    &mut got_qkv,
                    1.0e-6,
                    1.0e-6,
                    false,
                )?;
                worst_abs = worst_abs.max(aq);
                worst_rel = worst_rel.max(rq);
                cases += 1;

                let conv_off = nxt_base + cap_rows * conv_dim;
                let mut got_conv = slab_v[conv_off..conv_off + sp.tokens * conv_dim].to_vec();
                let (av, rv) = check_parity(
                    &format!("gdn_tree_b8.{sc_name}.slab_conv{l_idx}"),
                    &ref_conv_v[r_chk * conv_dim..(r_chk + sp.tokens) * conv_dim],
                    &mut got_conv,
                    1.0e-4,
                    1.0e-4,
                    false,
                )?;
                worst_abs = worst_abs.max(av);
                worst_rel = worst_rel.max(rv);
                cases += 1;

                let g_off = conv_off + cap_rows * conv_dim;
                let mut got_g = slab_v[g_off..g_off + sp.tokens * hv].to_vec();
                let (ag_, rg_) = check_parity(
                    &format!("gdn_tree_b8.{sc_name}.slab_g{l_idx}"),
                    &ref_g_v[r_chk * hv..(r_chk + sp.tokens) * hv],
                    &mut got_g,
                    1.0e-5,
                    1.0e-5,
                    false,
                )?;
                worst_abs = worst_abs.max(ag_);
                worst_rel = worst_rel.max(rg_);
                cases += 1;

                let beta_off = g_off + cap_rows * hv;
                let mut got_beta = slab_v[beta_off..beta_off + sp.tokens * hv].to_vec();
                let (ab, rb) = check_parity(
                    &format!("gdn_tree_b8.{sc_name}.slab_beta{l_idx}"),
                    &ref_beta_v[r_chk * hv..(r_chk + sp.tokens) * hv],
                    &mut got_beta,
                    1.0e-5,
                    1.0e-5,
                    false,
                )?;
                worst_abs = worst_abs.max(ab);
                worst_rel = worst_rel.max(rb);
                cases += 1;
                r_chk += sp.tokens;
            }

            // Negative controls on the `c = 2` scenario: reject misaligned `qkv_f32` and
            // overlapping row slices in `encode_gdn_step_tree_wy_deferred_batched8`.
            if s_idx == 1 {
                let bad_qkv = qkv_b
                    .byte_slice(4, qkv_b.len() - 4)
                    .map_err(|e| gpu_err("gdn_tree_b8.bad_qkv", e))?;
                let enc_bad = device
                    .encode()
                    .map_err(|e| gpu_err("gdn_tree_b8.enc_bad", e))?;
                if encode_gdn_deferred_prep_tree_f32_batched8(
                    &enc_bad,
                    &tree_lanes,
                    total_rows,
                    conv_dim,
                    hv,
                    hk,
                    dk,
                    &bad_qkv,
                    &a_b,
                    &b_b,
                    &cw_b,
                    &alog_b,
                    &dt_b,
                )
                .is_ok()
                {
                    return Err(
                        "gdn_deferred_prep_tree_f32_batched8 accepted misaligned qkv_f32"
                            .to_owned(),
                    );
                }
                let mut overlap_lanes = tree_lanes.clone();
                overlap_lanes[1].lane.row_offset = 0;
                if encode_gdn_step_tree_wy_deferred_batched8(
                    &enc_bad,
                    &overlap_lanes,
                    total_rows,
                    hv,
                    dv,
                    dk,
                    hk,
                    &got_out,
                )
                .is_ok()
                {
                    return Err(
                        "gdn_step_tree_wy_deferred_batched8 accepted overlapping lane row slices"
                            .to_owned(),
                    );
                }
                drop(enc_bad);
            }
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

        // 3b. `hc_up_gated_mix_q8_g64_r32` (`M = 24, 32`) and 2D-tiled prefill `m16` (`M = 35`).
        for &rows in &[24usize, 32, 35] {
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
                &format!("hc_up_gated_mix_q8_g64_m16(M={rows})"),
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

        // 3c. `q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` (aligned & unaligned N, `M <= 32`).
        for &(m, n, k) in &[
            (1usize, 512usize, 1024usize),
            (14, 130, 1024),
            (16, 512, 2048),
            (24, 512, 1024),
            (32, 512, 2048),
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

pub(super) fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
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
    let inc = u16::from(round == 1 && (rest != 0 || (half_m & 1) == 1));
    sign.wrapping_add(((hexp as u16) << 10) | half_m)
        .wrapping_add(inc)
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
                let [q0, q1, q2, q3, q4, q5, q6, q7] = [
                    chunk[0] & 0x1F,
                    chunk[1] & 0x1F,
                    chunk[2] & 0x1F,
                    chunk[3] & 0x1F,
                    chunk[4] & 0x1F,
                    chunk[5] & 0x1F,
                    chunk[6] & 0x1F,
                    chunk[7] & 0x1F,
                ];
                out.push(q0 | ((q1 & 0x07) << 5));
                out.push((q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7));
                out.push((q3 >> 1) | ((q4 & 0x0F) << 4));
                out.push((q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6));
                out.push((q6 >> 2) | (q7 << 3));
            }
            out
        }
        6 => pack_q6_bytes(codes),
        8 => codes.to_vec(),
        _ => unreachable!("unsupported affine bit width {bits}"),
    }
}

struct AffineTestWeight {
    packed: Buffer,
    scales: Buffer,
    biases: Buffer,
    packed_bytes: Vec<u8>,
    dequant: Vec<f64>,
}

fn make_affine_test_weight(
    device: &metal::nn::Device,
    bits: u32,
    out_features: usize,
    in_features: usize,
    seed: u64,
) -> Result<AffineTestWeight, String> {
    let groups = in_features / 64;
    let max_q = 1u32 << bits;
    let mut state = seed | 1;
    let mut codes = Vec::with_capacity(out_features * in_features);
    for _ in 0..out_features * in_features {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        codes.push(((state >> 33) as u32 % max_q) as u8);
    }
    let scale_step = 0.08f32 / (max_q as f32);
    let scales: Vec<u16> = prng_f32(out_features * groups, seed ^ 0xA11CE, 1.0)
        .into_iter()
        .map(|v| bf16_rne_bits(scale_step * v.abs() + 2e-4))
        .collect();
    let biases: Vec<u16> = prng_f32(out_features * groups, seed ^ 0xB1A5, 0.03)
        .into_iter()
        .map(bf16_rne_bits)
        .collect();
    let mut dequant = vec![0.0f64; out_features * in_features];
    for r in 0..out_features {
        for g in 0..groups {
            let s = f64::from(bf16_to_f32(scales[r * groups + g]));
            let b = f64::from(bf16_to_f32(biases[r * groups + g]));
            let base = r * in_features + g * 64;
            for j in 0..64 {
                dequant[base + j] = f64::from(codes[base + j]) * s + b;
            }
        }
    }
    let packed_bytes = pack_affine_g64(bits, &codes);
    Ok(AffineTestWeight {
        packed: device
            .buffer_from_bytes(&packed_bytes)
            .map_err(|e| gpu_err("affine packed", e))?,
        scales: device
            .buffer_from_bytes(&u16_bytes(&scales))
            .map_err(|e| gpu_err("affine scales", e))?,
        biases: device
            .buffer_from_bytes(&u16_bytes(&biases))
            .map_err(|e| gpu_err("affine biases", e))?,
        packed_bytes,
        dequant,
    })
}

fn make_nan_poisoned_f16_buf(
    device: &metal::nn::Device,
    x_f32: &[f32],
    rows: usize,
    cols: usize,
    cap_rows: usize,
) -> Result<(Buffer, Vec<f64>), String> {
    let mut words = vec![0x7E00u16; cap_rows * cols];
    for (dst, &src) in words[..rows * cols].iter_mut().zip(&x_f32[..rows * cols]) {
        *dst = f32_to_f16_bits(src);
    }
    let x_quant_f64: Vec<f64> = words[..rows * cols]
        .iter()
        .map(|&h| f64::from(f16_to_f32(h)))
        .collect();
    let buf = device
        .buffer_from_bytes(&u16_bytes(&words))
        .map_err(|e| gpu_err("nan_poisoned_f16", e))?;
    Ok((buf, x_quant_f64))
}

fn linear_weight_for_bits(bits: u32, w: &AffineTestWeight) -> metal::nn::LinearWeight<'_> {
    match bits {
        4 => metal::nn::LinearWeight::Q4G64 {
            packed: &w.packed,
            scales: &w.scales,
            biases: &w.biases,
        },
        5 => metal::nn::LinearWeight::Q5G64 {
            packed: &w.packed,
            scales: &w.scales,
            biases: &w.biases,
        },
        6 => metal::nn::LinearWeight::Q6G64 {
            packed: &w.packed,
            scales: &w.scales,
            biases: &w.biases,
        },
        8 => metal::nn::LinearWeight::Q8G64 {
            packed: &w.packed,
            scales: &w.scales,
            biases: &w.biases,
        },
        _ => unreachable!("unsupported affine bit width {bits}"),
    }
}

fn cpu_matmul_f32_ref(x: &[f32], w_dq: &[f64], rows: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w_dq[c * k..(c + 1) * k];
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += f64::from(xr[j]) * wr[j];
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

/// Shipped-metallib precision-matrix verification suite (`affine_g64_small_m_matrix`).
///
/// Sweeps `Q4G64`, `Q5G64`, `Q6G64`, and `Q8G64` through `encode_linear_typed` with typed
/// `F32Act` and `RawF16Act` inputs across `M ∈ {1, 2, 7, 8, 9, 14, 16, 17, 32, 35, 129, 140}`,
/// `K ∈ {64, 128, 2048, 8192}`, and unaligned `N ∈ {17, 33, 130, 132, 2560, 4100}` against
/// exact FP64 CPU references. On Apple10 TensorOps devices, also verifies fused
/// `m16_sk8_part`, `gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, and `hc_up_gated_mix_q*_g64_m16`,
/// stale `0x7E00` (`f16::NAN`) tail-row poisoning safety (`M = 7` into `sg_tensor`), pre-dispatch
/// rejection of unpadded `RawF16Act` at `M = 35`, and 1-bit-shifted `Q5` negative control.
pub(super) fn verify_affine_g64_small_m_matrix(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    use metal::nn::gated_hc::{
        encode_hc_split_silu_inject_to_f16_splitk_into, HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
    };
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
        encode_q8_matmul_sg_tensor_m16_sk8_part_typed, HC_UP_GATED_MIX_Q4_G64_M16_KERNEL,
        HC_UP_GATED_MIX_Q5_G64_M16_KERNEL, HC_UP_GATED_MIX_Q6_G64_M16_KERNEL,
        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        Q4_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q4_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    };
    use metal::nn::{
        encode_f32_to_f16_into, encode_linear_typed, q4_tensor_padded_rows,
        required_linear_kernels, skinny_row_sums_bytes, w4a8_codes_bytes, w4a8_scales_bytes,
        F32Act, HardwareTier, LinearInput, LinearParams, LinearScratch, RawF16Act, WeightFormat,
        F32_TO_F16_KERNEL,
    };

    const TOL_ABS: f32 = 8.0e-3;
    const TOL_REL: f32 = 8.0e-3;
    const ALL_AFFINE_M: &[usize] = &[1, 2, 7, 8, 9, 14, 16, 17, 32, 35, 129, 140];
    const K8192_M: &[usize] = &[1, 7, 8, 9, 16, 17, 32, 35, 129, 140];
    const N2560_M: &[usize] = &[1, 8, 9, 16, 17, 32];

    let probe = open_device(&[])?;
    let local_tier = HardwareTier::from_device(&probe);
    drop(probe);

    let affine_formats = [
        WeightFormat::Q4G64,
        WeightFormat::Q5G64,
        WeightFormat::Q6G64,
        WeightFormat::Q8G64,
    ];
    let mut kernels = required_linear_kernels(&affine_formats, local_tier, false);
    if local_tier == HardwareTier::TensorOps {
        for k in required_gated_hc_kernels() {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        for k in [F32_TO_F16_KERNEL, HC_SPLIT_SILU_INJECT_TO_F16_KERNEL] {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
    }
    let device = open_device(&kernels)?;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut record = |label: &str, expected: &[f32], got: &mut [f32]| -> Result<(), String> {
        let (a, r) = check_parity(label, expected, got, TOL_ABS, TOL_REL, false)?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
        Ok(())
    };

    // Negative control: 1-bit-shifted Q5 packed bitstream through `encode_linear_typed` against
    // the uncorrupted FP64 CPU reference MUST fail parity across every Apple Silicon tier.
    if inject_perturbation {
        let (rows, n, k) = (7usize, 130usize, 128usize);
        let x_raw = prng_f32(rows * k, 0xAF00_0001, 0.8);
        let x_f16_q: Vec<f32> = x_raw
            .iter()
            .map(|&v| f16_to_f32(f32_to_f16_bits(v)))
            .collect();
        let w = make_affine_test_weight(&device, 5, n, k, 0xAF00_0002)?;
        let want = cpu_matmul_f32_ref(&x_f16_q, &w.dequant, rows, n, k);

        let mut corrupted_bytes = w.packed_bytes.clone();
        for b in &mut corrupted_bytes {
            *b = b.rotate_left(1);
        }
        let bad_packed = device
            .buffer_from_bytes(&corrupted_bytes)
            .map_err(|e| gpu_err("q5_neg_ctrl.packed", e))?;
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f16_q))
            .map_err(|e| gpu_err("q5_neg_ctrl.x", e))?;
        let out_buf = device
            .buffer(rows * n * 4)
            .map_err(|e| gpu_err("q5_neg_ctrl.out", e))?;
        let act_scratch = device
            .buffer((q4_tensor_padded_rows(rows) * k * 2).max(rows * k * 4))
            .map_err(|e| gpu_err("q5_neg_ctrl.act_scratch", e))?;
        let scratch = LinearScratch::new().with_activation(Some(&act_scratch));
        let enc = device.encode().map_err(|e| gpu_err("q5_neg_ctrl.enc", e))?;
        encode_linear_typed(
            &enc,
            LinearParams::f32_out(rows, n, k),
            LinearInput::F32(
                F32Act::new(x_buf, rows, k).map_err(|e| gpu_err("q5_neg_ctrl.act", e))?,
            ),
            metal::nn::LinearWeight::Q5G64 {
                packed: &bad_packed,
                scales: &w.scales,
                biases: &w.biases,
            },
            &out_buf,
            scratch,
        )
        .map_err(|e| gpu_err("q5_neg_ctrl.dispatch", e))?;
        enc.finish().map_err(|e| gpu_err("q5_neg_ctrl.finish", e))?;

        let mut got = read_f32_vec(&out_buf, rows * n)?;
        check_parity(
            "affine_g64_small_m_matrix.q5_bitshift_neg_ctrl",
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        return Err(
            "1-bit-shifted Q5 bitstream negative control unexpectedly passed parity".to_string(),
        );
    }

    // -------------------------------------------------------------------------
    // 1. Precision-matrix sweep across Q4G64, Q5G64, Q6G64, Q8G64 via
    //    `encode_linear_typed` (`F32Act` on all tiers; unpadded/padded `RawF16Act`
    //    + stale `0x7E00` NaN tail-row poisoning & `M = 35` guard on TensorOps).
    // -------------------------------------------------------------------------
    const MAX_M: usize = 140;
    const MAX_K: usize = 8192;
    let act_scratch = device
        .buffer((q4_tensor_padded_rows(MAX_M) * MAX_K * 2).max(MAX_M * MAX_K * 4))
        .map_err(|e| gpu_err("affine_matrix.act_scratch", e))?;
    let sums_scratch = device
        .buffer(skinny_row_sums_bytes(MAX_K))
        .map_err(|e| gpu_err("affine_matrix.sums_scratch", e))?;
    let w4a8_codes_scratch = device
        .buffer(w4a8_codes_bytes(MAX_M, MAX_K))
        .map_err(|e| gpu_err("affine_matrix.w4a8_codes", e))?;
    let w4a8_scales_scratch = device
        .buffer(w4a8_scales_bytes(MAX_M, MAX_K))
        .map_err(|e| gpu_err("affine_matrix.w4a8_scales", e))?;
    let scratch = LinearScratch::new()
        .with_activation(Some(&act_scratch))
        .with_skinny_row_sums(Some(&sums_scratch))
        .with_w4a8_codes(Some(&w4a8_codes_scratch))
        .with_mxu_or_w4a8_scales(Some(&w4a8_scales_scratch));

    let shape_matrix: &[(usize, usize, &[usize])] = &[
        (17, 64, ALL_AFFINE_M),
        (132, 128, ALL_AFFINE_M),
        (130, 2048, ALL_AFFINE_M),
        (33, 8192, K8192_M),
        (2560, 2048, N2560_M),
        (4100, 128, ALL_AFFINE_M),
    ];

    for &(n, k, m_list) in shape_matrix {
        let m_cap = *m_list.iter().max().unwrap_or(&1);
        let x_raw = prng_f32(m_cap * k, 0xA800 ^ ((n as u64) << 16) ^ k as u64, 0.75);
        let x_f16_q: Vec<f32> = x_raw
            .into_iter()
            .map(|v| f16_to_f32(f32_to_f16_bits(v)))
            .collect();
        let x_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f16_q))
            .map_err(|e| gpu_err("affine_matrix.x_f32", e))?;

        for bits in [4u32, 5, 6, 8] {
            let w = make_affine_test_weight(
                &device,
                bits,
                n,
                k,
                0xA900 + u64::from(bits) * 97 + (n as u64) * 7 + k as u64,
            )?;
            let ref_full = cpu_matmul_f32_ref(&x_f16_q, &w.dequant, m_cap, n, k);
            let out_buf = device
                .buffer(m_cap * n * 4)
                .map_err(|e| gpu_err("affine_matrix.out", e))?;

            for &m in m_list {
                let ref_m = &ref_full[..m * n];
                let x_sub = x_f32_buf
                    .f32_rows(0, m, k)
                    .map_err(|e| gpu_err("affine_matrix.x_sub", e))?;
                let out_sub = out_buf
                    .f32_rows(0, m, n)
                    .map_err(|e| gpu_err("affine_matrix.out_sub", e))?;

                // 1a. `LinearInput::F32` parity across all Apple Silicon tiers.
                {
                    let enc = device.encode().map_err(|e| gpu_err("enc f32", e))?;
                    let f32_act =
                        F32Act::new(x_sub.clone(), m, k).map_err(|e| gpu_err("F32Act", e))?;
                    encode_linear_typed(
                        &enc,
                        LinearParams::f32_out(m, n, k),
                        LinearInput::F32(f32_act),
                        linear_weight_for_bits(bits, &w),
                        &out_sub,
                        scratch,
                    )
                    .map_err(|e| gpu_err(&format!("Q{bits} F32 ({m}x{n}x{k})"), e))?;
                    enc.finish()
                        .map_err(|e| gpu_err(&format!("Q{bits} F32 finish ({m}x{n}x{k})"), e))?;
                    let mut got = read_f32_vec(&out_sub, m * n)?;
                    record(&format!("q{bits}_f32(M={m},N={n},K={k})"), ref_m, &mut got)?;
                }

                // 1b. `LinearInput::RawF16` on Apple10 TensorOps (`M >= 2`).
                if local_tier == HardwareTier::TensorOps && m >= 2 {
                    let cap_rows = if m <= 64 { 64 } else { 256 };
                    let (poisoned_buf, _) =
                        make_nan_poisoned_f16_buf(&device, &x_f16_q, m, k, cap_rows)?;
                    let unpadded = RawF16Act::unpadded(poisoned_buf.clone(), m, k)
                        .map_err(|e| gpu_err("RawF16Act::unpadded", e))?;

                    if m == 35 {
                        // Cooperative `matmul_tensor_m64` at `M = 35` MUST reject unpadded `RawF16Act`
                        // before GPU dispatch!
                        let enc_bad = device.encode().map_err(|e| gpu_err("enc bad m35", e))?;
                        let rejected = encode_linear_typed(
                            &enc_bad,
                            LinearParams::f32_out(m, n, k),
                            LinearInput::RawF16(unpadded),
                            linear_weight_for_bits(bits, &w),
                            &out_sub,
                            LinearScratch::default(),
                        )
                        .is_err();
                        drop(enc_bad);
                        if !rejected {
                            return Err(format!(
                                "q{bits}_m35(N={n},K={k}): cooperative matmul_tensor_m64 must reject unpadded RawF16Act"
                            ));
                        }

                        // Zero-padded `RawF16Act` (`zero_padded_rows = 64`) at `M = 35` succeeds!
                        let padded_buf = device
                            .buffer(q4_tensor_padded_rows(m) * k * 2)
                            .map_err(|e| gpu_err("m35 padded_buf", e))?;
                        let enc = device.encode().map_err(|e| gpu_err("enc m35 padded", e))?;
                        let padded_act = encode_f32_to_f16_into(&enc, &x_sub, &padded_buf, m, k)
                            .map_err(|e| gpu_err("m35 f32_to_f16", e))?;
                        encode_linear_typed(
                            &enc,
                            LinearParams::f32_out(m, n, k),
                            LinearInput::RawF16(padded_act),
                            linear_weight_for_bits(bits, &w),
                            &out_sub,
                            LinearScratch::default(),
                        )
                        .map_err(|e| {
                            gpu_err(&format!("Q{bits} padded RawF16 M=35 ({n}x{k})"), e)
                        })?;
                        enc.finish().map_err(|e| gpu_err("finish m35 padded", e))?;
                        let mut got = read_f32_vec(&out_sub, m * n)?;
                        record(
                            &format!("q{bits}_raw_f16_padded(M={m},N={n},K={k})"),
                            ref_m,
                            &mut got,
                        )?;
                    } else {
                        let enc = device.encode().map_err(|e| gpu_err("enc raw_f16", e))?;
                        encode_linear_typed(
                            &enc,
                            LinearParams::f32_out(m, n, k),
                            LinearInput::RawF16(unpadded),
                            linear_weight_for_bits(bits, &w),
                            &out_sub,
                            LinearScratch::default(),
                        )
                        .map_err(|e| {
                            gpu_err(&format!("Q{bits} unpadded RawF16 ({m}x{n}x{k})"), e)
                        })?;
                        enc.finish().map_err(|e| gpu_err("finish raw_f16", e))?;
                        let mut got = read_f32_vec(&out_sub, m * n)?;
                        record(
                            &format!("q{bits}_raw_f16_unpadded(M={m},N={n},K={k})"),
                            ref_m,
                            &mut got,
                        )?;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Apple10-only fused TensorOps kernels (`m16_sk8_part`,
    //    `hc_up_gated_mix_q{4,5,6,8}_g64_m16`, `gate_up_swiglu_sg_tensor_sk8_m16_to_f16`)
    //    with stale `0x7E00` (`f16::NAN`) 64-row scratch poisoning at `M = 7`.
    //    Cleanly skipped on Apple7–Apple9 devices without TensorOps PSOs.
    // -------------------------------------------------------------------------
    let has_apple10_fused = local_tier == HardwareTier::TensorOps
        && [
            Q4_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
            Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
            Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
            Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
            HC_UP_GATED_MIX_Q4_G64_M16_KERNEL,
            HC_UP_GATED_MIX_Q5_G64_M16_KERNEL,
            HC_UP_GATED_MIX_Q6_G64_M16_KERNEL,
            HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
            Q4_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
            Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
            Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
            Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
            HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
        ]
        .iter()
        .all(|&k| device.max_threads_per_threadgroup(k).is_some());

    if has_apple10_fused {
        for bits in [4u32, 5, 6, 8] {
            // 2a. `m16_sk8_part` -> `hc_split_silu_inject_to_f16` (into 64-row `0x7E00` NaN scratch)
            //     -> `hc_up_gated_mix_q{4,5,6,8}_g64_m16` -> unpadded `sg_tensor` (`M = 7`, `M = 14`).
            let hc_count = 4usize;
            let hidden = 128usize;
            let hc_hidden = hc_count * hidden;
            let lowrank = 128usize;
            let down_out = lowrank + hc_count;
            let out_stride = 144usize;
            let inv_scale = 0.25f32;

            let down_w = make_affine_test_weight(
                &device,
                bits,
                down_out,
                hc_hidden,
                0xB100 + u64::from(bits),
            )?;
            let up_w = make_affine_test_weight(
                &device,
                bits,
                hc_hidden,
                lowrank,
                0xB200 + u64::from(bits),
            )?;
            let post_w =
                make_affine_test_weight(&device, bits, 130, hidden, 0xB300 + u64::from(bits))?;

            for &rows in &[7usize, 14] {
                let normed_src = prng_f32(
                    rows * hc_hidden,
                    0xB400 + u64::from(bits) * 31 + rows as u64,
                    0.7,
                );
                let (normed_f16_buf, normed_f64) =
                    make_nan_poisoned_f16_buf(&device, &normed_src, rows, hc_hidden, 64)?;
                let normed_f32_q: Vec<f32> = normed_f64.iter().map(|&v| v as f32).collect();
                let normed_b = device
                    .buffer_from_bytes(&f32_bytes(&normed_f32_q))
                    .map_err(|e| gpu_err("hc.normed", e))?;
                let normed_act = RawF16Act::unpadded(normed_f16_buf, rows, hc_hidden)
                    .map_err(|e| gpu_err("hc.normed_act", e))?;

                let mut cpu_inj = vec![0.0f32; rows * hc_count];
                let mut cpu_down_f16 = vec![0.0f64; rows * lowrank];
                for r in 0..rows {
                    for c in 0..down_out {
                        let mut acc = 0.0f64;
                        for j in 0..hc_hidden {
                            acc +=
                                normed_f64[r * hc_hidden + j] * down_w.dequant[c * hc_hidden + j];
                        }
                        let scaled = acc * f64::from(inv_scale);
                        if c < lowrank {
                            let s_f32 = silu_f64(scaled) as f32;
                            cpu_down_f16[r * lowrank + c] =
                                f64::from(f16_to_f32(f32_to_f16_bits(s_f32)));
                        } else {
                            cpu_inj[r * hc_count + (c - lowrank)] =
                                (2.0 * sigmoid_f64(scaled)) as f32;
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
                            for j in 0..lowrank {
                                u += cpu_down_f16[r * lowrank + j]
                                    * up_w.dequant[row_w * lowrank + j];
                            }
                            acc += sigmoid_f64(u) * normed_f64[r * hc_hidden + row_w];
                        }
                        cpu_mixed[r * hidden + d] = (acc * f64::from(inv_scale)) as f32;
                    }
                }
                let cpu_mixed_f16_q: Vec<f32> = cpu_mixed
                    .iter()
                    .map(|&v| f16_to_f32(f32_to_f16_bits(v)))
                    .collect();
                let cpu_post =
                    cpu_matmul_f32_ref(&cpu_mixed_f16_q, &post_w.dequant, rows, 130, hidden);

                let part_b = device
                    .buffer(8 * rows * out_stride * 4)
                    .map_err(|e| gpu_err("hc.part", e))?;
                // Pre-fill 64-row FP16 scratch buffers with `0x7E00` (`f16::NAN`).
                let (down_f16_poisoned, _) =
                    make_nan_poisoned_f16_buf(&device, &[], 0, lowrank, 64)?;
                let (mixed_f16_poisoned, _) =
                    make_nan_poisoned_f16_buf(&device, &[], 0, hidden, 64)?;
                let inj_out_b = device
                    .buffer(rows * hc_count * 4)
                    .map_err(|e| gpu_err("hc.inj", e))?;
                let mixed_b = device
                    .buffer(rows * hidden * 4)
                    .map_err(|e| gpu_err("hc.mixed", e))?;
                let post_out_b = device
                    .buffer(rows * 130 * 4)
                    .map_err(|e| gpu_err("hc.post", e))?;

                let enc = device.encode().map_err(|e| gpu_err("hc.enc", e))?;
                match bits {
                    4 => encode_q4_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc,
                        down_out,
                        out_stride,
                        &normed_act,
                        &down_w.packed,
                        &down_w.scales,
                        &down_w.biases,
                        &part_b,
                    ),
                    5 => encode_q5_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc,
                        down_out,
                        out_stride,
                        &normed_act,
                        &down_w.packed,
                        &down_w.scales,
                        &down_w.biases,
                        &part_b,
                    ),
                    6 => encode_q6_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc,
                        down_out,
                        out_stride,
                        &normed_act,
                        &down_w.packed,
                        &down_w.scales,
                        &down_w.biases,
                        &part_b,
                    ),
                    8 => encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc,
                        down_out,
                        out_stride,
                        &normed_act,
                        &down_w.packed,
                        &down_w.scales,
                        &down_w.biases,
                        &part_b,
                    ),
                    _ => unreachable!(),
                }
                .map_err(|e| gpu_err("m16_sk8_part", e))?;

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
                .map_err(|e| gpu_err("hc_split_silu_inject_to_f16", e))?;

                let encode_hc_mix =
                    |enc: &metal::nn::Encoder<'_>,
                     down_act: &RawF16Act,
                     normed: &Buffer,
                     mixed_out: &Buffer,
                     mixed_half: Option<&Buffer>| {
                        match bits {
                            4 => encode_hc_up_gated_mix_q4_g64_m16_typed(
                                enc,
                                hidden,
                                inv_scale,
                                down_act,
                                &up_w.packed,
                                &up_w.scales,
                                &up_w.biases,
                                normed,
                                mixed_out,
                                mixed_half,
                            ),
                            5 => encode_hc_up_gated_mix_q5_g64_m16_typed(
                                enc,
                                hidden,
                                inv_scale,
                                down_act,
                                &up_w.packed,
                                &up_w.scales,
                                &up_w.biases,
                                normed,
                                mixed_out,
                                mixed_half,
                            ),
                            6 => encode_hc_up_gated_mix_q6_g64_m16_typed(
                                enc,
                                hidden,
                                inv_scale,
                                down_act,
                                &up_w.packed,
                                &up_w.scales,
                                &up_w.biases,
                                normed,
                                mixed_out,
                                mixed_half,
                            ),
                            8 => encode_hc_up_gated_mix_q8_g64_m16_typed(
                                enc,
                                hidden,
                                inv_scale,
                                down_act,
                                &up_w.packed,
                                &up_w.scales,
                                &up_w.biases,
                                normed,
                                mixed_out,
                                mixed_half,
                            ),
                            _ => unreachable!(),
                        }
                    };
                let mixed_act = encode_hc_mix(
                    &enc,
                    &down_act,
                    &normed_b,
                    &mixed_b,
                    Some(&mixed_f16_poisoned),
                )
                .map_err(|e| gpu_err("hc_up_gated_mix", e))?
                .ok_or_else(|| "hc_up_gated_mix did not return RawF16Act".to_string())?;

                // Feed unpadded `mixed_act` directly into `sg_tensor` via `encode_linear_typed`.
                encode_linear_typed(
                    &enc,
                    LinearParams::f32_out(rows, 130, hidden),
                    LinearInput::RawF16(mixed_act),
                    linear_weight_for_bits(bits, &post_w),
                    &post_out_b,
                    LinearScratch::default(),
                )
                .map_err(|e| gpu_err("hc_mixed -> sg_tensor", e))?;
                enc.finish().map_err(|e| gpu_err("hc.finish", e))?;

                let mut got_inj = read_f32_vec(&inj_out_b, rows * hc_count)?;
                let mut got_mixed = read_f32_vec(&mixed_b, rows * hidden)?;
                let mut got_post = read_f32_vec(&post_out_b, rows * 130)?;
                record(
                    &format!("q{bits}_m16_sk8_part_inj(M={rows})"),
                    &cpu_inj,
                    &mut got_inj,
                )?;
                record(
                    &format!("hc_up_gated_mix_q{bits}_g64_m16(M={rows})"),
                    &cpu_mixed,
                    &mut got_mixed,
                )?;
                record(
                    &format!("hc_mixed_poisoned_to_sg_tensor_q{bits}(M={rows})"),
                    &cpu_post,
                    &mut got_post,
                )?;
            }

            // 2a-prefill. 2D M-tiled `hc_up_gated_mix_q{4,5,6,8}_g64_m16` at `M = 35` (`grid.y = 3`)
            //             with `0x7E00` NaN tail rows `35..64`.
            {
                let rows = 35usize;
                let down_src = prng_f32(rows * lowrank, 0xB500 + u64::from(bits), 0.5);
                let (down_poisoned, down_f64) =
                    make_nan_poisoned_f16_buf(&device, &down_src, rows, lowrank, 64)?;
                let down_act = RawF16Act::unpadded(down_poisoned, rows, lowrank)
                    .map_err(|e| gpu_err("hc_pf.down_act", e))?;
                let normed_f32 = prng_f32(rows * hc_hidden, 0xB550 + u64::from(bits), 0.5);
                let normed_b = device
                    .buffer_from_bytes(&f32_bytes(&normed_f32))
                    .map_err(|e| gpu_err("hc_pf.normed", e))?;
                let mixed_b = device
                    .buffer(rows * hidden * 4)
                    .map_err(|e| gpu_err("hc_pf.mixed", e))?;

                let mut cpu_mixed = vec![0.0f32; rows * hidden];
                for r in 0..rows {
                    for d in 0..hidden {
                        let mut acc = 0.0f64;
                        for s in 0..hc_count {
                            let row_w = s * hidden + d;
                            let mut u = 0.0f64;
                            for j in 0..lowrank {
                                u += down_f64[r * lowrank + j] * up_w.dequant[row_w * lowrank + j];
                            }
                            acc += sigmoid_f64(u) * f64::from(normed_f32[r * hc_hidden + row_w]);
                        }
                        cpu_mixed[r * hidden + d] = (acc * f64::from(inv_scale)) as f32;
                    }
                }

                let enc = device.encode().map_err(|e| gpu_err("hc_pf.enc", e))?;
                match bits {
                    4 => encode_hc_up_gated_mix_q4_g64_m16_typed(
                        &enc,
                        hidden,
                        inv_scale,
                        &down_act,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &normed_b,
                        &mixed_b,
                        None,
                    ),
                    5 => encode_hc_up_gated_mix_q5_g64_m16_typed(
                        &enc,
                        hidden,
                        inv_scale,
                        &down_act,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &normed_b,
                        &mixed_b,
                        None,
                    ),
                    6 => encode_hc_up_gated_mix_q6_g64_m16_typed(
                        &enc,
                        hidden,
                        inv_scale,
                        &down_act,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &normed_b,
                        &mixed_b,
                        None,
                    ),
                    8 => encode_hc_up_gated_mix_q8_g64_m16_typed(
                        &enc,
                        hidden,
                        inv_scale,
                        &down_act,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &normed_b,
                        &mixed_b,
                        None,
                    ),
                    _ => unreachable!(),
                }
                .map_err(|e| gpu_err("hc_up_gated_mix(M=35)", e))?;
                enc.finish().map_err(|e| gpu_err("hc_pf.finish", e))?;

                let mut got_mixed = read_f32_vec(&mixed_b, rows * hidden)?;
                record(
                    &format!("hc_up_gated_mix_q{bits}_g64_m16(M=35)"),
                    &cpu_mixed,
                    &mut got_mixed,
                )?;
            }

            // 2b. `q{4,5,6,8}_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` into 64-row `0x7E00`
            //     NaN-poisoned scratch, feeding unpadded `RawF16Act` at `M = 7` into `sg_tensor`.
            for &(m, n, k, test_downstream) in &[
                (7usize, 192usize, 64usize, true),
                (2usize, 130usize, 128usize, false),
                (16usize, 256usize, 512usize, false),
            ] {
                let x_src = prng_f32(m * k, 0xC100 + u64::from(bits) * 43 + (m * n) as u64, 0.7);
                let (x_poisoned, x_f64) = make_nan_poisoned_f16_buf(&device, &x_src, m, k, 64)?;
                let x_act = RawF16Act::unpadded(x_poisoned, m, k)
                    .map_err(|e| gpu_err("swiglu.x_act", e))?;
                let gate_w = make_affine_test_weight(
                    &device,
                    bits,
                    n,
                    k,
                    0xC200 + u64::from(bits) * 17 + n as u64,
                )?;
                let up_w = make_affine_test_weight(
                    &device,
                    bits,
                    n,
                    k,
                    0xC300 + u64::from(bits) * 19 + n as u64,
                )?;

                let mut cpu_y = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut ag = 0.0f64;
                        let mut au = 0.0f64;
                        for j in 0..k {
                            let xv = x_f64[r * k + j];
                            ag += xv * gate_w.dequant[c * k + j];
                            au += xv * up_w.dequant[c * k + j];
                        }
                        cpu_y[r * n + c] = (silu_f64(ag) * au) as f32;
                    }
                }

                let (out_poisoned, _) = make_nan_poisoned_f16_buf(&device, &[], 0, n, 64)?;
                let enc = device.encode().map_err(|e| gpu_err("swiglu.enc", e))?;
                let swiglu_act = match bits {
                    4 => encode_q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                        &enc,
                        n,
                        &x_act,
                        &gate_w.packed,
                        &gate_w.scales,
                        &gate_w.biases,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &out_poisoned,
                    ),
                    5 => encode_q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                        &enc,
                        n,
                        &x_act,
                        &gate_w.packed,
                        &gate_w.scales,
                        &gate_w.biases,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &out_poisoned,
                    ),
                    6 => encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                        &enc,
                        n,
                        &x_act,
                        &gate_w.packed,
                        &gate_w.scales,
                        &gate_w.biases,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &out_poisoned,
                    ),
                    8 => encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                        &enc,
                        n,
                        &x_act,
                        &gate_w.packed,
                        &gate_w.scales,
                        &gate_w.biases,
                        &up_w.packed,
                        &up_w.scales,
                        &up_w.biases,
                        &out_poisoned,
                    ),
                    _ => unreachable!(),
                }
                .map_err(|e| gpu_err("gate_up_swiglu", e))?;

                if test_downstream {
                    let down_n = 128usize;
                    let down_w = make_affine_test_weight(
                        &device,
                        bits,
                        down_n,
                        n,
                        0xC400 + u64::from(bits),
                    )?;
                    let down_out_b = device
                        .buffer(m * down_n * 4)
                        .map_err(|e| gpu_err("swiglu.down_out", e))?;
                    encode_linear_typed(
                        &enc,
                        LinearParams::f32_out(m, down_n, n),
                        LinearInput::RawF16(swiglu_act.clone()),
                        linear_weight_for_bits(bits, &down_w),
                        &down_out_b,
                        LinearScratch::default(),
                    )
                    .map_err(|e| gpu_err("swiglu -> sg_tensor", e))?;
                    enc.finish().map_err(|e| gpu_err("swiglu.finish_ds", e))?;

                    let mut got_y = read_f16_as_f32_vec(swiglu_act.buf(), m * n)?;
                    record(
                        &format!("q{bits}_gate_up_swiglu(M={m},N={n},K={k})"),
                        &cpu_y,
                        &mut got_y,
                    )?;
                    let cpu_y_f16_q: Vec<f32> = cpu_y
                        .iter()
                        .map(|&v| f16_to_f32(f32_to_f16_bits(v)))
                        .collect();
                    let cpu_down = cpu_matmul_f32_ref(&cpu_y_f16_q, &down_w.dequant, m, down_n, n);
                    let mut got_down = read_f32_vec(&down_out_b, m * down_n)?;
                    record(
                        &format!("q{bits}_swiglu_poisoned_to_sg_tensor(M={m},N={down_n},K={n})"),
                        &cpu_down,
                        &mut got_down,
                    )?;
                } else {
                    enc.finish().map_err(|e| gpu_err("swiglu.finish", e))?;
                    let mut got_y = read_f16_as_f32_vec(swiglu_act.buf(), m * n)?;
                    record(
                        &format!("q{bits}_gate_up_swiglu(M={m},N={n},K={k})"),
                        &cpu_y,
                        &mut got_y,
                    )?;
                }
            }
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

/// Build a deterministic branched speculative tree of width `tokens` (`1..=16`)
/// together with its exact 4-tap `conv_idx` gather table (`[tokens, 4]`).
fn build_verify_tree_parents_and_conv_idx(tokens: usize, seed: u64) -> (Vec<i32>, Vec<i32>) {
    let mut parents = Vec::with_capacity(tokens);
    for r in 0..tokens {
        if r == 0 {
            parents.push(-1);
        } else if r <= 2 {
            parents.push((r - 1) as i32);
        } else if (r as u64 + seed).is_multiple_of(3) {
            // Side branch from an ancestor strictly `< r - 1`.
            parents.push(((r - 1) / 2) as i32);
        } else {
            parents.push((r - 1) as i32);
        }
    }
    let mut conv_idx = Vec::with_capacity(tokens * 4);
    for r in 0..tokens {
        // Genie `gdn_deferred_prep_tree_tap4` convention:
        // `0 -> s0, 1 -> s1, 2 -> s2, 3 + node -> current step row node`.
        let mut chain = [0i32; 4];
        chain[3] = 3 + r as i32;
        let mut cur = parents[r];
        let mut hist_slot = 2i32;
        for tap in (0..3).rev() {
            if cur >= 0 {
                chain[tap] = 3 + cur;
                cur = parents[cur as usize];
            } else {
                chain[tap] = hist_slot;
                hist_slot -= 1;
            }
        }
        conv_idx.extend_from_slice(&chain);
    }
    (parents, conv_idx)
}

/// Verify single-dispatch TG-SRAM fused GDN speculative decode (`S7b`):
/// `gdn_decode_deferred_f32_batched8_sg{8,16}` and
/// `gdn_decode_tree_wy_deferred_f32_batched8_sg{8,16}` against the shipped
/// 3-kernel reference (`gdn_deferred_prep_{tree_,}f32_batched8` +
/// `gdn_step_{tree_wy_,}deferred_batched8` + `gdn_norm_sigmoid_to_f16`).
///
/// Covers `tokens in {1, 5, 8, 16}`, `pending in {0, 3, 8}`, linear and branched
/// tree topologies (including mixed batches), `num_lanes in {1, 2, 4, 8}`,
/// double-buffered `conv_state` ping-pong (`key_repeat = 2`), both `_sg8` and
/// `_sg16`, and a perturbed-decay negative control.
pub(super) fn verify_gdn_decode_fused_sg8_sg16(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1e-4;
    const TOL_REL: f32 = 1e-4;

    let kernels = required_gated_hc_kernels();
    let device = open_device(&kernels)?;

    let eps = 1e-6f32;
    let dk = 128usize;
    let dv = 128usize;
    let cap_rows = 16usize;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // Matrix covering tokens in {1, 5, 8, 16}, pending in {0, 3, 8},
    // lanes in {1, 2, 4, 8}, linear & branched tree, and both key_repeat=2
    // geometries (compact 4v/2k and full Qwen4 32v/16k).
    struct CaseCfg {
        name: &'static str,
        v_heads: usize,
        k_heads: usize,
        tokens: &'static [usize],
        pending: &'static [usize],
        is_tree: &'static [bool],
        use_tree_kernel: bool,
        schedule: GdnDecodeWarpSchedule,
        cur_slot_init: usize,
        cur_conv_slot_init: usize,
        seed: u64,
    }

    let matrix = [
        CaseCfg {
            name: "linear_1lane_t1_p0_sg16",
            v_heads: 32,
            k_heads: 16,
            tokens: &[1],
            pending: &[0],
            is_tree: &[false],
            use_tree_kernel: false,
            schedule: GdnDecodeWarpSchedule::Sg16,
            cur_slot_init: 0,
            cur_conv_slot_init: 0,
            seed: 0x7B01,
        },
        CaseCfg {
            name: "linear_1lane_t5_p3_sg16",
            v_heads: 32,
            k_heads: 16,
            tokens: &[5],
            pending: &[3],
            is_tree: &[false],
            use_tree_kernel: false,
            schedule: GdnDecodeWarpSchedule::Sg16,
            cur_slot_init: 1,
            cur_conv_slot_init: 1,
            seed: 0x7B02,
        },
        CaseCfg {
            name: "linear_1lane_t8_p8_sg8",
            v_heads: 32,
            k_heads: 16,
            tokens: &[8],
            pending: &[8],
            is_tree: &[false],
            use_tree_kernel: false,
            schedule: GdnDecodeWarpSchedule::Sg8,
            cur_slot_init: 0,
            cur_conv_slot_init: 1,
            seed: 0x7B03,
        },
        CaseCfg {
            name: "linear_1lane_t16_p3_sg16",
            v_heads: 32,
            k_heads: 16,
            tokens: &[16],
            pending: &[3],
            is_tree: &[false],
            use_tree_kernel: false,
            schedule: GdnDecodeWarpSchedule::Sg16,
            cur_slot_init: 1,
            cur_conv_slot_init: 0,
            seed: 0x7B04,
        },
        CaseCfg {
            name: "linear_4lanes_mixed_tp_sg8",
            v_heads: 8,
            k_heads: 4,
            tokens: &[1, 5, 8, 16],
            pending: &[0, 3, 8, 3],
            is_tree: &[false, false, false, false],
            use_tree_kernel: false,
            schedule: GdnDecodeWarpSchedule::Sg8,
            cur_slot_init: 0,
            cur_conv_slot_init: 0,
            seed: 0x7B05,
        },
        CaseCfg {
            name: "linear_8lanes_sg8",
            v_heads: 4,
            k_heads: 2,
            tokens: &[1, 5, 8, 16, 8, 5, 1, 16],
            pending: &[0, 3, 8, 0, 3, 8, 3, 8],
            is_tree: &[false; 8],
            use_tree_kernel: false,
            schedule: GdnDecodeWarpSchedule::Sg8,
            cur_slot_init: 1,
            cur_conv_slot_init: 1,
            seed: 0x7B06,
        },
        CaseCfg {
            name: "tree_1lane_t8_p0_sg16",
            v_heads: 32,
            k_heads: 16,
            tokens: &[8],
            pending: &[0],
            is_tree: &[true],
            use_tree_kernel: true,
            schedule: GdnDecodeWarpSchedule::Sg16,
            cur_slot_init: 0,
            cur_conv_slot_init: 0,
            seed: 0x7B11,
        },
        CaseCfg {
            name: "tree_1lane_t16_p8_sg16",
            v_heads: 32,
            k_heads: 16,
            tokens: &[16],
            pending: &[8],
            is_tree: &[true],
            use_tree_kernel: true,
            schedule: GdnDecodeWarpSchedule::Sg16,
            cur_slot_init: 1,
            cur_conv_slot_init: 1,
            seed: 0x7B12,
        },
        CaseCfg {
            name: "tree_2lanes_mixed_t5_t16_sg8",
            v_heads: 16,
            k_heads: 8,
            tokens: &[5, 16],
            pending: &[3, 0],
            is_tree: &[true, false],
            use_tree_kernel: true,
            schedule: GdnDecodeWarpSchedule::Sg8,
            cur_slot_init: 0,
            cur_conv_slot_init: 1,
            seed: 0x7B13,
        },
        CaseCfg {
            name: "tree_4lanes_mixed_sg8",
            v_heads: 8,
            k_heads: 4,
            tokens: &[1, 5, 8, 16],
            pending: &[0, 3, 8, 3],
            is_tree: &[false, true, true, true],
            use_tree_kernel: true,
            schedule: GdnDecodeWarpSchedule::Sg8,
            cur_slot_init: 1,
            cur_conv_slot_init: 0,
            seed: 0x7B14,
        },
        CaseCfg {
            name: "tree_8lanes_mixed_sg8",
            v_heads: 4,
            k_heads: 2,
            tokens: &[1, 5, 8, 16, 5, 8, 16, 1],
            pending: &[0, 3, 8, 3, 8, 0, 8, 3],
            is_tree: &[true, false, true, true, false, true, true, false],
            use_tree_kernel: true,
            schedule: GdnDecodeWarpSchedule::Sg8,
            cur_slot_init: 0,
            cur_conv_slot_init: 0,
            seed: 0x7B15,
        },
    ];

    for (case_idx, cfg) in matrix.iter().enumerate() {
        let num_lanes = cfg.tokens.len();
        let key_dim = cfg.k_heads * dk;
        let val_dim = cfg.v_heads * dv;
        let conv_dim = 2 * key_dim + val_dim;
        let total_rows: usize = cfg.tokens.iter().sum();

        // Inputs kept modest so FP16 output rounding is well within `< 1e-4`.
        let qkv_data = prng_f32(total_rows * conv_dim, cfg.seed + 1, 0.20);
        let z_data = prng_f32(total_rows * val_dim, cfg.seed + 2, 0.35);
        let a_data = prng_f32(total_rows * cfg.v_heads, cfg.seed + 3, 0.25);
        let b_data = prng_f32(total_rows * cfg.v_heads, cfg.seed + 4, 0.25);
        let conv_w_f32 = prng_f32(conv_dim * 4, cfg.seed + 5, 0.18);
        let conv_w_u16: Vec<u16> = conv_w_f32.iter().map(|&v| bf16_bits(v)).collect();
        let a_log_data = prng_f32(cfg.v_heads, cfg.seed + 6, 0.15);
        let dt_bias_data = prng_f32(cfg.v_heads, cfg.seed + 7, 0.15);
        let norm_w_data: Vec<f32> = prng_f32(dv, cfg.seed + 8, 0.12)
            .into_iter()
            .map(|v| 0.25 + v)
            .collect();

        let qkv_buf = device
            .buffer_from_bytes(&f32_bytes(&qkv_data))
            .map_err(|e| gpu_err("gdn_fused.qkv", e))?;
        let z_buf = device
            .buffer_from_bytes(&f32_bytes(&z_data))
            .map_err(|e| gpu_err("gdn_fused.z", e))?;
        let a_buf = device
            .buffer_from_bytes(&f32_bytes(&a_data))
            .map_err(|e| gpu_err("gdn_fused.a", e))?;
        let b_buf = device
            .buffer_from_bytes(&f32_bytes(&b_data))
            .map_err(|e| gpu_err("gdn_fused.b", e))?;
        let conv_w_buf = device
            .buffer_from_bytes(&u16_bytes(&conv_w_u16))
            .map_err(|e| gpu_err("gdn_fused.conv_w", e))?;
        let a_log_ref_buf = device
            .buffer_from_bytes(&f32_bytes(&a_log_data))
            .map_err(|e| gpu_err("gdn_fused.a_log_ref", e))?;
        // Negative control: perturb `a_log` (decay) on the fused kernel for case 0.
        let mut a_log_fused_data = a_log_data.clone();
        if inject_perturbation && case_idx == 0 {
            for v in &mut a_log_fused_data {
                *v += 0.5;
            }
        }
        let a_log_fused_buf = device
            .buffer_from_bytes(&f32_bytes(&a_log_fused_data))
            .map_err(|e| gpu_err("gdn_fused.a_log_fused", e))?;
        let dt_bias_buf = device
            .buffer_from_bytes(&f32_bytes(&dt_bias_data))
            .map_err(|e| gpu_err("gdn_fused.dt_bias", e))?;
        let norm_w_buf = device
            .buffer_from_bytes(&f32_bytes(&norm_w_data))
            .map_err(|e| gpu_err("gdn_fused.norm_w", e))?;

        let conv_elems = 3 * conv_dim;
        let rec_elems = cfg.v_heads * dv * dk;
        let slab_floats = gdn_deferred_slab_bytes(cap_rows, conv_dim, cfg.v_heads) / 4;

        let mut ref_conv_bufs = Vec::with_capacity(num_lanes);
        let mut ref_rec_bufs = Vec::with_capacity(num_lanes);
        let mut ref_slab_bufs = Vec::with_capacity(num_lanes);
        let mut fused_conv_slabs = Vec::with_capacity(num_lanes);
        let mut fused_rec_bufs = Vec::with_capacity(num_lanes);
        let mut fused_slab_bufs = Vec::with_capacity(num_lanes);
        let mut conv_idx_bufs: Vec<Option<Buffer>> = Vec::with_capacity(num_lanes);
        let mut parent_bufs: Vec<Option<Buffer>> = Vec::with_capacity(num_lanes);
        let mut row_offsets = Vec::with_capacity(num_lanes);
        let mut row_cursor = 0usize;

        for l in 0..num_lanes {
            row_offsets.push(row_cursor);
            row_cursor += cfg.tokens[l];
            let lseed = cfg.seed + ((l as u64 + 1) << 8);
            let conv_init = prng_f32(conv_elems, lseed + 11, 0.15);
            let rec_init = prng_f32(rec_elems, lseed + 12, 0.08);
            let mut slab_init = prng_f32(slab_floats, lseed + 13, 0.10);
            // Keep pending `g` in (0.2, 0.9) and `beta` in (0.1, 0.8) so pending fold is realistic.
            let slot_floats = cap_rows * (2 * conv_dim + 2 * cfg.v_heads);
            let cur_slot = (cfg.cur_slot_init + l) & 1;
            let base = cur_slot * slot_floats;
            let g_off = base + 2 * cap_rows * conv_dim;
            let b_off = g_off + cap_rows * cfg.v_heads;
            for i in 0..(cap_rows * cfg.v_heads) {
                slab_init[g_off + i] = 0.5 + slab_init[g_off + i].abs().min(0.4);
                slab_init[b_off + i] = 0.3 + slab_init[b_off + i].abs().min(0.4);
            }

            ref_conv_bufs.push(
                device
                    .buffer_from_bytes(&f32_bytes(&conv_init))
                    .map_err(|e| gpu_err("gdn_fused.ref_conv", e))?,
            );
            ref_rec_bufs.push(
                device
                    .buffer_from_bytes(&f32_bytes(&rec_init))
                    .map_err(|e| gpu_err("gdn_fused.ref_rec", e))?,
            );
            ref_slab_bufs.push(
                device
                    .buffer_from_bytes(&f32_bytes(&slab_init))
                    .map_err(|e| gpu_err("gdn_fused.ref_slab", e))?,
            );

            // Double-buffered conv_state slab with `conv_init` loaded into `cur_conv_slot`
            // and opposite slot poisoned with distinct sentinels so any read-from-wrong-slot
            // bug fails immediately.
            let cur_conv_slot = (cfg.cur_conv_slot_init + l) & 1;
            let mut conv_slab_init = vec![-7.75f32; 2 * conv_elems];
            conv_slab_init[cur_conv_slot * conv_elems..(cur_conv_slot + 1) * conv_elems]
                .copy_from_slice(&conv_init);
            fused_conv_slabs.push(
                device
                    .buffer_from_bytes(&f32_bytes(&conv_slab_init))
                    .map_err(|e| gpu_err("gdn_fused.conv_slab", e))?,
            );
            fused_rec_bufs.push(
                device
                    .buffer_from_bytes(&f32_bytes(&rec_init))
                    .map_err(|e| gpu_err("gdn_fused.rec", e))?,
            );
            fused_slab_bufs.push(
                device
                    .buffer_from_bytes(&f32_bytes(&slab_init))
                    .map_err(|e| gpu_err("gdn_fused.slab", e))?,
            );

            if cfg.is_tree[l] {
                let (parents, conv_idx) =
                    build_verify_tree_parents_and_conv_idx(cfg.tokens[l], lseed);
                conv_idx_bufs.push(Some(
                    device
                        .buffer_from_bytes(&i32_bytes(&conv_idx))
                        .map_err(|e| gpu_err("gdn_fused.conv_idx", e))?,
                ));
                parent_bufs.push(Some(
                    device
                        .buffer_from_bytes(&i32_bytes(&parents))
                        .map_err(|e| gpu_err("gdn_fused.parents", e))?,
                ));
            } else {
                conv_idx_bufs.push(None);
                parent_bufs.push(None);
            }
        }

        let ref_delta_buf = device
            .buffer(total_rows * val_dim * 4)
            .map_err(|e| gpu_err("gdn_fused.ref_delta", e))?;
        let ref_out_half = device
            .buffer(total_rows * val_dim * 2)
            .map_err(|e| gpu_err("gdn_fused.ref_out_half", e))?;
        let fused_out_half = device
            .buffer(total_rows * val_dim * 2)
            .map_err(|e| gpu_err("gdn_fused.fused_out_half", e))?;

        // Run 3-kernel reference and 1-kernel fused path.
        let enc = device.encode().map_err(|e| gpu_err("gdn_fused.enc", e))?;
        let eff_schedule = if cfg.use_tree_kernel {
            let ref_lanes: Vec<GdnDeferredTreeLaneArg<'_>> = (0..num_lanes)
                .map(|l| GdnDeferredTreeLaneArg {
                    lane: GdnDeferredLaneArg {
                        row_offset: row_offsets[l],
                        tokens: cfg.tokens[l],
                        pending_tokens: cfg.pending[l],
                        cap_rows,
                        cur_slot: (cfg.cur_slot_init + l) & 1,
                        conv_state: &ref_conv_bufs[l],
                        recurrent_state: &ref_rec_bufs[l],
                        pending_slab: &ref_slab_bufs[l],
                    },
                    conv_idx: conv_idx_bufs[l].as_ref(),
                    parents: parent_bufs[l].as_ref(),
                })
                .collect();
            encode_gdn_deferred_prep_tree_f32_batched8(
                &enc,
                &ref_lanes,
                total_rows,
                conv_dim,
                cfg.v_heads,
                cfg.k_heads,
                dk,
                &qkv_buf,
                &a_buf,
                &b_buf,
                &conv_w_buf,
                &a_log_ref_buf,
                &dt_bias_buf,
            )
            .map_err(|e| gpu_err("gdn_fused.ref_prep_tree", e))?;
            encode_gdn_step_tree_wy_deferred_batched8(
                &enc,
                &ref_lanes,
                total_rows,
                cfg.v_heads,
                dv,
                dk,
                cfg.k_heads,
                &ref_delta_buf,
            )
            .map_err(|e| gpu_err("gdn_fused.ref_step_tree", e))?;
            let _ = encode_gdn_norm_sigmoid_to_f16_into(
                &enc,
                total_rows,
                cfg.v_heads,
                dv,
                eps,
                &ref_delta_buf,
                &z_buf,
                None,
                &norm_w_buf,
                &ref_out_half,
            )
            .map_err(|e| gpu_err("gdn_fused.ref_norm", e))?;

            let fused_lanes: Vec<GdnDecodeDeferredTreeLaneArg<'_>> = (0..num_lanes)
                .map(|l| GdnDecodeDeferredTreeLaneArg {
                    lane: GdnDecodeDeferredLaneArg {
                        row_offset: row_offsets[l],
                        tokens: cfg.tokens[l],
                        pending_tokens: cfg.pending[l],
                        cap_rows,
                        cur_slot: (cfg.cur_slot_init + l) & 1,
                        cur_conv_slot: (cfg.cur_conv_slot_init + l) & 1,
                        conv_state_slab: &fused_conv_slabs[l],
                        recurrent_state: &fused_rec_bufs[l],
                        pending_slab: &fused_slab_bufs[l],
                    },
                    conv_idx: conv_idx_bufs[l].as_ref(),
                    parents: parent_bufs[l].as_ref(),
                })
                .collect();
            let eff_schedule = match cfg.schedule {
                GdnDecodeWarpSchedule::Sg16
                    if !device
                        .max_threads_per_threadgroup(
                            metal::nn::gated_hc::GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL,
                        )
                        .is_some_and(|m| m >= 512) =>
                {
                    GdnDecodeWarpSchedule::Sg8
                }
                other => other,
            };
            let _ = encode_gdn_decode_tree_wy_deferred_f32_batched8_into(
                &enc,
                &fused_lanes,
                eff_schedule,
                total_rows,
                conv_dim,
                cfg.v_heads,
                cfg.k_heads,
                eps,
                &qkv_buf,
                &z_buf,
                &a_buf,
                &b_buf,
                &conv_w_buf,
                &a_log_fused_buf,
                &dt_bias_buf,
                &norm_w_buf,
                &fused_out_half,
            )
            .map_err(|e| gpu_err("gdn_fused.fused_tree", e))?;
            eff_schedule
        } else {
            let ref_lanes: Vec<GdnDeferredLaneArg<'_>> = (0..num_lanes)
                .map(|l| GdnDeferredLaneArg {
                    row_offset: row_offsets[l],
                    tokens: cfg.tokens[l],
                    pending_tokens: cfg.pending[l],
                    cap_rows,
                    cur_slot: (cfg.cur_slot_init + l) & 1,
                    conv_state: &ref_conv_bufs[l],
                    recurrent_state: &ref_rec_bufs[l],
                    pending_slab: &ref_slab_bufs[l],
                })
                .collect();
            encode_gdn_deferred_prep_f32_batched8(
                &enc,
                &ref_lanes,
                total_rows,
                conv_dim,
                cfg.v_heads,
                cfg.k_heads,
                dk,
                &qkv_buf,
                &a_buf,
                &b_buf,
                &conv_w_buf,
                &a_log_ref_buf,
                &dt_bias_buf,
            )
            .map_err(|e| gpu_err("gdn_fused.ref_prep_lin", e))?;
            encode_gdn_step_deferred_batched8(
                &enc,
                &ref_lanes,
                total_rows,
                cfg.v_heads,
                dv,
                dk,
                cfg.k_heads,
                &ref_delta_buf,
            )
            .map_err(|e| gpu_err("gdn_fused.ref_step_lin", e))?;
            let _ = encode_gdn_norm_sigmoid_to_f16_into(
                &enc,
                total_rows,
                cfg.v_heads,
                dv,
                eps,
                &ref_delta_buf,
                &z_buf,
                None,
                &norm_w_buf,
                &ref_out_half,
            )
            .map_err(|e| gpu_err("gdn_fused.ref_norm_lin", e))?;

            let fused_lanes: Vec<GdnDecodeDeferredLaneArg<'_>> = (0..num_lanes)
                .map(|l| GdnDecodeDeferredLaneArg {
                    row_offset: row_offsets[l],
                    tokens: cfg.tokens[l],
                    pending_tokens: cfg.pending[l],
                    cap_rows,
                    cur_slot: (cfg.cur_slot_init + l) & 1,
                    cur_conv_slot: (cfg.cur_conv_slot_init + l) & 1,
                    conv_state_slab: &fused_conv_slabs[l],
                    recurrent_state: &fused_rec_bufs[l],
                    pending_slab: &fused_slab_bufs[l],
                })
                .collect();
            let eff_schedule = match cfg.schedule {
                GdnDecodeWarpSchedule::Sg16
                    if !device
                        .max_threads_per_threadgroup(
                            metal::nn::gated_hc::GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL,
                        )
                        .is_some_and(|m| m >= 512) =>
                {
                    GdnDecodeWarpSchedule::Sg8
                }
                other => other,
            };
            let _ = encode_gdn_decode_deferred_f32_batched8_into(
                &enc,
                &fused_lanes,
                eff_schedule,
                total_rows,
                conv_dim,
                cfg.v_heads,
                cfg.k_heads,
                eps,
                &qkv_buf,
                &z_buf,
                &a_buf,
                &b_buf,
                &conv_w_buf,
                &a_log_fused_buf,
                &dt_bias_buf,
                &norm_w_buf,
                &fused_out_half,
            )
            .map_err(|e| gpu_err("gdn_fused.fused_lin", e))?;
            eff_schedule
        };
        enc.finish().map_err(|e| gpu_err("gdn_fused.finish", e))?;

        let eff_tag = match eff_schedule {
            GdnDecodeWarpSchedule::Sg8 => "sg8",
            GdnDecodeWarpSchedule::Sg16 => "sg16",
            GdnDecodeWarpSchedule::Auto => "auto",
        };
        let case_label = if eff_schedule == cfg.schedule {
            cfg.name.to_owned()
        } else {
            format!("{}(eff={eff_tag})", cfg.name)
        };

        // 1. Compare final `half4` output (`RawF16Act`).
        let ref_out = read_f16_as_f32_vec(&ref_out_half, total_rows * val_dim)?;
        let mut fused_out = read_f16_as_f32_vec(&fused_out_half, total_rows * val_dim)?;
        let (ma, mr) = check_parity(
            &format!("{case_label}:out_half"),
            &ref_out,
            &mut fused_out,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(ma);
        worst_rel = worst_rel.max(mr);
        cases += 1;

        // 2. Compare committed `conv_state` (from `nxt_conv_slot`), committed `recurrent_state`,
        //    and `nxt_slot` of `pending_slab` (`qkv`, `conv`, `g`, `beta`) for every lane.
        let slot_floats = cap_rows * (2 * conv_dim + 2 * cfg.v_heads);
        for l in 0..num_lanes {
            let nxt_conv_slot = 1 - ((cfg.cur_conv_slot_init + l) & 1);
            let ref_conv = read_f32_vec(&ref_conv_bufs[l], conv_elems)?;
            let mut fused_conv_all = read_f32_vec(&fused_conv_slabs[l], 2 * conv_elems)?;
            let fused_conv =
                &mut fused_conv_all[nxt_conv_slot * conv_elems..(nxt_conv_slot + 1) * conv_elems];
            let (ca, cr) = check_parity(
                &format!("{case_label}:lane{l}:conv_state"),
                &ref_conv,
                fused_conv,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ca);
            worst_rel = worst_rel.max(cr);

            let ref_rec = read_f32_vec(&ref_rec_bufs[l], rec_elems)?;
            let mut fused_rec = read_f32_vec(&fused_rec_bufs[l], rec_elems)?;
            let (ra, rr) = check_parity(
                &format!("{case_label}:lane{l}:recurrent_state"),
                &ref_rec,
                &mut fused_rec,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ra);
            worst_rel = worst_rel.max(rr);

            let nxt_slot = 1 - ((cfg.cur_slot_init + l) & 1);
            let ref_slab = read_f32_vec(&ref_slab_bufs[l], 2 * slot_floats)?;
            let mut fused_slab = read_f32_vec(&fused_slab_bufs[l], 2 * slot_floats)?;
            let base = nxt_slot * slot_floats;
            let tok = cfg.tokens[l];
            let qkv_len = tok * conv_dim;
            let (qa, qr) = check_parity(
                &format!("{case_label}:lane{l}:nxt_qkv"),
                &ref_slab[base..base + qkv_len],
                &mut fused_slab[base..base + qkv_len],
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(qa);
            worst_rel = worst_rel.max(qr);

            let c_base = base + cap_rows * conv_dim;
            let (xa, xr) = check_parity(
                &format!("{case_label}:lane{l}:nxt_conv"),
                &ref_slab[c_base..c_base + qkv_len],
                &mut fused_slab[c_base..c_base + qkv_len],
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(xa);
            worst_rel = worst_rel.max(xr);

            let g_base = base + 2 * cap_rows * conv_dim;
            let b_base = g_base + cap_rows * cfg.v_heads;
            let g_len = tok * cfg.v_heads;
            let (ga, gr) = check_parity(
                &format!("{case_label}:lane{l}:nxt_g"),
                &ref_slab[g_base..g_base + g_len],
                &mut fused_slab[g_base..g_base + g_len],
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ga);
            worst_rel = worst_rel.max(gr);
            let (ba, br) = check_parity(
                &format!("{case_label}:lane{l}:nxt_beta"),
                &ref_slab[b_base..b_base + g_len],
                &mut fused_slab[b_base..b_base + g_len],
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ba);
            worst_rel = worst_rel.max(br);
            cases += 1;
        }
    }

    // Verify `gdn_conv_state_slab_bytes` contract sanity.
    if gdn_conv_state_slab_bytes(8192) != 2 * 3 * 8192 * 4 {
        return Err("gdn_conv_state_slab_bytes mismatch".to_owned());
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}
