#![forbid(unsafe_code)]

//! Shipped Metal kernel verification suite for model-agnostic `BD-GDN` preview,
//! `moe_block_coreset_mask_f32`, bidirectional `0xFFFF` paged tree attention, and
//! GPU response-only penalties / online entropy verify primitives.

use std::mem::size_of;

use metal::kv_pool::{
    encode_attention_multirow_paged_batch_tree, encode_cache_write_v_paged, encode_rope_k_paged,
    multirow_attn_plan, KvFormat, KvPoolLayout, PagedBatchLaneDesc, PagedBatchMultirowConfig,
    MULTIROW_MAX_Q_LEN, PAGED_KV_KERNELS,
};
use metal::nn::loop_ops::{encode_moe_route_topk, MoeScoringKind};
use metal::nn::{
    encode_attention_multirow_paged_tree, encode_attention_paged_tree, encode_bd_gdn_conv1d_silu,
    encode_bd_gdn_conv1d_silu_batched, encode_bd_gdn_local_memory,
    encode_bd_gdn_local_memory_batched, encode_moe_block_coreset_mask, encode_rope_k_paged_tree,
    encode_rope_q_tree, encode_sample_response_penalties, encode_sample_verify_entropy,
    required_bd_gdn_kernels, required_response_verify_kernels,
    verify_entropy_partial_scratch_bytes, AttentionShape, BdGdnConv1dLaunch,
    BdGdnLocalMemoryLaunch, BdGdnLocalMemoryShape, BdGdnWeightDtype, Buffer, Device,
    MoeBlockCoresetLaunch, ResponsePenaltyConfig, ResponsePenaltyLaunch, VerifyAcceptMode,
    VerifyEntropyLaunch, DEFAULT_MOE_CORESET_EPS, DEFAULT_VERIFY_ENTROPY_DELTA,
    DEFAULT_VERIFY_ENTROPY_RATIO, MOE_BLOCK_CORESET_MASK_F32_KERNEL, PAGED_TREE_ATTN_KERNELS,
};

use super::{check_parity, f32_bytes, open_device, prng_f32, u16_bytes, u32_bytes, SuiteOutcome};

const TOL_CONV_ABS: f32 = 1.0e-5;
const TOL_CONV_REL: f32 = 1.0e-5;
const TOL_LOCAL_MEM_ABS: f32 = 2.0e-5;
const TOL_LOCAL_MEM_REL: f32 = 2.0e-5;
const TOL_CORESET_WEIGHT_ABS: f32 = 1.0e-6;
const TOL_ATTN_FP32: f32 = 2.0e-5;
const TOL_ATTN_BF16: f32 = 8.0e-3;
const TOL_ATTN_INT8: f32 = 1.5e-2;
const TOL_PENALTY_ABS: f32 = 1.0e-6;
const TOL_VERIFY_STAT_ABS: f32 = 5.0e-5;

fn gpu_err(ctx: &str, err: impl std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

#[inline]
fn f32_to_bf16_trunc(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn read_u32_vec(buf: &Buffer, count: usize) -> Result<Vec<u32>, String> {
    let bytes = buf
        .read_range(0, count * size_of::<u32>())
        .map_err(|e| gpu_err("read_u32_vec", e))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

fn read_f32_vec(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let bytes = buf
        .read_range(0, count * size_of::<f32>())
        .map_err(|e| gpu_err("read_f32_vec", e))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn open_bd_gdn_coreset_device() -> Result<Device, String> {
    let mut kernels = required_bd_gdn_kernels();
    kernels.extend(required_response_verify_kernels());
    kernels.push(MOE_BLOCK_CORESET_MASK_F32_KERNEL);
    kernels.push("moe_route_topk_f32");
    kernels.extend_from_slice(PAGED_TREE_ATTN_KERNELS);
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    open_device(&kernels)
}

// ---------------------------------------------------------------------------
// Sub-Suite 1: bd_gdn_conv1d_silu (single + batched8)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_bd_gdn_conv1d_silu_f64(
    x: &[f32],
    conv_states: &[&[f32]],
    left_w: &[f32],
    right_w: &[f32],
    channels: usize,
    block_len: usize,
    lane_masks: &[u32],
) -> Vec<f32> {
    let num_lanes = lane_masks.len();
    let mut out = vec![0.0f32; num_lanes * block_len * channels];
    for (lane, &raw_mask) in lane_masks.iter().enumerate() {
        let mask = if block_len >= 32 {
            raw_mask
        } else {
            raw_mask & ((1u32 << block_len) - 1)
        };
        let state = conv_states[lane];
        for t in 0..block_len {
            if ((mask >> t) & 1) == 0 {
                continue;
            }
            for c in 0..channels {
                let mut acc = 0.0f64;
                for k in 0..4usize {
                    let tau = (t as isize) - ((3 - k) as isize);
                    let tap = if tau < 0 {
                        f64::from(state[((tau + 3) as usize) * channels + c])
                    } else {
                        let ut = tau as usize;
                        if ((mask >> ut) & 1) != 0 {
                            f64::from(x[(lane * block_len + ut) * channels + c])
                        } else {
                            0.0
                        }
                    };
                    acc += f64::from(left_w[c * 4 + k]) * tap;
                }
                for r in 0..3usize {
                    let look = t + 1 + r;
                    if look < block_len && ((mask >> look) & 1) != 0 {
                        let x_look = f64::from(x[(lane * block_len + look) * channels + c]);
                        acc += f64::from(right_w[c * 3 + r]) * x_look;
                    }
                }
                let silu = acc / (1.0 + (-acc).exp());
                out[(lane * block_len + t) * channels + c] = silu as f32;
            }
        }
    }
    out
}

fn verify_bd_gdn_conv1d_silu_subsuite(
    device: &Device,
    inject_perturbation: bool,
) -> Result<(usize, f32, f32), String> {
    struct ConvCase {
        tag: &'static str,
        channels: usize,
        block_len: usize,
        masks: &'static [u32],
        left_dtype: BdGdnWeightDtype,
        right_dtype: BdGdnWeightDtype,
        zero_state: bool,
        poison_invalid_nan: bool,
        batched: bool,
        seed: u64,
    }

    let cases_spec = [
        ConvCase {
            tag: "clover_8192_full16_bf16",
            channels: 8192,
            block_len: 16,
            masks: &[0xFFFF],
            left_dtype: BdGdnWeightDtype::Bf16,
            right_dtype: BdGdnWeightDtype::Bf16,
            zero_state: false,
            poison_invalid_nan: false,
            batched: false,
            seed: 0xBD01_0001,
        },
        ConvCase {
            tag: "tail7_nan_poison_bf16_f32",
            channels: 256,
            block_len: 16,
            masks: &[0x007F],
            left_dtype: BdGdnWeightDtype::Bf16,
            right_dtype: BdGdnWeightDtype::F32,
            zero_state: false,
            poison_invalid_nan: true,
            batched: false,
            seed: 0xBD01_0002,
        },
        ConvCase {
            tag: "valid1_causal_only",
            channels: 256,
            block_len: 16,
            masks: &[0x0001],
            left_dtype: BdGdnWeightDtype::Bf16,
            right_dtype: BdGdnWeightDtype::Bf16,
            zero_state: false,
            poison_invalid_nan: true,
            batched: false,
            seed: 0xBD01_0003,
        },
        ConvCase {
            tag: "valid_mask_zero",
            channels: 256,
            block_len: 16,
            masks: &[0x0000],
            left_dtype: BdGdnWeightDtype::F32,
            right_dtype: BdGdnWeightDtype::F32,
            zero_state: false,
            poison_invalid_nan: true,
            batched: false,
            seed: 0xBD01_0004,
        },
        ConvCase {
            tag: "block32_zero_state_f32",
            channels: 256,
            block_len: 32,
            masks: &[0xFFFF_FFFF],
            left_dtype: BdGdnWeightDtype::F32,
            right_dtype: BdGdnWeightDtype::F32,
            zero_state: true,
            poison_invalid_nan: false,
            batched: false,
            seed: 0xBD01_0005,
        },
        ConvCase {
            tag: "batched8_5lanes_heterogeneous",
            channels: 256,
            block_len: 16,
            masks: &[0xFFFF, 0x01FF, 0x0001, 0x0000, 0x7FFF],
            left_dtype: BdGdnWeightDtype::Bf16,
            right_dtype: BdGdnWeightDtype::F32,
            zero_state: false,
            poison_invalid_nan: true,
            batched: true,
            seed: 0xBD01_0006,
        },
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut count = 0usize;

    for (idx, spec) in cases_spec.iter().enumerate() {
        let num_lanes = spec.masks.len();
        let mut x_host = prng_f32(
            num_lanes * spec.block_len * spec.channels,
            spec.seed ^ 0x1111,
            0.75,
        );
        if spec.poison_invalid_nan {
            for (lane, &mask) in spec.masks.iter().enumerate() {
                for t in 0..spec.block_len {
                    if ((mask >> t) & 1) == 0 {
                        let base = (lane * spec.block_len + t) * spec.channels;
                        x_host[base..base + spec.channels].fill(f32::NAN);
                    }
                }
            }
        }

        let lw_raw = prng_f32(spec.channels * 4, spec.seed ^ 0x2222, 0.5);
        let rw_raw = prng_f32(spec.channels * 3, spec.seed ^ 0x3333, 0.5);

        let (lw_bytes, lw_oracle) = match spec.left_dtype {
            BdGdnWeightDtype::Bf16 => {
                let u16s: Vec<u16> = lw_raw.iter().map(|&v| f32_to_bf16_trunc(v)).collect();
                let f32s: Vec<f32> = u16s.iter().map(|&b| bf16_to_f32(b)).collect();
                (u16_bytes(&u16s), f32s)
            }
            BdGdnWeightDtype::F32 => (f32_bytes(&lw_raw), lw_raw.clone()),
        };

        let mut rw_gpu_raw = rw_raw.clone();
        let rw_oracle = match spec.right_dtype {
            BdGdnWeightDtype::Bf16 => {
                let u16s: Vec<u16> = rw_raw.iter().map(|&v| f32_to_bf16_trunc(v)).collect();
                u16s.iter().map(|&b| bf16_to_f32(b)).collect()
            }
            BdGdnWeightDtype::F32 => rw_raw.clone(),
        };
        if inject_perturbation && idx == 0 {
            for v in &mut rw_gpu_raw {
                *v = -*v;
            }
        }
        let rw_bytes = match spec.right_dtype {
            BdGdnWeightDtype::Bf16 => {
                let u16s: Vec<u16> = rw_gpu_raw.iter().map(|&v| f32_to_bf16_trunc(v)).collect();
                u16_bytes(&u16s)
            }
            BdGdnWeightDtype::F32 => f32_bytes(&rw_gpu_raw),
        };

        let mut state_vecs = Vec::with_capacity(num_lanes);
        for l in 0..num_lanes {
            if spec.zero_state {
                state_vecs.push(vec![0.0f32; 3 * spec.channels]);
            } else {
                state_vecs.push(prng_f32(
                    3 * spec.channels,
                    spec.seed ^ (0x4000 + l as u64),
                    0.6,
                ));
            }
        }
        let state_slices: Vec<&[f32]> = state_vecs.iter().map(|v| v.as_slice()).collect();
        let ref_out = cpu_bd_gdn_conv1d_silu_f64(
            &x_host,
            &state_slices,
            &lw_oracle,
            &rw_oracle,
            spec.channels,
            spec.block_len,
            spec.masks,
        );

        let b_x = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err(spec.tag, e))?;
        let b_lw = device
            .buffer_from_bytes(&lw_bytes)
            .map_err(|e| gpu_err(spec.tag, e))?;
        let b_rw = device
            .buffer_from_bytes(&rw_bytes)
            .map_err(|e| gpu_err(spec.tag, e))?;
        let b_out = device
            .buffer_from_bytes(&f32_bytes(&vec![
                999.0f32;
                num_lanes * spec.block_len * spec.channels
            ]))
            .map_err(|e| gpu_err(spec.tag, e))?;

        let enc = device.encode().map_err(|e| gpu_err(spec.tag, e))?;
        let mut batched_state_bufs = Vec::new();
        let mut arena_state_buf = None;
        if spec.batched {
            for sv in &state_vecs {
                batched_state_bufs.push(
                    device
                        .buffer_from_bytes(&f32_bytes(sv))
                        .map_err(|e| gpu_err(spec.tag, e))?,
                );
            }
            let refs: Vec<&Buffer> = batched_state_bufs.iter().collect();
            let launch = BdGdnConv1dLaunch {
                channels: spec.channels,
                block_len: spec.block_len,
                lane_valid_masks: spec.masks,
                left_weight_dtype: spec.left_dtype,
                right_weight_dtype: spec.right_dtype,
                x: &b_x,
                conv_state: None,
                conv_weight: &b_lw,
                conv_right_weight: &b_rw,
                out: &b_out,
            };
            encode_bd_gdn_conv1d_silu_batched(&enc, &refs, &launch)
                .map_err(|e| gpu_err(spec.tag, e))?;
        } else {
            let flat_state: Vec<f32> = state_vecs.iter().flat_map(|v| v.iter().copied()).collect();
            let st_buf = device
                .buffer_from_bytes(&f32_bytes(&flat_state))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let launch = BdGdnConv1dLaunch {
                channels: spec.channels,
                block_len: spec.block_len,
                lane_valid_masks: spec.masks,
                left_weight_dtype: spec.left_dtype,
                right_weight_dtype: spec.right_dtype,
                x: &b_x,
                conv_state: Some(&st_buf),
                conv_weight: &b_lw,
                conv_right_weight: &b_rw,
                out: &b_out,
            };
            encode_bd_gdn_conv1d_silu(&enc, &launch).map_err(|e| gpu_err(spec.tag, e))?;
            arena_state_buf = Some(st_buf);
        }
        enc.finish().map_err(|e| gpu_err(spec.tag, e))?;

        let mut got = b_out.read_f32().map_err(|e| gpu_err(spec.tag, e))?;
        for (lane, &mask) in spec.masks.iter().enumerate() {
            for t in 0..spec.block_len {
                if ((mask >> t) & 1) == 0 {
                    let base = (lane * spec.block_len + t) * spec.channels;
                    for (c, &val) in got[base..base + spec.channels].iter().enumerate() {
                        if val.to_bits() != 0 {
                            return Err(format!(
                                "bd_gdn_conv1d_silu[{}]: invalid slot ({lane},{t},{c}) non-zero: {val}",
                                spec.tag
                            ));
                        }
                    }
                }
            }
        }

        let (a, r) = check_parity(
            &format!("bd_gdn_conv1d_silu[{}]", spec.tag),
            &ref_out,
            &mut got,
            TOL_CONV_ABS,
            TOL_CONV_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);

        // Readback check: conv_state buffers must be 100% unmodified bit-for-bit.
        if spec.batched {
            for (l, (buf, orig)) in batched_state_bufs.iter().zip(state_vecs.iter()).enumerate() {
                let after = buf.read_f32().map_err(|e| gpu_err(spec.tag, e))?;
                for (i, (&a_val, &o_val)) in after.iter().zip(orig.iter()).enumerate() {
                    if a_val.to_bits() != o_val.to_bits() {
                        return Err(format!(
                            "bd_gdn_conv1d_silu_batched8[{}]: conv_state mutated at lane {l} idx {i}",
                            spec.tag
                        ));
                    }
                }
            }
        } else if let Some(st_buf) = arena_state_buf {
            let after = st_buf.read_f32().map_err(|e| gpu_err(spec.tag, e))?;
            let orig: Vec<f32> = state_vecs.iter().flat_map(|v| v.iter().copied()).collect();
            for (i, (&a_val, &o_val)) in after.iter().zip(orig.iter()).enumerate() {
                if a_val.to_bits() != o_val.to_bits() {
                    return Err(format!(
                        "bd_gdn_conv1d_silu[{}]: conv_state mutated at idx {i}",
                        spec.tag
                    ));
                }
            }
        }
        count += 1;
    }

    Ok((count, worst_abs, worst_rel))
}

// ---------------------------------------------------------------------------
// Sub-Suite 2: bd_gdn_local_memory (single + batched8)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_bd_gdn_local_memory_f64(
    qkv: &[f32],
    states: &[&[f32]],
    logit_scale: &[f32],
    history_bias: &[f32],
    history_c: &[f32],
    shape: BdGdnLocalMemoryShape,
    lane_masks: &[u32],
) -> Vec<f32> {
    let kh = shape.key_heads;
    let vh = shape.value_heads;
    let dk = shape.key_dim;
    let dv = shape.value_dim;
    let gqa = vh / kh;
    let key_total = kh * dk;
    let val_total = vh * dv;
    let num_lanes = lane_masks.len();
    let mut out = vec![0.0f32; num_lanes * shape.block_len * val_total];

    let l2_norm = |slice: &[f32]| -> Vec<f64> {
        let mut sq = 0.0f64;
        for &x in slice {
            let xf = f64::from(x);
            sq += xf * xf;
        }
        let inv = 1.0 / (sq + f64::from(shape.rms_eps)).sqrt();
        slice.iter().map(|&x| f64::from(x) * inv).collect()
    };

    let inv_sqrt_dk = 1.0 / (dk as f64).sqrt();

    for (lane, &raw_mask) in lane_masks.iter().enumerate() {
        let mask = if shape.block_len >= 32 {
            raw_mask
        } else {
            raw_mask & ((1u32 << shape.block_len) - 1)
        };
        if mask == 0 {
            continue;
        }
        let valid_count = mask.count_ones().max(1);
        let state = states[lane];
        for h in 0..vh {
            let k_head = h / gqa;
            let l_hist = f64::from(history_bias[h])
                + f64::from(history_c[h])
                    * (f64::from(valid_count) / f64::from(shape.reference_block_size)).ln();
            let l_scale = f64::from(logit_scale[h]);

            let mut q_hats = vec![Vec::new(); shape.block_len];
            let mut k_hats = vec![Vec::new(); shape.block_len];
            for t in 0..shape.block_len {
                if ((mask >> t) & 1) != 0 {
                    let row_base = (lane * shape.block_len + t) * shape.qkv_stride;
                    q_hats[t] = l2_norm(&qkv[row_base + k_head * dk..row_base + (k_head + 1) * dk]);
                    k_hats[t] = l2_norm(
                        &qkv[row_base + key_total + k_head * dk
                            ..row_base + key_total + (k_head + 1) * dk],
                    );
                }
            }

            for (i, q_i) in q_hats.iter().enumerate().take(shape.block_len) {
                if ((mask >> i) & 1) == 0 {
                    continue;
                }
                let mut logits = vec![f64::NEG_INFINITY; shape.block_len];
                let mut max_l = l_hist;
                for j in 0..shape.block_len {
                    if ((mask >> j) & 1) != 0 {
                        let dot: f64 = q_i.iter().zip(k_hats[j].iter()).map(|(&q, &k)| q * k).sum();
                        let val = l_scale * dot;
                        logits[j] = val;
                        if val > max_l {
                            max_l = val;
                        }
                    }
                }

                let e_hist = (l_hist - max_l).exp();
                let mut exps = vec![0.0f64; shape.block_len];
                let mut denom = e_hist;
                for j in 0..shape.block_len {
                    if ((mask >> j) & 1) != 0 {
                        let e = (logits[j] - max_l).exp();
                        exps[j] = e;
                        denom += e;
                    }
                }
                let p_hist = e_hist / denom;

                let out_base = (lane * shape.block_len + i) * val_total + h * dv;
                for d in 0..dv {
                    let s_base = (h * dv + d) * dk;
                    let mut r_val = 0.0f64;
                    for c in 0..dk {
                        r_val += f64::from(state[s_base + c]) * q_i[c];
                    }
                    r_val *= inv_sqrt_dk;

                    let mut y = p_hist * r_val;
                    for (j, &e_j) in exps.iter().enumerate().take(shape.block_len) {
                        if ((mask >> j) & 1) != 0 {
                            let v_base = (lane * shape.block_len + j) * shape.qkv_stride
                                + 2 * key_total
                                + h * dv;
                            y += (e_j / denom) * f64::from(qkv[v_base + d]);
                        }
                    }
                    out[out_base + d] = y as f32;
                }
            }
        }
    }
    out
}

fn verify_bd_gdn_local_memory_subsuite(
    device: &Device,
    inject_perturbation: bool,
) -> Result<(usize, f32, f32), String> {
    struct LocalMemCase {
        tag: &'static str,
        kh: usize,
        vh: usize,
        dk: usize,
        dv: usize,
        block_len: usize,
        masks: &'static [u32],
        zero_state: bool,
        poison_invalid_nan: bool,
        batched: bool,
        logit_scale_const: Option<f32>,
        seed: u64,
    }

    let cases_spec = [
        LocalMemCase {
            tag: "clover_16_32_128_b16",
            kh: 16,
            vh: 32,
            dk: 128,
            dv: 128,
            block_len: 16,
            masks: &[0xFFFF],
            zero_state: false,
            poison_invalid_nan: false,
            batched: false,
            logit_scale_const: None,
            seed: 0xBD02_0001,
        },
        LocalMemCase {
            tag: "clover_lowconf_b32",
            kh: 16,
            vh: 32,
            dk: 128,
            dv: 128,
            block_len: 32,
            masks: &[0xFFFF_FFFF],
            zero_state: false,
            poison_invalid_nan: false,
            batched: false,
            logit_scale_const: None,
            seed: 0xBD02_0002,
        },
        LocalMemCase {
            tag: "tail5_nan_poison",
            kh: 4,
            vh: 8,
            dk: 128,
            dv: 128,
            block_len: 16,
            masks: &[0x001F],
            zero_state: false,
            poison_invalid_nan: true,
            batched: false,
            logit_scale_const: None,
            seed: 0xBD02_0003,
        },
        LocalMemCase {
            tag: "tail1_history_shift",
            kh: 4,
            vh: 8,
            dk: 128,
            dv: 128,
            block_len: 16,
            masks: &[0x0001],
            zero_state: false,
            poison_invalid_nan: true,
            batched: false,
            logit_scale_const: None,
            seed: 0xBD02_0004,
        },
        LocalMemCase {
            tag: "valid_mask_zero",
            kh: 2,
            vh: 4,
            dk: 128,
            dv: 32,
            block_len: 16,
            masks: &[0x0000],
            zero_state: false,
            poison_invalid_nan: true,
            batched: false,
            logit_scale_const: None,
            seed: 0xBD02_0005,
        },
        LocalMemCase {
            tag: "generic_dk32_dv32_b9",
            kh: 2,
            vh: 4,
            dk: 32,
            dv: 32,
            block_len: 9,
            masks: &[0x01FF],
            zero_state: false,
            poison_invalid_nan: false,
            batched: false,
            logit_scale_const: None,
            seed: 0xBD02_0006,
        },
        LocalMemCase {
            tag: "generic_unaligned_dk37_dv19",
            kh: 2,
            vh: 6,
            dk: 37,
            dv: 19,
            block_len: 7,
            masks: &[0x007F],
            zero_state: false,
            poison_invalid_nan: false,
            batched: false,
            logit_scale_const: None,
            seed: 0xBD02_0007,
        },
        LocalMemCase {
            tag: "scale_isolation_zero_state",
            kh: 4,
            vh: 8,
            dk: 128,
            dv: 64,
            block_len: 16,
            masks: &[0xFFFF],
            zero_state: true,
            poison_invalid_nan: false,
            batched: false,
            logit_scale_const: Some(2.5),
            seed: 0xBD02_0008,
        },
        LocalMemCase {
            tag: "batched8_4lanes_distinct_sb",
            kh: 4,
            vh: 8,
            dk: 128,
            dv: 64,
            block_len: 16,
            masks: &[0xFFFF, 0x003F, 0x0001, 0x0000],
            zero_state: false,
            poison_invalid_nan: true,
            batched: true,
            logit_scale_const: None,
            seed: 0xBD02_0009,
        },
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut count = 0usize;

    for (idx, spec) in cases_spec.iter().enumerate() {
        let num_lanes = spec.masks.len();
        let qkv_stride = 2 * spec.kh * spec.dk + spec.vh * spec.dv;
        let shape = BdGdnLocalMemoryShape {
            key_heads: spec.kh,
            value_heads: spec.vh,
            key_dim: spec.dk,
            value_dim: spec.dv,
            qkv_stride,
            block_len: spec.block_len,
            rms_eps: 1.0e-6,
            reference_block_size: 32.0,
        };

        let mut qkv_host = prng_f32(
            num_lanes * spec.block_len * qkv_stride,
            spec.seed ^ 0x1111,
            0.8,
        );
        if spec.poison_invalid_nan {
            for (lane, &mask) in spec.masks.iter().enumerate() {
                for t in 0..spec.block_len {
                    if ((mask >> t) & 1) == 0 {
                        let base = (lane * spec.block_len + t) * qkv_stride;
                        qkv_host[base..base + qkv_stride].fill(f32::NAN);
                    }
                }
            }
        }

        let logit_scale = match spec.logit_scale_const {
            Some(c) => vec![c; spec.vh],
            None => prng_f32(spec.vh, spec.seed ^ 0x2222, 2.0)
                .into_iter()
                .map(|v| v.abs() + 0.5)
                .collect(),
        };
        let mut history_bias = prng_f32(spec.vh, spec.seed ^ 0x3333, 0.7);
        let history_c = prng_f32(spec.vh, spec.seed ^ 0x4444, 0.5);

        let mut state_vecs = Vec::with_capacity(num_lanes);
        for l in 0..num_lanes {
            let elems = spec.vh * spec.dv * spec.dk;
            if spec.zero_state {
                state_vecs.push(vec![0.0f32; elems]);
            } else {
                state_vecs.push(prng_f32(elems, spec.seed ^ (0x5000 + l as u64), 0.4));
            }
        }
        let state_slices: Vec<&[f32]> = state_vecs.iter().map(|v| v.as_slice()).collect();
        let ref_out = cpu_bd_gdn_local_memory_f64(
            &qkv_host,
            &state_slices,
            &logit_scale,
            &history_bias,
            &history_c,
            shape,
            spec.masks,
        );

        if inject_perturbation && idx == 0 {
            history_bias[0] += 1.0;
        }

        let b_qkv = device
            .buffer_from_bytes(&f32_bytes(&qkv_host))
            .map_err(|e| gpu_err(spec.tag, e))?;
        let b_ls = device
            .buffer_from_bytes(&f32_bytes(&logit_scale))
            .map_err(|e| gpu_err(spec.tag, e))?;
        let b_hb = device
            .buffer_from_bytes(&f32_bytes(&history_bias))
            .map_err(|e| gpu_err(spec.tag, e))?;
        let b_hc = device
            .buffer_from_bytes(&f32_bytes(&history_c))
            .map_err(|e| gpu_err(spec.tag, e))?;
        let b_out = device
            .buffer_from_bytes(&f32_bytes(&vec![
                777.0f32;
                num_lanes
                    * spec.block_len
                    * spec.vh
                    * spec.dv
            ]))
            .map_err(|e| gpu_err(spec.tag, e))?;

        let enc = device.encode().map_err(|e| gpu_err(spec.tag, e))?;
        let mut batched_state_bufs = Vec::new();
        let mut arena_state_buf = None;
        if spec.batched {
            for sv in &state_vecs {
                batched_state_bufs.push(
                    device
                        .buffer_from_bytes(&f32_bytes(sv))
                        .map_err(|e| gpu_err(spec.tag, e))?,
                );
            }
            let refs: Vec<&Buffer> = batched_state_bufs.iter().collect();
            let launch = BdGdnLocalMemoryLaunch {
                shape,
                lane_valid_masks: spec.masks,
                qkv: &b_qkv,
                state: None,
                logit_scale: &b_ls,
                history_bias: &b_hb,
                history_c: &b_hc,
                out: &b_out,
            };
            encode_bd_gdn_local_memory_batched(&enc, &refs, &launch)
                .map_err(|e| gpu_err(spec.tag, e))?;
        } else {
            let flat_state: Vec<f32> = state_vecs.iter().flat_map(|v| v.iter().copied()).collect();
            let st_buf = device
                .buffer_from_bytes(&f32_bytes(&flat_state))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let launch = BdGdnLocalMemoryLaunch {
                shape,
                lane_valid_masks: spec.masks,
                qkv: &b_qkv,
                state: Some(&st_buf),
                logit_scale: &b_ls,
                history_bias: &b_hb,
                history_c: &b_hc,
                out: &b_out,
            };
            encode_bd_gdn_local_memory(&enc, &launch).map_err(|e| gpu_err(spec.tag, e))?;
            arena_state_buf = Some(st_buf);
        }
        enc.finish().map_err(|e| gpu_err(spec.tag, e))?;

        let mut got = b_out.read_f32().map_err(|e| gpu_err(spec.tag, e))?;
        let val_total = spec.vh * spec.dv;
        for (lane, &mask) in spec.masks.iter().enumerate() {
            for t in 0..spec.block_len {
                if ((mask >> t) & 1) == 0 {
                    let base = (lane * spec.block_len + t) * val_total;
                    for (c, &val) in got[base..base + val_total].iter().enumerate() {
                        if val.to_bits() != 0 {
                            return Err(format!(
                                "bd_gdn_local_memory[{}]: invalid slot ({lane},{t},{c}) non-zero: {val}",
                                spec.tag
                            ));
                        }
                    }
                }
            }
        }

        let (a, r) = check_parity(
            &format!("bd_gdn_local_memory[{}]", spec.tag),
            &ref_out,
            &mut got,
            TOL_LOCAL_MEM_ABS,
            TOL_LOCAL_MEM_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);

        // Readback check: S_b recurrent state must remain 100% unmodified.
        if spec.batched {
            for (l, (buf, orig)) in batched_state_bufs.iter().zip(state_vecs.iter()).enumerate() {
                let after = buf.read_f32().map_err(|e| gpu_err(spec.tag, e))?;
                for (i, (&a_val, &o_val)) in after.iter().zip(orig.iter()).enumerate() {
                    if a_val.to_bits() != o_val.to_bits() {
                        return Err(format!(
                            "bd_gdn_local_memory_batched8[{}]: S_b mutated at lane {l} idx {i}",
                            spec.tag
                        ));
                    }
                }
            }
        } else if let Some(st_buf) = arena_state_buf {
            let after = st_buf.read_f32().map_err(|e| gpu_err(spec.tag, e))?;
            let orig: Vec<f32> = state_vecs.iter().flat_map(|v| v.iter().copied()).collect();
            for (i, (&a_val, &o_val)) in after.iter().zip(orig.iter()).enumerate() {
                if a_val.to_bits() != o_val.to_bits() {
                    return Err(format!(
                        "bd_gdn_local_memory[{}]: S_b mutated at idx {i}",
                        spec.tag
                    ));
                }
            }
        }
        count += 1;
    }

    Ok((count, worst_abs, worst_rel))
}

// ---------------------------------------------------------------------------
// Sub-Suite 3: moe_block_coreset_mask + nn_moe_grouped handoff
// ---------------------------------------------------------------------------

fn cpu_coreset_mask_oracle(
    in_logits: &[f32],
    valid_masks: &[u32],
    block_len: usize,
    num_experts: usize,
    top_k: usize,
    top_p: f32,
    eps: f32,
) -> (Vec<f32>, Vec<Vec<bool>>) {
    let mut out = in_logits.to_vec();
    let mut allowed_per_block = Vec::with_capacity(valid_masks.len());

    for (b, &raw_mask) in valid_masks.iter().enumerate() {
        let mask = if block_len >= 32 {
            raw_mask
        } else {
            raw_mask & ((1u32 << block_len) - 1)
        };
        if mask == 0 || top_p >= 1.0 {
            allowed_per_block.push(vec![true; num_experts]);
            continue;
        }
        let mut totals = vec![0.0f64; num_experts];
        let k_sel = top_k.min(num_experts);
        for t in 0..block_len {
            if ((mask >> t) & 1) == 0 {
                continue;
            }
            let row = &in_logits
                [(b * block_len + t) * num_experts..(b * block_len + t + 1) * num_experts];
            let max_z = row
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            let mut probs = vec![0.0f64; num_experts];
            if max_z.is_finite() {
                let mut sum_e = 0.0f64;
                for (e, &z) in row.iter().enumerate() {
                    if z.is_finite() {
                        let ev = (f64::from(z) - f64::from(max_z)).exp();
                        probs[e] = ev;
                        sum_e += ev;
                    }
                }
                if sum_e > 0.0 {
                    for p in &mut probs {
                        *p /= sum_e;
                    }
                }
            }
            let mut order: Vec<usize> = (0..num_experts).collect();
            order.sort_by(|&ea, &eb| row[eb].total_cmp(&row[ea]).then_with(|| ea.cmp(&eb)));
            for &eid in &order[..k_sel] {
                totals[eid] += probs[eid];
            }
        }
        let total_mass: f64 = totals.iter().sum();
        let denom = total_mass.max(f64::from(eps));
        let mass: Vec<f64> = totals.iter().map(|&v| v / denom).collect();
        let mut sorted_ids: Vec<usize> = (0..num_experts).collect();
        sorted_ids.sort_by(|&ea, &eb| mass[eb].total_cmp(&mass[ea]).then_with(|| ea.cmp(&eb)));

        let mut allowed = vec![false; num_experts];
        let mut cum = 0.0f64;
        for (rank, &eid) in sorted_ids.iter().enumerate() {
            if rank == 0 || (cum as f32) < top_p {
                allowed[eid] = true;
            }
            cum += mass[eid];
        }
        for t in 0..block_len {
            if ((mask >> t) & 1) != 0 {
                let base = (b * block_len + t) * num_experts;
                for (e, &allow) in allowed.iter().enumerate() {
                    if !allow {
                        out[base + e] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        allowed_per_block.push(allowed);
    }

    (out, allowed_per_block)
}

fn verify_moe_coreset_subsuite(
    device: &Device,
    inject_perturbation: bool,
) -> Result<(usize, f32, f32), String> {
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut count = 0usize;
    let mut handoff_count = 0usize;

    let mut check_case = |tag: &str,
                          logits_host: &[f32],
                          valid_masks: &[u32],
                          block_len: usize,
                          num_experts: usize,
                          top_k: usize,
                          top_p: f32,
                          in_place: bool,
                          use_extra_buf: bool,
                          perturb_top_p: bool|
     -> Result<Vec<f32>, String> {
        let (ref_out, _) = cpu_coreset_mask_oracle(
            logits_host,
            valid_masks,
            block_len,
            num_experts,
            top_k,
            top_p,
            DEFAULT_MOE_CORESET_EPS,
        );

        let b_in = device
            .buffer_from_bytes(&f32_bytes(logits_host))
            .map_err(|e| gpu_err(tag, e))?;
        let b_out = if in_place {
            b_in.clone()
        } else {
            device
                .buffer(std::mem::size_of_val(logits_host))
                .map_err(|e| gpu_err(tag, e))?
        };
        let b_extra = if use_extra_buf {
            Some(
                device
                    .buffer_from_bytes(&u32_bytes(valid_masks))
                    .map_err(|e| gpu_err(tag, e))?,
            )
        } else {
            None
        };

        let gpu_top_p = if perturb_top_p { 0.0 } else { top_p };
        let launch = MoeBlockCoresetLaunch {
            in_logits: &b_in,
            out_logits: &b_out,
            valid_masks,
            extra_valid_masks_buf: b_extra.as_ref(),
            block_len,
            num_experts,
            top_k,
            top_p: gpu_top_p,
            eps: DEFAULT_MOE_CORESET_EPS,
        };
        let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
        encode_moe_block_coreset_mask(&enc, &launch).map_err(|e| gpu_err(tag, e))?;
        enc.finish().map_err(|e| gpu_err(tag, e))?;

        let got = b_out.read_f32().map_err(|e| gpu_err(tag, e))?;
        for (i, (&exp, &g)) in ref_out.iter().zip(got.iter()).enumerate() {
            if exp.to_bits() != g.to_bits() {
                return Err(format!(
                    "moe_block_coreset_mask[{tag}]: bit mismatch at idx {i}: exp={exp} (0x{:08x}) got={g} (0x{:08x})",
                    exp.to_bits(),
                    g.to_bits()
                ));
            }
        }
        count += 1;
        Ok(got)
    };

    // (a) Clover exact geometry (E = 256, top_k = 8, block_len = 16, top_p = 0.90) + perturbation check.
    let logits_a = prng_f32(16 * 256, 0xC001_0001, 2.0);
    let _ = check_case(
        "clover_256_b16",
        &logits_a,
        &[0xFFFF],
        16,
        256,
        8,
        0.90,
        false,
        false,
        inject_perturbation,
    )?;

    // (b) E = 384 (512-thread sort path), in-place.
    let logits_b = prng_f32(16 * 384, 0xC001_0002, 1.8);
    let _ = check_case(
        "e384_512thread_inplace",
        &logits_b,
        &[0xFFFF],
        16,
        384,
        8,
        0.90,
        true,
        false,
        false,
    )?;

    // (c) Tail block valid_len = 6 with invalid rows 6..15 untouched.
    let mut logits_c = prng_f32(16 * 256, 0xC001_0003, 1.5);
    for t in 6..16 {
        logits_c[t * 256] = 42.0;
        logits_c[t * 256 + 1] = -3.5;
    }
    let _ = check_case(
        "tail6_invalid_rows_untouched",
        &logits_c,
        &[0x003F],
        16,
        256,
        8,
        0.90,
        false,
        false,
        false,
    )?;

    // (d) Exact equal-mass & zero-mass tie-breaking (stable lowest-expert-id ordering).
    let mut logits_d = vec![-50.0f32; 16 * 256];
    for t in 0..16 {
        let base = t * 256;
        // Two tied pairs plus dominant experts to test stability across equal/zero masses.
        logits_d[base + 10] = 2.0;
        logits_d[base + 20] = 2.0;
        logits_d[base + 5] = 1.0;
        logits_d[base + 15] = 1.0;
    }
    let _ = check_case(
        "stable_equal_and_zero_mass_ties",
        &logits_d,
        &[0xFFFF],
        16,
        256,
        8,
        0.75,
        false,
        false,
        false,
    )?;

    // (e) Rank-0 retention & |coreset| == 1 < top_k == 8 handoff into unchanged `moe_route_topk_f32`.
    {
        let mut logits_e = vec![-40.0f32; 16 * 256];
        logits_e[0] = 12.0; // expert 0 > 0.9999 mass on token 0
        logits_e[1] = 0.0;
        let masked = check_case(
            "rank0_single_expert_retention",
            &logits_e,
            &[0x0001],
            16,
            256,
            8,
            0.90,
            false,
            false,
            false,
        )?;
        // Confirm strictly 1 expert survives on row 0.
        let finite_cnt = masked[..256].iter().filter(|v| v.is_finite()).count();
        if finite_cnt != 1 || !masked[0].is_finite() {
            return Err(format!(
                "moe_block_coreset_mask[rank0]: expected |coreset|==1 at eid 0, got {finite_cnt}"
            ));
        }

        // Feed masked logits directly into unchanged `encode_moe_route_topk` (row 0, top_k = 8).
        let b_masked = device
            .buffer_from_bytes(&f32_bytes(&masked[..256]))
            .map_err(|e| gpu_err("coreset_handoff", e))?;
        let b_ids = device
            .buffer(size_of::<[u32; 8]>())
            .map_err(|e| gpu_err("coreset_handoff", e))?;
        let b_weights = device
            .buffer(size_of::<[f32; 8]>())
            .map_err(|e| gpu_err("coreset_handoff", e))?;
        let enc = device.encode().map_err(|e| gpu_err("coreset_handoff", e))?;
        encode_moe_route_topk(
            &enc,
            &b_masked,
            None,
            &b_ids,
            &b_weights,
            1,
            256,
            8,
            MoeScoringKind::Softmax,
            1.0,
            true,
        )
        .map_err(|e| gpu_err("coreset_handoff", e))?;
        enc.finish().map_err(|e| gpu_err("coreset_handoff", e))?;

        let ids = read_u32_vec(&b_ids, 8)?;
        let wts = b_weights
            .read_f32()
            .map_err(|e| gpu_err("coreset_handoff", e))?;
        if ids[0] != 0 || (wts[0] - 1.0).abs() > TOL_CORESET_WEIGHT_ABS {
            return Err(format!(
                "coreset->moe_route_topk handoff slot 0 mismatch: id={} w={}",
                ids[0], wts[0]
            ));
        }
        let slot0_abs = (wts[0] - 1.0).abs();
        worst_abs = worst_abs.max(slot0_abs);
        // Expected slot-0 weight is 1.0, so its relative error equals `slot0_abs / 1.0`;
        // all other sub-suite checks are bit-exact mask comparisons (`0.0` rel) or
        // zero-valued filler slots where relative error is undefined.
        worst_rel = worst_rel.max(slot0_abs);
        for (slot, &w) in wts.iter().enumerate().skip(1) {
            if !w.is_finite() || w.abs() > TOL_CORESET_WEIGHT_ABS {
                return Err(format!(
                    "coreset->moe_route_topk handoff filler slot {slot} expected 0.0, got {w}"
                ));
            }
            worst_abs = worst_abs.max(w.abs());
        }
        handoff_count += 1;
    }

    // (f) Multi-lane isolation (4 blocks inline + 10 blocks via extra_valid_masks_buf).
    let mut logits_f = vec![-30.0f32; 4 * 16 * 256];
    for t in 0..16 {
        logits_f[t * 256 + 3] = 15.0; // block 0 sharp on expert 3
        logits_f[(16 + t) * 256 + 200] = 15.0; // block 1 sharp on expert 200
        logits_f[(32 + t) * 256 + 77] = 15.0; // block 2 sharp on expert 77
        logits_f[(48 + t) * 256 + 11] = 15.0; // block 3 sharp on expert 11
    }
    let _ = check_case(
        "multilane_4blocks_isolated",
        &logits_f,
        &[0xFFFF, 0x00FF, 0x000F, 0x0001],
        16,
        256,
        8,
        0.90,
        false,
        false,
        false,
    )?;

    let logits_g = prng_f32(10 * 8 * 128, 0xC001_0007, 1.8);
    let _ = check_case(
        "multiblock_10_extra_mask_buf",
        &logits_g,
        &[0xFF; 10],
        8,
        128,
        4,
        0.85,
        false,
        true,
        false,
    )?;

    Ok((count + handoff_count, worst_abs, worst_rel))
}

// ---------------------------------------------------------------------------
// Sub-Suite 4: paged_tree_bidirectional_0xffff
// ---------------------------------------------------------------------------

fn dequant_kv_slot(
    pool_bytes: &[u8],
    layout: KvPoolLayout,
    phys_page: usize,
    tok_in_page: usize,
    kv_head: usize,
    is_v: bool,
) -> Vec<f64> {
    let slot_base = phys_page * layout.slot_bytes();
    let data_base = slot_base
        + if is_v {
            layout.v_offset(0) as usize
        } else {
            layout.k_offset(0) as usize
        };
    let head_idx = tok_in_page * layout.kv_heads + kv_head;
    match layout.format {
        KvFormat::Fp32 => {
            let off = data_base + head_idx * layout.head_dim * 4;
            (0..layout.head_dim)
                .map(|d| {
                    let p = off + d * 4;
                    f64::from(f32::from_le_bytes([
                        pool_bytes[p],
                        pool_bytes[p + 1],
                        pool_bytes[p + 2],
                        pool_bytes[p + 3],
                    ]))
                })
                .collect()
        }
        KvFormat::Bf16 => {
            let off = data_base + head_idx * layout.head_dim * 2;
            (0..layout.head_dim)
                .map(|d| {
                    let p = off + d * 2;
                    f64::from(bf16_to_f32(u16::from_le_bytes([
                        pool_bytes[p],
                        pool_bytes[p + 1],
                    ])))
                })
                .collect()
        }
        KvFormat::Int8 => {
            let sc_base = slot_base
                + if is_v {
                    layout.v_scale_offset(0) as usize
                } else {
                    layout.k_scale_offset(0) as usize
                }
                + head_idx * 4;
            let scale = f64::from(f32::from_le_bytes([
                pool_bytes[sc_base],
                pool_bytes[sc_base + 1],
                pool_bytes[sc_base + 2],
                pool_bytes[sc_base + 3],
            ]));
            let off = data_base + head_idx * layout.head_dim;
            (0..layout.head_dim)
                .map(|d| f64::from(pool_bytes[off + d] as i8) * scale)
                .collect()
        }
        KvFormat::HqK4V3 => unreachable!("bd_gdn_coreset suite covers Fp32/Bf16/Int8 only"),
    }
}

fn cpu_paged_tree_attention_f64(
    q: &[f32],
    pool_bytes: &[u8],
    page_table: &[u32],
    layout: KvPoolLayout,
    q_heads: usize,
    offset: usize,
    anc_masks: &[u32],
) -> Vec<f32> {
    let rows = anc_masks.len();
    let hd = layout.head_dim;
    let kv_heads = layout.kv_heads;
    let gqa = q_heads / kv_heads;
    let scale = (hd as f64).sqrt().recip();
    let mut out = vec![0.0f32; rows * q_heads * hd];

    for (qi, &mask) in anc_masks.iter().enumerate() {
        for h in 0..q_heads {
            let kvh = h / gqa;
            let q_off = (qi * q_heads + h) * hd;
            let mut scores = Vec::new();
            let mut positions = Vec::new();
            for pos in 0..(offset + rows) {
                if pos >= offset {
                    let rel = pos - offset;
                    if ((mask >> rel) & 1) == 0 {
                        continue;
                    }
                }
                let phys = page_table[pos / layout.page_size] as usize;
                let tip = pos % layout.page_size;
                let kv_k = dequant_kv_slot(pool_bytes, layout, phys, tip, kvh, false);
                let dot: f64 = (0..hd).map(|d| f64::from(q[q_off + d]) * kv_k[d]).sum();
                scores.push(dot * scale);
                positions.push(pos);
            }
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let mut acc = vec![0.0f64; hd];
            for (&w, &pos) in exps.iter().zip(positions.iter()) {
                let p = w / sum_e;
                let phys = page_table[pos / layout.page_size] as usize;
                let tip = pos % layout.page_size;
                let kv_v = dequant_kv_slot(pool_bytes, layout, phys, tip, kvh, true);
                for d in 0..hd {
                    acc[d] += p * kv_v[d];
                }
            }
            for d in 0..hd {
                out[q_off + d] = acc[d] as f32;
            }
        }
    }
    out
}

fn verify_paged_tree_bidirectional_subsuite(
    device: &Device,
    inject_perturbation: bool,
) -> Result<(usize, f32, f32), String> {
    let q_heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let rotary_dim = 64usize;
    let theta_base = 10_000_000.0f32;
    let page_size = 32usize;
    let prefix_offset = 37usize;
    let scale = (head_dim as f32).sqrt().recip();

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut count = 0usize;

    for (fmt_idx, &format) in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8]
        .iter()
        .enumerate()
    {
        let tol = match format {
            KvFormat::Fp32 => TOL_ATTN_FP32,
            KvFormat::Bf16 => TOL_ATTN_BF16,
            KvFormat::Int8 => TOL_ATTN_INT8,
            KvFormat::HqK4V3 => unreachable!(),
        };
        let layout = KvPoolLayout::new(format, 1, page_size, kv_heads, head_dim)
            .map_err(|e| gpu_err("layout", e))?;
        let pool_pages = 10usize;
        let b_pool = device
            .buffer(pool_pages * layout.slot_bytes())
            .map_err(|e| gpu_err("pool", e))?;

        // 3 non-contiguous physical pages [5, 2, 9] covering 37 + 16 = 53 tokens across page boundary.
        let page_table = [5u32, 2, 9];
        let b_pt = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(|e| gpu_err("pt", e))?;

        for &(width, mask_bits, tag) in &[
            (16usize, 0xFFFFu32, "full16_0xffff"),
            (11usize, 0x07FFu32, "tail11_0x07ff"),
        ] {
            let total_kv = prefix_offset + width;
            let k_prefix = prng_f32(
                prefix_offset * kv_heads * head_dim,
                0xD001 + fmt_idx as u64,
                0.45,
            );
            let v_all = prng_f32(total_kv * kv_heads * head_dim, 0xD002 + width as u64, 0.45);
            let q_raw = prng_f32(width * q_heads * head_dim, 0xD003 + width as u64, 0.45);
            let k_block = prng_f32(width * kv_heads * head_dim, 0xD004 + width as u64, 0.45);
            let depths: Vec<u32> = (0..width as u32).collect();

            let b_k_prefix = device
                .buffer_from_bytes(&f32_bytes(&k_prefix))
                .map_err(|e| gpu_err(tag, e))?;
            let b_v_all = device
                .buffer_from_bytes(&f32_bytes(&v_all))
                .map_err(|e| gpu_err(tag, e))?;
            let b_q_raw = device
                .buffer_from_bytes(&f32_bytes(&q_raw))
                .map_err(|e| gpu_err(tag, e))?;
            let b_q_rot = device
                .buffer(width * q_heads * head_dim * size_of::<f32>())
                .map_err(|e| gpu_err(tag, e))?;
            let b_k_block = device
                .buffer_from_bytes(&f32_bytes(&k_block))
                .map_err(|e| gpu_err(tag, e))?;

            let b_out_tree = device
                .buffer(width * q_heads * head_dim * size_of::<f32>())
                .map_err(|e| gpu_err(tag, e))?;
            let b_out_mr = device
                .buffer(width * q_heads * head_dim * size_of::<f32>())
                .map_err(|e| gpu_err(tag, e))?;
            let b_partial = device
                .buffer(8 * 1024 * 1024)
                .map_err(|e| gpu_err(tag, e))?;
            let b_meta = device.buffer(512 * 1024).map_err(|e| gpu_err(tag, e))?;

            let masks = vec![mask_bits; width];
            let mut gpu_masks = masks.clone();
            if inject_perturbation && fmt_idx == 0 && width == 16 {
                // Perturbation: force causal mask on row 0 instead of bidirectional 0xFFFF.
                gpu_masks[0] = 0x0001;
            }
            let shape = AttentionShape {
                tokens: width,
                qheads: q_heads,
                kv_heads,
                head_dim,
                offset: prefix_offset,
                capacity: page_table.len() * page_size,
                scale,
            };

            let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
            encode_rope_k_paged(
                &enc,
                layout,
                0,
                &b_k_prefix,
                0,
                &b_pool,
                &b_pt,
                prefix_offset,
                0,
                rotary_dim,
                0,
                theta_base,
            )
            .map_err(|e| gpu_err(tag, e))?;
            encode_cache_write_v_paged(&enc, layout, 0, &b_v_all, 0, &b_pool, &b_pt, total_kv, 0)
                .map_err(|e| gpu_err(tag, e))?;
            encode_rope_q_tree(
                &enc,
                &b_q_raw,
                0,
                &b_q_rot,
                0,
                q_heads,
                head_dim,
                width,
                rotary_dim,
                prefix_offset as u32,
                theta_base,
                &depths,
            )
            .map_err(|e| gpu_err(tag, e))?;
            encode_rope_k_paged_tree(
                &enc,
                layout,
                0,
                &b_k_block,
                0,
                &b_pool,
                &b_pt,
                width,
                prefix_offset,
                rotary_dim,
                prefix_offset,
                theta_base,
                &depths,
            )
            .map_err(|e| gpu_err(tag, e))?;
            encode_attention_paged_tree(
                &enc,
                layout,
                0,
                shape,
                &gpu_masks,
                &b_q_rot,
                &b_pool,
                &b_pt,
                &b_out_tree,
            )
            .map_err(|e| gpu_err(tag, e))?;
            encode_attention_multirow_paged_tree(
                &enc, layout, 0, shape, &gpu_masks, &b_q_rot, &b_pool, &b_pt, &b_partial, &b_meta,
                &b_out_mr,
            )
            .map_err(|e| gpu_err(tag, e))?;
            enc.finish().map_err(|e| gpu_err(tag, e))?;

            let pool_bytes = b_pool.read_bytes();
            let q_rot_host = b_q_rot.read_f32().map_err(|e| gpu_err(tag, e))?;
            let ref_out = cpu_paged_tree_attention_f64(
                &q_rot_host,
                &pool_bytes,
                &page_table,
                layout,
                q_heads,
                prefix_offset,
                &masks,
            );

            let mut got_tree = b_out_tree.read_f32().map_err(|e| gpu_err(tag, e))?;
            let (a1, r1) = check_parity(
                &format!("attention_paged_tree[{format:?}/{tag}]"),
                &ref_out,
                &mut got_tree,
                tol,
                tol,
                false,
            )?;
            let mut got_mr = b_out_mr.read_f32().map_err(|e| gpu_err(tag, e))?;
            let (a2, r2) = check_parity(
                &format!("attention_multirow_paged_tree[{format:?}/{tag}]"),
                &ref_out,
                &mut got_mr,
                tol,
                tol,
                false,
            )?;
            worst_abs = worst_abs.max(a1).max(a2);
            worst_rel = worst_rel.max(r1).max(r2);
            count += 2;
        }

        // Batched 3-lane bidirectional multirow (`attention_multirow_paged_batch_tree`).
        let lane_specs = [
            (16usize, 37usize, 0xFFFFu32, [5u32, 2, 9]),
            (11usize, 19usize, 0x07FFu32, [1u32, 7, 4]),
            (7usize, 8usize, 0x007Fu32, [8u32, 3, 0]),
        ];
        let num_lanes = lane_specs.len();
        let pt_stride = 3usize;
        let max_rows = 16usize;
        let total_rows: usize = lane_specs.iter().map(|l| l.0).sum();
        let b_pool_b = device
            .buffer(pool_pages * layout.slot_bytes())
            .map_err(|e| gpu_err("batch_pool", e))?;
        let mut pt_flat = Vec::with_capacity(num_lanes * pt_stride);
        for l in &lane_specs {
            pt_flat.extend_from_slice(&l.3);
        }
        let b_pts = device
            .buffer_from_bytes(&u32_bytes(&pt_flat))
            .map_err(|e| gpu_err("batch_pts", e))?;

        let q_all = prng_f32(
            total_rows * q_heads * head_dim,
            0xE100 + fmt_idx as u64,
            0.45,
        );
        let b_q_all = device
            .buffer_from_bytes(&f32_bytes(&q_all))
            .map_err(|e| gpu_err("batch_q", e))?;
        let b_out_all = device
            .buffer(total_rows * q_heads * head_dim * size_of::<f32>())
            .map_err(|e| gpu_err("batch_out", e))?;

        let batch_ds = if head_dim >= 256 { 2 } else { 1 };
        let batch_kernel = layout
            .format
            .attention_multirow_batch_tree_kernel(batch_ds)
            .ok_or_else(|| {
                format!(
                    "no attention_multirow_batch_tree kernel for format={} ds={batch_ds}",
                    layout.format
                )
            })?;
        let batch_max_threads = device
            .max_threads_per_threadgroup(batch_kernel)
            .ok_or_else(|| format!("missing PSO for {batch_kernel}"))?;
        let plan = multirow_attn_plan(
            AttentionShape {
                tokens: max_rows,
                qheads: q_heads,
                kv_heads,
                head_dim,
                offset: 37,
                capacity: 3 * page_size,
                scale,
            },
            batch_max_threads,
        )
        .map_err(|e| gpu_err("batch_plan", e))?;

        let mut lane_descs_words = Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);
        let mut row_off = 0usize;
        let mut part_off = 0usize;
        let mut meta_off = 0usize;
        let mut max_splits = 1usize;

        for (l_idx, &(l_rows, l_offset, l_mask, l_pt)) in lane_specs.iter().enumerate() {
            let total_kv_l = l_offset + l_rows;
            let k_l = prng_f32(
                total_kv_l * kv_heads * head_dim,
                0xE200 + (fmt_idx * 16 + l_idx) as u64,
                0.45,
            );
            let v_l = prng_f32(
                total_kv_l * kv_heads * head_dim,
                0xE300 + (fmt_idx * 16 + l_idx) as u64,
                0.45,
            );
            let bk = device
                .buffer_from_bytes(&f32_bytes(&k_l))
                .map_err(|e| gpu_err("batch_k", e))?;
            let bv = device
                .buffer_from_bytes(&f32_bytes(&v_l))
                .map_err(|e| gpu_err("batch_v", e))?;
            let bpt_l = device
                .buffer_from_bytes(&u32_bytes(&l_pt))
                .map_err(|e| gpu_err("batch_pt_l", e))?;
            let enc_w = device.encode().map_err(|e| gpu_err("batch_write", e))?;
            encode_rope_k_paged(
                &enc_w, layout, 0, &bk, 0, &b_pool_b, &bpt_l, total_kv_l, 0, rotary_dim, 0,
                theta_base,
            )
            .map_err(|e| gpu_err("batch_write_k", e))?;
            encode_cache_write_v_paged(&enc_w, layout, 0, &bv, 0, &b_pool_b, &bpt_l, total_kv_l, 0)
                .map_err(|e| gpu_err("batch_write_v", e))?;
            enc_w.finish().map_err(|e| gpu_err("batch_write_fin", e))?;

            let l_plan = multirow_attn_plan(
                AttentionShape {
                    tokens: l_rows,
                    qheads: q_heads,
                    kv_heads,
                    head_dim,
                    offset: l_offset,
                    capacity: 3 * page_size,
                    scale,
                },
                batch_max_threads,
            )
            .map_err(|e| gpu_err("lane_plan", e))?;
            max_splits = max_splits.max(l_plan.splits);

            let mut anc = [0u32; MULTIROW_MAX_Q_LEN];
            anc[..l_rows].fill(l_mask);
            PagedBatchLaneDesc {
                row_offset: row_off as u32,
                rows: l_rows as u32,
                token_base: l_offset as u32,
                rotary_angle: l_offset as u32,
                splits: l_plan.splits as u32,
                chunk: l_plan.chunk as u32,
                partial_offset: part_off as u32,
                meta_offset: meta_off as u32,
                depths: [0u32; MULTIROW_MAX_Q_LEN],
                ancestor_masks: anc,
            }
            .push_words(&mut lane_descs_words);

            row_off += l_rows;
            part_off += kv_heads * l_plan.splits * plan.rows_padded * head_dim;
            meta_off += kv_heads * l_plan.splits * plan.rows_padded * 2;
        }

        let lanes_bytes: Vec<u8> = lane_descs_words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let b_lanes = device
            .buffer_from_bytes(&lanes_bytes)
            .map_err(|e| gpu_err("batch_lanes", e))?;
        let b_partial_b = device
            .buffer((part_off.max(1)) * size_of::<f32>())
            .map_err(|e| gpu_err("batch_partial", e))?;
        let b_meta_b = device
            .buffer((meta_off.max(1)) * size_of::<f32>())
            .map_err(|e| gpu_err("batch_meta", e))?;

        let cfg = PagedBatchMultirowConfig {
            page_table_stride: pt_stride,
            num_lanes,
            max_splits,
            any_multi_split: max_splits > 1,
            plan,
            scale,
        };
        let enc_b = device.encode().map_err(|e| gpu_err("batch_enc", e))?;
        encode_attention_multirow_paged_batch_tree(
            &enc_b,
            layout,
            0,
            cfg,
            &b_q_all,
            &b_pool_b,
            &b_pts,
            &b_partial_b,
            &b_meta_b,
            &b_out_all,
            &b_lanes,
        )
        .map_err(|e| gpu_err("batch_attn", e))?;
        enc_b.finish().map_err(|e| gpu_err("batch_fin", e))?;

        let pool_bytes_b = b_pool_b.read_bytes();
        let got_all = b_out_all.read_f32().map_err(|e| gpu_err("batch_read", e))?;
        let mut r_off = 0usize;
        for (l_idx, &(l_rows, l_offset, l_mask, l_pt)) in lane_specs.iter().enumerate() {
            let elem_off = r_off * q_heads * head_dim;
            let elem_cnt = l_rows * q_heads * head_dim;
            let ref_l = cpu_paged_tree_attention_f64(
                &q_all[elem_off..elem_off + elem_cnt],
                &pool_bytes_b,
                &l_pt,
                layout,
                q_heads,
                l_offset,
                &vec![l_mask; l_rows],
            );
            let mut got_l = got_all[elem_off..elem_off + elem_cnt].to_vec();
            let (a, r) = check_parity(
                &format!("attention_multirow_paged_batch_tree[{format:?}/lane{l_idx}]"),
                &ref_l,
                &mut got_l,
                tol,
                tol,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            r_off += l_rows;
        }
        count += 1;
    }

    Ok((count, worst_abs, worst_rel))
}

// ---------------------------------------------------------------------------
// Sub-Suite 5: response_penalties_and_verify_entropy
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_apply_response_penalty(
    raw: f32,
    v: u32,
    row: usize,
    count: u32,
    freq: f32,
    pres: f32,
    rep: f32,
    stop_ids: &[u32],
    row_stop_bias: &[f32],
    think_end_id: Option<u32>,
    row_think_bias: &[f32],
    banned_id: Option<u32>,
) -> f32 {
    if banned_id == Some(v) {
        return f32::NEG_INFINITY;
    }
    if !raw.is_finite() {
        return if raw.is_nan() { f32::NEG_INFINITY } else { raw };
    }
    let mut val = raw;
    if count > 0 {
        if freq != 0.0 {
            val -= (count as f32) * freq;
        }
        if pres != 0.0 {
            val -= pres;
        }
        if rep != 1.0 {
            val = if val < 0.0 { val * rep } else { val / rep };
        }
    }
    let sb = row_stop_bias[row];
    if sb != 0.0 && stop_ids.contains(&v) {
        val += sb;
    }
    if think_end_id == Some(v) {
        val += row_think_bias[row];
    }
    val
}

fn find_boundary_q(m_tail: usize) -> f64 {
    // Solve q == 0.6 * exp(-H(q, m_tail)) by bisection on [0.05, 1/(m_tail+1)-1e-4].
    let mut lo = 0.05f64;
    let mut hi = 1.0 / ((m_tail as f64) + 1.0) - 1.0e-4;
    let mf = m_tail as f64;
    let eval_diff = |q: f64| -> f64 {
        let p_tail = (1.0 - q) / mf;
        let h = -(q * q.ln() + (1.0 - q) * p_tail.ln());
        q - 0.6 * (-h).exp()
    };
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if eval_diff(mid) >= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

fn verify_response_penalties_and_entropy_subsuite(
    device: &Device,
    inject_perturbation: bool,
) -> Result<(usize, f32, f32), String> {
    const VOCAB: usize = 248_320;
    const BANNED_MASK_ID: u32 = 248_075;
    const THINK_END_ID: u32 = 248_069;
    const STOP_IDS: &[u32] = &[248_044, 248_046];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut count = 0usize;

    // 5(a)-(d): 16 rows (`draft_len = 15`) on full Clover `vocab_size = 248_320`.
    let rows = 16usize;
    let draft_len = 15usize;
    let mut logits_host = vec![-200.0f32; rows * VOCAB];
    let mut counts_host = vec![0u32; VOCAB];
    let mut row_stop_bias = vec![0.0f32; rows];
    let mut row_think_bias = vec![0.0f32; rows];

    let freq = 0.2f32;
    let pres = 0.9f32;
    let rep = 1.5f32;

    // Row 0: T=0 penalty order sign-flip test + entropy pass boundary test!
    // Token A (100): raw = 0.40, count = 1 -> true order (freq->pres->rep): (0.40 - 0.2 - 0.9) * 1.5 = -1.05;
    // buggy order (rep->pres->freq): 0.40 / 1.5 - 1.10 = -0.8333.
    // Token C (102): raw = -0.95, count = 0 -> flips argmax between true (-0.95 > -1.05 => C) and buggy (-0.8333 > -0.95 => A)!
    // Also place BANNED_MASK_ID at +100.0 to prove -INF masking prevents selection!
    counts_host[100] = 1;
    logits_host[100] = 0.40;
    logits_host[102] = -0.95;
    logits_host[BANNED_MASK_ID as usize] = 100.0;

    // Row layout for verify-entropy & response-penalty checks:
    // - Row 0: 4-mass entropy pass boundary (`p_cand > thresh`, argmax = 200 != cand 203)
    //   plus BANNED_MASK_ID = +100.0 masked to -INF.
    // - Row 1: 4-mass entropy fail boundary (`p_cand < thresh`, argmax = 200 != cand 203).
    // - Row 2: pure penalty-order sign-flip test (tokens 100/102: argmax = 102 under true
    //   freq->pres->rep order, 100 under wrong rep->pres->freq order).
    // - Row 3: stop_bias (+5.0) and think_end_bias (+8.0) ramp checks.
    let q_star = find_boundary_q(3);
    let q_pass = q_star + 2.0e-3;
    let q_fail = q_star - 2.0e-3;
    let set_4mass = |row_slice: &mut [f32], q_cand: f64| {
        let p_top = (1.0 - q_cand) / 3.0;
        let l_cand = (q_cand / p_top).ln() as f32;
        row_slice[200] = 0.0;
        row_slice[201] = 0.0;
        row_slice[202] = 0.0;
        row_slice[203] = l_cand;
        row_slice[BANNED_MASK_ID as usize] = 100.0; // must be forced to -INF!
    };

    // Row 0: pass entropy (`p_cand > thresh`, argmax = 200 != cand 203)
    set_4mass(&mut logits_host[0..VOCAB], q_pass);
    // Row 1: fail entropy (`p_cand < thresh`, argmax = 200 != cand 203)
    set_4mass(&mut logits_host[VOCAB..2 * VOCAB], q_fail);
    // Row 2: pure order-flip test (argmax = 102 under freq->pres->rep, 100 under rep->pres->freq)
    logits_host[2 * VOCAB + 100] = 0.40;
    logits_host[2 * VOCAB + 102] = -0.95;
    logits_host[2 * VOCAB + BANNED_MASK_ID as usize] = 100.0;
    // Row 3: stop_bias & think_end_bias test
    row_stop_bias[3] = 5.0;
    row_think_bias[3] = 8.0;
    logits_host[3 * VOCAB + STOP_IDS[0] as usize] = 1.0; // -> 6.0
    logits_host[3 * VOCAB + THINK_END_ID as usize] = 0.5; // -> 8.5 (wins!)
                                                          // Remaining rows 4..16: deterministic sparse spikes with non-zero counts & biases.
    for r in 4..rows {
        let tok = 500 + r * 37;
        logits_host[r * VOCAB + tok] = 3.0;
        logits_host[r * VOCAB + tok + 1] = 1.5;
        counts_host[tok + 1] = (r as u32) % 3;
        row_stop_bias[r] = (r as f32) * 0.1;
    }

    let draft_tokens: Vec<u32> = (0..draft_len)
        .map(|r| match r {
            0 => 203, // passes entropy, fails exact
            1 => 203, // fails entropy -> stops prefix here (accepted_count = 1!)
            2 => 102,
            3 => THINK_END_ID,
            _ => (500 + r * 37) as u32,
        })
        .collect();

    let b_logits = device
        .buffer_from_bytes(&f32_bytes(&logits_host))
        .map_err(|e| gpu_err("verify_entropy", e))?;
    let b_counts = device
        .buffer_from_bytes(&u32_bytes(&counts_host))
        .map_err(|e| gpu_err("verify_entropy", e))?;
    let b_partial = device
        .buffer(verify_entropy_partial_scratch_bytes(rows, VOCAB))
        .map_err(|e| gpu_err("verify_entropy", e))?;
    let b_best = device
        .buffer(rows * size_of::<u32>())
        .map_err(|e| gpu_err("verify_entropy", e))?;
    let b_summary = device
        .buffer(4 * size_of::<u32>())
        .map_err(|e| gpu_err("verify_entropy", e))?;
    let b_row_stats = device
        .buffer(rows * size_of::<[f32; 4]>())
        .map_err(|e| gpu_err("verify_entropy", e))?;

    let penalty_cfg = ResponsePenaltyConfig {
        vocab_size: VOCAB,
        rows,
        frequency_penalty: freq,
        presence_penalty: pres,
        repetition_penalty: rep,
        stop_token_ids: STOP_IDS,
        row_stop_bias: &row_stop_bias,
        think_end_token_id: Some(THINK_END_ID),
        row_think_bias: &row_think_bias,
        banned_token_id: Some(BANNED_MASK_ID),
    };

    // CPU FP64 oracle for all 16 rows.
    let mut exp_best = vec![0u32; rows];
    let mut exp_stats = vec![0.0f32; rows * 4];
    for r in 0..rows {
        let mut pen = vec![0.0f32; VOCAB];
        let mut max_v = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for v in 0..VOCAB {
            let p_val = cpu_apply_response_penalty(
                logits_host[r * VOCAB + v],
                v as u32,
                r,
                counts_host[v],
                freq,
                pres,
                rep,
                STOP_IDS,
                &row_stop_bias,
                Some(THINK_END_ID),
                &row_think_bias,
                Some(BANNED_MASK_ID),
            );
            pen[v] = p_val;
            if p_val.is_finite() && (!max_v.is_finite() || p_val > max_v) {
                max_v = p_val;
                best_id = v as u32;
            }
        }
        exp_best[r] = best_id;
        let mut z = 0.0f64;
        let mut m_mom = 0.0f64;
        for &val in &pen {
            if val.is_finite() {
                let d = f64::from(val) - f64::from(max_v);
                let w = d.exp();
                z += w;
                m_mom += d * w;
            }
        }
        let h = (z.ln() - m_mom / z).max(0.0);
        let thresh = f64::from(DEFAULT_VERIFY_ENTROPY_RATIO)
            .min(f64::from(DEFAULT_VERIFY_ENTROPY_DELTA) * (-h).exp());
        let p_cand = if r < draft_len {
            let cand = draft_tokens[r] as usize;
            let xv = pen[cand];
            if xv.is_finite() {
                (f64::from(xv) - f64::from(max_v)).exp() / z
            } else {
                0.0
            }
        } else {
            0.0
        };
        exp_stats[r * 4] = p_cand as f32;
        exp_stats[r * 4 + 1] = h as f32;
        exp_stats[r * 4 + 2] = thresh as f32;
        exp_stats[r * 4 + 3] = max_v;
    }
    assert_eq!(exp_best[2], 102, "order test row 2 must pick C (102)");
    assert_eq!(exp_best[3], THINK_END_ID, "row 3 must pick think_end");

    // 1. Run Entropy mode.
    let gpu_freq = if inject_perturbation { 0.0 } else { freq };
    let enc = device.encode().map_err(|e| gpu_err("verify_entropy", e))?;
    encode_sample_verify_entropy(
        &enc,
        &VerifyEntropyLaunch {
            config: ResponsePenaltyConfig {
                frequency_penalty: gpu_freq,
                ..penalty_cfg
            },
            mode: VerifyAcceptMode::Entropy,
            entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
            entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
            draft_tokens: &draft_tokens,
            logits: &b_logits,
            counts: Some(&b_counts),
            partial_scratch: &b_partial,
            best_tokens_out: &b_best,
            summary_out: &b_summary,
            row_stats_out: &b_row_stats,
        },
    )
    .map_err(|e| gpu_err("verify_entropy", e))?;
    enc.finish().map_err(|e| gpu_err("verify_entropy", e))?;

    let got_best = read_u32_vec(&b_best, rows)?;
    let got_summary = read_u32_vec(&b_summary, 4)?;
    let mut got_stats = read_f32_vec(&b_row_stats, rows * 4)?;
    if got_best != exp_best {
        return Err(format!(
            "sample_verify_entropy[entropy]: best_tokens mismatch:\n  exp={exp_best:?}\n  got={got_best:?}"
        ));
    }
    if got_summary[0] != 1 || got_summary[1] != exp_best[1] {
        return Err(format!(
            "sample_verify_entropy[entropy]: expected accepted_count=1 next_token={}, got summary={got_summary:?}",
            exp_best[1]
        ));
    }
    let (a, r) = check_parity(
        "sample_verify_entropy[row_stats]",
        &exp_stats,
        &mut got_stats,
        TOL_VERIFY_STAT_ABS,
        TOL_VERIFY_STAT_ABS,
        false,
    )?;
    worst_abs = worst_abs.max(a);
    worst_rel = worst_rel.max(r);
    count += 1;

    // 2. Run Exact mode (same logits: row 0 has p_cand >= thresh yet cand 203 != best 200 -> MUST reject!).
    let enc_ex = device.encode().map_err(|e| gpu_err("verify_exact", e))?;
    encode_sample_verify_entropy(
        &enc_ex,
        &VerifyEntropyLaunch {
            config: penalty_cfg,
            mode: VerifyAcceptMode::Exact,
            entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
            entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
            draft_tokens: &draft_tokens,
            logits: &b_logits,
            counts: Some(&b_counts),
            partial_scratch: &b_partial,
            best_tokens_out: &b_best,
            summary_out: &b_summary,
            row_stats_out: &b_row_stats,
        },
    )
    .map_err(|e| gpu_err("verify_exact", e))?;
    enc_ex.finish().map_err(|e| gpu_err("verify_exact", e))?;

    let exact_summary = read_u32_vec(&b_summary, 4)?;
    if exact_summary[0] != 0 || exact_summary[1] != exp_best[0] {
        return Err(format!(
            "sample_verify_entropy[exact]: expected accepted_count=0 next_token={}, got summary={exact_summary:?}",
            exp_best[0]
        ));
    }
    count += 1;

    // 3. `LowConfidence` 32-row (`rows = 32`) `sample_response_penalties_f32` parity (out-of-place & in-place).
    let rows_32 = 32usize;
    let mut logits_32 = prng_f32(rows_32 * VOCAB, 0xF001_0032, 2.0);
    logits_32[100] = 0.40; // sign-flip test token inside row 0
    let mut stop_b32 = vec![0.0f32; rows_32];
    let mut think_b32 = vec![0.0f32; rows_32];
    for r in 0..rows_32 {
        stop_b32[r] = (r as f32) * 0.25;
        think_b32[r] = if r % 2 == 0 { 1.25 } else { 0.0 };
    }
    let mut ref_32 = vec![0.0f32; rows_32 * VOCAB];
    for r in 0..rows_32 {
        for v in 0..VOCAB {
            ref_32[r * VOCAB + v] = cpu_apply_response_penalty(
                logits_32[r * VOCAB + v],
                v as u32,
                r,
                counts_host[v],
                freq,
                pres,
                rep,
                STOP_IDS,
                &stop_b32,
                Some(THINK_END_ID),
                &think_b32,
                Some(BANNED_MASK_ID),
            );
        }
    }

    let b_in32 = device
        .buffer_from_bytes(&f32_bytes(&logits_32))
        .map_err(|e| gpu_err("resp_penalties_32", e))?;
    let b_out32 = device
        .buffer(rows_32 * VOCAB * size_of::<f32>())
        .map_err(|e| gpu_err("resp_penalties_32", e))?;
    let cfg32 = ResponsePenaltyConfig {
        vocab_size: VOCAB,
        rows: rows_32,
        frequency_penalty: freq,
        presence_penalty: pres,
        repetition_penalty: rep,
        stop_token_ids: STOP_IDS,
        row_stop_bias: &stop_b32,
        think_end_token_id: Some(THINK_END_ID),
        row_think_bias: &think_b32,
        banned_token_id: Some(BANNED_MASK_ID),
    };
    let enc32 = device
        .encode()
        .map_err(|e| gpu_err("resp_penalties_32", e))?;
    encode_sample_response_penalties(
        &enc32,
        &ResponsePenaltyLaunch {
            config: cfg32,
            in_logits: &b_in32,
            counts: Some(&b_counts),
            out_logits: &b_out32,
        },
    )
    .map_err(|e| gpu_err("resp_penalties_32", e))?;
    // Also test in-place aliasing on `b_in32`.
    encode_sample_response_penalties(
        &enc32,
        &ResponsePenaltyLaunch {
            config: cfg32,
            in_logits: &b_in32,
            counts: Some(&b_counts),
            out_logits: &b_in32,
        },
    )
    .map_err(|e| gpu_err("resp_penalties_32_inplace", e))?;
    enc32
        .finish()
        .map_err(|e| gpu_err("resp_penalties_32", e))?;

    let got_oop = b_out32
        .read_f32()
        .map_err(|e| gpu_err("resp_penalties_32", e))?;
    let got_inp = b_in32
        .read_f32()
        .map_err(|e| gpu_err("resp_penalties_32_inplace", e))?;
    for (label, got_vec) in [("out_of_place", &got_oop), ("in_place", &got_inp)] {
        let mut max_p_err = 0.0f32;
        for (idx, (&exp, &got)) in ref_32.iter().zip(got_vec.iter()).enumerate() {
            if exp.to_bits() != got.to_bits() {
                if !exp.is_finite() || !got.is_finite() {
                    return Err(format!(
                        "sample_response_penalties_f32[{label}] non-finite mismatch at {idx}: exp={exp} got={got}"
                    ));
                }
                let diff = (exp - got).abs();
                max_p_err = max_p_err.max(diff);
                if diff > TOL_PENALTY_ABS {
                    return Err(format!(
                        "sample_response_penalties_f32[{label}] mismatch at {idx}: exp={exp} got={got} diff={diff}"
                    ));
                }
            }
        }
        worst_abs = worst_abs.max(max_p_err);
        count += 1;
    }

    Ok((count, worst_abs, worst_rel))
}

// ---------------------------------------------------------------------------
// Unified suite entry point
// ---------------------------------------------------------------------------

pub(super) fn verify_bd_gdn_coreset_and_verify(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    let device = open_bd_gdn_coreset_device()?;

    if inject_perturbation {
        let mut first_err: Option<String> = None;
        let checks = [
            (
                "bd_gdn_conv1d_silu",
                verify_bd_gdn_conv1d_silu_subsuite(&device, true),
            ),
            (
                "bd_gdn_local_memory",
                verify_bd_gdn_local_memory_subsuite(&device, true),
            ),
            ("moe_coreset", verify_moe_coreset_subsuite(&device, true)),
            (
                "paged_tree_bidirectional",
                verify_paged_tree_bidirectional_subsuite(&device, true),
            ),
            (
                "response_penalties_and_entropy",
                verify_response_penalties_and_entropy_subsuite(&device, true),
            ),
        ];
        let mut missed = Vec::new();
        for (name, res) in checks {
            match res {
                Err(msg) => {
                    if first_err.is_none() {
                        first_err = Some(format!("{name}: {msg}"));
                    }
                }
                Ok(_) => missed.push(name),
            }
        }
        // Under `--negative-control`, `genie-verify` (see `hack/verify.sh` and
        // `tests/test_tool_entries.rs`) asserts that every checked suite returns `Err`
        // (process exit 1, `passed: false`). Returning `Ok(SuiteOutcome::Passed)` when
        // any sub-suite fails to reject makes `--negative-control` exit 0 and fail the gate.
        if !missed.is_empty() {
            eprintln!(
                "bd_gdn_coreset_verify negative control NOT rejected by: {}",
                missed.join(", ")
            );
            return Ok(SuiteOutcome::Passed {
                cases: 0,
                max_abs: 0.0,
                max_rel: 0.0,
                tol_abs: TOL_ATTN_INT8,
                tol_rel: TOL_ATTN_INT8,
            });
        }
        return Err(first_err.unwrap_or_else(|| "negative control rejected".to_owned()));
    }

    let (c1, a1, r1) = verify_bd_gdn_conv1d_silu_subsuite(&device, false)?;
    let (c2, a2, r2) = verify_bd_gdn_local_memory_subsuite(&device, false)?;
    let (c3, a3, r3) = verify_moe_coreset_subsuite(&device, false)?;
    let (c4, a4, r4) = verify_paged_tree_bidirectional_subsuite(&device, false)?;
    let (c5, a5, r5) = verify_response_penalties_and_entropy_subsuite(&device, false)?;

    Ok(SuiteOutcome::Passed {
        cases: c1 + c2 + c3 + c4 + c5,
        max_abs: a1.max(a2).max(a3).max(a4).max(a5),
        max_rel: r1.max(r2).max(r3).max(r4).max(r5),
        tol_abs: TOL_ATTN_INT8,
        tol_rel: TOL_ATTN_INT8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bd_gdn_coreset_and_verify_all_subsuites_pass_clean_and_reject_perturbations() {
        let device = open_bd_gdn_coreset_device().expect("open GPU device");

        assert!(verify_bd_gdn_conv1d_silu_subsuite(&device, false).is_ok());
        assert!(
            verify_bd_gdn_conv1d_silu_subsuite(&device, true).is_err(),
            "conv1d negative control must reject right-tap perturbation"
        );

        assert!(verify_bd_gdn_local_memory_subsuite(&device, false).is_ok());
        assert!(
            verify_bd_gdn_local_memory_subsuite(&device, true).is_err(),
            "local_memory negative control must reject history_bias perturbation"
        );

        assert!(verify_moe_coreset_subsuite(&device, false).is_ok());
        assert!(
            verify_moe_coreset_subsuite(&device, true).is_err(),
            "moe_block_coreset negative control must reject top_p perturbation"
        );

        assert!(verify_paged_tree_bidirectional_subsuite(&device, false).is_ok());
        assert!(
            verify_paged_tree_bidirectional_subsuite(&device, true).is_err(),
            "paged_tree_bidirectional_0xffff negative control must reject causal mask"
        );

        assert!(verify_response_penalties_and_entropy_subsuite(&device, false).is_ok());
        assert!(
            verify_response_penalties_and_entropy_subsuite(&device, true).is_err(),
            "response_penalties_and_verify_entropy negative control must reject penalty order change"
        );
    }
}
