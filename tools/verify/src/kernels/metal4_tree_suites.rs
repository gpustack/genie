//! Shipped Metal kernel verification suites for Metal 4 repacked MXU linear
//! (`W4A8_MXU` / `W4A16_MXU`), long-KV INT8 split-tree attention & `HalfTree`
//! WY-GDN, small-M `Q6G64` `r8` + zero-alloca `AttnRes`, `REL_T16` Split-KV
//! RelPos attention, GPU speculative tree selection (`draft_select_tree_gpu`), and
//! `Bf16` KV `HD = 256` causal prefill attention over a pre-quantized `INT8` `K`
//! workspace (unsplit and Split-KV).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use metal::dflash::{
    encode_capture_gather_indirect, encode_draft_ahead_prepare, encode_draft_attention_bf16,
    encode_draft_attention_bf16_indirect, encode_draft_context_kv_ring_ahead,
    encode_draft_context_kv_ring_bf16, DraftAheadLaneConfig, DraftAheadLaneMeta,
    DraftAheadPrepareParams, DraftAttentionShape, CAPTURE_GATHER_INDIRECT_KERNEL,
    CONTEXT_KV_KERNEL, CONTEXT_KV_RING_AHEAD_KERNEL, DRAFT_AHEAD_LANE_META_BYTES,
    DRAFT_AHEAD_MAX_WIDTH, DRAFT_AHEAD_PREPARE_KERNEL, DRAFT_ATTENTION_KERNEL,
};
use metal::kv_pool::{
    encode_cache_write_v_paged, encode_rope_k_paged, KvFormat, KvPoolLayout, PAGED_KV_KERNELS,
};
use metal::nn::draft_select_tree::{
    encode_draft_select_tree, required_draft_select_tree_kernels, DraftSelectSoftcapMode,
    DraftSelectTreeLaneDesc, DraftSelectTreeShape, DraftSelectTreeWorkspace,
    DRAFT_SELECT_LOOKUP_AGREEMENTS, DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS, DRAFT_SELECT_MAX_WIDTH,
};
use metal::nn::loop_ops::{
    required_loop_ops_kernels, RelPosAttnSplitScratch, RelPosBiasLaunch,
    RelPosPagedAttentionLaunch, RelPosPagedLaneSlice,
};
use metal::nn::moe::{
    encode_attn_res_mix_bf16_blocks_with_scratch, encode_q6_matmul_tensor_f16_fast,
    encode_q6_matmul_tensor_split5_f16_fast, EXTRA_SMALL_M_KERNELS,
};
use metal::nn::quant_tensor::{
    encode_attention_prefill_tensor_paged_split, encode_attention_prefill_tensor_paged_split_tree,
    encode_attention_prefill_tensor_paged_split_tree_int8,
    encode_attention_prefill_tensor_paged_with_scratch, encode_f32_to_f16_g64,
    encode_q4_matmul_w4a16_mxu, encode_q4_matmul_w4a8_mxu,
    encode_swiglu_concat_bf16_gated_to_f16_g64, repack_q4_slices_to_mxu, tensor_split_attn_plan,
    uses_attention_prefill_tensor_paged_split, uses_attention_prefill_tensor_paged_split_prequant,
    MxuEpilogue, MxuGroupSize, MxuSchedule, GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL,
    QUANT_TENSOR_KERNELS,
};
use metal::nn::relpos_attention_split::{
    encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt,
    encode_relpos_paged_int8_tensor_gqa_split_t16_opt, RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS,
};
use metal::nn::relpos_prefill::encode_relpos_paged_attention_tensor_gqa_split_t16_opt;
use metal::nn::{
    encode_f32_to_f16, encode_f32_to_i8_g64, encode_gdn_step_tree_deferred, q4_tensor_padded_rows,
    w4a8_codes_bytes, w4a8_scales_bytes, AttentionShape, Buffer, GdnTreeDeferredShape,
    TensorMatmulShape, F32_TO_F16_KERNEL, F32_TO_I8_G64_KERNEL, GDN_STEP_TREE_DEFERRED_KERNEL,
    GDN_STEP_TREE_DEFERRED_W16_KERNEL, Q4_TENSOR_W4A8_KERNEL, Q4_TENSOR_W4A8_M32_KERNEL,
    Q4_TENSOR_W4A8_M64_KERNEL,
};

use super::{
    bf16_bits, check_parity, f32_bytes, open_device, prng_f32, u16_bytes, u32_bytes, CpuQ4Weight,
    SuiteOutcome,
};

fn gpu_err(err: impl std::fmt::Display) -> String {
    err.to_string()
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn read_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn prng_u32(count: usize, seed: u64) -> Vec<u32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. mxu_w4a8_w4a16: Apple10 Metal 4 repacked W4A8_MXU & exact-FP16 W4A16_MXU
// ---------------------------------------------------------------------------

pub(super) fn verify_mxu_w4a8_w4a16(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS_W4A16: f32 = 8.0e-2;
    const TOL_REL_W4A16: f32 = 2.0e-2;
    const TOL_ABS_W4A8: f32 = 2.5e-1;
    const TOL_REL_W4A8: f32 = 5.0e-2;

    let mut kernels: Vec<&str> = QUANT_TENSOR_KERNELS.to_vec();
    kernels.extend_from_slice(&[
        F32_TO_I8_G64_KERNEL,
        Q4_TENSOR_W4A8_KERNEL,
        Q4_TENSOR_W4A8_M32_KERNEL,
        Q4_TENSOR_W4A8_M64_KERNEL,
    ]);
    let device = open_device(&kernels)?;
    if !device.supports_w4a8_mxu() {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS_W4A8,
            tol_rel: TOL_REL_W4A8,
        });
    }

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;
    let mut inject = inject_perturbation;

    for &(out_features, in_features, seed) in &[(256usize, 512usize, 0xA101u64), (320, 384, 0xA102)]
    {
        let weight = CpuQ4Weight::generate(out_features, in_features, seed);
        let (b_packed, b_scales, b_biases) = weight.upload(&device).map_err(gpu_err)?;
        let mxu_w = repack_q4_slices_to_mxu(
            &device,
            in_features,
            MxuGroupSize::G64,
            &[(out_features, &b_packed, &b_scales, &b_biases)],
        )
        .map_err(gpu_err)?;

        for &rows in &[4usize, 8, 13, 16, 32, 48, 128, 133] {
            let x = prng_f32(rows * in_features, seed ^ (rows as u64 * 0x101), 0.75);
            let ref_f32: Vec<f32> = weight
                .cpu_matmul_f64(&x, rows)
                .into_iter()
                .map(|v| v as f32)
                .collect();

            let b_x = device.buffer_from_bytes(&f32_bytes(&x)).map_err(gpu_err)?;
            let b_half = device.buffer(rows * in_features * 2).map_err(gpu_err)?;
            let b_codes = device
                .buffer(w4a8_codes_bytes(rows, in_features))
                .map_err(gpu_err)?;
            let b_xscales_f16 = device
                .buffer(w4a8_scales_bytes(rows, in_features))
                .map_err(gpu_err)?;
            let b_xscales_i8 = device
                .buffer(w4a8_scales_bytes(rows, in_features))
                .map_err(gpu_err)?;
            let b_out_a16 = device.buffer(rows * out_features * 4).map_err(gpu_err)?;
            let b_out_a16_bf16 = device.buffer(rows * out_features * 2).map_err(gpu_err)?;
            let b_out_a8 = device.buffer(rows * out_features * 4).map_err(gpu_err)?;

            let enc = device.encode().map_err(gpu_err)?;
            encode_f32_to_f16_g64(&enc, rows, in_features, &b_x, &b_half, &b_xscales_f16)
                .map_err(gpu_err)?;
            encode_q4_matmul_w4a16_mxu(
                &enc,
                rows,
                in_features,
                &b_half,
                &b_xscales_f16,
                &mxu_w,
                &b_out_a16,
                0,
                None,
                MxuEpilogue::F32,
            )
            .map_err(gpu_err)?;
            encode_q4_matmul_w4a16_mxu(
                &enc,
                rows,
                in_features,
                &b_half,
                &b_xscales_f16,
                &mxu_w,
                &b_out_a16_bf16,
                0,
                None,
                MxuEpilogue::Bf16,
            )
            .map_err(gpu_err)?;
            encode_f32_to_i8_g64(&enc, rows, in_features, &b_x, &b_codes, &b_xscales_i8)
                .map_err(gpu_err)?;
            encode_q4_matmul_w4a8_mxu(
                &enc,
                rows,
                in_features,
                &b_codes,
                &b_xscales_i8,
                &mxu_w,
                &b_out_a8,
                0,
                None,
                MxuEpilogue::F32,
                MxuSchedule::Auto,
            )
            .map_err(gpu_err)?;
            enc.finish().map_err(gpu_err)?;

            let mut got_a16 = b_out_a16.read_f32().map_err(gpu_err)?;
            let (a, r) = check_parity(
                &format!("w4a16_mxu_f32(rows={rows},out={out_features},in={in_features})"),
                &ref_f32,
                &mut got_a16,
                TOL_ABS_W4A16,
                TOL_REL_W4A16,
                inject,
            )?;
            inject = false;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;

            let mut got_a16_bf16: Vec<f32> = read_u16_vec(&b_out_a16_bf16.read_bytes())
                .into_iter()
                .map(bf16_to_f32)
                .collect();
            let (a, r) = check_parity(
                &format!("w4a16_mxu_bf16(rows={rows},out={out_features},in={in_features})"),
                &ref_f32,
                &mut got_a16_bf16,
                TOL_ABS_W4A16,
                TOL_REL_W4A16,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;

            let mut got_a8 = b_out_a8.read_f32().map_err(gpu_err)?;
            let (a, r) = check_parity(
                &format!("w4a8_mxu_f32(rows={rows},out={out_features},in={in_features})"),
                &ref_f32,
                &mut got_a8,
                TOL_ABS_W4A8,
                TOL_REL_W4A8,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    // Verify `swiglu_concat_bf16_gated_to_f16_g64` + `MxuEpilogue::AddF32` (including invalid-cols rejection).
    {
        let cols = 256usize;
        let out_features = 128usize;
        let down_w = CpuQ4Weight::generate(out_features, cols, 0xA109);
        let (b_p, b_s, b_b) = down_w.upload(&device).map_err(gpu_err)?;
        let mxu_down = repack_q4_slices_to_mxu(
            &device,
            cols,
            MxuGroupSize::G64,
            &[(out_features, &b_p, &b_s, &b_b)],
        )
        .map_err(gpu_err)?;

        let dummy = device.buffer(4096).map_err(gpu_err)?;
        let bad_enc = device.encode().map_err(gpu_err)?;
        if encode_swiglu_concat_bf16_gated_to_f16_g64(
            &bad_enc, 4, 96, &dummy, &dummy, &dummy, &dummy,
        )
        .is_ok()
        {
            return Err("swiglu_concat_bf16_gated_to_f16_g64 accepted non-64-aligned cols".into());
        }
        let _ = bad_enc.finish();

        for &rows in &[5usize, 19] {
            let gate_up_f32 = prng_f32(rows * 2 * cols, 0xA110 ^ rows as u64, 1.1);
            let gate_up_bf16: Vec<u16> = gate_up_f32.iter().map(|&v| bf16_bits(v)).collect();
            let row_logits = prng_f32(rows, 0xA120 ^ rows as u64, 1.8);
            let residual = prng_f32(rows * out_features, 0xA130 ^ rows as u64, 0.6);

            let mut act_f32 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row_scale = 1.0f64 / (1.0f64 + (-f64::from(row_logits[r])).exp());
                let base = r * 2 * cols;
                for c in 0..cols {
                    let g = f64::from(bf16_to_f32(gate_up_bf16[base + c]));
                    let u = f64::from(bf16_to_f32(gate_up_bf16[base + cols + c]));
                    let silu_g = g / (1.0 + (-g).exp());
                    act_f32[r * cols + c] = (silu_g * u * row_scale) as f32;
                }
            }
            let proj_f64 = down_w.cpu_matmul_f64(&act_f32, rows);
            let ref_out: Vec<f32> = proj_f64
                .into_iter()
                .zip(residual.iter())
                .map(|(p, &res)| (p + f64::from(res)) as f32)
                .collect();

            let b_gu = device
                .buffer_from_bytes(&u16_bytes(&gate_up_bf16))
                .map_err(gpu_err)?;
            let b_rl = device
                .buffer_from_bytes(&f32_bytes(&row_logits))
                .map_err(gpu_err)?;
            let b_xh = device.buffer(rows * cols * 2).map_err(gpu_err)?;
            let b_xs = device
                .buffer(w4a8_scales_bytes(rows, cols))
                .map_err(gpu_err)?;
            let b_out = device
                .buffer_from_bytes(&f32_bytes(&residual))
                .map_err(gpu_err)?;

            let enc = device.encode().map_err(gpu_err)?;
            encode_swiglu_concat_bf16_gated_to_f16_g64(
                &enc, rows, cols, &b_gu, &b_rl, &b_xh, &b_xs,
            )
            .map_err(gpu_err)?;
            encode_q4_matmul_w4a16_mxu(
                &enc,
                rows,
                cols,
                &b_xh,
                &b_xs,
                &mxu_down,
                &b_out,
                0,
                None,
                MxuEpilogue::AddF32,
            )
            .map_err(gpu_err)?;
            enc.finish().map_err(gpu_err)?;

            let mut got = b_out.read_f32().map_err(gpu_err)?;
            let (a, r) = check_parity(
                &format!("swiglu_concat_bf16_gated_to_f16_g64(rows={rows})"),
                &ref_out,
                &mut got,
                TOL_ABS_W4A16,
                TOL_REL_W4A16,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS_W4A8,
        tol_rel: TOL_REL_W4A8,
    })
}

// ---------------------------------------------------------------------------
// 2. int8_split_tree_attn_gdn: Long-KV INT8 split-tree attention + HalfTree WY-GDN
// ---------------------------------------------------------------------------

fn dequant_page_vec(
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
        KvFormat::Int8 => {
            let scale_base = slot_base
                + if is_v {
                    layout.v_scale_offset(0) as usize
                } else {
                    layout.k_scale_offset(0) as usize
                };
            let sc_off = scale_base + head_idx * 4;
            let scale = f32::from_le_bytes([
                pool_bytes[sc_off],
                pool_bytes[sc_off + 1],
                pool_bytes[sc_off + 2],
                pool_bytes[sc_off + 3],
            ]) as f64;
            let vec_off = data_base + head_idx * layout.head_dim;
            (0..layout.head_dim)
                .map(|d| (pool_bytes[vec_off + d] as i8) as f64 * scale)
                .collect()
        }
        KvFormat::Bf16 => {
            let vec_off = data_base + head_idx * layout.head_dim * 2;
            (0..layout.head_dim)
                .map(|d| {
                    let b = u16::from_le_bytes([
                        pool_bytes[vec_off + d * 2],
                        pool_bytes[vec_off + d * 2 + 1],
                    ]);
                    bf16_to_f32(b) as f64
                })
                .collect()
        }
        KvFormat::Fp32 => {
            let vec_off = data_base + head_idx * layout.head_dim * 4;
            (0..layout.head_dim)
                .map(|d| {
                    let o = vec_off + d * 4;
                    f32::from_le_bytes([
                        pool_bytes[o],
                        pool_bytes[o + 1],
                        pool_bytes[o + 2],
                        pool_bytes[o + 3],
                    ]) as f64
                })
                .collect()
        }
        KvFormat::HqK4V3 => unreachable!("metal4_tree suite covers Fp32/Bf16/Int8 only"),
    }
}

fn cpu_paged_int8_tree_attention(
    q: &[f32],
    pool_bytes: &[u8],
    page_table: &[u32],
    layout: KvPoolLayout,
    num_heads: usize,
    offset: usize,
    anc_masks: &[u32],
) -> Vec<f32> {
    let rows = anc_masks.len();
    let hd = layout.head_dim;
    let kv_heads = layout.kv_heads;
    let gqa = num_heads / kv_heads;
    let scale = (hd as f64).sqrt().recip();
    let mut out = vec![0.0f32; rows * num_heads * hd];

    for (qi, &mask) in anc_masks.iter().enumerate() {
        for h in 0..num_heads {
            let kvh = h / gqa;
            let q_off = (qi * num_heads + h) * hd;
            let mut scores = Vec::with_capacity(offset + rows);
            let mut positions = Vec::with_capacity(offset + rows);
            for pos in 0..(offset + rows) {
                if pos >= offset {
                    let rel = pos - offset;
                    if ((mask >> rel) & 1) == 0 {
                        continue;
                    }
                }
                let phys = page_table[pos / layout.page_size] as usize;
                let tip = pos % layout.page_size;
                let k_vec = dequant_page_vec(pool_bytes, layout, phys, tip, kvh, false);
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += (q[q_off + d] as f64) * k_vec[d];
                }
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
                let v_vec = dequant_page_vec(pool_bytes, layout, phys, tip, kvh, true);
                for d in 0..hd {
                    acc[d] += p * v_vec[d];
                }
            }
            for d in 0..hd {
                out[q_off + d] = acc[d] as f32;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_gdn_tree_deferred_f64(
    pending_conv: &[f32],
    pending_g: &[f32],
    pending_beta: &[f32],
    conv: &[f32],
    g: &[f32],
    beta: &[f32],
    parents: &[i32],
    init_state: &[f32],
    shape: GdnTreeDeferredShape,
) -> (Vec<f32>, Vec<f32>) {
    let vh = shape.value_heads;
    let vd = shape.value_dim;
    let kd = shape.state_width;
    let kh = shape.key_heads;
    let key_dim = shape.key_total;
    let conv_dim = 2 * key_dim + vh * vd;
    let ratio = vh / kh;

    let mut base_state: Vec<f64> = init_state.iter().map(|&v| v as f64).collect();
    let step_one =
        |state: &mut [f64], conv_row: &[f32], g_row: &[f32], b_row: &[f32]| -> Vec<f32> {
            let mut out_row = vec![0.0f32; vh * vd];
            for h in 0..vh {
                let kh_idx = h / ratio;
                let q_slice = &conv_row[kh_idx * kd..(kh_idx + 1) * kd];
                let k_slice = &conv_row[key_dim + kh_idx * kd..key_dim + (kh_idx + 1) * kd];
                let v_slice = &conv_row[2 * key_dim + h * vd..2 * key_dim + (h + 1) * vd];
                let decay = g_row[h] as f64;
                let b_val = b_row[h] as f64;
                let st_base = h * vd * kd;
                for r in 0..vd {
                    let row_base = st_base + r * kd;
                    let mut kv_dot = 0.0f64;
                    for c in 0..kd {
                        state[row_base + c] *= decay;
                        kv_dot += state[row_base + c] * (k_slice[c] as f64);
                    }
                    let delta = ((v_slice[r] as f64) - kv_dot) * b_val;
                    let mut q_dot = 0.0f64;
                    for c in 0..kd {
                        let s_new = state[row_base + c] + delta * (k_slice[c] as f64);
                        state[row_base + c] = s_new;
                        q_dot += s_new * (q_slice[c] as f64);
                    }
                    out_row[h * vd + r] = q_dot as f32;
                }
            }
            out_row
        };

    for p in 0..shape.pending_tokens {
        let c_row = &pending_conv[p * conv_dim..(p + 1) * conv_dim];
        let g_row = &pending_g[p * vh..(p + 1) * vh];
        let b_row = &pending_beta[p * vh..(p + 1) * vh];
        let _ = step_one(&mut base_state, c_row, g_row, b_row);
    }

    let mut node_states: Vec<Vec<f64>> = Vec::with_capacity(shape.tokens);
    let mut out = vec![0.0f32; shape.tokens * vh * vd];
    for t in 0..shape.tokens {
        let mut st = if parents[t] < 0 {
            base_state.clone()
        } else {
            node_states[parents[t] as usize].clone()
        };
        let c_row = &conv[t * conv_dim..(t + 1) * conv_dim];
        let g_row = &g[t * vh..(t + 1) * vh];
        let b_row = &beta[t * vh..(t + 1) * vh];
        let row_out = step_one(&mut st, c_row, g_row, b_row);
        out[t * vh * vd..(t + 1) * vh * vd].copy_from_slice(&row_out);
        node_states.push(st);
    }

    (base_state.into_iter().map(|v| v as f32).collect(), out)
}

pub(super) fn verify_int8_split_tree_attn_gdn(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 3.0e-3;
    const TOL_REL: f32 = 3.0e-3;

    let mut kernels: Vec<&str> = QUANT_TENSOR_KERNELS.to_vec();
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    kernels.extend_from_slice(&[
        F32_TO_I8_G64_KERNEL,
        Q4_TENSOR_W4A8_KERNEL,
        Q4_TENSOR_W4A8_M32_KERNEL,
        Q4_TENSOR_W4A8_M64_KERNEL,
        GDN_STEP_TREE_DEFERRED_KERNEL,
        GDN_STEP_TREE_DEFERRED_W16_KERNEL,
    ]);
    let device = open_device(&kernels)?;
    if !device.supports_w4a8_mxu() {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS,
            tol_rel: TOL_REL,
        });
    }

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;
    let mut inject = inject_perturbation;

    // Part A: `attention_prefill_tensor_paged_split_tree_bq32_hd256_int8` + combine
    // covering `rows = 4, 8, 10, 16` across multiple INT8 KV pages (`offset = 512`).
    let num_heads = 8usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let page_size = 32usize;
    let offset = 512usize;
    let layout =
        KvPoolLayout::new(KvFormat::Int8, 1, page_size, kv_heads, head_dim).map_err(gpu_err)?;
    let full_masks: [u32; 16] = [
        0x0001, 0x0003, 0x0005, 0x0009, 0x0013, 0x0023, 0x0045, 0x0089, 0x0113, 0x0213, 0x0423,
        0x0845, 0x1113, 0x2213, 0x4423, 0x8845,
    ];

    for &rows in &[4usize, 8, 10, 16] {
        let total_kv = offset + rows;
        let num_pages = total_kv.div_ceil(page_size);
        let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
        let q = prng_f32(rows * num_heads * head_dim, 0xB100 + rows as u64, 0.5);
        let k = prng_f32(total_kv * kv_heads * head_dim, 0xB200 + rows as u64, 0.6);
        let v = prng_f32(total_kv * kv_heads * head_dim, 0xB300 + rows as u64, 0.6);
        let masks = &full_masks[..rows];

        let b_pool = device
            .buffer(num_pages * layout.slot_bytes())
            .map_err(gpu_err)?;
        let b_pt = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(gpu_err)?;
        let b_q = device.buffer_from_bytes(&f32_bytes(&q)).map_err(gpu_err)?;
        let b_k = device.buffer_from_bytes(&f32_bytes(&k)).map_err(gpu_err)?;
        let b_v = device.buffer_from_bytes(&f32_bytes(&v)).map_err(gpu_err)?;
        let b_partial = device.buffer(16 * 1024 * 1024).map_err(gpu_err)?;
        let b_meta = device.buffer(512 * 1024).map_err(gpu_err)?;
        let b_out = device
            .buffer(rows * num_heads * head_dim * 4)
            .map_err(gpu_err)?;

        let shape = AttentionShape {
            tokens: rows,
            qheads: num_heads,
            kv_heads,
            head_dim,
            offset,
            capacity: num_pages * page_size,
            scale: (head_dim as f32).sqrt().recip(),
        };

        let enc = device.encode().map_err(gpu_err)?;
        encode_rope_k_paged(
            &enc, layout, 0, &b_k, 0, &b_pool, &b_pt, total_kv, 0, 64, 0, 10_000.0,
        )
        .map_err(gpu_err)?;
        encode_cache_write_v_paged(&enc, layout, 0, &b_v, 0, &b_pool, &b_pt, total_kv, 0)
            .map_err(gpu_err)?;
        encode_attention_prefill_tensor_paged_split_tree_int8(
            &enc, layout, 0, shape, masks, &b_q, &b_pool, &b_pt, &b_partial, &b_meta, &b_out,
        )
        .map_err(gpu_err)?;
        enc.finish().map_err(gpu_err)?;

        let pool_bytes = b_pool.read_bytes();
        let ref_out = cpu_paged_int8_tree_attention(
            &q,
            &pool_bytes,
            &page_table,
            layout,
            num_heads,
            offset,
            masks,
        );
        let mut got = b_out.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("int8_split_tree_attn(rows={rows},offset={offset},hd={head_dim})"),
            &ref_out,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject,
        )?;
        inject = false;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    // Part A2: `attention_prefill_tensor_paged_split_tree_bq32_hd256_bf16` + combine
    // covering `rows = 4, 10, 16` across multiple BF16 KV pages (`offset = 512`).
    let bf16_layout =
        KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kv_heads, head_dim).map_err(gpu_err)?;
    for &rows in &[4usize, 10, 16] {
        let total_kv = offset + rows;
        let num_pages = total_kv.div_ceil(page_size);
        let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
        let q = prng_f32(rows * num_heads * head_dim, 0xB400 + rows as u64, 0.5);
        let k = prng_f32(total_kv * kv_heads * head_dim, 0xB500 + rows as u64, 0.6);
        let v = prng_f32(total_kv * kv_heads * head_dim, 0xB600 + rows as u64, 0.6);
        let masks = &full_masks[..rows];

        let b_pool = device
            .buffer(num_pages * bf16_layout.slot_bytes())
            .map_err(gpu_err)?;
        let b_pt = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(gpu_err)?;
        let b_q = device.buffer_from_bytes(&f32_bytes(&q)).map_err(gpu_err)?;
        let b_k = device.buffer_from_bytes(&f32_bytes(&k)).map_err(gpu_err)?;
        let b_v = device.buffer_from_bytes(&f32_bytes(&v)).map_err(gpu_err)?;
        let b_partial = device.buffer(16 * 1024 * 1024).map_err(gpu_err)?;
        let b_meta = device.buffer(512 * 1024).map_err(gpu_err)?;
        let b_out = device
            .buffer(rows * num_heads * head_dim * 4)
            .map_err(gpu_err)?;

        let shape = AttentionShape {
            tokens: rows,
            qheads: num_heads,
            kv_heads,
            head_dim,
            offset,
            capacity: num_pages * page_size,
            scale: (head_dim as f32).sqrt().recip(),
        };

        let enc = device.encode().map_err(gpu_err)?;
        encode_rope_k_paged(
            &enc,
            bf16_layout,
            0,
            &b_k,
            0,
            &b_pool,
            &b_pt,
            total_kv,
            0,
            64,
            0,
            10_000.0,
        )
        .map_err(gpu_err)?;
        encode_cache_write_v_paged(&enc, bf16_layout, 0, &b_v, 0, &b_pool, &b_pt, total_kv, 0)
            .map_err(gpu_err)?;
        encode_attention_prefill_tensor_paged_split_tree(
            &enc,
            bf16_layout,
            0,
            shape,
            masks,
            &b_q,
            &b_pool,
            &b_pt,
            &b_partial,
            &b_meta,
            &b_out,
        )
        .map_err(gpu_err)?;
        enc.finish().map_err(gpu_err)?;

        let pool_bytes = b_pool.read_bytes();
        let ref_out = cpu_paged_int8_tree_attention(
            &q,
            &pool_bytes,
            &page_table,
            bf16_layout,
            num_heads,
            offset,
            masks,
        );
        let mut got = b_out.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("bf16_split_tree_attn_bq32(rows={rows},offset={offset},hd={head_dim})"),
            &ref_out,
            &mut got,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    // Part A3: `Bf16` `HD = 256` causal prefill over a pre-quantized `INT8` `K` workspace
    // (unsplit + Split-KV) and the inline-quant unsplit path. Its own tolerance is
    // checked inside; only the case count is folded into this suite's report.
    let (bf16_cases, _, _) = verify_bf16_hd256_prefill_attn(&device, false)?;
    cases += bf16_cases;

    // Part B: `gdn_step_tree_wy_deferred_w16` (`HalfTree` tokens=6 & full tokens=16)
    // with pending deferred commits and hard `g == 0.0` decay reset.
    let v_heads = 4usize;
    let k_heads = 2usize;
    let v_hd = 64usize;
    let k_hd = 128usize;
    let key_dim = k_heads * k_hd;
    let conv_dim = 2 * key_dim + v_heads * v_hd;
    let pending = 3usize;

    let tree_cases: [(&str, &[i32]); 2] = [
        ("half_tree_t6", &[-1, 0, 0, 1, 1, 3]),
        (
            "full_tree_t16",
            &[-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 8, 10, 11],
        ),
    ];

    for (label, parents) in tree_cases {
        let tokens = parents.len();
        let pend_conv = prng_f32(pending * conv_dim, 0xC100 + tokens as u64, 0.25);
        let pend_g: Vec<f32> = prng_f32(pending * v_heads, 0xC110 + tokens as u64, 0.3)
            .into_iter()
            .map(|v| (v + 0.6).clamp(0.1, 0.99))
            .collect();
        let pend_b: Vec<f32> = prng_f32(pending * v_heads, 0xC120 + tokens as u64, 0.25)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.05, 0.95))
            .collect();
        let conv = prng_f32(tokens * conv_dim, 0xC200 + tokens as u64, 0.25);
        let mut g: Vec<f32> = prng_f32(tokens * v_heads, 0xC210 + tokens as u64, 0.3)
            .into_iter()
            .map(|v| (v + 0.6).clamp(0.1, 0.99))
            .collect();
        // Exercise hard `g == 0.0` decay reset path.
        g[2 * v_heads + 1] = 0.0;
        let beta: Vec<f32> = prng_f32(tokens * v_heads, 0xC220 + tokens as u64, 0.25)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.05, 0.95))
            .collect();
        let init_state = prng_f32(v_heads * v_hd * k_hd, 0xC300 + tokens as u64, 0.2);

        let shape =
            GdnTreeDeferredShape::new(pending, tokens, v_heads, v_hd, k_hd, k_heads, key_dim)
                .map_err(gpu_err)?;
        let (ref_state, ref_out) = cpu_gdn_tree_deferred_f64(
            &pend_conv,
            &pend_g,
            &pend_b,
            &conv,
            &g,
            &beta,
            parents,
            &init_state,
            shape,
        );

        let b_pconv = device
            .buffer_from_bytes(&f32_bytes(&pend_conv))
            .map_err(gpu_err)?;
        let b_pg = device
            .buffer_from_bytes(&f32_bytes(&pend_g))
            .map_err(gpu_err)?;
        let b_pb = device
            .buffer_from_bytes(&f32_bytes(&pend_b))
            .map_err(gpu_err)?;
        let b_conv = device
            .buffer_from_bytes(&f32_bytes(&conv))
            .map_err(gpu_err)?;
        let b_g = device.buffer_from_bytes(&f32_bytes(&g)).map_err(gpu_err)?;
        let b_beta = device
            .buffer_from_bytes(&f32_bytes(&beta))
            .map_err(gpu_err)?;
        let b_parents = device
            .buffer_from_bytes(&i32_bytes(parents))
            .map_err(gpu_err)?;
        let b_state = device
            .buffer_from_bytes(&f32_bytes(&init_state))
            .map_err(gpu_err)?;
        let b_out = device
            .buffer(tokens * v_heads * v_hd * 4)
            .map_err(gpu_err)?;

        let enc = device.encode().map_err(gpu_err)?;
        encode_gdn_step_tree_deferred(
            &enc, shape, &b_pconv, &b_pg, &b_pb, &b_conv, &b_g, &b_beta, &b_parents, &b_state,
            &b_out,
        )
        .map_err(gpu_err)?;
        enc.finish().map_err(gpu_err)?;

        let mut got_out = b_out.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("{GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL}_{label}_out"),
            &ref_out,
            &mut got_out,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        let mut got_state = b_state.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("{GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL}_{label}_base_state"),
            &ref_state,
            &mut got_state,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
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

// ---------------------------------------------------------------------------
// 3. q6_r8_and_attn_res: Small-M Q6G64 sk4_r8/sk8_r8/split5 + zero-alloca AttnRes
// ---------------------------------------------------------------------------

fn cpu_q6_g64_matmul_f64(
    x: &[f32],
    rows: usize,
    out_features: usize,
    in_features: usize,
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
) -> Vec<f32> {
    let words_per_row = (in_features / 16) * 3;
    let groups_per_row = in_features / 64;
    let mut out = vec![0.0f32; rows * out_features];
    for r in 0..rows {
        let x_row = &x[r * in_features..(r + 1) * in_features];
        for n in 0..out_features {
            let p_row = &packed[n * words_per_row..(n + 1) * words_per_row];
            let s_row = &scales[n * groups_per_row..(n + 1) * groups_per_row];
            let b_row = &biases[n * groups_per_row..(n + 1) * groups_per_row];
            let mut acc = 0.0f64;
            for g in 0..groups_per_row {
                let sc = bf16_to_f32(s_row[g]) as f64;
                let bi = bf16_to_f32(b_row[g]) as f64;
                for blk in 0..4usize {
                    let wi = (g * 4 + blk) * 3;
                    let w0 = p_row[wi];
                    let w1 = p_row[wi + 1];
                    let w2 = p_row[wi + 2];
                    let base_k = g * 64 + blk * 16;
                    for j in 0..16usize {
                        let bit_pos = j * 6;
                        let word_idx = bit_pos / 32;
                        let bit_off = bit_pos % 32;
                        let cur = match word_idx {
                            0 => w0,
                            1 => w1,
                            _ => w2,
                        };
                        let q6 = if bit_off <= 26 {
                            (cur >> bit_off) & 0x3F
                        } else {
                            let next = if word_idx == 0 { w1 } else { w2 };
                            ((cur >> bit_off) | (next << (32 - bit_off))) & 0x3F
                        };
                        let w_val = (q6 as f64) * sc + bi;
                        acc += (x_row[base_k + j] as f64) * w_val;
                    }
                }
            }
            out[r * out_features + n] = acc as f32;
        }
    }
    out
}

pub(super) fn verify_q6_r8_and_attn_res(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 3.0e-2;
    const TOL_REL: f32 = 2.0e-2;

    let mut kernels = required_loop_ops_kernels();
    kernels.extend_from_slice(EXTRA_SMALL_M_KERNELS);
    kernels.push(F32_TO_F16_KERNEL);
    let device = open_device(&kernels)?;

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;
    let mut inject = inject_perturbation;

    // Part A: Zero-alloca `attn_res_mix_bf16_f32` (`blocks = 8, 12, 16`, plain & fused RMSNorm).
    let eps = 1.0e-6f32;
    for &(hidden, rows, num_blocks, n_q, fuse_rms, q_major) in &[
        (256usize, 4usize, 8usize, 2usize, false, false),
        (512, 6, 12, 1, true, false),
        (256, 8, 16, 1, true, true),
    ] {
        let blocks_f32 = prng_f32(num_blocks * rows * hidden, 0xD100 + num_blocks as u64, 0.7);
        let blocks_bf16: Vec<u16> = blocks_f32.iter().map(|&v| bf16_bits(v)).collect();
        let blocks_f64: Vec<f64> = blocks_bf16.iter().map(|&u| bf16_to_f32(u) as f64).collect();
        let cur_f32 = prng_f32(rows * hidden, 0xD200 + num_blocks as u64, 0.7);
        let queries_f32 = prng_f32(n_q * hidden, 0xD300 + num_blocks as u64, 0.5);
        let gamma_f32: Vec<f32> = prng_f32(hidden, 0xD400 + num_blocks as u64, 0.25)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();

        let b_blocks = device
            .buffer_from_bytes(&u16_bytes(&blocks_bf16))
            .map_err(gpu_err)?;
        let b_cur = device
            .buffer_from_bytes(&f32_bytes(&cur_f32))
            .map_err(gpu_err)?;
        let b_q = device
            .buffer_from_bytes(&f32_bytes(&queries_f32))
            .map_err(gpu_err)?;
        let b_gamma = device
            .buffer_from_bytes(&f32_bytes(&gamma_f32))
            .map_err(gpu_err)?;
        let b_scratch = device
            .buffer(rows * (num_blocks + 1) * (n_q + 1) * 4)
            .map_err(gpu_err)?;
        let b_out = device.buffer(rows * n_q * hidden * 4).map_err(gpu_err)?;

        let enc = device.encode().map_err(gpu_err)?;
        encode_attn_res_mix_bf16_blocks_with_scratch(
            &enc,
            Some(&b_blocks),
            num_blocks,
            &b_cur,
            &b_q,
            &b_scratch,
            &b_out,
            rows,
            hidden,
            n_q,
            true,
            eps,
            q_major,
            fuse_rms.then_some(&b_gamma),
        )
        .map_err(gpu_err)?;
        enc.finish().map_err(gpu_err)?;

        // Independent FP64 AttnRes reference.
        let n_states = num_blocks + 1;
        let inv_sqrt_d = (hidden as f64).sqrt().recip();
        let mut ref_out = vec![0.0f32; rows * n_q * hidden];
        for r in 0..rows {
            let mut inv_rms = vec![0.0f64; n_states];
            let mut scores = vec![vec![0.0f64; n_states]; n_q];
            for s in 0..n_states {
                let mut sq = 0.0f64;
                for i in 0..hidden {
                    let v = if s < num_blocks {
                        blocks_f64[(s * rows + r) * hidden + i]
                    } else {
                        cur_f32[r * hidden + i] as f64
                    };
                    sq += v * v;
                }
                let ir = (sq / (hidden as f64) + eps as f64).sqrt().recip();
                inv_rms[s] = ir;
                for qi in 0..n_q {
                    let mut dt = 0.0f64;
                    for i in 0..hidden {
                        let v = if s < num_blocks {
                            blocks_f64[(s * rows + r) * hidden + i]
                        } else {
                            cur_f32[r * hidden + i] as f64
                        };
                        dt += v * (queries_f32[qi * hidden + i] as f64);
                    }
                    scores[qi][s] = dt * ir * inv_sqrt_d;
                }
            }
            for (qi, sc_row) in scores.iter().enumerate() {
                let max_sc = sc_row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = sc_row.iter().map(|&sc| (sc - max_sc).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                let mut mixed = vec![0.0f64; hidden];
                for s in 0..n_states {
                    let w_eff = (exps[s] / sum_e) * inv_rms[s];
                    for i in 0..hidden {
                        let v = if s < num_blocks {
                            blocks_f64[(s * rows + r) * hidden + i]
                        } else {
                            cur_f32[r * hidden + i] as f64
                        };
                        mixed[i] += w_eff * v;
                    }
                }
                if fuse_rms {
                    let sq_m: f64 = mixed.iter().map(|&v| v * v).sum();
                    let out_ir = (sq_m / (hidden as f64) + eps as f64).sqrt().recip();
                    for i in 0..hidden {
                        mixed[i] = mixed[i] * out_ir * (gamma_f32[i] as f64);
                    }
                }
                let out_row = if q_major { qi * rows + r } else { r * n_q + qi };
                for i in 0..hidden {
                    ref_out[out_row * hidden + i] = mixed[i] as f32;
                }
            }
        }

        let mut got = b_out.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("attn_res_mix_bf16(blocks={num_blocks},rows={rows},fuse={fuse_rms})"),
            &ref_out,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject,
        )?;
        inject = false;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    // Part B: Small-M `Q6G64` TensorOps (`sk4_r8`, `sk8_r8`, `split5_sk4_r8`).
    if device.supports_q6_tensor_matmul() {
        for &(out_f, in_f, seed) in &[
            (256usize, 512usize, 0xD501u64),
            (1000, 512, 0xD502),
            (8576, 256, 0xD503),
        ] {
            let packed = prng_u32(out_f * (in_f / 16) * 3, seed);
            let scales: Vec<u16> = prng_f32(out_f * (in_f / 64), seed ^ 1, 0.004)
                .into_iter()
                .map(|v| bf16_bits(v.abs() + 0.003))
                .collect();
            let biases: Vec<u16> = prng_f32(out_f * (in_f / 64), seed ^ 2, 0.08)
                .into_iter()
                .map(bf16_bits)
                .collect();
            let b_packed = device
                .buffer_from_bytes(&u32_bytes(&packed))
                .map_err(gpu_err)?;
            let b_scales = device
                .buffer_from_bytes(&u16_bytes(&scales))
                .map_err(gpu_err)?;
            let b_biases = device
                .buffer_from_bytes(&u16_bytes(&biases))
                .map_err(gpu_err)?;

            for &rows in &[2usize, 5, 8] {
                let x = prng_f32(rows * in_f, seed ^ (rows as u64 * 17), 0.7);
                let ref_out =
                    cpu_q6_g64_matmul_f64(&x, rows, out_f, in_f, &packed, &scales, &biases);

                let b_x = device.buffer_from_bytes(&f32_bytes(&x)).map_err(gpu_err)?;
                let b_xh = device
                    .buffer(q4_tensor_padded_rows(rows) * in_f * 2)
                    .map_err(gpu_err)?;
                let b_got = device.buffer(rows * out_f * 4).map_err(gpu_err)?;
                let shape = TensorMatmulShape::new(rows, out_f, in_f).map_err(gpu_err)?;

                let enc = device.encode().map_err(gpu_err)?;
                encode_f32_to_f16(&enc, &b_x, &b_xh, rows, in_f).map_err(gpu_err)?;
                encode_q6_matmul_tensor_f16_fast(
                    &enc, shape, &b_xh, &b_packed, &b_scales, &b_biases, &b_got,
                )
                .map_err(gpu_err)?;
                enc.finish().map_err(gpu_err)?;

                let mut got = b_got.read_f32().map_err(gpu_err)?;
                let (a, r) = check_parity(
                    &format!("q6_r8_fast(rows={rows},out={out_f},in={in_f})"),
                    &ref_out,
                    &mut got,
                    TOL_ABS,
                    TOL_REL,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;

                if out_f == 8576 {
                    let widths = [3072usize, 384, 3072, 1024, 1024];
                    let o0 = device.buffer(rows * widths[0] * 4).map_err(gpu_err)?;
                    let o1 = device.buffer(rows * widths[1] * 4).map_err(gpu_err)?;
                    let o2 = device.buffer(rows * widths[2] * 4).map_err(gpu_err)?;
                    let o3 = device.buffer(rows * widths[3] * 4).map_err(gpu_err)?;
                    let o4 = device.buffer(rows * widths[4] * 4).map_err(gpu_err)?;
                    let outs = [
                        (&o0, widths[0]),
                        (&o1, widths[1]),
                        (&o2, widths[2]),
                        (&o3, widths[3]),
                        (&o4, widths[4]),
                    ];
                    let enc2 = device.encode().map_err(gpu_err)?;
                    encode_q6_matmul_tensor_split5_f16_fast(
                        &enc2, shape, &b_xh, &b_packed, &b_scales, &b_biases, &outs,
                    )
                    .map_err(gpu_err)?;
                    enc2.finish().map_err(gpu_err)?;

                    let mut joined = vec![0.0f32; rows * out_f];
                    let parts = [
                        o0.read_f32().map_err(gpu_err)?,
                        o1.read_f32().map_err(gpu_err)?,
                        o2.read_f32().map_err(gpu_err)?,
                        o3.read_f32().map_err(gpu_err)?,
                        o4.read_f32().map_err(gpu_err)?,
                    ];
                    for r in 0..rows {
                        let mut col = 0usize;
                        for (part, &w) in parts.iter().zip(widths.iter()) {
                            joined[r * out_f + col..r * out_f + col + w]
                                .copy_from_slice(&part[r * w..(r + 1) * w]);
                            col += w;
                        }
                    }
                    let (a, r) = check_parity(
                        &format!("q6_split5_sk4_r8(rows={rows},out={out_f},in={in_f})"),
                        &ref_out,
                        &mut joined,
                        TOL_ABS,
                        TOL_REL,
                        false,
                    )?;
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                    cases += 1;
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

// ---------------------------------------------------------------------------
// 4. relpos_split_t16: Transposed [rel_extent, 16] Split-KV INT8 RelPos attention
// ---------------------------------------------------------------------------

fn populate_int8_relpos_pool(
    layout: KvPoolLayout,
    num_pages: usize,
    page_table: &[u32],
    total_tokens: usize,
    seed: u64,
) -> Vec<u8> {
    let mut pool = vec![0u8; num_pages * layout.slot_bytes()];
    let raw = prng_f32(
        total_tokens * 2 * layout.kv_heads * layout.head_dim,
        seed,
        0.8,
    );
    for pos in 0..total_tokens {
        let phys = page_table[pos / layout.page_size] as usize;
        let tip = pos % layout.page_size;
        let slot_base = phys * layout.slot_bytes();
        for is_v in [false, true] {
            let data_base = slot_base
                + if is_v {
                    layout.v_offset(0) as usize
                } else {
                    layout.k_offset(0) as usize
                };
            let scale_base = slot_base
                + if is_v {
                    layout.v_scale_offset(0) as usize
                } else {
                    layout.k_scale_offset(0) as usize
                };
            for h in 0..layout.kv_heads {
                let src_base =
                    ((pos * 2 + usize::from(is_v)) * layout.kv_heads + h) * layout.head_dim;
                let slice = &raw[src_base..src_base + layout.head_dim];
                let max_abs = slice
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                    .max(1.0e-5);
                let scale = max_abs / 127.0;
                let idx = tip * layout.kv_heads + h;
                let sc_off = scale_base + idx * 4;
                pool[sc_off..sc_off + 4].copy_from_slice(&scale.to_le_bytes());
                let vec_off = data_base + idx * layout.head_dim;
                for d in 0..layout.head_dim {
                    let q = (slice[d] / scale).round().clamp(-127.0, 127.0) as i8;
                    pool[vec_off + d] = q as u8;
                }
            }
        }
    }
    pool
}

#[allow(clippy::too_many_arguments)]
fn cpu_relpos_int8_attention(
    q: &[f32],
    r_q: &[f32],
    rel_proj: &[f32],
    sinks: &[f32],
    attn_gate: &[f32],
    pool_bytes: &[u8],
    page_table: &[u32],
    layout: KvPoolLayout,
    num_q_heads: usize,
    start_pos: usize,
    window_size: Option<usize>,
    tree_meta: Option<&[(u32, u32)]>,
    d_rel: usize,
    rel_extent: usize,
    log_scale: f32,
) -> Vec<f32> {
    let hd = layout.head_dim;
    let num_queries = q.len() / (num_q_heads * hd);
    let gqa = num_q_heads / layout.kv_heads;
    let inv_sqrt_hd = (hd as f64).sqrt().recip();
    let mut out = vec![0.0f32; q.len()];

    for qi in 0..num_queries {
        let q_pos = match tree_meta {
            Some(tm) => start_pos + tm[qi].0 as usize,
            None => start_pos + qi,
        };
        let min_key = window_size.map_or(0, |w| (q_pos + 1).saturating_sub(w));
        let log_factor = if log_scale > 0.0 {
            1.0 + (log_scale as f64) * ((q_pos as f64) + 1.0).ln()
        } else {
            1.0
        };

        for h in 0..num_q_heads {
            let kvh = h / gqa;
            let q_off = (qi * num_q_heads + h) * hd;
            let rq_off = (qi * num_q_heads + h) * d_rel;
            let mut scores = Vec::new();
            let mut key_positions = Vec::new();

            for pos in min_key..(start_pos + num_queries) {
                let visible = match tree_meta {
                    Some(tm) => {
                        if pos < start_pos {
                            true
                        } else {
                            let rel = pos - start_pos;
                            ((tm[qi].1 >> rel) & 1) != 0
                        }
                    }
                    None => pos <= q_pos,
                };
                if !visible {
                    continue;
                }
                let k_pos = match tree_meta {
                    Some(tm) if pos >= start_pos => start_pos + tm[pos - start_pos].0 as usize,
                    _ => pos,
                };
                let phys = page_table[pos / layout.page_size] as usize;
                let tip = pos % layout.page_size;
                let k_vec = dequant_page_vec(pool_bytes, layout, phys, tip, kvh, false);
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += (q[q_off + d] as f64) * k_vec[d];
                }
                let dist = q_pos.saturating_sub(k_pos).min(rel_extent - 1);
                let mut r_bias = 0.0f64;
                for d in 0..d_rel {
                    r_bias += (r_q[rq_off + d] as f64) * (rel_proj[d * rel_extent + dist] as f64);
                }
                scores.push((dot * inv_sqrt_hd + r_bias) * log_factor);
                key_positions.push(pos);
            }

            let sink_score = sinks[qi * num_q_heads + h] as f64;
            let max_s = scores.iter().copied().fold(sink_score, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum::<f64>() + (sink_score - max_s).exp();
            let mut acc = vec![0.0f64; hd];
            for (&w, &pos) in exps.iter().zip(key_positions.iter()) {
                let p = w / sum_e;
                let phys = page_table[pos / layout.page_size] as usize;
                let tip = pos % layout.page_size;
                let v_vec = dequant_page_vec(pool_bytes, layout, phys, tip, kvh, true);
                for d in 0..hd {
                    acc[d] += p * v_vec[d];
                }
            }
            for d in 0..hd {
                let g = attn_gate[q_off + d] as f64;
                let sig = 1.0 / (1.0 + (-g).exp());
                out[q_off + d] = (acc[d] * sig) as f32;
            }
        }
    }
    out
}

pub(super) fn verify_relpos_split_t16(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 8.0e-3;
    const TOL_REL: f32 = 5.0e-3;

    let mut kernels = required_loop_ops_kernels();
    kernels.extend_from_slice(RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS);
    let device = open_device(&kernels)?;
    if !device.supports_tensor_matmul() {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS,
            tol_rel: TOL_REL,
        });
    }

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;
    let mut inject = inject_perturbation;

    let num_q_heads = 8usize;
    let num_kv_heads = 2usize;
    let head_dim = 128usize;
    let page_size = 32usize;
    let d_rel = 16usize;
    let rel_extent = 1024usize;
    let log_scale: Option<(usize, f32)> = None;
    let layout =
        KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim).map_err(gpu_err)?;

    let rel_proj_raw = prng_f32(d_rel * rel_extent, 0xE100, 0.25);
    let mut rel_proj = vec![0.0f32; rel_proj_raw.len()];
    let mut rel_proj_t_bf16 = vec![0u8; rel_proj_raw.len() * 2];
    for dist in 0..rel_extent {
        for d in 0..d_rel {
            let bits = rel_proj_raw[d * rel_extent + dist].to_bits();
            let bf16 = ((bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1u32))) >> 16) as u16;
            rel_proj[d * rel_extent + dist] = f32::from_bits(u32::from(bf16) << 16);
            let off = (dist * d_rel + d) * 2;
            rel_proj_t_bf16[off..off + 2].copy_from_slice(&bf16.to_le_bytes());
        }
    }
    let rel_proj_buf = device
        .buffer_from_bytes(&f32_bytes(&rel_proj))
        .map_err(gpu_err)?;
    let rel_proj_t_buf = device
        .buffer_from_bytes(&rel_proj_t_bf16)
        .map_err(gpu_err)?;
    let max_slots_per_head = 1024usize;
    let scratch_partial = device
        .buffer(max_slots_per_head * num_q_heads * head_dim * 4)
        .map_err(gpu_err)?;
    let scratch_meta = device
        .buffer(max_slots_per_head * num_q_heads * 2 * 4)
        .map_err(gpu_err)?;
    let scratch = RelPosAttnSplitScratch {
        partial_v: &scratch_partial,
        partial_ml: &scratch_meta,
        max_slots_per_head,
    };

    // Case 1 & 2: Single-lane causal (SWA) and single-lane tree (global) with `REL_T16`.
    let tree_meta_8: [(u32, u32); 8] = [
        (0, 0x01),
        (1, 0x03),
        (1, 0x05),
        (2, 0x0B),
        (2, 0x13),
        (2, 0x25),
        (3, 0x4B),
        (3, 0x93),
    ];

    for &(num_queries, start_pos, window_size, is_tree, seed) in &[
        (8usize, 256usize, Some(128usize), false, 0xE201u64),
        (8usize, 320usize, None, true, 0xE202u64),
    ] {
        let total_tokens = start_pos + num_queries;
        let num_pages = total_tokens.div_ceil(page_size);
        let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
        let pool_bytes =
            populate_int8_relpos_pool(layout, num_pages, &page_table, total_tokens, seed);
        let q = prng_f32(num_queries * num_q_heads * head_dim, seed ^ 1, 0.7);
        let r_q = prng_f32(num_queries * num_q_heads * d_rel, seed ^ 2, 0.7);
        let sinks = prng_f32(num_queries * num_q_heads, seed ^ 3, 0.4);
        let attn_gate = prng_f32(num_queries * num_q_heads * head_dim, seed ^ 4, 1.0);

        let tm_slice = is_tree.then(|| &tree_meta_8[..num_queries]);
        let tm_buf = tm_slice.map(|tm| {
            let flat: Vec<u32> = tm.iter().flat_map(|&(d, m)| [d, m]).collect();
            device.buffer_from_bytes(&u32_bytes(&flat)).map_err(gpu_err)
        });
        let tm_buf = tm_buf.transpose()?;

        let b_pool = device.buffer_from_bytes(&pool_bytes).map_err(gpu_err)?;
        let b_pt = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(gpu_err)?;
        let b_q = device.buffer_from_bytes(&f32_bytes(&q)).map_err(gpu_err)?;
        let b_rq = device
            .buffer_from_bytes(&f32_bytes(&r_q))
            .map_err(gpu_err)?;
        let b_sinks = device
            .buffer_from_bytes(&f32_bytes(&sinks))
            .map_err(gpu_err)?;
        let b_gate = device
            .buffer_from_bytes(&f32_bytes(&attn_gate))
            .map_err(gpu_err)?;
        let b_out = device.buffer(q.len() * 4).map_err(gpu_err)?;

        let launch = RelPosPagedAttentionLaunch {
            num_queries,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            window_size,
            layout,
            attn_layer: 0,
            pool: &b_pool,
            page_table: &b_pt,
            max_pages: num_pages,
            q: &b_q,
            f32_batch_kv: None,
            qk_clip: None,
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &b_rq,
                rel_proj: &rel_proj_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: None,
                clip_scale: None,
            }),
            sinks: Some(&b_sinks),
            attn_gate: Some(&b_gate),
            log_scale,
            out: &b_out,
        };

        let enc = device.encode().map_err(gpu_err)?;
        encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
            &enc,
            launch,
            scratch,
            tm_buf.as_ref(),
            None,
            Some(&rel_proj_t_buf),
        )
        .map_err(gpu_err)?;
        enc.finish().map_err(gpu_err)?;

        let ref_out = cpu_relpos_int8_attention(
            &q,
            &r_q,
            &rel_proj,
            &sinks,
            &attn_gate,
            &pool_bytes,
            &page_table,
            layout,
            num_q_heads,
            start_pos,
            window_size,
            tm_slice,
            d_rel,
            rel_extent,
            0.0,
        );
        let mut got = b_out.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("relpos_split_t16_single(q={num_queries},sp={start_pos},tree={is_tree})"),
            &ref_out,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject,
        )?;
        inject = false;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    // Case 3: Multi-lane `b8` batched `REL_T16` (2 lanes × 8 rows, global causal).
    let lane_rows = 8usize;
    let sp0 = 288usize;
    let sp1 = 352usize;
    let n0 = (sp0 + lane_rows).div_ceil(page_size);
    let n1 = (sp1 + lane_rows).div_ceil(page_size);
    let total_pages = n0 + n1;
    let pt0: Vec<u32> = (0..n0 as u32).collect();
    let pt1: Vec<u32> = (n0 as u32..total_pages as u32).collect();
    let pool0 = populate_int8_relpos_pool(layout, n0, &pt0, sp0 + lane_rows, 0xE301);
    let pt1_local: Vec<u32> = (0..n1 as u32).collect();
    let pool1 = populate_int8_relpos_pool(layout, n1, &pt1_local, sp1 + lane_rows, 0xE302);
    let mut combined_pool = Vec::with_capacity(pool0.len() + pool1.len());
    combined_pool.extend_from_slice(&pool0);
    combined_pool.extend_from_slice(&pool1);

    let total_q = lane_rows * 2;
    let q = prng_f32(total_q * num_q_heads * head_dim, 0xE310, 0.7);
    let r_q = prng_f32(total_q * num_q_heads * d_rel, 0xE311, 0.7);
    let sinks = prng_f32(total_q * num_q_heads, 0xE312, 0.4);
    let attn_gate = prng_f32(total_q * num_q_heads * head_dim, 0xE313, 1.0);

    let b_pool = device.buffer_from_bytes(&combined_pool).map_err(gpu_err)?;
    let b_pt0 = device
        .buffer_from_bytes(&u32_bytes(&pt0))
        .map_err(gpu_err)?;
    let b_pt1 = device
        .buffer_from_bytes(&u32_bytes(&pt1))
        .map_err(gpu_err)?;
    let b_q = device.buffer_from_bytes(&f32_bytes(&q)).map_err(gpu_err)?;
    let b_rq = device
        .buffer_from_bytes(&f32_bytes(&r_q))
        .map_err(gpu_err)?;
    let b_sinks = device
        .buffer_from_bytes(&f32_bytes(&sinks))
        .map_err(gpu_err)?;
    let b_gate = device
        .buffer_from_bytes(&f32_bytes(&attn_gate))
        .map_err(gpu_err)?;
    let b_out = device.buffer(q.len() * 4).map_err(gpu_err)?;

    let base_launch = RelPosPagedAttentionLaunch {
        num_queries: total_q,
        num_q_heads,
        num_kv_heads,
        head_dim,
        start_pos: 0,
        window_size: None,
        layout,
        attn_layer: 0,
        pool: &b_pool,
        page_table: &b_pt0,
        max_pages: n0.max(n1),
        q: &b_q,
        f32_batch_kv: None,
        qk_clip: None,
        value_rms_norm_eps: None,
        rel_pos: Some(RelPosBiasLaunch {
            r_queries: &b_rq,
            rel_proj: &rel_proj_buf,
            rel_dim: d_rel,
            rel_extent,
            clip_threshold: None,
            clip_scale: None,
        }),
        sinks: Some(&b_sinks),
        attn_gate: Some(&b_gate),
        log_scale,
        out: &b_out,
    };
    let lanes = [
        RelPosPagedLaneSlice {
            row_offset: 0,
            rows: lane_rows,
            start_pos: sp0,
            window_size: None,
            page_table: &b_pt0,
            max_pages: n0,
        },
        RelPosPagedLaneSlice {
            row_offset: lane_rows,
            rows: lane_rows,
            start_pos: sp1,
            window_size: None,
            page_table: &b_pt1,
            max_pages: n1,
        },
    ];

    let enc = device.encode().map_err(gpu_err)?;
    encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt(
        &enc,
        base_launch,
        &lanes,
        scratch,
        None,
        None,
        Some(&rel_proj_t_buf),
    )
    .map_err(gpu_err)?;
    enc.finish().map_err(gpu_err)?;

    let per_lane_q = lane_rows * num_q_heads * head_dim;
    let per_lane_rq = lane_rows * num_q_heads * d_rel;
    let per_lane_s = lane_rows * num_q_heads;
    let mut ref_batched = cpu_relpos_int8_attention(
        &q[..per_lane_q],
        &r_q[..per_lane_rq],
        &rel_proj,
        &sinks[..per_lane_s],
        &attn_gate[..per_lane_q],
        &pool0,
        &pt0,
        layout,
        num_q_heads,
        sp0,
        None,
        None,
        d_rel,
        rel_extent,
        0.0,
    );
    ref_batched.extend_from_slice(&cpu_relpos_int8_attention(
        &q[per_lane_q..],
        &r_q[per_lane_rq..],
        &rel_proj,
        &sinks[per_lane_s..],
        &attn_gate[per_lane_q..],
        &pool1,
        &pt1_local,
        layout,
        num_q_heads,
        sp1,
        None,
        None,
        d_rel,
        rel_extent,
        0.0,
    ));
    let mut got_batched = b_out.read_f32().map_err(gpu_err)?;
    let (a, r) = check_parity(
        "relpos_split_t16_batched_b8(2x8)",
        &ref_batched,
        &mut got_batched,
        TOL_ABS,
        TOL_REL,
        false,
    )?;
    worst_abs = worst_abs.max(a);
    worst_rel = worst_rel.max(r);
    cases += 1;

    // Case 4..6: BF16 Split-KV RelPos `REL_T16` (`BQ = 32` SWA causal + global tree,
    // and `BQ = 64` `q = 12, gqa = 4 -> 48 > 32` rows).
    let bf16_layout =
        KvPoolLayout::new(KvFormat::Bf16, 1, page_size, num_kv_heads, head_dim).map_err(gpu_err)?;
    for &(num_queries, start_pos, window_size, is_tree, seed) in &[
        (8usize, 256usize, Some(128usize), false, 0xE501u64),
        (8usize, 320usize, None, true, 0xE502u64),
        (12usize, 288usize, Some(160usize), false, 0xE503u64),
    ] {
        let total_tokens = start_pos + num_queries;
        let num_pages = total_tokens.div_ceil(page_size);
        let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
        let mut pool_bytes = vec![0u8; num_pages * bf16_layout.slot_bytes()];
        let k_vals = prng_f32(total_tokens * num_kv_heads * head_dim, seed ^ 0x11, 0.7);
        let v_vals = prng_f32(total_tokens * num_kv_heads * head_dim, seed ^ 0x22, 0.7);
        for pos in 0..total_tokens {
            let phys = page_table[pos / page_size] as usize;
            let tip = pos % page_size;
            let slot_base = phys * bf16_layout.slot_bytes();
            for (is_v, src) in [(false, &k_vals), (true, &v_vals)] {
                let data_base = slot_base
                    + if is_v {
                        bf16_layout.v_offset(0) as usize
                    } else {
                        bf16_layout.k_offset(0) as usize
                    };
                for h in 0..num_kv_heads {
                    let vec_off = data_base + (tip * num_kv_heads + h) * head_dim * 2;
                    let src_off = (pos * num_kv_heads + h) * head_dim;
                    for d in 0..head_dim {
                        let bits = bf16_bits(src[src_off + d]).to_le_bytes();
                        pool_bytes[vec_off + d * 2] = bits[0];
                        pool_bytes[vec_off + d * 2 + 1] = bits[1];
                    }
                }
            }
        }
        let q = prng_f32(num_queries * num_q_heads * head_dim, seed ^ 1, 0.7);
        let r_q = prng_f32(num_queries * num_q_heads * d_rel, seed ^ 2, 0.7);
        let sinks = prng_f32(num_queries * num_q_heads, seed ^ 3, 0.4);
        let attn_gate = prng_f32(num_queries * num_q_heads * head_dim, seed ^ 4, 1.0);

        let tm_slice = is_tree.then(|| &tree_meta_8[..num_queries]);
        let tm_buf = tm_slice
            .map(|tm| {
                let flat: Vec<u32> = tm.iter().flat_map(|&(d, m)| [d, m]).collect();
                device.buffer_from_bytes(&u32_bytes(&flat)).map_err(gpu_err)
            })
            .transpose()?;

        let b_pool = device.buffer_from_bytes(&pool_bytes).map_err(gpu_err)?;
        let b_pt = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(gpu_err)?;
        let b_q = device.buffer_from_bytes(&f32_bytes(&q)).map_err(gpu_err)?;
        let b_rq = device
            .buffer_from_bytes(&f32_bytes(&r_q))
            .map_err(gpu_err)?;
        let b_sinks = device
            .buffer_from_bytes(&f32_bytes(&sinks))
            .map_err(gpu_err)?;
        let b_gate = device
            .buffer_from_bytes(&f32_bytes(&attn_gate))
            .map_err(gpu_err)?;
        let b_out = device.buffer(q.len() * 4).map_err(gpu_err)?;

        let launch = RelPosPagedAttentionLaunch {
            num_queries,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            window_size,
            layout: bf16_layout,
            attn_layer: 0,
            pool: &b_pool,
            page_table: &b_pt,
            max_pages: num_pages,
            q: &b_q,
            f32_batch_kv: None,
            qk_clip: None,
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &b_rq,
                rel_proj: &rel_proj_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: None,
                clip_scale: None,
            }),
            sinks: Some(&b_sinks),
            attn_gate: Some(&b_gate),
            log_scale,
            out: &b_out,
        };

        let enc = device.encode().map_err(gpu_err)?;
        encode_relpos_paged_attention_tensor_gqa_split_t16_opt(
            &enc,
            launch,
            scratch,
            tm_buf.as_ref(),
            Some(&rel_proj_t_buf),
        )
        .map_err(gpu_err)?;
        enc.finish().map_err(gpu_err)?;

        let ref_out = cpu_relpos_int8_attention(
            &q,
            &r_q,
            &rel_proj,
            &sinks,
            &attn_gate,
            &pool_bytes,
            &page_table,
            bf16_layout,
            num_q_heads,
            start_pos,
            window_size,
            tm_slice,
            d_rel,
            rel_extent,
            0.0,
        );
        let mut got = b_out.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("relpos_bf16_split_t16(q={num_queries},sp={start_pos},tree={is_tree})"),
            &ref_out,
            &mut got,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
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

// ---------------------------------------------------------------------------
// 5. draft_select_tree: GPU tree selection + lookup + marginal-cost pruning
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct CpuTreeResult {
    width: usize,
    tokens: Vec<u32>,
    parent: Vec<i32>,
    depths: Vec<u32>,
    anc_masks: Vec<u32>,
}

fn ref_depth_bucket(pos: usize) -> usize {
    match pos {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        _ => 5,
    }
}

fn ref_cal_estimate(slope: f32, intercepts: [f32; 7], q: f32, pos: usize) -> f32 {
    if !q.is_finite() || q <= 0.0 {
        return 0.0;
    }
    let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
    let logit_q = (qc / (1.0 - qc)).ln();
    let z = slope * logit_q + intercepts[pos.min(6)];
    1.0 / (1.0 + (-z).exp())
}

fn ref_log_softmax(scores: &[f32]) -> Vec<f32> {
    let max_val = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        return vec![-(scores.len() as f32).ln(); scores.len()];
    }
    let sum_exp: f32 = scores
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| (v - max_val).exp())
        .sum();
    let log_z = max_val + sum_exp.ln();
    scores
        .iter()
        .map(|&v| {
            if v.is_finite() {
                v - log_z
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

fn cpu_select_greedy_tree(
    desc: &DraftSelectTreeLaneDesc,
    cand: &[u32],
    unary: &[f32],
    pairs: &[f32],
) -> CpuTreeResult {
    #[derive(Clone, Debug)]
    struct Entry {
        cum_logp: f32,
        estimate: f32,
        seq: usize,
        parent_row: usize,
        slot: usize,
        cand_opt: Option<usize>,
        on_lookup: bool,
        token: u32,
    }
    impl PartialEq for Entry {
        fn eq(&self, other: &Self) -> bool {
            self.seq == other.seq
        }
    }
    impl Eq for Entry {}
    impl PartialOrd for Entry {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Entry {
        fn cmp(&self, other: &Self) -> Ordering {
            self.estimate
                .total_cmp(&other.estimate)
                .then_with(|| self.cum_logp.total_cmp(&other.cum_logp))
                .then_with(|| other.seq.cmp(&self.seq))
        }
    }

    let slots = desc.slots as usize;
    let top_k = desc.top_k as usize;
    let max_nodes = desc.max_nodes as usize;
    let lookup_valid = desc.lookup_match_tokens >= 3 && desc.lookup_len > 0;
    let lookup_len = desc.lookup_len as usize;
    let softcap = (desc.softcap > 0.0 && desc.softcap.is_finite()).then_some(desc.softcap);

    let mut scores = Vec::with_capacity(slots * top_k * top_k);
    for s in 0..slots {
        for p in 0..top_k {
            for c in 0..top_k {
                let u = unary[s * top_k + c];
                let pr = pairs[(s * top_k + p) * top_k + c];
                let sc = match softcap {
                    None => u + pr,
                    Some(cap) => match desc.softcap_mode {
                        DraftSelectSoftcapMode::BeforeCorrection => cap * (u / cap).tanh() + pr,
                        DraftSelectSoftcapMode::AfterCorrection => cap * ((u + pr) / cap).tanh(),
                    },
                };
                scores.push(sc);
            }
        }
    }

    let max_width = 1 + max_nodes;
    let mut raw_tokens = vec![desc.anchor];
    let mut raw_parent = vec![-1i32];
    let mut raw_depths = vec![0u32];
    let mut raw_estimates = vec![1.0f32];
    let mut heap = BinaryHeap::new();
    let mut seq = 0usize;

    let push_children = |heap: &mut BinaryHeap<Entry>,
                         seq: &mut usize,
                         parent_row: usize,
                         parent_cum_lp: f32,
                         parent_est: f32,
                         slot: usize,
                         parent_cand_opt: Option<usize>,
                         parent_on_lookup: bool| {
        let lookup_tok = (lookup_valid && parent_on_lookup && slot < lookup_len)
            .then(|| desc.lookup_tokens[slot]);
        if let (Some(parent_cand), true) = (parent_cand_opt, slot < slots && top_k > 0) {
            let row_off = (slot * top_k + parent_cand) * top_k;
            let row_scores = &scores[row_off..row_off + top_k];
            let lp = ref_log_softmax(row_scores);
            let mut ord: Vec<usize> = (0..top_k).collect();
            ord.sort_by(|&a, &b| {
                row_scores[b]
                    .total_cmp(&row_scores[a])
                    .then_with(|| a.cmp(&b))
            });
            let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
            let mut drawn: Vec<(u32, usize, f32, f32)> = Vec::new();
            let mut top_tok = None;
            for &k in &ord {
                if drawn.len() >= 4 {
                    break;
                }
                let clp = lp[k];
                let q = if clp.is_finite() { clp.exp() } else { 0.0 };
                if !q.is_finite() || q <= 0.0 {
                    break;
                }
                let tok = cand_slice[k];
                if drawn.iter().any(|c| c.0 == tok) {
                    continue;
                }
                if top_tok.is_none() {
                    top_tok = Some(tok);
                }
                let raw_p =
                    ref_cal_estimate(desc.calibration_slope, desc.calibration_intercepts, q, slot);
                let dr = raw_p;
                drawn.push((tok, k, dr, clp));
            }
            let mut left = 1.0f32;
            let mut joined: Option<(u32, f32)> = None;
            if let Some(ltok) = lookup_tok {
                let agr = if top_tok == Some(ltok) {
                    0
                } else if cand_slice.contains(&ltok) {
                    1
                } else {
                    2
                };
                let rl = desc.lookup_rates[ref_depth_bucket(slot)][agr];
                if drawn.iter().any(|c| c.0 == ltok) {
                    joined = Some((ltok, rl));
                } else if rl > 0.0 {
                    let own = rl.clamp(0.0, 1.0);
                    left = (1.0 - own).max(0.0);
                    let bound = parent_est * own;
                    let cis = cand_slice.iter().position(|&t| t == ltok);
                    let llp = own.max(1.0e-6).ln();
                    let clp = cis
                        .map(|k| lp[k])
                        .filter(|v| v.is_finite())
                        .map_or(llp, |v| v.max(llp));
                    let cum = parent_cum_lp + clp;
                    if cum.is_finite() && bound > 0.0 {
                        heap.push(Entry {
                            cum_logp: cum,
                            estimate: bound,
                            seq: *seq,
                            parent_row,
                            slot,
                            cand_opt: cis,
                            on_lookup: true,
                            token: ltok,
                        });
                        *seq += 1;
                    }
                }
            }
            if let Some((ltok, rl)) = joined {
                if let Some(pos) = drawn.iter().position(|c| c.0 == ltok) {
                    let eff = drawn[pos].2.max(rl);
                    if pos > 0 && eff > drawn[0].2 {
                        let item = drawn.remove(pos);
                        drawn.insert(0, item);
                    }
                }
            }
            for (tok, k, dr, clp) in drawn {
                let cap = left;
                let (eff_rate, eff_lp, on_lookup) = match joined {
                    Some((ltok, rl)) if tok == ltok => {
                        (dr.max(rl), clp.max(rl.max(1.0e-6).ln()), true)
                    }
                    _ => (dr, clp, false),
                };
                let own = eff_rate.clamp(0.0, cap);
                left = (left - own).max(0.0);
                let bound = parent_est * own;
                let cum = parent_cum_lp + eff_lp;
                if cum.is_finite() && bound > 0.0 {
                    heap.push(Entry {
                        cum_logp: cum,
                        estimate: bound,
                        seq: *seq,
                        parent_row,
                        slot,
                        cand_opt: Some(k),
                        on_lookup,
                        token: tok,
                    });
                    *seq += 1;
                }
            }
        } else if let Some(ltok) = lookup_tok {
            let (agr, cis) = if slot < slots && top_k > 0 {
                let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
                let pos = cand_slice.iter().position(|&t| t == ltok);
                let a = match pos {
                    Some(0) => 0,
                    Some(_) => 1,
                    None => 2,
                };
                (a, pos)
            } else {
                (3, None)
            };
            let own = desc.lookup_rates[ref_depth_bucket(slot)][agr].clamp(0.0, 1.0);
            let bound = parent_est * own;
            if bound > 0.0 {
                let cum = parent_cum_lp + own.max(1.0e-6).ln();
                heap.push(Entry {
                    cum_logp: cum,
                    estimate: bound,
                    seq: *seq,
                    parent_row,
                    slot,
                    cand_opt: cis,
                    on_lookup: true,
                    token: ltok,
                });
                *seq += 1;
            }
        }
    };

    push_children(&mut heap, &mut seq, 0, 0.0, 1.0, 0, Some(0), true);
    while raw_tokens.len() < max_width {
        let Some(top) = heap.pop() else {
            break;
        };
        let row = raw_tokens.len();
        let mono_est = top.estimate.min(*raw_estimates.last().unwrap());
        raw_tokens.push(top.token);
        raw_parent.push(top.parent_row as i32);
        raw_depths.push((top.slot + 1) as u32);
        raw_estimates.push(mono_est);
        push_children(
            &mut heap,
            &mut seq,
            row,
            top.cum_logp,
            mono_est,
            top.slot + 1,
            top.cand_opt,
            top.on_lookup,
        );
    }

    // Marginal-cost pruning matches the GPU zero-barrier SIMD ballot/ctz
    // contiguous prefix truncation (`w = min(w, ctz(~keep_mask))`).
    let mut w = raw_tokens.len();
    if desc.marginal_cost_floor > 0.0 && w > 1 {
        let floor = desc.marginal_cost_floor;
        let min_w = w.min(1 + (desc.min_nodes as usize).min(max_nodes));
        let mut keep_w = min_w;
        while keep_w < w && raw_estimates[keep_w].is_finite() && raw_estimates[keep_w] >= floor {
            keep_w += 1;
        }
        w = keep_w;
    }

    // Spine-first canonicalization matching `nn_draft_select_tree.metal`:
    // select the deepest highest-estimate leaf, place its root->leaf spine
    // first, then append all remaining surviving raw rows in order.
    let max_d = raw_depths[..w].iter().copied().max().unwrap_or(0);
    let best_leaf = (0..w)
        .filter(|&r| raw_depths[r] == max_d)
        .max_by(|&a, &b| {
            raw_estimates[a]
                .total_cmp(&raw_estimates[b])
                .then_with(|| b.cmp(&a))
        })
        .unwrap_or(0);

    let mut spine = Vec::new();
    let mut cur = best_leaf as i32;
    while cur >= 0 {
        spine.push(cur as usize);
        cur = raw_parent[cur as usize];
    }
    spine.reverse();

    let mut order = Vec::with_capacity(w);
    let mut in_spine = vec![false; w];
    for &r in &spine {
        order.push(r);
        in_spine[r] = true;
    }
    for (r, &already_in_spine) in in_spine.iter().enumerate() {
        if !already_in_spine {
            order.push(r);
        }
    }
    let mut old_to_new = vec![0usize; w];
    for (ni, &old) in order.iter().enumerate() {
        old_to_new[old] = ni;
    }

    let mut tokens = Vec::with_capacity(w);
    let mut parent = Vec::with_capacity(w);
    let mut depths = Vec::with_capacity(w);
    let mut anc_masks = Vec::with_capacity(w);
    for (ni, &old) in order.iter().enumerate() {
        tokens.push(raw_tokens[old]);
        depths.push(raw_depths[old]);
        let op = raw_parent[old];
        if op < 0 {
            parent.push(-1);
            anc_masks.push(1u32 << ni);
        } else {
            let np = old_to_new[op as usize];
            parent.push(np as i32);
            anc_masks.push(anc_masks[np] | (1u32 << ni));
        }
    }

    CpuTreeResult {
        width: tokens.len(),
        tokens,
        parent,
        depths,
        anc_masks,
    }
}

pub(super) fn verify_draft_select_tree(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    let kernels = required_draft_select_tree_kernels();
    let device = open_device(&kernels)?;
    if !device.supports_draft_select_tree() {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: 0.0,
            tol_rel: 0.0,
        });
    }

    let slots = 7usize;
    let top_k = 16usize;
    let lanes = 3usize;
    let intercepts = [0.0, -0.08, -0.15, -0.20, -0.24, -0.28, -0.30];
    let lookup_rates: [[f32; DRAFT_SELECT_LOOKUP_AGREEMENTS]; DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS] = [
        [0.92, 0.72, 0.55, 0.50],
        [0.88, 0.65, 0.48, 0.45],
        [0.84, 0.60, 0.42, 0.40],
        [0.80, 0.55, 0.38, 0.36],
        [0.75, 0.50, 0.35, 0.33],
        [0.70, 0.46, 0.30, 0.28],
    ];

    let mut all_ids = Vec::with_capacity(lanes * slots * top_k);
    let mut all_unary = Vec::with_capacity(lanes * slots * top_k);
    let mut all_pairs = Vec::with_capacity(lanes * slots * top_k * top_k);
    let mut descs = Vec::with_capacity(lanes);
    let mut expected = Vec::with_capacity(lanes);

    for lane in 0..lanes {
        let mut ids = Vec::with_capacity(slots * top_k);
        for s in 0..slots {
            for k in 0..top_k {
                ids.push((lane as u32 + 1) * 1000 + (s as u32) * 32 + (k as u32));
            }
        }
        let unary: Vec<f32> = prng_f32(slots * top_k, 0xF100 + lane as u64, 0.55)
            .into_iter()
            .enumerate()
            .map(|(i, v)| 4.0 + v - (i % top_k) as f32 * 0.42)
            .collect();
        let pairs = prng_f32(slots * top_k * top_k, 0xF200 + lane as u64, 0.5);

        let mut desc =
            DraftSelectTreeLaneDesc::greedy(42 + lane as u32, 15, slots, top_k, 0.95, intercepts);
        if lane == 0 {
            // Greedy with active marginal-cost pruning (retaining >= 4 non-root nodes).
            desc = desc.with_marginal_cost_pruning(0.18, 4);
        } else if lane == 1 {
            // Softcap before correction + lookup chain + moderate pruning floor.
            let mut ltoks = vec![ids[0], ids[top_k + 1], 77701, ids[3 * top_k], 77702];
            ltoks.extend(77800..77807);
            desc = desc
                .with_softcap(Some(30.0), DraftSelectSoftcapMode::BeforeCorrection)
                .with_lookup(10, &ltoks, lookup_rates)
                .with_marginal_cost_pruning(0.10, 7);
        } else {
            // Unpruned greedy + lookup chain extending beyond drafter slots.
            let mut ltoks = vec![ids[0], ids[top_k], ids[2 * top_k], 88801, 88802, 88803];
            ltoks.extend(88900..88906);
            desc = desc.with_lookup(12, &ltoks, lookup_rates);
        }

        expected.push(cpu_select_greedy_tree(&desc, &ids, &unary, &pairs));
        all_ids.extend_from_slice(&ids);
        all_unary.extend_from_slice(&unary);
        all_pairs.extend_from_slice(&pairs);
        descs.push(desc);
    }

    let b_ids = device
        .buffer_from_bytes(&u32_bytes(&all_ids))
        .map_err(gpu_err)?;
    let b_unary = device
        .buffer_from_bytes(&f32_bytes(&all_unary))
        .map_err(gpu_err)?;
    let b_pairs = device
        .buffer_from_bytes(&f32_bytes(&all_pairs))
        .map_err(gpu_err)?;
    let mut workspace = DraftSelectTreeWorkspace::new(&device, lanes).map_err(gpu_err)?;
    workspace.write_lane_descs(&descs).map_err(gpu_err)?;

    let shape = DraftSelectTreeShape::new(lanes, slots, top_k, false).map_err(gpu_err)?;
    let enc = device.encode().map_err(gpu_err)?;
    encode_draft_select_tree(&enc, shape, workspace.buffers(&b_ids, &b_unary, &b_pairs))
        .map_err(gpu_err)?;
    enc.finish().map_err(gpu_err)?;

    let got_widths = read_u32_vec(&workspace.verify_width.read_bytes());
    let mut got_tokens = read_u32_vec(&workspace.verify_tokens.read_bytes());
    let got_parent = read_i32_vec(&workspace.verify_parent.read_bytes());
    let got_depths = read_u32_vec(&workspace.verify_depths.read_bytes());
    let got_masks = read_u32_vec(&workspace.verify_anc_masks.read_bytes());

    if inject_perturbation && !got_tokens.is_empty() {
        got_tokens[0] ^= 0x1;
    }

    for (lane, exp) in expected.iter().enumerate() {
        let base = lane * DRAFT_SELECT_MAX_WIDTH;
        let w = got_widths[lane] as usize;
        if w != exp.width {
            return Err(format!(
                "draft_select_tree lane {lane}: width mismatch (ref={}, got={w})",
                exp.width
            ));
        }
        for i in 0..w {
            if got_tokens[base + i] != exp.tokens[i] {
                return Err(format!(
                    "draft_select_tree lane {lane} row {i}: token mismatch (ref={}, got={})",
                    exp.tokens[i],
                    got_tokens[base + i]
                ));
            }
            if got_parent[base + i] != exp.parent[i] {
                return Err(format!(
                    "draft_select_tree lane {lane} row {i}: parent mismatch (ref={}, got={})",
                    exp.parent[i],
                    got_parent[base + i]
                ));
            }
            if got_depths[base + i] != exp.depths[i] {
                return Err(format!(
                    "draft_select_tree lane {lane} row {i}: depth mismatch (ref={}, got={})",
                    exp.depths[i],
                    got_depths[base + i]
                ));
            }
            if got_masks[base + i] != exp.anc_masks[i] {
                return Err(format!(
                    "draft_select_tree lane {lane} row {i}: anc_mask mismatch (ref={:#x}, got={:#x})",
                    exp.anc_masks[i],
                    got_masks[base + i]
                ));
            }
        }
    }

    Ok(SuiteOutcome::Passed {
        cases: lanes,
        max_abs: 0.0,
        max_rel: 0.0,
        tol_abs: 0.0,
        tol_rel: 0.0,
    })
}

// ---------------------------------------------------------------------------
// 2b. `Bf16` KV `HD = 256` causal prefill attention with a pre-quantized `INT8` `K`
//     workspace (unsplit + Split-KV) and the inline-quant path (part of suite 2)
// ---------------------------------------------------------------------------

/// Tolerance for `INT8` `QK^T` (`Q` and `K` quantized per row to `[-127, 127]`)
/// against an FP64 reference.
const TOL_BF16_PREQUANT_ATTN: f32 = 2.0e-2;

/// FP64 causal paged attention over the pool's stored `K`/`V` (`key <= offset + qi`).
fn cpu_paged_causal_attention(
    q: &[f32],
    pool_bytes: &[u8],
    page_table: &[u32],
    layout: KvPoolLayout,
    num_heads: usize,
    offset: usize,
    tokens: usize,
) -> Vec<f32> {
    let hd = layout.head_dim;
    let gqa = num_heads / layout.kv_heads;
    let scale = (hd as f64).sqrt().recip();
    let total_kv = offset + tokens;
    let read = |pos: usize, kvh: usize, is_v: bool| {
        let phys = page_table[pos / layout.page_size] as usize;
        dequant_page_vec(pool_bytes, layout, phys, pos % layout.page_size, kvh, is_v)
    };
    let mut out = vec![0.0f32; tokens * num_heads * hd];
    for kvh in 0..layout.kv_heads {
        let keys: Vec<Vec<f64>> = (0..total_kv).map(|pos| read(pos, kvh, false)).collect();
        let values: Vec<Vec<f64>> = (0..total_kv).map(|pos| read(pos, kvh, true)).collect();
        for qi in 0..tokens {
            for h in kvh * gqa..(kvh + 1) * gqa {
                let q_off = (qi * num_heads + h) * hd;
                let visible = offset + qi + 1;
                let scores: Vec<f64> = keys[..visible]
                    .iter()
                    .map(|k| {
                        let dot: f64 = (0..hd).map(|d| f64::from(q[q_off + d]) * k[d]).sum();
                        dot * scale
                    })
                    .collect();
                let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0f64;
                let mut acc = vec![0.0f64; hd];
                for (s, v) in scores.iter().zip(&values[..visible]) {
                    let w = (s - max_s).exp();
                    sum += w;
                    for (a, &vd) in acc.iter_mut().zip(v) {
                        *a += w * vd;
                    }
                }
                for (d, a) in acc.iter().enumerate() {
                    out[q_off + d] = (a / sum) as f32;
                }
            }
        }
    }
    out
}

/// Verify `(KvFormat::Bf16, HD = 256)` causal prefill attention on the three
/// shipped paths: unsplit with the pre-quantized `K` workspace
/// (`attention_prefill_tensor_paged_prequant_hd256_bf16`), unsplit with inline
/// `K` quantization (`attention_prefill_tensor_paged_hd256_bf16`, no workspace),
/// and Split-KV over the pre-quantized workspace
/// (`attention_prefill_tensor_paged_split_prequant_hd256_bf16` + combine).
///
/// Reference: FP64 softmax over the stored BF16 `K`/`V`. `Q` and `K` are
/// quantized per row to `INT8` for `QK^T`, so the tolerance is
/// [`TOL_BF16_PREQUANT_ATTN`]. Returns `(cases, max_abs, max_rel)`.
fn verify_bf16_hd256_prefill_attn(
    device: &metal::nn::Device,
    inject_perturbation: bool,
) -> Result<(usize, f32, f32), String> {
    const TOL_ABS: f32 = TOL_BF16_PREQUANT_ATTN;
    const TOL_REL: f32 = TOL_BF16_PREQUANT_ATTN;

    let num_heads = 8usize;
    let kv_heads = 2usize;
    let head_dim = 256usize;
    let page_size = 32usize;
    let layout =
        KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kv_heads, head_dim).map_err(gpu_err)?;

    // (label, offset, tokens, route): `Prequant` / `Inline` force the unsplit kernel,
    // `Split` must be routed to the pre-quantized Split-KV kernel.
    #[derive(Clone, Copy, PartialEq)]
    enum Route {
        Prequant,
        Inline,
        Split,
    }
    let cases: [(&str, usize, usize, Route); 5] = [
        ("unsplit_prequant", 0, 96, Route::Prequant),
        ("unsplit_prequant_tail", 1_000, 203, Route::Prequant),
        ("unsplit_inline_quant", 0, 96, Route::Inline),
        ("split_prequant", 2_048, 40, Route::Split),
        ("split_prequant_tail", 3_001, 77, Route::Split),
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases_run = 0usize;
    let mut inject = inject_perturbation;
    for (label, offset, tokens, route) in cases {
        let total_kv = offset + tokens;
        let num_pages = total_kv.div_ceil(page_size);
        let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
        let seed = (offset * 31 + tokens) as u64;
        let q = prng_f32(tokens * num_heads * head_dim, 0xD100 ^ seed, 0.5);
        let k = prng_f32(total_kv * kv_heads * head_dim, 0xD200 ^ seed, 0.6);
        let v = prng_f32(total_kv * kv_heads * head_dim, 0xD300 ^ seed, 0.6);
        let shape = AttentionShape {
            tokens,
            qheads: num_heads,
            kv_heads,
            head_dim,
            offset,
            capacity: num_pages * page_size,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let routed_split = uses_attention_prefill_tensor_paged_split(layout, shape);
        let routed_prequant = uses_attention_prefill_tensor_paged_split_prequant(layout, shape);
        if (route == Route::Split) != routed_split || (route == Route::Split && !routed_prequant) {
            return Err(format!(
                "{label}: routing mismatch (split={routed_split}, prequant={routed_prequant})"
            ));
        }

        let b_pool = device
            .buffer(num_pages * layout.slot_bytes())
            .map_err(gpu_err)?;
        let b_pt = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(gpu_err)?;
        let b_q = device.buffer_from_bytes(&f32_bytes(&q)).map_err(gpu_err)?;
        let b_k = device.buffer_from_bytes(&f32_bytes(&k)).map_err(gpu_err)?;
        let b_v = device.buffer_from_bytes(&f32_bytes(&v)).map_err(gpu_err)?;
        let b_out = device
            .buffer(tokens * num_heads * head_dim * 4)
            .map_err(gpu_err)?;
        let (partial_bytes, meta_bytes) = if routed_split {
            let plan = tensor_split_attn_plan(layout, shape).map_err(gpu_err)?;
            (plan.partial_bytes, plan.meta_bytes)
        } else {
            (16, 16)
        };
        let b_partial = device.buffer(partial_bytes).map_err(gpu_err)?;
        let b_meta = device.buffer(meta_bytes).map_err(gpu_err)?;
        let b_ws = device.buffer(8 * 1024 * 1024).map_err(gpu_err)?;

        let enc = device.encode().map_err(gpu_err)?;
        encode_rope_k_paged(
            &enc, layout, 0, &b_k, 0, &b_pool, &b_pt, total_kv, 0, 64, 0, 10_000.0,
        )
        .map_err(gpu_err)?;
        encode_cache_write_v_paged(&enc, layout, 0, &b_v, 0, &b_pool, &b_pt, total_kv, 0)
            .map_err(gpu_err)?;
        match route {
            Route::Split => encode_attention_prefill_tensor_paged_split(
                &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta, &b_out,
            ),
            Route::Prequant => encode_attention_prefill_tensor_paged_with_scratch(
                &enc,
                layout,
                0,
                shape,
                &b_q,
                &b_pool,
                &b_pt,
                &b_out,
                Some(&b_ws),
            ),
            Route::Inline => encode_attention_prefill_tensor_paged_with_scratch(
                &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_out, None,
            ),
        }
        .map_err(gpu_err)?;
        enc.finish().map_err(gpu_err)?;

        let pool_bytes = b_pool.read_bytes();
        let ref_out = cpu_paged_causal_attention(
            &q,
            &pool_bytes,
            &page_table,
            layout,
            num_heads,
            offset,
            tokens,
        );
        let mut got = b_out.read_f32().map_err(gpu_err)?;
        let (a, r) = check_parity(
            &format!("bf16_hd256_prefill_attn_{label}(offset={offset},tokens={tokens})"),
            &ref_out,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject,
        )?;
        inject = false;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases_run += 1;
    }

    Ok((cases_run, worst_abs, worst_rel))
}

/// Verify speculative `draft_ahead` command-buffer tail kernels (`S6`):
/// `dflash_draft_ahead_prepare`, `dflash_capture_gather_indirect`,
/// `dflash_draft_context_kv_ring_ahead`, and indirect-shape
/// `encode_draft_attention_bf16_indirect` across greedy linear, greedy branched
/// tree (with ring wrap-around), stochastic tree rejection, EOS / `max_retained`
/// / `NoCandidates` flags, and an EOS/mismatch negative control.
pub(super) fn verify_dflash_draft_ahead_tree_and_linear(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1e-4;
    const TOL_REL: f32 = 1e-4;
    const SPEC_TREE_ALL_REJECTED: u32 = 0xFFFF_FFFF;
    const SPEC_TREE_NO_CANDIDATES: u32 = 0xFFFF_FFFE;
    const SAMPLER_ROW_STRIDE_U32: usize = 64;

    let kernels = [
        DRAFT_AHEAD_PREPARE_KERNEL,
        CAPTURE_GATHER_INDIRECT_KERNEL,
        CONTEXT_KV_RING_AHEAD_KERNEL,
        CONTEXT_KV_KERNEL,
        DRAFT_ATTENTION_KERNEL,
    ];
    let device = open_device(&kernels)?;
    let gpu_err = |e: metal::nn::GpuError| format!("gpu error: {e}");
    let df_err = |ctx: &str, e: metal::dflash::DflashError| format!("{ctx}: {e}");

    let num_lanes = 4usize;
    let max_commit_rows = 8usize;
    let block_size = 8usize;
    let window = 64usize;
    let qheads = 16usize;
    let kheads = 4usize;
    let head_dim = 128usize;
    let pairs = head_dim / 2;
    let hidden = 128usize;
    let capture_layers = 3usize;
    let vocab_size = 4096usize;
    let mask_token_id = 4000u32;
    let eos_ids = [2u32, 3u32];

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // 4 lanes in one heterogeneous batch:
    // - Lane 0: greedy linear chain (`width=8`, `snap_pos=12`), accepts 4 tokens -> `kept=4`, `next=777`
    // - Lane 1: greedy branched tree (`width=8`, `snap_pos=62` -> wraps window=64!), accepts `0 -> 3 -> 5` -> `kept=3`, `next=888`
    // - Lane 2: stochastic tree (`width=8`, `snap_pos=20`), `AcceptedChild(2)` -> `RejectedBonus(tok[4])` -> `RejectedBonus(999)` -> `kept=3`, `next=999`
    // - Lane 3: greedy linear hitting EOS (`2`) at step 1 -> `kept=2`, `next=2`, `aborted=1`
    let mut verify_tokens = vec![0u32; num_lanes * DRAFT_AHEAD_MAX_WIDTH];
    let mut verify_parent = vec![-1i32; num_lanes * DRAFT_AHEAD_MAX_WIDTH];
    let verify_width = vec![8u32; num_lanes];
    let snap_positions = [12usize, 62, 20, 10];
    let verify_row_offsets = [0usize, 8, 16, 24];

    // Lane 0: linear `[100, 101, 102, 103, 104, 105, 106, 107]`
    for r in 0..8 {
        verify_tokens[r] = 100 + r as u32;
        verify_parent[r] = r as i32 - 1;
    }
    // Lane 1: branched tree (0 -> 1 -> 2, 0 -> 3 -> 5 -> 6, 3 -> 4, 5 -> 7)
    let l1_toks = [200u32, 201, 202, 203, 204, 205, 206, 207];
    let l1_pars = [-1i32, 0, 1, 0, 3, 3, 5, 5];
    verify_tokens[16..24].copy_from_slice(&l1_toks);
    verify_parent[16..24].copy_from_slice(&l1_pars);
    // Lane 2: stochastic branched tree (0 -> 1, 0 -> 2 -> 4 -> 6, 2 -> 3, 4 -> 5, 6 -> 7)
    let l2_toks = [300u32, 301, 302, 303, 304, 305, 306, 307];
    let l2_pars = [-1i32, 0, 0, 2, 2, 4, 4, 6];
    verify_tokens[32..40].copy_from_slice(&l2_toks);
    verify_parent[32..40].copy_from_slice(&l2_pars);
    // Lane 3: linear `[400, 401, 402, ...]`
    for r in 0..8 {
        verify_tokens[48 + r] = 400 + r as u32;
        verify_parent[48 + r] = r as i32 - 1;
    }

    let make_sampler_bufs = |chosen_vals: &[u32],
                             valid_vals: &[u32],
                             acc_vals: Option<&[u32]>|
     -> Result<(Buffer, Buffer, Option<Buffer>), String> {
        let mut c_words = vec![0u32; max_commit_rows * SAMPLER_ROW_STRIDE_U32];
        let mut v_words = vec![0u32; max_commit_rows * SAMPLER_ROW_STRIDE_U32];
        for r in 0..chosen_vals.len() {
            c_words[r * SAMPLER_ROW_STRIDE_U32] = chosen_vals[r];
            v_words[r * SAMPLER_ROW_STRIDE_U32] = valid_vals[r];
        }
        let c_buf = device
            .buffer_from_bytes(&u32_bytes(&c_words))
            .map_err(gpu_err)?;
        let v_buf = device
            .buffer_from_bytes(&u32_bytes(&v_words))
            .map_err(gpu_err)?;
        let a_buf = if let Some(av) = acc_vals {
            let mut a_words =
                vec![SPEC_TREE_ALL_REJECTED; max_commit_rows * SAMPLER_ROW_STRIDE_U32];
            for r in 0..av.len() {
                a_words[r * SAMPLER_ROW_STRIDE_U32] = av[r];
            }
            Some(
                device
                    .buffer_from_bytes(&u32_bytes(&a_words))
                    .map_err(gpu_err)?,
            )
        } else {
            None
        };
        Ok((c_buf, v_buf, a_buf))
    };

    // Lane 0 chosen: row0->101, row1->102, row2->103, row3->777 (bonus)
    // Negative control: inject EOS (`2`) into row 1 on lane 0 so GPU aborts early while
    // expected host trajectory expects `kept=4, next=777, aborted=0`.
    let mut l0_chosen = [101u32, 102, 103, 777, 0, 0, 0, 0];
    if inject_perturbation {
        l0_chosen[1] = eos_ids[0];
    }
    let (l0_c, l0_v, _) = make_sampler_bufs(&l0_chosen, &[1; 8], None)?;
    // Lane 1 chosen: row0->203 (child 3), row3->205 (child 5), row5->888 (bonus)
    let (l1_c, l1_v, _) = make_sampler_bufs(&[203, 9, 9, 205, 9, 888, 9, 9], &[1; 8], None)?;
    // Lane 2 stochastic: row0->AcceptedChild(2), row2->RejectedBonus(304 -> matches child 4!),
    // row4->RejectedBonus(999 -> stop)
    let (l2_c, l2_v, l2_a) = make_sampler_bufs(
        &[0, 0, 304, 0, 999, 0, 0, 0],
        &[1; 8],
        Some(&[
            2,
            SPEC_TREE_ALL_REJECTED,
            SPEC_TREE_ALL_REJECTED,
            SPEC_TREE_ALL_REJECTED,
            SPEC_TREE_ALL_REJECTED,
            SPEC_TREE_ALL_REJECTED,
            SPEC_TREE_ALL_REJECTED,
            SPEC_TREE_ALL_REJECTED,
        ]),
    )?;
    // Lane 3: row0->401 (child 1), row1->2 (EOS -> stop with kept=2, aborted=1)
    let (l3_c, l3_v, _) = make_sampler_bufs(&[401, 2, 403, 404, 0, 0, 0, 0], &[1; 8], None)?;

    let rope_inv_freq: Vec<f32> = (0..pairs)
        .map(|p| 1_000_000.0f32.powf(-(2.0 * p as f32) / head_dim as f32))
        .collect();

    let vtok_buf = device
        .buffer_from_bytes(&u32_bytes(&verify_tokens))
        .map_err(gpu_err)?;
    let vpar_bytes: Vec<u8> = verify_parent.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vpar_buf = device.buffer_from_bytes(&vpar_bytes).map_err(gpu_err)?;
    let vw_buf = device
        .buffer_from_bytes(&u32_bytes(&verify_width))
        .map_err(gpu_err)?;
    let inv_freq_buf = device
        .buffer_from_bytes(&f32_bytes(&rope_inv_freq))
        .map_err(gpu_err)?;

    let meta_buf = device
        .buffer(num_lanes * DRAFT_AHEAD_LANE_META_BYTES)
        .map_err(gpu_err)?;
    let draft_tokens_buf = device.buffer(num_lanes * block_size * 4).map_err(gpu_err)?;
    let commit_cos_buf = device
        .buffer(num_lanes * max_commit_rows * pairs * 4)
        .map_err(gpu_err)?;
    let commit_sin_buf = device
        .buffer(num_lanes * max_commit_rows * pairs * 4)
        .map_err(gpu_err)?;
    let draft_cos_buf = device
        .buffer(num_lanes * block_size * pairs * 4)
        .map_err(gpu_err)?;
    let draft_sin_buf = device
        .buffer(num_lanes * block_size * pairs * 4)
        .map_err(gpu_err)?;

    // Target capture slots (`3` layers x `[32, 128]`) for indirect gather parity.
    let target_total_rows = 32usize;
    let mut cap_slot_data = Vec::with_capacity(capture_layers);
    let mut cap_slot_bufs = Vec::with_capacity(capture_layers);
    for layer in 0..capture_layers {
        let data = prng_f32(target_total_rows * hidden, 0xA600 + layer as u64, 0.5);
        cap_slot_bufs.push(
            device
                .buffer_from_bytes(&f32_bytes(&data))
                .map_err(gpu_err)?,
        );
        cap_slot_data.push(data);
    }
    let gather_out_buf = device
        .buffer(num_lanes * max_commit_rows * capture_layers * hidden * 4)
        .map_err(gpu_err)?;

    // KV ring commit + indirect attention inputs.
    let kv_dim = kheads * head_dim;
    let qkv_width = 2 * kv_dim;
    let qkv_data = prng_f32(num_lanes * max_commit_rows * qkv_width, 0xA610, 0.3);
    let qkv_buf = device
        .buffer_from_bytes(&f32_bytes(&qkv_data))
        .map_err(gpu_err)?;
    let key_norm_u16: Vec<u16> = prng_f32(head_dim, 0xA611, 0.15)
        .into_iter()
        .map(|v| bf16_bits(1.0 + v))
        .collect();
    let key_norm_buf = device
        .buffer_from_bytes(&u16_bytes(&key_norm_u16))
        .map_err(gpu_err)?;

    let ring_elems = window * kheads * head_dim;
    let mut ref_k_rings = Vec::with_capacity(num_lanes);
    let mut ref_v_rings = Vec::with_capacity(num_lanes);
    let mut ahead_k_rings = Vec::with_capacity(num_lanes);
    let mut ahead_v_rings = Vec::with_capacity(num_lanes);
    let mut q_bufs = Vec::with_capacity(num_lanes);
    let mut bk_bufs = Vec::with_capacity(num_lanes);
    let mut bv_bufs = Vec::with_capacity(num_lanes);
    let mut ref_attn_outs = Vec::with_capacity(num_lanes);
    let mut ahead_attn_outs = Vec::with_capacity(num_lanes);

    for l in 0..num_lanes {
        let init_k: Vec<u16> = prng_f32(ring_elems, 0xA620 + l as u64, 0.25)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let init_v: Vec<u16> = prng_f32(ring_elems, 0xA630 + l as u64, 0.25)
            .into_iter()
            .map(bf16_bits)
            .collect();
        ref_k_rings.push(
            device
                .buffer_from_bytes(&u16_bytes(&init_k))
                .map_err(gpu_err)?,
        );
        ref_v_rings.push(
            device
                .buffer_from_bytes(&u16_bytes(&init_v))
                .map_err(gpu_err)?,
        );
        ahead_k_rings.push(
            device
                .buffer_from_bytes(&u16_bytes(&init_k))
                .map_err(gpu_err)?,
        );
        ahead_v_rings.push(
            device
                .buffer_from_bytes(&u16_bytes(&init_v))
                .map_err(gpu_err)?,
        );

        let q_data = prng_f32(block_size * qheads * head_dim, 0xA640 + l as u64, 0.3);
        let bk_data = prng_f32(block_size * kv_dim, 0xA650 + l as u64, 0.3);
        let bv_data = prng_f32(block_size * kv_dim, 0xA660 + l as u64, 0.3);
        q_bufs.push(
            device
                .buffer_from_bytes(&f32_bytes(&q_data))
                .map_err(gpu_err)?,
        );
        bk_bufs.push(
            device
                .buffer_from_bytes(&f32_bytes(&bk_data))
                .map_err(gpu_err)?,
        );
        bv_bufs.push(
            device
                .buffer_from_bytes(&f32_bytes(&bv_data))
                .map_err(gpu_err)?,
        );
        ref_attn_outs.push(
            device
                .buffer(block_size * qheads * head_dim * 4)
                .map_err(gpu_err)?,
        );
        ahead_attn_outs.push(
            device
                .buffer(block_size * qheads * head_dim * 4)
                .map_err(gpu_err)?,
        );
    }

    // Encode `draft_ahead` pipeline into an async tail CB (`commit_async` -> `wait_idle`).
    let lane_cfgs = [
        DraftAheadLaneConfig {
            fixed_width: 8,
            max_retained: 16,
            snap_pos: snap_positions[0],
            verify_row_offset: verify_row_offsets[0],
            verify_token_offset: 0,
            is_stochastic: false,
            is_tree: false,
            ignore_eos: false,
            sampler_chosen: &l0_c,
            sampler_valid: &l0_v,
            sampler_accepted: None,
        },
        DraftAheadLaneConfig {
            fixed_width: 8,
            max_retained: 16,
            snap_pos: snap_positions[1],
            verify_row_offset: verify_row_offsets[1],
            verify_token_offset: 16,
            is_stochastic: false,
            is_tree: true,
            ignore_eos: false,
            sampler_chosen: &l1_c,
            sampler_valid: &l1_v,
            sampler_accepted: None,
        },
        DraftAheadLaneConfig {
            fixed_width: 8,
            max_retained: 16,
            snap_pos: snap_positions[2],
            verify_row_offset: verify_row_offsets[2],
            verify_token_offset: 32,
            is_stochastic: true,
            is_tree: true,
            ignore_eos: false,
            sampler_chosen: &l2_c,
            sampler_valid: &l2_v,
            sampler_accepted: l2_a.as_ref(),
        },
        DraftAheadLaneConfig {
            fixed_width: 8,
            max_retained: 16,
            snap_pos: snap_positions[3],
            verify_row_offset: verify_row_offsets[3],
            verify_token_offset: 48,
            is_stochastic: false,
            is_tree: false,
            ignore_eos: false,
            sampler_chosen: &l3_c,
            sampler_valid: &l3_v,
            sampler_accepted: None,
        },
    ];

    let enc = device.encode().map_err(gpu_err)?;
    encode_draft_ahead_prepare(
        &enc,
        &lane_cfgs,
        DraftAheadPrepareParams {
            block_size,
            max_commit_rows,
            sliding_window: window,
            kv_heads: kheads,
            rope_pairs: pairs,
            mask_token_id,
            vocab_size,
            eos_ids: &eos_ids,
        },
        &vtok_buf,
        Some(&vpar_buf),
        &vw_buf,
        &inv_freq_buf,
        &meta_buf,
        &draft_tokens_buf,
        &commit_cos_buf,
        &commit_sin_buf,
        &draft_cos_buf,
        &draft_sin_buf,
    )
    .map_err(|e| df_err("prepare", e))?;

    for (slot_idx, slot) in cap_slot_bufs.iter().enumerate() {
        encode_capture_gather_indirect(
            &enc,
            num_lanes,
            max_commit_rows,
            hidden,
            slot_idx * hidden,
            capture_layers,
            target_total_rows,
            slot,
            &gather_out_buf,
            &meta_buf,
        )
        .map_err(|e| df_err("gather_indirect", e))?;
    }

    let ahead_k_refs: Vec<&Buffer> = ahead_k_rings.iter().collect();
    let ahead_v_refs: Vec<&Buffer> = ahead_v_rings.iter().collect();
    encode_draft_context_kv_ring_ahead(
        &enc,
        num_lanes,
        max_commit_rows,
        kheads,
        head_dim,
        0,
        kv_dim,
        qkv_width,
        window,
        &key_norm_buf,
        &commit_cos_buf,
        &commit_sin_buf,
        &qkv_buf,
        &meta_buf,
        &ahead_k_refs,
        &ahead_v_refs,
    )
    .map_err(|e| df_err("kv_ring_ahead", e))?;

    for l in 0..num_lanes {
        let lower_ctx = snap_positions[l].min(window);
        let shape =
            DraftAttentionShape::new(block_size, qheads, kheads, head_dim, window, lower_ctx)
                .map_err(|e| df_err("attn_shape_indirect", e))?;
        encode_draft_attention_bf16_indirect(
            &enc,
            shape,
            &meta_buf,
            l,
            &q_bufs[l],
            &ahead_k_rings[l],
            &ahead_v_rings[l],
            &bk_bufs[l],
            &bv_bufs[l],
            &ahead_attn_outs[l],
        )
        .map_err(|e| df_err("attn_indirect", e))?;
    }

    let ticket = enc.commit_async().map_err(gpu_err)?;
    ticket.wait_idle().map_err(gpu_err)?;

    // Expected ground-truth trajectories per lane.
    let expected: [(usize, u32, u32, &[u32]); 4] = [
        (4, 777, 0, &[0, 1, 2, 3]),
        (3, 888, 0, &[8, 11, 13]),
        (3, 999, 0, &[16, 18, 20]),
        (2, 2, 1, &[24, 25]),
    ];

    // 1. Verify `DraftAheadLaneMeta`, `draft_tokens_out`, and RoPE tables.
    let draft_toks = draft_tokens_buf.read_u32().map_err(gpu_err)?;
    let got_commit_cos = commit_cos_buf.read_f32().map_err(gpu_err)?;
    let got_commit_sin = commit_sin_buf.read_f32().map_err(gpu_err)?;
    let got_draft_cos = draft_cos_buf.read_f32().map_err(gpu_err)?;
    let got_draft_sin = draft_sin_buf.read_f32().map_err(gpu_err)?;

    for (l, &(exp_kept, exp_anchor, exp_abort, exp_rows)) in expected.iter().enumerate() {
        let meta = DraftAheadLaneMeta::read_from_buffer(&meta_buf, l)
            .map_err(|e| df_err("read_meta", e))?;
        let exp_cache_len = (snap_positions[l] + exp_kept) as u64;
        let exp_ctx_rows = (snap_positions[l] + exp_kept).min(window);
        if meta.kept_count != exp_kept
            || meta.next_anchor_token != exp_anchor
            || meta.aborted_or_eos != exp_abort
            || meta.draft_cache_length != exp_cache_len
            || meta.attn_shape_kheads != kheads
            || meta.attn_shape_context_rows != exp_ctx_rows
            || &meta.accepted_capture_rows[..exp_kept] != exp_rows
        {
            return Err(format!(
                "draft_ahead lane {l} meta mismatch: got (kept={}, anchor={}, abort={}, cache={}, ctx={}, rows={:?}), expected (kept={exp_kept}, anchor={exp_anchor}, abort={exp_abort}, cache={exp_cache_len}, ctx={exp_ctx_rows}, rows={exp_rows:?})",
                meta.kept_count,
                meta.next_anchor_token,
                meta.aborted_or_eos,
                meta.draft_cache_length,
                meta.attn_shape_context_rows,
                &meta.accepted_capture_rows[..meta.kept_count.min(DRAFT_AHEAD_MAX_WIDTH)],
            ));
        }

        // Check next-cycle input tokens `[exp_anchor, mask_id, ...]`.
        for b in 0..block_size {
            let want = if b == 0 { exp_anchor } else { mask_token_id };
            let got = draft_toks[l * block_size + b];
            if got != want {
                return Err(format!(
                    "draft_ahead lane {l} token[{b}] = {got}, expected {want}"
                ));
            }
        }

        // Check commit and draft RoPE tables.
        let mut exp_ccos = Vec::with_capacity(max_commit_rows * pairs);
        let mut exp_csin = Vec::with_capacity(max_commit_rows * pairs);
        for d in 0..max_commit_rows {
            let pos = (snap_positions[l] + d) as f32;
            for &inv_f in &rope_inv_freq {
                let (s, c) = (pos * inv_f).sin_cos();
                exp_ccos.push(c);
                exp_csin.push(s);
            }
        }
        let c_off = l * max_commit_rows * pairs;
        let mut got_cc = got_commit_cos[c_off..c_off + max_commit_rows * pairs].to_vec();
        let mut got_cs = got_commit_sin[c_off..c_off + max_commit_rows * pairs].to_vec();
        let (a1, r1) = check_parity(
            &format!("draft_ahead:lane{l}:commit_cos"),
            &exp_ccos,
            &mut got_cc,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        let (a2, r2) = check_parity(
            &format!("draft_ahead:lane{l}:commit_sin"),
            &exp_csin,
            &mut got_cs,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a1).max(a2);
        worst_rel = worst_rel.max(r1).max(r2);

        let mut exp_dcos = Vec::with_capacity(block_size * pairs);
        let mut exp_dsin = Vec::with_capacity(block_size * pairs);
        for b in 0..block_size {
            let pos = (snap_positions[l] + exp_kept + b) as f32;
            for &inv_f in &rope_inv_freq {
                let (s, c) = (pos * inv_f).sin_cos();
                exp_dcos.push(c);
                exp_dsin.push(s);
            }
        }
        let d_off = l * block_size * pairs;
        let mut got_dc = got_draft_cos[d_off..d_off + block_size * pairs].to_vec();
        let mut got_ds = got_draft_sin[d_off..d_off + block_size * pairs].to_vec();
        let (a3, r3) = check_parity(
            &format!("draft_ahead:lane{l}:draft_cos"),
            &exp_dcos,
            &mut got_dc,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        let (a4, r4) = check_parity(
            &format!("draft_ahead:lane{l}:draft_sin"),
            &exp_dsin,
            &mut got_ds,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a3).max(a4);
        worst_rel = worst_rel.max(r3).max(r4);
        cases += 1;
    }

    // 2. Verify `dflash_capture_gather_indirect` (exact accepted rows + zeroed tail rows).
    let mut got_gather = gather_out_buf.read_f32().map_err(gpu_err)?;
    let dst_stride = capture_layers * hidden;
    let mut exp_gather = vec![0.0f32; num_lanes * max_commit_rows * dst_stride];
    for (l, &(exp_kept, _, _, exp_rows)) in expected.iter().enumerate() {
        for (d, &src_row_u32) in exp_rows.iter().enumerate().take(exp_kept) {
            let dst_row = l * max_commit_rows + d;
            let src_row = src_row_u32 as usize;
            for slot_idx in 0..capture_layers {
                let src = &cap_slot_data[slot_idx][src_row * hidden..(src_row + 1) * hidden];
                let dst = &mut exp_gather[dst_row * dst_stride + slot_idx * hidden
                    ..dst_row * dst_stride + (slot_idx + 1) * hidden];
                dst.copy_from_slice(src);
            }
        }
    }
    let (ga, gr) = check_parity(
        "draft_ahead:capture_gather_indirect",
        &exp_gather,
        &mut got_gather,
        TOL_ABS,
        TOL_REL,
        false,
    )?;
    worst_abs = worst_abs.max(ga);
    worst_rel = worst_rel.max(gr);
    cases += 1;

    // 3. Run host-driven reference KV ring commit + `encode_draft_attention_bf16` and compare
    //    both ring contents (bit-for-bit!) and attention outputs (`< 1e-4`).
    let ref_enc = device.encode().map_err(gpu_err)?;
    for (l, &(exp_kept, _, _, _)) in expected.iter().enumerate() {
        let qkv_view = device
            .buffer_view(
                &qkv_buf,
                l * max_commit_rows * qkv_width * 4,
                exp_kept * qkv_width * 4,
            )
            .map_err(gpu_err)?;
        let cos_view = device
            .buffer_view(
                &commit_cos_buf,
                l * max_commit_rows * pairs * 4,
                exp_kept * pairs * 4,
            )
            .map_err(gpu_err)?;
        let sin_view = device
            .buffer_view(
                &commit_sin_buf,
                l * max_commit_rows * pairs * 4,
                exp_kept * pairs * 4,
            )
            .map_err(gpu_err)?;
        let commit_shape = DraftAttentionShape::new(
            exp_kept,
            qheads,
            kheads,
            head_dim,
            window,
            snap_positions[l].min(window),
        )
        .map_err(|e| df_err("ref_commit_shape", e))?;
        encode_draft_context_kv_ring_bf16(
            &ref_enc,
            commit_shape,
            &key_norm_buf,
            &cos_view,
            &sin_view,
            &qkv_view,
            &ref_k_rings[l],
            &ref_v_rings[l],
            0,
            kv_dim,
            qkv_width,
            snap_positions[l] as u64,
        )
        .map_err(|e| df_err("ref_kv_ring", e))?;

        let post_ctx = (snap_positions[l] + exp_kept).min(window);
        let attn_shape =
            DraftAttentionShape::new(block_size, qheads, kheads, head_dim, window, post_ctx)
                .map_err(|e| df_err("ref_attn_shape", e))?;
        encode_draft_attention_bf16(
            &ref_enc,
            attn_shape,
            &q_bufs[l],
            &ref_k_rings[l],
            &ref_v_rings[l],
            &bk_bufs[l],
            &bv_bufs[l],
            &ref_attn_outs[l],
        )
        .map_err(|e| df_err("ref_attn", e))?;
    }
    ref_enc.finish().map_err(gpu_err)?;

    for l in 0..num_lanes {
        if ref_k_rings[l].read_bytes() != ahead_k_rings[l].read_bytes() {
            return Err(format!(
                "draft_ahead lane {l}: BF16 key ring bytes diverge from host-driven reference"
            ));
        }
        if ref_v_rings[l].read_bytes() != ahead_v_rings[l].read_bytes() {
            return Err(format!(
                "draft_ahead lane {l}: BF16 value ring bytes diverge from host-driven reference"
            ));
        }
        let exp_attn = ref_attn_outs[l].read_f32().map_err(gpu_err)?;
        let mut got_attn = ahead_attn_outs[l].read_f32().map_err(gpu_err)?;
        let (aa, ar) = check_parity(
            &format!("draft_ahead:lane{l}:indirect_attention"),
            &exp_attn,
            &mut got_attn,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(aa);
        worst_rel = worst_rel.max(ar);
        cases += 1;
    }

    // 4. Verify `max_retained` cap (`aborted_or_eos == 4`) and `NoCandidates` (`aborted_or_eos == 2`).
    let (nc_c, nc_v, nc_a) =
        make_sampler_bufs(&[0; 8], &[0; 8], Some(&[SPEC_TREE_NO_CANDIDATES; 8]))?;
    let edge_cfgs = [
        DraftAheadLaneConfig {
            fixed_width: 8,
            max_retained: 2,
            snap_pos: 4,
            verify_row_offset: 0,
            verify_token_offset: 0,
            is_stochastic: false,
            is_tree: false,
            ignore_eos: false,
            sampler_chosen: &l0_c,
            sampler_valid: &l0_v,
            sampler_accepted: None,
        },
        DraftAheadLaneConfig {
            fixed_width: 8,
            max_retained: 8,
            snap_pos: 4,
            verify_row_offset: 8,
            verify_token_offset: 32,
            is_stochastic: true,
            is_tree: true,
            ignore_eos: false,
            sampler_chosen: &nc_c,
            sampler_valid: &nc_v,
            sampler_accepted: nc_a.as_ref(),
        },
    ];
    let enc2 = device.encode().map_err(gpu_err)?;
    encode_draft_ahead_prepare(
        &enc2,
        &edge_cfgs,
        DraftAheadPrepareParams {
            block_size,
            max_commit_rows,
            sliding_window: window,
            kv_heads: kheads,
            rope_pairs: pairs,
            mask_token_id,
            vocab_size,
            eos_ids: &eos_ids,
        },
        &vtok_buf,
        Some(&vpar_buf),
        &vw_buf,
        &inv_freq_buf,
        &meta_buf,
        &draft_tokens_buf,
        &commit_cos_buf,
        &commit_sin_buf,
        &draft_cos_buf,
        &draft_sin_buf,
    )
    .map_err(|e| df_err("prepare_edge", e))?;
    enc2.finish().map_err(gpu_err)?;

    let m_cap = DraftAheadLaneMeta::read_from_buffer(&meta_buf, 0)
        .map_err(|e| df_err("read_meta_cap", e))?;
    if m_cap.kept_count != 2 || m_cap.aborted_or_eos != 4 {
        return Err(format!(
            "draft_ahead max_retained check failed: got kept={}, abort={}, expected kept=2, abort=4",
            m_cap.kept_count, m_cap.aborted_or_eos
        ));
    }
    let m_nc = DraftAheadLaneMeta::read_from_buffer(&meta_buf, 1)
        .map_err(|e| df_err("read_meta_nc", e))?;
    if (m_nc.aborted_or_eos & 2) == 0 {
        return Err(format!(
            "draft_ahead NoCandidates check failed: got abort={}, expected bit 1 set",
            m_nc.aborted_or_eos
        ));
    }
    cases += 2;

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}
