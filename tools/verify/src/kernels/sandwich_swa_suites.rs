//! Verification suite `sandwich_norm_swa_attn` covering:
//! - C1: Weightless FP32 input RMSNorm (`rmsnorm_unit_f32`) including unaligned tail,
//!   non-zero `Buffer::byte_slice` offset, and all-zero row.
//! - C2: Sandwich post-norm (`1e-8`) + residual add + fused next pre-norm (`1e-5`)
//!   (`rmsnorm_post_add_f32`, `rmsnorm_post_add_prenorm_f32`) including zero and
//!   `1e-20` FP16-underflow guard rows.
//! - C3: Weightless per-head FP32 Q/K RMSNorm + query-only `qk_scale_factor = 3.87` +
//!   BF16-round flag + NeoX RoPE / NoPE + paged `KvPagePool` K writes (`f32`/`bf16`/`i8`).
//! - C4: Global 16:1 GQA (`32Q/2KV`, `head_dim = 128`, NoPE) paged attention via
//!   existing `attention_paged_*`, `attention_prefill_mma_paged_*`, and (Apple10+)
//!   `attention_prefill_tensor_paged*` kernels.
//! - C5: Local SWA ring KV prep + exact `2047/2048/2049` eviction boundary (poisoned
//!   evicted slot `+1e4`) + non-power-of-two `ring_capacity = 2304` wraparound +
//!   fused `sigmoid(gate)` across Metal 3 Split-K, MMA prefill, and Apple10+ TensorOps.
//! - C6: Speculative 16-node branching tree SWA ring attention across `2063 -> 0`
//!   wraparound (`ring_capacity = 2064, start_pos = 2058`) + hazard-free bitwise-exact
//!   `kv_compact_tree_ring_*` compaction.
//! - C7: Output multiplier + final logit softcap (`logit_scale_softcap_{f32,vec4_f32}`).

use std::mem::size_of;

use metal::kv_pool::{
    encode_attention_paged, encode_cache_write_v_paged, encode_cache_write_v_paged_strided,
    KvFormat, KvPagePool, KvPoolLayout, PAGED_KV_KERNELS,
};
use metal::nn::norm_qk::{
    encode_k_rmsnorm_unit_scale_rope_paged, encode_logit_scale_softcap_f32,
    encode_mul_sigmoid_strided_f32, encode_mul_sigmoid_strided_to_f16,
    encode_qk_rmsnorm_unit_scale_rope_f32, encode_qk_rmsnorm_unit_scale_rope_positions_f32,
    encode_rmsnorm_post_add_f32, encode_rmsnorm_post_add_prenorm_f32,
    encode_rmsnorm_post_add_prenorm_to_f16_f32, encode_rmsnorm_post_add_prenorm_to_f16_g64,
    encode_rmsnorm_post_add_prenorm_to_i8_g64, encode_rmsnorm_unit_f32, PagedKUnitNormArgs,
    NORM_QK_KERNELS,
};
use metal::nn::quant_tensor::{
    encode_attention_decode_tensor_paged_split, encode_attention_prefill_tensor_paged,
    tensor_split_decode_attn_plan,
};
use metal::nn::swa_attn::{
    encode_kv_compact_tree_ring, encode_kv_rmsnorm_unit_scale_rope_ring, encode_swa_ring_attn,
    encode_swa_ring_attn_prefill_mma_hd128, encode_swa_ring_attn_split_tensor_bq16_hd128_bf16,
    encode_swa_ring_attn_split_tensor_hd128_bf16, encode_swa_ring_attn_tensor_hd128_bf16,
    encode_swa_ring_attn_tree, encode_swa_ring_attn_tree_split_tensor_hd128_bf16,
    encode_swa_ring_attn_tree_tensor_hd128_bf16, required_swa_attn_kernels, SwaRingAttnArgs,
    SwaRingDtype, SwaRingKvPrepArgs, SwaRingTreeAttnArgs,
};
use metal::nn::{
    encode_attention_prefill_mma_paged, AttentionShape, Device, PAGED_PREFILL_MMA_KERNELS,
};

use super::{check_parity, f32_bytes, gpu_err, prng_f32, u32_bytes, SuiteOutcome};

fn bf16_rne_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return ((bits >> 16) | u32::from((bits & 0x007F_FFFF) != 0)) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn bf16_rne_f32(value: f32) -> f32 {
    f32::from_bits(u32::from(bf16_rne_bits(value)) << 16)
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u16_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

#[allow(clippy::too_many_arguments)]
fn read_paged_v_f32(
    bytes: &[u8],
    layout: KvPoolLayout,
    attn_layer: usize,
    page_table: &[u32],
    logical_pos: usize,
    head: usize,
    kvh: usize,
    hd: usize,
) -> Vec<f32> {
    let phys = page_table[logical_pos / layout.page_size] as usize;
    let in_page = logical_pos % layout.page_size;
    let slot_base = phys * layout.slot_bytes();
    let elem_base = slot_base + layout.v_offset(attn_layer) as usize;
    let row_idx = in_page * kvh + head;
    match layout.format {
        KvFormat::Fp32 => {
            let off = elem_base + row_idx * hd * 4;
            bytes[off..off + hd * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        }
        KvFormat::Bf16 => {
            let off = elem_base + row_idx * hd * 2;
            bytes[off..off + hd * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect()
        }
        KvFormat::Int8 => {
            let off = elem_base + row_idx * hd;
            let soff = slot_base + layout.v_scale_offset(attn_layer) as usize + row_idx * 4;
            let scale = f32::from_le_bytes([
                bytes[soff],
                bytes[soff + 1],
                bytes[soff + 2],
                bytes[soff + 3],
            ]);
            bytes[off..off + hd]
                .iter()
                .map(|&b| (b as i8) as f32 * scale)
                .collect()
        }
        KvFormat::HqK4V3 => unreachable!("sandwich_swa suite covers Fp32/Bf16/Int8 only"),
    }
}

fn cpu_rmsnorm_unit_f64(src: &[f32], rows: usize, width: usize, eps: f32, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let mut sq = 0.0f64;
        for c in 0..width {
            let v = src[r * width + c] as f64;
            sq += v * v;
        }
        let inv = (sq / width as f64 + eps as f64).sqrt().recip() * scale as f64;
        for c in 0..width {
            out[r * width + c] = (src[r * width + c] as f64 * inv) as f32;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_sandwich_f64(
    x_init: &[f32],
    sub_out: &[f32],
    post_w: &[f32],
    pre_w: Option<&[f32]>,
    rows: usize,
    width: usize,
    post_eps: f32,
    pre_eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut x_out = vec![0.0f32; rows * width];
    let mut next_out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let mut sq_post = 0.0f64;
        for c in 0..width {
            let s = sub_out[r * width + c] as f64;
            sq_post += s * s;
        }
        let inv_post = (sq_post / width as f64 + post_eps as f64).sqrt().recip();
        let mut sq_pre = 0.0f64;
        for c in 0..width {
            let xn = x_init[r * width + c] as f64
                + sub_out[r * width + c] as f64 * inv_post * post_w[c] as f64;
            x_out[r * width + c] = xn as f32;
            sq_pre += xn * xn;
        }
        if let Some(pw) = pre_w {
            let inv_pre = (sq_pre / width as f64 + pre_eps as f64).sqrt().recip();
            for c in 0..width {
                next_out[r * width + c] =
                    (x_out[r * width + c] as f64 * inv_pre * pw[c] as f64) as f32;
            }
        }
    }
    (x_out, next_out)
}

#[allow(clippy::too_many_arguments)]
fn cpu_unit_norm_rope_head_f64(
    src: &[f32],
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    eps: f32,
    scale: f32,
    rope_theta: f32,
    round_bf16: bool,
) -> Vec<f32> {
    let mut sq = 0.0f64;
    for &v in &src[..head_dim] {
        let vf = v as f64;
        sq += vf * vf;
    }
    let inv = (sq / head_dim as f64 + eps as f64).sqrt().recip() * scale as f64;
    let mut norm = vec![0.0f64; head_dim];
    for d in 0..head_dim {
        let mut v = (src[d] as f64 * inv) as f32;
        if round_bf16 {
            v = bf16_rne_f32(v);
        }
        norm[d] = v as f64;
    }
    let mut out = norm.clone();
    if rotary_dim > 0 {
        let half = rotary_dim / 2;
        let theta = rope_theta as f64;
        for d in 0..half {
            let freq = pos as f64 * theta.powf(-2.0 * d as f64 / rotary_dim as f64);
            let c = freq.cos();
            let s = freq.sin();
            out[d] = norm[d] * c - norm[d + half] * s;
            out[d + half] = norm[d] * s + norm[d + half] * c;
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

#[allow(clippy::too_many_arguments)]
fn read_paged_k_f32(
    pool_bytes: &[u8],
    layout: KvPoolLayout,
    attn_layer: usize,
    page_table: &[u32],
    logical_pos: usize,
    kvh: usize,
    kheads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let phys = page_table[logical_pos / layout.page_size] as usize;
    let in_page = logical_pos % layout.page_size;
    let slot_base = phys * layout.slot_bytes();
    let k_off = layout.k_offset(attn_layer) as usize;
    let row_idx = in_page * kheads + kvh;
    match layout.format {
        KvFormat::Fp32 => {
            let off = slot_base + k_off + row_idx * head_dim * 4;
            pool_bytes[off..off + head_dim * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        }
        KvFormat::Bf16 => {
            let off = slot_base + k_off + row_idx * head_dim * 2;
            pool_bytes[off..off + head_dim * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect()
        }
        KvFormat::Int8 => {
            let off = slot_base + k_off + row_idx * head_dim;
            let scale_off = slot_base + layout.k_scale_offset(attn_layer) as usize + row_idx * 4;
            let scale = f32::from_le_bytes([
                pool_bytes[scale_off],
                pool_bytes[scale_off + 1],
                pool_bytes[scale_off + 2],
                pool_bytes[scale_off + 3],
            ]);
            pool_bytes[off..off + head_dim]
                .iter()
                .map(|&b| (b as i8) as f32 * scale)
                .collect()
        }
        KvFormat::HqK4V3 => unreachable!("sandwich_swa suite covers Fp32/Bf16/Int8 only"),
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_swa_causal_f64(
    q: &[f32],
    k_ring: &[f32],
    v_ring: &[f32],
    gate: Option<&[f32]>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    tokens: usize,
    start_pos: usize,
    window_size: usize,
    ring_capacity: usize,
    scale: f32,
) -> Vec<f32> {
    let gqa = num_q_heads / num_kv_heads;
    let q_stride = num_q_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    let mut out = vec![0.0f32; tokens * q_stride];
    for qi in 0..tokens {
        let q_pos = start_pos + qi;
        let min_k = (q_pos + 1).saturating_sub(window_size);
        for qh in 0..num_q_heads {
            let kvh = qh / gqa;
            let q_row = &q[qi * q_stride + qh * head_dim..qi * q_stride + (qh + 1) * head_dim];
            let mut scores = Vec::with_capacity(q_pos - min_k + 1);
            let mut max_s = f64::NEG_INFINITY;
            for k_pos in min_k..=q_pos {
                let slot = k_pos % ring_capacity;
                let k_off = slot * kv_stride + kvh * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += q_row[d] as f64 * k_ring[k_off + d] as f64;
                }
                let s = dot * scale as f64;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for (idx, k_pos) in (min_k..=q_pos).enumerate() {
                let w = (scores[idx] - max_s).exp();
                denom += w;
                let slot = k_pos % ring_capacity;
                let v_off = slot * kv_stride + kvh * head_dim;
                for d in 0..head_dim {
                    acc[d] += w * v_ring[v_off + d] as f64;
                }
            }
            for d in 0..head_dim {
                let mut val = acc[d] / denom;
                if let Some(g) = gate {
                    let gv = g[qi * q_stride + qh * head_dim + d] as f64;
                    val /= 1.0 + (-gv).exp();
                }
                out[qi * q_stride + qh * head_dim + d] = val as f32;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_swa_tree_f64(
    q: &[f32],
    k_ring: &[f32],
    v_ring: &[f32],
    gate: Option<&[f32]>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    tokens: usize,
    start_pos: usize,
    window_size: usize,
    ring_capacity: usize,
    scale: f32,
    depths: &[u32],
    anc_masks: &[u32],
) -> Vec<f32> {
    let gqa = num_q_heads / num_kv_heads;
    let q_stride = num_q_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    let mut out = vec![0.0f32; tokens * q_stride];
    for qi in 0..tokens {
        let q_depth = start_pos + depths[qi] as usize;
        let min_k = (q_depth + 1).saturating_sub(window_size);
        let mask = anc_masks[qi];
        for qh in 0..num_q_heads {
            let kvh = qh / gqa;
            let q_row = &q[qi * q_stride + qh * head_dim..qi * q_stride + (qh + 1) * head_dim];
            let mut slots = Vec::new();
            for k_pos in min_k.min(start_pos)..start_pos {
                slots.push(k_pos % ring_capacity);
            }
            for (j, &depth) in depths.iter().enumerate().take(tokens) {
                if ((mask >> j) & 1) != 0 && start_pos + depth as usize >= min_k {
                    slots.push((start_pos + j) % ring_capacity);
                }
            }
            let mut scores = Vec::with_capacity(slots.len());
            let mut max_s = f64::NEG_INFINITY;
            for &slot in &slots {
                let k_off = slot * kv_stride + kvh * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += q_row[d] as f64 * k_ring[k_off + d] as f64;
                }
                let s = dot * scale as f64;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for (idx, &slot) in slots.iter().enumerate() {
                let w = (scores[idx] - max_s).exp();
                denom += w;
                let v_off = slot * kv_stride + kvh * head_dim;
                for d in 0..head_dim {
                    acc[d] += w * v_ring[v_off + d] as f64;
                }
            }
            for d in 0..head_dim {
                let mut val = if denom > 0.0 { acc[d] / denom } else { 0.0 };
                if let Some(g) = gate {
                    let gv = g[qi * q_stride + qh * head_dim + d] as f64;
                    val /= 1.0 + (-gv).exp();
                }
                out[qi * q_stride + qh * head_dim + d] = val as f32;
            }
        }
    }
    out
}

pub(super) fn verify_sandwich_norm_swa_attn(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    let mut kernels = Vec::new();
    kernels.extend_from_slice(NORM_QK_KERNELS);
    kernels.extend(required_swa_attn_kernels());
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    kernels.extend_from_slice(PAGED_PREFILL_MMA_KERNELS);
    let device = Device::open(&kernels).map_err(|e| gpu_err("Device::open", e))?;

    let mut cases = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut worst_tol_abs = 0.0f32;
    let mut worst_tol_rel = 0.0f32;
    let mut record = |a: f32, r: f32, ta: f32, tr: f32| {
        cases += 1;
        max_abs = max_abs.max(a);
        max_rel = max_rel.max(r);
        worst_tol_abs = worst_tol_abs.max(ta);
        worst_tol_rel = worst_tol_rel.max(tr);
    };

    // -----------------------------------------------------------------------
    // C1. Weightless FP32 input RMSNorm
    // -----------------------------------------------------------------------
    {
        const TA: f32 = 1.0e-5;
        const TR: f32 = 1.0e-5;
        // (a) [7, 6656] with zero row 3
        let (rows, width) = (7usize, 6656usize);
        let mut x = prng_f32(rows * width, 1101, 2.0);
        for v in &mut x[3 * width..4 * width] {
            *v = 0.0;
        }
        let src = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("C1a src", e))?;
        let dst = device
            .buffer(rows * width * 4)
            .map_err(|e| gpu_err("C1a dst", e))?;
        let enc = device.encode().map_err(|e| gpu_err("C1a enc", e))?;
        encode_rmsnorm_unit_f32(&enc, &src, &dst, width, rows, 1e-5, 1.0)
            .map_err(|e| gpu_err("C1a", e))?;
        enc.finish().map_err(|e| gpu_err("C1a finish", e))?;
        let mut got = dst.read_f32().map_err(|e| gpu_err("C1a read", e))?;
        let want = cpu_rmsnorm_unit_f64(&x, rows, width, 1e-5, 1.0);
        assert!(got[3 * width..4 * width].iter().all(|&v| v == 0.0));
        let (a, r) = check_parity("C1a_rmsnorm_unit_6656", &want, &mut got, TA, TR, false)?;
        record(a, r, TA, TR);

        // (b) Unaligned tail [5, 6658] + non-zero 256B slice offset
        let (rows_b, width_b) = (5usize, 6658usize);
        let xb = prng_f32(rows_b * width_b, 1102, 1.5);
        let mut raw_src = vec![0.0f32; 64];
        raw_src.extend_from_slice(&xb);
        let full_src = device
            .buffer_from_bytes(&f32_bytes(&raw_src))
            .map_err(|e| gpu_err("C1b src", e))?;
        let slice_src = full_src
            .byte_slice(256, rows_b * width_b * 4)
            .map_err(|e| gpu_err("C1b slice", e))?;
        let full_dst = device
            .buffer(256 + rows_b * width_b * 4)
            .map_err(|e| gpu_err("C1b dst", e))?;
        let slice_dst = full_dst
            .byte_slice(256, rows_b * width_b * 4)
            .map_err(|e| gpu_err("C1b dst slice", e))?;
        let enc = device.encode().map_err(|e| gpu_err("C1b enc", e))?;
        encode_rmsnorm_unit_f32(&enc, &slice_src, &slice_dst, width_b, rows_b, 1e-5, 1.0)
            .map_err(|e| gpu_err("C1b", e))?;
        enc.finish().map_err(|e| gpu_err("C1b finish", e))?;
        let mut got_b = slice_dst.read_f32().map_err(|e| gpu_err("C1b read", e))?;
        let want_b = cpu_rmsnorm_unit_f64(&xb, rows_b, width_b, 1e-5, 1.0);
        let (a, r) = check_parity(
            "C1b_rmsnorm_unit_6658_offset",
            &want_b,
            &mut got_b,
            TA,
            TR,
            false,
        )?;
        record(a, r, TA, TR);
    }

    // -----------------------------------------------------------------------
    // C2. Sandwich post-norm (1e-8) + residual add + fused next pre-norm (1e-5)
    // -----------------------------------------------------------------------
    {
        const TA: f32 = 1.0e-5;
        const TR: f32 = 1.0e-5;
        for (tag, rows, width, seed) in [
            ("6656", 9usize, 6656usize, 1201u64),
            ("514_tail", 3usize, 514usize, 1202u64),
        ] {
            let x_init = prng_f32(rows * width, seed, 1.2);
            let mut sub = prng_f32(rows * width, seed + 1, 0.8);
            // Zero row and sub-FP16-underflow 1e-20 row.
            for v in &mut sub[0..width] {
                *v = 0.0;
            }
            for v in &mut sub[width..2 * width] {
                *v = 1.0e-20;
            }
            let post_w = prng_f32(width, seed + 2, 1.5);
            let pre_w = prng_f32(width, seed + 3, 1.5);

            // Standalone post-add
            let res_a = device
                .buffer_from_bytes(&f32_bytes(&x_init))
                .map_err(|e| gpu_err("C2a res", e))?;
            let sub_buf = device
                .buffer_from_bytes(&f32_bytes(&sub))
                .map_err(|e| gpu_err("C2 sub", e))?;
            let pw_buf = device
                .buffer_from_bytes(&f32_bytes(&post_w))
                .map_err(|e| gpu_err("C2 pw", e))?;
            let nw_buf = device
                .buffer_from_bytes(&f32_bytes(&pre_w))
                .map_err(|e| gpu_err("C2 nw", e))?;
            let res_b = device
                .buffer_from_bytes(&f32_bytes(&x_init))
                .map_err(|e| gpu_err("C2b res", e))?;
            let next_out = device
                .buffer(rows * width * 4)
                .map_err(|e| gpu_err("C2 next", e))?;

            let enc = device.encode().map_err(|e| gpu_err("C2 enc", e))?;
            encode_rmsnorm_post_add_f32(&enc, &res_a, &sub_buf, &pw_buf, width, rows, 1e-8)
                .map_err(|e| gpu_err("C2a", e))?;
            encode_rmsnorm_post_add_prenorm_f32(
                &enc, &res_b, &sub_buf, &pw_buf, &nw_buf, &next_out, width, rows, 1e-8, 1e-5,
            )
            .map_err(|e| gpu_err("C2b", e))?;
            enc.finish().map_err(|e| gpu_err("C2 finish", e))?;

            let (want_x, want_next) = cpu_sandwich_f64(
                &x_init,
                &sub,
                &post_w,
                Some(&pre_w),
                rows,
                width,
                1e-8,
                1e-5,
            );
            let mut got_xa = res_a.read_f32().map_err(|e| gpu_err("C2a read", e))?;
            let mut got_xb = res_b.read_f32().map_err(|e| gpu_err("C2b read x", e))?;
            let mut got_next = next_out
                .read_f32()
                .map_err(|e| gpu_err("C2b read next", e))?;
            let (a1, r1) = check_parity(
                &format!("C2a_post_add_{tag}"),
                &want_x,
                &mut got_xa,
                TA,
                TR,
                false,
            )?;
            let (a2, r2) = check_parity(
                &format!("C2b_post_add_x_{tag}"),
                &want_x,
                &mut got_xb,
                TA,
                TR,
                false,
            )?;
            let (a3, r3) = check_parity(
                &format!("C2b_post_add_next_{tag}"),
                &want_next,
                &mut got_next,
                TA,
                TR,
                false,
            )?;
            record(a1, r1, TA, TR);
            record(a2, r2, TA, TR);
            record(a3, r3, TA, TR);
        }

        // C2c. Fused sandwich post-norm (1e-8) + residual add + pre-norm (1e-5)
        //      to FP16, G64 INT8, and G64 FP16 at MuseGlimmer width=6656 (> 6144).
        let (rows, width, padded_rows) = (16usize, 6656usize, 24usize);
        let storage_rows = metal::nn::w4a8_storage_rows(rows);
        let res_init = prng_f32(rows * width, 1251, 1.5);
        let sub_vals = prng_f32(rows * width, 1252, 0.8);
        let post_w = prng_f32(width, 1253, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let pre_w = prng_f32(width, 1254, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let (want_x, want_next) = cpu_sandwich_f64(
            &res_init,
            &sub_vals,
            &post_w,
            Some(&pre_w),
            rows,
            width,
            1e-8,
            1e-5,
        );

        let sub_buf = device
            .buffer_from_bytes(&f32_bytes(&sub_vals))
            .map_err(|e| gpu_err("C2c sub", e))?;
        let pw_buf = device
            .buffer_from_bytes(&f32_bytes(&post_w))
            .map_err(|e| gpu_err("C2c pw", e))?;
        let nw_buf = device
            .buffer_from_bytes(&f32_bytes(&pre_w))
            .map_err(|e| gpu_err("C2c nw", e))?;

        let res_f16 = device
            .buffer_from_bytes(&f32_bytes(&res_init))
            .map_err(|e| gpu_err("C2c res_f16", e))?;
        let out_f16 = device
            .buffer_from_bytes(&u16_bytes(&vec![0x7C00u16; padded_rows * width]))
            .map_err(|e| gpu_err("C2c out_f16", e))?;
        let res_i8 = device
            .buffer_from_bytes(&f32_bytes(&res_init))
            .map_err(|e| gpu_err("C2c res_i8", e))?;
        let codes_i8 = device
            .buffer(rows * width)
            .map_err(|e| gpu_err("C2c codes", e))?;
        let scales_i8 = device
            .buffer((width / 64) * storage_rows * 8)
            .map_err(|e| gpu_err("C2c scales_i8", e))?;
        let res_f16g = device
            .buffer_from_bytes(&f32_bytes(&res_init))
            .map_err(|e| gpu_err("C2c res_f16g", e))?;
        let xhalf_g = device
            .buffer(rows * width * 2)
            .map_err(|e| gpu_err("C2c xhalf_g", e))?;
        let scales_f16g = device
            .buffer((width / 64) * storage_rows * 8)
            .map_err(|e| gpu_err("C2c scales_f16g", e))?;

        let enc = device.encode().map_err(|e| gpu_err("C2c enc", e))?;
        encode_rmsnorm_post_add_prenorm_to_f16_f32(
            &enc,
            &res_f16,
            &sub_buf,
            &pw_buf,
            &nw_buf,
            &out_f16,
            width,
            rows,
            padded_rows,
            1e-8,
            1e-5,
        )
        .map_err(|e| gpu_err("C2c to_f16", e))?;
        encode_rmsnorm_post_add_prenorm_to_i8_g64(
            &enc, &res_i8, &sub_buf, &pw_buf, &nw_buf, &codes_i8, &scales_i8, None, width, rows,
            1e-8, 1e-5,
        )
        .map_err(|e| gpu_err("C2c to_i8_g64", e))?;
        encode_rmsnorm_post_add_prenorm_to_f16_g64(
            &enc,
            &res_f16g,
            &sub_buf,
            &pw_buf,
            &nw_buf,
            &xhalf_g,
            &scales_f16g,
            None,
            width,
            rows,
            1e-8,
            1e-5,
        )
        .map_err(|e| gpu_err("C2c to_f16_g64", e))?;
        enc.finish().map_err(|e| gpu_err("C2c fin", e))?;

        let mut got_xf = res_f16.read_f32().map_err(|e| gpu_err("C2c xf rd", e))?;
        let raw_f16 = read_u16_le(&out_f16.read_bytes());
        assert!(
            raw_f16[rows * width..].iter().all(|&b| b == 0),
            "C2c_to_f16 padded tail rows must be zero"
        );
        let mut got_f16: Vec<f32> = raw_f16[..rows * width]
            .iter()
            .map(|&b| f16_bits_to_f32(b))
            .collect();
        let (a1, r1) = check_parity("C2c_f16_x", &want_x, &mut got_xf, TA, TR, false)?;
        let (a2, r2) = check_parity(
            "C2c_f16_norm",
            &want_next,
            &mut got_f16,
            2.5e-3,
            2.5e-3,
            inject_perturbation,
        )?;
        record(a1, r1, TA, TR);
        record(a2, r2, 2.5e-3, 2.5e-3);

        // Verify de-interleaved `i8_g64` codes and `(scale, sum)` metadata.
        let mut got_xi = res_i8.read_f32().map_err(|e| gpu_err("C2c xi rd", e))?;
        let (a3, r3) = check_parity("C2c_i8g64_x", &want_x, &mut got_xi, TA, TR, false)?;
        record(a3, r3, TA, TR);
        let raw_codes = codes_i8.read_bytes();
        let raw_si8 = scales_i8.read_f32().map_err(|e| gpu_err("C2c si8 rd", e))?;
        let k_groups = width / 64;
        let mut deq_i8 = vec![0.0f32; rows * width];
        for r in 0..rows {
            for g in 0..k_groups {
                let s_x = raw_si8[(g * storage_rows + r) * 2];
                let sum_x = raw_si8[(g * storage_rows + r) * 2 + 1];
                let mut ref_sum = 0.0f64;
                // Decode exact `mxu_quantize_g64_sub16` layout:
                // each `sub` in `0..16` owns 4 elements starting at `g*64 + sub*4`.
                // `sub` even stores `(e_x, e_z)` at bytes +0/+1 and peer `sub+1` `(o_x, o_z)` at +2/+3.
                // `sub` odd stores peer `sub-1` `(e_y, e_w)` at +0/+1 and own `(o_y, o_w)` at +2/+3.
                for p in 0..8usize {
                    let s0 = p * 2;
                    let s1 = s0 + 1;
                    let b0 = r * width + g * 64 + s0 * 4;
                    let b1 = r * width + g * 64 + s1 * 4;
                    let vals = [
                        raw_codes[b0] as i8,
                        raw_codes[b1] as i8,
                        raw_codes[b0 + 1] as i8,
                        raw_codes[b1 + 1] as i8,
                        raw_codes[b0 + 2] as i8,
                        raw_codes[b1 + 2] as i8,
                        raw_codes[b0 + 3] as i8,
                        raw_codes[b1 + 3] as i8,
                    ];
                    for (j, q) in vals.into_iter().enumerate() {
                        deq_i8[b0 + j] = (q as f32) * s_x;
                    }
                }
                for c in 0..64 {
                    ref_sum += want_next[r * width + g * 64 + c] as f64;
                }
                if (sum_x - ref_sum as f32).abs() > 1e-3 * (1.0 + ref_sum.abs() as f32) {
                    return Err(format!(
                        "C2c_i8g64 sum mismatch at r={r}, g={g}: got={sum_x}, want={ref_sum}"
                    ));
                }
            }
        }
        let (a4, r4) = check_parity(
            "C2c_i8g64_deq",
            &want_next,
            &mut deq_i8,
            5.0e-2,
            5.0e-2,
            false,
        )?;
        record(a4, r4, 5.0e-2, 5.0e-2);

        // Verify de-interleaved `f16_g64` halves and `(1.0, sum)` metadata.
        let mut got_xh = res_f16g.read_f32().map_err(|e| gpu_err("C2c xh rd", e))?;
        let (a5, r5) = check_parity("C2c_f16g64_x", &want_x, &mut got_xh, TA, TR, false)?;
        record(a5, r5, TA, TR);
        let raw_hg = read_u16_le(&xhalf_g.read_bytes());
        let raw_sf = scales_f16g
            .read_f32()
            .map_err(|e| gpu_err("C2c sf rd", e))?;
        let mut deq_f16g = vec![0.0f32; rows * width];
        for r in 0..rows {
            for g in 0..k_groups {
                let s0 = raw_sf[(g * storage_rows + r) * 2];
                let sum_f = raw_sf[(g * storage_rows + r) * 2 + 1];
                if (s0 - 1.0).abs() > 0.0 {
                    return Err(format!("C2c_f16g64 scale.x must be 1.0, got {s0}"));
                }
                let mut ref_sum = 0.0f64;
                for tile in 0..4usize {
                    let tbase = r * width + g * 64 + tile * 16;
                    for pair in 0..2usize {
                        let lo = tbase + pair * 4;
                        let hi = tbase + 8 + pair * 4;
                        let orig = tbase + pair * 8;
                        let v = [
                            raw_hg[lo],
                            raw_hg[hi],
                            raw_hg[lo + 1],
                            raw_hg[hi + 1],
                            raw_hg[lo + 2],
                            raw_hg[hi + 2],
                            raw_hg[lo + 3],
                            raw_hg[hi + 3],
                        ];
                        for (j, bits) in v.into_iter().enumerate() {
                            let fv = f16_bits_to_f32(bits);
                            deq_f16g[orig + j] = fv;
                            ref_sum += fv as f64;
                        }
                    }
                }
                if (sum_f - ref_sum as f32).abs() > 1e-4 * (1.0 + ref_sum.abs() as f32) {
                    return Err(format!(
                        "C2c_f16g64 sum mismatch at r={r}, g={g}: got={sum_f}, want={ref_sum}"
                    ));
                }
            }
        }
        let (a6, r6) = check_parity(
            "C2c_f16g64_deq",
            &want_next,
            &mut deq_f16g,
            2.5e-3,
            2.5e-3,
            false,
        )?;
        record(a6, r6, 2.5e-3, 2.5e-3);
    }

    // -----------------------------------------------------------------------
    // C3. Weightless per-head Q/K RMSNorm + Q-only 3.87 + NeoX RoPE / NoPE
    //     + paged KvPagePool K write across f32/bf16/i8
    // -----------------------------------------------------------------------
    {
        let tokens = 6usize;
        let qh = 32usize;
        let kvh = 2usize;
        let hd = 128usize;
        let depths = [0u32, 1, 2, 1, 2, 3];
        let q_init = prng_f32(tokens * qh * hd, 1301, 1.5);
        let depths_buf = device
            .buffer_from_bytes(&u32_bytes(&depths))
            .map_err(|e| gpu_err("C3 depths", e))?;

        for round_bf16 in [false, true] {
            let (ta, tr) = if round_bf16 {
                (8.0e-3f32, 8.0e-3f32)
            } else {
                (1.0e-5f32, 1.0e-5f32)
            };
            let q_buf = device
                .buffer_from_bytes(&f32_bytes(&q_init))
                .map_err(|e| gpu_err("C3 q", e))?;
            let enc = device.encode().map_err(|e| gpu_err("C3 enc", e))?;
            encode_qk_rmsnorm_unit_scale_rope_f32(
                &enc,
                &q_buf,
                Some(&depths_buf),
                qh,
                hd,
                hd,
                tokens,
                qh * hd,
                10,
                1e-5,
                3.87,
                500_000.0,
                round_bf16,
            )
            .map_err(|e| gpu_err("C3 qk", e))?;
            enc.finish().map_err(|e| gpu_err("C3 finish", e))?;
            let mut got = q_buf.read_f32().map_err(|e| gpu_err("C3 q read", e))?;
            let mut want = vec![0.0f32; tokens * qh * hd];
            for (t, &depth) in depths.iter().enumerate().take(tokens) {
                for h in 0..qh {
                    let off = (t * qh + h) * hd;
                    let ref_h = cpu_unit_norm_rope_head_f64(
                        &q_init[off..off + hd],
                        hd,
                        hd,
                        10 + depth as usize,
                        1e-5,
                        3.87,
                        500_000.0,
                        round_bf16,
                    );
                    want[off..off + hd].copy_from_slice(&ref_h);
                }
            }
            let (a, r) = check_parity(
                &format!("C3a_qk_unit_rope_bf16_{round_bf16}"),
                &want,
                &mut got,
                ta,
                tr,
                inject_perturbation && !round_bf16,
            )?;
            record(a, r, ta, tr);
        }

        // Global NoPE paged K write across shuffled page_table [5, 2, 7] crossing page 31 -> 32.
        let k_src_vals = prng_f32(tokens * kvh * hd, 1309, 1.4);
        let k_src = device
            .buffer_from_bytes(&f32_bytes(&k_src_vals))
            .map_err(|e| gpu_err("C3b k_src", e))?;
        let page_table_vals = [5u32, 2, 7];
        let page_table = device
            .buffer_from_bytes(&u32_bytes(&page_table_vals))
            .map_err(|e| gpu_err("C3b pt", e))?;
        for (fmt, ta, tr) in [
            (KvFormat::Fp32, 1.0e-5f32, 1.0e-5f32),
            (KvFormat::Bf16, 8.0e-3f32, 8.0e-3f32),
            (KvFormat::Int8, 2.0e-2f32, 2.0e-2f32),
        ] {
            let layout =
                KvPoolLayout::new(fmt, 1, 32, kvh, hd).map_err(|e| gpu_err("C3b layout", e))?;
            let pool = KvPagePool::new(&device, layout, 8).map_err(|e| gpu_err("C3b pool", e))?;
            let enc = device.encode().map_err(|e| gpu_err("C3b enc", e))?;
            encode_k_rmsnorm_unit_scale_rope_paged(
                &enc,
                layout,
                &k_src,
                pool.buffer(),
                &page_table,
                None,
                PagedKUnitNormArgs {
                    attn_layer: 0,
                    num_kv_heads: kvh,
                    head_dim: hd,
                    rotary_dim: 0,
                    tokens,
                    src_row_stride: kvh * hd,
                    start_pos: 30,
                    eps: 1e-5,
                    scale: 1.0,
                    rope_theta: 0.0,
                    round_bf16: false,
                },
            )
            .map_err(|e| gpu_err("C3b encode", e))?;
            enc.finish().map_err(|e| gpu_err("C3b finish", e))?;
            let bytes = pool.buffer().read_bytes();
            let mut got = Vec::with_capacity(tokens * kvh * hd);
            let mut want = Vec::with_capacity(tokens * kvh * hd);
            for t in 0..tokens {
                for h in 0..kvh {
                    got.extend(read_paged_k_f32(
                        &bytes,
                        layout,
                        0,
                        &page_table_vals,
                        30 + t,
                        h,
                        kvh,
                        hd,
                    ));
                    let off = (t * kvh + h) * hd;
                    want.extend(cpu_unit_norm_rope_head_f64(
                        &k_src_vals[off..off + hd],
                        hd,
                        0,
                        30 + t,
                        1e-5,
                        1.0,
                        0.0,
                        false,
                    ));
                }
            }
            let (a, r) = check_parity(
                &format!("C3b_paged_k_{fmt:?}"),
                &want,
                &mut got,
                ta,
                tr,
                false,
            )?;
            record(a, r, ta, tr);
        }

        // C3c. Multi-lane absolute `positions_buf` QK norm/RoPE + strided `cache_write_v_paged_strided`
        //      from zero-split QKVG row layout (`row_stride = 8704`, `v_col_offset = 4352`).
        let positions = [0u32, 1, 2, 100, 2048, 2049];
        let pos_buf = device
            .buffer_from_bytes(&u32_bytes(&positions))
            .map_err(|e| gpu_err("C3c pos", e))?;
        let qp_buf = device
            .buffer_from_bytes(&f32_bytes(&q_init))
            .map_err(|e| gpu_err("C3c q", e))?;
        let enc = device.encode().map_err(|e| gpu_err("C3c pos enc", e))?;
        encode_qk_rmsnorm_unit_scale_rope_positions_f32(
            &enc,
            &qp_buf,
            &pos_buf,
            qh,
            hd,
            hd,
            tokens,
            qh * hd,
            1e-5,
            3.87,
            500_000.0,
            true,
        )
        .map_err(|e| gpu_err("C3c qk_pos", e))?;
        enc.finish().map_err(|e| gpu_err("C3c pos fin", e))?;
        let mut got_qp = qp_buf.read_f32().map_err(|e| gpu_err("C3c qp rd", e))?;
        let mut want_qp = Vec::with_capacity(q_init.len());
        for (t, &pos) in positions.iter().enumerate() {
            for h in 0..qh {
                let off = (t * qh + h) * hd;
                want_qp.extend(cpu_unit_norm_rope_head_f64(
                    &q_init[off..off + hd],
                    hd,
                    hd,
                    pos as usize,
                    1e-5,
                    3.87,
                    500_000.0,
                    true,
                ));
            }
        }
        let (a, r) = check_parity(
            "C3c_qk_positions_rope",
            &want_qp,
            &mut got_qp,
            2.0e-3,
            2.0e-3,
            false,
        )?;
        record(a, r, 2.0e-3, 2.0e-3);

        let qkvg_stride = 8704usize;
        let v_col_off = 4352usize;
        let qkvg_vals = prng_f32(tokens * qkvg_stride, 1351, 1.2);
        let qkvg_buf = device
            .buffer_from_bytes(&f32_bytes(&qkvg_vals))
            .map_err(|e| gpu_err("C3c qkvg", e))?;
        let pt_vals: Vec<u32> = vec![3, 1, 0, 2];
        let pt_buf = device
            .buffer_from_bytes(&u32_bytes(&pt_vals))
            .map_err(|e| gpu_err("C3c pt", e))?;
        for (fmt, ta, tr) in [
            (KvFormat::Fp32, 1e-6f32, 1e-6f32),
            (KvFormat::Bf16, 1e-2f32, 1e-2f32),
            (KvFormat::Int8, 2.0e-2f32, 2.0e-2f32),
        ] {
            let layout =
                KvPoolLayout::new(fmt, 1, 32, kvh, hd).map_err(|e| gpu_err("C3c layout", e))?;
            let pool = KvPagePool::new(&device, layout, 4).map_err(|e| gpu_err("C3c pool", e))?;
            let enc = device.encode().map_err(|e| gpu_err("C3c v enc", e))?;
            encode_cache_write_v_paged_strided(
                &enc,
                layout,
                0,
                &qkvg_buf,
                0,
                qkvg_stride,
                v_col_off,
                pool.buffer(),
                &pt_buf,
                tokens,
                30,
            )
            .map_err(|e| gpu_err("C3c v_strided", e))?;
            enc.finish().map_err(|e| gpu_err("C3c v fin", e))?;
            let bytes = pool.buffer().read_bytes();
            let mut got_v = Vec::with_capacity(tokens * kvh * hd);
            let mut want_v = Vec::with_capacity(tokens * kvh * hd);
            for t in 0..tokens {
                for h in 0..kvh {
                    got_v.extend(read_paged_v_f32(
                        &bytes,
                        layout,
                        0,
                        &pt_vals,
                        30 + t,
                        h,
                        kvh,
                        hd,
                    ));
                    let s0 = t * qkvg_stride + v_col_off + h * hd;
                    want_v.extend_from_slice(&qkvg_vals[s0..s0 + hd]);
                }
            }
            let (a, r) = check_parity(
                &format!("C3c_v_strided_{fmt:?}"),
                &want_v,
                &mut got_v,
                ta,
                tr,
                false,
            )?;
            record(a, r, ta, tr);
        }

        // C3d. Strided `mul_sigmoid_strided_{f32,to_f16}` reading gate directly from QKVG offset 4608.
        let cols = qh * hd; // 4096
        let g_col_off = 4608usize;
        let ms_rows = 16usize;
        let ms_padded = 24usize;
        let attn_vals = prng_f32(ms_rows * cols, 1361, 1.3);
        let gate_qkvg = prng_f32(ms_rows * qkvg_stride, 1362, 1.5);
        let attn_buf = device
            .buffer_from_bytes(&f32_bytes(&attn_vals))
            .map_err(|e| gpu_err("C3d attn", e))?;
        let gate_buf = device
            .buffer_from_bytes(&f32_bytes(&gate_qkvg))
            .map_err(|e| gpu_err("C3d gate", e))?;
        let ms_f32 = device
            .buffer(ms_rows * cols * 4)
            .map_err(|e| gpu_err("C3d f32", e))?;
        let ms_f16 = device
            .buffer_from_bytes(&u16_bytes(&vec![0x7C00u16; ms_padded * cols]))
            .map_err(|e| gpu_err("C3d f16", e))?;
        let enc = device.encode().map_err(|e| gpu_err("C3d enc", e))?;
        encode_mul_sigmoid_strided_f32(
            &enc,
            &attn_buf,
            &gate_buf,
            &ms_f32,
            ms_rows,
            cols,
            cols,
            qkvg_stride,
            g_col_off,
            cols,
        )
        .map_err(|e| gpu_err("C3d encode f32", e))?;
        encode_mul_sigmoid_strided_to_f16(
            &enc,
            &attn_buf,
            &gate_buf,
            &ms_f16,
            ms_rows,
            cols,
            ms_padded,
            cols,
            qkvg_stride,
            g_col_off,
            cols,
        )
        .map_err(|e| gpu_err("C3d encode f16", e))?;
        enc.finish().map_err(|e| gpu_err("C3d fin", e))?;
        let mut want_ms = Vec::with_capacity(ms_rows * cols);
        for r in 0..ms_rows {
            for c in 0..cols {
                let a = attn_vals[r * cols + c] as f64;
                let g = gate_qkvg[r * qkvg_stride + g_col_off + c] as f64;
                want_ms.push((a / (1.0 + (-g).exp())) as f32);
            }
        }
        let mut got_ms32 = ms_f32.read_f32().map_err(|e| gpu_err("C3d rd32", e))?;
        let raw_ms16 = read_u16_le(&ms_f16.read_bytes());
        assert!(
            raw_ms16[ms_rows * cols..].iter().all(|&b| b == 0),
            "C3d_mul_sigmoid_to_f16 tail rows must be zero"
        );
        let mut got_ms16: Vec<f32> = raw_ms16[..ms_rows * cols]
            .iter()
            .map(|&b| f16_bits_to_f32(b))
            .collect();
        let (a1, r1) = check_parity(
            "C3d_mul_sigmoid_strided_f32",
            &want_ms,
            &mut got_ms32,
            1e-5,
            1e-5,
            false,
        )?;
        let (a2, r2) = check_parity(
            "C3d_mul_sigmoid_strided_to_f16",
            &want_ms,
            &mut got_ms16,
            2.5e-3,
            2.5e-3,
            false,
        )?;
        record(a1, r1, 1e-5, 1e-5);
        record(a2, r2, 2.5e-3, 2.5e-3);
    }

    // -----------------------------------------------------------------------
    // C4. Global 16:1 GQA (32Q/2KV, HD=128, NoPE) paged attention
    // -----------------------------------------------------------------------
    {
        let qh = 32usize;
        let kvh = 2usize;
        let hd = 128usize;
        let page_size = 32usize;
        let kv_len = 2050usize;
        let num_pages = kv_len.div_ceil(page_size);
        let page_table_vals: Vec<u32> = (0..num_pages as u32).rev().collect();
        let pt_buf = device
            .buffer_from_bytes(&u32_bytes(&page_table_vals))
            .map_err(|e| gpu_err("C4 pt", e))?;
        let k_all = prng_f32(kv_len * kvh * hd, 1401, 0.8);
        let v_all = prng_f32(kv_len * kvh * hd, 1402, 0.8);
        let k_buf = device
            .buffer_from_bytes(&f32_bytes(&k_all))
            .map_err(|e| gpu_err("C4 k", e))?;
        let v_buf = device
            .buffer_from_bytes(&f32_bytes(&v_all))
            .map_err(|e| gpu_err("C4 v", e))?;
        let q_prefill_tokens = 67usize;
        let q_prefill = prng_f32(q_prefill_tokens * qh * hd, 1403, 0.8);
        let q_dec = prng_f32(qh * hd, 1404, 0.8);
        let q_prefill_buf = device
            .buffer_from_bytes(&f32_bytes(&q_prefill))
            .map_err(|e| gpu_err("C4 q_pre", e))?;
        let q_dec_buf = device
            .buffer_from_bytes(&f32_bytes(&q_dec))
            .map_err(|e| gpu_err("C4 q_dec", e))?;
        let scale = 1.0 / (hd as f32).sqrt();

        for (fmt, ta, tr) in [
            (KvFormat::Bf16, 1.5e-2f32, 1.5e-2f32),
            (KvFormat::Int8, 3.5e-2f32, 3.5e-2f32),
        ] {
            let layout = KvPoolLayout::new(fmt, 1, page_size, kvh, hd)
                .map_err(|e| gpu_err("C4 layout", e))?;
            let pool =
                KvPagePool::new(&device, layout, num_pages).map_err(|e| gpu_err("C4 pool", e))?;
            let enc = device.encode().map_err(|e| gpu_err("C4 write enc", e))?;
            encode_k_rmsnorm_unit_scale_rope_paged(
                &enc,
                layout,
                &k_buf,
                pool.buffer(),
                &pt_buf,
                None,
                PagedKUnitNormArgs {
                    attn_layer: 0,
                    num_kv_heads: kvh,
                    head_dim: hd,
                    rotary_dim: 0,
                    tokens: kv_len,
                    src_row_stride: kvh * hd,
                    start_pos: 0,
                    eps: 1e-5,
                    scale: 1.0,
                    rope_theta: 0.0,
                    round_bf16: false,
                },
            )
            .map_err(|e| gpu_err("C4 k write", e))?;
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
            .map_err(|e| gpu_err("C4 v write", e))?;
            enc.finish().map_err(|e| gpu_err("C4 write finish", e))?;

            // Read back stored K/V to build exact storage-matched FP64 reference.
            let pool_bytes = pool.buffer().read_bytes();
            let mut k_ref_lin = vec![0.0f32; kv_len * kvh * hd];
            let mut v_ref_lin = vec![0.0f32; kv_len * kvh * hd];
            for pos in 0..kv_len {
                let phys = page_table_vals[pos / page_size] as usize;
                let in_page = pos % page_size;
                let slot_base = phys * layout.slot_bytes();
                for h in 0..kvh {
                    let k_vals =
                        read_paged_k_f32(&pool_bytes, layout, 0, &page_table_vals, pos, h, kvh, hd);
                    let dst_off = (pos * kvh + h) * hd;
                    k_ref_lin[dst_off..dst_off + hd].copy_from_slice(&k_vals);
                    let v_off_base = slot_base + layout.v_offset(0) as usize;
                    let row_idx = in_page * kvh + h;
                    match fmt {
                        KvFormat::Bf16 => {
                            let off = v_off_base + row_idx * hd * 2;
                            for d in 0..hd {
                                let bits = u16::from_le_bytes([
                                    pool_bytes[off + 2 * d],
                                    pool_bytes[off + 2 * d + 1],
                                ]);
                                v_ref_lin[dst_off + d] = f32::from_bits(u32::from(bits) << 16);
                            }
                        }
                        KvFormat::Int8 => {
                            let off = v_off_base + row_idx * hd;
                            let sc_off =
                                slot_base + layout.v_scale_offset(0) as usize + row_idx * 4;
                            let sc = f32::from_le_bytes([
                                pool_bytes[sc_off],
                                pool_bytes[sc_off + 1],
                                pool_bytes[sc_off + 2],
                                pool_bytes[sc_off + 3],
                            ]);
                            for d in 0..hd {
                                v_ref_lin[dst_off + d] = (pool_bytes[off + d] as i8) as f32 * sc;
                            }
                        }
                        KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                    }
                }
            }

            // Decode at seq_len = 2050
            let dec_shape = AttentionShape {
                tokens: 1,
                qheads: qh,
                kv_heads: kvh,
                head_dim: hd,
                capacity: kv_len,
                offset: kv_len - 1,
                scale,
            };
            let out_dec = device
                .buffer(qh * hd * 4)
                .map_err(|e| gpu_err("C4 out_dec", e))?;
            let enc = device.encode().map_err(|e| gpu_err("C4 dec enc", e))?;
            encode_attention_paged(
                &enc,
                layout,
                0,
                dec_shape,
                &q_dec_buf,
                pool.buffer(),
                &pt_buf,
                &out_dec,
            )
            .map_err(|e| gpu_err("C4 dec", e))?;
            enc.finish().map_err(|e| gpu_err("C4 dec finish", e))?;
            let want_dec = cpu_swa_causal_f64(
                &q_dec,
                &k_ref_lin,
                &v_ref_lin,
                None,
                qh,
                kvh,
                hd,
                1,
                kv_len - 1,
                kv_len,
                kv_len,
                scale,
            );
            let mut got_dec = out_dec.read_f32().map_err(|e| gpu_err("C4 dec read", e))?;
            let (a, r) = check_parity(
                &format!("C4_paged_dec_{fmt:?}"),
                &want_dec,
                &mut got_dec,
                ta,
                tr,
                false,
            )?;
            record(a, r, ta, tr);

            // Prefill MMA at tokens = 67 (starting at offset = kv_len - 67)
            let pre_offset = kv_len - q_prefill_tokens;
            let pre_shape = AttentionShape {
                tokens: q_prefill_tokens,
                qheads: qh,
                kv_heads: kvh,
                head_dim: hd,
                capacity: kv_len,
                offset: pre_offset,
                scale,
            };
            let want_pre = cpu_swa_causal_f64(
                &q_prefill,
                &k_ref_lin,
                &v_ref_lin,
                None,
                qh,
                kvh,
                hd,
                q_prefill_tokens,
                pre_offset,
                kv_len,
                kv_len,
                scale,
            );
            let out_pre = device
                .buffer(q_prefill_tokens * qh * hd * 4)
                .map_err(|e| gpu_err("C4 out_pre", e))?;
            let enc = device.encode().map_err(|e| gpu_err("C4 pre enc", e))?;
            encode_attention_prefill_mma_paged(
                &enc,
                layout,
                0,
                pre_shape,
                &q_prefill_buf,
                pool.buffer(),
                &pt_buf,
                &out_pre,
            )
            .map_err(|e| gpu_err("C4 pre mma", e))?;
            enc.finish().map_err(|e| gpu_err("C4 pre finish", e))?;
            let mut got_pre = out_pre.read_f32().map_err(|e| gpu_err("C4 pre read", e))?;
            let (a, r) = check_parity(
                &format!("C4_paged_mma_{fmt:?}"),
                &want_pre,
                &mut got_pre,
                ta,
                tr,
                false,
            )?;
            record(a, r, ta, tr);

            if device.supports_tensor_matmul() {
                let enc = device.encode().map_err(|e| gpu_err("C4 tensor enc", e))?;
                encode_attention_prefill_tensor_paged(
                    &enc,
                    layout,
                    0,
                    pre_shape,
                    &q_prefill_buf,
                    pool.buffer(),
                    &pt_buf,
                    &out_pre,
                )
                .map_err(|e| gpu_err("C4 pre tensor", e))?;
                enc.finish().map_err(|e| gpu_err("C4 tensor finish", e))?;
                let mut got_t = out_pre
                    .read_f32()
                    .map_err(|e| gpu_err("C4 tensor read", e))?;
                let (a, r) = check_parity(
                    &format!("C4_paged_tensor_{fmt:?}"),
                    &want_pre,
                    &mut got_t,
                    ta,
                    tr,
                    false,
                )?;
                record(a, r, ta, tr);

                let plan = tensor_split_decode_attn_plan(layout, dec_shape)
                    .map_err(|e| gpu_err("C4 bq16 plan", e))?;
                let partial = device
                    .buffer(plan.partial_bytes)
                    .map_err(|e| gpu_err("C4 partial", e))?;
                let meta = device
                    .buffer(plan.meta_bytes)
                    .map_err(|e| gpu_err("C4 meta", e))?;
                let enc = device.encode().map_err(|e| gpu_err("C4 bq16 enc", e))?;
                encode_attention_decode_tensor_paged_split(
                    &enc,
                    layout,
                    0,
                    dec_shape,
                    &q_dec_buf,
                    pool.buffer(),
                    &pt_buf,
                    &partial,
                    &meta,
                    &out_dec,
                )
                .map_err(|e| gpu_err("C4 bq16", e))?;
                enc.finish().map_err(|e| gpu_err("C4 bq16 finish", e))?;
                let mut got_bq16 = out_dec.read_f32().map_err(|e| gpu_err("C4 bq16 read", e))?;
                let (a, r) = check_parity(
                    &format!("C4_paged_bq16_{fmt:?}"),
                    &want_dec,
                    &mut got_bq16,
                    ta,
                    tr,
                    false,
                )?;
                record(a, r, ta, tr);
            }
        }
    }

    // -----------------------------------------------------------------------
    // C5. Local SWA ring KV prep, exact 2047/2048/2049 eviction boundary, and
    //     non-power-of-two ring_capacity=2304 wraparound + fused sigmoid gate
    // -----------------------------------------------------------------------
    {
        let qh = 32usize;
        let kvh = 2usize;
        let hd = 128usize;
        let win = 2048usize;
        let cap = 2304usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let total_kv = 2501usize;
        let k_raw = prng_f32(total_kv * kvh * hd, 1501, 0.8);
        let v_raw = prng_f32(total_kv * kvh * hd, 1502, 0.8);
        // Build ring buffers in 256-row non-clobbering chunks using the GPU prep kernel.
        let k_f32_buf = device
            .buffer(cap * kvh * hd * 4)
            .map_err(|e| gpu_err("C5 k_f32", e))?;
        let v_f32_buf = device
            .buffer(cap * kvh * hd * 4)
            .map_err(|e| gpu_err("C5 v_f32", e))?;
        let k_bf16_buf = device
            .buffer(cap * kvh * hd * 2)
            .map_err(|e| gpu_err("C5 k_bf16", e))?;
        let v_bf16_buf = device
            .buffer(cap * kvh * hd * 2)
            .map_err(|e| gpu_err("C5 v_bf16", e))?;
        let k_all_src = device
            .buffer_from_bytes(&f32_bytes(&k_raw))
            .map_err(|e| gpu_err("C5 k_src", e))?;
        let v_all_src = device
            .buffer_from_bytes(&f32_bytes(&v_raw))
            .map_err(|e| gpu_err("C5 v_src", e))?;

        // Write [0..2048) then [2048..2501) in separate dispatches so no two threads race on wrapped slots.
        let enc = device.encode().map_err(|e| gpu_err("C5 prep enc", e))?;
        for (chunk_start, chunk_len) in [(0usize, 2048usize), (2048usize, total_kv - 2048usize)] {
            let k_slice = k_all_src
                .byte_slice(chunk_start * kvh * hd * 4, chunk_len * kvh * hd * 4)
                .map_err(|e| gpu_err("C5 k slice", e))?;
            let v_slice = v_all_src
                .byte_slice(chunk_start * kvh * hd * 4, chunk_len * kvh * hd * 4)
                .map_err(|e| gpu_err("C5 v slice", e))?;
            for (dtype, kr, vr) in [
                (SwaRingDtype::F32, &k_f32_buf, &v_f32_buf),
                (SwaRingDtype::Bf16, &k_bf16_buf, &v_bf16_buf),
            ] {
                encode_kv_rmsnorm_unit_scale_rope_ring(
                    &enc,
                    &k_slice,
                    &v_slice,
                    kr,
                    vr,
                    None,
                    SwaRingKvPrepArgs {
                        dtype,
                        num_kv_heads: kvh,
                        head_dim: hd,
                        rotary_dim: hd,
                        tokens: chunk_len,
                        k_src_row_stride: kvh * hd,
                        v_src_row_stride: kvh * hd,
                        start_pos: chunk_start,
                        ring_capacity: cap,
                        eps: 1e-5,
                        k_scale: 1.0,
                        rope_theta: 500_000.0,
                        round_bf16: dtype == SwaRingDtype::Bf16,
                    },
                )
                .map_err(|e| gpu_err("C5 prep", e))?;
            }
            enc.buffer_barrier(&k_f32_buf);
            enc.buffer_barrier(&v_f32_buf);
            enc.buffer_barrier(&k_bf16_buf);
            enc.buffer_barrier(&v_bf16_buf);
        }
        enc.finish().map_err(|e| gpu_err("C5 prep finish", e))?;

        // Wait: overwrite physical slot 0 value directly after prep for pos=2048 poison check
        // (token 0 already wrapped by pos=2304, so test exact 2047/2048 boundary cleanly on a
        // fresh ring holding [0..2049] first!).
        let k_b_f32 = device
            .buffer(cap * kvh * hd * 4)
            .map_err(|e| gpu_err("C5b k_f32", e))?;
        let v_b_f32 = device
            .buffer(cap * kvh * hd * 4)
            .map_err(|e| gpu_err("C5b v_f32", e))?;
        let k_b_bf16 = device
            .buffer(cap * kvh * hd * 2)
            .map_err(|e| gpu_err("C5b k_bf16", e))?;
        let v_b_bf16 = device
            .buffer(cap * kvh * hd * 2)
            .map_err(|e| gpu_err("C5b v_bf16", e))?;
        let enc = device.encode().map_err(|e| gpu_err("C5b prep enc", e))?;
        for (dtype, kr, vr) in [
            (SwaRingDtype::F32, &k_b_f32, &v_b_f32),
            (SwaRingDtype::Bf16, &k_b_bf16, &v_b_bf16),
        ] {
            encode_kv_rmsnorm_unit_scale_rope_ring(
                &enc,
                &k_all_src,
                &v_all_src,
                kr,
                vr,
                None,
                SwaRingKvPrepArgs {
                    dtype,
                    num_kv_heads: kvh,
                    head_dim: hd,
                    rotary_dim: hd,
                    tokens: 2049,
                    k_src_row_stride: kvh * hd,
                    v_src_row_stride: kvh * hd,
                    start_pos: 0,
                    ring_capacity: cap,
                    eps: 1e-5,
                    k_scale: 1.0,
                    rope_theta: 500_000.0,
                    round_bf16: dtype == SwaRingDtype::Bf16,
                },
            )
            .map_err(|e| gpu_err("C5b prep", e))?;
        }
        enc.finish().map_err(|e| gpu_err("C5b prep finish", e))?;

        // Poison slot 0 in BOTH post-prep K and V rings (after RMSNorm prep so K is not
        // normalized back down) so any off-by-one evicted read at q_pos=2048 explodes.
        let poison_f32 = vec![1.0e4f32; kvh * hd];
        let poison_bf16: Vec<u16> = poison_f32.iter().map(|&x| bf16_rne_bits(x)).collect();
        let mut kb_f32_host = k_b_f32.read_f32().map_err(|e| gpu_err("C5b read kb", e))?;
        kb_f32_host[0..kvh * hd].copy_from_slice(&poison_f32);
        let mut kb_f32_mut = k_b_f32.clone();
        kb_f32_mut
            .write_bytes(&f32_bytes(&kb_f32_host))
            .map_err(|e| gpu_err("C5b write kb f32", e))?;
        let mut kb_bf16_raw = read_u16_le(&k_b_bf16.read_bytes());
        kb_bf16_raw[0..kvh * hd].copy_from_slice(&poison_bf16);
        let mut kb_bf16_mut = k_b_bf16.clone();
        kb_bf16_mut
            .write_bytes(&u16_bytes(&kb_bf16_raw))
            .map_err(|e| gpu_err("C5b write kb bf16", e))?;
        let mut vb_f32_host = v_b_f32.read_f32().map_err(|e| gpu_err("C5b read vb", e))?;
        vb_f32_host[0..kvh * hd].copy_from_slice(&poison_f32);
        let mut vb_f32_mut = v_b_f32.clone();
        vb_f32_mut
            .write_bytes(&f32_bytes(&vb_f32_host))
            .map_err(|e| gpu_err("C5b write vb f32", e))?;
        let mut vb_bf16_raw = read_u16_le(&v_b_bf16.read_bytes());
        vb_bf16_raw[0..kvh * hd].copy_from_slice(&poison_bf16);
        let mut vb_bf16_mut = v_b_bf16.clone();
        vb_bf16_mut
            .write_bytes(&u16_bytes(&vb_bf16_raw))
            .map_err(|e| gpu_err("C5b write vb bf16", e))?;

        let kb_bf16_host: Vec<f32> = kb_bf16_raw
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let vb_bf16_host: Vec<f32> = vb_bf16_raw
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let q_dec = prng_f32(qh * hd, 1510, 0.8);
        let q_dec_buf = device
            .buffer_from_bytes(&f32_bytes(&q_dec))
            .map_err(|e| gpu_err("C5 q_dec", e))?;
        let out_dec = device
            .buffer(qh * hd * 4)
            .map_err(|e| gpu_err("C5 out_dec", e))?;

        for q_pos in [2047usize, 2048usize] {
            let args_f32 = SwaRingAttnArgs {
                dtype: SwaRingDtype::F32,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim: hd,
                tokens: 1,
                start_pos: q_pos,
                window_size: win,
                ring_capacity: cap,
                q_row_stride: qh * hd,
                gate_row_stride: qh * hd,
                out_row_stride: qh * hd,
                scale,
            };
            let enc = device.encode().map_err(|e| gpu_err("C5b dec enc", e))?;
            encode_swa_ring_attn(
                &enc, &q_dec_buf, &k_b_f32, &v_b_f32, None, &out_dec, args_f32,
            )
            .map_err(|e| gpu_err("C5b f32", e))?;
            enc.finish().map_err(|e| gpu_err("C5b f32 fin", e))?;
            let want_f32 = cpu_swa_causal_f64(
                &q_dec,
                &kb_f32_host,
                &vb_f32_host,
                None,
                qh,
                kvh,
                hd,
                1,
                q_pos,
                win,
                cap,
                scale,
            );
            let mut got_f32 = out_dec.read_f32().map_err(|e| gpu_err("C5b f32 read", e))?;
            let (a, r) = check_parity(
                &format!("C5a_swa_f32_pos_{q_pos}"),
                &want_f32,
                &mut got_f32,
                1e-4,
                1e-4,
                false,
            )?;
            record(a, r, 1e-4, 1e-4);

            let args_bf16 = SwaRingAttnArgs {
                dtype: SwaRingDtype::Bf16,
                ..args_f32
            };
            let enc = device.encode().map_err(|e| gpu_err("C5b bf16 enc", e))?;
            encode_swa_ring_attn(
                &enc, &q_dec_buf, &k_b_bf16, &v_b_bf16, None, &out_dec, args_bf16,
            )
            .map_err(|e| gpu_err("C5b bf16", e))?;
            enc.finish().map_err(|e| gpu_err("C5b bf16 fin", e))?;
            let want_bf16 = cpu_swa_causal_f64(
                &q_dec,
                &kb_bf16_host,
                &vb_bf16_host,
                None,
                qh,
                kvh,
                hd,
                1,
                q_pos,
                win,
                cap,
                scale,
            );
            let mut got_bf16 = out_dec
                .read_f32()
                .map_err(|e| gpu_err("C5b bf16 read", e))?;
            let (a, r) = check_parity(
                &format!("C5a_swa_bf16_pos_{q_pos}"),
                &want_bf16,
                &mut got_bf16,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            record(a, r, 1.5e-2, 1.5e-2);

            if device.supports_swa_attn_tensor() {
                let split_count = 8usize;
                let partial = device
                    .buffer(split_count * qh * hd * 4)
                    .map_err(|e| gpu_err("C5b partial", e))?;
                let meta = device
                    .buffer(split_count * qh * 2 * 4)
                    .map_err(|e| gpu_err("C5b meta", e))?;
                let enc = device.encode().map_err(|e| gpu_err("C5b bq16 enc", e))?;
                encode_swa_ring_attn_split_tensor_bq16_hd128_bf16(
                    &enc,
                    &q_dec_buf,
                    &k_b_bf16,
                    &v_b_bf16,
                    &partial,
                    &meta,
                    &out_dec,
                    args_bf16,
                    split_count,
                )
                .map_err(|e| gpu_err("C5b bq16", e))?;
                enc.finish().map_err(|e| gpu_err("C5b bq16 fin", e))?;
                let mut got_t = out_dec
                    .read_f32()
                    .map_err(|e| gpu_err("C5b bq16 read", e))?;
                let (a, r) = check_parity(
                    &format!("C5a_swa_tensor_bq16_pos_{q_pos}"),
                    &want_bf16,
                    &mut got_t,
                    1.5e-2,
                    1.5e-2,
                    false,
                )?;
                record(a, r, 1.5e-2, 1.5e-2);
            }
        }

        // (b) Multi-row prefill tokens=73 straddling ring wraparound (start_pos=2260, cap=2304) + gate
        let k_f32_host = k_f32_buf
            .read_f32()
            .map_err(|e| gpu_err("C5c read kf32", e))?;
        let v_f32_host = v_f32_buf
            .read_f32()
            .map_err(|e| gpu_err("C5c read vf32", e))?;
        let k_bf16_host: Vec<f32> = read_u16_le(&k_bf16_buf.read_bytes())
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let v_bf16_host: Vec<f32> = read_u16_le(&v_bf16_buf.read_bytes())
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let pre_tokens = 73usize;
        let pre_start = 2260usize;
        let q_pre = prng_f32(pre_tokens * qh * hd, 1520, 0.7);
        let g_pre = prng_f32(pre_tokens * qh * hd, 1521, 1.0);
        let q_pre_buf = device
            .buffer_from_bytes(&f32_bytes(&q_pre))
            .map_err(|e| gpu_err("C5c q", e))?;
        let g_pre_buf = device
            .buffer_from_bytes(&f32_bytes(&g_pre))
            .map_err(|e| gpu_err("C5c g", e))?;
        let out_pre = device
            .buffer(pre_tokens * qh * hd * 4)
            .map_err(|e| gpu_err("C5c out", e))?;

        let want_pre_f32 = cpu_swa_causal_f64(
            &q_pre,
            &k_f32_host,
            &v_f32_host,
            Some(&g_pre),
            qh,
            kvh,
            hd,
            pre_tokens,
            pre_start,
            win,
            cap,
            scale,
        );
        let want_pre_bf16 = cpu_swa_causal_f64(
            &q_pre,
            &k_bf16_host,
            &v_bf16_host,
            Some(&g_pre),
            qh,
            kvh,
            hd,
            pre_tokens,
            pre_start,
            win,
            cap,
            scale,
        );

        let args_pre_f32 = SwaRingAttnArgs {
            dtype: SwaRingDtype::F32,
            num_q_heads: qh,
            num_kv_heads: kvh,
            head_dim: hd,
            tokens: pre_tokens,
            start_pos: pre_start,
            window_size: win,
            ring_capacity: cap,
            q_row_stride: qh * hd,
            gate_row_stride: qh * hd,
            out_row_stride: qh * hd,
            scale,
        };
        let args_pre_bf16 = SwaRingAttnArgs {
            dtype: SwaRingDtype::Bf16,
            ..args_pre_f32
        };
        let enc = device.encode().map_err(|e| gpu_err("C5c enc", e))?;
        encode_swa_ring_attn_prefill_mma_hd128(
            &enc,
            &q_pre_buf,
            &k_f32_buf,
            &v_f32_buf,
            Some(&g_pre_buf),
            &out_pre,
            args_pre_f32,
        )
        .map_err(|e| gpu_err("C5c mma f32", e))?;
        enc.finish().map_err(|e| gpu_err("C5c mma f32 fin", e))?;
        let mut got_mma_f32 = out_pre
            .read_f32()
            .map_err(|e| gpu_err("C5c mma f32 rd", e))?;
        let (a, r) = check_parity(
            "C5b_swa_mma_wrap_f32_gated",
            &want_pre_f32,
            &mut got_mma_f32,
            1.5e-2,
            1.5e-2,
            false,
        )?;
        record(a, r, 1.5e-2, 1.5e-2);

        let enc = device.encode().map_err(|e| gpu_err("C5c enc2", e))?;
        encode_swa_ring_attn_prefill_mma_hd128(
            &enc,
            &q_pre_buf,
            &k_bf16_buf,
            &v_bf16_buf,
            Some(&g_pre_buf),
            &out_pre,
            args_pre_bf16,
        )
        .map_err(|e| gpu_err("C5c mma bf16", e))?;
        enc.finish().map_err(|e| gpu_err("C5c mma bf16 fin", e))?;
        let mut got_mma_bf16 = out_pre
            .read_f32()
            .map_err(|e| gpu_err("C5c mma bf16 rd", e))?;
        let (a, r) = check_parity(
            "C5b_swa_mma_wrap_bf16_gated",
            &want_pre_bf16,
            &mut got_mma_bf16,
            1.5e-2,
            1.5e-2,
            false,
        )?;
        record(a, r, 1.5e-2, 1.5e-2);

        if device.supports_swa_attn_tensor() {
            let enc = device.encode().map_err(|e| gpu_err("C5c t enc", e))?;
            encode_swa_ring_attn_tensor_hd128_bf16(
                &enc,
                &q_pre_buf,
                &k_bf16_buf,
                &v_bf16_buf,
                Some(&g_pre_buf),
                &out_pre,
                args_pre_bf16,
            )
            .map_err(|e| gpu_err("C5c tensor", e))?;
            enc.finish().map_err(|e| gpu_err("C5c tensor fin", e))?;
            let mut got_t = out_pre
                .read_f32()
                .map_err(|e| gpu_err("C5c tensor rd", e))?;
            let (a, r) = check_parity(
                "C5b_swa_tensor_wrap_bf16_gated",
                &want_pre_bf16,
                &mut got_t,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            record(a, r, 1.5e-2, 1.5e-2);

            // C5c. Causal BQ=64 Split-KV `swa_ring_attn_split_tensor_hd128_bf16` (FP32 & FP16 gated)
            let causal_tokens = 16usize;
            let causal_start = 2296usize; // straddles wraparound at cap = 2304
            let q_c = prng_f32(causal_tokens * qh * hd, 1550, 0.7);
            let g_c = prng_f32(causal_tokens * qh * hd, 1551, 1.0);
            let q_c_buf = device
                .buffer_from_bytes(&f32_bytes(&q_c))
                .map_err(|e| gpu_err("C5c split q", e))?;
            let g_c_buf = device
                .buffer_from_bytes(&f32_bytes(&g_c))
                .map_err(|e| gpu_err("C5c split g", e))?;
            let split_count = 8usize;
            let partial = device
                .buffer(split_count * causal_tokens * qh * hd * 4)
                .map_err(|e| gpu_err("C5c partial", e))?;
            let meta = device
                .buffer(split_count * causal_tokens * qh * 2 * 4)
                .map_err(|e| gpu_err("C5c meta", e))?;
            let out_c32 = device
                .buffer(causal_tokens * qh * hd * 4)
                .map_err(|e| gpu_err("C5c out32", e))?;
            let out_c16 = device
                .buffer(causal_tokens * qh * hd * 2)
                .map_err(|e| gpu_err("C5c out16", e))?;
            let args_c = SwaRingAttnArgs {
                dtype: SwaRingDtype::Bf16,
                tokens: causal_tokens,
                start_pos: causal_start,
                ..args_pre_bf16
            };
            let enc = device.encode().map_err(|e| gpu_err("C5c split enc", e))?;
            encode_swa_ring_attn_split_tensor_hd128_bf16(
                &enc,
                &q_c_buf,
                &k_bf16_buf,
                &v_bf16_buf,
                Some(&g_c_buf),
                &partial,
                &meta,
                &out_c32,
                args_c,
                split_count,
                false,
            )
            .map_err(|e| gpu_err("C5c split f32", e))?;
            encode_swa_ring_attn_split_tensor_hd128_bf16(
                &enc,
                &q_c_buf,
                &k_bf16_buf,
                &v_bf16_buf,
                Some(&g_c_buf),
                &partial,
                &meta,
                &out_c16,
                args_c,
                split_count,
                true,
            )
            .map_err(|e| gpu_err("C5c split f16", e))?;
            enc.finish().map_err(|e| gpu_err("C5c split fin", e))?;
            let want_c = cpu_swa_causal_f64(
                &q_c,
                &k_bf16_host,
                &v_bf16_host,
                Some(&g_c),
                qh,
                kvh,
                hd,
                causal_tokens,
                causal_start,
                win,
                cap,
                scale,
            );
            let mut got_c32 = out_c32
                .read_f32()
                .map_err(|e| gpu_err("C5c split rd32", e))?;
            let mut got_c16: Vec<f32> = read_u16_le(&out_c16.read_bytes())
                .into_iter()
                .map(f16_bits_to_f32)
                .collect();
            let (a1, r1) = check_parity(
                "C5c_swa_split_bq64_bf16_f32",
                &want_c,
                &mut got_c32,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            let (a2, r2) = check_parity(
                "C5c_swa_split_bq64_bf16_f16",
                &want_c,
                &mut got_c16,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            record(a1, r1, 1.5e-2, 1.5e-2);
            record(a2, r2, 1.5e-2, 1.5e-2);
        }
    }

    // -----------------------------------------------------------------------
    // C6. 16-node speculative tree SWA ring attention across 2047->0 wrap +
    //     hazard-free bitwise-exact kv_compact_tree_ring
    // -----------------------------------------------------------------------
    {
        let qh = 32usize;
        let kvh = 2usize;
        let hd = 128usize;
        let win = 2048usize;
        // Minimum non-clobbering ring capacity for `tokens = 16` tree verify is `window + tokens - 1`.
        // At `start_pos = 2058`, `[2058..2074)` physically wraps across `2063 -> 0..9` while leaving
        // every retained prefix slot `[11..2058)` untouched for root node 0 (`min_k = 11`).
        let cap = 2064usize;
        let start_pos = 2058usize;
        let tokens = 16usize;
        let scale = 1.0 / (hd as f32).sqrt();
        // Tree topology: root 0 -> chains (0,1,2,3), (0,4,5,6,7), (0,4,8,9), (0,10,11,12,13,14), (0,4,15)
        let depths: [u32; 16] = [0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 1, 2, 3, 4, 5, 2];
        let parents: [usize; 16] = [0, 0, 1, 2, 0, 4, 5, 6, 4, 8, 0, 10, 11, 12, 13, 4];
        let mut anc_masks = [0u32; 16];
        for (i, slot) in anc_masks.iter_mut().enumerate().take(tokens) {
            let mut m = 1u32 << i;
            let mut cur = i;
            while cur != 0 {
                cur = parents[cur];
                m |= 1u32 << cur;
            }
            *slot = m;
        }
        let k_f32_vals = prng_f32(cap * kvh * hd, 1601, 0.7);
        let v_f32_vals = prng_f32(cap * kvh * hd, 1602, 0.7);
        let k_bf16_bits: Vec<u16> = k_f32_vals.iter().map(|&x| bf16_rne_bits(x)).collect();
        let v_bf16_bits: Vec<u16> = v_f32_vals.iter().map(|&x| bf16_rne_bits(x)).collect();
        let k_bf16_f32: Vec<f32> = k_bf16_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let v_bf16_f32: Vec<f32> = v_bf16_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let k_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&k_f32_vals))
            .map_err(|e| gpu_err("C6 k32", e))?;
        let v_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&v_f32_vals))
            .map_err(|e| gpu_err("C6 v32", e))?;
        let k_bf16_buf = device
            .buffer_from_bytes(&u16_bytes(&k_bf16_bits))
            .map_err(|e| gpu_err("C6 k16", e))?;
        let v_bf16_buf = device
            .buffer_from_bytes(&u16_bytes(&v_bf16_bits))
            .map_err(|e| gpu_err("C6 v16", e))?;
        let q_tree = prng_f32(tokens * qh * hd, 1603, 0.7);
        let g_tree = prng_f32(tokens * qh * hd, 1604, 0.9);
        let q_buf = device
            .buffer_from_bytes(&f32_bytes(&q_tree))
            .map_err(|e| gpu_err("C6 q", e))?;
        let g_buf = device
            .buffer_from_bytes(&f32_bytes(&g_tree))
            .map_err(|e| gpu_err("C6 g", e))?;
        let out = device
            .buffer(tokens * qh * hd * 4)
            .map_err(|e| gpu_err("C6 out", e))?;

        let want_tree_f32 = cpu_swa_tree_f64(
            &q_tree,
            &k_f32_vals,
            &v_f32_vals,
            Some(&g_tree),
            qh,
            kvh,
            hd,
            tokens,
            start_pos,
            win,
            cap,
            scale,
            &depths,
            &anc_masks,
        );
        let want_tree_bf16 = cpu_swa_tree_f64(
            &q_tree,
            &k_bf16_f32,
            &v_bf16_f32,
            Some(&g_tree),
            qh,
            kvh,
            hd,
            tokens,
            start_pos,
            win,
            cap,
            scale,
            &depths,
            &anc_masks,
        );

        let args_tree_f32 = SwaRingTreeAttnArgs {
            dtype: SwaRingDtype::F32,
            num_q_heads: qh,
            num_kv_heads: kvh,
            head_dim: hd,
            tokens,
            start_pos,
            window_size: win,
            ring_capacity: cap,
            q_row_stride: qh * hd,
            gate_row_stride: qh * hd,
            out_row_stride: qh * hd,
            scale,
            depths: &depths,
            anc_masks: &anc_masks,
        };
        let args_tree_bf16 = SwaRingTreeAttnArgs {
            dtype: SwaRingDtype::Bf16,
            ..args_tree_f32
        };

        let enc = device.encode().map_err(|e| gpu_err("C6 f32 enc", e))?;
        encode_swa_ring_attn_tree(
            &enc,
            &q_buf,
            &k_f32_buf,
            &v_f32_buf,
            Some(&g_buf),
            &out,
            args_tree_f32,
        )
        .map_err(|e| gpu_err("C6 f32", e))?;
        enc.finish().map_err(|e| gpu_err("C6 f32 fin", e))?;
        let mut got_f32 = out.read_f32().map_err(|e| gpu_err("C6 f32 rd", e))?;
        let (a, r) = check_parity(
            "C6a_swa_tree_f32",
            &want_tree_f32,
            &mut got_f32,
            1e-4,
            1e-4,
            false,
        )?;
        record(a, r, 1e-4, 1e-4);

        let enc = device.encode().map_err(|e| gpu_err("C6 bf16 enc", e))?;
        encode_swa_ring_attn_tree(
            &enc,
            &q_buf,
            &k_bf16_buf,
            &v_bf16_buf,
            Some(&g_buf),
            &out,
            args_tree_bf16,
        )
        .map_err(|e| gpu_err("C6 bf16", e))?;
        enc.finish().map_err(|e| gpu_err("C6 bf16 fin", e))?;
        let mut got_bf16 = out.read_f32().map_err(|e| gpu_err("C6 bf16 rd", e))?;
        let (a, r) = check_parity(
            "C6a_swa_tree_bf16",
            &want_tree_bf16,
            &mut got_bf16,
            1.5e-2,
            1.5e-2,
            false,
        )?;
        record(a, r, 1.5e-2, 1.5e-2);

        if device.supports_swa_attn_tensor() {
            let enc = device.encode().map_err(|e| gpu_err("C6 t enc", e))?;
            encode_swa_ring_attn_tree_tensor_hd128_bf16(
                &enc,
                &q_buf,
                &k_bf16_buf,
                &v_bf16_buf,
                Some(&g_buf),
                &out,
                args_tree_bf16,
            )
            .map_err(|e| gpu_err("C6 tensor", e))?;
            enc.finish().map_err(|e| gpu_err("C6 tensor fin", e))?;
            let mut got_t = out.read_f32().map_err(|e| gpu_err("C6 tensor rd", e))?;
            let (a, r) = check_parity(
                "C6a_swa_tree_tensor_bf16",
                &want_tree_bf16,
                &mut got_t,
                1.5e-2,
                1.5e-2,
                false,
            )?;
            record(a, r, 1.5e-2, 1.5e-2);

            // C6c. Split-KV `swa_ring_attn_tree_split_tensor_hd128_bf16` at tokens=8 and tokens=16
            //      with strided gate (`gate_row_stride = 8704`), FP32 + FP16 output, and
            //      corrupted-mask negative control.
            let g_stride = 8704usize;
            let g_col_off = 4608usize;
            for &(t_case, splits) in &[(8usize, 16usize), (16usize, 13usize)] {
                let g_qkvg = prng_f32(t_case * g_stride, 1650 + t_case as u64, 0.9);
                let g_dense: Vec<f32> = (0..t_case)
                    .flat_map(|r| {
                        g_qkvg[r * g_stride + g_col_off..r * g_stride + g_col_off + qh * hd]
                            .iter()
                            .copied()
                    })
                    .collect();
                let g_qkvg_buf = device
                    .buffer_from_bytes(&f32_bytes(&g_qkvg))
                    .map_err(|e| gpu_err("C6c gate", e))?;
                let g_view = g_qkvg_buf
                    .byte_slice(g_col_off * 4, g_qkvg.len() * 4 - g_col_off * 4)
                    .map_err(|e| gpu_err("C6c gate view", e))?;
                let partial = device
                    .buffer(splits * t_case * qh * hd * 4)
                    .map_err(|e| gpu_err("C6c partial", e))?;
                let meta = device
                    .buffer(splits * t_case * qh * 2 * 4)
                    .map_err(|e| gpu_err("C6c meta", e))?;
                let out_s32 = device
                    .buffer(t_case * qh * hd * 4)
                    .map_err(|e| gpu_err("C6c out32", e))?;
                let out_s16 = device
                    .buffer(t_case * qh * hd * 2)
                    .map_err(|e| gpu_err("C6c out16", e))?;
                let q_sub = q_buf
                    .byte_slice(0, t_case * qh * hd * 4)
                    .map_err(|e| gpu_err("C6c q view", e))?;
                let want_sub = cpu_swa_tree_f64(
                    &q_tree[..t_case * qh * hd],
                    &k_bf16_f32,
                    &v_bf16_f32,
                    Some(&g_dense),
                    qh,
                    kvh,
                    hd,
                    t_case,
                    start_pos,
                    win,
                    cap,
                    scale,
                    &depths[..t_case],
                    &anc_masks[..t_case],
                );
                let args_sub = SwaRingTreeAttnArgs {
                    tokens: t_case,
                    gate_row_stride: g_stride,
                    depths: &depths[..t_case],
                    anc_masks: &anc_masks[..t_case],
                    ..args_tree_bf16
                };
                let enc = device.encode().map_err(|e| gpu_err("C6c enc", e))?;
                encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                    &enc,
                    &q_sub,
                    &k_bf16_buf,
                    &v_bf16_buf,
                    Some(&g_view),
                    &partial,
                    &meta,
                    &out_s32,
                    args_sub,
                    splits,
                    false,
                )
                .map_err(|e| gpu_err("C6c f32", e))?;
                encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                    &enc,
                    &q_sub,
                    &k_bf16_buf,
                    &v_bf16_buf,
                    Some(&g_view),
                    &partial,
                    &meta,
                    &out_s16,
                    args_sub,
                    splits,
                    true,
                )
                .map_err(|e| gpu_err("C6c f16", e))?;
                enc.finish().map_err(|e| gpu_err("C6c fin", e))?;
                let mut got_s32 = out_s32.read_f32().map_err(|e| gpu_err("C6c rd32", e))?;
                let mut got_s16: Vec<f32> = read_u16_le(&out_s16.read_bytes())
                    .into_iter()
                    .map(f16_bits_to_f32)
                    .collect();
                let (a1, r1) = check_parity(
                    &format!("C6c_swa_tree_split_t{t_case}_f32"),
                    &want_sub,
                    &mut got_s32,
                    1.5e-2,
                    1.5e-2,
                    false,
                )?;
                let (a2, r2) = check_parity(
                    &format!("C6c_swa_tree_split_t{t_case}_f16"),
                    &want_sub,
                    &mut got_s16,
                    1.5e-2,
                    1.5e-2,
                    false,
                )?;
                record(a1, r1, 1.5e-2, 1.5e-2);
                record(a2, r2, 1.5e-2, 1.5e-2);

                // Negative control: flipping a single ancestor mask bit at short context
                // (`start_pos = 16`, so 1 tree node is ~5% of softmax mass) must break `1.5e-2`.
                if t_case == 16 {
                    let nc_start = 16usize;
                    let nc_splits = 2usize;
                    let mut bad_masks = anc_masks;
                    bad_masks[7] ^= 1u32 << 1; // erroneously allow node 7 to attend node 1
                    let args_nc_good = SwaRingTreeAttnArgs {
                        start_pos: nc_start,
                        ..args_sub
                    };
                    let args_nc_bad = SwaRingTreeAttnArgs {
                        start_pos: nc_start,
                        anc_masks: &bad_masks,
                        ..args_sub
                    };
                    let out_good = device
                        .buffer(t_case * qh * hd * 4)
                        .map_err(|e| gpu_err("C6c nc good out", e))?;
                    let out_bad = device
                        .buffer(t_case * qh * hd * 4)
                        .map_err(|e| gpu_err("C6c nc bad out", e))?;
                    let enc = device.encode().map_err(|e| gpu_err("C6c bad enc", e))?;
                    encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                        &enc,
                        &q_sub,
                        &k_bf16_buf,
                        &v_bf16_buf,
                        Some(&g_view),
                        &partial,
                        &meta,
                        &out_good,
                        args_nc_good,
                        nc_splits,
                        false,
                    )
                    .map_err(|e| gpu_err("C6c nc good", e))?;
                    encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                        &enc,
                        &q_sub,
                        &k_bf16_buf,
                        &v_bf16_buf,
                        Some(&g_view),
                        &partial,
                        &meta,
                        &out_bad,
                        args_nc_bad,
                        nc_splits,
                        false,
                    )
                    .map_err(|e| gpu_err("C6c bad", e))?;
                    enc.finish().map_err(|e| gpu_err("C6c bad fin", e))?;
                    let got_good = out_good
                        .read_f32()
                        .map_err(|e| gpu_err("C6c nc good rd", e))?;
                    let got_bad = out_bad.read_f32().map_err(|e| gpu_err("C6c bad rd", e))?;
                    let max_bad_diff = got_bad
                        .iter()
                        .zip(&got_good)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    if max_bad_diff <= 1.5e-2 {
                        return Err(format!(
                            "C6c corrupted-mask negative control failed (max_diff={max_bad_diff})"
                        ));
                    }
                }
            }
        }

        // Hazard-free compaction of accepted path [0, 4, 5, 6, 7] across 2047->0 wraparound.
        let kept = [0u32, 4, 5, 6, 7];
        let mut want_k32 = k_f32_vals.clone();
        let mut want_v32 = v_f32_vals.clone();
        let mut want_k16 = k_bf16_bits.clone();
        let mut want_v16 = v_bf16_bits.clone();
        let row_elems = kvh * hd;
        for (dst_i, &src_idx) in kept.iter().enumerate() {
            let dst_slot = (start_pos + dst_i) % cap;
            let src_slot = (start_pos + src_idx as usize) % cap;
            let d0 = dst_slot * row_elems;
            let s0 = src_slot * row_elems;
            want_k32[d0..d0 + row_elems].copy_from_slice(&k_f32_vals[s0..s0 + row_elems]);
            want_v32[d0..d0 + row_elems].copy_from_slice(&v_f32_vals[s0..s0 + row_elems]);
            want_k16[d0..d0 + row_elems].copy_from_slice(&k_bf16_bits[s0..s0 + row_elems]);
            want_v16[d0..d0 + row_elems].copy_from_slice(&v_bf16_bits[s0..s0 + row_elems]);
        }
        let enc = device.encode().map_err(|e| gpu_err("C6 compact enc", e))?;
        encode_kv_compact_tree_ring(
            &enc,
            SwaRingDtype::F32,
            &k_f32_buf,
            &v_f32_buf,
            kvh,
            hd,
            start_pos,
            cap,
            &kept,
        )
        .map_err(|e| gpu_err("C6 compact f32", e))?;
        encode_kv_compact_tree_ring(
            &enc,
            SwaRingDtype::Bf16,
            &k_bf16_buf,
            &v_bf16_buf,
            kvh,
            hd,
            start_pos,
            cap,
            &kept,
        )
        .map_err(|e| gpu_err("C6 compact bf16", e))?;
        enc.finish().map_err(|e| gpu_err("C6 compact fin", e))?;

        let got_k32 = k_f32_buf.read_f32().map_err(|e| gpu_err("C6 k32 rd", e))?;
        let got_v32 = v_f32_buf.read_f32().map_err(|e| gpu_err("C6 v32 rd", e))?;
        let got_k16 = read_u16_le(&k_bf16_buf.read_bytes());
        let got_v16 = read_u16_le(&v_bf16_buf.read_bytes());
        if got_k32
            .iter()
            .zip(&want_k32)
            .any(|(a, b)| a.to_bits() != b.to_bits())
            || got_v32
                .iter()
                .zip(&want_v32)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            || got_k16 != want_k16
            || got_v16 != want_v16
        {
            return Err("C6b_compact_tree_ring: bitwise mismatch across wraparound".into());
        }
        record(0.0, 0.0, 0.0, 0.0);
    }

    // -----------------------------------------------------------------------
    // C7. Output multiplier + final logit softcap (vec4 + scalar + disabled)
    // -----------------------------------------------------------------------
    {
        const TA: f32 = 2.0e-5;
        const TR: f32 = 2.0e-5;
        for (tag, count, scale, softcap) in [
            (
                "vec4_202048_cap20",
                202_048usize,
                1.0 / 26.0f32.sqrt(),
                20.0f32,
            ),
            (
                "scalar_1027_cap30",
                1_027usize,
                1.0 / 6656.0f32.sqrt(),
                30.0f32,
            ),
            ("disabled_1024", 1_024usize, 0.19611614f32, 0.0f32),
        ] {
            let mut input = prng_f32(count, 1701 + count as u64, 5000.0);
            input[0] = 0.0;
            input[1] = -0.0;
            input[2] = 5000.0;
            input[3] = -5000.0;
            input[4] = 1.0;
            let src = device
                .buffer_from_bytes(&f32_bytes(&input))
                .map_err(|e| gpu_err("C7 src", e))?;
            let dst = device
                .buffer(count * size_of::<f32>())
                .map_err(|e| gpu_err("C7 dst", e))?;
            let enc = device.encode().map_err(|e| gpu_err("C7 enc", e))?;
            encode_logit_scale_softcap_f32(&enc, &src, &dst, count, scale, softcap)
                .map_err(|e| gpu_err("C7 encode", e))?;
            enc.finish().map_err(|e| gpu_err("C7 finish", e))?;
            let mut got = dst.read_f32().map_err(|e| gpu_err("C7 read", e))?;
            let want: Vec<f32> = input
                .iter()
                .map(|&x| {
                    let z = x as f64 * scale as f64;
                    if softcap > 0.0 {
                        (softcap as f64 * (z / softcap as f64).clamp(-15.0, 15.0).tanh()) as f32
                    } else {
                        z as f32
                    }
                })
                .collect();
            let (a, r) =
                check_parity(&format!("C7_softcap_{tag}"), &want, &mut got, TA, TR, false)?;
            record(a, r, TA, TR);
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs,
        max_rel,
        tol_abs: worst_tol_abs,
        tol_rel: worst_tol_rel,
    })
}
