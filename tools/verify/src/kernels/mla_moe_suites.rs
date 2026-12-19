//! Dedicated GPU verification suites and negative controls for model-agnostic
//! Absorbed MLA, Compressed IndexPool DSA, 4-stream iHC / Engram, and
//! 512-expert `ClampedSwiGlu` MoE kernels.

use metal::nn::dsa::{
    encode_dsa_idx_compact_kv_ivg, encode_dsa_idx_pool, encode_dsa_idx_pool_mrope,
    encode_dsa_idx_pool_tree, encode_dsa_idx_q_mrope, encode_dsa_idx_q_rope,
    encode_dsa_idx_q_rope_tree, encode_dsa_idx_score, encode_dsa_idx_score_tree,
    encode_dsa_idx_select, encode_dsa_idx_select_tree, encode_dsa_idx_store, required_dsa_kernels,
    DsaPoolShape, DsaQRopeShape, DsaScoreShape, DsaSelectShape, DsaStoreShape,
    DEFAULT_DSA_MAX_KEYS, DEFAULT_DSA_NUM_HEADS, DEFAULT_DSA_TOP_POOLS, DSA_IDX_DIM,
    DSA_IVG_ROW_DIM, DSA_POOL_RATIO,
};
use metal::nn::ihc_engram::{
    encode_ihc_expand_4stream, encode_ihc_head_reduce, encode_ihc_post_scatter,
    encode_ihc_pre_reduce, encode_ngram_gate_apply_4stream, encode_ngram_per_head_norm,
    required_ihc_engram_kernels, IhcShape, NgramGateShape, NgramNormShape, NgramRowDtype,
    DEFAULT_ENGRAM_HEAD_DIM, DEFAULT_ENGRAM_NUM_HEADS, ENGRAM_EPS, IHC_NUM_STREAMS,
};
use metal::nn::loop_ops::{
    encode_moe_bucketed_gemm, encode_moe_indirect_gemv, encode_moe_route_topk,
    required_loop_ops_kernels, MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace,
    MoeScoringKind, MOE_E512_KERNELS,
};
use metal::nn::mla::{
    build_interleaved_mrope_selector, encode_mla_attend_tree_with_backend,
    encode_mla_attend_with_backend, encode_mla_compact_kv_tree, encode_mla_prep_q_mrope,
    encode_mla_prep_q_tree, encode_mla_prep_q_with_backend, encode_mla_vup_gate_with_backend,
    encode_mla_write_kv, encode_mla_write_kv_mrope, encode_mla_write_kv_tree,
    encode_mrope_trailing_interleaved_f16, encode_mrope_trailing_interleaved_f32,
    encode_rope_trailing_interleaved_f16, encode_rope_trailing_interleaved_f32,
    mla_splitk_workspace_bytes, required_mla_kernels, MlaAttendMode, MlaAttendShape, MlaBackend,
    MlaPrepQShape, MlaQuantWeight, MlaTreeSpec, MlaVupGateShape, MlaWriteKvShape,
    TrailingRopeShape, DEFAULT_TRAILING_MROPE_SECTION_64, MLA_FAST_KV_LORA, MLA_FAST_KV_ROW,
    MLA_FAST_QK_ROPE,
};
use metal::nn::moe::{
    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue,
    encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue,
    encode_moe_bucketed_gemm_tensor_with_epilogue,
    encode_moe_route_and_indirect_gemv_with_epilogue, MoeCombineEpilogue, MoeW13Weights,
};
use metal::nn::relpos_prefill::MoeTensorPrefillScratch;
use metal::nn::Buffer;

use super::{
    check_parity, f32_bytes, gpu_err, open_device, prng_f32, u16_bytes, u32_bytes, SuiteOutcome,
};

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(bf16_to_f32(bits))
}

fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if abs >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    if abs < 0x3300_0000 {
        return sign;
    }
    if abs < 0x3880_0000 {
        let exp = (abs >> 23) as i32;
        let shift = 113 - exp;
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let half_bit = 1u32 << (shift + 12);
        let mask = (half_bit << 1) - 1;
        let rem = mant & mask;
        let mut q = mant >> (shift + 13);
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let exp16 = (((abs >> 23) as i32) - 112) as u32;
    let mant23 = abs & 0x007F_FFFF;
    let rem = mant23 & 0x1FFF;
    let mut out = (exp16 << 10) | (mant23 >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out += 1;
    }
    sign | (out as u16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 113u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn f16_to_f64(bits: u16) -> f64 {
    f64::from(f16_to_f32(bits))
}

fn read_u16_vec(buf: &Buffer, count: usize) -> Result<Vec<u16>, String> {
    let raw = buf
        .read_range(0, count * 2)
        .map_err(|e| gpu_err("read u16 buffer", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

fn read_f32_vec(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * 4)
        .map_err(|e| gpu_err("read f32 buffer", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_i32_vec(buf: &Buffer, count: usize) -> Result<Vec<i32>, String> {
    let raw = buf
        .read_range(0, count * 4)
        .map_err(|e| gpu_err("read i32 buffer", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect())
}

struct AffineQuantFixture {
    packed: Vec<u32>,
    scales_bf16: Vec<u16>,
    biases_bf16: Vec<u16>,
    dequant_f64: Vec<f64>,
}

fn quantize_q8_g64(rows: usize, cols: usize, seed: u64, scale: f32) -> AffineQuantFixture {
    let src = prng_f32(rows * cols, seed, scale);
    let groups = cols / 64;
    let mut packed = Vec::with_capacity(rows * (cols / 4));
    let mut scales_bf16 = Vec::with_capacity(rows * groups);
    let mut biases_bf16 = Vec::with_capacity(rows * groups);
    let mut dequant_f64 = vec![0.0f64; rows * cols];

    for r in 0..rows {
        for g in 0..groups {
            let base = r * cols + g * 64;
            let slice = &src[base..base + 64];
            let lo = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc_raw = ((hi - lo) / 255.0).max(1.0e-6);
            let sc_b = f32_to_bf16_rne(sc_raw);
            let bi_b = f32_to_bf16_rne(lo);
            let sc = bf16_to_f32(sc_b);
            let bi = bf16_to_f32(bi_b);
            scales_bf16.push(sc_b);
            biases_bf16.push(bi_b);

            let mut qs = [0u8; 64];
            for i in 0..64 {
                let q = ((slice[i] - bi) / sc).round().clamp(0.0, 255.0) as u8;
                qs[i] = q;
                dequant_f64[base + i] = f64::from(q) * f64::from(sc) + f64::from(bi);
            }
            for &chunk in qs.as_chunks::<4>().0 {
                packed.push(u32::from_le_bytes(chunk));
            }
        }
    }
    AffineQuantFixture {
        packed,
        scales_bf16,
        biases_bf16,
        dequant_f64,
    }
}

fn quantize_q4_g64(rows: usize, cols: usize, seed: u64, scale: f32) -> AffineQuantFixture {
    let src = prng_f32(rows * cols, seed, scale);
    let groups = cols / 64;
    let mut packed = Vec::with_capacity(rows * (cols / 8));
    let mut scales_bf16 = Vec::with_capacity(rows * groups);
    let mut biases_bf16 = Vec::with_capacity(rows * groups);
    let mut dequant_f64 = vec![0.0f64; rows * cols];

    for r in 0..rows {
        for g in 0..groups {
            let base = r * cols + g * 64;
            let slice = &src[base..base + 64];
            let lo = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc_raw = ((hi - lo) / 15.0).max(1.0e-6);
            let sc_b = f32_to_bf16_rne(sc_raw);
            let bi_b = f32_to_bf16_rne(lo);
            let sc = bf16_to_f32(sc_b);
            let bi = bf16_to_f32(bi_b);
            scales_bf16.push(sc_b);
            biases_bf16.push(bi_b);

            let mut qs = [0u8; 64];
            for i in 0..64 {
                let q = ((slice[i] - bi) / sc).round().clamp(0.0, 15.0) as u8;
                qs[i] = q;
                dequant_f64[base + i] = f64::from(q) * f64::from(sc) + f64::from(bi);
            }
            for chunk in qs.as_chunks::<8>().0 {
                let mut word = 0u32;
                for (nib_i, &q) in chunk.iter().enumerate() {
                    word |= u32::from(q & 0xF) << (nib_i * 4);
                }
                packed.push(word);
            }
        }
    }
    AffineQuantFixture {
        packed,
        scales_bf16,
        biases_bf16,
        dequant_f64,
    }
}

fn make_bf16_fixture(rows: usize, cols: usize, seed: u64, scale: f32) -> (Vec<u16>, Vec<f64>) {
    let src = prng_f32(rows * cols, seed, scale);
    let bf16: Vec<u16> = src.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let dequant_f64: Vec<f64> = bf16.iter().map(|&b| bf16_to_f64(b)).collect();
    (bf16, dequant_f64)
}

fn cpu_rope_pair_f64(
    x0: f64,
    x1: f64,
    pos: i32,
    pair_idx: usize,
    rotary_dim: usize,
    theta: f32,
) -> (f64, f64) {
    let inv_freq = 1.0 / f64::from(theta).powf((2 * pair_idx) as f64 / (rotary_dim as f64));
    let angle = f64::from(pos) * inv_freq;
    let s = angle.sin();
    let c = angle.cos();
    (x0 * c - x1 * s, x0 * s + x1 * c)
}

fn cpu_rms_norm_f64(x: &[f64], weight_f32: Option<&[f32]>, eps: f32) -> Vec<f64> {
    let d = x.len();
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / (d as f64);
    let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    match weight_f32 {
        Some(w) => x
            .iter()
            .zip(w.iter())
            .map(|(&xv, &wv)| xv * inv_rms * f64::from(wv))
            .collect(),
        None => x.iter().map(|&xv| xv * inv_rms).collect(),
    }
}

fn cpu_mla_write_kv_row_f16(
    kv_in: &[f32],
    kv_norm_f32: &[f32],
    kv_lora: usize,
    qk_rope: usize,
    eps: f32,
    theta: f32,
    pos_per_pair: &[i32],
) -> Vec<u16> {
    let cmpr_f64: Vec<f64> = kv_in[..kv_lora].iter().map(|&v| f64::from(v)).collect();
    let normed = cpu_rms_norm_f64(&cmpr_f64, Some(kv_norm_f32), eps);
    let mut row = Vec::with_capacity(kv_lora + qk_rope);
    for &v in &normed {
        row.push(f32_to_f16_rne(v as f32));
    }
    for (pair, &pos) in pos_per_pair.iter().enumerate() {
        let x0 = f64::from(kv_in[kv_lora + 2 * pair]);
        let x1 = f64::from(kv_in[kv_lora + 2 * pair + 1]);
        let (y0, y1) = cpu_rope_pair_f64(x0, x1, pos, pair, qk_rope, theta);
        row.push(f32_to_f16_rne(y0 as f32));
        row.push(f32_to_f16_rne(y1 as f32));
    }
    row
}

#[allow(clippy::too_many_arguments)]
fn cpu_mla_prep_q_f16(
    q_nope: &[f32],
    q_pe: &[f32],
    embed_q_f64: &[f64],
    tokens: usize,
    num_heads: usize,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    theta: f32,
    pos_for_token_pair: impl Fn(usize, usize) -> i32,
) -> Vec<u16> {
    let qa_dim = kv_lora + qk_rope;
    let mut out = vec![0u16; tokens * num_heads * qa_dim];
    for t in 0..tokens {
        for h in 0..num_heads {
            let qn_base = (t * num_heads + h) * qk_nope;
            let qp_base = (t * num_heads + h) * qk_rope;
            let qa_base = (t * num_heads + h) * qa_dim;
            let w_head = h * kv_lora * qk_nope;
            for c in 0..kv_lora {
                let w_row = w_head + c * qk_nope;
                let mut acc = 0.0f64;
                for k in 0..qk_nope {
                    acc += f64::from(q_nope[qn_base + k]) * embed_q_f64[w_row + k];
                }
                out[qa_base + c] = f32_to_f16_rne(acc as f32);
            }
            for pair in 0..(qk_rope / 2) {
                let x0 = f64::from(q_pe[qp_base + 2 * pair]);
                let x1 = f64::from(q_pe[qp_base + 2 * pair + 1]);
                let pos = pos_for_token_pair(t, pair);
                let (y0, y1) = cpu_rope_pair_f64(x0, x1, pos, pair, qk_rope, theta);
                out[qa_base + kv_lora + 2 * pair] = f32_to_f16_rne(y0 as f32);
                out[qa_base + kv_lora + 2 * pair + 1] = f32_to_f16_rne(y1 as f32);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_mla_attend_f64(
    qa_f16: &[u16],
    kv_cache_f64: &[f64],
    sinks_f32: &[f32],
    tokens: usize,
    num_heads: usize,
    kv_lora: usize,
    qk_rope: usize,
    scale: f32,
    slots_for_token: impl Fn(usize) -> Vec<usize>,
) -> Vec<f32> {
    let kv_row = kv_lora + qk_rope;
    let qa_f64: Vec<f64> = qa_f16.iter().copied().map(f16_to_f64).collect();
    let mut out = vec![0.0f32; tokens * num_heads * kv_lora];
    for t in 0..tokens {
        let slots = slots_for_token(t);
        for h in 0..num_heads {
            let qa_row = &qa_f64[(t * num_heads + h) * kv_row..(t * num_heads + h + 1) * kv_row];
            let sink = f64::from(sinks_f32[h]);
            let mut m = sink;
            let mut scores = Vec::with_capacity(slots.len());
            for &slot in &slots {
                let kv_slice = &kv_cache_f64[slot * kv_row..(slot + 1) * kv_row];
                let mut dot = 0.0f64;
                for d in 0..kv_row {
                    dot += qa_row[d] * kv_slice[d];
                }
                let s = dot * f64::from(scale);
                m = m.max(s);
                scores.push((slot, s));
            }
            let mut denom = (sink - m).exp();
            let mut acc = vec![0.0f64; kv_lora];
            for &(slot, s) in &scores {
                let w = (s - m).exp();
                denom += w;
                let kv_slice = &kv_cache_f64[slot * kv_row..slot * kv_row + kv_lora];
                for d in 0..kv_lora {
                    acc[d] += w * kv_slice[d];
                }
            }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let out_base = (t * num_heads + h) * kv_lora;
            for d in 0..kv_lora {
                out[out_base + d] = (acc[d] * inv) as f32;
            }
        }
    }
    out
}

fn cpu_mla_vup_gate_f64(
    ctx_f16: &[u16],
    linear_gate: &[f32],
    unembed_f64: &[f64],
    tokens: usize,
    num_heads: usize,
    kv_lora: usize,
    v_head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * num_heads * v_head_dim];
    for t in 0..tokens {
        for h in 0..num_heads {
            let ctx_base = (t * num_heads + h) * kv_lora;
            let gate_base = (t * num_heads + h) * v_head_dim;
            let w_head = h * v_head_dim * kv_lora;
            for v in 0..v_head_dim {
                let w_row = w_head + v * kv_lora;
                let mut dot = 0.0f64;
                for c in 0..kv_lora {
                    dot += f16_to_f64(ctx_f16[ctx_base + c]) * unembed_f64[w_row + c];
                }
                let g = 1.0 / (1.0 + (-f64::from(linear_gate[gate_base + v])).exp());
                out[gate_base + v] = (dot * g) as f32;
            }
        }
    }
    out
}

fn check_rel_l2_cos(
    label: &str,
    reference: &[f32],
    candidate: &[f32],
    max_rel_l2: f64,
    min_cos: f64,
) -> Result<(f32, f32), String> {
    if reference.len() != candidate.len() {
        return Err(format!(
            "{label}: length mismatch (ref={}, got={})",
            reference.len(),
            candidate.len()
        ));
    }
    let largest = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0);

    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let rel_floor = (largest * 1.0e-3).max(1.0e-3);
    for (idx, (&got, &exp)) in candidate.iter().zip(reference.iter()).enumerate() {
        if !got.is_finite() || !exp.is_finite() {
            return Err(format!(
                "{label}: non-finite value at {idx} (exp={exp}, got={got})"
            ));
        }
        let af = f64::from(got);
        let bf = f64::from(exp);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
        let diff = (got - exp).abs();
        max_abs = max_abs.max(diff);
        if exp.abs() >= rel_floor {
            max_rel = max_rel.max(diff / exp.abs());
        }
        err_sq += (af - bf) * (af - bf);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    let rel_l2 = err_sq.sqrt() / nb.sqrt().max(1.0e-12);
    if rel_l2 > max_rel_l2 || cos < min_cos {
        return Err(format!(
            "{label}: rel_l2={rel_l2:.6} cos={cos:.6} exceeded bounds (max_rel_l2={max_rel_l2:.6}, min_cos={min_cos:.6})"
        ));
    }
    Ok((max_abs, max_rel))
}

struct ParityTracker {
    inject_pending: bool,
    cases: usize,
    worst_abs: f32,
    worst_rel: f32,
}

impl ParityTracker {
    fn new(inject_perturbation: bool) -> Self {
        Self {
            inject_pending: inject_perturbation,
            cases: 0,
            worst_abs: 0.0,
            worst_rel: 0.0,
        }
    }

    fn finish(self, tol_abs: f32, tol_rel: f32) -> SuiteOutcome {
        SuiteOutcome::Passed {
            cases: self.cases,
            max_abs: self.worst_abs,
            max_rel: self.worst_rel,
            tol_abs,
            tol_rel,
        }
    }
}

fn record_parity(
    label: &str,
    want: &[f32],
    got: &mut [f32],
    tol_abs: f32,
    tol_rel: f32,
    tracker: &mut ParityTracker,
) -> Result<(), String> {
    let do_inject = tracker.inject_pending;
    tracker.inject_pending = false;
    let (a, r) = check_parity(label, want, got, tol_abs, tol_rel, do_inject)?;
    tracker.worst_abs = tracker.worst_abs.max(a);
    tracker.worst_rel = tracker.worst_rel.max(r);
    tracker.cases += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// 16. mla_absorbed: Absorbed MLA (causal, SWA-ring, sparse, Tree-8, sink) +
//     trailing interleaved RoPE / 3D MRoPE across UniversalMma & TensorOps
// ---------------------------------------------------------------------------

pub(super) fn verify_mla_absorbed(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 3.0e-2;
    const TOL_REL: f32 = 5.0e-3;

    let kernels = required_mla_kernels();
    let device = open_device(&kernels)?;

    let mut tracker = ParityTracker::new(inject_perturbation);

    // 1. Trailing interleaved RoPE (`f32` / `f16`) & 3D MRoPE (`mrope_section = [12, 10, 10]`)
    {
        let tokens = 7usize;
        let num_heads = 5usize;
        let head_dim = 192usize;
        let rotary_dim = 64usize;
        let offset = head_dim - rotary_dim;
        let pos_offset = 137usize;
        let theta = 500_000.0f32;
        let src = prng_f32(tokens * num_heads * head_dim, 0x000A_11CE_0001, 2.5);
        let src_f16: Vec<u16> = src.iter().map(|&v| f32_to_f16_rne(v)).collect();

        let mut want_1d_f32 = src.clone();
        let mut want_1d_f16 = src_f16.clone();
        for t in 0..tokens {
            let pos = (pos_offset + t) as i32;
            for h in 0..num_heads {
                let base = (t * num_heads + h) * head_dim;
                for pair in 0..(rotary_dim / 2) {
                    let d0 = base + offset + 2 * pair;
                    let (y0, y1) = cpu_rope_pair_f64(
                        f64::from(src[d0]),
                        f64::from(src[d0 + 1]),
                        pos,
                        pair,
                        rotary_dim,
                        theta,
                    );
                    want_1d_f32[d0] = y0 as f32;
                    want_1d_f32[d0 + 1] = y1 as f32;

                    let (hy0, hy1) = cpu_rope_pair_f64(
                        f16_to_f64(src_f16[d0]),
                        f16_to_f64(src_f16[d0 + 1]),
                        pos,
                        pair,
                        rotary_dim,
                        theta,
                    );
                    want_1d_f16[d0] = f32_to_f16_rne(hy0 as f32);
                    want_1d_f16[d0 + 1] = f32_to_f16_rne(hy1 as f32);
                }
            }
        }

        let shape = TrailingRopeShape::contiguous(
            tokens, num_heads, head_dim, rotary_dim, pos_offset, theta,
        )
        .map_err(|e| gpu_err("TrailingRopeShape", e))?;
        let src_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&src))
            .map_err(|e| gpu_err("src_f32_buf", e))?;
        let dst_f32_buf = device
            .buffer(src.len() * 4)
            .map_err(|e| gpu_err("dst_f32_buf", e))?;
        let src_f16_buf = device
            .buffer_from_bytes(&u16_bytes(&src_f16))
            .map_err(|e| gpu_err("src_f16_buf", e))?;
        let dst_f16_buf = device
            .buffer(src_f16.len() * 2)
            .map_err(|e| gpu_err("dst_f16_buf", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode rope", e))?;
        encode_rope_trailing_interleaved_f32(&enc, shape, &src_f32_buf, &dst_f32_buf)
            .map_err(|e| gpu_err("rope f32", e))?;
        encode_rope_trailing_interleaved_f16(&enc, shape, &src_f16_buf, &dst_f16_buf)
            .map_err(|e| gpu_err("rope f16", e))?;
        enc.finish().map_err(|e| gpu_err("finish rope", e))?;

        let mut got_f32 = read_f32_vec(&dst_f32_buf, src.len())?;
        record_parity(
            "rope_trailing_interleaved_f32",
            &want_1d_f32,
            &mut got_f32,
            2.0e-5,
            2.0e-5,
            &mut tracker,
        )?;

        let mut got_f16: Vec<f32> = read_u16_vec(&dst_f16_buf, src_f16.len())?
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let want_f16: Vec<f32> = want_1d_f16.iter().copied().map(f16_to_f32).collect();
        record_parity(
            "rope_trailing_interleaved_f16",
            &want_f16,
            &mut got_f16,
            2.0e-3,
            2.0e-3,
            &mut tracker,
        )?;

        let selector =
            build_interleaved_mrope_selector(DEFAULT_TRAILING_MROPE_SECTION_64, rotary_dim)
                .map_err(|e| gpu_err("mrope selector", e))?;
        let selector_buf = device
            .buffer_from_bytes(&selector)
            .map_err(|e| gpu_err("selector_buf", e))?;
        let shape_mrope =
            TrailingRopeShape::contiguous(tokens, num_heads, head_dim, rotary_dim, 0, theta)
                .map_err(|e| gpu_err("mrope shape", e))?;
        let pos_mm_3d: Vec<i32> = (0..tokens)
            .flat_map(|t| [10 + t as i32, 40 + (t as i32) * 2, 90 + (t as i32) * 5])
            .collect();
        let mut want_mm_f32 = src.clone();
        for t in 0..tokens {
            for h in 0..num_heads {
                let base = (t * num_heads + h) * head_dim;
                for (pair, &axis_u8) in selector.iter().enumerate().take(rotary_dim / 2) {
                    let coord = pos_mm_3d[t * 3 + axis_u8 as usize];
                    let d0 = base + offset + 2 * pair;
                    let (y0, y1) = cpu_rope_pair_f64(
                        f64::from(src[d0]),
                        f64::from(src[d0 + 1]),
                        coord,
                        pair,
                        rotary_dim,
                        theta,
                    );
                    want_mm_f32[d0] = y0 as f32;
                    want_mm_f32[d0 + 1] = y1 as f32;
                }
            }
        }
        let pos_mm_buf = device
            .buffer_from_bytes(&i32_bytes(&pos_mm_3d))
            .map_err(|e| gpu_err("pos_mm_buf", e))?;
        let dst_mm_f32_buf = device
            .buffer(src.len() * 4)
            .map_err(|e| gpu_err("dst_mm_f32_buf", e))?;
        let dst_mm_f16_buf = device
            .buffer(src_f16.len() * 2)
            .map_err(|e| gpu_err("dst_mm_f16_buf", e))?;
        let enc = device.encode().map_err(|e| gpu_err("encode mrope", e))?;
        encode_mrope_trailing_interleaved_f32(
            &enc,
            shape_mrope,
            &src_f32_buf,
            &pos_mm_buf,
            &selector_buf,
            &dst_mm_f32_buf,
        )
        .map_err(|e| gpu_err("mrope f32", e))?;
        encode_mrope_trailing_interleaved_f16(
            &enc,
            shape_mrope,
            &src_f16_buf,
            &pos_mm_buf,
            &selector_buf,
            &dst_mm_f16_buf,
        )
        .map_err(|e| gpu_err("mrope f16", e))?;
        enc.finish().map_err(|e| gpu_err("finish mrope", e))?;

        let mut got_mm_f32 = read_f32_vec(&dst_mm_f32_buf, src.len())?;
        record_parity(
            "mrope_trailing_interleaved_f32",
            &want_mm_f32,
            &mut got_mm_f32,
            2.0e-5,
            2.0e-5,
            &mut tracker,
        )?;
        let mut got_mm_f16: Vec<f32> = read_u16_vec(&dst_mm_f16_buf, src_f16.len())?
            .into_iter()
            .map(f16_to_f32)
            .collect();
        record_parity(
            "mrope_trailing_interleaved_f16",
            &want_mm_f32,
            &mut got_mm_f16,
            3.0e-3,
            3.0e-3,
            &mut tracker,
        )?;
    }

    let kv_lora = MLA_FAST_KV_LORA;
    let qk_nope = 192usize;
    let qk_rope = MLA_FAST_QK_ROPE;
    let v_head = 256usize;
    let kv_row = MLA_FAST_KV_ROW;
    let eps = 1.0e-6f32;
    let theta = 1_000_000.0f32;
    let scale = 1.0f32 / (256.0f32).sqrt();

    let mut backends = vec![MlaBackend::UniversalMma];
    if device.supports_mla_tensor() {
        backends.push(MlaBackend::TensorOps);
    }

    let tree_parents = [-1i8, 0, 0, 1, 1, 2, 3, 5];
    let tree = MlaTreeSpec::from_parents(&tree_parents).map_err(|e| gpu_err("tree", e))?;

    // 2. `mla_write_kv`, `mla_write_kv_mrope`, `mla_write_kv_tree`, `mla_compact_kv_tree`
    {
        let ring_cap = 16usize;
        let p0_ring = 13usize;
        let m_write = 6usize;
        let kv_in = prng_f32(m_write * kv_row, 0xB220_0001, 1.8);
        let kv_norm_f32: Vec<f32> = prng_f32(kv_lora, 0xB220_0002, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let kv_in_buf = device
            .buffer_from_bytes(&f32_bytes(&kv_in))
            .map_err(|e| gpu_err("kv_in_buf", e))?;
        let kv_norm_buf = device
            .buffer_from_bytes(&f32_bytes(&kv_norm_f32))
            .map_err(|e| gpu_err("kv_norm_buf", e))?;
        let kv_ring_buf = device
            .buffer(ring_cap * kv_row * 2)
            .map_err(|e| gpu_err("kv_ring_buf", e))?;

        let write_shape =
            MlaWriteKvShape::new(m_write, kv_lora, qk_rope, p0_ring, ring_cap, theta, eps)
                .map_err(|e| gpu_err("MlaWriteKvShape", e))?;
        let enc = device.encode().map_err(|e| gpu_err("encode write_kv", e))?;
        encode_mla_write_kv(&enc, write_shape, &kv_in_buf, &kv_norm_buf, &kv_ring_buf)
            .map_err(|e| gpu_err("mla_write_kv", e))?;
        enc.finish().map_err(|e| gpu_err("finish write_kv", e))?;

        let got_ring = read_u16_vec(&kv_ring_buf, ring_cap * kv_row)?;
        for t in 0..m_write {
            let pos = (p0_ring + t) as i32;
            let slot = (p0_ring + t) % ring_cap;
            let want_row: Vec<f32> = cpu_mla_write_kv_row_f16(
                &kv_in[t * kv_row..(t + 1) * kv_row],
                &kv_norm_f32,
                kv_lora,
                qk_rope,
                eps,
                theta,
                &vec![pos; qk_rope / 2],
            )
            .into_iter()
            .map(f16_to_f32)
            .collect();
            let mut got_row: Vec<f32> = got_ring[slot * kv_row..(slot + 1) * kv_row]
                .iter()
                .copied()
                .map(f16_to_f32)
                .collect();
            record_parity(
                &format!("mla_write_kv_ring(t={t})"),
                &want_row,
                &mut got_row,
                2.0e-3,
                2.0e-3,
                &mut tracker,
            )?;
        }

        let selector = build_interleaved_mrope_selector(DEFAULT_TRAILING_MROPE_SECTION_64, qk_rope)
            .map_err(|e| gpu_err("selector", e))?;
        let selector_buf = device
            .buffer_from_bytes(&selector)
            .map_err(|e| gpu_err("selector_buf", e))?;
        let pos_3d: Vec<i32> = (0..m_write)
            .flat_map(|t| [20 + t as i32, 50 + (t as i32) * 3, 80 + (t as i32) * 7])
            .collect();
        let pos_3d_buf = device
            .buffer_from_bytes(&i32_bytes(&pos_3d))
            .map_err(|e| gpu_err("pos_3d_buf", e))?;
        let kv_lin_buf = device
            .buffer(32 * kv_row * 2)
            .map_err(|e| gpu_err("kv_lin_buf", e))?;
        let write_mrope_shape = MlaWriteKvShape::new(m_write, kv_lora, qk_rope, 4, 0, theta, eps)
            .map_err(|e| gpu_err("write_mrope_shape", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode write_kv_mrope", e))?;
        encode_mla_write_kv_mrope(
            &enc,
            write_mrope_shape,
            &kv_in_buf,
            &kv_norm_buf,
            &pos_3d_buf,
            &selector_buf,
            &kv_lin_buf,
        )
        .map_err(|e| gpu_err("mla_write_kv_mrope", e))?;
        enc.finish()
            .map_err(|e| gpu_err("finish write_kv_mrope", e))?;

        let got_lin = read_u16_vec(&kv_lin_buf, (4 + m_write) * kv_row)?;
        for t in 0..m_write {
            let pair_pos: Vec<i32> = (0..(qk_rope / 2))
                .map(|p| pos_3d[t * 3 + selector[p] as usize])
                .collect();
            let want_row: Vec<f32> = cpu_mla_write_kv_row_f16(
                &kv_in[t * kv_row..(t + 1) * kv_row],
                &kv_norm_f32,
                kv_lora,
                qk_rope,
                eps,
                theta,
                &pair_pos,
            )
            .into_iter()
            .map(f16_to_f32)
            .collect();
            let slot = 4 + t;
            let mut got_row: Vec<f32> = got_lin[slot * kv_row..(slot + 1) * kv_row]
                .iter()
                .copied()
                .map(f16_to_f32)
                .collect();
            record_parity(
                &format!("mla_write_kv_mrope(t={t})"),
                &want_row,
                &mut got_row,
                2.0e-3,
                2.0e-3,
                &mut tracker,
            )?;
        }

        let kv_tree_in = prng_f32(8 * kv_row, 0xB220_0099, 1.5);
        let kv_tree_in_buf = device
            .buffer_from_bytes(&f32_bytes(&kv_tree_in))
            .map_err(|e| gpu_err("kv_tree_in_buf", e))?;
        let kv_tree_cache = device
            .buffer(32 * kv_row * 2)
            .map_err(|e| gpu_err("kv_tree_cache", e))?;
        let tree_write_shape = MlaWriteKvShape::new(8, kv_lora, qk_rope, 10, 0, theta, eps)
            .map_err(|e| gpu_err("tree_write_shape", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode write_kv_tree", e))?;
        encode_mla_write_kv_tree(
            &enc,
            tree_write_shape,
            tree,
            &kv_tree_in_buf,
            &kv_norm_buf,
            &kv_tree_cache,
        )
        .map_err(|e| gpu_err("mla_write_kv_tree", e))?;
        enc.finish()
            .map_err(|e| gpu_err("finish write_kv_tree", e))?;
        let before_compact = read_u16_vec(&kv_tree_cache, 18 * kv_row)?;
        let accepted = [0u8, 2, 5, 7];
        let enc = device.encode().map_err(|e| gpu_err("encode compact", e))?;
        encode_mla_compact_kv_tree(&enc, &kv_tree_cache, 10, 0, kv_row, &accepted)
            .map_err(|e| gpu_err("mla_compact_kv_tree", e))?;
        enc.finish().map_err(|e| gpu_err("finish compact", e))?;
        let after_compact = read_u16_vec(&kv_tree_cache, 18 * kv_row)?;
        for (step, &node) in accepted.iter().enumerate() {
            let dst_slot = 10 + step;
            let src_slot = 10 + usize::from(node);
            if after_compact[dst_slot * kv_row..(dst_slot + 1) * kv_row]
                != before_compact[src_slot * kv_row..(src_slot + 1) * kv_row]
            {
                return Err(format!(
                    "mla_compact_kv_tree mismatch at step={step} node={node}"
                ));
            }
        }
        tracker.cases += 1;
    }

    // 3. `mla_prep_q` & `mla_vup_gate` across `NH={32,64}`, `M={1,6,8,32}`, `{Q8G64,Q4G64,BF16}`,
    //    and both `UniversalMma` and `TensorOps` backends + tree/MRoPE variants.
    {
        for &nh in &[32usize, 64usize] {
            let eq_q8 = quantize_q8_g64(nh * kv_lora, qk_nope, 0xC001_0000 + nh as u64, 0.25);
            let eq_q4 = quantize_q4_g64(nh * kv_lora, qk_nope, 0xC002_0000 + nh as u64, 0.25);
            let (eq_bf16, eq_bf16_f64) =
                make_bf16_fixture(nh * kv_lora, qk_nope, 0xC003_0000 + nh as u64, 0.25);
            let eq_q8_w = device
                .buffer_from_bytes(&u32_bytes(&eq_q8.packed))
                .map_err(|e| gpu_err("eq_q8_w", e))?;
            let eq_q8_s = device
                .buffer_from_bytes(&u16_bytes(&eq_q8.scales_bf16))
                .map_err(|e| gpu_err("eq_q8_s", e))?;
            let eq_q8_b = device
                .buffer_from_bytes(&u16_bytes(&eq_q8.biases_bf16))
                .map_err(|e| gpu_err("eq_q8_b", e))?;
            let eq_q4_w = device
                .buffer_from_bytes(&u32_bytes(&eq_q4.packed))
                .map_err(|e| gpu_err("eq_q4_w", e))?;
            let eq_q4_s = device
                .buffer_from_bytes(&u16_bytes(&eq_q4.scales_bf16))
                .map_err(|e| gpu_err("eq_q4_s", e))?;
            let eq_q4_b = device
                .buffer_from_bytes(&u16_bytes(&eq_q4.biases_bf16))
                .map_err(|e| gpu_err("eq_q4_b", e))?;
            let eq_bf16_w = device
                .buffer_from_bytes(&u16_bytes(&eq_bf16))
                .map_err(|e| gpu_err("eq_bf16_w", e))?;

            let vu_q8 = quantize_q8_g64(nh * v_head, kv_lora, 0xD001_0000 + nh as u64, 0.18);
            let vu_q4 = quantize_q4_g64(nh * v_head, kv_lora, 0xD002_0000 + nh as u64, 0.18);
            let (vu_bf16, vu_bf16_f64) =
                make_bf16_fixture(nh * v_head, kv_lora, 0xD003_0000 + nh as u64, 0.18);
            let vu_q8_w = device
                .buffer_from_bytes(&u32_bytes(&vu_q8.packed))
                .map_err(|e| gpu_err("vu_q8_w", e))?;
            let vu_q8_s = device
                .buffer_from_bytes(&u16_bytes(&vu_q8.scales_bf16))
                .map_err(|e| gpu_err("vu_q8_s", e))?;
            let vu_q8_b = device
                .buffer_from_bytes(&u16_bytes(&vu_q8.biases_bf16))
                .map_err(|e| gpu_err("vu_q8_b", e))?;
            let vu_q4_w = device
                .buffer_from_bytes(&u32_bytes(&vu_q4.packed))
                .map_err(|e| gpu_err("vu_q4_w", e))?;
            let vu_q4_s = device
                .buffer_from_bytes(&u16_bytes(&vu_q4.scales_bf16))
                .map_err(|e| gpu_err("vu_q4_s", e))?;
            let vu_q4_b = device
                .buffer_from_bytes(&u16_bytes(&vu_q4.biases_bf16))
                .map_err(|e| gpu_err("vu_q4_b", e))?;
            let vu_bf16_w = device
                .buffer_from_bytes(&u16_bytes(&vu_bf16))
                .map_err(|e| gpu_err("vu_bf16_w", e))?;

            let m_cases: &[usize] = if nh == 32 { &[1, 6, 32] } else { &[1, 32] };
            for &m in m_cases {
                let q_nope = prng_f32(m * nh * qk_nope, 0xE100_0000 + (m * 100 + nh) as u64, 0.8);
                let q_pe = prng_f32(m * nh * qk_rope, 0xE200_0000 + (m * 100 + nh) as u64, 0.8);
                let ctx_f16: Vec<u16> =
                    prng_f32(m * nh * kv_lora, 0xE300_0000 + (m * 100 + nh) as u64, 0.6)
                        .into_iter()
                        .map(f32_to_f16_rne)
                        .collect();
                let lin_gate = prng_f32(m * nh * v_head, 0xE400_0000 + (m * 100 + nh) as u64, 2.2);

                let q_nope_buf = device
                    .buffer_from_bytes(&f32_bytes(&q_nope))
                    .map_err(|e| gpu_err("q_nope_buf", e))?;
                let q_pe_buf = device
                    .buffer_from_bytes(&f32_bytes(&q_pe))
                    .map_err(|e| gpu_err("q_pe_buf", e))?;
                let qa_buf = device
                    .buffer(m * nh * kv_row * 2)
                    .map_err(|e| gpu_err("qa_buf", e))?;
                let ctx_buf = device
                    .buffer_from_bytes(&u16_bytes(&ctx_f16))
                    .map_err(|e| gpu_err("ctx_buf", e))?;
                let gate_buf = device
                    .buffer_from_bytes(&f32_bytes(&lin_gate))
                    .map_err(|e| gpu_err("gate_buf", e))?;
                let vup_buf = device
                    .buffer(m * nh * v_head * 4)
                    .map_err(|e| gpu_err("vup_buf", e))?;

                let p0 = 29usize;
                let prep_shape =
                    MlaPrepQShape::from_split_q(m, nh, kv_lora, qk_nope, qk_rope, p0, theta)
                        .map_err(|e| gpu_err("prep_shape", e))?;
                let vup_shape = MlaVupGateShape::contiguous(m, nh, kv_lora, v_head)
                    .map_err(|e| gpu_err("vup_shape", e))?;

                let quant_cases = [
                    (
                        "Q8G64",
                        MlaQuantWeight::Q8G64 {
                            packed: &eq_q8_w,
                            scales: &eq_q8_s,
                            biases: &eq_q8_b,
                        },
                        &eq_q8.dequant_f64,
                        MlaQuantWeight::Q8G64 {
                            packed: &vu_q8_w,
                            scales: &vu_q8_s,
                            biases: &vu_q8_b,
                        },
                        &vu_q8.dequant_f64,
                    ),
                    (
                        "Q4G64",
                        MlaQuantWeight::Q4G64 {
                            packed: &eq_q4_w,
                            scales: &eq_q4_s,
                            biases: &eq_q4_b,
                        },
                        &eq_q4.dequant_f64,
                        MlaQuantWeight::Q4G64 {
                            packed: &vu_q4_w,
                            scales: &vu_q4_s,
                            biases: &vu_q4_b,
                        },
                        &vu_q4.dequant_f64,
                    ),
                    (
                        "BF16",
                        MlaQuantWeight::Bf16 {
                            weights: &eq_bf16_w,
                        },
                        &eq_bf16_f64,
                        MlaQuantWeight::Bf16 {
                            weights: &vu_bf16_w,
                        },
                        &vu_bf16_f64,
                    ),
                ];

                for (qname, eq_w, eq_ref, vu_w, vu_ref) in quant_cases {
                    let want_qa: Vec<f32> = cpu_mla_prep_q_f16(
                        &q_nope,
                        &q_pe,
                        eq_ref,
                        m,
                        nh,
                        kv_lora,
                        qk_nope,
                        qk_rope,
                        theta,
                        |t, _| (p0 + t) as i32,
                    )
                    .into_iter()
                    .map(f16_to_f32)
                    .collect();
                    let want_vup =
                        cpu_mla_vup_gate_f64(&ctx_f16, &lin_gate, vu_ref, m, nh, kv_lora, v_head);

                    for &backend in &backends {
                        let enc = device.encode().map_err(|e| gpu_err("encode prep/vup", e))?;
                        encode_mla_prep_q_with_backend(
                            &enc,
                            prep_shape,
                            &q_nope_buf,
                            0,
                            &q_pe_buf,
                            0,
                            eq_w,
                            &qa_buf,
                            backend,
                        )
                        .map_err(|e| gpu_err("mla_prep_q", e))?;
                        encode_mla_vup_gate_with_backend(
                            &enc, vup_shape, &ctx_buf, vu_w, &gate_buf, &vup_buf, backend,
                        )
                        .map_err(|e| gpu_err("mla_vup_gate", e))?;
                        enc.finish().map_err(|e| gpu_err("finish prep/vup", e))?;

                        let mut got_qa: Vec<f32> = read_u16_vec(&qa_buf, m * nh * kv_row)?
                            .into_iter()
                            .map(f16_to_f32)
                            .collect();
                        record_parity(
                            &format!("mla_prep_q(nh={nh},m={m},{qname},{backend:?})"),
                            &want_qa,
                            &mut got_qa,
                            TOL_ABS,
                            4.0e-3,
                            &mut tracker,
                        )?;
                        let mut got_vup = read_f32_vec(&vup_buf, m * nh * v_head)?;
                        record_parity(
                            &format!("mla_vup_gate(nh={nh},m={m},{qname},{backend:?})"),
                            &want_vup,
                            &mut got_vup,
                            TOL_ABS,
                            4.0e-3,
                            &mut tracker,
                        )?;
                    }
                }
            }

            if nh == 32 {
                // Verify `encode_mla_prep_q_tree` and `encode_mla_prep_q_mrope`.
                let m_tree = 8usize;
                let selector =
                    build_interleaved_mrope_selector(DEFAULT_TRAILING_MROPE_SECTION_64, qk_rope)
                        .map_err(|e| gpu_err("selector", e))?;
                let selector_buf = device
                    .buffer_from_bytes(&selector)
                    .map_err(|e| gpu_err("selector_buf", e))?;
                let q_nope = prng_f32(m_tree * nh * qk_nope, 0xC999_0002, 0.8);
                let q_pe = prng_f32(m_tree * nh * qk_rope, 0xC999_0003, 0.8);
                let q_nope_buf = device
                    .buffer_from_bytes(&f32_bytes(&q_nope))
                    .map_err(|e| gpu_err("q_nope_buf", e))?;
                let q_pe_buf = device
                    .buffer_from_bytes(&f32_bytes(&q_pe))
                    .map_err(|e| gpu_err("q_pe_buf", e))?;
                let qa_tree_buf = device
                    .buffer(m_tree * nh * kv_row * 2)
                    .map_err(|e| gpu_err("qa_tree_buf", e))?;
                let qa_mrope_buf = device
                    .buffer(m_tree * nh * kv_row * 2)
                    .map_err(|e| gpu_err("qa_mrope_buf", e))?;
                let pos_tree_3d: Vec<i32> = (0..m_tree)
                    .flat_map(|t| [12 + t as i32, 30 + (t as i32) * 2, 77 + (t as i32) * 4])
                    .collect();
                let pos_tree_3d_buf = device
                    .buffer_from_bytes(&i32_bytes(&pos_tree_3d))
                    .map_err(|e| gpu_err("pos_tree_3d_buf", e))?;
                let prep_tree_shape =
                    MlaPrepQShape::from_split_q(m_tree, nh, kv_lora, qk_nope, qk_rope, 100, theta)
                        .map_err(|e| gpu_err("prep_tree_shape", e))?;
                let eq_w = MlaQuantWeight::Q8G64 {
                    packed: &eq_q8_w,
                    scales: &eq_q8_s,
                    biases: &eq_q8_b,
                };
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("encode prep tree/mrope", e))?;
                encode_mla_prep_q_tree(
                    &enc,
                    prep_tree_shape,
                    tree,
                    &q_nope_buf,
                    0,
                    &q_pe_buf,
                    0,
                    eq_w,
                    &qa_tree_buf,
                )
                .map_err(|e| gpu_err("mla_prep_q_tree", e))?;
                encode_mla_prep_q_mrope(
                    &enc,
                    prep_tree_shape,
                    &q_nope_buf,
                    0,
                    &q_pe_buf,
                    0,
                    &pos_tree_3d_buf,
                    &selector_buf,
                    eq_w,
                    &qa_mrope_buf,
                )
                .map_err(|e| gpu_err("mla_prep_q_mrope", e))?;
                enc.finish()
                    .map_err(|e| gpu_err("finish prep tree/mrope", e))?;

                let depths = tree.depths();
                let want_tree_qa: Vec<f32> = cpu_mla_prep_q_f16(
                    &q_nope,
                    &q_pe,
                    &eq_q8.dequant_f64,
                    m_tree,
                    nh,
                    kv_lora,
                    qk_nope,
                    qk_rope,
                    theta,
                    |t, _| 100 + i32::from(depths[t]),
                )
                .into_iter()
                .map(f16_to_f32)
                .collect();
                let mut got_tree_qa: Vec<f32> = read_u16_vec(&qa_tree_buf, m_tree * nh * kv_row)?
                    .into_iter()
                    .map(f16_to_f32)
                    .collect();
                record_parity(
                    "mla_prep_q_tree",
                    &want_tree_qa,
                    &mut got_tree_qa,
                    TOL_ABS,
                    4.0e-3,
                    &mut tracker,
                )?;

                let want_mrope_qa: Vec<f32> = cpu_mla_prep_q_f16(
                    &q_nope,
                    &q_pe,
                    &eq_q8.dequant_f64,
                    m_tree,
                    nh,
                    kv_lora,
                    qk_nope,
                    qk_rope,
                    theta,
                    |t, pair| pos_tree_3d[t * 3 + selector[pair] as usize],
                )
                .into_iter()
                .map(f16_to_f32)
                .collect();
                let mut got_mrope_qa: Vec<f32> = read_u16_vec(&qa_mrope_buf, m_tree * nh * kv_row)?
                    .into_iter()
                    .map(f16_to_f32)
                    .collect();
                record_parity(
                    "mla_prep_q_mrope",
                    &want_mrope_qa,
                    &mut got_mrope_qa,
                    TOL_ABS,
                    4.0e-3,
                    &mut tracker,
                )?;
            }
        }
    }

    // 4. `mla_attend`: Causal (with deferred sink [-8, +22]), SWA-ring, SparseKeyList, Tree-8,
    //    and `mla_attend_generic_f16`.
    {
        let max_slots = 2600usize;
        let kv_cache_f16: Vec<u16> = prng_f32(max_slots * kv_row, 0xF001_1234, 0.55)
            .into_iter()
            .map(f32_to_f16_rne)
            .collect();
        let kv_cache_f64: Vec<f64> = kv_cache_f16.iter().copied().map(f16_to_f64).collect();
        let kv_cache_buf = device
            .buffer_from_bytes(&u16_bytes(&kv_cache_f16))
            .map_err(|e| gpu_err("kv_cache_buf", e))?;

        let mut sinks_64 = prng_f32(64, 0xF002_5678, 4.0);
        sinks_64[0] = 22.0;
        sinks_64[1] = 14.0;
        sinks_64[2] = -8.0;
        sinks_64[3] = 0.0;
        let sinks_64_buf = device
            .buffer_from_bytes(&f32_bytes(&sinks_64))
            .map_err(|e| gpu_err("sinks_64_buf", e))?;
        let ws_buf = device
            .buffer(mla_splitk_workspace_bytes(64, 64, 16))
            .map_err(|e| gpu_err("ws_buf", e))?;

        // Causal sweep
        for &(nh, m, ctx) in &[
            (32usize, 1usize, 17usize),
            (32, 1, 2500),
            (64, 1, 2048),
            (32, 8, 2048),
            (32, 64, 512),
            (64, 32, 512),
        ] {
            let p0 = ctx - m;
            let qa_f16: Vec<u16> =
                prng_f32(m * nh * kv_row, 0xA770_0000 + (ctx * 100 + m) as u64, 0.65)
                    .into_iter()
                    .map(f32_to_f16_rne)
                    .collect();
            let qa_buf = device
                .buffer_from_bytes(&u16_bytes(&qa_f16))
                .map_err(|e| gpu_err("qa_buf", e))?;
            let out_buf = device
                .buffer(m * nh * kv_lora * 2)
                .map_err(|e| gpu_err("out_buf", e))?;
            let want = cpu_mla_attend_f64(
                &qa_f16,
                &kv_cache_f64,
                &sinks_64[..nh],
                m,
                nh,
                kv_lora,
                qk_rope,
                scale,
                |t| (0..=(p0 + t)).collect(),
            );
            let split_modes: &[Option<&Buffer>] = if m <= 8 && ctx >= 512 {
                &[None, Some(&ws_buf)]
            } else {
                &[Some(&ws_buf)]
            };
            for &backend in &backends {
                for &split_ws in split_modes {
                    let shape = MlaAttendShape::new(m, nh, kv_lora, qk_rope, p0, scale)
                        .map_err(|e| gpu_err("MlaAttendShape", e))?;
                    let enc = device
                        .encode()
                        .map_err(|e| gpu_err("encode mla_attend", e))?;
                    encode_mla_attend_with_backend(
                        &enc,
                        shape,
                        MlaAttendMode::Causal { ring_capacity: 0 },
                        &qa_buf,
                        &kv_cache_buf,
                        &sinks_64_buf,
                        split_ws,
                        &out_buf,
                        backend,
                    )
                    .map_err(|e| gpu_err("mla_attend", e))?;
                    enc.finish().map_err(|e| gpu_err("finish mla_attend", e))?;

                    let mut got: Vec<f32> = read_u16_vec(&out_buf, m * nh * kv_lora)?
                        .into_iter()
                        .map(f16_to_f32)
                        .collect();
                    record_parity(
                        &format!(
                            "mla_attend_causal(nh={nh},m={m},ctx={ctx},{backend:?},splitk={})",
                            split_ws.is_some()
                        ),
                        &want,
                        &mut got,
                        3.0e-3,
                        5.0e-3,
                        &mut tracker,
                    )?;
                }
            }
        }

        // SWA-ring wraparound
        let window_size = 512usize;
        let ring_capacity = 528usize;
        let swa_cache_buf = device
            .buffer_from_bytes(&u16_bytes(&kv_cache_f16[..ring_capacity * kv_row]))
            .map_err(|e| gpu_err("swa_cache_buf", e))?;
        for &m in &[1usize, 8usize] {
            let nh = 32usize;
            let p0 = 2500 - m;
            let qa_f16: Vec<u16> = prng_f32(m * nh * kv_row, 0x5AA0_0000 + m as u64, 0.6)
                .into_iter()
                .map(f32_to_f16_rne)
                .collect();
            let qa_buf = device
                .buffer_from_bytes(&u16_bytes(&qa_f16))
                .map_err(|e| gpu_err("qa_buf", e))?;
            let out_buf = device
                .buffer(m * nh * kv_lora * 2)
                .map_err(|e| gpu_err("out_buf", e))?;
            let want = cpu_mla_attend_f64(
                &qa_f16,
                &kv_cache_f64,
                &sinks_64[..nh],
                m,
                nh,
                kv_lora,
                qk_rope,
                scale,
                |t| {
                    let pos = p0 + t;
                    let start = (pos + 1).saturating_sub(window_size);
                    (start..=pos).map(|kp| kp % ring_capacity).collect()
                },
            );
            for &backend in &backends {
                let shape = MlaAttendShape::new(m, nh, kv_lora, qk_rope, p0, scale)
                    .map_err(|e| gpu_err("swa shape", e))?;
                let enc = device.encode().map_err(|e| gpu_err("encode swa", e))?;
                encode_mla_attend_with_backend(
                    &enc,
                    shape,
                    MlaAttendMode::SwaRing {
                        window_size,
                        ring_capacity,
                    },
                    &qa_buf,
                    &swa_cache_buf,
                    &sinks_64_buf,
                    Some(&ws_buf),
                    &out_buf,
                    backend,
                )
                .map_err(|e| gpu_err("mla_attend swa", e))?;
                enc.finish().map_err(|e| gpu_err("finish swa", e))?;
                let mut got: Vec<f32> = read_u16_vec(&out_buf, m * nh * kv_lora)?
                    .into_iter()
                    .map(f16_to_f32)
                    .collect();
                record_parity(
                    &format!("mla_attend_swa(m={m},{backend:?})"),
                    &want,
                    &mut got,
                    3.0e-3,
                    5.0e-3,
                    &mut tracker,
                )?;
            }
        }

        // SparseKeyList
        let max_keys = DEFAULT_DSA_MAX_KEYS;
        for &m in &[1usize, 8usize] {
            let nh = 32usize;
            let p0 = 2500 - m;
            let mut keys_flat = vec![-1i32; m * max_keys];
            let mut key_counts = vec![0i32; m];
            let mut row_slots: Vec<Vec<usize>> = Vec::with_capacity(m);
            for t in 0..m {
                let pos = p0 + t;
                let mut sel = Vec::new();
                let mut k = (t * 3) % 5;
                while k <= pos && sel.len() < max_keys - 4 {
                    sel.push(k);
                    k += if (k + t).is_multiple_of(3) { 2 } else { 1 };
                }
                if *sel.last().unwrap_or(&usize::MAX) != pos {
                    sel.push(pos);
                }
                key_counts[t] = sel.len() as i32;
                for (i, &s) in sel.iter().enumerate() {
                    keys_flat[t * max_keys + i] = s as i32;
                }
                row_slots.push(sel);
            }
            let keys_buf = device
                .buffer_from_bytes(&i32_bytes(&keys_flat))
                .map_err(|e| gpu_err("keys_buf", e))?;
            let counts_buf = device
                .buffer_from_bytes(&i32_bytes(&key_counts))
                .map_err(|e| gpu_err("counts_buf", e))?;
            let qa_f16: Vec<u16> = prng_f32(m * nh * kv_row, 0x59A0_0000 + m as u64, 0.6)
                .into_iter()
                .map(f32_to_f16_rne)
                .collect();
            let qa_buf = device
                .buffer_from_bytes(&u16_bytes(&qa_f16))
                .map_err(|e| gpu_err("qa_buf", e))?;
            let out_buf = device
                .buffer(m * nh * kv_lora * 2)
                .map_err(|e| gpu_err("out_buf", e))?;
            let want = cpu_mla_attend_f64(
                &qa_f16,
                &kv_cache_f64,
                &sinks_64[..nh],
                m,
                nh,
                kv_lora,
                qk_rope,
                scale,
                |t| row_slots[t].clone(),
            );
            for &backend in &backends {
                let shape = MlaAttendShape::new(m, nh, kv_lora, qk_rope, p0, scale)
                    .map_err(|e| gpu_err("sparse shape", e))?;
                let enc = device.encode().map_err(|e| gpu_err("encode sparse", e))?;
                encode_mla_attend_with_backend(
                    &enc,
                    shape,
                    MlaAttendMode::SparseKeyList {
                        key_indices: &keys_buf,
                        key_counts: &counts_buf,
                        max_keys,
                        ring_capacity: 0,
                    },
                    &qa_buf,
                    &kv_cache_buf,
                    &sinks_64_buf,
                    Some(&ws_buf),
                    &out_buf,
                    backend,
                )
                .map_err(|e| gpu_err("mla_attend sparse", e))?;
                enc.finish().map_err(|e| gpu_err("finish sparse", e))?;
                let mut got: Vec<f32> = read_u16_vec(&out_buf, m * nh * kv_lora)?
                    .into_iter()
                    .map(f16_to_f32)
                    .collect();
                record_parity(
                    &format!("mla_attend_sparse(m={m},{backend:?})"),
                    &want,
                    &mut got,
                    3.0e-3,
                    5.0e-3,
                    &mut tracker,
                )?;
            }
        }

        // Tree-8 Causal + SWA-ring + SparseKeyList
        let nh = 32usize;
        let p0_tree = 508usize;
        let qa_tree_f16: Vec<u16> = prng_f32(8 * nh * kv_row, 0x7BEE_8888, 0.6)
            .into_iter()
            .map(f32_to_f16_rne)
            .collect();
        let qa_tree_buf = device
            .buffer_from_bytes(&u16_bytes(&qa_tree_f16))
            .map_err(|e| gpu_err("qa_tree_buf", e))?;
        let out_tree_buf = device
            .buffer(8 * nh * kv_lora * 2)
            .map_err(|e| gpu_err("out_tree_buf", e))?;
        let tree_ancestors = |t: usize| -> Vec<usize> {
            let mut path = Vec::new();
            let mut cur = t as i8;
            while cur >= 0 {
                path.push(cur as usize);
                cur = tree_parents[cur as usize];
            }
            path.reverse();
            path
        };

        let want_tree_causal = cpu_mla_attend_f64(
            &qa_tree_f16,
            &kv_cache_f64,
            &sinks_64[..nh],
            8,
            nh,
            kv_lora,
            qk_rope,
            scale,
            |t| {
                let mut slots: Vec<usize> = (0..p0_tree).collect();
                for anc in tree_ancestors(t) {
                    slots.push(p0_tree + anc);
                }
                slots
            },
        );
        for &backend in &backends {
            let shape = MlaAttendShape::new(8, nh, kv_lora, qk_rope, p0_tree, scale)
                .map_err(|e| gpu_err("tree causal shape", e))?;
            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode tree causal", e))?;
            encode_mla_attend_tree_with_backend(
                &enc,
                shape,
                MlaAttendMode::Causal { ring_capacity: 0 },
                tree,
                &qa_tree_buf,
                &kv_cache_buf,
                &sinks_64_buf,
                Some(&ws_buf),
                &out_tree_buf,
                backend,
            )
            .map_err(|e| gpu_err("mla_attend_tree causal", e))?;
            enc.finish().map_err(|e| gpu_err("finish tree causal", e))?;
            let mut got: Vec<f32> = read_u16_vec(&out_tree_buf, 8 * nh * kv_lora)?
                .into_iter()
                .map(f16_to_f32)
                .collect();
            record_parity(
                &format!("mla_attend_tree_causal({backend:?})"),
                &want_tree_causal,
                &mut got,
                3.0e-3,
                5.0e-3,
                &mut tracker,
            )?;
        }

        let tree_win = 128usize;
        let tree_ring = 144usize;
        let tree_swa_cache = device
            .buffer_from_bytes(&u16_bytes(&kv_cache_f16[..tree_ring * kv_row]))
            .map_err(|e| gpu_err("tree_swa_cache", e))?;
        let want_tree_swa = cpu_mla_attend_f64(
            &qa_tree_f16,
            &kv_cache_f64,
            &sinks_64[..nh],
            8,
            nh,
            kv_lora,
            qk_rope,
            scale,
            |t| {
                let anc = tree_ancestors(t);
                let depth = anc.len() - 1;
                let eff_pos = p0_tree + depth;
                let start = (eff_pos + 1).saturating_sub(tree_win);
                let mut slots: Vec<usize> = (start..p0_tree).map(|kp| kp % tree_ring).collect();
                for (d_idx, &u) in anc.iter().enumerate() {
                    if p0_tree + d_idx >= start {
                        slots.push((p0_tree + u) % tree_ring);
                    }
                }
                slots
            },
        );
        for &backend in &backends {
            let shape = MlaAttendShape::new(8, nh, kv_lora, qk_rope, p0_tree, scale)
                .map_err(|e| gpu_err("tree swa shape", e))?;
            let enc = device.encode().map_err(|e| gpu_err("encode tree swa", e))?;
            encode_mla_attend_tree_with_backend(
                &enc,
                shape,
                MlaAttendMode::SwaRing {
                    window_size: tree_win,
                    ring_capacity: tree_ring,
                },
                tree,
                &qa_tree_buf,
                &tree_swa_cache,
                &sinks_64_buf,
                Some(&ws_buf),
                &out_tree_buf,
                backend,
            )
            .map_err(|e| gpu_err("mla_attend_tree swa", e))?;
            enc.finish().map_err(|e| gpu_err("finish tree swa", e))?;
            let mut got: Vec<f32> = read_u16_vec(&out_tree_buf, 8 * nh * kv_lora)?
                .into_iter()
                .map(f16_to_f32)
                .collect();
            record_parity(
                &format!("mla_attend_tree_swa({backend:?})"),
                &want_tree_swa,
                &mut got,
                3.0e-3,
                5.0e-3,
                &mut tracker,
            )?;
        }

        let mut tree_keys = vec![-1i32; 8 * max_keys];
        let mut tree_counts = vec![0i32; 8];
        let mut tree_sparse_slots: Vec<Vec<usize>> = Vec::with_capacity(8);
        for t in 0..8 {
            let anc = tree_ancestors(t);
            let depth = anc.len() - 1;
            let mut logical_list: Vec<usize> = (0..p0_tree).step_by(2).collect();
            for d in 0..=depth {
                logical_list.push(p0_tree + d);
            }
            tree_counts[t] = logical_list.len() as i32;
            let mut phys_slots = Vec::with_capacity(logical_list.len());
            for (i, &lp) in logical_list.iter().enumerate() {
                tree_keys[t * max_keys + i] = lp as i32;
                let phys = if lp < p0_tree {
                    lp
                } else {
                    p0_tree + anc[lp - p0_tree]
                };
                phys_slots.push(phys);
            }
            tree_sparse_slots.push(phys_slots);
        }
        let tree_keys_buf = device
            .buffer_from_bytes(&i32_bytes(&tree_keys))
            .map_err(|e| gpu_err("tree_keys_buf", e))?;
        let tree_counts_buf = device
            .buffer_from_bytes(&i32_bytes(&tree_counts))
            .map_err(|e| gpu_err("tree_counts_buf", e))?;
        let want_tree_sparse = cpu_mla_attend_f64(
            &qa_tree_f16,
            &kv_cache_f64,
            &sinks_64[..nh],
            8,
            nh,
            kv_lora,
            qk_rope,
            scale,
            |t| tree_sparse_slots[t].clone(),
        );
        for &backend in &backends {
            let shape = MlaAttendShape::new(8, nh, kv_lora, qk_rope, p0_tree, scale)
                .map_err(|e| gpu_err("tree sparse shape", e))?;
            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode tree sparse", e))?;
            encode_mla_attend_tree_with_backend(
                &enc,
                shape,
                MlaAttendMode::SparseKeyList {
                    key_indices: &tree_keys_buf,
                    key_counts: &tree_counts_buf,
                    max_keys,
                    ring_capacity: 0,
                },
                tree,
                &qa_tree_buf,
                &kv_cache_buf,
                &sinks_64_buf,
                Some(&ws_buf),
                &out_tree_buf,
                backend,
            )
            .map_err(|e| gpu_err("mla_attend_tree sparse", e))?;
            enc.finish().map_err(|e| gpu_err("finish tree sparse", e))?;
            let mut got: Vec<f32> = read_u16_vec(&out_tree_buf, 8 * nh * kv_lora)?
                .into_iter()
                .map(f16_to_f32)
                .collect();
            record_parity(
                &format!("mla_attend_tree_sparse({backend:?})"),
                &want_tree_sparse,
                &mut got,
                3.0e-3,
                5.0e-3,
                &mut tracker,
            )?;
        }

        // Generic fallback (`kv_lora = 640 > 512`, `num_heads = 5`)
        let g_nh = 5usize;
        let g_lora = 640usize;
        let g_rope = 32usize;
        let g_row = g_lora + g_rope;
        let g_ctx = 37usize;
        let g_m = 3usize;
        let g_p0 = g_ctx - g_m;
        let g_qa: Vec<u16> = prng_f32(g_m * g_nh * g_row, 0x6E4E_0001, 0.5)
            .into_iter()
            .map(f32_to_f16_rne)
            .collect();
        let g_kv: Vec<u16> = prng_f32(g_ctx * g_row, 0x6E4E_0002, 0.5)
            .into_iter()
            .map(f32_to_f16_rne)
            .collect();
        let g_kv_f64: Vec<f64> = g_kv.iter().copied().map(f16_to_f64).collect();
        let g_qa_buf = device
            .buffer_from_bytes(&u16_bytes(&g_qa))
            .map_err(|e| gpu_err("g_qa_buf", e))?;
        let g_kv_buf = device
            .buffer_from_bytes(&u16_bytes(&g_kv))
            .map_err(|e| gpu_err("g_kv_buf", e))?;
        let g_out_buf = device
            .buffer(g_m * g_nh * g_lora * 2)
            .map_err(|e| gpu_err("g_out_buf", e))?;
        let g_shape = MlaAttendShape::new(g_m, g_nh, g_lora, g_rope, g_p0, scale)
            .map_err(|e| gpu_err("g_shape", e))?;
        let enc = device.encode().map_err(|e| gpu_err("encode generic", e))?;
        encode_mla_attend_with_backend(
            &enc,
            g_shape,
            MlaAttendMode::Causal { ring_capacity: 0 },
            &g_qa_buf,
            &g_kv_buf,
            &sinks_64_buf,
            None,
            &g_out_buf,
            MlaBackend::UniversalMma,
        )
        .map_err(|e| gpu_err("mla_attend_generic", e))?;
        enc.finish().map_err(|e| gpu_err("finish generic", e))?;
        let g_want = cpu_mla_attend_f64(
            &g_qa,
            &g_kv_f64,
            &sinks_64[..g_nh],
            g_m,
            g_nh,
            g_lora,
            g_rope,
            scale,
            |t| (0..=(g_p0 + t)).collect(),
        );
        let mut g_got: Vec<f32> = read_u16_vec(&g_out_buf, g_m * g_nh * g_lora)?
            .into_iter()
            .map(f16_to_f32)
            .collect();
        record_parity(
            "mla_attend_generic_f16",
            &g_want,
            &mut g_got,
            1.5e-3,
            2.5e-3,
            &mut tracker,
        )?;
    }

    Ok(tracker.finish(TOL_ABS, TOL_REL))
}

// ---------------------------------------------------------------------------
// 17. dsa_indexer: Compressed IndexPool DSA (`store`, `pool`, `q_rope`,
//     `score`, radix `select` + `+0.0/-0.0` tie stress, Tree-8, 3D MRoPE,
//     and `compact_kv_ivg`)
// ---------------------------------------------------------------------------

pub(super) fn verify_dsa_indexer(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 2.0e-3;
    const TOL_REL: f32 = 3.0e-3;

    let mut kernels = required_dsa_kernels();
    kernels.extend(required_mla_kernels());
    let device = open_device(&kernels)?;

    let max_ctx = 2560usize;
    let max_groups = max_ctx / DSA_POOL_RATIO;
    let num_idx_heads = DEFAULT_DSA_NUM_HEADS;
    let rotary_dim = 64usize;
    let eps = 1.0e-6f32;
    let theta = 1_000_000.0f32;
    let score_scale = 1.0f32 / ((DSA_IDX_DIM * num_idx_heads) as f32).sqrt();

    let iv_all = prng_f32(2500 * DSA_IDX_DIM, 0xD5A0_0001, 0.9);
    let ig_all = prng_f32(2500 * DSA_IDX_DIM, 0xD5A0_0002, 0.9);
    let ape_f32 = prng_f32(DSA_POOL_RATIO * DSA_IDX_DIM, 0xD5A0_0003, 0.4);
    let knorm_f32: Vec<f32> = prng_f32(DSA_IDX_DIM, 0xD5A0_0004, 0.3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();

    let iv_buf = device
        .buffer_from_bytes(&f32_bytes(&iv_all))
        .map_err(|e| gpu_err("iv_buf", e))?;
    let ig_buf = device
        .buffer_from_bytes(&f32_bytes(&ig_all))
        .map_err(|e| gpu_err("ig_buf", e))?;
    let ape_buf = device
        .buffer_from_bytes(&f32_bytes(&ape_f32))
        .map_err(|e| gpu_err("ape_buf", e))?;
    let knorm_buf = device
        .buffer_from_bytes(&f32_bytes(&knorm_f32))
        .map_err(|e| gpu_err("knorm_buf", e))?;
    let ivg_cache = device
        .buffer(max_ctx * DSA_IVG_ROW_DIM * 2)
        .map_err(|e| gpu_err("ivg_cache", e))?;
    let pooled_cache = device
        .buffer(max_groups * DSA_IDX_DIM * 2)
        .map_err(|e| gpu_err("pooled_cache", e))?;

    let enc = device.encode().map_err(|e| gpu_err("encode dsa pool", e))?;
    encode_dsa_idx_store(
        &enc,
        DsaStoreShape::contiguous(512, 0, 0).map_err(|e| gpu_err("store shape 0", e))?,
        &iv_buf,
        0,
        &ig_buf,
        0,
        &ivg_cache,
    )
    .map_err(|e| gpu_err("dsa_idx_store 0", e))?;
    encode_dsa_idx_store(
        &enc,
        DsaStoreShape::contiguous(2500 - 512, 512, 0).map_err(|e| gpu_err("store shape 1", e))?,
        &iv_buf,
        512 * DSA_IDX_DIM * 4,
        &ig_buf,
        512 * DSA_IDX_DIM * 4,
        &ivg_cache,
    )
    .map_err(|e| gpu_err("dsa_idx_store 1", e))?;
    encode_dsa_idx_pool(
        &enc,
        DsaPoolShape::for_token_span(0, 2500, 0, theta, eps)
            .map_err(|e| gpu_err("pool shape", e))?,
        &ivg_cache,
        &ape_buf,
        &knorm_buf,
        &pooled_cache,
    )
    .map_err(|e| gpu_err("dsa_idx_pool", e))?;
    enc.finish().map_err(|e| gpu_err("finish dsa pool", e))?;

    let got_ivg = read_u16_vec(&ivg_cache, 2500 * DSA_IVG_ROW_DIM)?;
    let got_pooled = read_u16_vec(&pooled_cache, 625 * DSA_IDX_DIM)?;
    let mut want_pooled = vec![0u16; 625 * DSA_IDX_DIM];
    for g in 0..625 {
        let mut vk = [0.0f64; DSA_IDX_DIM];
        for d in 0..DSA_IDX_DIM {
            let mut g_sc = [0.0f64; 4];
            let mut m = f64::NEG_INFINITY;
            for r in 0..4 {
                let s = f16_to_f64(got_ivg[(4 * g + r) * DSA_IVG_ROW_DIM + DSA_IDX_DIM + d])
                    + f64::from(ape_f32[r * DSA_IDX_DIM + d]);
                g_sc[r] = s;
                m = m.max(s);
            }
            let mut l = 0.0f64;
            let mut acc = 0.0f64;
            for r in 0..4 {
                let w = (g_sc[r] - m).exp();
                l += w;
                acc += w * f16_to_f64(got_ivg[(4 * g + r) * DSA_IVG_ROW_DIM + d]);
            }
            vk[d] = acc / l;
        }
        let mut normed = cpu_rms_norm_f64(&vk, Some(&knorm_f32), eps);
        let pos = (4 * g) as i32;
        let offset = DSA_IDX_DIM - rotary_dim;
        for pair in 0..(rotary_dim / 2) {
            let d0 = offset + 2 * pair;
            let (y0, y1) =
                cpu_rope_pair_f64(normed[d0], normed[d0 + 1], pos, pair, rotary_dim, theta);
            normed[d0] = y0;
            normed[d0 + 1] = y1;
        }
        for d in 0..DSA_IDX_DIM {
            want_pooled[g * DSA_IDX_DIM + d] = f32_to_f16_rne(normed[d] as f32);
        }
    }

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;

    let mut got_pooled_f32: Vec<f32> = got_pooled.iter().copied().map(f16_to_f32).collect();
    let want_pooled_f32: Vec<f32> = want_pooled.iter().copied().map(f16_to_f32).collect();
    let (a, r) = check_parity(
        "dsa_idx_pool",
        &want_pooled_f32,
        &mut got_pooled_f32,
        TOL_ABS,
        TOL_REL,
        inject_perturbation,
    )?;
    worst_abs = worst_abs.max(a);
    worst_rel = worst_rel.max(r);
    cases += 1;

    // Context sweep: `dsa_idx_q_rope` + `dsa_idx_score` + `dsa_idx_select`
    for &(ctx, m) in &[(17usize, 1usize), (512, 6), (2048, 1), (2500, 8)] {
        let p0 = ctx - m;
        let max_g = (p0 + m) / 4;
        let score_stride = max_g.max(1);
        let iq_f32 = prng_f32(
            m * num_idx_heads * DSA_IDX_DIM,
            0xD5A1_0000 + (ctx * 10 + m) as u64,
            0.8,
        );
        let hw_f32: Vec<f32> = prng_f32(num_idx_heads * m, 0xD5A2_0000 + ctx as u64, 0.5)
            .into_iter()
            .map(|v| v.abs() + 0.1)
            .collect();

        let iq_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&iq_f32))
            .map_err(|e| gpu_err("iq_f32_buf", e))?;
        let iq_f16_buf = device
            .buffer(m * num_idx_heads * DSA_IDX_DIM * 2)
            .map_err(|e| gpu_err("iq_f16_buf", e))?;
        let hw_buf = device
            .buffer_from_bytes(&f32_bytes(&hw_f32))
            .map_err(|e| gpu_err("hw_buf", e))?;
        let scores_buf = device
            .buffer(m * score_stride * 4)
            .map_err(|e| gpu_err("scores_buf", e))?;
        let keys_buf = device
            .buffer(m * DEFAULT_DSA_MAX_KEYS * 4)
            .map_err(|e| gpu_err("keys_buf", e))?;
        let counts_buf = device.buffer(m * 4).map_err(|e| gpu_err("counts_buf", e))?;

        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode dsa sweep", e))?;
        encode_dsa_idx_q_rope(
            &enc,
            DsaQRopeShape::new(m, num_idx_heads, p0, theta)
                .map_err(|e| gpu_err("q_rope shape", e))?,
            &iq_f32_buf,
            &iq_f16_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_q_rope", e))?;
        encode_dsa_idx_score(
            &enc,
            DsaScoreShape::new(m, num_idx_heads, p0, max_g, score_stride)
                .map_err(|e| gpu_err("score shape", e))?,
            &iq_f16_buf,
            &hw_buf,
            &pooled_cache,
            &scores_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_score", e))?;
        encode_dsa_idx_select(
            &enc,
            DsaSelectShape::new(
                m,
                p0,
                DEFAULT_DSA_TOP_POOLS,
                DEFAULT_DSA_MAX_KEYS,
                score_stride,
            )
            .map_err(|e| gpu_err("select shape", e))?,
            &scores_buf,
            &keys_buf,
            &counts_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_select", e))?;
        enc.finish().map_err(|e| gpu_err("finish dsa sweep", e))?;

        let got_iq_u16 = read_u16_vec(&iq_f16_buf, m * num_idx_heads * DSA_IDX_DIM)?;
        let got_scores = read_f32_vec(&scores_buf, m * score_stride)?;
        let got_keys = read_i32_vec(&keys_buf, m * DEFAULT_DSA_MAX_KEYS)?;
        let got_counts = read_i32_vec(&counts_buf, m)?;

        for t in 0..m {
            let pos = p0 + t;
            let ng = pos / 4;
            let mut want_row_scores = vec![0.0f32; ng];
            for g in 0..ng {
                let mut total = 0.0f64;
                for h in 0..num_idx_heads {
                    let q_base = (t * num_idx_heads + h) * DSA_IDX_DIM;
                    let mut dot = 0.0f64;
                    for d in 0..DSA_IDX_DIM {
                        dot += f16_to_f64(got_iq_u16[q_base + d])
                            * f16_to_f64(got_pooled[g * DSA_IDX_DIM + d]);
                    }
                    total += dot.max(0.0)
                        * f64::from(hw_f32[t * num_idx_heads + h])
                        * f64::from(score_scale);
                }
                want_row_scores[g] = total as f32;
            }
            if ng > 0 {
                let mut got_row = got_scores[t * score_stride..t * score_stride + ng].to_vec();
                let (sa, sr) = check_parity(
                    &format!("dsa_idx_score(ctx={ctx},t={t})"),
                    &want_row_scores,
                    &mut got_row,
                    1.0e-3,
                    2.0e-3,
                    false,
                )?;
                worst_abs = worst_abs.max(sa);
                worst_rel = worst_rel.max(sr);
                cases += 1;
            }

            let count = got_counts[t] as usize;
            let expected_pools = ng.min(DEFAULT_DSA_TOP_POOLS);
            let tail = (pos - 4 * ng) + 1;
            if count != expected_pools * 4 + tail || count > DEFAULT_DSA_MAX_KEYS {
                return Err(format!(
                    "dsa_idx_select(ctx={ctx},t={t}): unexpected count={count}"
                ));
            }
            let row_keys = &got_keys[t * DEFAULT_DSA_MAX_KEYS..t * DEFAULT_DSA_MAX_KEYS + count];
            for w in row_keys.windows(2) {
                if w[0] >= w[1] {
                    return Err(format!(
                        "dsa_idx_select(ctx={ctx},t={t}): non-ascending keys {} >= {}",
                        w[0], w[1]
                    ));
                }
            }
            if ng > DEFAULT_DSA_TOP_POOLS {
                let mut order: Vec<usize> = (0..ng).collect();
                order.sort_by(|&a, &b| {
                    got_scores[t * score_stride + b]
                        .total_cmp(&got_scores[t * score_stride + a])
                        .then_with(|| a.cmp(&b))
                });
                let mut want_groups = order[..DEFAULT_DSA_TOP_POOLS].to_vec();
                want_groups.sort_unstable();
                let got_groups: Vec<usize> = (0..DEFAULT_DSA_TOP_POOLS)
                    .map(|i| (row_keys[i * 4] / 4) as usize)
                    .collect();
                if got_groups != want_groups {
                    return Err(format!(
                        "dsa_idx_select(ctx={ctx},t={t}): top-511 radix selection mismatch"
                    ));
                }
            }
            cases += 1;
        }
    }

    // Signed `+0.0f32` / `-0.0f32` tie stress test at `ctx = 2500` (`ng = 624 > 511`)
    {
        let p0 = 2499usize;
        let max_g = 624usize;
        let mut tied_scores = vec![0.0f32; max_g];
        for (i, s) in tied_scores.iter_mut().enumerate() {
            if i % 2 == 1 {
                *s = -0.0f32;
            }
        }
        let tied_buf = device
            .buffer_from_bytes(&f32_bytes(&tied_scores))
            .map_err(|e| gpu_err("tied_buf", e))?;
        let keys_buf = device
            .buffer(DEFAULT_DSA_MAX_KEYS * 4)
            .map_err(|e| gpu_err("tied keys_buf", e))?;
        let counts_buf = device
            .buffer(4)
            .map_err(|e| gpu_err("tied counts_buf", e))?;
        let enc = device.encode().map_err(|e| gpu_err("encode tie", e))?;
        encode_dsa_idx_select(
            &enc,
            DsaSelectShape::new(1, p0, DEFAULT_DSA_TOP_POOLS, DEFAULT_DSA_MAX_KEYS, max_g)
                .map_err(|e| gpu_err("tie select shape", e))?,
            &tied_buf,
            &keys_buf,
            &counts_buf,
        )
        .map_err(|e| gpu_err("tie dsa_idx_select", e))?;
        enc.finish().map_err(|e| gpu_err("finish tie", e))?;
        let count = read_i32_vec(&counts_buf, 1)?[0] as usize;
        let top_tokens = DEFAULT_DSA_TOP_POOLS * DSA_POOL_RATIO;
        let tail_start = (p0 / DSA_POOL_RATIO) * DSA_POOL_RATIO;
        let tail_len = p0 + 1 - tail_start;
        let expected_count = (top_tokens + tail_len).min(DEFAULT_DSA_MAX_KEYS);
        if count != expected_count {
            return Err(format!(
                "dsa_idx_select tie stress count={count} != {expected_count}"
            ));
        }
        let keys = read_i32_vec(&keys_buf, count)?;
        let expected_head: Vec<i32> = (0..top_tokens as i32).collect();
        let expected_tail: Vec<i32> = (tail_start as i32..=p0 as i32).collect();
        if keys[..top_tokens] != expected_head[..] || keys[top_tokens..count] != expected_tail[..] {
            return Err(
                "dsa_idx_select +0.0/-0.0 tie stress failed canonical ascending order".into(),
            );
        }
        cases += 1;
    }

    // Tree-8 pipeline + 3D MRoPE equivalence + `dsa_idx_compact_kv_ivg`
    {
        let tree_parents = [-1i8, 0, 0, 1, 1, 2, 3, 5];
        let tree = MlaTreeSpec::from_parents(&tree_parents).map_err(|e| gpu_err("tree", e))?;
        let p0_tree = 22usize;
        let max_g_tree = (p0_tree + 8) / 4 + 2;
        let tmp_pooled = device
            .buffer(8 * 2 * DSA_IDX_DIM * 2)
            .map_err(|e| gpu_err("tmp_pooled", e))?;
        let iq_tree_f32 = prng_f32(8 * num_idx_heads * DSA_IDX_DIM, 0xD5A3_7777, 0.8);
        let iq_tree_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&iq_tree_f32))
            .map_err(|e| gpu_err("iq_tree_f32_buf", e))?;
        let iq_tree_f16_buf = device
            .buffer(8 * num_idx_heads * DSA_IDX_DIM * 2)
            .map_err(|e| gpu_err("iq_tree_f16_buf", e))?;
        let hw_tree = vec![0.25f32; 8 * num_idx_heads];
        let hw_tree_buf = device
            .buffer_from_bytes(&f32_bytes(&hw_tree))
            .map_err(|e| gpu_err("hw_tree_buf", e))?;
        let scores_tree_buf = device
            .buffer(8 * max_g_tree * 4)
            .map_err(|e| gpu_err("scores_tree_buf", e))?;
        let keys_tree_buf = device
            .buffer(8 * DEFAULT_DSA_MAX_KEYS * 4)
            .map_err(|e| gpu_err("keys_tree_buf", e))?;
        let counts_tree_buf = device
            .buffer(8 * 4)
            .map_err(|e| gpu_err("counts_tree_buf", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode tree dsa", e))?;
        encode_dsa_idx_pool_tree(
            &enc,
            DsaPoolShape::for_token_span(p0_tree, 8, 0, theta, eps)
                .map_err(|e| gpu_err("pool tree shape", e))?,
            tree,
            &ivg_cache,
            &ape_buf,
            &knorm_buf,
            &tmp_pooled,
        )
        .map_err(|e| gpu_err("dsa_idx_pool_tree", e))?;
        encode_dsa_idx_q_rope_tree(
            &enc,
            DsaQRopeShape::new(8, num_idx_heads, p0_tree, theta)
                .map_err(|e| gpu_err("q_rope tree shape", e))?,
            tree,
            &iq_tree_f32_buf,
            &iq_tree_f16_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_q_rope_tree", e))?;
        encode_dsa_idx_score_tree(
            &enc,
            DsaScoreShape::new(8, num_idx_heads, p0_tree, max_g_tree, max_g_tree)
                .map_err(|e| gpu_err("score tree shape", e))?,
            tree,
            &iq_tree_f16_buf,
            &hw_tree_buf,
            &pooled_cache,
            &tmp_pooled,
            &scores_tree_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_score_tree", e))?;
        encode_dsa_idx_select_tree(
            &enc,
            DsaSelectShape::new(
                8,
                p0_tree,
                DEFAULT_DSA_TOP_POOLS,
                DEFAULT_DSA_MAX_KEYS,
                max_g_tree,
            )
            .map_err(|e| gpu_err("select tree shape", e))?,
            tree,
            &scores_tree_buf,
            &keys_tree_buf,
            &counts_tree_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_select_tree", e))?;
        enc.finish().map_err(|e| gpu_err("finish tree dsa", e))?;

        let tree_counts = read_i32_vec(&counts_tree_buf, 8)?;
        let tree_keys = read_i32_vec(&keys_tree_buf, 8 * DEFAULT_DSA_MAX_KEYS)?;
        let expected_node7_len = p0_tree + usize::from(tree.depths()[7]) + 1;
        let expected_node7: Vec<i32> = (0..expected_node7_len as i32).collect();
        if tree_counts[7] as usize != expected_node7_len
            || tree_keys[7 * DEFAULT_DSA_MAX_KEYS..7 * DEFAULT_DSA_MAX_KEYS + expected_node7_len]
                != expected_node7[..]
        {
            return Err("dsa_idx_select_tree node 7 mismatch".into());
        }
        cases += 1;

        let selector =
            build_interleaved_mrope_selector(DEFAULT_TRAILING_MROPE_SECTION_64, rotary_dim)
                .map_err(|e| gpu_err("selector", e))?;
        let selector_buf = device
            .buffer_from_bytes(&selector)
            .map_err(|e| gpu_err("selector_buf", e))?;
        let pos_pool_text: Vec<i32> = (0..16).flat_map(|t| [t, t, t]).collect();
        let pos_pool_buf = device
            .buffer_from_bytes(&i32_bytes(&pos_pool_text))
            .map_err(|e| gpu_err("pos_pool_buf", e))?;
        let pooled_mrope_buf = device
            .buffer(4 * DSA_IDX_DIM * 2)
            .map_err(|e| gpu_err("pooled_mrope_buf", e))?;
        let iq_mrope_buf = device
            .buffer(4 * num_idx_heads * DSA_IDX_DIM * 2)
            .map_err(|e| gpu_err("iq_mrope_buf", e))?;
        let iq_1d_buf = device
            .buffer(4 * num_idx_heads * DSA_IDX_DIM * 2)
            .map_err(|e| gpu_err("iq_1d_buf", e))?;
        let pos_q_text: Vec<i32> = (0..4).flat_map(|t| [t, t, t]).collect();
        let pos_q_buf = device
            .buffer_from_bytes(&i32_bytes(&pos_q_text))
            .map_err(|e| gpu_err("pos_q_buf", e))?;

        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode mrope dsa", e))?;
        encode_dsa_idx_pool_mrope(
            &enc,
            DsaPoolShape::for_token_span(0, 16, 0, theta, eps)
                .map_err(|e| gpu_err("pool mrope shape", e))?,
            &ivg_cache,
            &ape_buf,
            &knorm_buf,
            &pos_pool_buf,
            &selector_buf,
            &pooled_mrope_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_pool_mrope", e))?;
        encode_dsa_idx_q_mrope(
            &enc,
            DsaQRopeShape::new(4, num_idx_heads, 0, theta)
                .map_err(|e| gpu_err("q mrope shape", e))?,
            &iq_tree_f32_buf,
            &pos_q_buf,
            &selector_buf,
            &iq_mrope_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_q_mrope", e))?;
        encode_dsa_idx_q_rope(
            &enc,
            DsaQRopeShape::new(4, num_idx_heads, 0, theta).map_err(|e| gpu_err("q 1d shape", e))?,
            &iq_tree_f32_buf,
            &iq_1d_buf,
        )
        .map_err(|e| gpu_err("dsa_idx_q_rope", e))?;
        enc.finish().map_err(|e| gpu_err("finish mrope dsa", e))?;

        if read_u16_vec(&pooled_mrope_buf, 4 * DSA_IDX_DIM)? != got_pooled[..4 * DSA_IDX_DIM]
            || read_u16_vec(&iq_mrope_buf, 4 * num_idx_heads * DSA_IDX_DIM)?
                != read_u16_vec(&iq_1d_buf, 4 * num_idx_heads * DSA_IDX_DIM)?
        {
            return Err("dsa 3D MRoPE t=h=w equivalence failed".into());
        }
        cases += 1;

        let kv_dummy: Vec<u16> = (0..(32 * MLA_FAST_KV_ROW))
            .map(|i| (i & 0x7FFF) as u16)
            .collect();
        let kv_comp_buf = device
            .buffer_from_bytes(&u16_bytes(&kv_dummy))
            .map_err(|e| gpu_err("kv_comp_buf", e))?;
        let ivg_before = read_u16_vec(&ivg_cache, 28 * DSA_IVG_ROW_DIM)?;
        let accepted = [0u8, 2, 5, 7];
        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode compact_kv_ivg", e))?;
        encode_dsa_idx_compact_kv_ivg(
            &enc,
            &kv_comp_buf,
            &ivg_cache,
            20,
            0,
            0,
            MLA_FAST_KV_ROW,
            &accepted,
        )
        .map_err(|e| gpu_err("dsa_idx_compact_kv_ivg", e))?;
        enc.finish()
            .map_err(|e| gpu_err("finish compact_kv_ivg", e))?;
        let kv_after = read_u16_vec(&kv_comp_buf, 28 * MLA_FAST_KV_ROW)?;
        let ivg_after = read_u16_vec(&ivg_cache, 28 * DSA_IVG_ROW_DIM)?;
        for (step, &node) in accepted.iter().enumerate() {
            let dst = 20 + step;
            let src = 20 + usize::from(node);
            if kv_after[dst * MLA_FAST_KV_ROW..(dst + 1) * MLA_FAST_KV_ROW]
                != kv_dummy[src * MLA_FAST_KV_ROW..(src + 1) * MLA_FAST_KV_ROW]
                || ivg_after[dst * DSA_IVG_ROW_DIM..(dst + 1) * DSA_IVG_ROW_DIM]
                    != ivg_before[src * DSA_IVG_ROW_DIM..(src + 1) * DSA_IVG_ROW_DIM]
            {
                return Err(format!(
                    "dsa_idx_compact_kv_ivg mismatch at step={step} node={node}"
                ));
            }
        }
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
// 18. ihc_engram: 4-stream iHC (`expand`, Split-K `pre_reduce` M=1 vs M=8,
//     `post_scatter`, `head_reduce`) + Engram (`ngram_per_head_norm`,
//     `ngram_gate_apply_4stream` with masked `valid=0` zero-delta check)
// ---------------------------------------------------------------------------

pub(super) fn verify_ihc_engram(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-4;
    const TOL_REL: f32 = 1.0e-4;

    let kernels = required_ihc_engram_kernels();
    let device = open_device(&kernels)?;

    let h = 3072usize;
    let flat = IHC_NUM_STREAMS * h;
    let rms_eps = 1.0e-6f32;
    let hc_eps = 1.0e-5f32;
    let hc_mag = 2.0f32;

    let mut tracker = ParityTracker::new(inject_perturbation);

    // 1. 4-stream iHC pipeline + `M = 1` vs `M = 8` Split-K bit-identity
    let m = 8usize;
    let embed_in = prng_f32(m * h, 0x1AC0_0001, 1.1);
    let x_init = prng_f32(m * flat, 0x1AC0_0002, 1.3);
    let hc_fn_f32 = prng_f32(8 * flat, 0x1AC0_0003, 0.15);
    let hc_scale = [0.65f32, -0.45f32];
    let hc_base = prng_f32(8, 0x1AC0_0005, 0.5);
    let branch_out = prng_f32(m * h, 0x1AC0_0006, 0.9);
    let hc_head_fn = prng_f32(4 * flat, 0x1AC0_0007, 0.15);
    let hc_head_scale = [0.55f32];
    let hc_head_base = prng_f32(4, 0x1AC0_0008, 0.4);

    let embed_buf = device
        .buffer_from_bytes(&f32_bytes(&embed_in))
        .map_err(|e| gpu_err("embed_buf", e))?;
    let expand_buf = device
        .buffer(m * flat * 4)
        .map_err(|e| gpu_err("expand_buf", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode expand", e))?;
    encode_ihc_expand_4stream(&enc, m, h, &embed_buf, &expand_buf)
        .map_err(|e| gpu_err("ihc_expand_4stream", e))?;
    enc.finish().map_err(|e| gpu_err("finish expand", e))?;
    let got_expand = read_f32_vec(&expand_buf, m * flat)?;
    for t in 0..m {
        for s in 0..IHC_NUM_STREAMS {
            if got_expand[t * flat + s * h..t * flat + (s + 1) * h] != embed_in[t * h..(t + 1) * h]
            {
                return Err(format!("ihc_expand_4stream mismatch at t={t} stream={s}"));
            }
        }
    }
    tracker.cases += 1;

    let x_buf = device
        .buffer_from_bytes(&f32_bytes(&x_init))
        .map_err(|e| gpu_err("x_buf", e))?;
    let fn_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_fn_f32))
        .map_err(|e| gpu_err("fn_buf", e))?;
    let sc_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_scale))
        .map_err(|e| gpu_err("sc_buf", e))?;
    let ba_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_base))
        .map_err(|e| gpu_err("ba_buf", e))?;
    let cur_m8_buf = device
        .buffer(m * h * 4)
        .map_err(|e| gpu_err("cur_m8_buf", e))?;
    let post_m8_buf = device
        .buffer(m * 4 * 4)
        .map_err(|e| gpu_err("post_m8_buf", e))?;
    let cur_m1_buf = device.buffer(h * 4).map_err(|e| gpu_err("cur_m1_buf", e))?;
    let post_m1_buf = device
        .buffer(4 * 4)
        .map_err(|e| gpu_err("post_m1_buf", e))?;

    let ihc_shape_m8 =
        IhcShape::new(m, h, rms_eps, hc_eps, hc_mag).map_err(|e| gpu_err("IhcShape m8", e))?;
    let ihc_shape_m1 =
        IhcShape::new(1, h, rms_eps, hc_eps, hc_mag).map_err(|e| gpu_err("IhcShape m1", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode pre_reduce", e))?;
    encode_ihc_pre_reduce(
        &enc,
        ihc_shape_m8,
        &x_buf,
        &fn_buf,
        &sc_buf,
        &ba_buf,
        &cur_m8_buf,
        &post_m8_buf,
    )
    .map_err(|e| gpu_err("ihc_pre_reduce m8", e))?;
    encode_ihc_pre_reduce(
        &enc,
        ihc_shape_m1,
        &x_buf,
        &fn_buf,
        &sc_buf,
        &ba_buf,
        &cur_m1_buf,
        &post_m1_buf,
    )
    .map_err(|e| gpu_err("ihc_pre_reduce m1", e))?;
    enc.finish().map_err(|e| gpu_err("finish pre_reduce", e))?;

    let mut got_cur_m8 = read_f32_vec(&cur_m8_buf, m * h)?;
    let mut got_post_m8 = read_f32_vec(&post_m8_buf, m * 4)?;
    let got_cur_m1 = read_f32_vec(&cur_m1_buf, h)?;
    let got_post_m1 = read_f32_vec(&post_m1_buf, 4)?;
    if got_cur_m8[..h] != got_cur_m1[..] || got_post_m8[..4] != got_post_m1[..] {
        return Err("ihc_pre_reduce M=1 vs M=8 invariance mismatch".into());
    }

    let branch_buf = device
        .buffer_from_bytes(&f32_bytes(&branch_out))
        .map_err(|e| gpu_err("branch_buf", e))?;
    let head_fn_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_head_fn))
        .map_err(|e| gpu_err("head_fn_buf", e))?;
    let head_sc_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_head_scale))
        .map_err(|e| gpu_err("head_sc_buf", e))?;
    let head_ba_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_head_base))
        .map_err(|e| gpu_err("head_ba_buf", e))?;
    let collapsed_buf = device
        .buffer(m * h * 4)
        .map_err(|e| gpu_err("collapsed_buf", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode scatter/head", e))?;
    encode_ihc_post_scatter(&enc, m, h, &x_buf, &branch_buf, &post_m8_buf)
        .map_err(|e| gpu_err("ihc_post_scatter", e))?;
    encode_ihc_head_reduce(
        &enc,
        ihc_shape_m8,
        &x_buf,
        &head_fn_buf,
        &head_sc_buf,
        &head_ba_buf,
        &collapsed_buf,
    )
    .map_err(|e| gpu_err("ihc_head_reduce", e))?;
    enc.finish()
        .map_err(|e| gpu_err("finish scatter/head", e))?;

    let mut got_x_after = read_f32_vec(&x_buf, m * flat)?;
    let mut got_collapsed = read_f32_vec(&collapsed_buf, m * h)?;

    let mut want_cur = vec![0.0f32; m * h];
    let mut want_post = vec![0.0f32; m * 4];
    let mut want_x_after = vec![0.0f32; m * flat];
    let mut want_collapsed = vec![0.0f32; m * h];
    for t in 0..m {
        let row_f64: Vec<f64> = x_init[t * flat..(t + 1) * flat]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let normed = cpu_rms_norm_f64(&row_f64, None, rms_eps);
        let mut pre_mix = [0.0f64; 4];
        let mut post_mix = [0.0f64; 4];
        for s in 0..4 {
            let mut d_pre = 0.0f64;
            let mut d_post = 0.0f64;
            for i in 0..flat {
                d_pre += normed[i] * f64::from(hc_fn_f32[s * flat + i]);
                d_post += normed[i] * f64::from(hc_fn_f32[(4 + s) * flat + i]);
            }
            let z_pre = d_pre * f64::from(hc_scale[0]) + f64::from(hc_base[s]);
            let z_post = d_post * f64::from(hc_scale[1]) + f64::from(hc_base[4 + s]);
            pre_mix[s] = 1.0 / (1.0 + (-z_pre).exp()) + f64::from(hc_eps);
            post_mix[s] = f64::from(hc_mag) * (1.0 / (1.0 + (-z_post).exp())) + f64::from(hc_eps);
            want_post[t * 4 + s] = post_mix[s] as f32;
        }
        let mut updated_row = vec![0.0f64; flat];
        for d in 0..h {
            let cur = pre_mix[0] * row_f64[d]
                + pre_mix[1] * row_f64[h + d]
                + pre_mix[2] * row_f64[2 * h + d]
                + pre_mix[3] * row_f64[3 * h + d];
            want_cur[t * h + d] = cur as f32;
            for s in 0..4 {
                let u = row_f64[s * h + d] + f64::from(branch_out[t * h + d]) * post_mix[s];
                updated_row[s * h + d] = u;
                want_x_after[t * flat + s * h + d] = u as f32;
            }
        }
        let head_normed = cpu_rms_norm_f64(&updated_row, None, rms_eps);
        let mut head_mix = [0.0f64; 4];
        for s in 0..4 {
            let mut dot = 0.0f64;
            for i in 0..flat {
                dot += head_normed[i] * f64::from(hc_head_fn[s * flat + i]);
            }
            let z = dot * f64::from(hc_head_scale[0]) + f64::from(hc_head_base[s]);
            head_mix[s] = 1.0 / (1.0 + (-z).exp()) + f64::from(hc_eps);
        }
        for d in 0..h {
            let col = head_mix[0] * updated_row[d]
                + head_mix[1] * updated_row[h + d]
                + head_mix[2] * updated_row[2 * h + d]
                + head_mix[3] * updated_row[3 * h + d];
            want_collapsed[t * h + d] = col as f32;
        }
    }

    record_parity(
        "ihc_pre_reduce_cur",
        &want_cur,
        &mut got_cur_m8,
        5.0e-5,
        5.0e-5,
        &mut tracker,
    )?;
    record_parity(
        "ihc_pre_reduce_post",
        &want_post,
        &mut got_post_m8,
        5.0e-5,
        5.0e-5,
        &mut tracker,
    )?;
    record_parity(
        "ihc_post_scatter",
        &want_x_after,
        &mut got_x_after,
        5.0e-5,
        5.0e-5,
        &mut tracker,
    )?;
    record_parity(
        "ihc_head_reduce",
        &want_collapsed,
        &mut got_collapsed,
        5.0e-5,
        5.0e-5,
        &mut tracker,
    )?;

    // 2. Engram `ngram_per_head_norm` (BF16 + F32) & `ngram_gate_apply_4stream` (with masked `valid=0`)
    let nh_eng = DEFAULT_ENGRAM_NUM_HEADS;
    let hd_eng = DEFAULT_ENGRAM_HEAD_DIM;
    let eng_dim = nh_eng * hd_eng;
    let t_eng = 5usize;

    let raw_rows_f32 = prng_f32(t_eng * eng_dim, 0xE660_0001, 1.4);
    let raw_rows_bf16: Vec<u16> = raw_rows_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let raw_rows_bf16_as_f32: Vec<f32> = raw_rows_bf16.iter().copied().map(bf16_to_f32).collect();
    let head_norms_f32: Vec<f32> = prng_f32(eng_dim, 0xE660_0002, 0.4)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();

    let mut valid_u8 = vec![1u8; t_eng * nh_eng];
    for hh in (1..nh_eng).step_by(2) {
        valid_u8[nh_eng + hh] = 0;
    }
    for hh in 0..nh_eng {
        valid_u8[2 * nh_eng + hh] = 0; // Masked image token (`valid = 0` across all heads)
    }

    let rows_bf16_buf = device
        .buffer_from_bytes(&u16_bytes(&raw_rows_bf16))
        .map_err(|e| gpu_err("rows_bf16_buf", e))?;
    let rows_f32_buf = device
        .buffer_from_bytes(&f32_bytes(&raw_rows_bf16_as_f32))
        .map_err(|e| gpu_err("rows_f32_buf", e))?;
    let hnorm_buf = device
        .buffer_from_bytes(&f32_bytes(&head_norms_f32))
        .map_err(|e| gpu_err("hnorm_buf", e))?;
    let valid_buf = device
        .buffer_from_bytes(&valid_u8)
        .map_err(|e| gpu_err("valid_buf", e))?;
    let emb_bf16_buf = device
        .buffer(t_eng * eng_dim * 4)
        .map_err(|e| gpu_err("emb_bf16_buf", e))?;
    let emb_f32_buf = device
        .buffer(t_eng * eng_dim * 4)
        .map_err(|e| gpu_err("emb_f32_buf", e))?;

    let norm_shape = NgramNormShape::new(t_eng, nh_eng, hd_eng, ENGRAM_EPS)
        .map_err(|e| gpu_err("NgramNormShape", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode ngram norm", e))?;
    encode_ngram_per_head_norm(
        &enc,
        norm_shape,
        NgramRowDtype::Bf16,
        &rows_bf16_buf,
        &hnorm_buf,
        &valid_buf,
        &emb_bf16_buf,
    )
    .map_err(|e| gpu_err("ngram_per_head_norm bf16", e))?;
    encode_ngram_per_head_norm(
        &enc,
        norm_shape,
        NgramRowDtype::F32,
        &rows_f32_buf,
        &hnorm_buf,
        &valid_buf,
        &emb_f32_buf,
    )
    .map_err(|e| gpu_err("ngram_per_head_norm f32", e))?;
    enc.finish().map_err(|e| gpu_err("finish ngram norm", e))?;

    let mut want_emb = vec![0.0f32; t_eng * eng_dim];
    for t in 0..t_eng {
        for hh in 0..nh_eng {
            if valid_u8[t * nh_eng + hh] == 0 {
                continue;
            }
            let base = t * eng_dim + hh * hd_eng;
            let head_in: Vec<f64> = raw_rows_bf16[base..base + hd_eng]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();
            let normed = cpu_rms_norm_f64(
                &head_in,
                Some(&head_norms_f32[hh * hd_eng..(hh + 1) * hd_eng]),
                ENGRAM_EPS,
            );
            for d in 0..hd_eng {
                want_emb[base + d] = normed[d] as f32;
            }
        }
    }
    let mut got_emb_bf16 = read_f32_vec(&emb_bf16_buf, t_eng * eng_dim)?;
    let mut got_emb_f32 = read_f32_vec(&emb_f32_buf, t_eng * eng_dim)?;
    record_parity(
        "ngram_per_head_norm_bf16",
        &want_emb,
        &mut got_emb_bf16,
        2.0e-5,
        2.0e-5,
        &mut tracker,
    )?;
    record_parity(
        "ngram_per_head_norm_f32",
        &want_emb,
        &mut got_emb_f32,
        2.0e-5,
        2.0e-5,
        &mut tracker,
    )?;

    let mut k0 = prng_f32(t_eng * h, 0xE660_0010, 0.7);
    let k1 = prng_f32(t_eng * h, 0xE660_0011, 0.7);
    let k2 = prng_f32(t_eng * h, 0xE660_0012, 0.7);
    let k3 = prng_f32(t_eng * h, 0xE660_0013, 0.7);
    let v_proj = prng_f32(t_eng * h, 0xE660_0014, 1.2);
    let mut kv_biases = prng_f32(5 * h, 0xE660_0015, 0.25);
    for d in 0..h {
        k0[3 * h + d] = 0.0;
        kv_biases[d] = 0.0;
    }

    let x_eng_init = prng_f32(t_eng * flat, 0xE660_0016, 1.0);
    let norm_key: Vec<f32> = prng_f32(4 * h, 0xE660_0017, 0.3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let norm_query: Vec<f32> = prng_f32(4 * h, 0xE660_0018, 0.3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let pre_gamma: Vec<f32> = prng_f32(h, 0xE660_0019, 0.3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let hc_scales = prng_f32(4 * h, 0xE660_001A, 0.4);

    let x_eng_buf = device
        .buffer_from_bytes(&f32_bytes(&x_eng_init))
        .map_err(|e| gpu_err("x_eng_buf", e))?;
    let k0_buf = device
        .buffer_from_bytes(&f32_bytes(&k0))
        .map_err(|e| gpu_err("k0_buf", e))?;
    let k1_buf = device
        .buffer_from_bytes(&f32_bytes(&k1))
        .map_err(|e| gpu_err("k1_buf", e))?;
    let k2_buf = device
        .buffer_from_bytes(&f32_bytes(&k2))
        .map_err(|e| gpu_err("k2_buf", e))?;
    let k3_buf = device
        .buffer_from_bytes(&f32_bytes(&k3))
        .map_err(|e| gpu_err("k3_buf", e))?;
    let v_proj_buf = device
        .buffer_from_bytes(&f32_bytes(&v_proj))
        .map_err(|e| gpu_err("v_proj_buf", e))?;
    let kv_bias_buf = device
        .buffer_from_bytes(&f32_bytes(&kv_biases))
        .map_err(|e| gpu_err("kv_bias_buf", e))?;
    let nk_buf = device
        .buffer_from_bytes(&f32_bytes(&norm_key))
        .map_err(|e| gpu_err("nk_buf", e))?;
    let nq_buf = device
        .buffer_from_bytes(&f32_bytes(&norm_query))
        .map_err(|e| gpu_err("nq_buf", e))?;
    let pgamma_buf = device
        .buffer_from_bytes(&f32_bytes(&pre_gamma))
        .map_err(|e| gpu_err("pgamma_buf", e))?;
    let hc_sc_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_scales))
        .map_err(|e| gpu_err("hc_sc_buf", e))?;

    let gate_shape =
        NgramGateShape::new(t_eng, h, nh_eng, rms_eps).map_err(|e| gpu_err("NgramGateShape", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode ngram gate", e))?;
    encode_ngram_gate_apply_4stream(
        &enc,
        gate_shape,
        &x_eng_buf,
        [&k0_buf, &k1_buf, &k2_buf, &k3_buf],
        &v_proj_buf,
        Some(&kv_bias_buf),
        &nk_buf,
        &nq_buf,
        &pgamma_buf,
        &hc_sc_buf,
        &valid_buf,
    )
    .map_err(|e| gpu_err("ngram_gate_apply_4stream", e))?;
    enc.finish().map_err(|e| gpu_err("finish ngram gate", e))?;

    let mut got_x_eng = read_f32_vec(&x_eng_buf, t_eng * flat)?;
    if got_x_eng[2 * flat..3 * flat] != x_eng_init[2 * flat..3 * flat] {
        return Err("ngram_gate_apply_4stream masked valid=0 token leaked non-zero delta".into());
    }

    let k_streams = [&k0, &k1, &k2, &k3];
    let inv_sqrt_h = 1.0 / (h as f64).sqrt();
    let mut want_x_eng = x_eng_init.clone();
    for t in 0..t_eng {
        if !(0..nh_eng).any(|hh| valid_u8[t * nh_eng + hh] != 0) {
            continue;
        }
        let v_in: Vec<f64> = (0..h)
            .map(|d| f64::from(v_proj[t * h + d]) + f64::from(kv_biases[4 * h + d]))
            .collect();
        let vn = cpu_rms_norm_f64(&v_in, Some(&pre_gamma), rms_eps);
        for j in 0..4 {
            let x_in: Vec<f64> = x_eng_init[(t * 4 + j) * h..(t * 4 + j + 1) * h]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let k_in: Vec<f64> = (0..h)
                .map(|d| f64::from(k_streams[j][t * h + d]) + f64::from(kv_biases[j * h + d]))
                .collect();
            let qn = cpu_rms_norm_f64(&x_in, Some(&norm_query[j * h..(j + 1) * h]), rms_eps);
            let kn = cpu_rms_norm_f64(&k_in, Some(&norm_key[j * h..(j + 1) * h]), rms_eps);
            let dot: f64 = qn.iter().zip(kn.iter()).map(|(&a, &b)| a * b).sum::<f64>() * inv_sqrt_h;
            let mag = dot.abs().max(1.0e-6).sqrt();
            let signed_mag = if dot < 0.0 { -mag } else { mag };
            let gate = 1.0 / (1.0 + (-signed_mag).exp());
            for d in 0..h {
                want_x_eng[(t * 4 + j) * h + d] +=
                    (vn[d] * (gate + f64::from(hc_scales[j * h + d]))) as f32;
            }
        }
    }
    record_parity(
        "ngram_gate_apply_4stream",
        &want_x_eng,
        &mut got_x_eng,
        TOL_ABS,
        TOL_REL,
        &mut tracker,
    )?;

    Ok(tracker.finish(TOL_ABS, TOL_REL))
}

// ---------------------------------------------------------------------------
// 19. moe_e512_clamped: 512-expert top_k=16 router+plan, ClampedSwiGlu { limit: 10.0 }
//     indirect GEMV, bucketed GEMM, TensorOps FP16/W4A8 + unclamped SwiGLU negative control
// ---------------------------------------------------------------------------

pub(super) fn verify_moe_e512_clamped(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const NUM_EXPERTS: usize = 512;
    const TOP_K: usize = 16;
    const D: usize = 64;
    const INTER: usize = 64;
    const LIMIT: f32 = 10.0;
    const ROUTE_SCALE: f32 = 3.998;
    const TOL_ABS: f32 = 6.0e-2;
    const TOL_REL: f32 = 5.0e-3;

    let kernels = required_loop_ops_kernels();
    for &k in MOE_E512_KERNELS {
        if !kernels.contains(&k) {
            return Err(format!("required_loop_ops_kernels missing {k}"));
        }
    }
    let device = open_device(&kernels)?;

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        let u = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let unit = ((u >> 40) as f32) / ((1u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    };

    let make_q4_weights = |out_f: usize,
                           in_f: usize,
                           scale_amp: f32,
                           seed_xor: u64|
     -> Result<(Buffer, Buffer, Buffer, Vec<f64>), String> {
        let groups = in_f / 64;
        let total_rows = NUM_EXPERTS * out_f;
        let mut packed = vec![0u32; total_rows * groups * 8];
        let mut scales_u16 = vec![0u16; total_rows * groups];
        let mut biases_u16 = vec![0u16; total_rows * groups];
        let mut dequant = vec![0.0f64; total_rows * in_f];
        let mut st = seed_xor ^ 0xA5A5_5A5A_1357_2468u64;
        for r in 0..total_rows {
            for g in 0..groups {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let sc_raw = scale_amp * (0.5 + (((st >> 32) & 0xFF) as f32) / 255.0);
                let sc_b = f32_to_bf16_rne(sc_raw);
                let bi_b = f32_to_bf16_rne(-7.5 * sc_raw);
                scales_u16[r * groups + g] = sc_b;
                biases_u16[r * groups + g] = bi_b;
                let sc = bf16_to_f64(sc_b);
                let bi = bf16_to_f64(bi_b);
                for w in 0..8 {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let word = (st >> 16) as u32;
                    packed[(r * groups + g) * 8 + w] = word;
                    for n in 0..8 {
                        let q = ((word >> (n * 4)) & 0xF) as f64;
                        dequant[r * in_f + g * 64 + w * 8 + n] = q * sc + bi;
                    }
                }
            }
        }
        let bp = device
            .buffer_from_bytes(&u32_bytes(&packed))
            .map_err(|e| gpu_err("moe_e512 packed", e))?;
        let bs = device
            .buffer_from_bytes(&u16_bytes(&scales_u16))
            .map_err(|e| gpu_err("moe_e512 scales", e))?;
        let bb = device
            .buffer_from_bytes(&u16_bytes(&biases_u16))
            .map_err(|e| gpu_err("moe_e512 biases", e))?;
        Ok((bp, bs, bb, dequant))
    };

    // Large `w13` scale pushes `silu(gate)` and `up` past +-10.0 so `ClampedSwiGlu` activates on every token.
    let (w13_p, w13_s, w13_b, w13_ref) = make_q4_weights(2 * INTER, D, 0.35, 0x11)?;
    let (w2_p, w2_s, w2_b, w2_ref) = make_q4_weights(D, INTER, 0.04, 0x22)?;
    let w13 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w13_p,
        scales: &w13_s,
        biases: &w13_b,
    };
    let w2 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w2_p,
        scales: &w2_s,
        biases: &w2_b,
    };

    let max_t = 140usize;
    let ws = MoeGroupedWorkspace::allocate(&device, max_t, NUM_EXPERTS, TOP_K, D, INTER)
        .map_err(|e| gpu_err("moe_e512 ws", e))?;
    let scratch = MoeTensorPrefillScratch::allocate_with_inter(&device, max_t, TOP_K, D, INTER)
        .map_err(|e| gpu_err("moe_e512 scratch", e))?;
    let clamped_act = MoeActivationKind::ClampedSwiGlu { limit: LIMIT };

    let bias_host: Vec<f32> = (0..NUM_EXPERTS).map(|_| next_f32(0.15)).collect();
    let bias_buf = device
        .buffer_from_bytes(&f32_bytes(&bias_host))
        .map_err(|e| gpu_err("bias_buf", e))?;

    let cpu_route_and_moe = |x_host: &[f32],
                             logits_host: &[f32],
                             tokens: usize,
                             scoring: MoeScoringKind,
                             clamp_lim: Option<f64>|
     -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let mut ids = Vec::with_capacity(tokens * TOP_K);
        let mut wts = Vec::with_capacity(tokens * TOP_K);
        let mut out = vec![0.0f32; tokens * D];
        for tok in 0..tokens {
            let row = &logits_host[tok * NUM_EXPERTS..(tok + 1) * NUM_EXPERTS];
            let probs: Vec<f64> = match scoring {
                MoeScoringKind::Sigmoid => row
                    .iter()
                    .map(|&z| 1.0 / (1.0 + (-f64::from(z)).exp()))
                    .collect(),
                MoeScoringKind::Softmax => {
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f64> = row.iter().map(|&z| f64::from(z - m).exp()).collect();
                    let s: f64 = exps.iter().sum();
                    exps.into_iter().map(|e| e / s).collect()
                }
            };
            let mut pairs: Vec<(usize, f64, f64)> = probs
                .iter()
                .enumerate()
                .map(|(e, &p)| (e, p + f64::from(bias_host[e]), p))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let chosen = &pairs[..TOP_K];
            let wsum: f64 = chosen.iter().map(|c| c.2).sum();
            let sc = f64::from(ROUTE_SCALE) / wsum.max(1e-20);

            let mut tok_acc = vec![0.0f64; D];
            for &(eid, _, pr) in chosen {
                let wt = pr * sc;
                ids.push(eid as u32);
                wts.push(wt as f32);
                let mut h = vec![0.0f64; INTER];
                for (c, hc) in h.iter_mut().enumerate() {
                    let rg = (eid * 2 * INTER + 2 * c) * D;
                    let ru = rg + D;
                    let mut g_acc = 0.0f64;
                    let mut u_acc = 0.0f64;
                    for k in 0..D {
                        let xv = f64::from(x_host[tok * D + k]);
                        g_acc += xv * w13_ref[rg + k];
                        u_acc += xv * w13_ref[ru + k];
                    }
                    let silu = g_acc / (1.0 + (-g_acc).exp());
                    *hc = match clamp_lim {
                        Some(lim) => silu.min(lim) * u_acc.clamp(-lim, lim),
                        None => silu * u_acc,
                    };
                }
                for (col, acc_col) in tok_acc.iter_mut().enumerate() {
                    let r2 = (eid * D + col) * INTER;
                    let mut acc = 0.0f64;
                    for (k, &hk) in h.iter().enumerate() {
                        acc += hk * w2_ref[r2 + k];
                    }
                    *acc_col += acc * wt;
                }
            }
            for col in 0..D {
                out[tok * D + col] = tok_acc[col] as f32;
            }
        }
        (ids, wts, out)
    };

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;

    // 1. Router exact parity on `E = 512, top_k = 16` (`Sigmoid` + `Softmax`, ties `> 256`)
    for scoring in [MoeScoringKind::Sigmoid, MoeScoringKind::Softmax] {
        let t_r = 5usize;
        let mut logits_host: Vec<f32> = (0..t_r * NUM_EXPERTS).map(|_| next_f32(2.5)).collect();
        logits_host[300] = 9.0;
        logits_host[412] = 9.0;
        logits_host[511] = 9.0;
        let logits_buf = device
            .buffer_from_bytes(&f32_bytes(&logits_host))
            .map_err(|e| gpu_err("logits_buf", e))?;
        let enc = device.encode().map_err(|e| gpu_err("encode route", e))?;
        encode_moe_route_topk(
            &enc,
            &logits_buf,
            Some(&bias_buf),
            &ws.topk_ids,
            &ws.topk_weights,
            t_r,
            NUM_EXPERTS,
            TOP_K,
            scoring,
            ROUTE_SCALE,
            true,
        )
        .map_err(|e| gpu_err("moe_route_topk_e512", e))?;
        enc.finish().map_err(|e| gpu_err("finish route", e))?;

        let (exp_ids, exp_wts, _) =
            cpu_route_and_moe(&vec![0.0; t_r * D], &logits_host, t_r, scoring, Some(10.0));
        let got_ids = ws.topk_ids.read_u32().map_err(|e| gpu_err("read ids", e))?;
        let mut got_wts = ws
            .topk_weights
            .read_f32()
            .map_err(|e| gpu_err("read wts", e))?;
        if got_ids[..t_r * TOP_K] != exp_ids[..] || !exp_ids.iter().any(|&e| e >= 256) {
            return Err(format!("512-expert router topk_ids mismatch ({scoring:?})"));
        }
        let (a, r) = check_parity(
            &format!("moe_route_topk_e512({scoring:?})"),
            &exp_wts,
            &mut got_wts[..t_r * TOP_K],
            1.0e-5,
            1.0e-5,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    // 2. Indirect GEMV (`M = 1, 5, 13`)
    for &tokens in &[1usize, 5usize, 13usize] {
        let x_host: Vec<f32> = (0..tokens * D).map(|_| next_f32(3.0)).collect();
        let logits_host: Vec<f32> = (0..tokens * NUM_EXPERTS).map(|_| next_f32(2.0)).collect();
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("x_buf", e))?;
        let logits_buf = device
            .buffer_from_bytes(&f32_bytes(&logits_host))
            .map_err(|e| gpu_err("logits_buf", e))?;

        let (_, _, ref_clamped) = cpu_route_and_moe(
            &x_host,
            &logits_host,
            tokens,
            MoeScoringKind::Sigmoid,
            Some(f64::from(LIMIT)),
        );
        let (_, _, ref_unclamped) =
            cpu_route_and_moe(&x_host, &logits_host, tokens, MoeScoringKind::Sigmoid, None);

        // Negative control invariant: ensure fixture triggers clamping AND unclamped fails parity.
        if check_rel_l2_cos(
            "unclamped_probe",
            &ref_clamped,
            &ref_unclamped,
            5.0e-3,
            0.9999,
        )
        .is_ok()
        {
            return Err("fixture failed to trigger ClampedSwiGlu divergence".into());
        }

        // When `inject_perturbation` is true on the first GEMV case, actually dispatch unclamped
        // `MoeActivationKind::SwiGlu` on GPU and assert it gets rejected by the clamped parity gate!
        let dispatch_act = if inject_perturbation && tokens == 1 {
            MoeActivationKind::SwiGlu
        } else {
            clamped_act
        };

        let out_fused = device
            .buffer(tokens * D * 4)
            .map_err(|e| gpu_err("out_fused", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode fused gemv", e))?;
        encode_moe_route_and_indirect_gemv_with_epilogue(
            &enc,
            &logits_buf,
            Some(&bias_buf),
            MoeScoringKind::Sigmoid,
            ROUTE_SCALE,
            true,
            &x_buf,
            w13,
            w2,
            &ws,
            tokens,
            NUM_EXPERTS,
            TOP_K,
            D,
            INTER,
            dispatch_act,
            MoeCombineEpilogue::PlainOut(&out_fused),
        )
        .map_err(|e| gpu_err("fused e512 gemv", e))?;
        enc.finish().map_err(|e| gpu_err("finish fused gemv", e))?;

        let got_fused = out_fused.read_f32().map_err(|e| gpu_err("read fused", e))?;
        let (a, r) = check_rel_l2_cos(
            &format!("moe_e512_fused_gemv(M={tokens})"),
            &ref_clamped,
            &got_fused,
            5.0e-3,
            0.9999,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        let out_plain = device
            .buffer(tokens * D * 4)
            .map_err(|e| gpu_err("out_plain", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("encode plain gemv", e))?;
        encode_moe_indirect_gemv(&enc, &x_buf, w13, w2, &ws, &out_plain, tokens, clamped_act)
            .map_err(|e| gpu_err("plain e512 gemv", e))?;
        enc.finish().map_err(|e| gpu_err("finish plain gemv", e))?;
        let got_plain = out_plain.read_f32().map_err(|e| gpu_err("read plain", e))?;
        let (a2, r2) = check_rel_l2_cos(
            &format!("moe_e512_plain_gemv(M={tokens})"),
            &ref_clamped,
            &got_plain,
            5.0e-5,
            0.999_999,
        )?;
        worst_abs = worst_abs.max(a2);
        worst_rel = worst_rel.max(r2);
        cases += 1;
    }

    // 3. Bucketed GEMM (`M = 24 <= 128` and `M = 140 > 128`) across universal HMMA + Apple10 TensorOps
    for &tokens in &[24usize, 140usize] {
        let x_host: Vec<f32> = (0..tokens * D).map(|_| next_f32(3.0)).collect();
        let logits_host: Vec<f32> = (0..tokens * NUM_EXPERTS).map(|_| next_f32(2.0)).collect();
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("x_buf", e))?;
        let logits_buf = device
            .buffer_from_bytes(&f32_bytes(&logits_host))
            .map_err(|e| gpu_err("logits_buf", e))?;
        let (_, _, ref_clamped) = cpu_route_and_moe(
            &x_host,
            &logits_host,
            tokens,
            MoeScoringKind::Sigmoid,
            Some(f64::from(LIMIT)),
        );

        let out_gemm = device
            .buffer(tokens * D * 4)
            .map_err(|e| gpu_err("out_gemm", e))?;
        let enc = device.encode().map_err(|e| gpu_err("encode gemm", e))?;
        encode_moe_route_topk(
            &enc,
            &logits_buf,
            Some(&bias_buf),
            &ws.topk_ids,
            &ws.topk_weights,
            tokens,
            NUM_EXPERTS,
            TOP_K,
            MoeScoringKind::Sigmoid,
            ROUTE_SCALE,
            true,
        )
        .map_err(|e| gpu_err("route gemm", e))?;
        encode_moe_bucketed_gemm(&enc, &x_buf, w13, w2, &ws, &out_gemm, tokens, clamped_act)
            .map_err(|e| gpu_err("bucketed gemm", e))?;
        enc.finish().map_err(|e| gpu_err("finish gemm", e))?;
        let got_gemm = out_gemm.read_f32().map_err(|e| gpu_err("read gemm", e))?;
        let (a, r) = check_rel_l2_cos(
            &format!("moe_e512_hmma_gemm(M={tokens})"),
            &ref_clamped,
            &got_gemm,
            5.0e-3,
            0.9999,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        if device.supports_moe_tensor_gemm() {
            let out_tensor = device
                .buffer(tokens * D * 4)
                .map_err(|e| gpu_err("out_tensor", e))?;
            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode tensor gemm", e))?;
            encode_moe_bucketed_gemm_tensor_with_epilogue(
                &enc,
                &x_buf,
                w13,
                w2,
                &ws,
                &scratch,
                tokens,
                NUM_EXPERTS,
                TOP_K,
                D,
                INTER,
                clamped_act,
                MoeCombineEpilogue::PlainOut(&out_tensor),
            )
            .map_err(|e| gpu_err("tensor gemm", e))?;
            enc.finish().map_err(|e| gpu_err("finish tensor gemm", e))?;
            let got_tensor = out_tensor
                .read_f32()
                .map_err(|e| gpu_err("read tensor", e))?;
            let (at, rt) = check_rel_l2_cos(
                &format!("moe_e512_tensor_fp16(M={tokens})"),
                &ref_clamped,
                &got_tensor,
                5.0e-3,
                0.9999,
            )?;
            worst_abs = worst_abs.max(at);
            worst_rel = worst_rel.max(rt);
            cases += 1;

            if device.supports_w4a8_tensor_matmul() {
                let out_w4a8 = device
                    .buffer(tokens * D * 4)
                    .map_err(|e| gpu_err("out_w4a8", e))?;
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("encode w4a8 gemm", e))?;
                encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue(
                    &enc,
                    &x_buf,
                    w13,
                    w2,
                    &ws,
                    &scratch,
                    tokens,
                    NUM_EXPERTS,
                    TOP_K,
                    D,
                    INTER,
                    clamped_act,
                    MoeCombineEpilogue::PlainOut(&out_w4a8),
                )
                .map_err(|e| gpu_err("w4a8 gemm", e))?;
                enc.finish().map_err(|e| gpu_err("finish w4a8 gemm", e))?;
                let got_w4a8 = out_w4a8.read_f32().map_err(|e| gpu_err("read w4a8", e))?;
                let (aw, rw) = check_rel_l2_cos(
                    &format!("moe_e512_tensor_w4a8(M={tokens})"),
                    &ref_clamped,
                    &got_w4a8,
                    6.0e-2,
                    0.995,
                )?;
                worst_abs = worst_abs.max(aw);
                worst_rel = worst_rel.max(rw);
                cases += 1;
            }
        }
    }

    // 4. Apple10 W4A8 high-occupancy `m64`/`m128` bit-exact determinism & accuracy gate
    //    covering both `SplitAffine` (`nn_moe_split_tensor.metal`) and `Interleaved`
    //    (`nn_linear_tensor.metal`) across partial and full tiles.
    if device.supports_moe_tensor_gemm() && device.supports_w4a8_tensor_matmul() {
        const DET_E: usize = 64;
        const DET_TOP_K: usize = 8;
        const DET_D: usize = 512;
        const DET_INTER: usize = 256;
        const DET_MAX_T: usize = 1024;
        const DET_ITERS: usize = 32;

        let make_det_q4 = |out_f: usize,
                           in_f: usize,
                           scale_amp: f32,
                           seed_xor: u64|
         -> Result<(Buffer, Buffer, Buffer, Vec<f64>), String> {
            let groups = in_f / 64;
            let total_rows = DET_E * out_f;
            let mut packed = vec![0u32; total_rows * groups * 8];
            let mut scales_u16 = vec![0u16; total_rows * groups];
            let mut biases_u16 = vec![0u16; total_rows * groups];
            let mut dequant = vec![0.0f64; total_rows * in_f];
            let mut st = seed_xor ^ 0x5A5A_A5A5_2468_1357u64;
            for r in 0..total_rows {
                for g in 0..groups {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let sc_raw = scale_amp * (0.5 + (((st >> 32) & 0xFF) as f32) / 255.0);
                    let sc_b = f32_to_bf16_rne(sc_raw);
                    let bi_b = f32_to_bf16_rne(-7.5 * sc_raw);
                    scales_u16[r * groups + g] = sc_b;
                    biases_u16[r * groups + g] = bi_b;
                    let sc = bf16_to_f64(sc_b);
                    let bi = bf16_to_f64(bi_b);
                    for w in 0..8 {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let word = (st >> 16) as u32;
                        packed[(r * groups + g) * 8 + w] = word;
                        for n in 0..8 {
                            let q = ((word >> (n * 4)) & 0xF) as f64;
                            dequant[r * in_f + g * 64 + w * 8 + n] = q * sc + bi;
                        }
                    }
                }
            }
            let bp = device
                .buffer_from_bytes(&u32_bytes(&packed))
                .map_err(|e| gpu_err("det_q4 packed", e))?;
            let bs = device
                .buffer_from_bytes(&u16_bytes(&scales_u16))
                .map_err(|e| gpu_err("det_q4 scales", e))?;
            let bb = device
                .buffer_from_bytes(&u16_bytes(&biases_u16))
                .map_err(|e| gpu_err("det_q4 biases", e))?;
            Ok((bp, bs, bb, dequant))
        };

        let (g_p, g_s, g_b, g_ref) = make_det_q4(DET_INTER, DET_D, 0.05, 0x101)?;
        let (u_p, u_s, u_b, u_ref) = make_det_q4(DET_INTER, DET_D, 0.05, 0x202)?;
        let (w13i_p, w13i_s, w13i_b, w13i_ref) = make_det_q4(2 * DET_INTER, DET_D, 0.05, 0x303)?;
        let (w2d_p, w2d_s, w2d_b, w2d_ref) = make_det_q4(DET_D, DET_INTER, 0.03, 0x404)?;

        let w2_det = MoeExpertWeights::Affine {
            bits: 4,
            packed: &w2d_p,
            scales: &w2d_s,
            biases: &w2d_b,
        };
        let mut ws_det =
            MoeGroupedWorkspace::allocate(&device, DET_MAX_T, DET_E, DET_TOP_K, DET_D, DET_INTER)
                .map_err(|e| gpu_err("det ws", e))?;
        let scratch_det = MoeTensorPrefillScratch::allocate_with_inter(
            &device, DET_MAX_T, DET_TOP_K, DET_D, DET_INTER,
        )
        .map_err(|e| gpu_err("det scratch", e))?;

        let x_det_host: Vec<f32> = (0..DET_MAX_T * DET_D).map(|_| next_f32(1.5)).collect();
        let x_det_buf = device
            .buffer_from_bytes(&f32_bytes(&x_det_host))
            .map_err(|e| gpu_err("x_det_buf", e))?;
        let out_det = device
            .buffer(DET_MAX_T * DET_D * 4)
            .map_err(|e| gpu_err("out_det", e))?;

        // Deterministically populate all 64 experts in each tile regime:
        // M=320 -> 40/expert (m64_partial), M=512 -> 64/expert (m64_full),
        // M=640 -> 80/expert (m128_partial), M=1024 -> 128/expert (m128_full).
        let layouts: [(&str, MoeW13Weights<'_>, bool); 2] = [
            (
                "split_affine",
                MoeW13Weights::SplitAffine {
                    bits: 4,
                    gate_packed: &g_p,
                    gate_scales: &g_s,
                    gate_biases: &g_b,
                    up_packed: &u_p,
                    up_scales: &u_s,
                    up_biases: &u_b,
                },
                true,
            ),
            (
                "interleaved",
                MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w13i_p,
                    scales: &w13i_s,
                    biases: &w13i_b,
                }),
                false,
            ),
        ];

        for &(layout_name, w13_det, is_split) in &layouts {
            for &(regime_name, tokens) in &[
                ("m64_partial", 320usize),
                ("m64_full", 512usize),
                ("m128_partial", 640usize),
                ("m128_full", 1024usize),
            ] {
                let total_assign = tokens * DET_TOP_K;
                let mut topk_ids = vec![0u32; total_assign];
                let mut topk_wts = vec![0.0f32; total_assign];
                let wt_val = 1.0f32 / (DET_TOP_K as f32);
                for tok in 0..tokens {
                    for k in 0..DET_TOP_K {
                        topk_ids[tok * DET_TOP_K + k] = ((tok * DET_TOP_K + k) % DET_E) as u32;
                        topk_wts[tok * DET_TOP_K + k] = wt_val;
                    }
                }
                ws_det
                    .topk_ids
                    .write_range(0, &u32_bytes(&topk_ids))
                    .map_err(|e| gpu_err("write det topk_ids", e))?;
                ws_det
                    .topk_weights
                    .write_range(0, &f32_bytes(&topk_wts))
                    .map_err(|e| gpu_err("write det topk_weights", e))?;

                let out_bytes = tokens * DET_D * 4;
                let inter_bytes = total_assign * DET_INTER * 2;
                let mut ref_out_bytes: Vec<u8> = Vec::new();
                let mut ref_inter_bytes: Vec<u8> = Vec::new();

                for iter in 0..DET_ITERS {
                    let enc = device.encode().map_err(|e| gpu_err("encode w4a8 det", e))?;
                    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                        &enc,
                        &x_det_buf,
                        w13_det,
                        w2_det,
                        &ws_det,
                        &scratch_det,
                        tokens,
                        DET_E,
                        DET_TOP_K,
                        DET_D,
                        DET_INTER,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&out_det),
                    )
                    .map_err(|e| gpu_err("w4a8 det dispatch", e))?;
                    enc.finish().map_err(|e| gpu_err("finish w4a8 det", e))?;

                    let cur_inter = ws_det
                        .inter_buf
                        .read_range(0, inter_bytes)
                        .map_err(|e| gpu_err("read det inter", e))?;
                    let cur_out = out_det
                        .read_range(0, out_bytes)
                        .map_err(|e| gpu_err("read det out", e))?;
                    if iter == 0 {
                        ref_inter_bytes = cur_inter;
                        ref_out_bytes = cur_out;
                    } else {
                        if cur_inter != ref_inter_bytes {
                            return Err(format!(
                                "moe_w4a8_{layout_name}_{regime_name}(M={tokens}) non-deterministic inter_buf on iter {iter}"
                            ));
                        }
                        if cur_out != ref_out_bytes {
                            return Err(format!(
                                "moe_w4a8_{layout_name}_{regime_name}(M={tokens}) non-deterministic out on iter {iter}"
                            ));
                        }
                    }
                }

                // FP64 reference parity across all `tok % 8 == 0` tokens (covers every row 0..cnt
                // of experts 0..7 across all simdgroups and both half-tiles `acc0`/`acc1`).
                let got_all = read_f32_vec(&out_det, tokens * DET_D)?;
                let sample_tokens: Vec<usize> = (0..tokens).step_by(8).collect();
                let mut ref_sample = Vec::with_capacity(sample_tokens.len() * DET_D);
                let mut got_sample = Vec::with_capacity(sample_tokens.len() * DET_D);
                let wt_f64 = f64::from(wt_val);
                let mut h = vec![0.0f64; DET_INTER];
                for &tok in &sample_tokens {
                    let mut tok_acc = vec![0.0f64; DET_D];
                    let x_row = &x_det_host[tok * DET_D..(tok + 1) * DET_D];
                    for k in 0..DET_TOP_K {
                        let eid = topk_ids[tok * DET_TOP_K + k] as usize;
                        for (c, hc) in h.iter_mut().enumerate() {
                            let (rg_slice, ru_slice) = if is_split {
                                let off = (eid * DET_INTER + c) * DET_D;
                                (&g_ref[off..off + DET_D], &u_ref[off..off + DET_D])
                            } else {
                                let off = (eid * 2 * DET_INTER + 2 * c) * DET_D;
                                (
                                    &w13i_ref[off..off + DET_D],
                                    &w13i_ref[off + DET_D..off + 2 * DET_D],
                                )
                            };
                            let mut g_acc = 0.0f64;
                            let mut u_acc = 0.0f64;
                            for d_idx in 0..DET_D {
                                let xv = f64::from(x_row[d_idx]);
                                g_acc += xv * rg_slice[d_idx];
                                u_acc += xv * ru_slice[d_idx];
                            }
                            let silu = g_acc / (1.0 + (-g_acc).exp());
                            *hc = silu * u_acc;
                        }
                        for (col, acc_col) in tok_acc.iter_mut().enumerate() {
                            let r2 = (eid * DET_D + col) * DET_INTER;
                            let w2_row = &w2d_ref[r2..r2 + DET_INTER];
                            let mut acc = 0.0f64;
                            for c in 0..DET_INTER {
                                acc += h[c] * w2_row[c];
                            }
                            *acc_col += acc * wt_f64;
                        }
                    }
                    for col in 0..DET_D {
                        ref_sample.push(tok_acc[col] as f32);
                        got_sample.push(got_all[tok * DET_D + col]);
                    }
                }
                let (ad, rd) = check_rel_l2_cos(
                    &format!("moe_w4a8_{layout_name}_{regime_name}(M={tokens})"),
                    &ref_sample,
                    &got_sample,
                    6.0e-2,
                    0.995,
                )?;
                worst_abs = worst_abs.max(ad);
                worst_rel = worst_rel.max(rd);
                cases += 1;
            }
        }

        // High-occupancy 256-tile W4A8 determinism stress (`E=256, D=2048, INTER=512, M=1280`):
        // saturates all 40 GPU cores with 32 K-groups so AGX register-spill hazards in `m64`/`m128`
        // cannot hide behind low threadgroup occupancy.
        {
            const HI_E: usize = 256;
            const HI_TOP_K: usize = 8;
            const HI_D: usize = 2048;
            const HI_INTER: usize = 512;
            const HI_T: usize = 1280;
            const HI_ITERS: usize = 32;

            let make_hi_q4 = |rows: usize,
                              in_f: usize,
                              seed: u64,
                              scale_amp: f32|
             -> Result<(Buffer, Buffer, Buffer), String> {
                let groups = in_f / 64;
                let mut packed = vec![0u32; rows * groups * 8];
                let mut scales = vec![0u16; rows * groups];
                let mut biases = vec![0u16; rows * groups];
                let mut st = seed ^ 0x9E37_79B9_7F4A_7C15u64;
                for r in 0..rows {
                    for g in 0..groups {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let sc = scale_amp * (0.5 + (((st >> 32) & 0xFF) as f32) / 255.0);
                        scales[r * groups + g] = f32_to_bf16_rne(sc);
                        biases[r * groups + g] = f32_to_bf16_rne(-7.5 * sc);
                        let p_base = (r * groups + g) * 8;
                        for w in 0..8 {
                            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                            packed[p_base + w] = (st >> 16) as u32;
                        }
                    }
                }
                Ok((
                    device
                        .buffer_from_bytes(&u32_bytes(&packed))
                        .map_err(|e| gpu_err("hi_q4 p", e))?,
                    device
                        .buffer_from_bytes(&u16_bytes(&scales))
                        .map_err(|e| gpu_err("hi_q4 s", e))?,
                    device
                        .buffer_from_bytes(&u16_bytes(&biases))
                        .map_err(|e| gpu_err("hi_q4 b", e))?,
                ))
            };

            let (hg_p, hg_s, hg_b) = make_hi_q4(HI_E * HI_INTER, HI_D, 0x511, 0.04)?;
            let (hu_p, hu_s, hu_b) = make_hi_q4(HI_E * HI_INTER, HI_D, 0x522, 0.04)?;
            let (hw2_p, hw2_s, hw2_b) = make_hi_q4(HI_E * HI_D, HI_INTER, 0x533, 0.03)?;
            let hi_w13 = MoeW13Weights::SplitAffine {
                bits: 4,
                gate_packed: &hg_p,
                gate_scales: &hg_s,
                gate_biases: &hg_b,
                up_packed: &hu_p,
                up_scales: &hu_s,
                up_biases: &hu_b,
            };
            let hi_w2 = MoeExpertWeights::Affine {
                bits: 4,
                packed: &hw2_p,
                scales: &hw2_s,
                biases: &hw2_b,
            };
            let mut hi_ws =
                MoeGroupedWorkspace::allocate(&device, HI_T, HI_E, HI_TOP_K, HI_D, HI_INTER)
                    .map_err(|e| gpu_err("hi ws", e))?;
            let hi_scratch = MoeTensorPrefillScratch::allocate_with_inter(
                &device, HI_T, HI_TOP_K, HI_D, HI_INTER,
            )
            .map_err(|e| gpu_err("hi scratch", e))?;
            let hi_x_host: Vec<f32> = (0..HI_T * HI_D).map(|_| next_f32(1.5)).collect();
            let hi_x = device
                .buffer_from_bytes(&f32_bytes(&hi_x_host))
                .map_err(|e| gpu_err("hi x", e))?;
            let hi_out = device
                .buffer(HI_T * HI_D * 4)
                .map_err(|e| gpu_err("hi out", e))?;

            for &(regime_name, active_e) in
                &[("hi_m64_partial", 256usize), ("hi_m128_partial", 128usize)]
            {
                let total_assign = HI_T * HI_TOP_K;
                let mut topk_ids = vec![0u32; total_assign];
                let topk_wts = vec![1.0f32 / (HI_TOP_K as f32); total_assign];
                for tok in 0..HI_T {
                    for k in 0..HI_TOP_K {
                        topk_ids[tok * HI_TOP_K + k] = ((tok * HI_TOP_K + k) % active_e) as u32;
                    }
                }
                hi_ws
                    .topk_ids
                    .write_range(0, &u32_bytes(&topk_ids))
                    .map_err(|e| gpu_err("write hi ids", e))?;
                hi_ws
                    .topk_weights
                    .write_range(0, &f32_bytes(&topk_wts))
                    .map_err(|e| gpu_err("write hi wts", e))?;
                let inter_bytes = total_assign * HI_INTER * 2;
                let out_bytes = HI_T * HI_D * 4;
                let mut ref_inter = Vec::new();
                let mut ref_out = Vec::new();
                for iter in 0..HI_ITERS {
                    let enc = device.encode().map_err(|e| gpu_err("encode hi", e))?;
                    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                        &enc,
                        &hi_x,
                        hi_w13,
                        hi_w2,
                        &hi_ws,
                        &hi_scratch,
                        HI_T,
                        HI_E,
                        HI_TOP_K,
                        HI_D,
                        HI_INTER,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&hi_out),
                    )
                    .map_err(|e| gpu_err("hi w4a8 dispatch", e))?;
                    enc.finish().map_err(|e| gpu_err("finish hi", e))?;
                    let cur_inter = hi_ws
                        .inter_buf
                        .read_range(0, inter_bytes)
                        .map_err(|e| gpu_err("read hi inter", e))?;
                    let cur_out = hi_out
                        .read_range(0, out_bytes)
                        .map_err(|e| gpu_err("read hi out", e))?;
                    if iter == 0 {
                        ref_inter = cur_inter;
                        ref_out = cur_out;
                    } else {
                        if cur_inter != ref_inter {
                            return Err(format!(
                                "moe_w4a8_split_affine_{regime_name}(M={HI_T}) non-deterministic inter_buf on iter {iter}"
                            ));
                        }
                        if cur_out != ref_out {
                            return Err(format!(
                                "moe_w4a8_split_affine_{regime_name}(M={HI_T}) non-deterministic out on iter {iter}"
                            ));
                        }
                    }
                }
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
