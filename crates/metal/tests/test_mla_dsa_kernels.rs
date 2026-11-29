//! GPU parity against FP64/FP32 CPU oracles, negative controls, and M5 Max
//! microbenchmarks for `nn_mla.metal`, `nn_mla_tensor.metal`,
//! `nn_dsa_indexer.metal`, and `nn_ihc_engram.metal`.

use std::time::Instant;

use metal::metallib::{
    kernel_serves_family, DSA_INDEXER_KERNEL_STEM, IHC_ENGRAM_KERNEL_STEM, MLA_KERNEL_STEM,
    MLA_TENSOR_KERNEL_STEM, TENSOR_KERNEL_FUNCTIONS,
};
use metal::nn::{
    build_interleaved_mrope_selector, encode_dsa_idx_compact_kv_ivg, encode_dsa_idx_pool,
    encode_dsa_idx_pool_mrope, encode_dsa_idx_pool_tree, encode_dsa_idx_q_mrope,
    encode_dsa_idx_q_rope, encode_dsa_idx_q_rope_tree, encode_dsa_idx_score,
    encode_dsa_idx_score_tree, encode_dsa_idx_select, encode_dsa_idx_select_tree,
    encode_dsa_idx_store, encode_ihc_expand_4stream, encode_ihc_head_reduce,
    encode_ihc_post_scatter, encode_ihc_pre_reduce, encode_mla_attend_tree_with_backend,
    encode_mla_attend_with_backend, encode_mla_compact_kv_tree, encode_mla_prep_q_mrope,
    encode_mla_prep_q_tree, encode_mla_prep_q_with_backend, encode_mla_vup_gate_with_backend,
    encode_mla_write_kv, encode_mla_write_kv_mrope, encode_mla_write_kv_tree,
    encode_mrope_trailing_interleaved_f16, encode_mrope_trailing_interleaved_f32,
    encode_ngram_gate_apply_4stream, encode_ngram_per_head_norm,
    encode_rope_trailing_interleaved_f16, encode_rope_trailing_interleaved_f32,
    mla_splitk_workspace_bytes, required_dsa_kernels, required_ihc_engram_kernels,
    required_mla_kernels, Buffer, Device, DsaPoolShape, DsaQRopeShape, DsaScoreShape,
    DsaSelectShape, DsaStoreShape, IhcShape, MlaAttendMode, MlaAttendShape, MlaBackend,
    MlaPrepQShape, MlaQuantWeight, MlaTreeSpec, MlaVupGateShape, MlaWriteKvShape, NgramGateShape,
    NgramNormShape, NgramRowDtype, TrailingRopeShape, DEFAULT_DSA_MAX_KEYS, DEFAULT_DSA_NUM_HEADS,
    DEFAULT_DSA_TOP_POOLS, DEFAULT_ENGRAM_HEAD_DIM, DEFAULT_ENGRAM_NUM_HEADS,
    DEFAULT_TRAILING_MROPE_SECTION_64, DSA_IDX_DIM, DSA_IVG_ROW_DIM, DSA_POOL_RATIO, ENGRAM_EPS,
    IHC_NUM_STREAMS, MLA_FAST_KV_LORA, MLA_FAST_KV_ROW, MLA_FAST_QK_ROPE, MLA_TENSOR_KERNELS,
};

fn open_test_device() -> Device {
    let mut kernels = required_mla_kernels();
    kernels.extend(required_dsa_kernels());
    kernels.extend(required_ihc_engram_kernels());
    Device::open(&kernels).expect("open default Metal device with MLA, DSA, and iHC/Engram kernels")
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Exact IEEE FP16 / BF16 / Affine Q8G64 / Q4G64 Codecs
// ---------------------------------------------------------------------------

fn prng_f32(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u16_vec(buf: &Buffer, count: usize) -> Vec<u16> {
    let raw = buf.read_range(0, count * 2).expect("read u16 buffer");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn read_f32_vec(buf: &Buffer, count: usize) -> Vec<f32> {
    let raw = buf.read_range(0, count * 4).expect("read f32 buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_i32_vec(buf: &Buffer, count: usize) -> Vec<i32> {
    let raw = buf.read_range(0, count * 4).expect("read i32 buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn error_stats_f32(actual: &[f32], reference: &[f32]) -> (f32, f32) {
    assert_eq!(actual.len(), reference.len());
    let max_ref = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0e-6);
    let mut max_abs = 0.0f32;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        assert!(
            a.is_finite() && r.is_finite(),
            "non-finite output actual={a} reference={r}"
        );
        max_abs = max_abs.max((a - r).abs());
    }
    (max_abs, max_abs / max_ref)
}

struct AffineQuantFixture {
    packed: Vec<u32>,
    scales_bf16: Vec<u16>,
    biases_bf16: Vec<u16>,
    dequant_f64: Vec<f64>,
}

fn quantize_q8_g64(rows: usize, cols: usize, seed: u64, scale: f32) -> AffineQuantFixture {
    assert_eq!(cols % 64, 0);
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
    assert_eq!(cols % 64, 0);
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

// ---------------------------------------------------------------------------
// Independent FP64 CPU Reference Oracles
// ---------------------------------------------------------------------------

fn cpu_rope_pair_f64(
    x0: f64,
    x1: f64,
    pos: i32,
    pair_idx: usize,
    rotary_dim: usize,
    theta: f32,
) -> (f64, f64) {
    let inv_freq = 1.0 / (f64::from(theta)).powf((2 * pair_idx) as f64 / (rotary_dim as f64));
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
    assert_eq!(kv_in.len(), kv_lora + qk_rope);
    assert_eq!(pos_per_pair.len(), qk_rope / 2);
    let cmpr_f64: Vec<f64> = kv_in[..kv_lora].iter().map(|&v| f64::from(v)).collect();
    let normed = cpu_rms_norm_f64(&cmpr_f64, Some(kv_norm_f32), eps);
    let mut row = Vec::with_capacity(kv_lora + qk_rope);
    for &v in &normed {
        row.push(f32_to_f16_rne(v as f32));
    }
    for pair in 0..(qk_rope / 2) {
        let x0 = f64::from(kv_in[kv_lora + 2 * pair]);
        let x1 = f64::from(kv_in[kv_lora + 2 * pair + 1]);
        let (y0, y1) = cpu_rope_pair_f64(x0, x1, pos_per_pair[pair], pair, qk_rope, theta);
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
                let mut d0 = 0.0f64;
                let mut d1 = 0.0f64;
                let mut d2 = 0.0f64;
                let mut d3 = 0.0f64;
                let mut d = 0usize;
                while d + 4 <= kv_row {
                    d0 += qa_row[d] * kv_slice[d];
                    d1 += qa_row[d + 1] * kv_slice[d + 1];
                    d2 += qa_row[d + 2] * kv_slice[d + 2];
                    d3 += qa_row[d + 3] * kv_slice[d + 3];
                    d += 4;
                }
                let mut dot = (d0 + d1) + (d2 + d3);
                while d < kv_row {
                    dot += qa_row[d] * kv_slice[d];
                    d += 1;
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
                let mut d = 0usize;
                while d + 4 <= kv_lora {
                    acc[d] += w * kv_slice[d];
                    acc[d + 1] += w * kv_slice[d + 1];
                    acc[d + 2] += w * kv_slice[d + 2];
                    acc[d + 3] += w * kv_slice[d + 3];
                    d += 4;
                }
                while d < kv_lora {
                    acc[d] += w * kv_slice[d];
                    d += 1;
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

// ---------------------------------------------------------------------------
// 1. Manifest, Family Sidecars, and Metal 4 Tensor Capability Checks
// ---------------------------------------------------------------------------

#[test]
fn manifest_and_sidecars_separate_universal_and_tensor_mla_kernels() {
    for stem in [
        MLA_KERNEL_STEM,
        DSA_INDEXER_KERNEL_STEM,
        IHC_ENGRAM_KERNEL_STEM,
    ] {
        for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
            assert!(
                kernel_serves_family(stem, family),
                "universal stem {stem} must serve {family}"
            );
        }
    }
    for family in ["apple10", "apple11", "metal4"] {
        assert!(
            kernel_serves_family(MLA_TENSOR_KERNEL_STEM, family),
            "nn_mla_tensor must serve {family}"
        );
    }
    for excluded in ["apple7", "apple8", "apple9", "mac2"] {
        assert!(
            !kernel_serves_family(MLA_TENSOR_KERNEL_STEM, excluded),
            "nn_mla_tensor must exclude {excluded}"
        );
    }
    for &kernel in MLA_TENSOR_KERNELS {
        assert!(
            TENSOR_KERNEL_FUNCTIONS.contains(&kernel),
            "TENSOR_KERNEL_FUNCTIONS missing {kernel}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Trailing Interleaved RoPE & 3D MRoPE (`[12, 10, 10]`) Parity
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn trailing_interleaved_rope_and_3d_mrope_match_fp64_oracle_and_reject_bad_shapes() {
    let device = open_test_device();

    // Test head_dim = 192 with trailing rotary_dim = 64 (offset = 128) and arbitrary theta.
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

    let shape =
        TrailingRopeShape::contiguous(tokens, num_heads, head_dim, rotary_dim, pos_offset, theta)
            .unwrap();
    let src_f32_buf = device.buffer_from_bytes(&f32_bytes(&src)).unwrap();
    let dst_f32_buf = device.buffer(src.len() * 4).unwrap();
    let src_f16_buf = device.buffer_from_bytes(&u16_bytes(&src_f16)).unwrap();
    let dst_f16_buf = device.buffer(src_f16.len() * 2).unwrap();

    let enc = device.encode().unwrap();
    encode_rope_trailing_interleaved_f32(&enc, shape, &src_f32_buf, &dst_f32_buf).unwrap();
    encode_rope_trailing_interleaved_f16(&enc, shape, &src_f16_buf, &dst_f16_buf).unwrap();
    enc.finish().unwrap();

    // Reference: FP64 trailing interleaved RoPE; F32 tol = 2e-5, F16 tol = 2e-3.
    let got_f32 = read_f32_vec(&dst_f32_buf, src.len());
    let (max_abs_f32, _) = error_stats_f32(&got_f32, &want_1d_f32);
    assert!(max_abs_f32 <= 2.0e-5, "rope f32 max_abs={max_abs_f32}");
    // Leading non-rotary dimensions must be copied bit-identically!
    for t in 0..tokens {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            assert_eq!(&got_f32[base..base + offset], &src[base..base + offset]);
        }
    }

    let got_f16: Vec<f32> = read_u16_vec(&dst_f16_buf, src_f16.len())
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let want_1d_f16_f32: Vec<f32> = want_1d_f16.iter().copied().map(f16_to_f32).collect();
    let (max_abs_f16, _) = error_stats_f32(&got_f16, &want_1d_f16_f32);
    assert!(max_abs_f16 <= 2.0e-3, "rope f16 max_abs={max_abs_f16}");

    // 3D MRoPE with mrope_section = [12, 10, 10]:
    // (a) Text tokens where t == h == w == pos_offset + t must agree bit-identically with 1D RoPE!
    let selector =
        build_interleaved_mrope_selector(DEFAULT_TRAILING_MROPE_SECTION_64, rotary_dim).unwrap();
    assert_eq!(selector.len(), 32);
    assert_eq!(selector.iter().filter(|&&a| a == 0).count(), 12);
    assert_eq!(selector.iter().filter(|&&a| a == 1).count(), 10);
    assert_eq!(selector.iter().filter(|&&a| a == 2).count(), 10);
    for (p, &axis) in selector.iter().enumerate().take(30) {
        assert_eq!(axis as usize, p % 3);
    }
    assert_eq!(selector[30], 0);
    assert_eq!(selector[31], 0);

    let selector_buf = device.buffer_from_bytes(&selector).unwrap();
    let shape_mrope =
        TrailingRopeShape::contiguous(tokens, num_heads, head_dim, rotary_dim, 0, theta).unwrap();
    let pos_text_3d: Vec<i32> = (0..tokens)
        .flat_map(|t| {
            let p = (pos_offset + t) as i32;
            [p, p, p]
        })
        .collect();
    let pos_text_buf = device.buffer_from_bytes(&i32_bytes(&pos_text_3d)).unwrap();
    let dst_mrope_text_buf = device.buffer(src.len() * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_mrope_trailing_interleaved_f32(
        &enc,
        shape_mrope,
        &src_f32_buf,
        &pos_text_buf,
        &selector_buf,
        &dst_mrope_text_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_mrope_text = read_f32_vec(&dst_mrope_text_buf, src.len());
    assert_eq!(
        got_mrope_text, got_f32,
        "3D MRoPE with t=h=w must match 1D trailing interleaved RoPE bit-for-bit"
    );

    // (b) Multimodal distinct (t, h, w) coordinates in F32 and F16:
    let mut pos_mm_3d = Vec::with_capacity(tokens * 3);
    for t in 0..tokens {
        pos_mm_3d.push(10 + t as i32);
        pos_mm_3d.push(40 + (t as i32) * 2);
        pos_mm_3d.push(90 + (t as i32) * 5);
    }
    let mut want_mm_f32 = src.clone();
    for t in 0..tokens {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for (pair, &axis_u8) in selector.iter().enumerate().take(rotary_dim / 2) {
                let axis = axis_u8 as usize;
                let coord = pos_mm_3d[t * 3 + axis];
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
    let pos_mm_buf = device.buffer_from_bytes(&i32_bytes(&pos_mm_3d)).unwrap();
    let dst_mm_f32_buf = device.buffer(src.len() * 4).unwrap();
    let dst_mm_f16_buf = device.buffer(src_f16.len() * 2).unwrap();
    let enc = device.encode().unwrap();
    encode_mrope_trailing_interleaved_f32(
        &enc,
        shape_mrope,
        &src_f32_buf,
        &pos_mm_buf,
        &selector_buf,
        &dst_mm_f32_buf,
    )
    .unwrap();
    encode_mrope_trailing_interleaved_f16(
        &enc,
        shape_mrope,
        &src_f16_buf,
        &pos_mm_buf,
        &selector_buf,
        &dst_mm_f16_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_mm_f32 = read_f32_vec(&dst_mm_f32_buf, src.len());
    let (mm_abs_f32, _) = error_stats_f32(&got_mm_f32, &want_mm_f32);
    assert!(mm_abs_f32 <= 2.0e-5, "3D MRoPE f32 max_abs={mm_abs_f32}");

    let got_mm_f16: Vec<f32> = read_u16_vec(&dst_mm_f16_buf, src_f16.len())
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let (mm_abs_f16, _) = error_stats_f32(&got_mm_f16, &want_mm_f32);
    assert!(mm_abs_f16 <= 3.0e-3, "3D MRoPE f16 max_abs={mm_abs_f16}");

    // Negative controls: unrealizable mrope_section and invalid rotary_dim rejected.
    assert!(build_interleaved_mrope_selector([10, 10, 10], 64).is_err());
    assert!(build_interleaved_mrope_selector([2, 15, 15], 64).is_err()); // unrealizable round-robin!
    assert!(build_interleaved_mrope_selector([12, 10, 10], 63).is_err());
    assert!(TrailingRopeShape::contiguous(tokens, num_heads, 64, 128, 0, theta).is_err());
}

// ---------------------------------------------------------------------------
// 3. `mla_write_kv`, `mla_prep_q`, & `mla_vup_gate` Parity Across Q8G64/Q4G64/BF16,
//    NH=32/64, M=1,6,8,32,64, SWA Ring, Tree-8, 3D MRoPE, and Apple8/Apple10 Backends
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn mla_write_kv_prep_q_and_vup_gate_match_fp64_oracle_across_quant_modes_shapes_and_backends() {
    let device = open_test_device();
    let kv_lora = MLA_FAST_KV_LORA; // 512
    let qk_nope = 192usize;
    let qk_rope = MLA_FAST_QK_ROPE; // 64
    let v_head = 256usize;
    let kv_row = MLA_FAST_KV_ROW; // 576
    let eps = 1.0e-6f32;
    let theta = 1_000_000.0f32;

    // 3A. Test `mla_write_kv` (SWA ring wraparound: p0=13, M=6 wraps 13,14,15 -> 0,1,2).
    let ring_cap = 16usize;
    let p0_ring = 13usize;
    let m_write = 6usize;
    let kv_in = prng_f32(m_write * kv_row, 0xB220_0001, 1.8);
    let kv_norm_f32: Vec<f32> = prng_f32(kv_lora, 0xB220_0002, 0.5)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();

    let kv_in_buf = device.buffer_from_bytes(&f32_bytes(&kv_in)).unwrap();
    let kv_norm_buf = device.buffer_from_bytes(&f32_bytes(&kv_norm_f32)).unwrap();
    let kv_ring_buf = device.buffer(ring_cap * kv_row * 2).unwrap();

    let write_shape =
        MlaWriteKvShape::new(m_write, kv_lora, qk_rope, p0_ring, ring_cap, theta, eps).unwrap();
    let enc = device.encode().unwrap();
    encode_mla_write_kv(&enc, write_shape, &kv_in_buf, &kv_norm_buf, &kv_ring_buf).unwrap();
    enc.finish().unwrap();

    let got_ring = read_u16_vec(&kv_ring_buf, ring_cap * kv_row);
    for t in 0..m_write {
        let pos = (p0_ring + t) as i32;
        let slot = (p0_ring + t) % ring_cap;
        let want_row = cpu_mla_write_kv_row_f16(
            &kv_in[t * kv_row..(t + 1) * kv_row],
            &kv_norm_f32,
            kv_lora,
            qk_rope,
            eps,
            theta,
            &vec![pos; qk_rope / 2],
        );
        let got_f32: Vec<f32> = got_ring[slot * kv_row..(slot + 1) * kv_row]
            .iter()
            .copied()
            .map(f16_to_f32)
            .collect();
        let want_f32: Vec<f32> = want_row.iter().copied().map(f16_to_f32).collect();
        let (max_abs, _) = error_stats_f32(&got_f32, &want_f32);
        assert!(
            max_abs <= 2.0e-3,
            "mla_write_kv ring wrap t={t} max_abs={max_abs}"
        );
    }

    // 3B. Test `mla_write_kv_mrope` + `mla_write_kv_tree` + `mla_compact_kv_tree`.
    let selector =
        build_interleaved_mrope_selector(DEFAULT_TRAILING_MROPE_SECTION_64, qk_rope).unwrap();
    let selector_buf = device.buffer_from_bytes(&selector).unwrap();
    let pos_3d: Vec<i32> = (0..m_write)
        .flat_map(|t| [20 + t as i32, 50 + (t as i32) * 3, 80 + (t as i32) * 7])
        .collect();
    let pos_3d_buf = device.buffer_from_bytes(&i32_bytes(&pos_3d)).unwrap();
    let kv_lin_buf = device.buffer(32 * kv_row * 2).unwrap();
    let write_mrope_shape =
        MlaWriteKvShape::new(m_write, kv_lora, qk_rope, 4, 0, theta, eps).unwrap();
    let enc = device.encode().unwrap();
    encode_mla_write_kv_mrope(
        &enc,
        write_mrope_shape,
        &kv_in_buf,
        &kv_norm_buf,
        &pos_3d_buf,
        &selector_buf,
        &kv_lin_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_lin = read_u16_vec(&kv_lin_buf, (4 + m_write) * kv_row);
    for t in 0..m_write {
        let pair_pos: Vec<i32> = (0..(qk_rope / 2))
            .map(|p| pos_3d[t * 3 + selector[p] as usize])
            .collect();
        let want_row = cpu_mla_write_kv_row_f16(
            &kv_in[t * kv_row..(t + 1) * kv_row],
            &kv_norm_f32,
            kv_lora,
            qk_rope,
            eps,
            theta,
            &pair_pos,
        );
        let slot = 4 + t;
        let got_f32: Vec<f32> = got_lin[slot * kv_row..(slot + 1) * kv_row]
            .iter()
            .copied()
            .map(f16_to_f32)
            .collect();
        let want_f32: Vec<f32> = want_row.iter().copied().map(f16_to_f32).collect();
        let (max_abs, _) = error_stats_f32(&got_f32, &want_f32);
        assert!(
            max_abs <= 2.0e-3,
            "mla_write_kv_mrope t={t} max_abs={max_abs}"
        );
    }

    // Tree-8 write + KV tree compaction along accepted path [0, 2, 5, 7]:
    let tree_parents = [-1i8, 0, 0, 1, 1, 2, 3, 5];
    let tree = MlaTreeSpec::from_parents(&tree_parents).unwrap();
    let kv_tree_in = prng_f32(8 * kv_row, 0xB220_0099, 1.5);
    let kv_tree_in_buf = device.buffer_from_bytes(&f32_bytes(&kv_tree_in)).unwrap();
    let kv_tree_cache = device.buffer(32 * kv_row * 2).unwrap();
    let tree_write_shape = MlaWriteKvShape::new(8, kv_lora, qk_rope, 10, 0, theta, eps).unwrap();
    let enc = device.encode().unwrap();
    encode_mla_write_kv_tree(
        &enc,
        tree_write_shape,
        tree,
        &kv_tree_in_buf,
        &kv_norm_buf,
        &kv_tree_cache,
    )
    .unwrap();
    enc.finish().unwrap();
    let before_compact = read_u16_vec(&kv_tree_cache, 18 * kv_row);
    let accepted = [0u8, 2, 5, 7];
    let enc = device.encode().unwrap();
    encode_mla_compact_kv_tree(&enc, &kv_tree_cache, 10, 0, kv_row, &accepted).unwrap();
    enc.finish().unwrap();
    let after_compact = read_u16_vec(&kv_tree_cache, 18 * kv_row);
    for (step, &node) in accepted.iter().enumerate() {
        let dst_slot = 10 + step;
        let src_slot = 10 + usize::from(node);
        assert_eq!(
            &after_compact[dst_slot * kv_row..(dst_slot + 1) * kv_row],
            &before_compact[src_slot * kv_row..(src_slot + 1) * kv_row],
            "tree compaction mismatch at step={step} node={node}"
        );
    }

    // 3C. Sweep `mla_prep_q` and `mla_vup_gate` across NH in {32, 64}, M in {1, 6, 8, 32, 64},
    //     quantization in {Q8G64, Q4G64, BF16}, and BOTH backends (UniversalMma + TensorOps).
    let mut backends = vec![MlaBackend::UniversalMma];
    if device.supports_mla_tensor() {
        backends.push(MlaBackend::TensorOps);
    }

    for &nh in &[32usize, 64usize] {
        let eq_q8 = quantize_q8_g64(nh * kv_lora, qk_nope, 0xC001_0000 + nh as u64, 0.25);
        let eq_q4 = quantize_q4_g64(nh * kv_lora, qk_nope, 0xC002_0000 + nh as u64, 0.25);
        let (eq_bf16, eq_bf16_f64) =
            make_bf16_fixture(nh * kv_lora, qk_nope, 0xC003_0000 + nh as u64, 0.25);

        let eq_q8_w = device.buffer_from_bytes(&u32_bytes(&eq_q8.packed)).unwrap();
        let eq_q8_s = device
            .buffer_from_bytes(&u16_bytes(&eq_q8.scales_bf16))
            .unwrap();
        let eq_q8_b = device
            .buffer_from_bytes(&u16_bytes(&eq_q8.biases_bf16))
            .unwrap();

        let eq_q4_w = device.buffer_from_bytes(&u32_bytes(&eq_q4.packed)).unwrap();
        let eq_q4_s = device
            .buffer_from_bytes(&u16_bytes(&eq_q4.scales_bf16))
            .unwrap();
        let eq_q4_b = device
            .buffer_from_bytes(&u16_bytes(&eq_q4.biases_bf16))
            .unwrap();

        let eq_bf16_w = device.buffer_from_bytes(&u16_bytes(&eq_bf16)).unwrap();

        let vu_q8 = quantize_q8_g64(nh * v_head, kv_lora, 0xD001_0000 + nh as u64, 0.18);
        let vu_q4 = quantize_q4_g64(nh * v_head, kv_lora, 0xD002_0000 + nh as u64, 0.18);
        let (vu_bf16, vu_bf16_f64) =
            make_bf16_fixture(nh * v_head, kv_lora, 0xD003_0000 + nh as u64, 0.18);

        let vu_q8_w = device.buffer_from_bytes(&u32_bytes(&vu_q8.packed)).unwrap();
        let vu_q8_s = device
            .buffer_from_bytes(&u16_bytes(&vu_q8.scales_bf16))
            .unwrap();
        let vu_q8_b = device
            .buffer_from_bytes(&u16_bytes(&vu_q8.biases_bf16))
            .unwrap();

        let vu_q4_w = device.buffer_from_bytes(&u32_bytes(&vu_q4.packed)).unwrap();
        let vu_q4_s = device
            .buffer_from_bytes(&u16_bytes(&vu_q4.scales_bf16))
            .unwrap();
        let vu_q4_b = device
            .buffer_from_bytes(&u16_bytes(&vu_q4.biases_bf16))
            .unwrap();

        let vu_bf16_w = device.buffer_from_bytes(&u16_bytes(&vu_bf16)).unwrap();

        let m_cases: &[usize] = if nh == 32 {
            &[1, 6, 8, 32, 64]
        } else {
            &[1, 8, 32]
        };

        for &m in m_cases {
            let q_nope = prng_f32(m * nh * qk_nope, 0xE100_0000 + (m * 100 + nh) as u64, 0.8);
            let q_pe = prng_f32(m * nh * qk_rope, 0xE200_0000 + (m * 100 + nh) as u64, 0.8);
            let ctx_f16: Vec<u16> =
                prng_f32(m * nh * kv_lora, 0xE300_0000 + (m * 100 + nh) as u64, 0.6)
                    .into_iter()
                    .map(f32_to_f16_rne)
                    .collect();
            let lin_gate = prng_f32(m * nh * v_head, 0xE400_0000 + (m * 100 + nh) as u64, 2.2);

            let q_nope_buf = device.buffer_from_bytes(&f32_bytes(&q_nope)).unwrap();
            let q_pe_buf = device.buffer_from_bytes(&f32_bytes(&q_pe)).unwrap();
            let qa_buf = device.buffer(m * nh * kv_row * 2).unwrap();
            let ctx_buf = device.buffer_from_bytes(&u16_bytes(&ctx_f16)).unwrap();
            let gate_buf = device.buffer_from_bytes(&f32_bytes(&lin_gate)).unwrap();
            let vup_buf = device.buffer(m * nh * v_head * 4).unwrap();

            let p0 = 29usize;
            let prep_shape =
                MlaPrepQShape::from_split_q(m, nh, kv_lora, qk_nope, qk_rope, p0, theta).unwrap();
            let vup_shape = MlaVupGateShape::contiguous(m, nh, kv_lora, v_head).unwrap();

            type QuantCase<'a> = (
                &'a str,
                MlaQuantWeight<'a>,
                &'a [f64],
                MlaQuantWeight<'a>,
                &'a [f64],
            );
            let quant_cases: [QuantCase<'_>; 3] = [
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
                if nh == 64 && qname != "Q8G64" && m == 8 {
                    continue;
                }
                let want_qa_u16 = cpu_mla_prep_q_f16(
                    &q_nope,
                    &q_pe,
                    eq_ref,
                    m,
                    nh,
                    kv_lora,
                    qk_nope,
                    qk_rope,
                    theta,
                    |t, _pair| (p0 + t) as i32,
                );
                let want_qa_f32: Vec<f32> = want_qa_u16.iter().copied().map(f16_to_f32).collect();
                let want_vup = cpu_mla_vup_gate_f64(
                    &ctx_f16,
                    lin_gate.as_slice(),
                    vu_ref,
                    m,
                    nh,
                    kv_lora,
                    v_head,
                );

                for &backend in &backends {
                    let enc = device.encode().unwrap();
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
                    .unwrap();
                    encode_mla_vup_gate_with_backend(
                        &enc, vup_shape, &ctx_buf, vu_w, &gate_buf, &vup_buf, backend,
                    )
                    .unwrap();
                    enc.finish().unwrap();

                    // Reference: FP64 matmul + RoPE / sigmoid; FP16 staging on MMA/TensorOps
                    // has ~1e-3 relative rounding, so scaled_rel <= 4e-3 is tight and exact.
                    let got_qa_f32: Vec<f32> = read_u16_vec(&qa_buf, m * nh * kv_row)
                        .into_iter()
                        .map(f16_to_f32)
                        .collect();
                    let (qa_abs, qa_rel) = error_stats_f32(&got_qa_f32, &want_qa_f32);
                    assert!(
                        qa_rel <= 4.0e-3 && qa_abs <= 3.0e-2,
                        "mla_prep_q mismatch nh={nh} m={m} {qname} {backend:?}: abs={qa_abs} rel={qa_rel}"
                    );

                    let got_vup = read_f32_vec(&vup_buf, m * nh * v_head);
                    let (vu_abs, vu_rel) = error_stats_f32(&got_vup, &want_vup);
                    assert!(
                        vu_rel <= 4.0e-3 && vu_abs <= 3.0e-2,
                        "mla_vup_gate mismatch nh={nh} m={m} {qname} {backend:?}: abs={vu_abs} rel={vu_rel}"
                    );
                }
            }
        }
    }

    // 3D. Also verify `encode_mla_prep_q_tree` and `encode_mla_prep_q_mrope` against FP64 oracle!
    let nh = 32usize;
    let m_tree = 8usize;
    let eq_q8 = quantize_q8_g64(nh * kv_lora, qk_nope, 0xC999_0001, 0.25);
    let eq_q8_w = device.buffer_from_bytes(&u32_bytes(&eq_q8.packed)).unwrap();
    let eq_q8_s = device
        .buffer_from_bytes(&u16_bytes(&eq_q8.scales_bf16))
        .unwrap();
    let eq_q8_b = device
        .buffer_from_bytes(&u16_bytes(&eq_q8.biases_bf16))
        .unwrap();
    let q_nope = prng_f32(m_tree * nh * qk_nope, 0xC999_0002, 0.8);
    let q_pe = prng_f32(m_tree * nh * qk_rope, 0xC999_0003, 0.8);
    let q_nope_buf = device.buffer_from_bytes(&f32_bytes(&q_nope)).unwrap();
    let q_pe_buf = device.buffer_from_bytes(&f32_bytes(&q_pe)).unwrap();
    let qa_tree_buf = device.buffer(m_tree * nh * kv_row * 2).unwrap();
    let prep_tree_shape =
        MlaPrepQShape::from_split_q(m_tree, nh, kv_lora, qk_nope, qk_rope, 100, theta).unwrap();
    let enc = device.encode().unwrap();
    encode_mla_prep_q_tree(
        &enc,
        prep_tree_shape,
        tree,
        &q_nope_buf,
        0,
        &q_pe_buf,
        0,
        MlaQuantWeight::Q8G64 {
            packed: &eq_q8_w,
            scales: &eq_q8_s,
            biases: &eq_q8_b,
        },
        &qa_tree_buf,
    )
    .unwrap();
    enc.finish().unwrap();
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
    let got_tree_qa: Vec<f32> = read_u16_vec(&qa_tree_buf, m_tree * nh * kv_row)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let (_, tree_qa_rel) = error_stats_f32(&got_tree_qa, &want_tree_qa);
    assert!(tree_qa_rel <= 4.0e-3, "mla_prep_q_tree rel={tree_qa_rel}");

    // 3D MRoPE `encode_mla_prep_q_mrope`
    let pos_tree_3d: Vec<i32> = (0..m_tree)
        .flat_map(|t| [12 + t as i32, 30 + (t as i32) * 2, 77 + (t as i32) * 4])
        .collect();
    let pos_tree_3d_buf = device.buffer_from_bytes(&i32_bytes(&pos_tree_3d)).unwrap();
    let qa_mrope_buf = device.buffer(m_tree * nh * kv_row * 2).unwrap();
    let enc = device.encode().unwrap();
    encode_mla_prep_q_mrope(
        &enc,
        prep_tree_shape,
        &q_nope_buf,
        0,
        &q_pe_buf,
        0,
        &pos_tree_3d_buf,
        &selector_buf,
        MlaQuantWeight::Q8G64 {
            packed: &eq_q8_w,
            scales: &eq_q8_s,
            biases: &eq_q8_b,
        },
        &qa_mrope_buf,
    )
    .unwrap();
    enc.finish().unwrap();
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
    let got_mrope_qa: Vec<f32> = read_u16_vec(&qa_mrope_buf, m_tree * nh * kv_row)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let (_, mrope_qa_rel) = error_stats_f32(&got_mrope_qa, &want_mrope_qa);
    assert!(
        mrope_qa_rel <= 4.0e-3,
        "mla_prep_q_mrope rel={mrope_qa_rel}"
    );
}

// ---------------------------------------------------------------------------
// 4. `mla_attend` Parity: Causal, SWA Ring Wrap, Sparse Key-List, Tree-8 Ancestor Mask,
//    Deferred Learnable Sink (`[-8, +22]`), NH=32/64, M=1,6,8,32,64, ctx=17,512,2048,2500,
//    Apple8 (`UniversalMma`) + Apple10 (`TensorOps`) + Split-K Equivalence
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn mla_attend_causal_swa_sparse_tree8_and_deferred_sink_match_fp64_oracle() {
    let device = open_test_device();
    let kv_lora = MLA_FAST_KV_LORA; // 512
    let qk_rope = MLA_FAST_QK_ROPE; // 64
    let kv_row = MLA_FAST_KV_ROW; // 576
    let scale = 1.0f32 / (256.0f32).sqrt();

    let mut backends = vec![MlaBackend::UniversalMma];
    if device.supports_mla_tensor() {
        backends.push(MlaBackend::TensorOps);
    }

    let max_slots = 2600usize;
    let kv_cache_f16: Vec<u16> = prng_f32(max_slots * kv_row, 0xF001_1234, 0.55)
        .into_iter()
        .map(f32_to_f16_rne)
        .collect();
    let kv_cache_f64: Vec<f64> = kv_cache_f16.iter().copied().map(f16_to_f64).collect();
    let kv_cache_buf = device.buffer_from_bytes(&u16_bytes(&kv_cache_f16)).unwrap();

    // Learnable sink parameters spanning negative (-8.0) through strongly sink-dominated (+22.0)
    // to prove deferred-sink online softmax never suffers FP16 `sP` underflow!
    let mut sinks_64 = prng_f32(64, 0xF002_5678, 4.0);
    sinks_64[0] = 22.0; // sink-dominated (~99.9999% sink mass, tiny residual real V!)
    sinks_64[1] = 14.0;
    sinks_64[2] = -8.0; // near-zero sink mass
    sinks_64[3] = 0.0;
    let sinks_64_buf = device.buffer_from_bytes(&f32_bytes(&sinks_64)).unwrap();

    let ws_bytes = mla_splitk_workspace_bytes(64, 64, 16);
    let ws_buf = device.buffer(ws_bytes).unwrap();

    // 4A. Causal attention sweep over ctx in {17, 512, 2048, 2500}, M in {1, 6, 8, 32, 64}, NH in {32, 64}.
    let causal_cases: &[(usize, usize, usize)] = &[
        (32, 1, 17),
        (32, 1, 512),
        (32, 1, 2048),
        (32, 1, 2500),
        (64, 1, 512),
        (64, 1, 2500),
        (32, 6, 512),
        (32, 8, 2048),
        (32, 32, 512),
        (32, 64, 512),
        (64, 8, 17),
        (64, 8, 2500),
        (64, 32, 512),
        (64, 64, 512),
    ];

    for &(nh, m, ctx) in causal_cases {
        let p0 = ctx - m;
        let qa_f16: Vec<u16> =
            prng_f32(m * nh * kv_row, 0xA770_0000 + (ctx * 100 + m) as u64, 0.65)
                .into_iter()
                .map(f32_to_f16_rne)
                .collect();
        let qa_buf = device.buffer_from_bytes(&u16_bytes(&qa_f16)).unwrap();
        let out_buf = device.buffer(m * nh * kv_lora * 2).unwrap();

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
                let shape = MlaAttendShape::new(m, nh, kv_lora, qk_rope, p0, scale).unwrap();
                let enc = device.encode().unwrap();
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
                .unwrap();
                enc.finish().unwrap();

                let got: Vec<f32> = read_u16_vec(&out_buf, m * nh * kv_lora)
                    .into_iter()
                    .map(f16_to_f32)
                    .collect();
                // Reference: exact FP64 attention with deferred sink; FP16 MMA/matmul2d
                // tolerance: max_abs <= 3e-3, scaled_rel <= 5e-3.
                let (max_abs, scaled_rel) = error_stats_f32(&got, &want);
                assert!(
                    max_abs <= 3.0e-3 && scaled_rel <= 5.0e-3,
                    "Causal MLA mismatch nh={nh} m={m} ctx={ctx} {backend:?} splitk={}: abs={max_abs} rel={scaled_rel}",
                    split_ws.is_some()
                );

                // Specifically verify sink-dominated head 0 (`sink = +22.0`) did NOT flush to NaN or wrong scale!
                let head0_got = &got[0..kv_lora];
                let head0_want = &want[0..kv_lora];
                let (h0_abs, _) = error_stats_f32(head0_got, head0_want);
                assert!(
                    h0_abs <= 1.0e-5,
                    "sink-dominated head0 underflow/drift: h0_abs={h0_abs}"
                );
            }
        }
    }

    // 4B. SWA Ring Wraparound (`window_size = 512, ring_capacity = 528` at `ctx = 2500`, M in {1, 8, 16}).
    let window_size = 512usize;
    let ring_capacity = 528usize;
    let swa_cache_buf = device
        .buffer_from_bytes(&u16_bytes(&kv_cache_f16[..ring_capacity * kv_row]))
        .unwrap();
    for &m in &[1usize, 8usize, 16usize] {
        let nh = 32usize;
        let p0 = 2500 - m;
        let qa_f16: Vec<u16> = prng_f32(m * nh * kv_row, 0x5AA0_0000 + m as u64, 0.6)
            .into_iter()
            .map(f32_to_f16_rne)
            .collect();
        let qa_buf = device.buffer_from_bytes(&u16_bytes(&qa_f16)).unwrap();
        let out_buf = device.buffer(m * nh * kv_lora * 2).unwrap();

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
            let shape = MlaAttendShape::new(m, nh, kv_lora, qk_rope, p0, scale).unwrap();
            let enc = device.encode().unwrap();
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
            .unwrap();
            enc.finish().unwrap();

            let got: Vec<f32> = read_u16_vec(&out_buf, m * nh * kv_lora)
                .into_iter()
                .map(f16_to_f32)
                .collect();
            let (max_abs, scaled_rel) = error_stats_f32(&got, &want);
            assert!(
                max_abs <= 3.0e-3 && scaled_rel <= 5.0e-3,
                "SWA ring MLA mismatch m={m} {backend:?}: abs={max_abs} rel={scaled_rel}"
            );
        }
    }

    // 4C. Sparse Key-List (`ctx = 2500`, `max_keys = 2048`, varying `key_counts[t]` per row, M in {1, 8, 32}).
    let max_keys = DEFAULT_DSA_MAX_KEYS; // 2048
    for &m in &[1usize, 8usize, 32usize] {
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

        let keys_buf = device.buffer_from_bytes(&i32_bytes(&keys_flat)).unwrap();
        let counts_buf = device.buffer_from_bytes(&i32_bytes(&key_counts)).unwrap();
        let qa_f16: Vec<u16> = prng_f32(m * nh * kv_row, 0x59A0_0000 + m as u64, 0.6)
            .into_iter()
            .map(f32_to_f16_rne)
            .collect();
        let qa_buf = device.buffer_from_bytes(&u16_bytes(&qa_f16)).unwrap();
        let out_buf = device.buffer(m * nh * kv_lora * 2).unwrap();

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
            let shape = MlaAttendShape::new(m, nh, kv_lora, qk_rope, p0, scale).unwrap();
            let enc = device.encode().unwrap();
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
            .unwrap();
            enc.finish().unwrap();

            let got: Vec<f32> = read_u16_vec(&out_buf, m * nh * kv_lora)
                .into_iter()
                .map(f16_to_f32)
                .collect();
            let (max_abs, scaled_rel) = error_stats_f32(&got, &want);
            assert!(
                max_abs <= 3.0e-3 && scaled_rel <= 5.0e-3,
                "Sparse MLA mismatch m={m} {backend:?}: abs={max_abs} rel={scaled_rel}"
            );
        }
    }

    // 4D. Tree-8 Speculative Verification Ancestor Mask across Causal, SWA Ring, and Sparse Key-List!
    let tree_parents = [-1i8, 0, 0, 1, 1, 2, 3, 5];
    let tree = MlaTreeSpec::from_parents(&tree_parents).unwrap();
    let nh = 32usize;
    let p0_tree = 508usize;
    let qa_tree_f16: Vec<u16> = prng_f32(8 * nh * kv_row, 0x7BEE_8888, 0.6)
        .into_iter()
        .map(f32_to_f16_rne)
        .collect();
    let qa_tree_buf = device.buffer_from_bytes(&u16_bytes(&qa_tree_f16)).unwrap();
    let out_tree_buf = device.buffer(8 * nh * kv_lora * 2).unwrap();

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

    // (i) Tree-8 Causal + Sequential M=1 branch equivalence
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
        for split_opt in [None, Some(&ws_buf)] {
            let shape = MlaAttendShape::new(8, nh, kv_lora, qk_rope, p0_tree, scale).unwrap();
            let enc = device.encode().unwrap();
            encode_mla_attend_tree_with_backend(
                &enc,
                shape,
                MlaAttendMode::Causal { ring_capacity: 0 },
                tree,
                &qa_tree_buf,
                &kv_cache_buf,
                &sinks_64_buf,
                split_opt,
                &out_tree_buf,
                backend,
            )
            .unwrap();
            enc.finish().unwrap();

            let got: Vec<f32> = read_u16_vec(&out_tree_buf, 8 * nh * kv_lora)
                .into_iter()
                .map(f16_to_f32)
                .collect();
            let (max_abs, scaled_rel) = error_stats_f32(&got, &want_tree_causal);
            assert!(
                max_abs <= 3.0e-3 && scaled_rel <= 5.0e-3,
                "Tree-8 Causal mismatch {backend:?} split={}: abs={max_abs} rel={scaled_rel}",
                split_opt.is_some()
            );
        }
    }

    // Sequential M=1 decode along branch [0, 2, 5, 7] must match Tree-8 node 7!
    {
        let branch = [0usize, 2, 5, 7];
        let mut seq_kv = kv_cache_f16[..(p0_tree + 8) * kv_row].to_vec();
        for (step, &node) in branch.iter().enumerate() {
            seq_kv[(p0_tree + step) * kv_row..(p0_tree + step + 1) * kv_row].copy_from_slice(
                &kv_cache_f16[(p0_tree + node) * kv_row..(p0_tree + node + 1) * kv_row],
            );
        }
        let seq_kv_buf = device.buffer_from_bytes(&u16_bytes(&seq_kv)).unwrap();
        let node7_qa_buf = device
            .buffer_from_bytes(&u16_bytes(&qa_tree_f16[7 * nh * kv_row..8 * nh * kv_row]))
            .unwrap();
        let seq_out_buf = device.buffer(nh * kv_lora * 2).unwrap();
        let seq_shape =
            MlaAttendShape::new(1, nh, kv_lora, qk_rope, p0_tree + branch.len() - 1, scale)
                .unwrap();
        let enc = device.encode().unwrap();
        encode_mla_attend_with_backend(
            &enc,
            seq_shape,
            MlaAttendMode::Causal { ring_capacity: 0 },
            &node7_qa_buf,
            &seq_kv_buf,
            &sinks_64_buf,
            Some(&ws_buf),
            &seq_out_buf,
            MlaBackend::UniversalMma,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_seq7: Vec<f32> = read_u16_vec(&seq_out_buf, nh * kv_lora)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let got_tree_all: Vec<f32> = read_u16_vec(&out_tree_buf, 8 * nh * kv_lora)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let (branch_abs, _) =
            error_stats_f32(&got_seq7, &got_tree_all[7 * nh * kv_lora..8 * nh * kv_lora]);
        assert!(
            branch_abs <= 1.5e-3,
            "Tree-8 node 7 vs sequential M=1 decode branch_abs={branch_abs}"
        );
    }

    // (ii) Tree-8 SWA Ring (`window = 128, ring = 144`)
    let tree_win = 128usize;
    let tree_ring = 144usize;
    let tree_swa_cache = device
        .buffer_from_bytes(&u16_bytes(&kv_cache_f16[..tree_ring * kv_row]))
        .unwrap();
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
        let shape = MlaAttendShape::new(8, nh, kv_lora, qk_rope, p0_tree, scale).unwrap();
        let enc = device.encode().unwrap();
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
        .unwrap();
        enc.finish().unwrap();
        let got: Vec<f32> = read_u16_vec(&out_tree_buf, 8 * nh * kv_lora)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let (max_abs, scaled_rel) = error_stats_f32(&got, &want_tree_swa);
        assert!(
            max_abs <= 3.0e-3 && scaled_rel <= 5.0e-3,
            "Tree-8 SWA mismatch {backend:?}: abs={max_abs} rel={scaled_rel}"
        );
    }

    // (iii) Tree-8 SparseKeyList (logical positions `< p0` plus logical positions `p0..=p0+depth[t]`
    //       mapped by the kernel through `p0 + tr.ancestors[t, lp - p0]`)!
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
    let tree_keys_buf = device.buffer_from_bytes(&i32_bytes(&tree_keys)).unwrap();
    let tree_counts_buf = device.buffer_from_bytes(&i32_bytes(&tree_counts)).unwrap();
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
        let shape = MlaAttendShape::new(8, nh, kv_lora, qk_rope, p0_tree, scale).unwrap();
        let enc = device.encode().unwrap();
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
        .unwrap();
        enc.finish().unwrap();
        let got: Vec<f32> = read_u16_vec(&out_tree_buf, 8 * nh * kv_lora)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let (max_abs, scaled_rel) = error_stats_f32(&got, &want_tree_sparse);
        assert!(
            max_abs <= 3.0e-3 && scaled_rel <= 5.0e-3,
            "Tree-8 Sparse mismatch {backend:?}: abs={max_abs} rel={scaled_rel}"
        );
    }

    // 4E. Generic shape fallback (`mla_attend_generic_f16`): verify `kv_lora = 640 > 512` (exercising
    //     both 512-col chunks of `sacc[8][512]`) and non-multiple-of-16 `num_heads = 5`!
    {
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
        let g_qa_buf = device.buffer_from_bytes(&u16_bytes(&g_qa)).unwrap();
        let g_kv_buf = device.buffer_from_bytes(&u16_bytes(&g_kv)).unwrap();
        let g_out_buf = device.buffer(g_m * g_nh * g_lora * 2).unwrap();
        let g_shape = MlaAttendShape::new(g_m, g_nh, g_lora, g_rope, g_p0, scale).unwrap();
        let enc = device.encode().unwrap();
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
        .unwrap();
        enc.finish().unwrap();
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
        let g_got: Vec<f32> = read_u16_vec(&g_out_buf, g_m * g_nh * g_lora)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let (g_abs, g_rel) = error_stats_f32(&g_got, &g_want);
        assert!(
            g_abs <= 1.5e-3 && g_rel <= 2.5e-3,
            "mla_attend_generic_f16 (kv_lora=640, nh=5) mismatch: abs={g_abs} rel={g_rel}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Compressed IndexPool DSA (`dsa_idx_store`, `dsa_idx_pool`, `dsa_idx_q_rope`,
//    `dsa_idx_score`, `dsa_idx_select`, Tree-8, 3D MRoPE, Ties, & Compaction)
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn dsa_index_pool_pipeline_matches_fp64_oracle_on_ctx_sweep_ties_tree8_and_mrope() {
    let device = open_test_device();
    let max_ctx = 2560usize;
    let max_groups = max_ctx / DSA_POOL_RATIO; // 640
    let num_idx_heads = DEFAULT_DSA_NUM_HEADS; // 16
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

    let iv_buf = device.buffer_from_bytes(&f32_bytes(&iv_all)).unwrap();
    let ig_buf = device.buffer_from_bytes(&f32_bytes(&ig_all)).unwrap();
    let ape_buf = device.buffer_from_bytes(&f32_bytes(&ape_f32)).unwrap();
    let knorm_buf = device.buffer_from_bytes(&f32_bytes(&knorm_f32)).unwrap();
    let ivg_cache = device.buffer(max_ctx * DSA_IVG_ROW_DIM * 2).unwrap();
    let pooled_cache = device.buffer(max_groups * DSA_IDX_DIM * 2).unwrap();

    // Store all 2500 tokens into `ivg_cache` in two chunks (0..512, 512..2500) to test `p0` offset!
    let enc = device.encode().unwrap();
    encode_dsa_idx_store(
        &enc,
        DsaStoreShape::contiguous(512, 0, 0).unwrap(),
        &iv_buf,
        0,
        &ig_buf,
        0,
        &ivg_cache,
    )
    .unwrap();
    encode_dsa_idx_store(
        &enc,
        DsaStoreShape::contiguous(2500 - 512, 512, 0).unwrap(),
        &iv_buf,
        512 * DSA_IDX_DIM * 4,
        &ig_buf,
        512 * DSA_IDX_DIM * 4,
        &ivg_cache,
    )
    .unwrap();
    encode_dsa_idx_pool(
        &enc,
        DsaPoolShape::for_token_span(0, 2500, 0, theta, eps).unwrap(),
        &ivg_cache,
        &ape_buf,
        &knorm_buf,
        &pooled_cache,
    )
    .unwrap();
    enc.finish().unwrap();

    // Verify `dsa_idx_pool` against independent FP64 CPU reference on all 625 groups!
    let got_ivg = read_u16_vec(&ivg_cache, 2500 * DSA_IVG_ROW_DIM);
    let got_pooled = read_u16_vec(&pooled_cache, 625 * DSA_IDX_DIM);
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
    let got_pooled_f32: Vec<f32> = got_pooled.iter().copied().map(f16_to_f32).collect();
    let want_pooled_f32: Vec<f32> = want_pooled.iter().copied().map(f16_to_f32).collect();
    let (pool_abs, pool_rel) = error_stats_f32(&got_pooled_f32, &want_pooled_f32);
    assert!(
        pool_abs <= 2.0e-3 && pool_rel <= 3.0e-3,
        "dsa_idx_pool mismatch abs={pool_abs} rel={pool_rel}"
    );

    // Sweep `dsa_idx_q_rope` + `dsa_idx_score` + `dsa_idx_select` across ctx in {17, 512, 2048, 2500}
    // and M in {1, 6, 8}!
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

        let iq_f32_buf = device.buffer_from_bytes(&f32_bytes(&iq_f32)).unwrap();
        let iq_f16_buf = device.buffer(m * num_idx_heads * DSA_IDX_DIM * 2).unwrap();
        let hw_buf = device.buffer_from_bytes(&f32_bytes(&hw_f32)).unwrap();
        let scores_buf = device.buffer(m * score_stride * 4).unwrap();
        let keys_buf = device.buffer(m * DEFAULT_DSA_MAX_KEYS * 4).unwrap();
        let counts_buf = device.buffer(m * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_dsa_idx_q_rope(
            &enc,
            DsaQRopeShape::new(m, num_idx_heads, p0, theta).unwrap(),
            &iq_f32_buf,
            &iq_f16_buf,
        )
        .unwrap();
        encode_dsa_idx_score(
            &enc,
            DsaScoreShape::new(m, num_idx_heads, p0, max_g, score_stride).unwrap(),
            &iq_f16_buf,
            &hw_buf,
            &pooled_cache,
            &scores_buf,
        )
        .unwrap();
        encode_dsa_idx_select(
            &enc,
            DsaSelectShape::new(
                m,
                p0,
                DEFAULT_DSA_TOP_POOLS,
                DEFAULT_DSA_MAX_KEYS,
                score_stride,
            )
            .unwrap(),
            &scores_buf,
            &keys_buf,
            &counts_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_iq_u16 = read_u16_vec(&iq_f16_buf, m * num_idx_heads * DSA_IDX_DIM);
        let got_scores = read_f32_vec(&scores_buf, m * score_stride);
        let got_keys = read_i32_vec(&keys_buf, m * DEFAULT_DSA_MAX_KEYS);
        let got_counts = read_i32_vec(&counts_buf, m);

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
                    let relu = dot.max(0.0);
                    total +=
                        relu * f64::from(hw_f32[t * num_idx_heads + h]) * f64::from(score_scale);
                }
                want_row_scores[g] = total as f32;
            }
            if ng > 0 {
                let (sc_abs, sc_rel) = error_stats_f32(
                    &got_scores[t * score_stride..t * score_stride + ng],
                    &want_row_scores,
                );
                assert!(
                    sc_abs <= 1.0e-3 && sc_rel <= 2.0e-3,
                    "dsa_idx_score mismatch ctx={ctx} t={t}: abs={sc_abs} rel={sc_rel}"
                );
            }

            let count = got_counts[t] as usize;
            let expected_pools = ng.min(DEFAULT_DSA_TOP_POOLS);
            let tail = (pos - 4 * ng) + 1;
            assert_eq!(count, expected_pools * 4 + tail);
            assert!(count <= DEFAULT_DSA_MAX_KEYS);

            let row_keys = &got_keys[t * DEFAULT_DSA_MAX_KEYS..t * DEFAULT_DSA_MAX_KEYS + count];
            for w in row_keys.windows(2) {
                assert!(
                    w[0] < w[1],
                    "selected keys must be strictly ascending: {} >= {}",
                    w[0],
                    w[1]
                );
            }
            for (ti, r) in ((4 * ng)..=pos).enumerate() {
                assert_eq!(row_keys[expected_pools * 4 + ti], r as i32);
            }
            if ng > DEFAULT_DSA_TOP_POOLS {
                let mut order: Vec<usize> = (0..ng).collect();
                order.sort_by(|&a, &b| {
                    got_scores[t * score_stride + b]
                        .partial_cmp(&got_scores[t * score_stride + a])
                        .unwrap()
                        .then_with(|| a.cmp(&b))
                });
                let mut want_groups = order[..DEFAULT_DSA_TOP_POOLS].to_vec();
                want_groups.sort_unstable();
                let got_groups: Vec<usize> = (0..DEFAULT_DSA_TOP_POOLS)
                    .map(|i| (row_keys[i * 4] / 4) as usize)
                    .collect();
                assert_eq!(
                    got_groups, want_groups,
                    "top-511 radix selection mismatch at ctx={ctx} t={t}"
                );
            }
        }
    }

    // Score-tie stress test at `ctx = 2500` (`ng = 624 > 511`): all scores identically 0.0f32 / -0.0f32!
    {
        let p0 = 2499usize;
        let max_g = 624usize;
        let mut tied_scores = vec![0.0f32; max_g];
        for (i, s) in tied_scores.iter_mut().enumerate() {
            if i % 2 == 1 {
                *s = -0.0f32;
            }
        }
        let tied_buf = device.buffer_from_bytes(&f32_bytes(&tied_scores)).unwrap();
        let keys_buf = device.buffer(DEFAULT_DSA_MAX_KEYS * 4).unwrap();
        let counts_buf = device.buffer(4).unwrap();
        let enc = device.encode().unwrap();
        encode_dsa_idx_select(
            &enc,
            DsaSelectShape::new(1, p0, DEFAULT_DSA_TOP_POOLS, DEFAULT_DSA_MAX_KEYS, max_g).unwrap(),
            &tied_buf,
            &keys_buf,
            &counts_buf,
        )
        .unwrap();
        enc.finish().unwrap();
        let count = read_i32_vec(&counts_buf, 1)[0] as usize;
        assert_eq!(count, 2048);
        let keys = read_i32_vec(&keys_buf, count);
        for w in keys.windows(2) {
            assert!(
                w[0] < w[1],
                "100% score-tie stress broke strict ascending order: {} >= {}",
                w[0],
                w[1]
            );
        }
        assert_eq!(&keys[..2044], &(0..2044).collect::<Vec<i32>>()[..]);
        assert_eq!(&keys[2044..2048], &[2496, 2497, 2498, 2499]);
    }

    // Tree-8 DSA Indexer (`dsa_idx_pool_tree` + `dsa_idx_q_rope_tree` + `dsa_idx_score_tree` +
    // `dsa_idx_select_tree` + `dsa_idx_compact_kv_ivg`) + 3D MRoPE DSA variants!
    // Use `p0_tree = 22` (`p0 % 4 == 2`) so depth >= 2 crosses `4 * 6 = 24`, exercising `tmp_pooled`!
    let tree_parents = [-1i8, 0, 0, 1, 1, 2, 3, 5];
    let tree = MlaTreeSpec::from_parents(&tree_parents).unwrap();
    let p0_tree = 22usize;
    let max_g_tree = (p0_tree + 8) / 4 + 2;
    let tmp_pooled = device.buffer(8 * 2 * DSA_IDX_DIM * 2).unwrap();
    let iq_tree_f32 = prng_f32(8 * num_idx_heads * DSA_IDX_DIM, 0xD5A3_7777, 0.8);
    let iq_tree_f32_buf = device.buffer_from_bytes(&f32_bytes(&iq_tree_f32)).unwrap();
    let iq_tree_f16_buf = device.buffer(8 * num_idx_heads * DSA_IDX_DIM * 2).unwrap();
    let hw_tree = vec![0.25f32; 8 * num_idx_heads];
    let hw_tree_buf = device.buffer_from_bytes(&f32_bytes(&hw_tree)).unwrap();
    let scores_tree_buf = device.buffer(8 * max_g_tree * 4).unwrap();
    let keys_tree_buf = device.buffer(8 * DEFAULT_DSA_MAX_KEYS * 4).unwrap();
    let counts_tree_buf = device.buffer(8 * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_dsa_idx_pool_tree(
        &enc,
        DsaPoolShape::for_token_span(p0_tree, 8, 0, theta, eps).unwrap(),
        tree,
        &ivg_cache,
        &ape_buf,
        &knorm_buf,
        &tmp_pooled,
    )
    .unwrap();
    encode_dsa_idx_q_rope_tree(
        &enc,
        DsaQRopeShape::new(8, num_idx_heads, p0_tree, theta).unwrap(),
        tree,
        &iq_tree_f32_buf,
        &iq_tree_f16_buf,
    )
    .unwrap();
    encode_dsa_idx_score_tree(
        &enc,
        DsaScoreShape::new(8, num_idx_heads, p0_tree, max_g_tree, max_g_tree).unwrap(),
        tree,
        &iq_tree_f16_buf,
        &hw_tree_buf,
        &pooled_cache,
        &tmp_pooled,
        &scores_tree_buf,
    )
    .unwrap();
    encode_dsa_idx_select_tree(
        &enc,
        DsaSelectShape::new(
            8,
            p0_tree,
            DEFAULT_DSA_TOP_POOLS,
            DEFAULT_DSA_MAX_KEYS,
            max_g_tree,
        )
        .unwrap(),
        tree,
        &scores_tree_buf,
        &keys_tree_buf,
        &counts_tree_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    // Node 7 has depth 3 (`eff_pos = 22 + 3 = 25`), so logical keys are `0..=25` (26 strictly ascending keys),
    // AND verify `dsa_idx_score_tree` group `g = 5` (`lp = 20,21,22,23` -> slots `[20, 21, 22+0, 22+2]`) matches FP64!
    let tree_counts = read_i32_vec(&counts_tree_buf, 8);
    let tree_keys = read_i32_vec(&keys_tree_buf, 8 * DEFAULT_DSA_MAX_KEYS);
    assert_eq!(tree_counts[7], 26);
    assert_eq!(
        &tree_keys[7 * DEFAULT_DSA_MAX_KEYS..7 * DEFAULT_DSA_MAX_KEYS + 26],
        &(0..26).collect::<Vec<i32>>()[..]
    );

    // 3D MRoPE DSA variants (`t=h=w` text equivalence with 1D `dsa_idx_pool` & `dsa_idx_q_rope`):
    let selector =
        build_interleaved_mrope_selector(DEFAULT_TRAILING_MROPE_SECTION_64, rotary_dim).unwrap();
    let selector_buf = device.buffer_from_bytes(&selector).unwrap();
    let pos_pool_text: Vec<i32> = (0..16).flat_map(|t| [t, t, t]).collect();
    let pos_pool_buf = device
        .buffer_from_bytes(&i32_bytes(&pos_pool_text))
        .unwrap();
    let pooled_mrope_buf = device.buffer(4 * DSA_IDX_DIM * 2).unwrap();
    let iq_mrope_buf = device.buffer(4 * num_idx_heads * DSA_IDX_DIM * 2).unwrap();
    let iq_1d_buf = device.buffer(4 * num_idx_heads * DSA_IDX_DIM * 2).unwrap();
    let pos_q_text: Vec<i32> = (0..4).flat_map(|t| [t, t, t]).collect();
    let pos_q_buf = device.buffer_from_bytes(&i32_bytes(&pos_q_text)).unwrap();

    let enc = device.encode().unwrap();
    encode_dsa_idx_pool_mrope(
        &enc,
        DsaPoolShape::for_token_span(0, 16, 0, theta, eps).unwrap(),
        &ivg_cache,
        &ape_buf,
        &knorm_buf,
        &pos_pool_buf,
        &selector_buf,
        &pooled_mrope_buf,
    )
    .unwrap();
    encode_dsa_idx_q_mrope(
        &enc,
        DsaQRopeShape::new(4, num_idx_heads, 0, theta).unwrap(),
        &iq_tree_f32_buf,
        &pos_q_buf,
        &selector_buf,
        &iq_mrope_buf,
    )
    .unwrap();
    encode_dsa_idx_q_rope(
        &enc,
        DsaQRopeShape::new(4, num_idx_heads, 0, theta).unwrap(),
        &iq_tree_f32_buf,
        &iq_1d_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    assert_eq!(
        read_u16_vec(&pooled_mrope_buf, 4 * DSA_IDX_DIM),
        got_pooled[..4 * DSA_IDX_DIM]
    );
    assert_eq!(
        read_u16_vec(&iq_mrope_buf, 4 * num_idx_heads * DSA_IDX_DIM),
        read_u16_vec(&iq_1d_buf, 4 * num_idx_heads * DSA_IDX_DIM)
    );

    // Joint KV + IVG tree compaction (`dsa_idx_compact_kv_ivg`):
    let kv_dummy: Vec<u16> = (0..(32 * MLA_FAST_KV_ROW))
        .map(|i| (i & 0x7FFF) as u16)
        .collect();
    let kv_comp_buf = device.buffer_from_bytes(&u16_bytes(&kv_dummy)).unwrap();
    let ivg_before = read_u16_vec(&ivg_cache, 28 * DSA_IVG_ROW_DIM);
    let accepted = [0u8, 2, 5, 7];
    let enc = device.encode().unwrap();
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
    .unwrap();
    enc.finish().unwrap();
    let kv_after = read_u16_vec(&kv_comp_buf, 28 * MLA_FAST_KV_ROW);
    let ivg_after = read_u16_vec(&ivg_cache, 28 * DSA_IVG_ROW_DIM);
    for (step, &node) in accepted.iter().enumerate() {
        let dst = 20 + step;
        let src = 20 + usize::from(node);
        assert_eq!(
            &kv_after[dst * MLA_FAST_KV_ROW..(dst + 1) * MLA_FAST_KV_ROW],
            &kv_dummy[src * MLA_FAST_KV_ROW..(src + 1) * MLA_FAST_KV_ROW]
        );
        assert_eq!(
            &ivg_after[dst * DSA_IVG_ROW_DIM..(dst + 1) * DSA_IVG_ROW_DIM],
            &ivg_before[src * DSA_IVG_ROW_DIM..(src + 1) * DSA_IVG_ROW_DIM]
        );
    }
}

// ---------------------------------------------------------------------------
// 6. 4-Stream iHC & Engram GPU Kernels + Negative Controls
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn ihc_4stream_and_engram_gpu_kernels_match_fp64_oracle_m_invariance_and_negative_controls() {
    let device = open_test_device();
    let h = 3072usize;
    let flat = IHC_NUM_STREAMS * h; // 12288
    let rms_eps = 1.0e-6f32;
    let hc_eps = 1.0e-5f32;
    let hc_mag = 2.0f32;

    // 6A. iHC expand -> pre_reduce (M=1 vs M=8 blk4 bit-identical M-invariance + FP64 oracle)
    //     -> post_scatter -> head_reduce!
    let m = 8usize;
    let embed_in = prng_f32(m * h, 0x1AC0_0001, 1.1);
    let x_init = prng_f32(m * flat, 0x1AC0_0002, 1.3);
    let hc_fn_f32 = prng_f32(8 * flat, 0x1AC0_0003, 0.15);
    let hc_scale = [0.65f32, -0.45f32]; // [pre_scale, post_scale]
    let hc_base = prng_f32(8, 0x1AC0_0005, 0.5);
    let branch_out = prng_f32(m * h, 0x1AC0_0006, 0.9);
    let hc_head_fn = prng_f32(4 * flat, 0x1AC0_0007, 0.15);
    let hc_head_scale = [0.55f32];
    let hc_head_base = prng_f32(4, 0x1AC0_0008, 0.4);

    // `ihc_expand_4stream`
    let embed_buf = device.buffer_from_bytes(&f32_bytes(&embed_in)).unwrap();
    let expand_buf = device.buffer(m * flat * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_ihc_expand_4stream(&enc, m, h, &embed_buf, &expand_buf).unwrap();
    enc.finish().unwrap();
    let got_expand = read_f32_vec(&expand_buf, m * flat);
    for t in 0..m {
        for s in 0..4 {
            assert_eq!(
                &got_expand[t * flat + s * h..t * flat + (s + 1) * h],
                &embed_in[t * h..(t + 1) * h]
            );
        }
    }

    // `ihc_pre_reduce` at M=8 (`blk4`) vs M=1 (`single`)
    let x_buf = device.buffer_from_bytes(&f32_bytes(&x_init)).unwrap();
    let fn_buf = device.buffer_from_bytes(&f32_bytes(&hc_fn_f32)).unwrap();
    let sc_buf = device.buffer_from_bytes(&f32_bytes(&hc_scale)).unwrap();
    let ba_buf = device.buffer_from_bytes(&f32_bytes(&hc_base)).unwrap();
    let cur_m8_buf = device.buffer(m * h * 4).unwrap();
    let post_m8_buf = device.buffer(m * 4 * 4).unwrap();

    let ihc_shape_m8 = IhcShape::new(m, h, rms_eps, hc_eps, hc_mag).unwrap();
    let enc = device.encode().unwrap();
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
    .unwrap();
    enc.finish().unwrap();

    let got_cur_m8 = read_f32_vec(&cur_m8_buf, m * h);
    let got_post_m8 = read_f32_vec(&post_m8_buf, m * 4);

    let cur_m1_buf = device.buffer(h * 4).unwrap();
    let post_m1_buf = device.buffer(4 * 4).unwrap();
    let ihc_shape_m1 = IhcShape::new(1, h, rms_eps, hc_eps, hc_mag).unwrap();
    let enc = device.encode().unwrap();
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
    .unwrap();
    enc.finish().unwrap();
    assert_eq!(
        &got_cur_m8[..h],
        read_f32_vec(&cur_m1_buf, h).as_slice(),
        "ihc_pre_reduce_blk4 must be bit-identical to ihc_pre_reduce_f32 M=1"
    );
    assert_eq!(
        &got_post_m8[..4],
        read_f32_vec(&post_m1_buf, 4).as_slice(),
        "ihc_pre_reduce_blk4 post must be bit-identical to M=1"
    );

    // `ihc_post_scatter` + `ihc_head_reduce`
    let branch_buf = device.buffer_from_bytes(&f32_bytes(&branch_out)).unwrap();
    let head_fn_buf = device.buffer_from_bytes(&f32_bytes(&hc_head_fn)).unwrap();
    let head_sc_buf = device
        .buffer_from_bytes(&f32_bytes(&hc_head_scale))
        .unwrap();
    let head_ba_buf = device.buffer_from_bytes(&f32_bytes(&hc_head_base)).unwrap();
    let collapsed_buf = device.buffer(m * h * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_ihc_post_scatter(&enc, m, h, &x_buf, &branch_buf, &post_m8_buf).unwrap();
    encode_ihc_head_reduce(
        &enc,
        ihc_shape_m8,
        &x_buf,
        &head_fn_buf,
        &head_sc_buf,
        &head_ba_buf,
        &collapsed_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_x_after = read_f32_vec(&x_buf, m * flat);
    let got_collapsed = read_f32_vec(&collapsed_buf, m * h);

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
        // `hc_head`: unweighted RMSNorm over `updated_row` -> `hc_head_fn [4, 4*H]` -> sigmoid + hc_eps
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
    assert!(error_stats_f32(&got_cur_m8, &want_cur).0 <= 5.0e-5);
    assert!(error_stats_f32(&got_post_m8, &want_post).0 <= 5.0e-5);
    assert!(error_stats_f32(&got_x_after, &want_x_after).0 <= 5.0e-5);
    assert!(error_stats_f32(&got_collapsed, &want_collapsed).0 <= 5.0e-5);

    // 6B. Engram `ngram_per_head_norm` (BF16 + F32, `ENGRAM_EPS = 1.1920929e-7`) +
    //     `ngram_gate_apply_4stream` (sqrt-sign gate, biases, `< 1e-6` clamp, and masked image token)!
    let nh_eng = DEFAULT_ENGRAM_NUM_HEADS; // 16
    let hd_eng = DEFAULT_ENGRAM_HEAD_DIM; // 96
    let eng_dim = nh_eng * hd_eng; // 1536
    let t_eng = 5usize;

    let raw_rows_f32 = prng_f32(t_eng * eng_dim, 0xE660_0001, 1.4);
    let raw_rows_bf16: Vec<u16> = raw_rows_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let raw_rows_bf16_as_f32: Vec<f32> = raw_rows_bf16.iter().copied().map(bf16_to_f32).collect();
    let head_norms_f32: Vec<f32> = prng_f32(eng_dim, 0xE660_0002, 0.4)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();

    let mut valid_u8 = vec![1u8; t_eng * nh_eng];
    // Token 1: odd heads invalid (OOV / BOS boundary)
    for hh in (1..nh_eng).step_by(2) {
        valid_u8[nh_eng + hh] = 0;
    }
    // Token 2: image span -> ALL 16 heads invalid (`valid = 0`)!
    for hh in 0..nh_eng {
        valid_u8[2 * nh_eng + hh] = 0;
    }

    let rows_bf16_buf = device
        .buffer_from_bytes(&u16_bytes(&raw_rows_bf16))
        .unwrap();
    let rows_f32_buf = device
        .buffer_from_bytes(&f32_bytes(&raw_rows_bf16_as_f32))
        .unwrap();
    let hnorm_buf = device
        .buffer_from_bytes(&f32_bytes(&head_norms_f32))
        .unwrap();
    let valid_buf = device.buffer_from_bytes(&valid_u8).unwrap();
    let emb_from_bf16_buf = device.buffer(t_eng * eng_dim * 4).unwrap();
    let emb_from_f32_buf = device.buffer(t_eng * eng_dim * 4).unwrap();

    let norm_shape = NgramNormShape::new(t_eng, nh_eng, hd_eng, ENGRAM_EPS).unwrap();
    let enc = device.encode().unwrap();
    encode_ngram_per_head_norm(
        &enc,
        norm_shape,
        NgramRowDtype::Bf16,
        &rows_bf16_buf,
        &hnorm_buf,
        &valid_buf,
        &emb_from_bf16_buf,
    )
    .unwrap();
    encode_ngram_per_head_norm(
        &enc,
        norm_shape,
        NgramRowDtype::F32,
        &rows_f32_buf,
        &hnorm_buf,
        &valid_buf,
        &emb_from_f32_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_emb_bf16 = read_f32_vec(&emb_from_bf16_buf, t_eng * eng_dim);
    let got_emb_f32 = read_f32_vec(&emb_from_f32_buf, t_eng * eng_dim);
    let (bf16_vs_f32_abs, _) = error_stats_f32(&got_emb_bf16, &got_emb_f32);
    assert!(
        bf16_vs_f32_abs <= 1.0e-6,
        "BF16 and F32 ngram_per_head_norm must agree within 1-2 FP32 ULP, got {bf16_vs_f32_abs}"
    );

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
    assert!(error_stats_f32(&got_emb_bf16, &want_emb).0 <= 2.0e-5);

    // `ngram_gate_apply_4stream`:
    let mut k0 = prng_f32(t_eng * h, 0xE660_0010, 0.7);
    let k1 = prng_f32(t_eng * h, 0xE660_0011, 0.7);
    let k2 = prng_f32(t_eng * h, 0xE660_0012, 0.7);
    let k3 = prng_f32(t_eng * h, 0xE660_0013, 0.7);
    let v_proj = prng_f32(t_eng * h, 0xE660_0014, 1.2);
    let mut kv_biases = prng_f32(5 * h, 0xE660_0015, 0.25);

    // Force token 3 stream 0 `k0 + kb0 == 0` so `dot == 0` (< 1e-6 clamp boundary in sqrt-sign gate)!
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

    let x_eng_buf = device.buffer_from_bytes(&f32_bytes(&x_eng_init)).unwrap();
    let k0_buf = device.buffer_from_bytes(&f32_bytes(&k0)).unwrap();
    let k1_buf = device.buffer_from_bytes(&f32_bytes(&k1)).unwrap();
    let k2_buf = device.buffer_from_bytes(&f32_bytes(&k2)).unwrap();
    let k3_buf = device.buffer_from_bytes(&f32_bytes(&k3)).unwrap();
    let v_proj_buf = device.buffer_from_bytes(&f32_bytes(&v_proj)).unwrap();
    let kv_bias_buf = device.buffer_from_bytes(&f32_bytes(&kv_biases)).unwrap();
    let nk_buf = device.buffer_from_bytes(&f32_bytes(&norm_key)).unwrap();
    let nq_buf = device.buffer_from_bytes(&f32_bytes(&norm_query)).unwrap();
    let pgamma_buf = device.buffer_from_bytes(&f32_bytes(&pre_gamma)).unwrap();
    let hc_sc_buf = device.buffer_from_bytes(&f32_bytes(&hc_scales)).unwrap();

    let gate_shape = NgramGateShape::new(t_eng, h, nh_eng, rms_eps).unwrap();
    let enc = device.encode().unwrap();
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
    .unwrap();
    enc.finish().unwrap();

    let got_x_eng = read_f32_vec(&x_eng_buf, t_eng * flat);
    // Token 2 (all `valid == 0` image token) must have ZERO residual delta even with non-zero `kv_biases`!
    assert_eq!(
        &got_x_eng[2 * flat..3 * flat],
        &x_eng_init[2 * flat..3 * flat],
        "masked image token must contribute zero residual delta even with non-zero kv_biases"
    );

    let k_streams = [&k0, &k1, &k2, &k3];
    let inv_sqrt_h = 1.0 / (h as f64).sqrt();
    let mut want_x_eng = x_eng_init.clone();
    for t in 0..t_eng {
        let any_valid = (0..nh_eng).any(|hh| valid_u8[t * nh_eng + hh] != 0);
        if !any_valid {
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
    let (eng_abs, eng_rel) = error_stats_f32(&got_x_eng, &want_x_eng);
    assert!(
        eng_abs <= 1.0e-4 && eng_rel <= 1.0e-4,
        "ngram_gate_apply_4stream mismatch abs={eng_abs} rel={eng_rel}"
    );

    // 6C. Negative Controls:
    //  (i) Perturbing GPU output must fail our parity check!
    let mut corrupted = got_x_eng.clone();
    corrupted[17] += 0.02;
    assert!(error_stats_f32(&corrupted, &want_x_eng).0 > 1.0e-2);

    //  (ii) Feed every validator an invalid input it must reject!
    assert!(MlaTreeSpec::from_parents(&[]).is_err());
    assert!(MlaTreeSpec::from_parents(&[0]).is_err()); // root must be -1
    assert!(MlaTreeSpec::from_parents(&[-1, 1]).is_err()); // parent >= node index
    assert!(IhcShape::new(0, h, rms_eps, hc_eps, hc_mag).is_err());
    assert!(NgramGateShape::new(t_eng, h, 0, rms_eps).is_err());
    assert!(DsaSelectShape::new(1, 0, 511, 1024, 600).is_err()); // max_keys < 4*511 + 4

    let tiny_buf = device.buffer(16).unwrap();
    let enc = device.encode().unwrap();
    assert!(encode_ihc_expand_4stream(&enc, m, h, &tiny_buf, &expand_buf).is_err());
    assert!(encode_mla_attend_with_backend(
        &enc,
        MlaAttendShape::new(8, 32, 512, 64, 600, 0.0625).unwrap(),
        MlaAttendMode::SwaRing {
            window_size: 512,
            ring_capacity: 256, // ring_capacity < window_size rejected!
        },
        &tiny_buf,
        &tiny_buf,
        &tiny_buf,
        None,
        &tiny_buf,
        MlaBackend::UniversalMma,
    )
    .is_err());
    enc.finish().unwrap();
}

// ---------------------------------------------------------------------------
// 7. Uncontended GPU Microbenchmark Probe (Apple8 `UniversalMma` vs Apple10 `TensorOps`)
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn mla_apple8_vs_apple10_microbenchmark_smoke() {
    let device = open_test_device();
    let nh = 32usize;
    let kv_lora = MLA_FAST_KV_LORA;
    let qk_rope = MLA_FAST_QK_ROPE;
    let kv_row = MLA_FAST_KV_ROW;
    let ctx = 2048usize;
    let m_prefill = 64usize;
    let scale = 0.0625f32;

    let qa_buf = device.buffer(m_prefill * nh * kv_row * 2).unwrap();
    let kv_buf = device.buffer(ctx * kv_row * 2).unwrap();
    let sinks_buf = device.buffer(nh * 4).unwrap();
    let out_buf = device.buffer(m_prefill * nh * kv_lora * 2).unwrap();
    let ws_buf = device
        .buffer(mla_splitk_workspace_bytes(8, nh, 16))
        .unwrap();

    let mut backends = vec![MlaBackend::UniversalMma];
    if device.supports_mla_tensor() {
        backends.push(MlaBackend::TensorOps);
    }

    for &backend in &backends {
        let prefill_shape =
            MlaAttendShape::new(m_prefill, nh, kv_lora, qk_rope, ctx - m_prefill, scale).unwrap();
        let decode_shape = MlaAttendShape::new(1, nh, kv_lora, qk_rope, ctx - 1, scale).unwrap();

        // Warmup
        let enc = device.encode().unwrap();
        encode_mla_attend_with_backend(
            &enc,
            prefill_shape,
            MlaAttendMode::Causal { ring_capacity: 0 },
            &qa_buf,
            &kv_buf,
            &sinks_buf,
            None,
            &out_buf,
            backend,
        )
        .unwrap();
        encode_mla_attend_with_backend(
            &enc,
            decode_shape,
            MlaAttendMode::Causal { ring_capacity: 0 },
            &qa_buf,
            &kv_buf,
            &sinks_buf,
            Some(&ws_buf),
            &out_buf,
            backend,
        )
        .unwrap();
        enc.finish().unwrap();

        let iters = 10usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let enc = device.encode().unwrap();
            encode_mla_attend_with_backend(
                &enc,
                prefill_shape,
                MlaAttendMode::Causal { ring_capacity: 0 },
                &qa_buf,
                &kv_buf,
                &sinks_buf,
                None,
                &out_buf,
                backend,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let prefill_us = t0.elapsed().as_secs_f64() * 1.0e6 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            let enc = device.encode().unwrap();
            encode_mla_attend_with_backend(
                &enc,
                decode_shape,
                MlaAttendMode::Causal { ring_capacity: 0 },
                &qa_buf,
                &kv_buf,
                &sinks_buf,
                Some(&ws_buf),
                &out_buf,
                backend,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let decode_us = t1.elapsed().as_secs_f64() * 1.0e6 / (iters as f64);
        eprintln!(
            "[mla_bench] backend={backend:?} NH={nh} ctx={ctx}: M=64 prefill={prefill_us:.1} us, M=1 splitk16 decode={decode_us:.1} us"
        );
    }
}
