//! GPU-vs-FP64-CPU parity tests and negative controls for model-agnostic
//! trailing YaRN RoPE (forward/inverse), ratio-2 gated softmax KV compression,
//! simultaneous SWA + compressed KV single-head (`K == V`) attention with FP32
//! sinks, batched grouped output linear, zero-CPU-sync two-level GPU DSA
//! indexing, lagged Sinkhorn-20 4-stream mHC, and direct 24-head `IQ4_NL`
//! Engram gating.

use metal::metallib::{
    DSA_INDEXER_KERNEL_STEM, HYBRID_KV_MLA_KERNELS, IHC_ENGRAM_KERNEL_STEM,
    MHC_DIRECT_ENGRAM_KERNELS, MLA_KERNEL_STEM, TWOLEVEL_DSA_KERNELS,
};
use metal::nn::dsa::{
    encode_dsa_twolevel_block_topk, encode_dsa_twolevel_fine_topk, encode_dsa_twolevel_score,
    encode_dsa_twolevel_score_candidates, encode_dsa_twolevel_select_candidates,
    required_dsa_kernels, DsaKeyDtype, DsaTwoLevelBlockTopkShape, DsaTwoLevelFineTopkShape,
    DsaTwoLevelScoreCandShape, DsaTwoLevelScoreShape, DsaTwoLevelSelectCandShape,
    DEFAULT_DSA_CAND_PIN, DSA_INDEXER_KERNELS,
};
use metal::nn::ihc_engram::{
    encode_engram_direct_gate_apply, encode_iq4_nl_unpack_rows, encode_mhc_post_combine,
    encode_mhc_pre_collapse, encode_mhc_sinkhorn_mixes, encode_mhc_stream_mean,
    required_ihc_engram_kernels, EngramDirectGateShape, Iq4NlOutDtype, MhcSinkhornShape,
    DEFAULT_DIRECT_ENGRAM_GATE_FLOOR, DEFAULT_DIRECT_ENGRAM_RMS_EPS, DEFAULT_MHC_EPS,
    DEFAULT_MHC_MAGNITUDE, DEFAULT_MHC_SINKHORN_ITERS, IHC_ENGRAM_KERNELS, IHC_NUM_STREAMS,
    IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_VALUES,
};
use metal::nn::mla::{
    encode_grouped_linear, encode_hybrid_kv_attn, encode_kv_compress_gated_pool2,
    encode_rope_trailing_yarn_f16, encode_rope_trailing_yarn_f32, encode_transpose_gtd_to_tgd_f32,
    encode_transpose_tgd_to_gtd_f32, required_mla_kernels, yarn_cancel_mscale_attn_factor,
    GroupedLinearShape, GroupedLinearWeightDtype, HybridKvAttnMode, HybridKvAttnShape,
    HybridKvDtype, KvCompressPool2Shape, TrailingYarnRopeShape, YarnRopeConfig, MLA_KERNELS,
};
use metal::nn::{Buffer, Device};

const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn open_test_device() -> Device {
    let mut kernels = required_mla_kernels();
    kernels.extend(required_dsa_kernels());
    kernels.extend(required_ihc_engram_kernels());
    Device::open(&kernels).expect("open Metal device with MLA, DSA, and mHC/Engram kernels")
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & IEEE Half/BF16 Codecs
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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32_vec(buf: &Buffer, count: usize) -> Vec<f32> {
    let raw = buf.read_range(0, count * 4).expect("read f32 buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_u16_vec(buf: &Buffer, count: usize) -> Vec<u16> {
    let raw = buf.read_range(0, count * 2).expect("read u16 buffer");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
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

fn max_abs_diff_f64(actual: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(actual.len(), reference.len());
    let mut max_err = 0.0f64;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        assert!(
            a.is_finite() && r.is_finite(),
            "non-finite value actual={a}, ref={r}"
        );
        max_err = max_err.max((f64::from(a) - r).abs());
    }
    max_err
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// ---------------------------------------------------------------------------
// FP64 CPU Reference Oracles
// ---------------------------------------------------------------------------

fn cpu_yarn_rope_pair_f64(
    x0: f64,
    x1: f64,
    pos: i32,
    pair_idx: usize,
    rotary_dim: usize,
    yarn: YarnRopeConfig,
    inverse: bool,
) -> (f64, f64) {
    let freq_base = f64::from(yarn.freq_base);
    let freq_scale = f64::from(yarn.freq_scale);
    let ext_factor = f64::from(yarn.ext_factor);
    let attn_factor = f64::from(yarn.attn_factor);
    let theta_extrap =
        f64::from(pos) * freq_base.powf(-((2 * pair_idx) as f64) / (rotary_dim as f64));
    let theta_interp = freq_scale * theta_extrap;
    let mut theta = theta_interp;
    let mut mscale = attn_factor;
    if ext_factor != 0.0 {
        let corr = |n_rot: f64| -> f64 {
            (rotary_dim as f64)
                * ((yarn.orig_ctx as f64) / (n_rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * freq_base.ln())
        };
        let low = 0.0f64.max(corr(f64::from(yarn.beta_fast)).floor());
        let high = ((rotary_dim - 1) as f64).min(corr(f64::from(yarn.beta_slow)).ceil());
        let y = ((pair_idx as f64) - low) / 0.001f64.max(high - low);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        let ramp_mix = ramp * ext_factor;
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
    }
    let c = theta.cos() * mscale;
    let s = if inverse { -theta.sin() } else { theta.sin() } * mscale;
    (x0 * c - x1 * s, x0 * s + x1 * c)
}

fn cpu_yarn_rope_pair_f32_theta_f64_trig(
    x0: f64,
    x1: f64,
    pos: i32,
    pair_idx: usize,
    rotary_dim: usize,
    yarn: YarnRopeConfig,
    inverse: bool,
) -> (f64, f64) {
    let freq_base = yarn.freq_base;
    let freq_scale = yarn.freq_scale;
    let ext_factor = yarn.ext_factor;
    let attn_factor = yarn.attn_factor;
    let theta_extrap =
        (pos as f32) * freq_base.powf(-((2 * pair_idx) as f32) / (rotary_dim as f32));
    let theta_interp = freq_scale * theta_extrap;
    let mut theta = theta_interp;
    let mut mscale = f64::from(attn_factor);
    if ext_factor != 0.0 {
        let corr = |n_rot: f32| -> f32 {
            (rotary_dim as f32)
                * ((yarn.orig_ctx as f32) / (n_rot * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * freq_base.ln())
        };
        let low = 0.0f32.max(corr(yarn.beta_fast).floor());
        let high = ((rotary_dim - 1) as f32).min(corr(yarn.beta_slow).ceil());
        let y = ((pair_idx as f32) - low) / 0.001f32.max(high - low);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        let ramp_mix = ramp * ext_factor;
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= f64::from(1.0 + 0.1 * (1.0 / freq_scale).ln());
    }
    let theta_f64 = f64::from(theta);
    let c = theta_f64.cos() * mscale;
    let s = if inverse {
        -theta_f64.sin()
    } else {
        theta_f64.sin()
    } * mscale;
    (x0 * c - x1 * s, x0 * s + x1 * c)
}

#[allow(clippy::too_many_arguments)]
fn cpu_rope_trailing_yarn_f64(
    src: &[f64],
    tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    positions: &[i32],
    yarn: YarnRopeConfig,
    inverse: bool,
) -> Vec<f64> {
    let mut dst = src.to_vec();
    let offset = head_dim - rotary_dim;
    for (t, &pos) in positions.iter().enumerate().take(tokens) {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..(rotary_dim / 2) {
                let d0 = base + offset + 2 * i;
                let (o0, o1) =
                    cpu_yarn_rope_pair_f64(src[d0], src[d0 + 1], pos, i, rotary_dim, yarn, inverse);
                dst[d0] = o0;
                dst[d0 + 1] = o1;
            }
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn cpu_kv_compress_pool2_f64(
    raw_all: &[f32],
    gate_all: &[f32],
    norm_w: &[f32],
    total_tokens: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_base: usize,
    eps: f64,
    yarn: YarnRopeConfig,
) -> (Vec<f64>, Vec<f64>) {
    let num_pairs = total_tokens / 2;
    let mut normed_all = vec![0.0f64; num_pairs * head_dim];
    let mut roped_all = vec![0.0f64; num_pairs * head_dim];
    for j in 0..num_pairs {
        let v0 = &raw_all[(2 * j) * head_dim..(2 * j + 1) * head_dim];
        let v1 = &raw_all[(2 * j + 1) * head_dim..(2 * j + 2) * head_dim];
        let s0 = &gate_all[(2 * j) * head_dim..(2 * j + 1) * head_dim];
        let s1 = &gate_all[(2 * j + 1) * head_dim..(2 * j + 2) * head_dim];
        let mut pooled = vec![0.0f64; head_dim];
        let mut ss = 0.0f64;
        for d in 0..head_dim {
            let l0 = f64::from(s0[d]);
            let l1 = f64::from(s1[d]);
            let mx = l0.max(l1);
            let e0 = (l0 - mx).exp();
            let e1 = (l1 - mx).exp();
            let w0 = e0 / (e0 + e1);
            let w1 = e1 / (e0 + e1);
            let pv = w0 * f64::from(v0[d]) + w1 * f64::from(v1[d]);
            pooled[d] = pv;
            ss += pv * pv;
        }
        let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
        let base = j * head_dim;
        for d in 0..head_dim {
            normed_all[base + d] = pooled[d] * inv * f64::from(norm_w[d]);
        }
        let pos = (pos_base + 2 * j) as i32;
        let roped = cpu_rope_trailing_yarn_f64(
            &normed_all[base..base + head_dim],
            1,
            1,
            head_dim,
            rotary_dim,
            &[pos],
            yarn,
            false,
        );
        roped_all[base..base + head_dim].copy_from_slice(&roped);
    }
    (normed_all, roped_all)
}

#[allow(clippy::too_many_arguments)]
fn cpu_hybrid_kv_attn_f64(
    q: &[f32],
    raw_kv: &[f64],
    raw_ring_capacity: usize,
    raw_row_stride: usize,
    comp_kv: Option<(&[f64], usize, usize)>, // (buf, compress_ratio, comp_row_stride)
    sparse_sel: Option<(&[i32], &[i32], usize)>,
    attn_sinks: &[f32],
    positions: &[i32],
    num_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    scale: f64,
) -> Vec<f64> {
    let tokens = positions.len();
    let mut out = vec![0.0f64; tokens * num_heads * head_dim];

    for t in 0..tokens {
        let pos_q = positions[t].max(0) as usize;
        let raw_end = pos_q + 1;
        let raw_start = raw_end.saturating_sub(sliding_window);

        let mut kv_rows: Vec<&[f64]> = Vec::new();
        for pos_k in raw_start..raw_end {
            let slot = if raw_ring_capacity > 0 {
                pos_k % raw_ring_capacity
            } else {
                pos_k
            };
            kv_rows.push(&raw_kv[slot * raw_row_stride..slot * raw_row_stride + head_dim]);
        }
        if let Some((ckv, ratio, cstride)) = comp_kv {
            let n_vis = (pos_q + 1) / ratio;
            if let Some((sel_idx, sel_cnt, sel_stride)) = sparse_sel {
                let k_sel = sel_cnt[t].max(0) as usize;
                for i in 0..k_sel {
                    let ci = sel_idx[t * sel_stride + i];
                    if ci >= 0 && (ci as usize) < n_vis {
                        let u = ci as usize;
                        kv_rows.push(&ckv[u * cstride..u * cstride + head_dim]);
                    }
                }
            } else {
                for j in 0..n_vis {
                    kv_rows.push(&ckv[j * cstride..j * cstride + head_dim]);
                }
            }
        }

        for h in 0..num_heads {
            let q_row = &q[(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
            let sink = f64::from(attn_sinks[h]);
            let mut scores = Vec::with_capacity(kv_rows.len());
            let mut mx = if sink.is_finite() {
                sink
            } else {
                f64::NEG_INFINITY
            };
            for row in &kv_rows {
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_row[d]) * row[d];
                }
                let sc = dot * scale;
                mx = mx.max(sc);
                scores.push(sc);
            }
            let mut denom = if sink.is_finite() {
                (sink - mx).exp()
            } else {
                0.0
            };
            let mut probs = Vec::with_capacity(scores.len());
            for &sc in &scores {
                let p = (sc - mx).exp();
                denom += p;
                probs.push(p);
            }
            let out_row =
                &mut out[(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
            if denom > 0.0 {
                for (p, row) in probs.iter().zip(kv_rows.iter()) {
                    let w = *p / denom;
                    for d in 0..head_dim {
                        out_row[d] += w * row[d];
                    }
                }
            }
        }
    }
    out
}

fn cpu_sinkhorn_f64(logits: &[f64; 16], sinkhorn_iters: usize, eps: f64) -> [f64; 16] {
    let mut mat = [0.0f64; 16];
    for r in 0..4 {
        let mut vmax = f64::NEG_INFINITY;
        for c in 0..4 {
            vmax = vmax.max(logits[r * 4 + c]);
        }
        let mut sum = 0.0f64;
        for c in 0..4 {
            let e = (logits[r * 4 + c] - vmax).exp();
            mat[r * 4 + c] = e;
            sum += e;
        }
        for c in 0..4 {
            mat[r * 4 + c] = mat[r * 4 + c] / sum + eps;
        }
    }
    for c in 0..4 {
        let mut col_sum = eps;
        for r in 0..4 {
            col_sum += mat[r * 4 + c];
        }
        for r in 0..4 {
            mat[r * 4 + c] /= col_sum;
        }
    }
    for _ in 1..sinkhorn_iters {
        for r in 0..4 {
            let mut row_sum = eps;
            for c in 0..4 {
                row_sum += mat[r * 4 + c];
            }
            for c in 0..4 {
                mat[r * 4 + c] /= row_sum;
            }
        }
        for c in 0..4 {
            let mut col_sum = eps;
            for r in 0..4 {
                col_sum += mat[r * 4 + c];
            }
            for r in 0..4 {
                mat[r * 4 + c] /= col_sum;
            }
        }
    }
    mat
}

fn cpu_dequant_iq4_nl_row(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % IQ4_NL_BLOCK_BYTES, 0);
    let nblk = raw.len() / IQ4_NL_BLOCK_BYTES;
    let mut out = vec![0.0f32; nblk * IQ4_NL_BLOCK_VALUES];
    for b in 0..nblk {
        let off = b * IQ4_NL_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
        let qs = &raw[off + 2..off + IQ4_NL_BLOCK_BYTES];
        for j in 0..16 {
            let byte = qs[j];
            out[b * 32 + j] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte & 0x0F)]);
            out[b * 32 + j + 16] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte >> 4)]);
        }
    }
    out
}

fn cpu_topk_sorted_f32(scores: &[f32], top_k: usize) -> Vec<i32> {
    let mut pairs: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, if s == 0.0 { 0.0 } else { s }))
        .collect();
    pairs.sort_by(|&(ia, sa), &(ib, sb)| sb.total_cmp(&sa).then_with(|| ia.cmp(&ib)));
    let mut picked: Vec<i32> = pairs
        .into_iter()
        .take(top_k.min(scores.len()))
        .map(|(i, _)| i as i32)
        .collect();
    picked.sort_unstable();
    picked
}

// ---------------------------------------------------------------------------
// Test 1: Manifest Hygiene & Model-Agnostic Naming
// ---------------------------------------------------------------------------

#[test]
fn manifest_registers_all_new_kernels_with_model_agnostic_names() {
    assert_eq!(MLA_KERNEL_STEM, "nn_mla");
    assert_eq!(DSA_INDEXER_KERNEL_STEM, "nn_dsa_indexer");
    assert_eq!(IHC_ENGRAM_KERNEL_STEM, "nn_ihc_engram");

    for &k in HYBRID_KV_MLA_KERNELS {
        assert!(MLA_KERNELS.contains(&k), "{k} missing from MLA_KERNELS");
    }
    for &k in TWOLEVEL_DSA_KERNELS {
        assert!(
            DSA_INDEXER_KERNELS.contains(&k),
            "{k} missing from DSA_INDEXER_KERNELS"
        );
    }
    for &k in MHC_DIRECT_ENGRAM_KERNELS {
        assert!(
            IHC_ENGRAM_KERNELS.contains(&k),
            "{k} missing from IHC_ENGRAM_KERNELS"
        );
    }

    let forbidden_row_tokens = [
        "_m1", "_m2", "_m3", "_m4", "_m5", "_m6", "_m7", "_m8", "_m9", "_m10", "_m11", "_m12",
        "_m13", "_m14", "_m15",
    ];
    for &k in HYBRID_KV_MLA_KERNELS
        .iter()
        .chain(TWOLEVEL_DSA_KERNELS.iter())
        .chain(MHC_DIRECT_ENGRAM_KERNELS.iter())
    {
        let lower = k.to_ascii_lowercase();
        assert!(
            !lower.contains("deepseek") && !lower.contains("dsv4"),
            "kernel {k} violates model-agnostic naming"
        );
        for bad in forbidden_row_tokens {
            assert!(
                !lower.ends_with(bad) && !lower.contains(&format!("{bad}_")),
                "kernel {k} uses forbidden chip-ambiguous suffix {bad}"
            );
        }
    }

    let _dev = open_test_device();
}

// ---------------------------------------------------------------------------
// Test 2: Forward + Inverse YaRN RoPE Parity & Round-Trip
// ---------------------------------------------------------------------------

#[test]
fn trailing_yarn_rope_forward_inverse_roundtrip_and_fp64_parity() {
    let dev = open_test_device();
    let tokens = 6usize;
    let num_heads = 8usize;
    let head_dim = 128usize;
    let rotary_dim = 64usize;
    let elems = tokens * num_heads * head_dim;

    let src_f32 = prng_f32(elems, 0xA11CE, 1.5);
    let src_f64: Vec<f64> = src_f32.iter().map(|&v| f64::from(v)).collect();
    let src_buf = dev.buffer_from_bytes(&f32_bytes(&src_f32)).unwrap();
    let fwd_buf = dev.buffer(elems * 4).unwrap();
    let inv_buf = dev.buffer(elems * 4).unwrap();

    // Case A: L0 plain RoPE (ext_factor=0, orig_ctx=0, beta_fast=0, beta_slow=0)
    let plain_cfg = YarnRopeConfig::plain(10_000.0);
    let pos_offset = 17usize;
    let positions_plain: Vec<i32> = (0..tokens).map(|t| (pos_offset + t) as i32).collect();
    let fwd_shape = TrailingYarnRopeShape::contiguous(
        tokens, num_heads, head_dim, rotary_dim, pos_offset, false, plain_cfg,
    )
    .unwrap();
    let inv_shape = TrailingYarnRopeShape::contiguous(
        tokens, num_heads, head_dim, rotary_dim, pos_offset, true, plain_cfg,
    )
    .unwrap();

    let enc = dev.encode().unwrap();
    encode_rope_trailing_yarn_f32(&enc, fwd_shape, &src_buf, None, &fwd_buf).unwrap();
    encode_rope_trailing_yarn_f32(&enc, inv_shape, &fwd_buf, None, &inv_buf).unwrap();
    enc.finish().unwrap();

    let got_fwd = read_f32_vec(&fwd_buf, elems);
    let got_inv = read_f32_vec(&inv_buf, elems);
    let ref_fwd = cpu_rope_trailing_yarn_f64(
        &src_f64,
        tokens,
        num_heads,
        head_dim,
        rotary_dim,
        &positions_plain,
        plain_cfg,
        false,
    );
    let err_plain = max_abs_diff_f64(&got_fwd, &ref_fwd);
    assert!(
        err_plain < 1.0e-5,
        "L0 plain RoPE FP64 parity failed: max_abs={err_plain}"
    );
    let err_rt_plain = max_abs_diff_f64(&got_inv, &src_f64);
    assert!(
        err_rt_plain < 1.0e-5,
        "L0 plain RoPE round-trip failed: max_abs={err_rt_plain}"
    );

    // Case B: L2 YaRN RoPE with attn_factor cancelling yarn_mscale (effective amplitude = 1.0)
    // plus explicit non-contiguous positions buffer (e.g. compressed KV pos = 0, 2, 128, 256, 600, 1024).
    let freq_scale = 1.0f32 / 32.0f32;
    let ext_factor = 1.0f32;
    let attn_cancel = yarn_cancel_mscale_attn_factor(freq_scale, ext_factor);
    let yarn_cfg = YarnRopeConfig::yarn(
        100_000.0,
        freq_scale,
        ext_factor,
        attn_cancel,
        32.0,
        1.0,
        4096,
    );
    let explicit_pos = vec![0i32, 2, 128, 256, 600, 4098];
    let pos_buf = dev.buffer_from_bytes(&i32_bytes(&explicit_pos)).unwrap();
    let yarn_fwd_shape = TrailingYarnRopeShape::contiguous(
        tokens, num_heads, head_dim, rotary_dim, 0, false, yarn_cfg,
    )
    .unwrap();
    let yarn_inv_shape = TrailingYarnRopeShape::contiguous(
        tokens, num_heads, head_dim, rotary_dim, 0, true, yarn_cfg,
    )
    .unwrap();

    // Test in-place inverse on fwd_buf after copying out fwd result.
    let enc = dev.encode().unwrap();
    encode_rope_trailing_yarn_f32(&enc, yarn_fwd_shape, &src_buf, Some(&pos_buf), &fwd_buf)
        .unwrap();
    enc.finish().unwrap();
    let got_yarn_fwd = read_f32_vec(&fwd_buf, elems);

    let enc = dev.encode().unwrap();
    encode_rope_trailing_yarn_f32(&enc, yarn_inv_shape, &fwd_buf, Some(&pos_buf), &fwd_buf)
        .unwrap();
    enc.finish().unwrap();
    let got_yarn_rt = read_f32_vec(&fwd_buf, elems);

    let ref_yarn_fwd = cpu_rope_trailing_yarn_f64(
        &src_f64,
        tokens,
        num_heads,
        head_dim,
        rotary_dim,
        &explicit_pos,
        yarn_cfg,
        false,
    );
    // Tokens 0..5 have pos <= 600 (tight FP64 bound < 5e-5); token 5 has pos = 4098
    // where FP32 theta rounding has irreducible ~2e-4 rad quantization vs FP64.
    let per_tok = num_heads * head_dim;
    let err_yarn_near =
        max_abs_diff_f64(&got_yarn_fwd[..5 * per_tok], &ref_yarn_fwd[..5 * per_tok]);
    assert!(
        err_yarn_near < 5.0e-5,
        "L2 YaRN RoPE FP64 parity (pos<=600) failed: max_abs={err_yarn_near}"
    );
    let err_yarn_far = max_abs_diff_f64(&got_yarn_fwd[5 * per_tok..], &ref_yarn_fwd[5 * per_tok..]);
    assert!(
        err_yarn_far < 5.0e-4,
        "L2 YaRN RoPE FP64 parity (pos=4098) failed: max_abs={err_yarn_far}"
    );
    // Isolate trig/rotation accuracy at pos=4098 from FP32 theta quantization with a tight bound.
    let mut ref_yarn_far_f32_theta = src_f64[5 * per_tok..].to_vec();
    let rope_offset = head_dim - rotary_dim;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..(rotary_dim / 2) {
            let d0 = base + rope_offset + 2 * i;
            let (o0, o1) = cpu_yarn_rope_pair_f32_theta_f64_trig(
                src_f64[5 * per_tok + d0],
                src_f64[5 * per_tok + d0 + 1],
                explicit_pos[5],
                i,
                rotary_dim,
                yarn_cfg,
                false,
            );
            ref_yarn_far_f32_theta[d0] = o0;
            ref_yarn_far_f32_theta[d0 + 1] = o1;
        }
    }
    let err_yarn_far_arith =
        max_abs_diff_f64(&got_yarn_fwd[5 * per_tok..], &ref_yarn_far_f32_theta);
    // Isolates Metal FP32 trig/rotation error at pos=4098 (~5.1e-5 range-reduction floor)
    // from FP32-vs-FP64 `theta` quantization (~2e-4), catching rotation bugs 5x tighter.
    assert!(
        err_yarn_far_arith < 1.0e-4,
        "L2 YaRN RoPE FP32-theta/FP64-trig parity (pos=4098) failed: max_abs={err_yarn_far_arith}"
    );
    let err_rt_yarn = max_abs_diff_f64(&got_yarn_rt, &src_f64);
    assert!(
        err_rt_yarn < 1.0e-5,
        "L2 YaRN RoPE in-place round-trip failed: max_abs={err_rt_yarn}"
    );

    // Case C: FP16 YaRN RoPE parity
    let src_f16: Vec<u16> = src_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
    let src_f16_as_f64: Vec<f64> = src_f16.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
    let src_h_buf = dev.buffer_from_bytes(&u16_bytes(&src_f16)).unwrap();
    let dst_h_buf = dev.buffer(elems * 2).unwrap();
    let enc = dev.encode().unwrap();
    encode_rope_trailing_yarn_f16(&enc, yarn_fwd_shape, &src_h_buf, Some(&pos_buf), &dst_h_buf)
        .unwrap();
    enc.finish().unwrap();
    let got_h: Vec<f32> = read_u16_vec(&dst_h_buf, elems)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let ref_h = cpu_rope_trailing_yarn_f64(
        &src_f16_as_f64,
        tokens,
        num_heads,
        head_dim,
        rotary_dim,
        &explicit_pos,
        yarn_cfg,
        false,
    );
    let err_h = max_abs_diff_f64(&got_h, &ref_h);
    assert!(
        err_h < 3.0e-3,
        "L2 YaRN RoPE FP16 parity failed: max_abs={err_h}"
    );

    // Negative control: applying forward twice instead of inverse must fail round-trip.
    let enc = dev.encode().unwrap();
    encode_rope_trailing_yarn_f32(&enc, yarn_fwd_shape, &src_buf, Some(&pos_buf), &fwd_buf)
        .unwrap();
    encode_rope_trailing_yarn_f32(&enc, yarn_fwd_shape, &fwd_buf, Some(&pos_buf), &inv_buf)
        .unwrap();
    enc.finish().unwrap();
    let got_bad = read_f32_vec(&inv_buf, elems);
    let err_bad = max_abs_diff_f64(&got_bad, &src_f64);
    assert!(
        err_bad > 0.5,
        "negative control failed: forward(forward(x)) unexpectedly matched x (err={err_bad})"
    );
}

// ---------------------------------------------------------------------------
// Test 3: Ratio-2 Gated Softmax KV Compressor (+ Incremental Odd-Token Carry)
// ---------------------------------------------------------------------------

#[test]
fn kv_compress_ratio2_gated_softmax_and_odd_carry_match_fp64() {
    let dev = open_test_device();
    let head_dim = 512usize;
    let rotary_dim = 64usize;
    let comp_row_stride = head_dim + 128; // simulates [comp(512) | ik(128)] cache layout
    let total_tokens = 8usize;
    let eps = 1.0e-20f32;
    let freq_scale = 1.0f32 / 32.0f32;
    let yarn_cfg = YarnRopeConfig::yarn(
        100_000.0,
        freq_scale,
        1.0,
        yarn_cancel_mscale_attn_factor(freq_scale, 1.0),
        32.0,
        1.0,
        4096,
    );

    let raw_all = prng_f32(total_tokens * head_dim, 0xC0DE1, 1.2);
    let gate_all = prng_f32(total_tokens * head_dim, 0xC0DE2, 3.0);
    let norm_w = prng_f32(head_dim, 0xC0DE3, 1.0);
    let norm_w_buf = dev.buffer_from_bytes(&f32_bytes(&norm_w)).unwrap();

    let (ref_normed, ref_roped) = cpu_kv_compress_pool2_f64(
        &raw_all,
        &gate_all,
        &norm_w,
        total_tokens,
        head_dim,
        rotary_dim,
        0,
        f64::from(eps),
        yarn_cfg,
    );

    // Incremental odd-token chunks: [1, 1, 3, 2, 1] summing to 8 tokens!
    // Exercises: (0 carry + 1 -> 0 pairs + save carry), (1 carry + 1 -> 1 pair, no carry),
    // (0 carry + 3 -> 1 pair + save carry), (1 carry + 2 -> 1 pair + save carry),
    // (1 carry + 1 -> 1 pair, no carry).
    let chunks = [1usize, 1, 3, 2, 1];
    let carry_kv_buf = dev.buffer(head_dim * 4).unwrap();
    let carry_score_buf = dev.buffer(head_dim * 4).unwrap();
    let comp_kv_f32_buf = dev.buffer(4 * comp_row_stride * 4).unwrap();
    let comp_kv_f16_buf = dev.buffer(4 * comp_row_stride * 2).unwrap();

    let mut collected_normed = Vec::new();
    let mut tok_cursor = 0usize;
    let mut pair_cursor = 0usize;
    let mut has_carry = false;

    for &chunk_len in &chunks {
        let raw_slice = &raw_all[tok_cursor * head_dim..(tok_cursor + chunk_len) * head_dim];
        let gate_slice = &gate_all[tok_cursor * head_dim..(tok_cursor + chunk_len) * head_dim];
        let raw_buf = dev.buffer_from_bytes(&f32_bytes(raw_slice)).unwrap();
        let gate_buf = dev.buffer_from_bytes(&f32_bytes(gate_slice)).unwrap();

        let shape = KvCompressPool2Shape::new(
            chunk_len,
            head_dim,
            rotary_dim,
            has_carry,
            pair_cursor * 2,
            pair_cursor,
            comp_row_stride,
            eps,
            yarn_cfg,
        )
        .unwrap();
        let npairs = shape.num_pairs();
        let normed_out = dev.buffer(npairs.max(1) * head_dim * 4).unwrap();

        // Run F32 KV output path on a copy of carry buffers first for F16 parity too
        let mut carry_kv_f16_copy = dev.buffer(head_dim * 4).unwrap();
        let mut carry_score_f16_copy = dev.buffer(head_dim * 4).unwrap();
        let prev_ckv = read_f32_vec(&carry_kv_buf, head_dim);
        let prev_csc = read_f32_vec(&carry_score_buf, head_dim);
        carry_kv_f16_copy
            .write_bytes(&f32_bytes(&prev_ckv))
            .unwrap();
        carry_score_f16_copy
            .write_bytes(&f32_bytes(&prev_csc))
            .unwrap();

        let enc = dev.encode().unwrap();
        encode_kv_compress_gated_pool2(
            &enc,
            shape,
            &raw_buf,
            &gate_buf,
            &carry_kv_buf,
            &carry_score_buf,
            &norm_w_buf,
            &normed_out,
            Some((&comp_kv_f32_buf, HybridKvDtype::F32)),
        )
        .unwrap();
        encode_kv_compress_gated_pool2(
            &enc,
            shape,
            &raw_buf,
            &gate_buf,
            &carry_kv_f16_copy,
            &carry_score_f16_copy,
            &norm_w_buf,
            &normed_out,
            Some((&comp_kv_f16_buf, HybridKvDtype::F16)),
        )
        .unwrap();
        enc.finish().unwrap();

        if npairs > 0 {
            collected_normed.extend_from_slice(&read_f32_vec(&normed_out, npairs * head_dim));
        }
        has_carry = shape.has_tail_carry();
        pair_cursor += npairs;
        tok_cursor += chunk_len;
    }

    assert!(!has_carry);
    assert_eq!(pair_cursor, 4);
    assert_eq!(collected_normed.len(), 4 * head_dim);

    let err_normed = max_abs_diff_f64(&collected_normed, &ref_normed);
    assert!(
        err_normed < 1.0e-5,
        "ratio-2 KV compressor pre-RoPE normed parity failed: max_abs={err_normed}"
    );

    let kv_f32_all = read_f32_vec(&comp_kv_f32_buf, 4 * comp_row_stride);
    let kv_f16_all = read_u16_vec(&comp_kv_f16_buf, 4 * comp_row_stride);
    for j in 0..4 {
        let got_f32 = &kv_f32_all[j * comp_row_stride..j * comp_row_stride + head_dim];
        let got_f16: Vec<f32> = kv_f16_all[j * comp_row_stride..j * comp_row_stride + head_dim]
            .iter()
            .map(|&h| f16_to_f32(h))
            .collect();
        let ref_slice = &ref_roped[j * head_dim..(j + 1) * head_dim];
        let e32 = max_abs_diff_f64(got_f32, ref_slice);
        let e16 = max_abs_diff_f64(&got_f16, ref_slice);
        assert!(e32 < 1.0e-5, "pair {j} F32 roped KV drift={e32}");
        assert!(e16 < 3.0e-3, "pair {j} F16 roped KV drift={e16}");
    }
}

// ---------------------------------------------------------------------------
// Test 4: Hybrid SWA-128 + Shared Compressed KV + K == V + FP32 Sinks
//         + Post-MHA Inverse-RoPE + Grouped o_lora + [T, G, D] Transpose
// ---------------------------------------------------------------------------

#[test]
fn hybrid_swa128_compressed_kv_sinks_derope_and_grouped_linear_match_fp64() {
    let dev = open_test_device();
    let num_heads = 16usize;
    let head_dim = 256usize;
    let rotary_dim = 64usize;
    let sliding_window = 128usize;
    let raw_ring_capacity = 128usize;
    let comp_row_stride = head_dim + 128; // strided [comp | ik]
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let max_pos = 620usize;
    let max_comp_r1 = max_pos + 1;
    let max_comp_r2 = max_pos.div_ceil(2);

    // Build deterministic post-RoPE raw ring & compressed caches (both F32 and F16).
    let raw_full_f32 = prng_f32((max_pos + 1) * head_dim, 0xBEEF1, 0.7);
    let comp_r2_f32 = prng_f32(max_comp_r2 * comp_row_stride, 0xBEEF2, 0.7);
    let comp_r1_f32 = prng_f32(max_comp_r1 * comp_row_stride, 0xBEEF3, 0.7);

    let comp_r2_f64: Vec<f64> = comp_r2_f32.iter().map(|&v| f64::from(v)).collect();
    let comp_r1_f64: Vec<f64> = comp_r1_f32.iter().map(|&v| f64::from(v)).collect();

    let comp_r2_buf = dev.buffer_from_bytes(&f32_bytes(&comp_r2_f32)).unwrap();
    let comp_r1_buf = dev.buffer_from_bytes(&f32_bytes(&comp_r1_f32)).unwrap();

    let comp_r2_f16: Vec<u16> = comp_r2_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
    let comp_r2_f16_f64: Vec<f64> = comp_r2_f16
        .iter()
        .map(|&h| f64::from(f16_to_f32(h)))
        .collect();
    let comp_r2_f16_buf = dev.buffer_from_bytes(&u16_bytes(&comp_r2_f16)).unwrap();

    let sinks = prng_f32(num_heads, 0xBEEF4, 2.0);
    let sinks_buf = dev.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();

    let freq_scale = 1.0f32 / 32.0f32;
    let yarn_cfg = YarnRopeConfig::yarn(
        100_000.0,
        freq_scale,
        1.0,
        yarn_cancel_mscale_attn_factor(freq_scale, 1.0),
        32.0,
        1.0,
        4096,
    );

    // 4A. Single-token decode (M = 1) sweep across pos = 0, 1, 127, 128, 129, 256, 600
    for &pos in &[0usize, 1, 127, 128, 129, 256, 600] {
        // Populate ring buffer for logical positions [max(0, pos+1-128) ..= pos]
        let mut ring_f32 = vec![0.0f32; raw_ring_capacity * head_dim];
        let raw_start = (pos + 1).saturating_sub(sliding_window);
        for p in raw_start..=pos {
            let slot = p % raw_ring_capacity;
            ring_f32[slot * head_dim..(slot + 1) * head_dim]
                .copy_from_slice(&raw_full_f32[p * head_dim..(p + 1) * head_dim]);
        }
        let ring_f64: Vec<f64> = ring_f32.iter().map(|&v| f64::from(v)).collect();
        let ring_buf = dev.buffer_from_bytes(&f32_bytes(&ring_f32)).unwrap();

        let ring_f16: Vec<u16> = ring_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
        let ring_f16_f64: Vec<f64> = ring_f16.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
        let ring_f16_buf = dev.buffer_from_bytes(&u16_bytes(&ring_f16)).unwrap();

        let q_f32 = prng_f32(num_heads * head_dim, 0x1000 + pos as u64, 0.8);
        let q_buf = dev.buffer_from_bytes(&f32_bytes(&q_f32)).unwrap();
        let out_buf = dev.buffer(num_heads * head_dim * 4).unwrap();
        let derope_buf = dev.buffer(num_heads * head_dim * 4).unwrap();

        let shape = HybridKvAttnShape::new(
            1,
            num_heads,
            head_dim,
            pos,
            sliding_window,
            raw_ring_capacity,
            head_dim,
            scale,
        )
        .unwrap();

        // Mode 0: SWA-only (L0-1)
        let enc = dev.encode().unwrap();
        encode_hybrid_kv_attn(
            &enc,
            shape,
            HybridKvDtype::F32,
            HybridKvAttnMode::SwaOnly,
            &q_buf,
            &ring_buf,
            &sinks_buf,
            None,
            &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_swa = read_f32_vec(&out_buf, num_heads * head_dim);
        let ref_swa = cpu_hybrid_kv_attn_f64(
            &q_f32,
            &ring_f64,
            raw_ring_capacity,
            head_dim,
            None,
            None,
            &sinks,
            &[pos as i32],
            num_heads,
            head_dim,
            sliding_window,
            f64::from(scale),
        );
        let e_swa = max_abs_diff_f64(&got_swa, &ref_swa);
        assert!(e_swa < 1.0e-5, "M=1 SWA-only pos={pos} drift={e_swa}");

        // Mode 1: Simultaneous SWA-128 + Dense ratio=2 compressed KV + post-MHA inverse-RoPE (F32 & F16 KV)
        let derope_shape = TrailingYarnRopeShape::contiguous(
            1, num_heads, head_dim, rotary_dim, pos, true, yarn_cfg,
        )
        .unwrap();
        let enc = dev.encode().unwrap();
        encode_hybrid_kv_attn(
            &enc,
            shape,
            HybridKvDtype::F32,
            HybridKvAttnMode::SwaPlusDenseComp {
                comp_kv: &comp_r2_buf,
                compress_ratio: 2,
                comp_capacity: max_comp_r2,
                comp_row_stride,
            },
            &q_buf,
            &ring_buf,
            &sinks_buf,
            None,
            &out_buf,
        )
        .unwrap();
        encode_rope_trailing_yarn_f32(&enc, derope_shape, &out_buf, None, &derope_buf).unwrap();
        enc.finish().unwrap();
        let got_r2 = read_f32_vec(&derope_buf, num_heads * head_dim);
        let ref_r2_mha = cpu_hybrid_kv_attn_f64(
            &q_f32,
            &ring_f64,
            raw_ring_capacity,
            head_dim,
            Some((&comp_r2_f64, 2, comp_row_stride)),
            None,
            &sinks,
            &[pos as i32],
            num_heads,
            head_dim,
            sliding_window,
            f64::from(scale),
        );
        let ref_r2_derope = cpu_rope_trailing_yarn_f64(
            &ref_r2_mha,
            1,
            num_heads,
            head_dim,
            rotary_dim,
            &[pos as i32],
            yarn_cfg,
            true,
        );
        let e_r2 = max_abs_diff_f64(&got_r2, &ref_r2_derope);
        assert!(
            e_r2 < 1.0e-5,
            "M=1 SWA+DenseComp(r=2)+derope pos={pos} drift={e_r2}"
        );

        // FP16 KV cache parity for Mode 1
        let enc = dev.encode().unwrap();
        encode_hybrid_kv_attn(
            &enc,
            shape,
            HybridKvDtype::F16,
            HybridKvAttnMode::SwaPlusDenseComp {
                comp_kv: &comp_r2_f16_buf,
                compress_ratio: 2,
                comp_capacity: max_comp_r2,
                comp_row_stride,
            },
            &q_buf,
            &ring_f16_buf,
            &sinks_buf,
            None,
            &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_r2_f16 = read_f32_vec(&out_buf, num_heads * head_dim);
        let ref_r2_f16 = cpu_hybrid_kv_attn_f64(
            &q_f32,
            &ring_f16_f64,
            raw_ring_capacity,
            head_dim,
            Some((&comp_r2_f16_f64, 2, comp_row_stride)),
            None,
            &sinks,
            &[pos as i32],
            num_heads,
            head_dim,
            sliding_window,
            f64::from(scale),
        );
        let e_r2_f16 = max_abs_diff_f64(&got_r2_f16, &ref_r2_f16);
        assert!(
            e_r2_f16 < 1.0e-5,
            "M=1 SWA+DenseComp(r=2) F16 KV pos={pos} drift={e_r2_f16}"
        );

        // Mode 2: Simultaneous SWA-128 + Sparse ratio=1 compressed KV (top-512 when pos >= 512)
        let n_vis = pos + 1;
        let top_k = 512usize;
        let k_sel = n_vis.min(top_k);
        let mut sel_indices = vec![-1i32; top_k];
        if n_vis <= top_k {
            for (i, dst) in sel_indices.iter_mut().enumerate().take(n_vis) {
                *dst = i as i32;
            }
        } else {
            // Pick 512 deterministic ascending indices in 0..n_vis (spanning start, middle, newest)
            let mut picked = Vec::with_capacity(top_k);
            for i in 0..top_k {
                picked.push(((i * n_vis) / top_k) as i32);
            }
            sel_indices.copy_from_slice(&picked);
        }
        let sel_counts = vec![k_sel as i32];
        let sel_idx_buf = dev.buffer_from_bytes(&i32_bytes(&sel_indices)).unwrap();
        let sel_cnt_buf = dev.buffer_from_bytes(&i32_bytes(&sel_counts)).unwrap();

        let enc = dev.encode().unwrap();
        encode_hybrid_kv_attn(
            &enc,
            shape,
            HybridKvDtype::F32,
            HybridKvAttnMode::SwaPlusSparseComp {
                comp_kv: &comp_r1_buf,
                compress_ratio: 1,
                comp_capacity: max_comp_r1,
                comp_row_stride,
                sel_indices: &sel_idx_buf,
                sel_counts: &sel_cnt_buf,
                sel_stride: top_k,
            },
            &q_buf,
            &ring_buf,
            &sinks_buf,
            None,
            &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_r1 = read_f32_vec(&out_buf, num_heads * head_dim);
        let ref_r1 = cpu_hybrid_kv_attn_f64(
            &q_f32,
            &ring_f64,
            raw_ring_capacity,
            head_dim,
            Some((&comp_r1_f64, 1, comp_row_stride)),
            Some((&sel_indices, &sel_counts, top_k)),
            &sinks,
            &[pos as i32],
            num_heads,
            head_dim,
            sliding_window,
            f64::from(scale),
        );
        let e_r1 = max_abs_diff_f64(&got_r1, &ref_r1);
        assert!(
            e_r1 < 1.0e-5,
            "M=1 SWA+SparseComp(r=1, top-512) pos={pos} drift={e_r1}"
        );
    }

    // 4B. Batched M = 16 prefill crossing the SWA-128 & ratio=2 boundaries (p0 = 120..135)
    let m_batch = 16usize;
    let p0_batch = 120usize;
    let raw_full_f64: Vec<f64> = raw_full_f32.iter().map(|&v| f64::from(v)).collect();
    let raw_linear_buf = dev.buffer_from_bytes(&f32_bytes(&raw_full_f32)).unwrap();
    let q_batch = prng_f32(m_batch * num_heads * head_dim, 0xB16, 0.8);
    let q_batch_buf = dev.buffer_from_bytes(&f32_bytes(&q_batch)).unwrap();
    let out_batch_buf = dev.buffer(m_batch * num_heads * head_dim * 4).unwrap();
    let derope_batch_buf = dev.buffer(m_batch * num_heads * head_dim * 4).unwrap();
    let batch_pos: Vec<i32> = (0..m_batch).map(|t| (p0_batch + t) as i32).collect();

    let batch_shape = HybridKvAttnShape::new(
        m_batch,
        num_heads,
        head_dim,
        p0_batch,
        sliding_window,
        0, // linear non-ring raw KV cache for prefill
        head_dim,
        scale,
    )
    .unwrap();
    let derope_batch_shape = TrailingYarnRopeShape::contiguous(
        m_batch, num_heads, head_dim, rotary_dim, p0_batch, true, yarn_cfg,
    )
    .unwrap();

    let enc = dev.encode().unwrap();
    encode_hybrid_kv_attn(
        &enc,
        batch_shape,
        HybridKvDtype::F32,
        HybridKvAttnMode::SwaPlusDenseComp {
            comp_kv: &comp_r2_buf,
            compress_ratio: 2,
            comp_capacity: max_comp_r2,
            comp_row_stride,
        },
        &q_batch_buf,
        &raw_linear_buf,
        &sinks_buf,
        None,
        &out_batch_buf,
    )
    .unwrap();
    encode_rope_trailing_yarn_f32(
        &enc,
        derope_batch_shape,
        &out_batch_buf,
        None,
        &derope_batch_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_batch = read_f32_vec(&derope_batch_buf, m_batch * num_heads * head_dim);
    let ref_batch_mha = cpu_hybrid_kv_attn_f64(
        &q_batch,
        &raw_full_f64,
        0,
        head_dim,
        Some((&comp_r2_f64, 2, comp_row_stride)),
        None,
        &sinks,
        &batch_pos,
        num_heads,
        head_dim,
        sliding_window,
        f64::from(scale),
    );
    let ref_batch_derope = cpu_rope_trailing_yarn_f64(
        &ref_batch_mha,
        m_batch,
        num_heads,
        head_dim,
        rotary_dim,
        &batch_pos,
        yarn_cfg,
        true,
    );
    let e_batch = max_abs_diff_f64(&got_batch, &ref_batch_derope);
    assert!(
        e_batch < 1.0e-5,
        "M=16 batched SWA+DenseComp+derope drift={e_batch}"
    );

    // Negative control: omitting attn_sinks (-inf) must noticeably shift attention output.
    let no_sinks = vec![f32::NEG_INFINITY; num_heads];
    let no_sinks_buf = dev.buffer_from_bytes(&f32_bytes(&no_sinks)).unwrap();
    let enc = dev.encode().unwrap();
    encode_hybrid_kv_attn(
        &enc,
        batch_shape,
        HybridKvDtype::F32,
        HybridKvAttnMode::SwaPlusDenseComp {
            comp_kv: &comp_r2_buf,
            compress_ratio: 2,
            comp_capacity: max_comp_r2,
            comp_row_stride,
        },
        &q_batch_buf,
        &raw_linear_buf,
        &no_sinks_buf,
        None,
        &out_batch_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_nosink = read_f32_vec(&out_batch_buf, m_batch * num_heads * head_dim);
    let e_nosink = max_abs_diff_f64(&got_nosink, &ref_batch_mha);
    assert!(
        e_nosink > 1.0e-3,
        "negative control failed: disabling attn_sinks barely changed output (err={e_nosink})"
    );

    // 4C. Grouped output linear (o_groups = 8, FP32/FP16/BF16) + [T, G, D] <-> [G, T, D] transpose
    let o_groups = 8usize;
    let group_in_dim = (num_heads * head_dim) / o_groups; // 512
    let o_lora_rank = 64usize;
    let gl_shape = GroupedLinearShape::new(m_batch, o_groups, group_in_dim, o_lora_rank).unwrap();

    let w_f32 = prng_f32(o_groups * o_lora_rank * group_in_dim, 0x6700, 0.15);
    let w_f16: Vec<u16> = w_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
    let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();

    let w_f32_buf = dev.buffer_from_bytes(&f32_bytes(&w_f32)).unwrap();
    let w_f16_buf = dev.buffer_from_bytes(&u16_bytes(&w_f16)).unwrap();
    let w_bf16_buf = dev.buffer_from_bytes(&u16_bytes(&w_bf16)).unwrap();

    let out_gl_f32 = dev.buffer(m_batch * o_groups * o_lora_rank * 4).unwrap();
    let out_gl_f16 = dev.buffer(m_batch * o_groups * o_lora_rank * 4).unwrap();
    let out_gl_bf16 = dev.buffer(m_batch * o_groups * o_lora_rank * 4).unwrap();

    let enc = dev.encode().unwrap();
    encode_grouped_linear(
        &enc,
        gl_shape,
        GroupedLinearWeightDtype::F32,
        &derope_batch_buf,
        &w_f32_buf,
        &out_gl_f32,
    )
    .unwrap();
    encode_grouped_linear(
        &enc,
        gl_shape,
        GroupedLinearWeightDtype::F16,
        &derope_batch_buf,
        &w_f16_buf,
        &out_gl_f16,
    )
    .unwrap();
    encode_grouped_linear(
        &enc,
        gl_shape,
        GroupedLinearWeightDtype::Bf16,
        &derope_batch_buf,
        &w_bf16_buf,
        &out_gl_bf16,
    )
    .unwrap();
    enc.finish().unwrap();

    let ref_gl = |w_vals: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0f64; m_batch * o_groups * o_lora_rank];
        for t in 0..m_batch {
            for g in 0..o_groups {
                for o in 0..o_lora_rank {
                    let mut sum = 0.0f64;
                    for k in 0..group_in_dim {
                        let xv = f64::from(got_batch[(t * o_groups + g) * group_in_dim + k]);
                        let wv = w_vals[(g * o_lora_rank + o) * group_in_dim + k];
                        sum += xv * wv;
                    }
                    out[(t * o_groups + g) * o_lora_rank + o] = sum;
                }
            }
        }
        out
    };

    let w_f32_f64: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
    let w_f16_f64: Vec<f64> = w_f16.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
    let w_bf16_f64: Vec<f64> = w_bf16.iter().map(|&b| f64::from(bf16_to_f32(b))).collect();

    assert!(
        max_abs_diff_f64(
            &read_f32_vec(&out_gl_f32, m_batch * o_groups * o_lora_rank),
            &ref_gl(&w_f32_f64)
        ) < 1.0e-4
    );
    assert!(
        max_abs_diff_f64(
            &read_f32_vec(&out_gl_f16, m_batch * o_groups * o_lora_rank),
            &ref_gl(&w_f16_f64)
        ) < 1.0e-4
    );
    assert!(
        max_abs_diff_f64(
            &read_f32_vec(&out_gl_bf16, m_batch * o_groups * o_lora_rank),
            &ref_gl(&w_bf16_f64)
        ) < 1.0e-4
    );

    // Transpose round-trip [T, G, D] -> [G, T, D] -> [T, G, D]
    let gtd_buf = dev.buffer(m_batch * o_groups * group_in_dim * 4).unwrap();
    let tgd_rt_buf = dev.buffer(m_batch * o_groups * group_in_dim * 4).unwrap();
    let enc = dev.encode().unwrap();
    encode_transpose_tgd_to_gtd_f32(
        &enc,
        m_batch,
        o_groups,
        group_in_dim,
        &derope_batch_buf,
        &gtd_buf,
    )
    .unwrap();
    encode_transpose_gtd_to_tgd_f32(&enc, m_batch, o_groups, group_in_dim, &gtd_buf, &tgd_rt_buf)
        .unwrap();
    enc.finish().unwrap();
    let got_gtd = read_f32_vec(&gtd_buf, m_batch * o_groups * group_in_dim);
    let got_rt = read_f32_vec(&tgd_rt_buf, m_batch * o_groups * group_in_dim);
    assert_eq!(got_rt, got_batch, "transpose round-trip must be bit-exact");
    for t in 0..m_batch {
        for g in 0..o_groups {
            for d in 0..group_in_dim {
                assert_eq!(
                    got_gtd[(g * m_batch + t) * group_in_dim + d],
                    got_batch[(t * o_groups + g) * group_in_dim + d]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 5: Zero-CPU-Sync Two-Level GPU DSA (L20 cand_pin + L24 consumer + ±0.0f)
// ---------------------------------------------------------------------------

#[test]
fn twolevel_gpu_dsa_cand_pin_consumer_topk_and_signed_zero_ties_match_fp64() {
    let dev = open_test_device();
    let tokens = 4usize;
    let num_heads = 16usize;
    let key_dim = 128usize;
    let block_size = 8usize;
    let top_k_blocks = 80usize; // selects 80 * 8 = 640 candidates out of n_comp = 1027 (129 blocks)
    let fine_top_k = 512usize;
    let n_comp = 1027usize; // 128 full blocks + 1 partial block of 3 tokens (1024, 1025, 1026)
    let max_blocks = n_comp.div_ceil(block_size); // 129
    let ik_col_offset = 512usize; // concatenated [comp(512) | ik(128)] cache!
    let ik_row_stride = ik_col_offset + key_dim;

    // Explicit positions including a non-multiple-of-8 partial newest block!
    let positions = vec![600i32, 800, 1025, 1026];
    let pos_buf = dev.buffer_from_bytes(&i32_bytes(&positions)).unwrap();

    let iq_l20 = prng_f32(tokens * num_heads * key_dim, 0xD5A1, 0.5);
    let iw_l20 = prng_f32(tokens * num_heads, 0xD5A2, 0.3);
    let iq_l24 = prng_f32(tokens * num_heads * key_dim, 0xD5A3, 0.5);
    let iw_l24 = prng_f32(tokens * num_heads, 0xD5A4, 0.3);

    let mut ik_cache_f32 = prng_f32(n_comp * ik_row_stride, 0xD5A5, 0.5);
    // Deliberately zero out the newest partial block tokens so their raw score is 0.0
    // (much lower than other blocks), testing that cand_pin = +1e30f GUARANTEES survival!
    for tok_idx in [599usize, 600, 799, 800, 1024, 1025, 1026] {
        for d in 0..key_dim {
            ik_cache_f32[tok_idx * ik_row_stride + ik_col_offset + d] = 0.0;
        }
    }
    let ik_cache_f16: Vec<u16> = ik_cache_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
    let ik_cache_f16_f64: Vec<f64> = ik_cache_f16
        .iter()
        .map(|&h| f64::from(f16_to_f32(h)))
        .collect();

    let iq_l20_buf = dev.buffer_from_bytes(&f32_bytes(&iq_l20)).unwrap();
    let iw_l20_buf = dev.buffer_from_bytes(&f32_bytes(&iw_l20)).unwrap();
    let iq_l24_buf = dev.buffer_from_bytes(&f32_bytes(&iq_l24)).unwrap();
    let iw_l24_buf = dev.buffer_from_bytes(&f32_bytes(&iw_l24)).unwrap();
    let ik_f16_buf = dev.buffer_from_bytes(&u16_bytes(&ik_cache_f16)).unwrap();

    let scores_l20_buf = dev.buffer(tokens * n_comp * 4).unwrap();
    let bscores_buf = dev.buffer(tokens * max_blocks * 4).unwrap();
    let cand_blocks_buf = dev.buffer(tokens * top_k_blocks * 4).unwrap();
    let cand_counts_buf = dev.buffer(tokens * 4).unwrap();
    let l20_sel_buf = dev.buffer(tokens * fine_top_k * 4).unwrap();
    let l20_cnt_buf = dev.buffer(tokens * 4).unwrap();

    let cand_stride = top_k_blocks * block_size;
    let cand_scores_buf = dev.buffer(tokens * cand_stride * 4).unwrap();
    let cand_tids_buf = dev.buffer(tokens * cand_stride * 4).unwrap();
    let l24_sel_buf = dev.buffer(tokens * fine_top_k * 4).unwrap();
    let l24_cnt_buf = dev.buffer(tokens * 4).unwrap();

    let score_shape = DsaTwoLevelScoreShape::new(
        tokens,
        num_heads,
        key_dim,
        0,
        1,
        n_comp,
        ik_row_stride,
        ik_col_offset,
        n_comp,
    )
    .unwrap();
    let blk_shape = DsaTwoLevelBlockTopkShape::new(
        tokens,
        0,
        1,
        n_comp,
        n_comp,
        block_size,
        top_k_blocks,
        max_blocks,
        top_k_blocks,
    )
    .unwrap();
    let fine_shape =
        DsaTwoLevelFineTopkShape::new(tokens, 0, 1, n_comp, n_comp, fine_top_k, fine_top_k)
            .unwrap();
    let l24_score_shape = DsaTwoLevelScoreCandShape::new(
        tokens,
        num_heads,
        key_dim,
        0,
        1,
        n_comp,
        ik_row_stride,
        ik_col_offset,
        block_size,
        top_k_blocks,
        top_k_blocks,
        cand_stride,
    )
    .unwrap();
    let l24_sel_shape =
        DsaTwoLevelSelectCandShape::new(tokens, block_size, cand_stride, fine_top_k, fine_top_k)
            .unwrap();

    // Entire L20 + L24 pipeline in ONE command buffer (ZERO CPU sync)!
    let enc = dev.encode().unwrap();
    encode_dsa_twolevel_score(
        &enc,
        score_shape,
        DsaKeyDtype::F16,
        &iq_l20_buf,
        &iw_l20_buf,
        &ik_f16_buf,
        Some(&pos_buf),
        &scores_l20_buf,
    )
    .unwrap();
    encode_dsa_twolevel_block_topk(
        &enc,
        blk_shape,
        &scores_l20_buf,
        Some(&pos_buf),
        &bscores_buf,
        &cand_blocks_buf,
        &cand_counts_buf,
    )
    .unwrap();
    encode_dsa_twolevel_fine_topk(
        &enc,
        fine_shape,
        &scores_l20_buf,
        Some(&pos_buf),
        &l20_sel_buf,
        &l20_cnt_buf,
    )
    .unwrap();
    encode_dsa_twolevel_score_candidates(
        &enc,
        l24_score_shape,
        DsaKeyDtype::F16,
        &iq_l24_buf,
        &iw_l24_buf,
        &ik_f16_buf,
        &cand_blocks_buf,
        &cand_counts_buf,
        Some(&pos_buf),
        &cand_scores_buf,
        &cand_tids_buf,
    )
    .unwrap();
    encode_dsa_twolevel_select_candidates(
        &enc,
        l24_sel_shape,
        &cand_scores_buf,
        &cand_tids_buf,
        &cand_counts_buf,
        &l24_sel_buf,
        &l24_cnt_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_scores_l20 = read_f32_vec(&scores_l20_buf, tokens * n_comp);
    let got_bscores = read_f32_vec(&bscores_buf, tokens * max_blocks);
    let got_cblocks = read_i32_vec(&cand_blocks_buf, tokens * top_k_blocks);
    let got_ccounts = read_i32_vec(&cand_counts_buf, tokens);
    let got_l20_sel = read_i32_vec(&l20_sel_buf, tokens * fine_top_k);
    let got_l20_cnt = read_i32_vec(&l20_cnt_buf, tokens);
    let got_l24_sel = read_i32_vec(&l24_sel_buf, tokens * fine_top_k);
    let got_l24_cnt = read_i32_vec(&l24_cnt_buf, tokens);

    // FP64 CPU reference check
    for t in 0..tokens {
        let n_vis = (positions[t] as usize + 1).min(n_comp);
        let n_vis_blk = n_vis.div_ceil(block_size);
        let pin_blk = (n_vis - 1) / block_size;

        // Verify L20 score parity
        for j in 0..n_vis {
            let mut total = 0.0f64;
            for h in 0..num_heads {
                let mut dot = 0.0f64;
                for d in 0..key_dim {
                    let qv = f64::from(iq_l20[(t * num_heads + h) * key_dim + d]);
                    let kv = ik_cache_f16_f64[j * ik_row_stride + ik_col_offset + d];
                    dot += qv * kv;
                }
                total += dot.max(0.0) * f64::from(iw_l20[t * num_heads + h]);
            }
            let got = got_scores_l20[t * n_comp + j];
            assert!(
                (f64::from(got) - total).abs() < 1.0e-4,
                "L20 score mismatch t={t} j={j}: got={got}, ref={total}"
            );
        }
        for j in n_vis..n_comp {
            assert_eq!(got_scores_l20[t * n_comp + j], f32::NEG_INFINITY);
        }

        // Verify cand_pin = +1e30f on newest partial block and survival in cand_blocks!
        let gpu_pinned_score = got_bscores[t * max_blocks + pin_blk];
        assert!(
            gpu_pinned_score >= DEFAULT_DSA_CAND_PIN * 0.5,
            "t={t} newest partial block {pin_blk} missing cand_pin: got={gpu_pinned_score}"
        );
        let expected_cc = n_vis_blk.min(top_k_blocks);
        assert_eq!(got_ccounts[t] as usize, expected_cc);
        let gpu_cb = &got_cblocks[t * top_k_blocks..t * top_k_blocks + expected_cc];
        assert!(
            gpu_cb.windows(2).all(|w| w[0] < w[1]),
            "cand_blocks must be strictly ascending"
        );
        assert!(
            gpu_cb.contains(&(pin_blk as i32)),
            "cand_pin failed: newest partial block {pin_blk} not in cand_blocks"
        );

        // Verify exact block top-K match against GPU's block_scores
        let ref_cb = cpu_topk_sorted_f32(
            &got_bscores[t * max_blocks..t * max_blocks + n_vis_blk],
            top_k_blocks,
        );
        assert_eq!(gpu_cb, ref_cb.as_slice(), "L20 cand_blocks mismatch t={t}");

        // Verify L20 fine top-512 exact match
        let expected_l20 = n_vis.min(fine_top_k);
        assert_eq!(got_l20_cnt[t] as usize, expected_l20);
        let gpu_l20 = &got_l20_sel[t * fine_top_k..t * fine_top_k + expected_l20];
        let ref_l20 =
            cpu_topk_sorted_f32(&got_scores_l20[t * n_comp..t * n_comp + n_vis], fine_top_k);
        assert_eq!(
            gpu_l20,
            ref_l20.as_slice(),
            "L20 fine top-512 mismatch t={t}"
        );

        // Verify L24 consumer scoring & fine top-512 over ONLY L20's candidate blocks!
        let mut l24_cand_pairs: Vec<(i32, f32)> = Vec::new();
        for &blk in gpu_cb {
            for u in 0..block_size {
                let tok_j = (blk as usize) * block_size + u;
                if tok_j < n_vis {
                    let mut total = 0.0f64;
                    for h in 0..num_heads {
                        let mut dot = 0.0f64;
                        for d in 0..key_dim {
                            let qv = f64::from(iq_l24[(t * num_heads + h) * key_dim + d]);
                            let kv = ik_cache_f16_f64[tok_j * ik_row_stride + ik_col_offset + d];
                            dot += qv * kv;
                        }
                        total += dot.max(0.0) * f64::from(iw_l24[t * num_heads + h]);
                    }
                    l24_cand_pairs.push((tok_j as i32, total as f32));
                }
            }
        }
        l24_cand_pairs.sort_by(|&(ia, sa), &(ib, sb)| {
            let na = if sa == 0.0 { 0.0 } else { sa };
            let nb = if sb == 0.0 { 0.0 } else { sb };
            nb.total_cmp(&na).then_with(|| ia.cmp(&ib))
        });
        let expected_l24_cnt = l24_cand_pairs.len().min(fine_top_k);
        assert_eq!(got_l24_cnt[t] as usize, expected_l24_cnt);
        let gpu_l24 = &got_l24_sel[t * fine_top_k..t * fine_top_k + expected_l24_cnt];
        assert!(
            gpu_l24.windows(2).all(|w| w[0] < w[1]),
            "L24 selected token IDs must be strictly ascending"
        );
        // Verify every L24 selected token belongs to one of L20's candidate blocks!
        for &tid in gpu_l24 {
            assert!(
                gpu_cb.contains(&(tid / block_size as i32)),
                "L24 selected token {tid} outside L20 candidate blocks"
            );
        }
        let mut ref_l24: Vec<i32> = l24_cand_pairs
            .iter()
            .take(expected_l24_cnt)
            .map(|&(id, _)| id)
            .collect();
        ref_l24.sort_unstable();
        assert_eq!(
            gpu_l24,
            ref_l24.as_slice(),
            "L24 candidate-restricted fine top-512 mismatch t={t}"
        );
    }

    // Signed-zero `-0.0f` / `+0.0f` radix tie-break safety across fine top-K, block top-K, and candidate select!
    let n_tie = 600usize;
    let k_tie = 512usize;
    let mut tie_scores = vec![0.0f32; n_tie];
    for (i, s) in tie_scores.iter_mut().enumerate() {
        if i < 100 {
            *s = 10.0 + (i as f32) * 0.01; // strict winners
        } else if i % 2 == 0 {
            *s = -0.0f32; // IEEE 0x8000_0000
        } else {
            *s = 0.0f32; // IEEE 0x0000_0000
        }
    }
    let tie_scores_buf = dev.buffer_from_bytes(&f32_bytes(&tie_scores)).unwrap();
    let tie_sel_buf = dev.buffer(k_tie * 4).unwrap();
    let tie_cnt_buf = dev.buffer(4).unwrap();
    let tie_fine_shape =
        DsaTwoLevelFineTopkShape::new(1, n_tie - 1, 1, n_tie, n_tie, k_tie, k_tie).unwrap();

    // Also test candidate select with alternating -0.0f / +0.0f and -1 padded tail
    let cand_tie_tids: Vec<i32> = (0..608)
        .map(|i| if i < n_tie { (i * 2) as i32 } else { -1 })
        .collect();
    let mut cand_tie_scores = tie_scores.clone();
    cand_tie_scores.resize(608, f32::NEG_INFINITY);
    let cand_tie_scores_buf = dev.buffer_from_bytes(&f32_bytes(&cand_tie_scores)).unwrap();
    let cand_tie_tids_buf = dev.buffer_from_bytes(&i32_bytes(&cand_tie_tids)).unwrap();
    let cand_tie_blk_cnt = dev.buffer_from_bytes(&i32_bytes(&[76i32])).unwrap();
    let cand_tie_sel_buf = dev.buffer(k_tie * 4).unwrap();
    let cand_tie_cnt_buf = dev.buffer(4).unwrap();
    let cand_tie_shape = DsaTwoLevelSelectCandShape::new(1, 8, 608, k_tie, k_tie).unwrap();

    let enc = dev.encode().unwrap();
    encode_dsa_twolevel_fine_topk(
        &enc,
        tie_fine_shape,
        &tie_scores_buf,
        None,
        &tie_sel_buf,
        &tie_cnt_buf,
    )
    .unwrap();
    encode_dsa_twolevel_select_candidates(
        &enc,
        cand_tie_shape,
        &cand_tie_scores_buf,
        &cand_tie_tids_buf,
        &cand_tie_blk_cnt,
        &cand_tie_sel_buf,
        &cand_tie_cnt_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_tie = read_i32_vec(&tie_sel_buf, k_tie);
    let expected_tie: Vec<i32> = (0..k_tie as i32).collect();
    assert_eq!(
        got_tie, expected_tie,
        "-0.0f/+0.0f tie-break failed in dsa_twolevel_fine_topk_i32 (must pick lowest indices 0..512)"
    );
    let got_cand_tie = read_i32_vec(&cand_tie_sel_buf, k_tie);
    let expected_cand_tie: Vec<i32> = (0..k_tie as i32).map(|i| i * 2).collect();
    assert_eq!(
        got_cand_tie, expected_cand_tie,
        "-0.0f/+0.0f tie-break failed in dsa_twolevel_select_candidates_i32"
    );

    // Negative control: disabling cand_pin on scores where newest partial block is lowest (-100.0)
    // must NOT select the newest partial block!
    let mut neg_scores = vec![10.0f32; n_comp];
    for s in neg_scores.iter_mut().take(n_comp).skip(1024) {
        *s = -100.0f32;
    }
    let neg_scores_buf = dev.buffer_from_bytes(&f32_bytes(&neg_scores)).unwrap();
    let mut no_pin_shape = DsaTwoLevelBlockTopkShape::new(
        1,
        n_comp - 1,
        1,
        n_comp,
        n_comp,
        block_size,
        top_k_blocks,
        max_blocks,
        top_k_blocks,
    )
    .unwrap();
    no_pin_shape.apply_cand_pin = false;
    let enc = dev.encode().unwrap();
    encode_dsa_twolevel_block_topk(
        &enc,
        no_pin_shape,
        &neg_scores_buf,
        None,
        &bscores_buf,
        &cand_blocks_buf,
        &cand_counts_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_nopin = read_i32_vec(&cand_blocks_buf, top_k_blocks);
    assert!(
        !got_nopin.contains(&128),
        "negative control failed: disabled cand_pin still picked -100.0 block 128"
    );
}

// ---------------------------------------------------------------------------
// Test 6: Lagged Sinkhorn-20 4-Stream mHC Matching Exact FP64 Reference
// ---------------------------------------------------------------------------

#[test]
fn lagged_sinkhorn20_mhc_kernels_match_fp64_reference() {
    let dev = open_test_device();
    let tokens = 8usize;
    let hidden_size = 259usize; // intentionally non-multiple-of-4 to test scalar tail too
    let hidden_vec4 = 512usize; // multiple-of-4 to test float4 vectorized path!

    for &h_dim in &[hidden_size, hidden_vec4] {
        // Test Sinkhorn-20 mixes with wide logits including extreme [-25, +25]
        let mut mixes = prng_f32(tokens * 24, 0x4C01 + h_dim as u64, 4.0);
        // Inject extreme logits on token 0
        for (i, slot) in mixes.iter_mut().enumerate().take(24).skip(8) {
            *slot = if i % 2 == 0 { 25.0 } else { -25.0 };
        }
        let scale = vec![0.75f32, 1.15f32, 0.95f32];
        let base = prng_f32(24, 0x4C02, 0.8);

        let mixes_buf = dev.buffer_from_bytes(&f32_bytes(&mixes)).unwrap();
        let scale_buf = dev.buffer_from_bytes(&f32_bytes(&scale)).unwrap();
        let base_buf = dev.buffer_from_bytes(&f32_bytes(&base)).unwrap();
        let pre_buf = dev.buffer(tokens * 4 * 4).unwrap();
        let post_buf = dev.buffer(tokens * 4 * 4).unwrap();
        let comb_buf = dev.buffer(tokens * 16 * 4).unwrap();

        let sink_shape = MhcSinkhornShape::new(
            tokens,
            DEFAULT_MHC_SINKHORN_ITERS,
            DEFAULT_MHC_EPS,
            DEFAULT_MHC_MAGNITUDE,
        )
        .unwrap();

        let x_init = prng_f32(tokens * IHC_NUM_STREAMS * h_dim, 0x4C03, 1.2);
        let branch = prng_f32(tokens * h_dim, 0x4C04, 1.1);
        let x_buf = dev.buffer_from_bytes(&f32_bytes(&x_init)).unwrap();
        let x_inplace_buf = dev.buffer_from_bytes(&f32_bytes(&x_init)).unwrap();
        let x_out_buf = dev.buffer(tokens * IHC_NUM_STREAMS * h_dim * 4).unwrap();
        let branch_buf = dev.buffer_from_bytes(&f32_bytes(&branch)).unwrap();
        let s0_out_buf = dev.buffer(tokens * h_dim * 4).unwrap();
        let pre_col_buf = dev.buffer(tokens * h_dim * 4).unwrap();
        let mean_buf = dev.buffer(tokens * h_dim * 4).unwrap();

        let enc = dev.encode().unwrap();
        encode_mhc_sinkhorn_mixes(
            &enc, sink_shape, &mixes_buf, &scale_buf, &base_buf, &pre_buf, &post_buf, &comb_buf,
        )
        .unwrap();
        // L0 stream-0 collapse (pre_weights = None)
        encode_mhc_pre_collapse(&enc, tokens, h_dim, &x_buf, None, &s0_out_buf).unwrap();
        // Lagged weighted collapse (pre_weights = Some)
        encode_mhc_pre_collapse(&enc, tokens, h_dim, &x_buf, Some(&pre_buf), &pre_col_buf).unwrap();
        // DSpark 4-stream mean
        encode_mhc_stream_mean(&enc, tokens, h_dim, &x_buf, &mean_buf).unwrap();
        // Post combine out-of-place AND in-place
        encode_mhc_post_combine(
            &enc,
            tokens,
            h_dim,
            &x_buf,
            &branch_buf,
            &post_buf,
            &comb_buf,
            &x_out_buf,
        )
        .unwrap();
        encode_mhc_post_combine(
            &enc,
            tokens,
            h_dim,
            &x_inplace_buf,
            &branch_buf,
            &post_buf,
            &comb_buf,
            &x_inplace_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_pre = read_f32_vec(&pre_buf, tokens * 4);
        let got_post = read_f32_vec(&post_buf, tokens * 4);
        let got_comb = read_f32_vec(&comb_buf, tokens * 16);
        let got_s0 = read_f32_vec(&s0_out_buf, tokens * h_dim);
        let got_pre_col = read_f32_vec(&pre_col_buf, tokens * h_dim);
        let got_mean = read_f32_vec(&mean_buf, tokens * h_dim);
        let got_post_oop = read_f32_vec(&x_out_buf, tokens * 4 * h_dim);
        let got_post_ip = read_f32_vec(&x_inplace_buf, tokens * 4 * h_dim);

        // In-place and out-of-place post_combine must be bit-identical!
        assert_eq!(
            got_post_oop, got_post_ip,
            "in-place vs out-of-place mHC post mismatch"
        );

        let mut ref_pre = vec![0.0f64; tokens * 4];
        let mut ref_post = vec![0.0f64; tokens * 4];
        let mut ref_comb = vec![0.0f64; tokens * 16];
        let eps64 = f64::from(DEFAULT_MHC_EPS);
        let mag64 = f64::from(DEFAULT_MHC_MAGNITUDE);
        for t in 0..tokens {
            for h in 0..4 {
                ref_pre[t * 4 + h] = sigmoid_f64(
                    f64::from(mixes[t * 24 + h]) * f64::from(scale[0]) + f64::from(base[h]),
                ) + eps64;
                ref_post[t * 4 + h] = mag64
                    * sigmoid_f64(
                        f64::from(mixes[t * 24 + 4 + h]) * f64::from(scale[1])
                            + f64::from(base[4 + h]),
                    );
            }
            let mut logits = [0.0f64; 16];
            for i in 0..16 {
                logits[i] =
                    f64::from(mixes[t * 24 + 8 + i]) * f64::from(scale[2]) + f64::from(base[8 + i]);
            }
            let ds = cpu_sinkhorn_f64(&logits, DEFAULT_MHC_SINKHORN_ITERS, eps64);
            ref_comb[t * 16..(t + 1) * 16].copy_from_slice(&ds);

            // Verify column sums (last Sinkhorn step) are ~1.0 and row sums match FP64
            for r in 0..4 {
                let rsum: f64 = (0..4)
                    .map(|c| f64::from(got_comb[t * 16 + r * 4 + c]))
                    .sum();
                let ref_rsum: f64 = (0..4).map(|c| ds[r * 4 + c]).sum();
                assert!(
                    (rsum - ref_rsum).abs() < 1.0e-5,
                    "row sum drift t={t} r={r}: got={rsum}, ref={ref_rsum}"
                );
            }
            for c in 0..4 {
                let csum: f64 = (0..4)
                    .map(|r| f64::from(got_comb[t * 16 + r * 4 + c]))
                    .sum();
                assert!((csum - 1.0).abs() < 1.0e-4, "col sum t={t} c={c} = {csum}");
            }
        }

        assert!(max_abs_diff_f64(&got_pre, &ref_pre) < 2.0e-6);
        assert!(max_abs_diff_f64(&got_post, &ref_post) < 2.0e-6);
        assert!(max_abs_diff_f64(&got_comb, &ref_comb) < 2.0e-6);

        let mut ref_s0 = vec![0.0f64; tokens * h_dim];
        let mut ref_pre_col = vec![0.0f64; tokens * h_dim];
        let mut ref_mean = vec![0.0f64; tokens * h_dim];
        let mut ref_post_out = vec![0.0f64; tokens * 4 * h_dim];
        for t in 0..tokens {
            for d in 0..h_dim {
                ref_s0[t * h_dim + d] = f64::from(x_init[t * 4 * h_dim + d]);
                let mut acc_pre = 0.0f64;
                let mut acc_mean = 0.0f64;
                for s in 0..4 {
                    let xv = f64::from(x_init[(t * 4 + s) * h_dim + d]);
                    acc_pre += xv * ref_pre[t * 4 + s];
                    acc_mean += xv * 0.25;
                }
                ref_pre_col[t * h_dim + d] = acc_pre;
                ref_mean[t * h_dim + d] = acc_mean;

                for idst in 0..4 {
                    let mut acc = f64::from(branch[t * h_dim + d]) * ref_post[t * 4 + idst];
                    for isrc in 0..4 {
                        acc += f64::from(x_init[(t * 4 + isrc) * h_dim + d])
                            * ref_comb[t * 16 + isrc * 4 + idst];
                    }
                    ref_post_out[(t * 4 + idst) * h_dim + d] = acc;
                }
            }
        }
        assert!(max_abs_diff_f64(&got_s0, &ref_s0) < 1.0e-6);
        assert!(max_abs_diff_f64(&got_pre_col, &ref_pre_col) < 5.0e-6);
        assert!(max_abs_diff_f64(&got_mean, &ref_mean) < 2.0e-6);
        assert!(max_abs_diff_f64(&got_post_oop, &ref_post_out) < 5.0e-6);
    }
}

// ---------------------------------------------------------------------------
// Test 7: 24-Head IQ4_NL Unpack & Direct Engram Gate (+ Edge Cases)
// ---------------------------------------------------------------------------

#[test]
fn iq4_nl_24head_unpack_and_direct_engram_gate_match_fp64_with_edge_cases() {
    let dev = open_test_device();

    // 7A. 24-head IQ4_NL unpack (`[T=3, 24]` rows x `144 B` = `576` blocks -> `[3, 6144]`)
    let tokens_unpack = 3usize;
    let heads = 24usize;
    let blocks_per_row = 8usize; // 8 * 32 = 256 values, 8 * 18 = 144 B
    let total_blocks = tokens_unpack * heads * blocks_per_row;
    let prefix_pad_bytes = 6usize; // non-16-byte-aligned raw_offset_bytes to verify byte-safe reads!
    let mut raw_bytes = vec![0xAAu8; prefix_pad_bytes + total_blocks * IQ4_NL_BLOCK_BYTES];
    let mut state = 0x0001_0441_u64;
    for b in 0..total_blocks {
        let off = prefix_pad_bytes + b * IQ4_NL_BLOCK_BYTES;
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let d_f32 = (((state >> 48) as i32 - 32768) as f32) * 1.0e-4;
        let d_h = f32_to_f16_rne(d_f32);
        raw_bytes[off..off + 2].copy_from_slice(&d_h.to_le_bytes());
        for j in 0..16 {
            let lo = ((b + j) & 0x0F) as u8;
            let hi = ((b * 3 + 15 - j) & 0x0F) as u8;
            raw_bytes[off + 2 + j] = lo | (hi << 4);
        }
    }
    let raw_buf = dev.buffer_from_bytes(&raw_bytes).unwrap();
    let total_vals = total_blocks * IQ4_NL_BLOCK_VALUES;
    assert_eq!(total_vals, tokens_unpack * 6144);
    let out_f32_buf = dev.buffer(total_vals * 4).unwrap();
    let out_f16_buf = dev.buffer(total_vals * 2).unwrap();

    let enc = dev.encode().unwrap();
    encode_iq4_nl_unpack_rows(
        &enc,
        total_blocks,
        Iq4NlOutDtype::F32,
        &raw_buf,
        prefix_pad_bytes,
        &out_f32_buf,
    )
    .unwrap();
    encode_iq4_nl_unpack_rows(
        &enc,
        total_blocks,
        Iq4NlOutDtype::F16,
        &raw_buf,
        prefix_pad_bytes,
        &out_f16_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let ref_unpack = cpu_dequant_iq4_nl_row(&raw_bytes[prefix_pad_bytes..]);
    let got_unpack_f32 = read_f32_vec(&out_f32_buf, total_vals);
    let got_unpack_f16: Vec<f32> = read_u16_vec(&out_f16_buf, total_vals)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    assert_eq!(
        got_unpack_f32, ref_unpack,
        "IQ4_NL FP32 unpack must match dequant_iq4_nl_row bit-for-bit"
    );
    for (i, (&got, &r)) in got_unpack_f16.iter().zip(ref_unpack.iter()).enumerate() {
        let exp_h = f16_to_f32(f32_to_f16_rne(r));
        assert!(
            (got - exp_h).abs() <= 1.0e-3,
            "IQ4_NL FP16 unpack mismatch at {i}: got={got}, expected={exp_h}"
        );
    }

    // 7B. Direct 4-stream Engram gate parity + edge cases:
    //   tok 0: normal positive/negative dots, keep = 1.0
    //   tok 1: image token keep = 0.0 (x must be bit-identical unchanged!)
    //   tok 2: dot = -0.0f on stream 0 (must use sgn = +1.0f!),
    //          dot = -1e-9 (|dot| < 1e-6f negative -> sgn = -1.0f, mag = 1e-3) on stream 1,
    //          dot = +1e-9 (|dot| < 1e-6f positive -> sgn = +1.0f, mag = 1e-3) on stream 2,
    //          all-zero x & key on stream 3 (no NaN, dot = +0.0f -> sgn = +1.0f!)
    let tokens = 3usize;
    let h_dim = 512usize;
    let mut x_init = prng_f32(tokens * 4 * h_dim, 0xE961, 1.0);
    let mut kv_fused = prng_f32(tokens * 5 * h_dim, 0xE962, 1.0);
    let mut egate = prng_f32(4 * h_dim, 0xE963, 1.0);
    let keep = vec![1.0f32, 0.0f32, 1.0f32];

    // Configure tok 2 edge cases explicitly
    // Stream 0: x = +1.0, k = +1.0, egate = -0.0f -> product = -0.0f, sum = -0.0f -> dot = -0.0f!
    for d in 0..h_dim {
        x_init[2 * 4 * h_dim + d] = 1.0;
        kv_fused[2 * 5 * h_dim + d] = 1.0;
        egate[d] = -0.0f32;
    }
    // Stream 1: small negative dot (~ -2e-8, |dot| < 1e-6f)
    for d in 0..h_dim {
        x_init[(2 * 4 + 1) * h_dim + d] = 1.0;
        kv_fused[2 * 5 * h_dim + h_dim + d] = 1.0;
        egate[h_dim + d] = -1.0e-9f32;
    }
    // Stream 2: small positive dot (~ +2e-8, |dot| < 1e-6f)
    for d in 0..h_dim {
        x_init[(2 * 4 + 2) * h_dim + d] = 1.0;
        kv_fused[2 * 5 * h_dim + 2 * h_dim + d] = 1.0;
        egate[2 * h_dim + d] = 1.0e-9f32;
    }
    // Stream 3: all-zero x and key (tests eps = 1e-20 without NaN)
    for d in 0..h_dim {
        x_init[(2 * 4 + 3) * h_dim + d] = 0.0;
        kv_fused[2 * 5 * h_dim + 3 * h_dim + d] = 0.0;
    }
    // Make value on tok 2 clearly non-zero (10.0) so sign flips on gate are easily observable!
    for d in 0..h_dim {
        kv_fused[2 * 5 * h_dim + 4 * h_dim + d] = 10.0;
    }

    // Build separate key/value buffers too to test both `fused_kv` and `separate_kv`!
    let mut key_sep = vec![0.0f32; tokens * 4 * h_dim];
    let mut val_sep = vec![0.0f32; tokens * h_dim];
    for t in 0..tokens {
        key_sep[t * 4 * h_dim..(t + 1) * 4 * h_dim]
            .copy_from_slice(&kv_fused[t * 5 * h_dim..t * 5 * h_dim + 4 * h_dim]);
        val_sep[t * h_dim..(t + 1) * h_dim]
            .copy_from_slice(&kv_fused[t * 5 * h_dim + 4 * h_dim..(t + 1) * 5 * h_dim]);
    }

    let x_fused_buf = dev.buffer_from_bytes(&f32_bytes(&x_init)).unwrap();
    let x_sep_buf = dev.buffer_from_bytes(&f32_bytes(&x_init)).unwrap();
    let kv_fused_buf = dev.buffer_from_bytes(&f32_bytes(&kv_fused)).unwrap();
    let key_sep_buf = dev.buffer_from_bytes(&f32_bytes(&key_sep)).unwrap();
    let val_sep_buf = dev.buffer_from_bytes(&f32_bytes(&val_sep)).unwrap();
    let egate_buf = dev.buffer_from_bytes(&f32_bytes(&egate)).unwrap();
    let keep_buf = dev.buffer_from_bytes(&f32_bytes(&keep)).unwrap();

    let fused_shape = EngramDirectGateShape::fused_kv(
        tokens,
        h_dim,
        DEFAULT_DIRECT_ENGRAM_RMS_EPS,
        DEFAULT_DIRECT_ENGRAM_GATE_FLOOR,
    )
    .unwrap();
    let sep_shape = EngramDirectGateShape::separate_kv(
        tokens,
        h_dim,
        DEFAULT_DIRECT_ENGRAM_RMS_EPS,
        DEFAULT_DIRECT_ENGRAM_GATE_FLOOR,
    )
    .unwrap();

    let enc = dev.encode().unwrap();
    encode_engram_direct_gate_apply(
        &enc,
        fused_shape,
        &x_fused_buf,
        &kv_fused_buf,
        &kv_fused_buf,
        &egate_buf,
        Some(&keep_buf),
    )
    .unwrap();
    encode_engram_direct_gate_apply(
        &enc,
        sep_shape,
        &x_sep_buf,
        &key_sep_buf,
        &val_sep_buf,
        &egate_buf,
        Some(&keep_buf),
    )
    .unwrap();
    enc.finish().unwrap();

    let got_fused = read_f32_vec(&x_fused_buf, tokens * 4 * h_dim);
    let got_sep = read_f32_vec(&x_sep_buf, tokens * 4 * h_dim);
    assert_eq!(
        got_fused, got_sep,
        "fused_kv and separate_kv must be bit-identical"
    );

    // Token 1 (keep = 0.0) must be bit-identical to input!
    assert_eq!(
        &got_fused[4 * h_dim..8 * h_dim],
        &x_init[4 * h_dim..8 * h_dim],
        "keep=0.0 image token must not be modified"
    );

    // FP64 CPU reference for all 3 tokens
    let mut ref_x = vec![0.0f64; tokens * 4 * h_dim];
    for t in 0..tokens {
        for s in 0..4 {
            let x_slice = &x_init[(t * 4 + s) * h_dim..(t * 4 + s + 1) * h_dim];
            let k_slice = &key_sep[(t * 4 + s) * h_dim..(t * 4 + s + 1) * h_dim];
            let v_slice = &val_sep[t * h_dim..(t + 1) * h_dim];
            let g_slice = &egate[s * h_dim..(s + 1) * h_dim];

            let sx: f64 = x_slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let sk: f64 = k_slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let xi = 1.0 / (sx / (h_dim as f64) + f64::from(DEFAULT_DIRECT_ENGRAM_RMS_EPS)).sqrt();
            let ki = 1.0 / (sk / (h_dim as f64) + f64::from(DEFAULT_DIRECT_ENGRAM_RMS_EPS)).sqrt();
            let mut dot = 0.0f64;
            for d in 0..h_dim {
                dot += (f64::from(x_slice[d]) * xi)
                    * f64::from(g_slice[d])
                    * (f64::from(k_slice[d]) * ki);
            }
            dot /= (h_dim as f64).sqrt();
            let mag = dot
                .abs()
                .max(f64::from(DEFAULT_DIRECT_ENGRAM_GATE_FLOOR))
                .sqrt();
            let sgn = if dot < 0.0 { -1.0 } else { 1.0 };
            let gate = sigmoid_f64(mag * sgn) * f64::from(keep[t]);
            for d in 0..h_dim {
                ref_x[(t * 4 + s) * h_dim + d] =
                    f64::from(x_slice[d]) + f64::from(v_slice[d]) * gate;
            }
        }
    }

    let err_eng = max_abs_diff_f64(&got_fused, &ref_x);
    assert!(
        err_eng < 5.0e-6,
        "engram_direct_gate_apply_f32 FP64 parity failed: max_abs={err_eng}"
    );

    // Explicitly verify tok 2 stream 0 (-0.0f -> +1.0f, clamped at gate floor) matches
    // stream 2 (+1e-9 -> +1.0f, also clamped at gate floor) and exceeds stream 1 (-1e-9 -> -1.0f).
    let val_neg_zero = got_fused[2 * 4 * h_dim];
    let val_neg_tiny = got_fused[(2 * 4 + 1) * h_dim];
    let val_pos_tiny = got_fused[(2 * 4 + 2) * h_dim];
    assert_eq!(
        val_neg_zero, val_pos_tiny,
        "dot=-0.0f must take sgn=+1.0f bit-identically matching +1e-9 under gate floor"
    );
    assert!(
        val_neg_zero - val_neg_tiny > 4.0e-3,
        "dot=-0.0f (+1e-3) must exceed dot=-1e-9 (-1e-3): {val_neg_zero} vs {val_neg_tiny}"
    );
}

#[test]
fn hybrid_kv_attn_mode3_block_uniform_swa_and_mode012_golden() {
    let dev = open_test_device();

    let cpu_block_uniform_swa_f64 = |q: &[f32],
                                     raw_kv: &[f64],
                                     block_kv: &[f64],
                                     sinks: &[f32],
                                     p0: usize,
                                     tokens: usize,
                                     num_heads: usize,
                                     head_dim: usize,
                                     sliding_window: usize,
                                     raw_ring_capacity: usize,
                                     raw_row_stride: usize,
                                     block_row_stride: usize,
                                     scale: f64|
     -> Vec<f64> {
        let mut out = vec![0.0f64; tokens * num_heads * head_dim];
        let raw_start = p0.saturating_sub(sliding_window);
        let mut kv_rows: Vec<&[f64]> = Vec::new();
        for pos_k in raw_start..p0 {
            let slot = pos_k % raw_ring_capacity;
            kv_rows.push(&raw_kv[slot * raw_row_stride..slot * raw_row_stride + head_dim]);
        }
        for b in 0..tokens {
            kv_rows.push(&block_kv[b * block_row_stride..b * block_row_stride + head_dim]);
        }
        for t in 0..tokens {
            for h in 0..num_heads {
                let q_row = &q[(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
                let sink = f64::from(sinks[h]);
                let mut scores = Vec::with_capacity(kv_rows.len());
                let mut mx = if sink.is_finite() {
                    sink
                } else {
                    f64::NEG_INFINITY
                };
                for row in &kv_rows {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q_row[d]) * row[d];
                    }
                    let sc = dot * scale;
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let mut denom = if sink.is_finite() {
                    (sink - mx).exp()
                } else {
                    0.0
                };
                let mut probs = Vec::with_capacity(scores.len());
                for &sc in &scores {
                    let p = (sc - mx).exp();
                    denom += p;
                    probs.push(p);
                }
                let out_row =
                    &mut out[(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
                if denom > 0.0 {
                    for (p, row) in probs.iter().zip(kv_rows.iter()) {
                        let w = *p / denom;
                        for d in 0..head_dim {
                            out_row[d] += w * row[d];
                        }
                    }
                }
            }
        }
        out
    };

    // Cover canonical DSpark shape (`64 heads x 512`, `tokens = 5`), small/batched token counts
    // (`tokens = 1, 2, 5, 15`), wrap-around (`p0 = 0, 5, 16, 40`), `ring_cap == swa` vs `> swa`,
    // scalar fallback (`head_dim = 66`), and both F16 & F32 KV dtypes.
    let cases = [
        (
            64usize,
            512usize,
            5usize,
            0usize,
            16usize,
            16usize,
            HybridKvDtype::F16,
        ),
        (64, 512, 5, 5, 16, 16, HybridKvDtype::F16),
        (64, 512, 5, 16, 16, 16, HybridKvDtype::F16),
        (64, 512, 5, 40, 16, 24, HybridKvDtype::F16),
        (32, 128, 1, 20, 16, 16, HybridKvDtype::F16),
        (32, 128, 2, 20, 16, 24, HybridKvDtype::F32),
        (16, 128, 15, 33, 16, 24, HybridKvDtype::F16),
        (8, 66, 5, 25, 16, 20, HybridKvDtype::F32), // non-multiple-of-4 scalar fallback
    ];

    for (ci, &(num_heads, head_dim, tokens, p0, swa, ring_cap, dtype)) in cases.iter().enumerate() {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q = prng_f32(tokens * num_heads * head_dim, 0x3000 + ci as u64, 0.8);
        let raw_f32 = prng_f32(ring_cap * head_dim, 0x4000 + ci as u64, 0.7);
        let blk_f32 = prng_f32(tokens * head_dim, 0x5000 + ci as u64, 0.7);
        let sinks = prng_f32(num_heads, 0x6000 + ci as u64, 1.2);

        let (raw_bytes, raw_f64, blk_bytes, blk_f64) = match dtype {
            HybridKvDtype::F16 => {
                let r16: Vec<u16> = raw_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
                let b16: Vec<u16> = blk_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
                let r64: Vec<f64> = r16.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
                let b64: Vec<f64> = b16.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
                (u16_bytes(&r16), r64, u16_bytes(&b16), b64)
            }
            HybridKvDtype::F32 => {
                let r64: Vec<f64> = raw_f32.iter().map(|&v| f64::from(v)).collect();
                let b64: Vec<f64> = blk_f32.iter().map(|&v| f64::from(v)).collect();
                (f32_bytes(&raw_f32), r64, f32_bytes(&blk_f32), b64)
            }
        };

        let q_buf = dev.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let raw_buf = dev.buffer_from_bytes(&raw_bytes).unwrap();
        let blk_buf = dev.buffer_from_bytes(&blk_bytes).unwrap();
        let sinks_buf = dev.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();
        let out_buf = dev.buffer(q.len() * 4).unwrap();

        let shape = HybridKvAttnShape::new(
            tokens, num_heads, head_dim, p0, swa, ring_cap, head_dim, scale,
        )
        .unwrap();
        let enc = dev.encode().unwrap();
        encode_hybrid_kv_attn(
            &enc,
            shape,
            dtype,
            HybridKvAttnMode::BlockUniformSwa {
                block_kv: &blk_buf,
                block_len: tokens,
                block_row_stride: head_dim,
            },
            &q_buf,
            &raw_buf,
            &sinks_buf,
            None,
            &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = read_f32_vec(&out_buf, q.len());
        let want = cpu_block_uniform_swa_f64(
            &q,
            &raw_f64,
            &blk_f64,
            &sinks,
            p0,
            tokens,
            num_heads,
            head_dim,
            swa,
            ring_cap,
            head_dim,
            head_dim,
            f64::from(scale),
        );
        let err = max_abs_diff_f64(&got, &want);
        assert!(
            err < 2.5e-5,
            "mode==3 case {ci} (H={num_heads}, D={head_dim}, T={tokens}, p0={p0}, cap={ring_cap}, {dtype:?}) max_abs={err}"
        );

        // Main-track SWA ring must be bit-identical (immutable).
        let raw_after = raw_buf.read_range(0, raw_bytes.len()).unwrap();
        assert_eq!(raw_after, raw_bytes, "mode==3 mutated main-track raw_kv");
    }

    // Negative controls for mode == 3 validation.
    let q_buf = dev.buffer(5 * 16 * 64 * 4).unwrap();
    let raw_buf = dev.buffer(16 * 64 * 2).unwrap();
    let blk_buf = dev.buffer(5 * 64 * 2).unwrap();
    let sinks_buf = dev.buffer(16 * 4).unwrap();
    let pos_buf = dev.buffer(5 * 4).unwrap();
    let out_buf = dev.buffer(5 * 16 * 64 * 4).unwrap();
    let enc = dev.encode().unwrap();

    // 1) Explicit positions must be rejected on mode == 3.
    let shape_ok = HybridKvAttnShape::new(5, 16, 64, 10, 16, 16, 64, 0.125).unwrap();
    assert!(encode_hybrid_kv_attn(
        &enc,
        shape_ok,
        HybridKvDtype::F16,
        HybridKvAttnMode::BlockUniformSwa {
            block_kv: &blk_buf,
            block_len: 5,
            block_row_stride: 64,
        },
        &q_buf,
        &raw_buf,
        &sinks_buf,
        Some(&pos_buf),
        &out_buf,
    )
    .is_err());

    // 2) raw_ring_capacity < sliding_window must be rejected on mode == 3.
    let shape_small_ring = HybridKvAttnShape::new(5, 16, 64, 10, 16, 8, 64, 0.125).unwrap();
    assert!(encode_hybrid_kv_attn(
        &enc,
        shape_small_ring,
        HybridKvDtype::F16,
        HybridKvAttnMode::BlockUniformSwa {
            block_kv: &blk_buf,
            block_len: 5,
            block_row_stride: 64,
        },
        &q_buf,
        &raw_buf,
        &sinks_buf,
        None,
        &out_buf,
    )
    .is_err());

    // 3) block_len != tokens must be rejected on mode == 3.
    assert!(encode_hybrid_kv_attn(
        &enc,
        shape_ok,
        HybridKvDtype::F16,
        HybridKvAttnMode::BlockUniformSwa {
            block_kv: &blk_buf,
            block_len: 4,
            block_row_stride: 64,
        },
        &q_buf,
        &raw_buf,
        &sinks_buf,
        None,
        &out_buf,
    )
    .is_err());
    enc.finish().unwrap();

    // Mode 0/1/2 golden regression check (tokens=1 splitk + tokens=3 4-SG).
    let num_heads = 16usize;
    let head_dim = 64usize;
    let swa = 8usize;
    let ring_cap = 16usize;
    let comp_cap = 8usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let raw_f32 = prng_f32(ring_cap * head_dim, 0x7100, 0.6);
    let comp_f32 = prng_f32(comp_cap * head_dim, 0x7200, 0.6);
    let raw16: Vec<u16> = raw_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
    let comp16: Vec<u16> = comp_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
    let raw64: Vec<f64> = raw16.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
    let comp64: Vec<f64> = comp16.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
    let sinks = prng_f32(num_heads, 0x7300, 0.5);
    let raw_g = dev.buffer_from_bytes(&u16_bytes(&raw16)).unwrap();
    let comp_g = dev.buffer_from_bytes(&u16_bytes(&comp16)).unwrap();
    let sinks_g = dev.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();

    for &tokens in &[1usize, 3] {
        let p0 = 10usize;
        let pos: Vec<i32> = (0..tokens).map(|t| (p0 + t) as i32).collect();
        let q = prng_f32(tokens * num_heads * head_dim, 0x7400 + tokens as u64, 0.7);
        let q_g = dev.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let out_g = dev.buffer(q.len() * 4).unwrap();
        let sel_idx = vec![0i32, 2, 4, 1, 3, 5, 0, 1, 2];
        let sel_cnt = vec![3i32; tokens];
        let sel_i_buf = dev.buffer_from_bytes(&i32_bytes(&sel_idx)).unwrap();
        let sel_c_buf = dev.buffer_from_bytes(&i32_bytes(&sel_cnt)).unwrap();
        let shape = HybridKvAttnShape::new(
            tokens, num_heads, head_dim, p0, swa, ring_cap, head_dim, scale,
        )
        .unwrap();

        for mode_idx in 0..3 {
            let mode = match mode_idx {
                0 => HybridKvAttnMode::SwaOnly,
                1 => HybridKvAttnMode::SwaPlusDenseComp {
                    comp_kv: &comp_g,
                    compress_ratio: 2,
                    comp_capacity: comp_cap,
                    comp_row_stride: head_dim,
                },
                _ => HybridKvAttnMode::SwaPlusSparseComp {
                    comp_kv: &comp_g,
                    compress_ratio: 2,
                    comp_capacity: comp_cap,
                    comp_row_stride: head_dim,
                    sel_indices: &sel_i_buf,
                    sel_counts: &sel_c_buf,
                    sel_stride: 3,
                },
            };
            let enc = dev.encode().unwrap();
            encode_hybrid_kv_attn(
                &enc,
                shape,
                HybridKvDtype::F16,
                mode,
                &q_g,
                &raw_g,
                &sinks_g,
                None,
                &out_g,
            )
            .unwrap();
            enc.finish().unwrap();
            let got = read_f32_vec(&out_g, q.len());
            let want = cpu_hybrid_kv_attn_f64(
                &q,
                &raw64,
                ring_cap,
                head_dim,
                if mode_idx == 0 {
                    None
                } else {
                    Some((&comp64, 2, head_dim))
                },
                if mode_idx == 2 {
                    Some((&sel_idx, &sel_cnt, 3))
                } else {
                    None
                },
                &sinks,
                &pos,
                num_heads,
                head_dim,
                swa,
                f64::from(scale),
            );
            let err = max_abs_diff_f64(&got, &want);
            assert!(
                err < 2.0e-5,
                "mode={mode_idx} T={tokens} golden regression failed: max_abs={err}"
            );
        }
    }
}
