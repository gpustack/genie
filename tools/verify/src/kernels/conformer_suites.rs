//! Deterministic GPU verification & negative-control suite (`"conformer_asr"`)
//! for model-agnostic Conv2d subsampling, additive-bias SwiGLU, scaled
//! residual, fused Conformer Conv, per-head QK-RMSNorm + NeoX RoPE,
//! mask-aware / ragged bidirectional attention (`head_dim in {96, 128, 160}`),
//! dense dilated Conv1d, and utterance-wide masked GroupNorm.

use std::mem::size_of;

use metal::nn::{
    conv2d_k3s2p1_out_dim, encode_bias_add_scale_residual_f32, encode_bidir_attn_bf16,
    encode_bidir_attn_f32, encode_conformer_glu_dwconv1d_silu_f32, encode_conv1d_dilated_dense_f32,
    encode_conv2d_dw_k3s2p1_f32, encode_conv2d_pw_k1s1_f32, encode_conv2d_sub_k3s2p1_f32,
    encode_decode_causal_attn_online_f32, encode_decode_cross_attn_batched_f32,
    encode_decoder_self_qkv_prep_f32, encode_gather_strided_rows_f32,
    encode_log_softmax_gather_cols_f32, encode_masked_group_norm_f32, encode_qk_rmsnorm_rope_bf16,
    encode_qk_rmsnorm_rope_f32, encode_qkv_split_qk_rmsnorm_rope_f32,
    encode_self_kv_cache_write_f32, encode_swiglu_bias_f32, encode_swiglu_bias_interleaved_f32,
    encode_swiglu_bias_interleaved_to_f16, encode_swiglu_bias_to_f16,
    masked_group_norm_scratch_bytes, required_conformer_kernels, BiasResidualLaunch,
    BidirAttnLaunch, BidirAttnSchedule, Buffer, ConformerConvLaunch, Conv2dPwLaunch,
    Conv2dSubLaunch, ConvActivation, DecodeCausalAttnLaunch, DecodeCrossAttnLaunch,
    DecoderSelfQkvPrepLaunch, Device, DilatedDenseConv1dLaunch, LogSoftmaxGatherLaunch,
    MaskedGroupNormLaunch, ParamDtype, QkRmsNormRopeLaunch, QkvSplitQkRmsNormRopeLaunch,
    SelfKvCacheWriteLaunch, SwigluBiasInterleavedLaunch, SwigluBiasInterleavedToF16Launch,
    SwigluBiasLaunch, SwigluBiasToF16Launch,
};

use super::{check_parity, f32_bytes, open_device, prng_f32, u16_bytes, u32_bytes, SuiteOutcome};

const TOL_F32_ABS: f32 = 1.0e-4;
const TOL_F32_REL: f32 = 1.0e-4;
const TOL_DILATED_ABS: f32 = 1.5e-4;
const TOL_DILATED_REL: f32 = 1.5e-4;
const TOL_F16_ABS: f32 = 2.0e-3;
const TOL_F16_REL: f32 = 2.0e-3;
const TOL_MMA_ABS: f32 = 3.0e-3;
const TOL_MMA_REL: f32 = 3.0e-3;
const TOL_BF16_ABS: f32 = 1.5e-2;
const TOL_BF16_REL: f32 = 1.5e-2;

fn gpu_err(ctx: &str, err: impl std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

#[inline]
fn f32_to_bf16_rne(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7FC0;
    }
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits((sign << 31) | f_exp | (m << 13))
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7F80_0000 | (mant << 13))
    } else {
        let f_exp = (exp + 112) << 23;
        f32::from_bits((sign << 31) | f_exp | (mant << 13))
    }
}

fn read_bf16_as_f32(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * size_of::<u16>())
        .map_err(|e| gpu_err("read_bf16", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect())
}

fn read_f16_as_f32(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * size_of::<u16>())
        .map_err(|e| gpu_err("read_f16", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
        .collect())
}

fn upload_param(
    device: &Device,
    vals: &[f32],
    dtype: ParamDtype,
) -> Result<(Buffer, Vec<f32>), String> {
    match dtype {
        ParamDtype::F32 => {
            let buf = device
                .buffer_from_bytes(&f32_bytes(vals))
                .map_err(|e| gpu_err("upload f32 param", e))?;
            Ok((buf, vals.to_vec()))
        }
        ParamDtype::Bf16 => {
            let bits: Vec<u16> = vals.iter().copied().map(f32_to_bf16_rne).collect();
            let rounded: Vec<f32> = bits.iter().copied().map(bf16_to_f32).collect();
            let buf = device
                .buffer_from_bytes(&u16_bytes(&bits))
                .map_err(|e| gpu_err("upload bf16 param", e))?;
            Ok((buf, rounded))
        }
    }
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn erf_as7126_f64(value: f64) -> f64 {
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let x = value.abs();
    let t = 1.0 / (1.0 + p * x);
    let poly = (((((a5 * t) + a4) * t) + a3) * t + a2) * t + a1;
    sign * (1.0 - (poly * t) * (-x * x).exp())
}

#[inline]
fn gelu_exact_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_as7126_f64(x * core::f64::consts::FRAC_1_SQRT_2))
}

struct Stats {
    cases: usize,
    max_abs: f32,
    max_rel: f32,
    tol_abs: f32,
    tol_rel: f32,
}

impl Stats {
    fn new() -> Self {
        Self {
            cases: 0,
            max_abs: 0.0,
            max_rel: 0.0,
            tol_abs: 0.0,
            tol_rel: 0.0,
        }
    }

    fn record(&mut self, abs_err: f32, rel_err: f32, tol_abs: f32, tol_rel: f32) {
        self.cases += 1;
        self.max_abs = self.max_abs.max(abs_err);
        self.max_rel = self.max_rel.max(rel_err);
        self.tol_abs = self.tol_abs.max(tol_abs);
        self.tol_rel = self.tol_rel.max(tol_rel);
    }
}

// ---------------------------------------------------------------------------
// 1. Conv2d subsampling FP64 reference & tests
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_conv2d_k3s2p1_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    valid_in_lens: Option<&[u32]>,
    batch: usize,
    in_c: usize,
    out_c: usize,
    in_t: usize,
    in_f: usize,
    depthwise: bool,
    apply_silu: bool,
) -> Vec<f32> {
    let out_t = conv2d_k3s2p1_out_dim(in_t);
    let out_f = conv2d_k3s2p1_out_dim(in_f);
    let mut out = vec![0.0f32; batch * out_t * out_c * out_f];
    for b in 0..batch {
        let vt_in = valid_in_lens.map_or(in_t, |v| (v[b] as usize).min(in_t));
        let vt_out = conv2d_k3s2p1_out_dim(vt_in).min(out_t);
        for to in 0..vt_out {
            for co in 0..out_c {
                let b_val = bias.map_or(0.0, |bs| f64::from(bs[co]));
                for fo in 0..out_f {
                    let mut acc = b_val;
                    let ci_lo = if depthwise { co } else { 0 };
                    let ci_hi = if depthwise { co + 1 } else { in_c };
                    for ci in ci_lo..ci_hi {
                        for kt in 0..3usize {
                            let ti = (to * 2 + kt) as isize - 1;
                            if ti < 0 || (ti as usize) >= vt_in {
                                continue;
                            }
                            for kf in 0..3usize {
                                let fi = (fo * 2 + kf) as isize - 1;
                                if fi < 0 || (fi as usize) >= in_f {
                                    continue;
                                }
                                let xi =
                                    ((b * in_t + ti as usize) * in_c + ci) * in_f + fi as usize;
                                let wi = if depthwise {
                                    (co * 3 + kt) * 3 + kf
                                } else {
                                    ((co * in_c + ci) * 3 + kt) * 3 + kf
                                };
                                acc += f64::from(x[xi]) * f64::from(w[wi]);
                            }
                        }
                    }
                    if apply_silu {
                        acc = silu_f64(acc);
                    }
                    out[((b * out_t + to) * out_c + co) * out_f + fo] = acc as f32;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_conv2d_pw_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    valid_lens: Option<&[u32]>,
    batch: usize,
    seq_len: usize,
    in_c: usize,
    out_c: usize,
    freq: usize,
    apply_silu: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * seq_len * out_c * freq];
    for b in 0..batch {
        let vt = valid_lens.map_or(seq_len, |v| (v[b] as usize).min(seq_len));
        for t in 0..vt {
            for co in 0..out_c {
                let b_val = bias.map_or(0.0, |bs| f64::from(bs[co]));
                for f in 0..freq {
                    let mut acc = b_val;
                    for ci in 0..in_c {
                        let xi = ((b * seq_len + t) * in_c + ci) * freq + f;
                        let wi = co * in_c + ci;
                        acc += f64::from(x[xi]) * f64::from(w[wi]);
                    }
                    if apply_silu {
                        acc = silu_f64(acc);
                    }
                    out[((b * seq_len + t) * out_c + co) * freq + f] = acc as f32;
                }
            }
        }
    }
    out
}

fn verify_conv2d_subsampling(
    device: &Device,
    stats: &mut Stats,
    inject_first: &mut bool,
) -> Result<(), String> {
    // A. Standard + DW + PW with unaligned channels/freq and BF16 vs F32 weights.
    for &(b, t0, c_in, c_out, f0, w_dt, b_dt) in &[
        (
            2usize,
            67usize,
            1usize,
            32usize,
            128usize,
            ParamDtype::Bf16,
            ParamDtype::F32,
        ),
        (2, 67, 1, 37, 29, ParamDtype::F32, ParamDtype::Bf16),
    ] {
        let t1 = conv2d_k3s2p1_out_dim(t0);
        let f1 = conv2d_k3s2p1_out_dim(f0);
        let valid0 = [19u32, t0 as u32];
        let mut x_vals = prng_f32(b * t0 * c_in * f0, 1001 + f0 as u64, 0.5);
        for t in 19..t0 {
            for idx in 0..c_in * f0 {
                x_vals[t * c_in * f0 + idx] = if (t + idx) % 2 == 0 { f32::NAN } else { 1.0e4 };
            }
        }
        let w_vals = prng_f32(c_out * c_in * 9, 1002 + c_out as u64, 0.25);
        let b_vals = prng_f32(c_out, 1003, 0.1);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_vals))
            .map_err(|e| gpu_err("conv2d x", e))?;
        let (w_buf, w_ref) = upload_param(device, &w_vals, w_dt)?;
        let (b_buf, b_ref) = upload_param(device, &b_vals, b_dt)?;
        let v_buf = device
            .buffer_from_bytes(&u32_bytes(&valid0))
            .map_err(|e| gpu_err("conv2d v", e))?;
        let out_buf = device
            .buffer(b * t1 * c_out * f1 * 4)
            .map_err(|e| gpu_err("conv2d out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_conv2d_sub_k3s2p1_f32(
            &enc,
            &Conv2dSubLaunch {
                batch_size: b,
                in_channels: c_in,
                out_channels: c_out,
                in_t: t0,
                in_f: f0,
                out_t: t1,
                out_f: f1,
                weight_dtype: w_dt,
                bias_dtype: b_dt,
                apply_silu: true,
                x: &x_buf,
                weight: &w_buf,
                bias: Some(&b_buf),
                valid_in_lens: Some(&v_buf),
                out: &out_buf,
            },
        )
        .map_err(|e| gpu_err("conv2d_sub", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut got = out_buf.read_f32().map_err(|e| gpu_err("read", e))?;
        let want = cpu_conv2d_k3s2p1_f64(
            &x_vals,
            &w_ref,
            Some(&b_ref),
            Some(&valid0),
            b,
            c_in,
            c_out,
            t0,
            f0,
            false,
            true,
        );
        let inj = std::mem::take(inject_first);
        let (a, r) = check_parity(
            "conv2d_sub_k3s2p1_f32",
            &want,
            &mut got,
            TOL_F32_ABS,
            TOL_F32_REL,
            inj,
        )?;
        stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);

        // Exact zero check on padded output frames of batch 0.
        let vt1 = conv2d_k3s2p1_out_dim(19);
        for t in vt1..t1 {
            for idx in 0..c_out * f1 {
                let v = got[t * c_out * f1 + idx];
                if v.to_bits() != 0 {
                    return Err(format!("conv2d_sub padded frame not exact 0 at t={t}: {v}"));
                }
            }
        }
    }

    // B. Chained 8x pipeline (conv.0 -> conv.2 -> conv.3 -> conv.5 -> conv.6)
    //    matching 256-channel 128->64->32->16 subsampling + single-item 0-ULP invariance.
    let c = 64usize; // compact yet full tile width (64 = BM_CO)
    let t0 = 67usize;
    let f0 = 128usize;
    let t1 = conv2d_k3s2p1_out_dim(t0);
    let f1 = conv2d_k3s2p1_out_dim(f0);
    let t2 = conv2d_k3s2p1_out_dim(t1);
    let f2 = conv2d_k3s2p1_out_dim(f1);
    let t3 = conv2d_k3s2p1_out_dim(t2);
    let f3 = conv2d_k3s2p1_out_dim(f2);
    let valid0 = [19u32, t0 as u32];
    let valid1 = [conv2d_k3s2p1_out_dim(19) as u32, t1 as u32];
    let valid2 = [conv2d_k3s2p1_out_dim(valid1[0] as usize) as u32, t2 as u32];
    let valid3 = [conv2d_k3s2p1_out_dim(valid2[0] as usize) as u32, t3 as u32];

    let mut x0 = prng_f32(2 * t0 * f0, 1101, 0.4);
    for t in 19..t0 {
        for f in 0..f0 {
            x0[t * f0 + f] = f32::NAN;
        }
    }
    let w0 = prng_f32(c * 9, 1102, 0.2);
    let b0 = prng_f32(c, 1103, 0.05);
    let w2 = prng_f32(c * 9, 1104, 0.2);
    let b2 = prng_f32(c, 1105, 0.05);
    let w3 = prng_f32(c * c, 1106, 0.1);
    let b3 = prng_f32(c, 1107, 0.05);
    let w5 = prng_f32(c * 9, 1108, 0.2);
    let b5 = prng_f32(c, 1109, 0.05);
    let w6 = prng_f32(c * c, 1110, 0.1);
    let b6 = prng_f32(c, 1111, 0.05);

    let run_pipeline = |batch: usize,
                        x_slice: &[f32],
                        v0: &[u32],
                        v1: &[u32],
                        v2: &[u32],
                        v3: &[u32]|
     -> Result<Vec<f32>, String> {
        let len_t0 = if batch == 1 { v0[0] as usize } else { t0 };
        let len_t1 = conv2d_k3s2p1_out_dim(len_t0);
        let len_t2 = conv2d_k3s2p1_out_dim(len_t1);
        let len_t3 = conv2d_k3s2p1_out_dim(len_t2);

        let bx = device
            .buffer_from_bytes(&f32_bytes(x_slice))
            .map_err(|e| gpu_err("bx", e))?;
        let bw0 = device
            .buffer_from_bytes(&f32_bytes(&w0))
            .map_err(|e| gpu_err("bw0", e))?;
        let bb0 = device
            .buffer_from_bytes(&f32_bytes(&b0))
            .map_err(|e| gpu_err("bb0", e))?;
        let bw2 = device
            .buffer_from_bytes(&f32_bytes(&w2))
            .map_err(|e| gpu_err("bw2", e))?;
        let bb2 = device
            .buffer_from_bytes(&f32_bytes(&b2))
            .map_err(|e| gpu_err("bb2", e))?;
        let bw3 = device
            .buffer_from_bytes(&f32_bytes(&w3))
            .map_err(|e| gpu_err("bw3", e))?;
        let bb3 = device
            .buffer_from_bytes(&f32_bytes(&b3))
            .map_err(|e| gpu_err("bb3", e))?;
        let bw5 = device
            .buffer_from_bytes(&f32_bytes(&w5))
            .map_err(|e| gpu_err("bw5", e))?;
        let bb5 = device
            .buffer_from_bytes(&f32_bytes(&b5))
            .map_err(|e| gpu_err("bb5", e))?;
        let bw6 = device
            .buffer_from_bytes(&f32_bytes(&w6))
            .map_err(|e| gpu_err("bw6", e))?;
        let bb6 = device
            .buffer_from_bytes(&f32_bytes(&b6))
            .map_err(|e| gpu_err("bb6", e))?;
        let bv0 = device
            .buffer_from_bytes(&u32_bytes(v0))
            .map_err(|e| gpu_err("bv0", e))?;
        let bv1 = device
            .buffer_from_bytes(&u32_bytes(v1))
            .map_err(|e| gpu_err("bv1", e))?;
        let bv2 = device
            .buffer_from_bytes(&u32_bytes(v2))
            .map_err(|e| gpu_err("bv2", e))?;
        let bv3 = device
            .buffer_from_bytes(&u32_bytes(v3))
            .map_err(|e| gpu_err("bv3", e))?;
        let bo1 = device
            .buffer(batch * len_t1 * c * f1 * 4)
            .map_err(|e| gpu_err("bo1", e))?;
        let bo2 = device
            .buffer(batch * len_t2 * c * f2 * 4)
            .map_err(|e| gpu_err("bo2", e))?;
        let bo3 = device
            .buffer(batch * len_t2 * c * f2 * 4)
            .map_err(|e| gpu_err("bo3", e))?;
        let bo5 = device
            .buffer(batch * len_t3 * c * f3 * 4)
            .map_err(|e| gpu_err("bo5", e))?;
        let bo6 = device
            .buffer(batch * len_t3 * c * f3 * 4)
            .map_err(|e| gpu_err("bo6", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_conv2d_sub_k3s2p1_f32(
            &enc,
            &Conv2dSubLaunch {
                batch_size: batch,
                in_channels: 1,
                out_channels: c,
                in_t: len_t0,
                in_f: f0,
                out_t: len_t1,
                out_f: f1,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                apply_silu: true,
                x: &bx,
                weight: &bw0,
                bias: Some(&bb0),
                valid_in_lens: Some(&bv0),
                out: &bo1,
            },
        )
        .map_err(|e| gpu_err("c0", e))?;
        enc.buffer_barrier(&bo1);
        encode_conv2d_dw_k3s2p1_f32(
            &enc,
            &Conv2dSubLaunch {
                batch_size: batch,
                in_channels: c,
                out_channels: c,
                in_t: len_t1,
                in_f: f1,
                out_t: len_t2,
                out_f: f2,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                apply_silu: false,
                x: &bo1,
                weight: &bw2,
                bias: Some(&bb2),
                valid_in_lens: Some(&bv1),
                out: &bo2,
            },
        )
        .map_err(|e| gpu_err("c2", e))?;
        enc.buffer_barrier(&bo2);
        encode_conv2d_pw_k1s1_f32(
            &enc,
            &Conv2dPwLaunch {
                batch_size: batch,
                seq_len: len_t2,
                freq_bins: f2,
                in_channels: c,
                out_channels: c,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                apply_silu: true,
                x: &bo2,
                weight: &bw3,
                bias: Some(&bb3),
                valid_lens: Some(&bv2),
                out: &bo3,
            },
        )
        .map_err(|e| gpu_err("c3", e))?;
        enc.buffer_barrier(&bo3);
        encode_conv2d_dw_k3s2p1_f32(
            &enc,
            &Conv2dSubLaunch {
                batch_size: batch,
                in_channels: c,
                out_channels: c,
                in_t: len_t2,
                in_f: f2,
                out_t: len_t3,
                out_f: f3,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                apply_silu: false,
                x: &bo3,
                weight: &bw5,
                bias: Some(&bb5),
                valid_in_lens: Some(&bv2),
                out: &bo5,
            },
        )
        .map_err(|e| gpu_err("c5", e))?;
        enc.buffer_barrier(&bo5);
        encode_conv2d_pw_k1s1_f32(
            &enc,
            &Conv2dPwLaunch {
                batch_size: batch,
                seq_len: len_t3,
                freq_bins: f3,
                in_channels: c,
                out_channels: c,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                apply_silu: true,
                x: &bo5,
                weight: &bw6,
                bias: Some(&bb6),
                valid_lens: Some(&bv3),
                out: &bo6,
            },
        )
        .map_err(|e| gpu_err("c6", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;
        bo6.read_f32().map_err(|e| gpu_err("read bo6", e))
    };

    let batched_out = run_pipeline(2, &x0, &valid0, &valid1, &valid2, &valid3)?;
    let single_out = run_pipeline(
        1,
        &x0[..19 * f0],
        &[19],
        &[valid1[0]],
        &[valid2[0]],
        &[valid3[0]],
    )?;
    let vt3 = valid3[0] as usize;
    // 0-ULP batch invariance check on batch item 0.
    for i in 0..vt3 * c * f3 {
        if batched_out[i].to_bits() != single_out[i].to_bits() {
            return Err(format!(
                "conv2d 8x batched vs single diverged at {i}: batched={} single={}",
                batched_out[i], single_out[i]
            ));
        }
    }
    for (i, &val) in batched_out
        .iter()
        .enumerate()
        .take(t3 * c * f3)
        .skip(vt3 * c * f3)
    {
        if val.to_bits() != 0 {
            return Err(format!("conv2d 8x padded output non-zero at {i}: {val}"));
        }
    }

    // CPU FP64 parity for full 8x chain.
    let r1 = cpu_conv2d_k3s2p1_f64(
        &x0,
        &w0,
        Some(&b0),
        Some(&valid0),
        2,
        1,
        c,
        t0,
        f0,
        false,
        true,
    );
    let r2 = cpu_conv2d_k3s2p1_f64(
        &r1,
        &w2,
        Some(&b2),
        Some(&valid1),
        2,
        c,
        c,
        t1,
        f1,
        true,
        false,
    );
    let r3 = cpu_conv2d_pw_f64(&r2, &w3, Some(&b3), Some(&valid2), 2, t2, c, c, f2, true);
    let r5 = cpu_conv2d_k3s2p1_f64(
        &r3,
        &w5,
        Some(&b5),
        Some(&valid2),
        2,
        c,
        c,
        t2,
        f2,
        true,
        false,
    );
    let r6 = cpu_conv2d_pw_f64(&r5, &w6, Some(&b6), Some(&valid3), 2, t3, c, c, f3, true);
    let mut got_mut = batched_out;
    let (a, r) = check_parity(
        "conv2d_8x_chain",
        &r6,
        &mut got_mut,
        TOL_F32_ABS,
        TOL_F32_REL,
        false,
    )?;
    stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);

    // C. Pointwise Conv2d unaligned shape + BF16 weight.
    let (b, seq, ci, co, freq) = (2usize, 5usize, 37usize, 53usize, 29usize);
    let vlen = [3u32, 5u32];
    let mut xp = prng_f32(b * seq * ci * freq, 1201, 0.5);
    for t in 3..seq {
        for idx in 0..ci * freq {
            xp[t * ci * freq + idx] = f32::NAN;
        }
    }
    let wp = prng_f32(co * ci, 1202, 0.2);
    let bp = prng_f32(co, 1203, 0.1);
    let bx = device
        .buffer_from_bytes(&f32_bytes(&xp))
        .map_err(|e| gpu_err("pw x", e))?;
    let (bw, wp_ref) = upload_param(device, &wp, ParamDtype::Bf16)?;
    let (bb, bp_ref) = upload_param(device, &bp, ParamDtype::Bf16)?;
    let bv = device
        .buffer_from_bytes(&u32_bytes(&vlen))
        .map_err(|e| gpu_err("pw v", e))?;
    let bo = device
        .buffer(b * seq * co * freq * 4)
        .map_err(|e| gpu_err("pw o", e))?;
    let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
    encode_conv2d_pw_k1s1_f32(
        &enc,
        &Conv2dPwLaunch {
            batch_size: b,
            seq_len: seq,
            freq_bins: freq,
            in_channels: ci,
            out_channels: co,
            weight_dtype: ParamDtype::Bf16,
            bias_dtype: ParamDtype::Bf16,
            apply_silu: true,
            x: &bx,
            weight: &bw,
            bias: Some(&bb),
            valid_lens: Some(&bv),
            out: &bo,
        },
    )
    .map_err(|e| gpu_err("pw", e))?;
    enc.finish().map_err(|e| gpu_err("finish", e))?;
    let mut got_pw = bo.read_f32().map_err(|e| gpu_err("read pw", e))?;
    let want_pw = cpu_conv2d_pw_f64(
        &xp,
        &wp_ref,
        Some(&bp_ref),
        Some(&vlen),
        b,
        seq,
        ci,
        co,
        freq,
        true,
    );
    let (a, r) = check_parity(
        "conv2d_pw_unaligned_bf16",
        &want_pw,
        &mut got_pw,
        TOL_F32_ABS,
        TOL_F32_REL,
        false,
    )?;
    stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);

    Ok(())
}

// ---------------------------------------------------------------------------
// 2. SwiGLU bias, scaled residual & Conformer Conv
// ---------------------------------------------------------------------------

fn verify_conformer_epilogues_and_conv(device: &Device, stats: &mut Stats) -> Result<(), String> {
    // A. swiglu_bias_f32 (in-place + unaligned cols) & swiglu_bias_to_f16 (padded_rows).
    for &(rows, cols, padded_rows) in &[(7usize, 300usize, 16usize), (5, 259, 8)] {
        let gate = prng_f32(rows * cols, 2001 + cols as u64, 1.0);
        let up = prng_f32(rows * cols, 2002 + cols as u64, 1.0);
        let gb = prng_f32(cols, 2003, 0.2);
        let ub = prng_f32(cols, 2004, 0.2);

        let bg = device
            .buffer_from_bytes(&f32_bytes(&gate))
            .map_err(|e| gpu_err("bg", e))?;
        let bu = device
            .buffer_from_bytes(&f32_bytes(&up))
            .map_err(|e| gpu_err("bu", e))?;
        let (bgb, gb_ref) = upload_param(device, &gb, ParamDtype::Bf16)?;
        let (bub, ub_ref) = upload_param(device, &ub, ParamDtype::F32)?;
        let bo16 = device
            .buffer(padded_rows * cols * 2)
            .map_err(|e| gpu_err("bo16", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_swiglu_bias_to_f16(
            &enc,
            &SwigluBiasToF16Launch {
                rows,
                cols,
                padded_rows,
                gate_bias_dtype: ParamDtype::Bf16,
                up_bias_dtype: ParamDtype::F32,
                gate: &bg,
                up: &bu,
                gate_bias: Some(&bgb),
                up_bias: Some(&bub),
                out: &bo16,
            },
        )
        .map_err(|e| gpu_err("swiglu_to_f16", e))?;
        encode_swiglu_bias_f32(
            &enc,
            &SwigluBiasLaunch {
                rows,
                cols,
                gate_bias_dtype: ParamDtype::Bf16,
                up_bias_dtype: ParamDtype::F32,
                gate: &bg,
                up: &bu,
                gate_bias: Some(&bgb),
                up_bias: Some(&bub),
                out: &bg, // in-place
            },
        )
        .map_err(|e| gpu_err("swiglu_f32", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut want = vec![0.0f32; padded_rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let g = f64::from(gate[r * cols + c]) + f64::from(gb_ref[c]);
                let u = f64::from(up[r * cols + c]) + f64::from(ub_ref[c]);
                want[r * cols + c] = (silu_f64(g) * u) as f32;
            }
        }
        let mut got32 = bg.read_f32().map_err(|e| gpu_err("read swiglu32", e))?;
        let (a, r) = check_parity(
            "swiglu_bias_f32_inplace",
            &want[..rows * cols],
            &mut got32,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);
        let mut got16 = read_f16_as_f32(&bo16, padded_rows * cols)?;
        let (a, r) = check_parity(
            "swiglu_bias_to_f16",
            &want,
            &mut got16,
            TOL_F16_ABS,
            TOL_F16_REL,
            false,
        )?;
        stats.record(a, r, TOL_F16_ABS, TOL_F16_REL);
    }

    // B. bias_add_scale_residual_f32 (scale = 0.5 Macaron + 1.0 + mask zeroing).
    for &scale in &[0.5f32, 1.0f32] {
        let (b, t, cols) = (2usize, 13usize, 261usize);
        let vlen = [5u32, 13u32];
        let x = prng_f32(b * t * cols, 2101, 1.0);
        let res = prng_f32(b * t * cols, 2102, 1.0);
        let bias = prng_f32(cols, 2103, 0.3);
        let bx = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("bx", e))?;
        let br = device
            .buffer_from_bytes(&f32_bytes(&res))
            .map_err(|e| gpu_err("br", e))?;
        let (bb, b_ref) = upload_param(device, &bias, ParamDtype::Bf16)?;
        let bv = device
            .buffer_from_bytes(&u32_bytes(&vlen))
            .map_err(|e| gpu_err("bv", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_bias_add_scale_residual_f32(
            &enc,
            &BiasResidualLaunch {
                batch_size: b,
                seq_len: t,
                cols,
                bias_dtype: ParamDtype::Bf16,
                scale,
                x: &bx,
                bias: Some(&bb),
                residual: Some(&br),
                valid_lens: Some(&bv),
                out: &bx,
            },
        )
        .map_err(|e| gpu_err("bias_res", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut want = vec![0.0f32; b * t * cols];
        for (bi, &v) in vlen.iter().enumerate().take(b) {
            for ti in 0..v as usize {
                for (c, &b_val) in b_ref.iter().enumerate().take(cols) {
                    let i = (bi * t + ti) * cols + c;
                    want[i] = ((f64::from(x[i]) + f64::from(b_val)) * f64::from(scale)
                        + f64::from(res[i])) as f32;
                }
            }
        }
        let mut got = bx.read_f32().map_err(|e| gpu_err("read bias_res", e))?;
        let (a, r) = check_parity(
            "bias_add_scale_residual_f32",
            &want,
            &mut got,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);
    }

    // C. conformer_glu_dwconv1d_silu_f32 (k=9 & k=15, padded & ragged, valid_len=0, poisoned NaN).
    for &(channels, kernel_size, ragged, dt) in &[
        (96usize, 9usize, false, ParamDtype::F32),
        (70usize, 15usize, false, ParamDtype::Bf16),
        (96usize, 9usize, true, ParamDtype::Bf16),
    ] {
        let batch = 3usize;
        let cu = [0u32, 11u32, 40u32, 113u32]; // caps: 11, 29, 73; total = 113
        let valid = [0u32, 17u32, 73u32];
        let seq_len = if ragged { 113usize } else { 73usize };
        let total_rows = if ragged { 113usize } else { batch * seq_len };
        let max_seg_len = 73usize;

        let mut pw1 = prng_f32(total_rows * channels * 2, 2201 + channels as u64, 0.5);
        for bi in 0..batch {
            let (start, cap) = if ragged {
                (cu[bi] as usize, (cu[bi + 1] - cu[bi]) as usize)
            } else {
                (bi * seq_len, seq_len)
            };
            let v = (valid[bi] as usize).min(cap);
            for t in v..cap {
                for c in 0..channels * 2 {
                    pw1[(start + t) * channels * 2 + c] =
                        if (t + c) % 2 == 0 { f32::NAN } else { -9999.0 };
                }
            }
        }
        let pw_b = prng_f32(channels * 2, 2202, 0.1);
        let dw_w = prng_f32(channels * kernel_size, 2203, 0.2);
        let dw_b = prng_f32(channels, 2204, 0.05);

        let bpw = device
            .buffer_from_bytes(&f32_bytes(&pw1))
            .map_err(|e| gpu_err("bpw", e))?;
        let (bpwb, pwb_ref) = upload_param(device, &pw_b, dt)?;
        let (bdww, dww_ref) = upload_param(device, &dw_w, dt)?;
        let (bdwb, dwb_ref) = upload_param(device, &dw_b, dt)?;
        let bv = device
            .buffer_from_bytes(&u32_bytes(&valid))
            .map_err(|e| gpu_err("bv", e))?;
        let bcu = if ragged {
            Some(
                device
                    .buffer_from_bytes(&u32_bytes(&cu))
                    .map_err(|e| gpu_err("bcu", e))?,
            )
        } else {
            None
        };
        let bo = device
            .buffer(total_rows * channels * 4)
            .map_err(|e| gpu_err("bo", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_conformer_glu_dwconv1d_silu_f32(
            &enc,
            &ConformerConvLaunch {
                batch_size: batch,
                seq_len,
                max_seg_len,
                channels,
                kernel_size,
                pw1_bias_dtype: dt,
                dw_weight_dtype: dt,
                dw_bias_dtype: dt,
                pw1_out: &bpw,
                pw1_bias: Some(&bpwb),
                dw_weight: &bdww,
                dw_bias: Some(&bdwb),
                valid_lens: Some(&bv),
                cu_seqlens: bcu.as_ref(),
                out: &bo,
            },
        )
        .map_err(|e| gpu_err("conformer_conv", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let pad = kernel_size / 2;
        let mut want = vec![0.0f32; total_rows * channels];
        for bi in 0..batch {
            let (start, cap) = if ragged {
                (cu[bi] as usize, (cu[bi + 1] - cu[bi]) as usize)
            } else {
                (bi * seq_len, seq_len)
            };
            let v = (valid[bi] as usize).min(cap);
            let mut glu = vec![0.0f64; v * channels];
            for t in 0..v {
                for c in 0..channels {
                    let base = (start + t) * channels * 2;
                    let a = f64::from(pw1[base + c]) + f64::from(pwb_ref[c]);
                    let g = f64::from(pw1[base + channels + c]) + f64::from(pwb_ref[channels + c]);
                    glu[t * channels + c] = a / (1.0 + (-g).exp());
                }
            }
            for t in 0..v {
                for c in 0..channels {
                    let mut acc = f64::from(dwb_ref[c]);
                    for k in 0..kernel_size {
                        let tau = (t + k) as isize - pad as isize;
                        if tau >= 0 && (tau as usize) < v {
                            acc += f64::from(dww_ref[c * kernel_size + k])
                                * glu[tau as usize * channels + c];
                        }
                    }
                    want[(start + t) * channels + c] = silu_f64(acc) as f32;
                }
            }
        }
        let mut got = bo.read_f32().map_err(|e| gpu_err("read conf_conv", e))?;
        let label = format!("conformer_conv(C={channels},K={kernel_size},ragged={ragged})");
        let (a, r) = check_parity(&label, &want, &mut got, TOL_F32_ABS, TOL_F32_REL, false)?;
        stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Per-head QK-RMSNorm + NeoX RoPE
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_qk_rmsnorm_rope_f64(
    x: &[f32],
    w: &[f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    eps: f64,
    theta: f64,
    pos_offset: u32,
    pos_offsets: Option<&[u32]>,
    valid_lens: Option<&[u32]>,
    cu_seqlens: Option<&[u32]>,
) -> Vec<f32> {
    let total_rows = if cu_seqlens.is_some() {
        seq_len
    } else {
        batch * seq_len
    };
    let mut out = vec![0.0f32; total_rows * num_heads * head_dim];
    let half_rot = rotary_dim / 2;
    for b in 0..batch {
        let (seg_start, seg_cap) = if let Some(cu) = cu_seqlens {
            (cu[b] as usize, (cu[b + 1] - cu[b]) as usize)
        } else {
            (b * seq_len, seq_len)
        };
        let vt = valid_lens.map_or(seg_cap, |v| (v[b] as usize).min(seg_cap));
        let p_off = pos_offsets.map_or(pos_offset, |po| po[b]) as usize;
        for t in 0..vt {
            let pos = (p_off + t) as f64;
            for h in 0..num_heads {
                let base = ((seg_start + t) * num_heads + h) * head_dim;
                let mut sq = 0.0f64;
                for d in 0..head_dim {
                    let v = f64::from(x[base + d]);
                    sq += v * v;
                }
                let rrms = 1.0 / (sq / head_dim as f64 + eps).sqrt();
                for i in 0..half_rot {
                    let x0 = f64::from(x[base + i]) * rrms * f64::from(w[i]);
                    let x1 = f64::from(x[base + i + half_rot]) * rrms * f64::from(w[i + half_rot]);
                    let inv_freq = 1.0 / theta.powf((2 * i) as f64 / rotary_dim as f64);
                    let angle = pos * inv_freq;
                    let c = angle.cos();
                    let s = angle.sin();
                    out[base + i] = (x0 * c - x1 * s) as f32;
                    out[base + i + half_rot] = (x1 * c + x0 * s) as f32;
                }
                for d in rotary_dim..head_dim {
                    out[base + d] = (f64::from(x[base + d]) * rrms * f64::from(w[d])) as f32;
                }
            }
        }
    }
    out
}

fn verify_qk_rmsnorm_rope(device: &Device, stats: &mut Stats) -> Result<(), String> {
    let eps = 2.44140625e-10_f64 as f32;
    let theta = 10000.0f32;
    let cases = [
        (96usize, 96usize, 8usize, false, false),
        (128, 0, 8, false, false),
        (128, 64, 4, false, true),
        (160, 160, 8, false, false),
        (160, 160, 8, true, true),
    ];
    for &(head_dim, rotary_dim, num_heads, ragged, use_pos_offsets) in &cases {
        let batch = 2usize;
        let cu = [0u32, 17u32, 52u32];
        let valid = [11u32, 35u32];
        let seq_len = if ragged { 52usize } else { 35usize };
        let total_rows = if ragged { 52usize } else { batch * seq_len };
        let pos_offsets = [0u32, 137u32];

        let mut x = prng_f32(
            total_rows * num_heads * head_dim,
            3001 + head_dim as u64,
            1.0,
        );
        for t in 11..17 {
            for idx in 0..num_heads * head_dim {
                x[t * num_heads * head_dim + idx] = f32::NAN;
            }
        }
        let w = prng_f32(head_dim, 3002 + head_dim as u64, 0.8);
        let (bx_f32, _) = upload_param(device, &x, ParamDtype::F32)?;
        let (bx_bf16, x_bf16_ref) = upload_param(device, &x, ParamDtype::Bf16)?;
        let (bw_f32, _) = upload_param(device, &w, ParamDtype::F32)?;
        let (bw_bf16, w_bf16_ref) = upload_param(device, &w, ParamDtype::Bf16)?;
        let bv = device
            .buffer_from_bytes(&u32_bytes(&valid))
            .map_err(|e| gpu_err("bv", e))?;
        let bcu = if ragged {
            Some(
                device
                    .buffer_from_bytes(&u32_bytes(&cu))
                    .map_err(|e| gpu_err("bcu", e))?,
            )
        } else {
            None
        };
        let bpo = if use_pos_offsets {
            Some(
                device
                    .buffer_from_bytes(&u32_bytes(&pos_offsets))
                    .map_err(|e| gpu_err("bpo", e))?,
            )
        } else {
            None
        };

        // F32 in-place
        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_qk_rmsnorm_rope_f32(
            &enc,
            &QkRmsNormRopeLaunch {
                batch_size: batch,
                seq_len,
                num_heads,
                head_dim,
                rotary_dim,
                pos_offset: 0,
                eps,
                rope_theta: theta,
                input_dtype: ParamDtype::F32,
                weight_dtype: ParamDtype::F32,
                x: &bx_f32,
                weight: &bw_f32,
                valid_lens: Some(&bv),
                cu_seqlens: bcu.as_ref(),
                pos_offsets: bpo.as_ref(),
                out: &bx_f32,
            },
        )
        .map_err(|e| gpu_err("qk_f32", e))?;
        // BF16 in-place
        encode_qk_rmsnorm_rope_bf16(
            &enc,
            &QkRmsNormRopeLaunch {
                batch_size: batch,
                seq_len,
                num_heads,
                head_dim,
                rotary_dim,
                pos_offset: 0,
                eps,
                rope_theta: theta,
                input_dtype: ParamDtype::Bf16,
                weight_dtype: ParamDtype::Bf16,
                x: &bx_bf16,
                weight: &bw_bf16,
                valid_lens: Some(&bv),
                cu_seqlens: bcu.as_ref(),
                pos_offsets: bpo.as_ref(),
                out: &bx_bf16,
            },
        )
        .map_err(|e| gpu_err("qk_bf16", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let want_f32 = cpu_qk_rmsnorm_rope_f64(
            &x,
            &w,
            batch,
            seq_len,
            num_heads,
            head_dim,
            rotary_dim,
            f64::from(eps),
            f64::from(theta),
            0,
            use_pos_offsets.then_some(&pos_offsets[..]),
            Some(&valid),
            ragged.then_some(&cu[..]),
        );
        let mut got_f32 = bx_f32.read_f32().map_err(|e| gpu_err("read qk_f32", e))?;
        let label32 = format!("qk_rmsnorm_rope_f32(d={head_dim},rot={rotary_dim},ragged={ragged})");
        let (a, r) = check_parity(
            &label32,
            &want_f32,
            &mut got_f32,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);

        let want_bf16 = cpu_qk_rmsnorm_rope_f64(
            &x_bf16_ref,
            &w_bf16_ref,
            batch,
            seq_len,
            num_heads,
            head_dim,
            rotary_dim,
            f64::from(eps),
            f64::from(theta),
            0,
            use_pos_offsets.then_some(&pos_offsets[..]),
            Some(&valid),
            ragged.then_some(&cu[..]),
        );
        let mut got_bf16 = read_bf16_as_f32(&bx_bf16, total_rows * num_heads * head_dim)?;
        let label16 =
            format!("qk_rmsnorm_rope_bf16(d={head_dim},rot={rotary_dim},ragged={ragged})");
        let (a, r) = check_parity(
            &label16,
            &want_bf16,
            &mut got_bf16,
            TOL_BF16_ABS,
            TOL_BF16_REL,
            false,
        )?;
        stats.record(a, r, TOL_BF16_ABS, TOL_BF16_REL);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Mask-aware / ragged bidirectional attention (96 / 128 / 160)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_bidir_attn_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    valid_lens: Option<&[u32]>,
    cu_seqlens: Option<&[u32]>,
) -> Vec<f32> {
    let total_rows = if cu_seqlens.is_some() {
        seq_len
    } else {
        batch * seq_len
    };
    let q_stride = num_q_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    let q_group = num_q_heads / num_kv_heads;
    let scale_f64 = f64::from(scale);
    let mut out = vec![0.0f32; total_rows * q_stride];
    let mut scores = Vec::new();
    let mut acc = vec![0.0f64; head_dim];

    for b in 0..batch {
        let (seg_start, seg_cap) = if let Some(cu) = cu_seqlens {
            (cu[b] as usize, (cu[b + 1] - cu[b]) as usize)
        } else {
            (b * seq_len, seq_len)
        };
        let vt = valid_lens.map_or(seg_cap, |vl| (vl[b] as usize).min(seg_cap));
        if vt == 0 {
            continue;
        }
        scores.resize(vt, 0.0);
        for q_local in 0..vt {
            for qh in 0..num_q_heads {
                let kvh = qh / q_group;
                let q_base = (seg_start + q_local) * q_stride + qh * head_dim;
                let mut m = f64::NEG_INFINITY;
                for (kl, score_slot) in scores.iter_mut().enumerate().take(vt) {
                    let k_base = (seg_start + kl) * kv_stride + kvh * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_base + d]) * f64::from(k[k_base + d]);
                    }
                    let s = dot * scale_f64;
                    *score_slot = s;
                    if s > m {
                        m = s;
                    }
                }
                acc.fill(0.0);
                let mut l = 0.0f64;
                for (kl, &s) in scores.iter().enumerate().take(vt) {
                    let w = (s - m).exp();
                    l += w;
                    let v_base = (seg_start + kl) * kv_stride + kvh * head_dim;
                    for d in 0..head_dim {
                        acc[d] += w * f64::from(v[v_base + d]);
                    }
                }
                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                for d in 0..head_dim {
                    out[q_base + d] = (acc[d] * inv_l) as f32;
                }
            }
        }
    }
    out
}

fn verify_bidir_attn(device: &Device, stats: &mut Stats) -> Result<(), String> {
    let has_tensor = device.supports_bidir_attn_tensor();
    let schedules: &[BidirAttnSchedule] = if has_tensor {
        &[
            BidirAttnSchedule::ExactOnline,
            BidirAttnSchedule::HalfMma,
            BidirAttnSchedule::TensorOps,
        ]
    } else {
        &[BidirAttnSchedule::ExactOnline, BidirAttnSchedule::HalfMma]
    };

    for &head_dim in &[96usize, 128usize, 160usize] {
        let scale = 1.0 / (head_dim as f32).sqrt();
        // Test short tail, skewed [4s, 34s] batch (438 = 35s max chunk), GQA 8:4, and valid_len = 0.
        type BidirCase<'a> = (usize, usize, usize, &'a [u32], Option<&'a [u32]>);
        let configs: &[BidirCase<'_>] = &[
            (2, 13, 8, &[0, 11], None),
            (2, 131, 4, &[41, 131], None),
            (2, 438, 8, &[50, 425], None),
            (2, 181, 8, &[37, 90], Some(&[0, 50, 181])),
        ];
        for &(batch, seq_or_total, kv_heads, valid, cu) in configs {
            let q_heads = 8usize;
            let ragged = cu.is_some();
            let total_rows = if ragged {
                seq_or_total
            } else {
                batch * seq_or_total
            };
            let max_seq_len = if let Some(c) = cu {
                c.windows(2)
                    .map(|w| (w[1] - w[0]) as usize)
                    .max()
                    .unwrap_or(1)
            } else {
                seq_or_total
            };

            let mut q = prng_f32(total_rows * q_heads * head_dim, 4001 + head_dim as u64, 0.5);
            let mut k = prng_f32(
                total_rows * kv_heads * head_dim,
                4002 + head_dim as u64,
                0.5,
            );
            let mut v = prng_f32(
                total_rows * kv_heads * head_dim,
                4003 + head_dim as u64,
                0.5,
            );

            // Poison all out-of-range Q, K, V rows with NaN and +1e4.
            for bi in 0..batch {
                let (seg_start, seg_cap) = if let Some(c) = cu {
                    (c[bi] as usize, (c[bi + 1] - c[bi]) as usize)
                } else {
                    (bi * seq_or_total, seq_or_total)
                };
                let vt = (valid[bi] as usize).min(seg_cap);
                for t in vt..seg_cap {
                    let row = seg_start + t;
                    let poison = if t % 2 == 0 { f32::NAN } else { 1.0e4 };
                    for idx in 0..q_heads * head_dim {
                        q[row * q_heads * head_dim + idx] = poison;
                    }
                    for idx in 0..kv_heads * head_dim {
                        k[row * kv_heads * head_dim + idx] = poison;
                        v[row * kv_heads * head_dim + idx] = poison;
                    }
                }
            }

            let bv = device
                .buffer_from_bytes(&u32_bytes(valid))
                .map_err(|e| gpu_err("bv", e))?;
            let bcu = match cu {
                Some(c) => Some(
                    device
                        .buffer_from_bytes(&u32_bytes(c))
                        .map_err(|e| gpu_err("bcu", e))?,
                ),
                None => None,
            };

            let (bq32, _) = upload_param(device, &q, ParamDtype::F32)?;
            let (bk32, _) = upload_param(device, &k, ParamDtype::F32)?;
            let (bv32, _) = upload_param(device, &v, ParamDtype::F32)?;
            let bo32 = device.buffer(q.len() * 4).map_err(|e| gpu_err("bo32", e))?;

            let (bq16, q16_ref) = upload_param(device, &q, ParamDtype::Bf16)?;
            let (bk16, k16_ref) = upload_param(device, &k, ParamDtype::Bf16)?;
            let (bv16, v16_ref) = upload_param(device, &v, ParamDtype::Bf16)?;
            let bo16 = device.buffer(q.len() * 2).map_err(|e| gpu_err("bo16", e))?;

            let want32 = cpu_bidir_attn_f64(
                &q,
                &k,
                &v,
                batch,
                seq_or_total,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                Some(valid),
                cu,
            );
            let want16 = cpu_bidir_attn_f64(
                &q16_ref,
                &k16_ref,
                &v16_ref,
                batch,
                seq_or_total,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                Some(valid),
                cu,
            );

            for &sched in schedules {
                let (tol32_a, tol32_r, tol16_a, tol16_r) = match sched {
                    BidirAttnSchedule::ExactOnline => {
                        (TOL_F32_ABS, TOL_F32_REL, TOL_BF16_ABS, TOL_BF16_REL)
                    }
                    BidirAttnSchedule::HalfMma => {
                        (TOL_MMA_ABS, TOL_MMA_REL, TOL_BF16_ABS, TOL_BF16_REL)
                    }
                    BidirAttnSchedule::TensorOps => {
                        (TOL_BF16_ABS, TOL_BF16_REL, TOL_BF16_ABS, TOL_BF16_REL)
                    }
                    BidirAttnSchedule::Auto => unreachable!(),
                };

                let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
                encode_bidir_attn_f32(
                    &enc,
                    &BidirAttnLaunch {
                        batch_size: batch,
                        seq_len: seq_or_total,
                        max_seq_len,
                        num_q_heads: q_heads,
                        num_kv_heads: kv_heads,
                        head_dim,
                        scale,
                        schedule: sched,
                        q: &bq32,
                        k: &bk32,
                        v: &bv32,
                        valid_lens: Some(&bv),
                        cu_seqlens: bcu.as_ref(),
                        out: &bo32,
                        q_offset_bytes: 0,
                        k_offset_bytes: 0,
                        v_offset_bytes: 0,
                        out_offset_bytes: 0,
                    },
                )
                .map_err(|e| gpu_err("bidir_f32", e))?;
                encode_bidir_attn_bf16(
                    &enc,
                    &BidirAttnLaunch {
                        batch_size: batch,
                        seq_len: seq_or_total,
                        max_seq_len,
                        num_q_heads: q_heads,
                        num_kv_heads: kv_heads,
                        head_dim,
                        scale,
                        schedule: sched,
                        q: &bq16,
                        k: &bk16,
                        v: &bv16,
                        valid_lens: Some(&bv),
                        cu_seqlens: bcu.as_ref(),
                        out: &bo16,
                        q_offset_bytes: 0,
                        k_offset_bytes: 0,
                        v_offset_bytes: 0,
                        out_offset_bytes: 0,
                    },
                )
                .map_err(|e| gpu_err("bidir_bf16", e))?;
                enc.finish().map_err(|e| gpu_err("finish", e))?;

                let mut got32 = bo32.read_f32().map_err(|e| gpu_err("read bo32", e))?;
                let label32 = format!("bidir_f32({sched:?},d={head_dim},T={seq_or_total},kv={kv_heads},ragged={ragged})");
                let (a, r) = check_parity(&label32, &want32, &mut got32, tol32_a, tol32_r, false)?;
                stats.record(a, r, tol32_a, tol32_r);

                let mut got16 = read_bf16_as_f32(&bo16, q.len())?;
                let label16 = format!("bidir_bf16({sched:?},d={head_dim},T={seq_or_total},kv={kv_heads},ragged={ragged})");
                let (a, r) = check_parity(&label16, &want16, &mut got16, tol16_a, tol16_r, false)?;
                stats.record(a, r, tol16_a, tol16_r);

                // Verify exact zero on masked-out output rows.
                for bi in 0..batch {
                    let (seg_start, seg_cap) = if let Some(c) = cu {
                        (c[bi] as usize, (c[bi + 1] - c[bi]) as usize)
                    } else {
                        (bi * seq_or_total, seq_or_total)
                    };
                    let vt = (valid[bi] as usize).min(seg_cap);
                    for t in vt..seg_cap {
                        let base = (seg_start + t) * q_heads * head_dim;
                        for d in 0..q_heads * head_dim {
                            if got32[base + d].to_bits() != 0 {
                                return Err(format!(
                                    "{label32}: masked out row non-zero at b={bi},t={t},d={d}"
                                ));
                            }
                            if got16[base + d].to_bits() != 0 {
                                return Err(format!(
                                    "{label16}: masked out row non-zero at b={bi},t={t},d={d}"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // Synthetic mask-bleed negative control: omitting valid_lens on poisoned [50, 425] MUST fail.
    let (batch, seq_len, hd, heads) = (2usize, 64usize, 96usize, 4usize);
    let mut q = prng_f32(batch * seq_len * heads * hd, 4901, 0.5);
    let mut k = prng_f32(batch * seq_len * heads * hd, 4902, 0.5);
    let mut v = prng_f32(batch * seq_len * heads * hd, 4903, 0.5);
    for t in 16..seq_len {
        for idx in 0..heads * hd {
            q[t * heads * hd + idx] = 1.0e4;
            k[t * heads * hd + idx] = 1.0e4;
            v[t * heads * hd + idx] = 1.0e4;
        }
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let want_masked = cpu_bidir_attn_f64(
        &q,
        &k,
        &v,
        batch,
        seq_len,
        heads,
        heads,
        hd,
        scale,
        Some(&[16, 64]),
        None,
    );
    let bq = device
        .buffer_from_bytes(&f32_bytes(&q))
        .map_err(|e| gpu_err("bq", e))?;
    let bk = device
        .buffer_from_bytes(&f32_bytes(&k))
        .map_err(|e| gpu_err("bk", e))?;
    let bv = device
        .buffer_from_bytes(&f32_bytes(&v))
        .map_err(|e| gpu_err("bv", e))?;
    let bo = device.buffer(q.len() * 4).map_err(|e| gpu_err("bo", e))?;
    for &sched in schedules {
        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_bidir_attn_f32(
            &enc,
            &BidirAttnLaunch {
                batch_size: batch,
                seq_len,
                max_seq_len: seq_len,
                num_q_heads: heads,
                num_kv_heads: heads,
                head_dim: hd,
                scale,
                schedule: sched,
                q: &bq,
                k: &bk,
                v: &bv,
                valid_lens: None,
                cu_seqlens: None,
                out: &bo,
                q_offset_bytes: 0,
                k_offset_bytes: 0,
                v_offset_bytes: 0,
                out_offset_bytes: 0,
            },
        )
        .map_err(|e| gpu_err("bidir_unmasked", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;
        let mut got_unmasked = bo.read_f32().map_err(|e| gpu_err("read unmasked", e))?;
        let label = format!("mask_neg({sched:?})");
        if check_parity(&label, &want_masked, &mut got_unmasked, 1.0, 1.0, false).is_ok() {
            return Err(format!(
                "bidir_attn mask-bleed negative control ({sched:?}) failed to reject unmasked poisoned batch"
            ));
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Dense dilated Conv1d & utterance-wide masked GroupNorm
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_dilated_conv1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    res: Option<&[f32]>,
    valid_lens: Option<&[u32]>,
    batch: usize,
    seq_len: usize,
    in_c: usize,
    out_c: usize,
    k_size: usize,
    dilation: usize,
    padding: usize,
    act: ConvActivation,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * seq_len * out_c];
    for b in 0..batch {
        let vt = valid_lens.map_or(seq_len, |v| (v[b] as usize).min(seq_len));
        for t in 0..vt {
            for co in 0..out_c {
                let mut acc = bias.map_or(0.0, |bs| f64::from(bs[co]));
                for k in 0..k_size {
                    let tau = (t + k * dilation) as isize - padding as isize;
                    if tau < 0 || (tau as usize) >= vt {
                        continue;
                    }
                    let x_base = (b * seq_len + tau as usize) * in_c;
                    for ci in 0..in_c {
                        let wi = (co * in_c + ci) * k_size + k;
                        acc += f64::from(x[x_base + ci]) * f64::from(w[wi]);
                    }
                }
                acc = match act {
                    ConvActivation::None => acc,
                    ConvActivation::Silu => silu_f64(acc),
                    ConvActivation::GeluExact => gelu_exact_f64(acc),
                };
                let oi = (b * seq_len + t) * out_c + co;
                if let Some(r) = res {
                    acc += f64::from(r[oi]);
                }
                out[oi] = acc as f32;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_masked_group_norm_f64(
    x: &[f32],
    w: Option<&[f32]>,
    bias: Option<&[f32]>,
    valid_lens: Option<&[u32]>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    num_groups: usize,
    eps: f64,
) -> Vec<f32> {
    let gc = channels / num_groups;
    let mut out = vec![0.0f32; batch * seq_len * channels];
    for b in 0..batch {
        let vt = valid_lens.map_or(seq_len, |v| (v[b] as usize).min(seq_len));
        if vt == 0 {
            continue;
        }
        let count = (vt * gc) as f64;
        for g in 0..num_groups {
            let c0 = g * gc;
            let mut sum = 0.0f64;
            for t in 0..vt {
                for c in c0..c0 + gc {
                    sum += f64::from(x[(b * seq_len + t) * channels + c]);
                }
            }
            let mean = sum / count;
            let mut sq = 0.0f64;
            for t in 0..vt {
                for c in c0..c0 + gc {
                    let d = f64::from(x[(b * seq_len + t) * channels + c]) - mean;
                    sq += d * d;
                }
            }
            let inv_std = 1.0 / (sq / count + eps).sqrt();
            for t in 0..vt {
                for c in c0..c0 + gc {
                    let i = (b * seq_len + t) * channels + c;
                    let mut y = (f64::from(x[i]) - mean) * inv_std;
                    if let (Some(wv), Some(bv)) = (w, bias) {
                        y = y * f64::from(wv[c]) + f64::from(bv[c]);
                    }
                    out[i] = y as f32;
                }
            }
        }
    }
    out
}

fn verify_dilated_conv1d_and_masked_gn(device: &Device, stats: &mut Stats) -> Result<(), String> {
    // A. Dense dilated Conv1d: 128->256 (d=1, None+res), 256->256 (d=1,2,4,8 across Silu & GeluExact), unaligned.
    type DilatedCase = (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        ConvActivation,
        bool,
        ParamDtype,
    );
    let cases: &[DilatedCase] = &[
        (
            2,
            257,
            128,
            256,
            5,
            1,
            ConvActivation::None,
            true,
            ParamDtype::Bf16,
        ),
        (
            2,
            257,
            256,
            256,
            5,
            1,
            ConvActivation::Silu,
            false,
            ParamDtype::F32,
        ),
        (
            2,
            257,
            256,
            256,
            5,
            2,
            ConvActivation::GeluExact,
            true,
            ParamDtype::Bf16,
        ),
        (
            2,
            257,
            256,
            256,
            5,
            4,
            ConvActivation::Silu,
            false,
            ParamDtype::F32,
        ),
        (
            2,
            257,
            256,
            256,
            5,
            8,
            ConvActivation::GeluExact,
            true,
            ParamDtype::Bf16,
        ),
        (
            2,
            19,
            37,
            53,
            5,
            2,
            ConvActivation::GeluExact,
            false,
            ParamDtype::F32,
        ),
    ];
    for &(b, seq, in_c, out_c, k_size, dilation, act, with_res, dt) in cases {
        let padding = 2 * dilation;
        let vlen = [if seq > 43 { 43u32 } else { 7u32 }, seq as u32];
        let mut x = prng_f32(b * seq * in_c, 5001 + dilation as u64, 0.4);
        for t in vlen[0] as usize..seq {
            for c in 0..in_c {
                x[t * in_c + c] = f32::NAN;
            }
        }
        let w = prng_f32(out_c * in_c * k_size, 5002 + out_c as u64, 0.1);
        let bias = prng_f32(out_c, 5003, 0.1);
        let res = prng_f32(b * seq * out_c, 5004, 0.3);

        let bx = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("dc x", e))?;
        let (bw, w_ref) = upload_param(device, &w, dt)?;
        let (bb, b_ref) = upload_param(device, &bias, dt)?;
        let br = if with_res {
            Some(
                device
                    .buffer_from_bytes(&f32_bytes(&res))
                    .map_err(|e| gpu_err("dc res", e))?,
            )
        } else {
            None
        };
        let bv = device
            .buffer_from_bytes(&u32_bytes(&vlen))
            .map_err(|e| gpu_err("dc v", e))?;
        let bo = device
            .buffer(b * seq * out_c * 4)
            .map_err(|e| gpu_err("dc out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_conv1d_dilated_dense_f32(
            &enc,
            &DilatedDenseConv1dLaunch {
                batch_size: b,
                seq_len: seq,
                in_channels: in_c,
                out_channels: out_c,
                kernel_size: k_size,
                dilation,
                padding,
                activation: act,
                weight_dtype: dt,
                bias_dtype: dt,
                x: &bx,
                weight: &bw,
                bias: Some(&bb),
                residual: br.as_ref(),
                valid_lens: Some(&bv),
                out: &bo,
            },
        )
        .map_err(|e| gpu_err("conv1d_dilated", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let want = cpu_dilated_conv1d_f64(
            &x,
            &w_ref,
            Some(&b_ref),
            with_res.then_some(&res[..]),
            Some(&vlen),
            b,
            seq,
            in_c,
            out_c,
            k_size,
            dilation,
            padding,
            act,
        );
        let mut got = bo.read_f32().map_err(|e| gpu_err("read dc", e))?;
        let label =
            format!("conv1d_dilated(T={seq},in={in_c},out={out_c},d={dilation},act={act:?})");
        let (a, r) = check_parity(
            &label,
            &want,
            &mut got,
            TOL_DILATED_ABS,
            TOL_DILATED_REL,
            false,
        )?;
        stats.record(a, r, TOL_DILATED_ABS, TOL_DILATED_REL);
    }

    // B. Utterance-wide masked GroupNorm (including T=3500 full 35s clip, GroupNorm(1,256), GroupNorm(4,256), valid_len=0, in-place).
    for &(b, seq, c, groups, valid_slice) in &[
        (2usize, 257usize, 256usize, 1usize, &[43u32, 257u32][..]),
        (2, 257, 256, 4, &[0, 257]),
        (1, 3500, 256, 1, &[3411]),
    ] {
        let eps = 1.0e-5f32;
        let mut x = prng_f32(b * seq * c, 5201 + seq as u64, 1.0);
        // Add a strong per-frame shift so utterance-wide GroupNorm clearly differs from per-frame LayerNorm.
        for bi in 0..b {
            let vt = valid_slice[bi] as usize;
            for t in 0..vt {
                let shift = (t as f32) * 0.05;
                for ch in 0..c {
                    x[(bi * seq + t) * c + ch] += shift;
                }
            }
            for t in vt..seq {
                for ch in 0..c {
                    x[(bi * seq + t) * c + ch] = f32::NAN;
                }
            }
        }
        let w = prng_f32(c, 5202, 0.8);
        let bias = prng_f32(c, 5203, 0.2);

        let bx = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("gn x", e))?;
        let bx_par = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("gn x par", e))?;
        let (bw, w_ref) = upload_param(device, &w, ParamDtype::Bf16)?;
        let (bb, b_ref) = upload_param(device, &bias, ParamDtype::F32)?;
        let bv = device
            .buffer_from_bytes(&u32_bytes(valid_slice))
            .map_err(|e| gpu_err("gn v", e))?;
        let scratch_bytes = masked_group_norm_scratch_bytes(b, seq, groups)
            .map_err(|e| gpu_err("gn scratch", e))?;
        let b_scratch = device
            .buffer(scratch_bytes)
            .map_err(|e| gpu_err("gn scratch alloc", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_masked_group_norm_f32(
            &enc,
            &MaskedGroupNormLaunch {
                batch_size: b,
                seq_len: seq,
                channels: c,
                num_groups: groups,
                eps,
                weight_dtype: ParamDtype::Bf16,
                bias_dtype: ParamDtype::F32,
                x: &bx,
                weight: Some(&bw),
                bias: Some(&bb),
                valid_lens: Some(&bv),
                scratch: None,
                out: &bx, // in-place single-TG
            },
        )
        .map_err(|e| gpu_err("masked_gn", e))?;
        encode_masked_group_norm_f32(
            &enc,
            &MaskedGroupNormLaunch {
                batch_size: b,
                seq_len: seq,
                channels: c,
                num_groups: groups,
                eps,
                weight_dtype: ParamDtype::Bf16,
                bias_dtype: ParamDtype::F32,
                x: &bx_par,
                weight: Some(&bw),
                bias: Some(&bb),
                valid_lens: Some(&bv),
                scratch: Some(&b_scratch),
                out: &bx_par, // in-place multi-TG
            },
        )
        .map_err(|e| gpu_err("masked_gn_par", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let want = cpu_masked_group_norm_f64(
            &x,
            Some(&w_ref),
            Some(&b_ref),
            Some(valid_slice),
            b,
            seq,
            c,
            groups,
            f64::from(eps),
        );
        let mut got = bx.read_f32().map_err(|e| gpu_err("read gn", e))?;
        let label = format!("masked_group_norm(B={b},T={seq},C={c},G={groups})");
        let (a, r) = check_parity(
            &label,
            &want,
            &mut got,
            TOL_DILATED_ABS,
            TOL_DILATED_REL,
            false,
        )?;
        stats.record(a, r, TOL_DILATED_ABS, TOL_DILATED_REL);

        let mut got_par = bx_par.read_f32().map_err(|e| gpu_err("read gn par", e))?;
        let label_par = format!("masked_group_norm_parallel(B={b},T={seq},C={c},G={groups})");
        let (ap, rp) = check_parity(
            &label_par,
            &want,
            &mut got_par,
            TOL_DILATED_ABS,
            TOL_DILATED_REL,
            false,
        )?;
        stats.record(ap, rp, TOL_DILATED_ABS, TOL_DILATED_REL);

        // Verify utterance-wide reduction differs from per-frame LayerNorm on shifted valid batch.
        if groups == 1 && b == 2 && valid_slice[0] > 10 {
            let t0_mean: f64 = (0..c).map(|ch| f64::from(x[ch])).sum::<f64>() / c as f64;
            let t0_var: f64 = (0..c)
                .map(|ch| (f64::from(x[ch]) - t0_mean).powi(2))
                .sum::<f64>()
                / c as f64;
            let ln_val = ((f64::from(x[0]) - t0_mean) / (t0_var + f64::from(eps)).sqrt())
                * f64::from(w_ref[0])
                + f64::from(b_ref[0]);
            if (f64::from(got[0]) - ln_val).abs() < 0.2 {
                return Err("masked_group_norm matched per-frame LayerNorm instead of utterance-wide GroupNorm".to_owned());
            }
        }
    }

    // C. Row-wise exact log-softmax with sparse target-column gather (odd vocab=14965 + aligned vocab=256).
    for &(rows, vocab, num_cols) in &[(13usize, 14_965usize, 67usize), (7, 256, 32)] {
        let logits = prng_f32(rows * vocab, 5301 + vocab as u64, 4.0);
        let col_ids: Vec<u32> = (0..num_cols)
            .map(|j| ((j * 211 + 17) % vocab) as u32)
            .collect();
        let b_logits = device
            .buffer_from_bytes(&f32_bytes(&logits))
            .map_err(|e| gpu_err("lsm logits", e))?;
        let b_cols = device
            .buffer_from_bytes(&u32_bytes(&col_ids))
            .map_err(|e| gpu_err("lsm cols", e))?;
        let b_out = device
            .buffer(rows * num_cols * size_of::<f32>())
            .map_err(|e| gpu_err("lsm out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_log_softmax_gather_cols_f32(
            &enc,
            &LogSoftmaxGatherLaunch {
                rows,
                vocab_size: vocab,
                num_cols,
                logits: &b_logits,
                logits_offset_bytes: 0,
                col_ids: &b_cols,
                out: &b_out,
                out_offset_bytes: 0,
            },
        )
        .map_err(|e| gpu_err("log_softmax_gather", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut want = vec![0.0f32; rows * num_cols];
        for r in 0..rows {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let max_v = row
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |a, x| a.max(f64::from(x)));
            let sum_exp: f64 = row.iter().map(|&x| (f64::from(x) - max_v).exp()).sum();
            let lse = max_v + sum_exp.ln();
            for (j, &c) in col_ids.iter().enumerate() {
                want[r * num_cols + j] = (f64::from(row[c as usize]) - lse) as f32;
            }
        }
        let mut got = b_out.read_f32().map_err(|e| gpu_err("read lsm", e))?;
        let label = format!("log_softmax_gather_cols(R={rows},V={vocab},C={num_cols})");
        let (a, r) = check_parity(&label, &want, &mut got, TOL_F32_ABS, TOL_F32_REL, false)?;
        stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);
    }

    // D. Batched decoder fused self-KV write, 1-pass GQA causal attn, batched cross-attn, & strided gather.
    for &(b, q_len, pos, max_seq, n_qh, n_kvh, hd) in &[
        (3usize, 6usize, 0usize, 32usize, 8usize, 4usize, 128usize),
        (3, 1, 19, 32, 8, 4, 128),
        (2, 1, 11, 24, 4, 2, 96),
    ] {
        let eps = 2.44140625e-10_f64 as f32;
        let theta = 10_000.0_f32;
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let k_in = prng_f32(b * q_len * n_kvh * hd, 5401 + hd as u64, 0.7);
        let v_in = prng_f32(b * q_len * n_kvh * hd, 5402 + hd as u64, 0.7);
        let k_norm_w = prng_f32(hd, 5403 + hd as u64, 0.9);
        let mut k_cache_ref = prng_f32(b * max_seq * n_kvh * hd, 5404 + hd as u64, 0.5);
        let mut v_cache_ref = prng_f32(b * max_seq * n_kvh * hd, 5405 + hd as u64, 0.5);

        let b_kin = device
            .buffer_from_bytes(&f32_bytes(&k_in))
            .map_err(|e| gpu_err("kv kin", e))?;
        let b_vin = device
            .buffer_from_bytes(&f32_bytes(&v_in))
            .map_err(|e| gpu_err("kv vin", e))?;
        let b_kw = device
            .buffer_from_bytes(&f32_bytes(&k_norm_w))
            .map_err(|e| gpu_err("kv kw", e))?;
        let b_kc = device
            .buffer_from_bytes(&f32_bytes(&k_cache_ref))
            .map_err(|e| gpu_err("kv kc", e))?;
        let b_vc = device
            .buffer_from_bytes(&f32_bytes(&v_cache_ref))
            .map_err(|e| gpu_err("kv vc", e))?;

        let q_vec = prng_f32(b * q_len * n_qh * hd, 5406 + hd as u64, 0.6);
        let b_q = device
            .buffer_from_bytes(&f32_bytes(&q_vec))
            .map_err(|e| gpu_err("causal q", e))?;
        let b_attn_out = device
            .buffer(b * q_len * n_qh * hd * size_of::<f32>())
            .map_err(|e| gpu_err("causal out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_self_kv_cache_write_f32(
            &enc,
            &SelfKvCacheWriteLaunch {
                batch_size: b,
                q_len,
                num_kv_heads: n_kvh,
                head_dim: hd,
                pos,
                max_seq,
                eps,
                rope_theta: theta,
                k_in: &b_kin,
                v_in: &b_vin,
                k_norm_weight: &b_kw,
                k_cache: &b_kc,
                v_cache: &b_vc,
            },
        )
        .map_err(|e| gpu_err("self_kv_write", e))?;
        encode_decode_causal_attn_online_f32(
            &enc,
            &DecodeCausalAttnLaunch {
                batch_size: b,
                q_len,
                num_q_heads: n_qh,
                num_kv_heads: n_kvh,
                head_dim: hd,
                pos,
                max_seq,
                scale,
                q: &b_q,
                k_cache: &b_kc,
                v_cache: &b_vc,
                out: &b_attn_out,
            },
        )
        .map_err(|e| gpu_err("decode_causal_attn", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        // FP64 reference for self_kv_cache_write_f32.
        let half_d = hd / 2;
        for bi in 0..b {
            for t in 0..q_len {
                for h in 0..n_kvh {
                    let s_off = ((bi * q_len + t) * n_kvh + h) * hd;
                    let d_off = ((bi * max_seq + pos + t) * n_kvh + h) * hd;
                    let ss: f64 = (0..hd).map(|d| f64::from(k_in[s_off + d]).powi(2)).sum();
                    let rrms = 1.0 / (ss / hd as f64 + f64::from(eps)).sqrt();
                    let p_f = (pos + t) as f64;
                    for i in 0..half_d {
                        let x0 = f64::from(k_in[s_off + i]) * rrms * f64::from(k_norm_w[i]);
                        let x1 = f64::from(k_in[s_off + i + half_d])
                            * rrms
                            * f64::from(k_norm_w[i + half_d]);
                        let inv_f = 1.0 / f64::from(theta).powf((2 * i) as f64 / hd as f64);
                        let ang = p_f * inv_f;
                        let (s, c) = ang.sin_cos();
                        k_cache_ref[d_off + i] = (x0 * c - x1 * s) as f32;
                        k_cache_ref[d_off + i + half_d] = (x1 * c + x0 * s) as f32;
                        v_cache_ref[d_off + i] = v_in[s_off + i];
                        v_cache_ref[d_off + i + half_d] = v_in[s_off + i + half_d];
                    }
                }
            }
        }
        let mut got_kc = b_kc.read_f32().map_err(|e| gpu_err("read kc", e))?;
        let (ak, rk) = check_parity(
            &format!("self_kv_write_k(B={b},Q={q_len},D={hd})"),
            &k_cache_ref,
            &mut got_kc,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(ak, rk, TOL_F32_ABS, TOL_F32_REL);

        // FP64 reference for decode_causal_attn_online_f32.
        let mut want_attn = vec![0.0f32; b * q_len * n_qh * hd];
        let gqa = n_qh / n_kvh;
        for bi in 0..b {
            for qi in 0..q_len {
                let kv_len = pos + qi + 1;
                for qh in 0..n_qh {
                    let kvh = qh / gqa;
                    let q_off = ((bi * q_len + qi) * n_qh + qh) * hd;
                    let mut scores = vec![0.0f64; kv_len];
                    let mut max_s = f64::NEG_INFINITY;
                    for (t, score_slot) in scores.iter_mut().enumerate().take(kv_len) {
                        let k_off = ((bi * max_seq + t) * n_kvh + kvh) * hd;
                        let dot: f64 = (0..hd)
                            .map(|d| {
                                f64::from(q_vec[q_off + d]) * f64::from(k_cache_ref[k_off + d])
                            })
                            .sum();
                        let s = dot * f64::from(scale);
                        *score_slot = s;
                        max_s = max_s.max(s);
                    }
                    let mut sum_e = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (t, &score_w) in scores.iter().enumerate().take(kv_len) {
                            let v_off = ((bi * max_seq + t) * n_kvh + kvh) * hd;
                            acc += (score_w / sum_e) * f64::from(v_cache_ref[v_off + d]);
                        }
                        want_attn[q_off + d] = acc as f32;
                    }
                }
            }
        }
        let mut got_attn = b_attn_out
            .read_f32()
            .map_err(|e| gpu_err("read causal", e))?;
        let (aa, ra) = check_parity(
            &format!("decode_causal_attn_online(B={b},Q={q_len},pos={pos},D={hd})"),
            &want_attn,
            &mut got_attn,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(aa, ra, TOL_F32_ABS, TOL_F32_REL);
    }

    // E. Batched cross-attention with unequal valid_kv_lens (including valid_len == 0) + strided gather.
    {
        let (b, q_len, enc_seq, n_h, hd) = (3usize, 6usize, 29usize, 8usize, 128usize);
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let valid_lens = [0u32, 13u32, 29u32];
        let q_vec = prng_f32(b * q_len * n_h * hd, 5501, 0.5);
        let k_vec = prng_f32(b * enc_seq * n_h * hd, 5502, 0.5);
        let v_vec = prng_f32(b * enc_seq * n_h * hd, 5503, 0.5);
        let b_q = device
            .buffer_from_bytes(&f32_bytes(&q_vec))
            .map_err(|e| gpu_err("xattn q", e))?;
        let b_k = device
            .buffer_from_bytes(&f32_bytes(&k_vec))
            .map_err(|e| gpu_err("xattn k", e))?;
        let b_v = device
            .buffer_from_bytes(&f32_bytes(&v_vec))
            .map_err(|e| gpu_err("xattn v", e))?;
        let b_vl = device
            .buffer_from_bytes(&u32_bytes(&valid_lens))
            .map_err(|e| gpu_err("xattn vl", e))?;
        let b_out = device
            .buffer(b * q_len * n_h * hd * size_of::<f32>())
            .map_err(|e| gpu_err("xattn out", e))?;
        let b_gathered = device
            .buffer(b * n_h * hd * size_of::<f32>())
            .map_err(|e| gpu_err("gather out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_decode_cross_attn_batched_f32(
            &enc,
            &DecodeCrossAttnLaunch {
                batch_size: b,
                q_len,
                enc_seq_len: enc_seq,
                num_heads: n_h,
                head_dim: hd,
                scale,
                q: &b_q,
                k_cache: &b_k,
                v_cache: &b_v,
                valid_kv_lens: &b_vl,
                out: &b_out,
            },
        )
        .map_err(|e| gpu_err("decode_cross_attn", e))?;
        encode_gather_strided_rows_f32(&enc, b, q_len, q_len - 1, n_h * hd, &b_out, &b_gathered)
            .map_err(|e| gpu_err("gather_strided", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut want_x = vec![0.0f32; b * q_len * n_h * hd];
        for (bi, &vl_raw) in valid_lens.iter().enumerate().take(b) {
            let vl = vl_raw as usize;
            if vl == 0 {
                continue;
            }
            for qi in 0..q_len {
                for h in 0..n_h {
                    let q_off = ((bi * q_len + qi) * n_h + h) * hd;
                    let mut scores = vec![0.0f64; vl];
                    let mut max_s = f64::NEG_INFINITY;
                    for (t, score_slot) in scores.iter_mut().enumerate().take(vl) {
                        let k_off = ((bi * enc_seq + t) * n_h + h) * hd;
                        let dot: f64 = (0..hd)
                            .map(|d| f64::from(q_vec[q_off + d]) * f64::from(k_vec[k_off + d]))
                            .sum();
                        let s = dot * f64::from(scale);
                        *score_slot = s;
                        max_s = max_s.max(s);
                    }
                    let mut sum_e = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (t, &score_w) in scores.iter().enumerate().take(vl) {
                            let v_off = ((bi * enc_seq + t) * n_h + h) * hd;
                            acc += (score_w / sum_e) * f64::from(v_vec[v_off + d]);
                        }
                        want_x[q_off + d] = acc as f32;
                    }
                }
            }
        }
        let mut got_x = b_out.read_f32().map_err(|e| gpu_err("read xattn", e))?;
        let (ax, rx) = check_parity(
            "decode_cross_attn_batched(B=3,Q=6,T=29,D=128)",
            &want_x,
            &mut got_x,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(ax, rx, TOL_F32_ABS, TOL_F32_REL);

        let mut want_g = vec![0.0f32; b * n_h * hd];
        for bi in 0..b {
            let src_start = (bi * q_len + (q_len - 1)) * n_h * hd;
            want_g[bi * n_h * hd..(bi + 1) * n_h * hd]
                .copy_from_slice(&want_x[src_start..src_start + n_h * hd]);
        }
        let mut got_g = b_gathered
            .read_f32()
            .map_err(|e| gpu_err("read gather", e))?;
        let (ag, rg) = check_parity(
            "gather_strided_rows(B=3,stride=6,off=5,cols=1024)",
            &want_g,
            &mut got_g,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(ag, rg, TOL_F32_ABS, TOL_F32_REL);
    }

    // Verify P1.3 stacked/interleaved SwiGLU (F32 + F16), qkv_split_qk_rmsnorm_rope_f32
    // (full QKV + cross-KV), and decoder_self_qkv_prep_f32 against FP64 references.
    verify_stacked_qkv_and_swiglu(device, stats)?;
    Ok(())
}

fn verify_stacked_qkv_and_swiglu(device: &Device, stats: &mut Stats) -> Result<(), String> {
    // 1. Interleaved SwiGLU (`[rows, 2 * cols]`) for F32 and F16 (with padded tail rows).
    {
        let rows = 5usize;
        let padded_rows = 8usize;
        let cols = 128usize;
        let gate_up = prng_f32(rows * 2 * cols, 6101, 1.5);
        let gb = prng_f32(cols, 6102, 0.3);
        let ub = prng_f32(cols, 6103, 0.3);

        let b_gu = device
            .buffer_from_bytes(&f32_bytes(&gate_up))
            .map_err(|e| gpu_err("swiglu_inter gu", e))?;
        let b_gb = device
            .buffer_from_bytes(&f32_bytes(&gb))
            .map_err(|e| gpu_err("swiglu_inter gb", e))?;
        let b_ub = device
            .buffer_from_bytes(&f32_bytes(&ub))
            .map_err(|e| gpu_err("swiglu_inter ub", e))?;
        let b_out_f32 = device
            .buffer(rows * cols * size_of::<f32>())
            .map_err(|e| gpu_err("swiglu_inter out_f32", e))?;
        let b_out_f16 = device
            .buffer(padded_rows * cols * size_of::<u16>())
            .map_err(|e| gpu_err("swiglu_inter out_f16", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_swiglu_bias_interleaved_f32(
            &enc,
            &SwigluBiasInterleavedLaunch {
                rows,
                cols,
                gate_bias_dtype: ParamDtype::F32,
                up_bias_dtype: ParamDtype::F32,
                gate_up: &b_gu,
                gate_bias: Some(&b_gb),
                up_bias: Some(&b_ub),
                out: &b_out_f32,
            },
        )
        .map_err(|e| gpu_err("swiglu_inter_f32", e))?;
        encode_swiglu_bias_interleaved_to_f16(
            &enc,
            &SwigluBiasInterleavedToF16Launch {
                rows,
                cols,
                padded_rows,
                gate_bias_dtype: ParamDtype::F32,
                up_bias_dtype: ParamDtype::F32,
                gate_up: &b_gu,
                gate_bias: Some(&b_gb),
                up_bias: Some(&b_ub),
                out: &b_out_f16,
            },
        )
        .map_err(|e| gpu_err("swiglu_inter_f16", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut want_f32 = vec![0.0f32; rows * cols];
        let mut want_f16 = vec![0.0f32; padded_rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let g = f64::from(gate_up[r * 2 * cols + c]) + f64::from(gb[c]);
                let u = f64::from(gate_up[r * 2 * cols + cols + c]) + f64::from(ub[c]);
                let v = (g / (1.0 + (-g).exp())) * u;
                want_f32[r * cols + c] = v as f32;
                want_f16[r * cols + c] = (v as f32).clamp(-65504.0, 65504.0);
            }
        }
        let mut got_f32 = b_out_f32
            .read_f32()
            .map_err(|e| gpu_err("read swiglu_inter_f32", e))?;
        let (a32, r32) = check_parity(
            "swiglu_bias_interleaved_f32(5x128)",
            &want_f32,
            &mut got_f32,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(a32, r32, TOL_F32_ABS, TOL_F32_REL);

        let mut got_f16 = read_f16_as_f32(&b_out_f16, padded_rows * cols)?;
        let (a16, r16) = check_parity(
            "swiglu_bias_interleaved_to_f16(5->8x128)",
            &want_f16,
            &mut got_f16,
            TOL_F16_ABS,
            TOL_F16_REL,
            false,
        )?;
        stats.record(a16, r16, TOL_F16_ABS, TOL_F16_REL);
    }

    // 2. `qkv_split_qk_rmsnorm_rope_f32`: full encoder QKV (with valid_lens + bias) + cross-KV.
    {
        let b = 2usize;
        let t = 7usize;
        let qh = 8usize;
        let kvh = 8usize;
        let hd = 128usize;
        let q_dim = qh * hd;
        let kv_dim = kvh * hd;
        let qkv_dim = q_dim + 2 * kv_dim;
        let eps = 1e-5_f32;
        let theta = 10000.0_f32;
        let valid_lens = [5u32, 7u32];

        let qkv = prng_f32(b * t * qkv_dim, 6201, 0.8);
        let qkv_bias = prng_f32(qkv_dim, 6202, 0.2);
        let qnw = prng_f32(hd, 6203, 0.5);
        let knw = prng_f32(hd, 6204, 0.5);

        let b_qkv = device
            .buffer_from_bytes(&f32_bytes(&qkv))
            .map_err(|e| gpu_err("qkv_split qkv", e))?;
        let b_bias = device
            .buffer_from_bytes(&f32_bytes(&qkv_bias))
            .map_err(|e| gpu_err("qkv_split bias", e))?;
        let b_qnw = device
            .buffer_from_bytes(&f32_bytes(&qnw))
            .map_err(|e| gpu_err("qkv_split qnw", e))?;
        let b_knw = device
            .buffer_from_bytes(&f32_bytes(&knw))
            .map_err(|e| gpu_err("qkv_split knw", e))?;
        let b_vl = device
            .buffer_from_bytes(&u32_bytes(&valid_lens))
            .map_err(|e| gpu_err("qkv_split vl", e))?;
        let b_q = device
            .buffer(b * t * q_dim * size_of::<f32>())
            .map_err(|e| gpu_err("qkv_split q_out", e))?;
        let b_k = device
            .buffer(b * t * kv_dim * size_of::<f32>())
            .map_err(|e| gpu_err("qkv_split k_out", e))?;
        let b_v = device
            .buffer(b * t * kv_dim * size_of::<f32>())
            .map_err(|e| gpu_err("qkv_split v_out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_qkv_split_qk_rmsnorm_rope_f32(
            &enc,
            &QkvSplitQkRmsNormRopeLaunch {
                batch_size: b,
                seq_len: t,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim: hd,
                rotary_dim: hd,
                pos_offset: 0,
                eps,
                rope_theta: theta,
                bias_dtype: ParamDtype::F32,
                qkv: &b_qkv,
                qkv_bias: Some(&b_bias),
                q_norm_weight: Some(&b_qnw),
                k_norm_weight: &b_knw,
                valid_lens: Some(&b_vl),
                q_out: Some(&b_q),
                k_out: &b_k,
                v_out: &b_v,
            },
        )
        .map_err(|e| gpu_err("qkv_split", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut q_pre = vec![0.0f32; b * t * q_dim];
        let mut k_pre = vec![0.0f32; b * t * kv_dim];
        let mut want_v = vec![0.0f32; b * t * kv_dim];
        for (bi, &vl_raw) in valid_lens.iter().enumerate().take(b) {
            let vl = vl_raw as usize;
            for ti in 0..t {
                let row = bi * t + ti;
                for c in 0..q_dim {
                    q_pre[row * q_dim + c] = qkv[row * qkv_dim + c] + qkv_bias[c];
                }
                for c in 0..kv_dim {
                    k_pre[row * kv_dim + c] = qkv[row * qkv_dim + q_dim + c] + qkv_bias[q_dim + c];
                    if ti < vl {
                        want_v[row * kv_dim + c] =
                            qkv[row * qkv_dim + q_dim + kv_dim + c] + qkv_bias[q_dim + kv_dim + c];
                    }
                }
            }
        }
        let want_q = cpu_qk_rmsnorm_rope_f64(
            &q_pre,
            &qnw,
            b,
            t,
            qh,
            hd,
            hd,
            f64::from(eps),
            f64::from(theta),
            0,
            None,
            Some(&valid_lens),
            None,
        );
        let want_k = cpu_qk_rmsnorm_rope_f64(
            &k_pre,
            &knw,
            b,
            t,
            kvh,
            hd,
            hd,
            f64::from(eps),
            f64::from(theta),
            0,
            None,
            Some(&valid_lens),
            None,
        );

        let mut got_q = b_q.read_f32().map_err(|e| gpu_err("read q", e))?;
        let mut got_k = b_k.read_f32().map_err(|e| gpu_err("read k", e))?;
        let mut got_v = b_v.read_f32().map_err(|e| gpu_err("read v", e))?;
        for (lbl, want, got) in [
            ("qkv_split_q(B=2,T=7,H=8,D=128)", &want_q, &mut got_q),
            ("qkv_split_k(B=2,T=7,H=8,D=128)", &want_k, &mut got_k),
            ("qkv_split_v(B=2,T=7,H=8,D=128)", &want_v, &mut got_v),
        ] {
            let (a, r) = check_parity(lbl, want, got, TOL_F32_ABS, TOL_F32_REL, false)?;
            stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);
        }

        // Cross-KV mode (`num_q_heads == 0, rotary_dim == 0`).
        let kv_stacked = prng_f32(b * t * 2 * kv_dim, 6211, 0.8);
        let b_kv_s = device
            .buffer_from_bytes(&f32_bytes(&kv_stacked))
            .map_err(|e| gpu_err("cross_kv_split in", e))?;
        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_qkv_split_qk_rmsnorm_rope_f32(
            &enc,
            &QkvSplitQkRmsNormRopeLaunch {
                batch_size: b,
                seq_len: t,
                num_q_heads: 0,
                num_kv_heads: kvh,
                head_dim: hd,
                rotary_dim: 0,
                pos_offset: 0,
                eps,
                rope_theta: theta,
                bias_dtype: ParamDtype::F32,
                qkv: &b_kv_s,
                qkv_bias: None,
                q_norm_weight: None,
                k_norm_weight: &b_knw,
                valid_lens: None,
                q_out: None,
                k_out: &b_k,
                v_out: &b_v,
            },
        )
        .map_err(|e| gpu_err("cross_kv_split", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut ck_pre = vec![0.0f32; b * t * kv_dim];
        let mut want_cv = vec![0.0f32; b * t * kv_dim];
        for row in 0..(b * t) {
            ck_pre[row * kv_dim..(row + 1) * kv_dim]
                .copy_from_slice(&kv_stacked[row * 2 * kv_dim..row * 2 * kv_dim + kv_dim]);
            want_cv[row * kv_dim..(row + 1) * kv_dim]
                .copy_from_slice(&kv_stacked[row * 2 * kv_dim + kv_dim..(row + 1) * 2 * kv_dim]);
        }
        let want_ck = cpu_qk_rmsnorm_rope_f64(
            &ck_pre,
            &knw,
            b,
            t,
            kvh,
            hd,
            0,
            f64::from(eps),
            f64::from(theta),
            0,
            None,
            None,
            None,
        );
        let mut got_ck = b_k.read_f32().map_err(|e| gpu_err("read ck", e))?;
        let mut got_cv = b_v.read_f32().map_err(|e| gpu_err("read cv", e))?;
        let (ack, rck) = check_parity(
            "cross_kv_split_k(B=2,T=7,H=8,D=128)",
            &want_ck,
            &mut got_ck,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(ack, rck, TOL_F32_ABS, TOL_F32_REL);
        let (acv, rcv) = check_parity(
            "cross_kv_split_v(B=2,T=7,H=8,D=128)",
            &want_cv,
            &mut got_cv,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        stats.record(acv, rcv, TOL_F32_ABS, TOL_F32_REL);
    }

    // 3. `decoder_self_qkv_prep_f32` (batched GQA 8:4, `pos = 6, q_len = 3, max_seq = 16`).
    {
        let b = 3usize;
        let q_len = 3usize;
        let pos = 6usize;
        let max_seq = 16usize;
        let qh = 8usize;
        let kvh = 4usize;
        let hd = 128usize;
        let q_dim = qh * hd;
        let kv_dim = kvh * hd;
        let qkv_dim = q_dim + 2 * kv_dim;
        let eps = 1e-5_f32;
        let theta = 10000.0_f32;

        let qkv = prng_f32(b * q_len * qkv_dim, 6301, 0.7);
        let qnw = prng_f32(hd, 6302, 0.5);
        let knw = prng_f32(hd, 6303, 0.5);

        let b_qkv = device
            .buffer_from_bytes(&f32_bytes(&qkv))
            .map_err(|e| gpu_err("dec_qkv_prep in", e))?;
        let b_qnw = device
            .buffer_from_bytes(&f32_bytes(&qnw))
            .map_err(|e| gpu_err("dec_qkv_prep qnw", e))?;
        let b_knw = device
            .buffer_from_bytes(&f32_bytes(&knw))
            .map_err(|e| gpu_err("dec_qkv_prep knw", e))?;
        let b_q = device
            .buffer(b * q_len * q_dim * size_of::<f32>())
            .map_err(|e| gpu_err("dec_qkv_prep q", e))?;
        let zeros = vec![0.0f32; b * max_seq * kv_dim];
        let b_kc = device
            .buffer_from_bytes(&f32_bytes(&zeros))
            .map_err(|e| gpu_err("dec_qkv_prep kc", e))?;
        let b_vc = device
            .buffer_from_bytes(&f32_bytes(&zeros))
            .map_err(|e| gpu_err("dec_qkv_prep vc", e))?;

        let enc = device.encode().map_err(|e| gpu_err("enc", e))?;
        encode_decoder_self_qkv_prep_f32(
            &enc,
            &DecoderSelfQkvPrepLaunch {
                batch_size: b,
                q_len,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim: hd,
                pos,
                max_seq,
                eps,
                rope_theta: theta,
                qkv: &b_qkv,
                q_norm_weight: &b_qnw,
                k_norm_weight: &b_knw,
                q_out: &b_q,
                k_cache: &b_kc,
                v_cache: &b_vc,
            },
        )
        .map_err(|e| gpu_err("decoder_self_qkv_prep", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut q_pre = vec![0.0f32; b * q_len * q_dim];
        let mut k_pre = vec![0.0f32; b * q_len * kv_dim];
        let mut want_vc = vec![0.0f32; b * max_seq * kv_dim];
        for bi in 0..b {
            for qi in 0..q_len {
                let row = bi * q_len + qi;
                q_pre[row * q_dim..(row + 1) * q_dim]
                    .copy_from_slice(&qkv[row * qkv_dim..row * qkv_dim + q_dim]);
                k_pre[row * kv_dim..(row + 1) * kv_dim]
                    .copy_from_slice(&qkv[row * qkv_dim + q_dim..row * qkv_dim + q_dim + kv_dim]);
                let dst_row = bi * max_seq + pos + qi;
                want_vc[dst_row * kv_dim..(dst_row + 1) * kv_dim]
                    .copy_from_slice(&qkv[row * qkv_dim + q_dim + kv_dim..(row + 1) * qkv_dim]);
            }
        }
        let want_q = cpu_qk_rmsnorm_rope_f64(
            &q_pre,
            &qnw,
            b,
            q_len,
            qh,
            hd,
            hd,
            f64::from(eps),
            f64::from(theta),
            pos as u32,
            None,
            None,
            None,
        );
        let k_normed = cpu_qk_rmsnorm_rope_f64(
            &k_pre,
            &knw,
            b,
            q_len,
            kvh,
            hd,
            hd,
            f64::from(eps),
            f64::from(theta),
            pos as u32,
            None,
            None,
            None,
        );
        let mut want_kc = vec![0.0f32; b * max_seq * kv_dim];
        for bi in 0..b {
            for qi in 0..q_len {
                let row = bi * q_len + qi;
                let dst_row = bi * max_seq + pos + qi;
                want_kc[dst_row * kv_dim..(dst_row + 1) * kv_dim]
                    .copy_from_slice(&k_normed[row * kv_dim..(row + 1) * kv_dim]);
            }
        }

        let mut got_q = b_q.read_f32().map_err(|e| gpu_err("read dec q", e))?;
        let mut got_kc = b_kc.read_f32().map_err(|e| gpu_err("read dec kc", e))?;
        let mut got_vc = b_vc.read_f32().map_err(|e| gpu_err("read dec vc", e))?;
        for (lbl, want, got) in [
            ("decoder_self_qkv_prep_q(B=3,Q=3,8:4)", &want_q, &mut got_q),
            (
                "decoder_self_qkv_prep_kc(B=3,Q=3,8:4)",
                &want_kc,
                &mut got_kc,
            ),
            (
                "decoder_self_qkv_prep_vc(B=3,Q=3,8:4)",
                &want_vc,
                &mut got_vc,
            ),
        ] {
            let (a, r) = check_parity(lbl, want, got, TOL_F32_ABS, TOL_F32_REL, false)?;
            stats.record(a, r, TOL_F32_ABS, TOL_F32_REL);
        }
    }

    Ok(())
}

/// Entry point for the `"conformer_asr"` verification suite.
pub(super) fn verify_conformer_asr(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    let kernels = required_conformer_kernels();
    let device = open_device(&kernels)?;
    let mut stats = Stats::new();
    let mut inject_first = inject_perturbation;

    verify_conv2d_subsampling(&device, &mut stats, &mut inject_first)?;
    verify_conformer_epilogues_and_conv(&device, &mut stats)?;
    verify_qk_rmsnorm_rope(&device, &mut stats)?;
    verify_bidir_attn(&device, &mut stats)?;
    verify_dilated_conv1d_and_masked_gn(&device, &mut stats)?;

    Ok(SuiteOutcome::Passed {
        cases: stats.cases,
        max_abs: stats.max_abs,
        max_rel: stats.max_rel,
        tol_abs: stats.tol_abs,
        tol_rel: stats.tol_rel,
    })
}

#[cfg(test)]
mod tests {
    use super::verify_conformer_asr;

    #[test]
    fn conformer_asr_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(verify_conformer_asr(false).is_ok());
        assert!(verify_conformer_asr(true).is_err());
    }
}
