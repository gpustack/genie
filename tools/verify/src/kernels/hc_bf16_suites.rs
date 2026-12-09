//! Shipped Metal kernel verification suite for single-output BF16 HC norm
//! (`hc_inject_scale_add_rmsnorm_bf16`) and companion BF16 inter-op activation
//! kernels (`grouped_rmsnorm_bf16`, `hc_split_silu_inject_to_bf16`,
//! `hc_gated_mix_bf16`, `gdn_norm_sigmoid_to_bf16`, `mul_sigmoid_to_bf16`).

use std::mem::size_of;

use metal::nn::activation::RawBf16Act;
use metal::nn::gated_hc::{GroupedRmsNormShape, HcGatedMixShape, HcInjectRmsNormShape};
use metal::nn::hc_bf16::{
    encode_gdn_norm_sigmoid_to_bf16_into, encode_grouped_rmsnorm_bf16_into,
    encode_hc_gated_mix_bf16_into, encode_hc_inject_scale_add_rmsnorm_bf16_into,
    encode_hc_split_silu_inject_to_bf16_into, encode_mul_sigmoid_to_bf16_into,
    required_hc_bf16_kernels,
};
use metal::nn::Buffer;

use super::{check_parity, f32_bytes, open_device, prng_f32, u16_bytes, SuiteOutcome};

const TOL_F32_ABS: f32 = 2e-4;
const TOL_F32_REL: f32 = 2e-4;
const TOL_BF16_ABS: f32 = 2e-2;
const TOL_BF16_REL: f32 = 1.5e-2;

fn gpu_err(ctx: &str, err: impl std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

#[inline]
fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_slice_to_bf16_u16(vals: &[f32]) -> Vec<u16> {
    vals.iter().map(|&v| f32_to_bf16_rne(v)).collect()
}

fn read_bf16_u16(buf: &Buffer, count: usize) -> Result<Vec<u16>, String> {
    let raw = buf
        .read_range(0, count * size_of::<u16>())
        .map_err(|e| gpu_err("read_bf16_u16", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

fn read_f32(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * size_of::<f32>())
        .map_err(|e| gpu_err("read_f32", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_bf16_as_f32(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    Ok(read_bf16_u16(buf, count)?
        .into_iter()
        .map(bf16_to_f32)
        .collect())
}

fn verify_tail_zero_padded(
    label: &str,
    buf: &Buffer,
    rows: usize,
    zero_padded_rows: usize,
    cols: usize,
) -> Result<(), String> {
    if zero_padded_rows <= rows {
        return Ok(());
    }
    let all = read_bf16_u16(buf, zero_padded_rows * cols)?;
    for (idx, &bits) in all[rows * cols..].iter().enumerate() {
        if bits != 0 {
            return Err(format!(
                "{label}: non-zero BF16 tail padding at tail elem {idx} (bits=0x{bits:04x})"
            ));
        }
    }
    Ok(())
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[allow(clippy::too_many_arguments)]
fn cpu_hc_inject_rmsnorm_f64(
    hyper_in: &[f32],
    branch: &[f32],
    inject_w: &[f32],
    norm_w: &[f32],
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut hyper_out = vec![0.0f32; tokens * hc_count * hidden_size];
    let mut norm_out = vec![0.0f32; tokens * hc_count * hidden_size];
    for t in 0..tokens {
        for s in 0..hc_count {
            let iw = f64::from(inject_w[t * hc_count + s]);
            let base = (t * hc_count + s) * hidden_size;
            let mut sum_sq = 0.0f64;
            for d in 0..hidden_size {
                let b = f64::from(branch[t * hidden_size + d]);
                let h = f64::from(hyper_in[base + d]) + b * iw;
                hyper_out[base + d] = h as f32;
                sum_sq += h * h;
            }
            let inv = 1.0 / (sum_sq / (hidden_size as f64) + f64::from(eps)).sqrt();
            for d in 0..hidden_size {
                let v =
                    f64::from(hyper_out[base + d]) * inv * f64::from(norm_w[s * hidden_size + d]);
                norm_out[base + d] = bf16_to_f32(f32_to_bf16_rne(v as f32));
            }
        }
    }
    (hyper_out, norm_out)
}

fn cpu_grouped_rmsnorm_f64(
    x: &[f32],
    w: &[f32],
    tokens: usize,
    groups: usize,
    group_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * groups * group_dim];
    for t in 0..tokens {
        for g in 0..groups {
            let base = (t * groups + g) * group_dim;
            let mut sum_sq = 0.0f64;
            for d in 0..group_dim {
                let v = f64::from(x[base + d]);
                sum_sq += v * v;
            }
            let inv = 1.0 / (sum_sq / (group_dim as f64) + f64::from(eps)).sqrt();
            for d in 0..group_dim {
                let v = f64::from(x[base + d]) * inv * f64::from(w[g * group_dim + d]);
                out[base + d] = bf16_to_f32(f32_to_bf16_rne(v as f32));
            }
        }
    }
    out
}

fn cpu_hc_split_silu_inject_f64(
    src: &[f32],
    tokens: usize,
    lowrank: usize,
    num_streams: usize,
    inv_scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let cols = lowrank + num_streams;
    let mut down = vec![0.0f32; tokens * lowrank];
    let mut inject = vec![0.0f32; tokens * num_streams];
    for t in 0..tokens {
        for j in 0..lowrank {
            let v = silu_f64(f64::from(src[t * cols + j]) * f64::from(inv_scale)) as f32;
            down[t * lowrank + j] = bf16_to_f32(f32_to_bf16_rne(v));
        }
        for s in 0..num_streams {
            let v = (2.0
                * sigmoid_f64(f64::from(src[t * cols + lowrank + s]) * f64::from(inv_scale)))
                as f32;
            inject[t * num_streams + s] = v;
        }
    }
    (down, inject)
}

fn cpu_hc_gated_mix_f64(
    normed_bf16: &[u16],
    up_gate: &[f32],
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut mixed_f32 = vec![0.0f32; tokens * hidden_size];
    let mut mixed_bf16 = vec![0.0f32; tokens * hidden_size];
    for t in 0..tokens {
        for d in 0..hidden_size {
            let mut acc = 0.0f64;
            for s in 0..hc_count {
                let idx = (t * hc_count + s) * hidden_size + d;
                let x = f64::from(bf16_to_f32(normed_bf16[idx]));
                let g = f64::from(up_gate[idx]);
                acc += x * sigmoid_f64(g);
            }
            let res = acc / (hc_count as f64);
            mixed_f32[t * hidden_size + d] = res as f32;
            mixed_bf16[t * hidden_size + d] = bf16_to_f32(f32_to_bf16_rne(res as f32));
        }
    }
    (mixed_f32, mixed_bf16)
}

#[allow(clippy::too_many_arguments)]
fn cpu_gdn_norm_sigmoid_f64(
    delta: &[f32],
    z: &[f32],
    z_col_offset: usize,
    z_row_stride: usize,
    norm_w: &[f32],
    tokens: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * num_heads * head_dim];
    for t in 0..tokens {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            let mut sum_sq = 0.0f64;
            for d in 0..head_dim {
                let v = f64::from(delta[base + d]);
                sum_sq += v * v;
            }
            let inv = 1.0 / (sum_sq / (head_dim as f64) + f64::from(eps)).sqrt();
            let z_base = t * z_row_stride + z_col_offset + h * head_dim;
            for d in 0..head_dim {
                let v = f64::from(delta[base + d])
                    * inv
                    * f64::from(norm_w[d])
                    * sigmoid_f64(f64::from(z[z_base + d]));
                out[base + d] = bf16_to_f32(f32_to_bf16_rne(v as f32));
            }
        }
    }
    out
}

fn cpu_mul_sigmoid_f64(x: &[f32], gate: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(gate.iter())
        .map(|(&xv, &gv)| {
            let v = (f64::from(xv) * sigmoid_f64(f64::from(gv))) as f32;
            bf16_to_f32(f32_to_bf16_rne(v))
        })
        .collect()
}

pub(super) fn verify_hc_bf16_pipeline(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    let kernels = required_hc_bf16_kernels();
    let device = open_device(&kernels)?;

    let mut cases = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let eps = 1e-6f32;

    // 1. `hc_inject_scale_add_rmsnorm_bf16` (aligned fast path, large width=2048, unaligned width=130,
    //    FP32 & BF16 branch, in-place aliasing, tail zero-padding, plus host alignment/disjointness gates).
    let inject_configs = [
        (
            "f32_branch_h64",
            37usize,
            4usize,
            64usize,
            64usize,
            false,
            false,
        ),
        ("bf16_branch_h2048_inplace", 23, 4, 2048, 64, true, true),
        ("f32_branch_h130_scalar", 19, 4, 130, 64, false, false),
    ];
    for (case_idx, &(tag, tokens, hc_count, hidden_size, padded_rows, branch_is_bf16, inplace)) in
        inject_configs.iter().enumerate()
    {
        let hc_hidden = hc_count * hidden_size;
        let hyper_in = prng_f32(tokens * hc_hidden, 0x4843_1001 + case_idx as u64, 1.5);
        let branch_raw = prng_f32(tokens * hidden_size, 0x4843_2001 + case_idx as u64, 1.2);
        let branch_bf16_u16 = f32_slice_to_bf16_u16(&branch_raw);
        let branch_ref: Vec<f32> = if branch_is_bf16 {
            branch_bf16_u16.iter().map(|&b| bf16_to_f32(b)).collect()
        } else {
            branch_raw.clone()
        };
        let inject_w = prng_f32(tokens * hc_count, 0x4843_3001 + case_idx as u64, 1.0);
        let norm_w: Vec<f32> = prng_f32(hc_hidden, 0x4843_4001 + case_idx as u64, 0.4)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();

        let (ref_hyper, ref_norm) = cpu_hc_inject_rmsnorm_f64(
            &hyper_in,
            &branch_ref,
            &inject_w,
            &norm_w,
            tokens,
            hc_count,
            hidden_size,
            eps,
        );

        let hyper_in_buf = device
            .buffer_from_bytes(&f32_bytes(&hyper_in))
            .map_err(|e| gpu_err(tag, e))?;
        let branch_buf = if branch_is_bf16 {
            device
                .buffer_from_bytes(&u16_bytes(&branch_bf16_u16))
                .map_err(|e| gpu_err(tag, e))?
        } else {
            device
                .buffer_from_bytes(&f32_bytes(&branch_raw))
                .map_err(|e| gpu_err(tag, e))?
        };
        let inject_w_buf = device
            .buffer_from_bytes(&f32_bytes(&inject_w))
            .map_err(|e| gpu_err(tag, e))?;
        let norm_w_buf = device
            .buffer_from_bytes(&f32_bytes(&norm_w))
            .map_err(|e| gpu_err(tag, e))?;
        let hyper_out_buf = if inplace {
            hyper_in_buf.clone()
        } else {
            device
                .buffer(tokens * hc_hidden * size_of::<f32>())
                .map_err(|e| gpu_err(tag, e))?
        };
        // Pre-poison `norm_bf16` with non-zero bits to prove tail zero-padding is written by GPU.
        let poison = vec![0x7B7Bu16; padded_rows * hc_hidden];
        let norm_bf16_buf = device
            .buffer_from_bytes(&u16_bytes(&poison))
            .map_err(|e| gpu_err(tag, e))?;

        let shape = HcInjectRmsNormShape::new(tokens, hc_count, hidden_size, eps)
            .map_err(|e| gpu_err(tag, e))?;

        // Negative host-validation checks on case 0: reject misaligned offset & overlapping output.
        if case_idx == 0 {
            let bad_view = device
                .buffer_view(&norm_bf16_buf, 2, norm_bf16_buf.len() - 2)
                .map_err(|e| gpu_err("misaligned view", e))?;
            let enc_neg = device.encode().map_err(|e| gpu_err("neg encode", e))?;
            if encode_hc_inject_scale_add_rmsnorm_bf16_into(
                &enc_neg,
                shape,
                padded_rows,
                false,
                &hyper_in_buf,
                &branch_buf,
                &inject_w_buf,
                &norm_w_buf,
                &hyper_out_buf,
                &bad_view,
            )
            .is_ok()
            {
                return Err("expected misaligned RawBf16Act target to be rejected".to_owned());
            }
            if encode_hc_inject_scale_add_rmsnorm_bf16_into(
                &enc_neg,
                shape,
                padded_rows,
                false,
                &hyper_in_buf,
                &branch_buf,
                &inject_w_buf,
                &norm_w_buf,
                &norm_bf16_buf,
                &norm_bf16_buf,
            )
            .is_ok()
            {
                return Err("expected overlapping hyper_out/norm_bf16 to be rejected".to_owned());
            }
            enc_neg.finish().map_err(|e| gpu_err("neg finish", e))?;
        }

        let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
        let act = encode_hc_inject_scale_add_rmsnorm_bf16_into(
            &enc,
            shape,
            padded_rows,
            branch_is_bf16,
            &hyper_in_buf,
            &branch_buf,
            &inject_w_buf,
            &norm_w_buf,
            &hyper_out_buf,
            &norm_bf16_buf,
        )
        .map_err(|e| gpu_err(tag, e))?;
        enc.finish().map_err(|e| gpu_err(tag, e))?;

        if act.rows() != tokens || act.cols() != hc_hidden || act.zero_padded_rows() != padded_rows
        {
            return Err(format!("{tag}: unexpected RawBf16Act metadata"));
        }

        let mut got_hyper = read_f32(&hyper_out_buf, tokens * hc_hidden)?;
        let mut got_norm = read_bf16_as_f32(act.buf(), tokens * hc_hidden)?;

        let (ha, hr) = check_parity(
            &format!("hc_inject_rmsnorm_bf16[{tag}].hyper_out"),
            &ref_hyper,
            &mut got_hyper,
            TOL_F32_ABS,
            TOL_F32_REL,
            false,
        )?;
        let (na, nr) = check_parity(
            &format!("hc_inject_rmsnorm_bf16[{tag}].norm_bf16"),
            &ref_norm,
            &mut got_norm,
            TOL_BF16_ABS,
            TOL_BF16_REL,
            inject_perturbation && case_idx == 0,
        )?;
        verify_tail_zero_padded(
            &format!("hc_inject_rmsnorm_bf16[{tag}]"),
            act.buf(),
            tokens,
            padded_rows,
            hc_hidden,
        )?;
        max_abs = max_abs.max(ha).max(na);
        max_rel = max_rel.max(hr).max(nr);
        cases += 1;
    }

    // 2. `grouped_rmsnorm_bf16` (aligned & unaligned group_dim + tail zero-padding).
    for (idx, &(tag, tokens, groups, group_dim, padded_rows)) in [
        ("aligned_g4_d256", 37usize, 4usize, 256usize, 64usize),
        ("unaligned_g4_d130", 17, 4, 130, 64),
    ]
    .iter()
    .enumerate()
    {
        let width = groups * group_dim;
        let x = prng_f32(tokens * width, 0x4752_1001 + idx as u64, 1.5);
        let w: Vec<f32> = prng_f32(width, 0x4752_2001 + idx as u64, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let ref_out = cpu_grouped_rmsnorm_f64(&x, &w, tokens, groups, group_dim, eps);

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err(tag, e))?;
        let w_buf = device
            .buffer_from_bytes(&f32_bytes(&w))
            .map_err(|e| gpu_err(tag, e))?;
        let poison = vec![0x5555u16; padded_rows * width];
        let out_buf = device
            .buffer_from_bytes(&u16_bytes(&poison))
            .map_err(|e| gpu_err(tag, e))?;

        let shape = GroupedRmsNormShape::new(tokens, groups, group_dim, eps)
            .map_err(|e| gpu_err(tag, e))?;
        let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
        let act =
            encode_grouped_rmsnorm_bf16_into(&enc, shape, padded_rows, &x_buf, &w_buf, &out_buf)
                .map_err(|e| gpu_err(tag, e))?;
        enc.finish().map_err(|e| gpu_err(tag, e))?;

        let mut got = read_bf16_as_f32(act.buf(), tokens * width)?;
        let (a, r) = check_parity(
            &format!("grouped_rmsnorm_bf16[{tag}]"),
            &ref_out,
            &mut got,
            TOL_BF16_ABS,
            TOL_BF16_REL,
            false,
        )?;
        verify_tail_zero_padded(
            &format!("grouped_rmsnorm_bf16[{tag}]"),
            act.buf(),
            tokens,
            padded_rows,
            width,
        )?;
        max_abs = max_abs.max(a);
        max_rel = max_rel.max(r);
        cases += 1;
    }

    // 3. `hc_split_silu_inject_to_bf16` (FP32 & BF16 src, Folded & MixOnly + tail zero-padding).
    for (idx, &(tag, tokens, lowrank, num_streams, padded_rows, src_is_bf16)) in [
        ("folded_f32_r256", 37usize, 256usize, 4usize, 64usize, false),
        ("folded_bf16_r256", 29, 256, 4, 64, true),
        ("mixonly_f32_r130", 19, 130, 0, 64, false),
    ]
    .iter()
    .enumerate()
    {
        let cols = lowrank + num_streams;
        let src_raw = prng_f32(tokens * cols, 0x5350_1001 + idx as u64, 2.0);
        let src_bf16 = f32_slice_to_bf16_u16(&src_raw);
        let src_ref: Vec<f32> = if src_is_bf16 {
            src_bf16.iter().map(|&b| bf16_to_f32(b)).collect()
        } else {
            src_raw.clone()
        };
        let inv_scale = 0.75f32;
        let (ref_down, ref_inject) =
            cpu_hc_split_silu_inject_f64(&src_ref, tokens, lowrank, num_streams, inv_scale);

        let src_buf = if src_is_bf16 {
            device
                .buffer_from_bytes(&u16_bytes(&src_bf16))
                .map_err(|e| gpu_err(tag, e))?
        } else {
            device
                .buffer_from_bytes(&f32_bytes(&src_raw))
                .map_err(|e| gpu_err(tag, e))?
        };
        let poison = vec![0x3C3Cu16; padded_rows * lowrank];
        let down_buf = device
            .buffer_from_bytes(&u16_bytes(&poison))
            .map_err(|e| gpu_err(tag, e))?;
        let inject_buf = if num_streams > 0 {
            Some(
                device
                    .buffer(tokens * num_streams * size_of::<f32>())
                    .map_err(|e| gpu_err(tag, e))?,
            )
        } else {
            None
        };

        let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
        let act = encode_hc_split_silu_inject_to_bf16_into(
            &enc,
            tokens,
            padded_rows,
            lowrank,
            num_streams,
            cols,
            inv_scale,
            src_is_bf16,
            &src_buf,
            &down_buf,
            inject_buf.as_ref(),
        )
        .map_err(|e| gpu_err(tag, e))?;
        enc.finish().map_err(|e| gpu_err(tag, e))?;

        let mut got_down = read_bf16_as_f32(act.buf(), tokens * lowrank)?;
        let (da, dr) = check_parity(
            &format!("hc_split_silu_inject_to_bf16[{tag}].down"),
            &ref_down,
            &mut got_down,
            TOL_BF16_ABS,
            TOL_BF16_REL,
            false,
        )?;
        verify_tail_zero_padded(
            &format!("hc_split_silu_inject_to_bf16[{tag}]"),
            act.buf(),
            tokens,
            padded_rows,
            lowrank,
        )?;
        max_abs = max_abs.max(da);
        max_rel = max_rel.max(dr);
        if let Some(ref ib) = inject_buf {
            let mut got_inj = read_f32(ib, tokens * num_streams)?;
            let (ia, ir) = check_parity(
                &format!("hc_split_silu_inject_to_bf16[{tag}].inject"),
                &ref_inject,
                &mut got_inj,
                TOL_F32_ABS,
                TOL_F32_REL,
                false,
            )?;
            max_abs = max_abs.max(ia);
            max_rel = max_rel.max(ir);
        }
        cases += 1;
    }

    // 4. `hc_gated_mix_bf16` (BF16-only & dual BF16+FP32, FP32 & BF16 up_gate, aligned & unaligned).
    for (idx, &(tag, tokens, hc_count, hidden_size, padded_rows, up_is_bf16, write_f32)) in [
        (
            "bf16_only_f32up_h256",
            37usize,
            4usize,
            256usize,
            64usize,
            false,
            false,
        ),
        ("bf16_only_bf16up_h256", 29, 4, 256, 64, true, false),
        ("dual_f32up_h130", 19, 4, 130, 64, false, true),
    ]
    .iter()
    .enumerate()
    {
        let hc_hidden = hc_count * hidden_size;
        let normed_f32 = prng_f32(tokens * hc_hidden, 0x474D_1001 + idx as u64, 1.4);
        let normed_u16 = f32_slice_to_bf16_u16(&normed_f32);
        let up_raw = prng_f32(tokens * hc_hidden, 0x474D_2001 + idx as u64, 1.5);
        let up_u16 = f32_slice_to_bf16_u16(&up_raw);
        let up_ref: Vec<f32> = if up_is_bf16 {
            up_u16.iter().map(|&b| bf16_to_f32(b)).collect()
        } else {
            up_raw.clone()
        };
        let (ref_f32, ref_bf16) =
            cpu_hc_gated_mix_f64(&normed_u16, &up_ref, tokens, hc_count, hidden_size);

        let normed_buf = device
            .buffer_from_bytes(&u16_bytes(&normed_u16))
            .map_err(|e| gpu_err(tag, e))?;
        let normed_act =
            RawBf16Act::new(normed_buf, tokens, tokens, hc_hidden).map_err(|e| gpu_err(tag, e))?;
        let up_buf = if up_is_bf16 {
            device
                .buffer_from_bytes(&u16_bytes(&up_u16))
                .map_err(|e| gpu_err(tag, e))?
        } else {
            device
                .buffer_from_bytes(&f32_bytes(&up_raw))
                .map_err(|e| gpu_err(tag, e))?
        };
        let poison = vec![0x6A6Au16; padded_rows * hidden_size];
        let mixed_bf16_buf = device
            .buffer_from_bytes(&u16_bytes(&poison))
            .map_err(|e| gpu_err(tag, e))?;
        let mixed_f32_buf = if write_f32 {
            Some(
                device
                    .buffer(tokens * hidden_size * size_of::<f32>())
                    .map_err(|e| gpu_err(tag, e))?,
            )
        } else {
            None
        };

        let shape =
            HcGatedMixShape::new(tokens, hc_count, hidden_size).map_err(|e| gpu_err(tag, e))?;
        let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
        let act = encode_hc_gated_mix_bf16_into(
            &enc,
            shape,
            padded_rows,
            up_is_bf16,
            &normed_act,
            &up_buf,
            &mixed_bf16_buf,
            mixed_f32_buf.as_ref(),
        )
        .map_err(|e| gpu_err(tag, e))?;
        enc.finish().map_err(|e| gpu_err(tag, e))?;

        let mut got_bf16 = read_bf16_as_f32(act.buf(), tokens * hidden_size)?;
        let (ba, br) = check_parity(
            &format!("hc_gated_mix_bf16[{tag}].bf16"),
            &ref_bf16,
            &mut got_bf16,
            TOL_BF16_ABS,
            TOL_BF16_REL,
            false,
        )?;
        verify_tail_zero_padded(
            &format!("hc_gated_mix_bf16[{tag}]"),
            act.buf(),
            tokens,
            padded_rows,
            hidden_size,
        )?;
        max_abs = max_abs.max(ba);
        max_rel = max_rel.max(br);
        if let Some(ref fb) = mixed_f32_buf {
            let mut got_f32 = read_f32(fb, tokens * hidden_size)?;
            let (fa, fr) = check_parity(
                &format!("hc_gated_mix_bf16[{tag}].f32"),
                &ref_f32,
                &mut got_f32,
                TOL_F32_ABS,
                TOL_F32_REL,
                false,
            )?;
            max_abs = max_abs.max(fa);
            max_rel = max_rel.max(fr);
        }
        cases += 1;
    }

    // 5. `gdn_norm_sigmoid_to_bf16` (dense FP32 + strided BF16 `z`, FP32 & BF16 `delta`).
    for (idx, &(tag, tokens, hv, dv, padded_rows, delta_bf16, z_bf16, z_col_off, z_stride)) in [
        (
            "dense_f32",
            37usize,
            8usize,
            128usize,
            64usize,
            false,
            false,
            0usize,
            1024usize,
        ),
        (
            "strided_bf16_delta_bf16",
            29,
            8,
            128,
            64,
            true,
            true,
            256,
            256 + 1024 + 16,
        ),
    ]
    .iter()
    .enumerate()
    {
        let val_dim = hv * dv;
        let delta_raw = prng_f32(tokens * val_dim, 0x4744_1001 + idx as u64, 1.5);
        let delta_u16 = f32_slice_to_bf16_u16(&delta_raw);
        let delta_ref: Vec<f32> = if delta_bf16 {
            delta_u16.iter().map(|&b| bf16_to_f32(b)).collect()
        } else {
            delta_raw.clone()
        };
        let z_raw = prng_f32(tokens * z_stride, 0x4744_2001 + idx as u64, 1.5);
        let z_u16 = f32_slice_to_bf16_u16(&z_raw);
        let z_ref: Vec<f32> = if z_bf16 {
            z_u16.iter().map(|&b| bf16_to_f32(b)).collect()
        } else {
            z_raw.clone()
        };
        let norm_w: Vec<f32> = prng_f32(dv, 0x4744_3001 + idx as u64, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let ref_out = cpu_gdn_norm_sigmoid_f64(
            &delta_ref, &z_ref, z_col_off, z_stride, &norm_w, tokens, hv, dv, eps,
        );

        let delta_buf = if delta_bf16 {
            device
                .buffer_from_bytes(&u16_bytes(&delta_u16))
                .map_err(|e| gpu_err(tag, e))?
        } else {
            device
                .buffer_from_bytes(&f32_bytes(&delta_raw))
                .map_err(|e| gpu_err(tag, e))?
        };
        let z_buf = if z_bf16 {
            device
                .buffer_from_bytes(&u16_bytes(&z_u16))
                .map_err(|e| gpu_err(tag, e))?
        } else {
            device
                .buffer_from_bytes(&f32_bytes(&z_raw))
                .map_err(|e| gpu_err(tag, e))?
        };
        let norm_w_buf = device
            .buffer_from_bytes(&f32_bytes(&norm_w))
            .map_err(|e| gpu_err(tag, e))?;
        let poison = vec![0x4D4Du16; padded_rows * val_dim];
        let out_buf = device
            .buffer_from_bytes(&u16_bytes(&poison))
            .map_err(|e| gpu_err(tag, e))?;

        let z_bf16_layout = z_bf16.then_some((z_col_off, z_stride));
        let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
        let act = encode_gdn_norm_sigmoid_to_bf16_into(
            &enc,
            tokens,
            padded_rows,
            hv,
            dv,
            eps,
            &delta_buf,
            delta_bf16,
            &z_buf,
            z_bf16_layout,
            &norm_w_buf,
            &out_buf,
        )
        .map_err(|e| gpu_err(tag, e))?;
        enc.finish().map_err(|e| gpu_err(tag, e))?;

        let mut got = read_bf16_as_f32(act.buf(), tokens * val_dim)?;
        let (a, r) = check_parity(
            &format!("gdn_norm_sigmoid_to_bf16[{tag}]"),
            &ref_out,
            &mut got,
            TOL_BF16_ABS,
            TOL_BF16_REL,
            false,
        )?;
        verify_tail_zero_padded(
            &format!("gdn_norm_sigmoid_to_bf16[{tag}]"),
            act.buf(),
            tokens,
            padded_rows,
            val_dim,
        )?;
        max_abs = max_abs.max(a);
        max_rel = max_rel.max(r);
        cases += 1;
    }

    // 6. `mul_sigmoid_to_bf16` (aligned & unaligned width + tail zero-padding).
    for (idx, &(tag, tokens, cols, padded_rows)) in [
        ("aligned_c512", 37usize, 512usize, 64usize),
        ("unaligned_c131", 19, 131, 64),
    ]
    .iter()
    .enumerate()
    {
        let x = prng_f32(tokens * cols, 0x4D53_1001 + idx as u64, 1.5);
        let gate = prng_f32(tokens * cols, 0x4D53_2001 + idx as u64, 1.5);
        let ref_out = cpu_mul_sigmoid_f64(&x, &gate);

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err(tag, e))?;
        let g_buf = device
            .buffer_from_bytes(&f32_bytes(&gate))
            .map_err(|e| gpu_err(tag, e))?;
        let poison = vec![0x7171u16; padded_rows * cols];
        let out_buf = device
            .buffer_from_bytes(&u16_bytes(&poison))
            .map_err(|e| gpu_err(tag, e))?;

        let enc = device.encode().map_err(|e| gpu_err(tag, e))?;
        let act = encode_mul_sigmoid_to_bf16_into(
            &enc,
            tokens,
            padded_rows,
            cols,
            &x_buf,
            &g_buf,
            &out_buf,
        )
        .map_err(|e| gpu_err(tag, e))?;
        enc.finish().map_err(|e| gpu_err(tag, e))?;

        let mut got = read_bf16_as_f32(act.buf(), tokens * cols)?;
        let (a, r) = check_parity(
            &format!("mul_sigmoid_to_bf16[{tag}]"),
            &ref_out,
            &mut got,
            TOL_BF16_ABS,
            TOL_BF16_REL,
            false,
        )?;
        verify_tail_zero_padded(
            &format!("mul_sigmoid_to_bf16[{tag}]"),
            act.buf(),
            tokens,
            padded_rows,
            cols,
        )?;
        max_abs = max_abs.max(a);
        max_rel = max_rel.max(r);
        cases += 1;
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs,
        max_rel,
        tol_abs: TOL_BF16_ABS,
        tol_rel: TOL_BF16_REL,
    })
}
