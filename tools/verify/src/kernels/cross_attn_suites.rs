//! Shipped Metal kernel verification suite for model-agnostic bidirectional
//! multi-head cross-attention (`cross_attn_f32` and `cross_attn_bf16`).

use std::mem::size_of;

use metal::nn::{
    encode_cross_attn_bf16, encode_cross_attn_f32, required_cross_attn_kernels, Buffer,
    CrossAttnArgs,
};

use super::{check_parity, f32_bytes, open_device, prng_f32, u16_bytes, SuiteOutcome};

const TOLERANCE_F32_ABS: f32 = 1.0e-4;
const TOLERANCE_F32_REL: f32 = 1.0e-4;
const TOLERANCE_BF16_ABS: f32 = 1.5e-2;
const TOLERANCE_BF16_REL: f32 = 1.5e-2;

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

fn read_f32_at(buf: &Buffer, offset_bytes: usize, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(offset_bytes, count * size_of::<f32>())
        .map_err(|e| gpu_err("read_f32_at", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_bf16_u16_at(buf: &Buffer, offset_bytes: usize, count: usize) -> Result<Vec<u16>, String> {
    let raw = buf
        .read_range(offset_bytes, count * size_of::<u16>())
        .map_err(|e| gpu_err("read_bf16_u16_at", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

/// Deterministic CPU `f64` reference for unmasked bidirectional multi-head
/// scaled dot-product cross-attention:
///   `Q [q_rows, num_heads, head_dim]`
///   `K [kv_rows, num_heads, head_dim]`
///   `V [kv_rows, num_heads, head_dim]`
///   `out [q_rows, num_heads, head_dim]`
fn cpu_cross_attn_f64(q: &[f32], k: &[f32], v: &[f32], args: CrossAttnArgs) -> Vec<f32> {
    let q_rows = args.q_rows;
    let kv_rows = args.kv_rows;
    let num_heads = args.num_heads;
    let head_dim = args.head_dim;
    let row_stride = num_heads * head_dim;
    let scale_f64 = f64::from(args.scale);
    let mut out = vec![0.0f32; q_rows * row_stride];
    let mut scores = vec![0.0f64; kv_rows];
    let mut acc = vec![0.0f64; head_dim];

    for qr in 0..q_rows {
        for h in 0..num_heads {
            let q_base = qr * row_stride + h * head_dim;
            let mut max_score = f64::NEG_INFINITY;
            for (kr, score_slot) in scores.iter_mut().enumerate().take(kv_rows) {
                let k_base = kr * row_stride + h * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_base + d]) * f64::from(k[k_base + d]);
                }
                let s = dot * scale_f64;
                *score_slot = s;
                if s > max_score {
                    max_score = s;
                }
            }

            acc.fill(0.0);
            let mut denom = 0.0f64;
            for (kr, &s) in scores.iter().enumerate().take(kv_rows) {
                let w = (s - max_score).exp();
                denom += w;
                let v_base = kr * row_stride + h * head_dim;
                for d in 0..head_dim {
                    acc[d] += w * f64::from(v[v_base + d]);
                }
            }

            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            for d in 0..head_dim {
                out[q_base + d] = (acc[d] * inv_denom) as f32;
            }
        }
    }
    out
}

struct CaseSpec {
    tag: &'static str,
    q_rows: usize,
    kv_rows: usize,
    num_heads: usize,
    head_dim: usize,
    scale_override: Option<f32>,
    /// Element offsets (leading guard elements before the active slice) for
    /// `(q, k, v, out)`, testing both zero, 16B-aligned, and element-aligned offsets.
    elem_offsets: (usize, usize, usize, usize),
    seed: u64,
}

pub(super) fn verify_cross_attn(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    let device = open_device(required_cross_attn_kernels())?;

    let specs = [
        CaseSpec {
            tag: "q1_kv1_h16_d64",
            q_rows: 1,
            kv_rows: 1,
            num_heads: 16,
            head_dim: 64,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0001,
        },
        CaseSpec {
            tag: "q1_kv13_h16_d64",
            q_rows: 1,
            kv_rows: 13,
            num_heads: 16,
            head_dim: 64,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0002,
        },
        CaseSpec {
            tag: "q7_kv1024_h16_d64",
            q_rows: 7,
            kv_rows: 1024,
            num_heads: 16,
            head_dim: 64,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0003,
        },
        CaseSpec {
            tag: "q64_kv4096_h16_d64",
            q_rows: 64,
            kv_rows: 4096,
            num_heads: 16,
            head_dim: 64,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0004,
        },
        CaseSpec {
            tag: "self_q16_kv16_h16_d64",
            q_rows: 16,
            kv_rows: 16,
            num_heads: 16,
            head_dim: 64,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0005,
        },
        CaseSpec {
            tag: "q7_kv13_h8_d128",
            q_rows: 7,
            kv_rows: 13,
            num_heads: 8,
            head_dim: 128,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0006,
        },
        CaseSpec {
            tag: "q5_kv37_h4_d96",
            q_rows: 5,
            kv_rows: 37,
            num_heads: 4,
            head_dim: 96,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0007,
        },
        CaseSpec {
            tag: "q3_kv17_h2_d72",
            q_rows: 3,
            kv_rows: 17,
            num_heads: 2,
            head_dim: 72,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0008,
        },
        CaseSpec {
            tag: "q3_kv19_h2_d256",
            q_rows: 3,
            kv_rows: 19,
            num_heads: 2,
            head_dim: 256,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_0009,
        },
        CaseSpec {
            tag: "q2_kv11_h2_d300_fallback",
            q_rows: 2,
            kv_rows: 11,
            num_heads: 2,
            head_dim: 300,
            scale_override: None,
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_000A,
        },
        CaseSpec {
            tag: "nonzero_offsets_aligned16_d64",
            q_rows: 5,
            kv_rows: 19,
            num_heads: 4,
            head_dim: 64,
            scale_override: None,
            elem_offsets: (16, 32, 48, 64),
            seed: 0xCA01_000B,
        },
        CaseSpec {
            tag: "nonzero_offsets_unaligned16_d64",
            q_rows: 4,
            kv_rows: 15,
            num_heads: 3,
            head_dim: 64,
            scale_override: None,
            elem_offsets: (3, 5, 7, 9),
            seed: 0xCA01_000C,
        },
        CaseSpec {
            tag: "extreme_scale_high_d64",
            q_rows: 7,
            kv_rows: 65,
            num_heads: 8,
            head_dim: 64,
            scale_override: Some(25.0),
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_000D,
        },
        CaseSpec {
            tag: "extreme_scale_zero_d64",
            q_rows: 4,
            kv_rows: 29,
            num_heads: 4,
            head_dim: 64,
            scale_override: Some(0.0),
            elem_offsets: (0, 0, 0, 0),
            seed: 0xCA01_000E,
        },
    ];

    let mut cases = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;

    for (idx, spec) in specs.iter().enumerate() {
        let mut args = CrossAttnArgs::new(spec.q_rows, spec.kv_rows, spec.num_heads, spec.head_dim)
            .map_err(|e| gpu_err(spec.tag, e))?;
        if let Some(scale) = spec.scale_override {
            args = args.with_scale(scale).map_err(|e| gpu_err(spec.tag, e))?;
        }

        let q_count = spec.q_rows * spec.num_heads * spec.head_dim;
        let kv_count = spec.kv_rows * spec.num_heads * spec.head_dim;
        let q_f32 = prng_f32(q_count, spec.seed ^ 0x1111, 1.5);
        let k_f32 = prng_f32(kv_count, spec.seed ^ 0x2222, 1.5);
        let v_f32 = prng_f32(kv_count, spec.seed ^ 0x3333, 1.5);

        let (q_lead, k_lead, v_lead, out_lead) = spec.elem_offsets;
        let trail = if out_lead > 0 { 11usize } else { 0usize };

        // --- 1. `cross_attn_f32` ---
        {
            const GUARD_F32: f32 = -1337.25;
            let ref_f32 = cpu_cross_attn_f64(&q_f32, &k_f32, &v_f32, args);

            let mut q_host = vec![GUARD_F32; q_lead + q_count + trail];
            q_host[q_lead..q_lead + q_count].copy_from_slice(&q_f32);
            let mut k_host = vec![GUARD_F32; k_lead + kv_count + trail];
            k_host[k_lead..k_lead + kv_count].copy_from_slice(&k_f32);
            let mut v_host = vec![GUARD_F32; v_lead + kv_count + trail];
            v_host[v_lead..v_lead + kv_count].copy_from_slice(&v_f32);
            let out_host = vec![GUARD_F32; out_lead + q_count + trail];

            let q_buf = device
                .buffer_from_bytes(&f32_bytes(&q_host))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let k_buf = device
                .buffer_from_bytes(&f32_bytes(&k_host))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let v_buf = device
                .buffer_from_bytes(&f32_bytes(&v_host))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let out_buf = device
                .buffer_from_bytes(&f32_bytes(&out_host))
                .map_err(|e| gpu_err(spec.tag, e))?;

            let f32_args = args.with_offsets(
                q_lead * size_of::<f32>(),
                k_lead * size_of::<f32>(),
                v_lead * size_of::<f32>(),
                out_lead * size_of::<f32>(),
            );

            let enc = device.encode().map_err(|e| gpu_err(spec.tag, e))?;
            encode_cross_attn_f32(&enc, f32_args, &q_buf, &k_buf, &v_buf, &out_buf)
                .map_err(|e| gpu_err(spec.tag, e))?;
            enc.finish().map_err(|e| gpu_err(spec.tag, e))?;

            let full_out = read_f32_at(&out_buf, 0, out_lead + q_count + trail)?;
            if out_lead > 0 {
                for (i, &val) in full_out[..out_lead].iter().enumerate() {
                    if val.to_bits() != GUARD_F32.to_bits() {
                        return Err(format!(
                            "cross_attn_f32[{}]: leading guard overwritten at {i} (got={val})",
                            spec.tag
                        ));
                    }
                }
                for (i, &val) in full_out[out_lead + q_count..].iter().enumerate() {
                    if val.to_bits() != GUARD_F32.to_bits() {
                        return Err(format!(
                            "cross_attn_f32[{}]: trailing guard overwritten at {i} (got={val})",
                            spec.tag
                        ));
                    }
                }
            }
            let mut got = full_out[out_lead..out_lead + q_count].to_vec();
            let (a, r) = check_parity(
                &format!("cross_attn_f32[{}]", spec.tag),
                &ref_f32,
                &mut got,
                TOLERANCE_F32_ABS,
                TOLERANCE_F32_REL,
                inject_perturbation && idx == 0,
            )?;
            max_abs = max_abs.max(a);
            max_rel = max_rel.max(r);
            cases += 1;
        }

        // --- 2. `cross_attn_bf16` ---
        {
            const GUARD_BF16: u16 = 0xC4A7;
            let q_u16: Vec<u16> = q_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let k_u16: Vec<u16> = k_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let v_u16: Vec<u16> = v_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let q_bf16_f32: Vec<f32> = q_u16.iter().map(|&b| bf16_to_f32(b)).collect();
            let k_bf16_f32: Vec<f32> = k_u16.iter().map(|&b| bf16_to_f32(b)).collect();
            let v_bf16_f32: Vec<f32> = v_u16.iter().map(|&b| bf16_to_f32(b)).collect();

            let ref_bf16 = cpu_cross_attn_f64(&q_bf16_f32, &k_bf16_f32, &v_bf16_f32, args);

            let mut q_host = vec![GUARD_BF16; q_lead + q_count + trail];
            q_host[q_lead..q_lead + q_count].copy_from_slice(&q_u16);
            let mut k_host = vec![GUARD_BF16; k_lead + kv_count + trail];
            k_host[k_lead..k_lead + kv_count].copy_from_slice(&k_u16);
            let mut v_host = vec![GUARD_BF16; v_lead + kv_count + trail];
            v_host[v_lead..v_lead + kv_count].copy_from_slice(&v_u16);
            let out_host = vec![GUARD_BF16; out_lead + q_count + trail];

            let q_buf = device
                .buffer_from_bytes(&u16_bytes(&q_host))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let k_buf = device
                .buffer_from_bytes(&u16_bytes(&k_host))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let v_buf = device
                .buffer_from_bytes(&u16_bytes(&v_host))
                .map_err(|e| gpu_err(spec.tag, e))?;
            let out_buf = device
                .buffer_from_bytes(&u16_bytes(&out_host))
                .map_err(|e| gpu_err(spec.tag, e))?;

            let bf16_args = args.with_offsets(
                q_lead * size_of::<u16>(),
                k_lead * size_of::<u16>(),
                v_lead * size_of::<u16>(),
                out_lead * size_of::<u16>(),
            );

            let enc = device.encode().map_err(|e| gpu_err(spec.tag, e))?;
            encode_cross_attn_bf16(&enc, bf16_args, &q_buf, &k_buf, &v_buf, &out_buf)
                .map_err(|e| gpu_err(spec.tag, e))?;
            enc.finish().map_err(|e| gpu_err(spec.tag, e))?;

            let full_out = read_bf16_u16_at(&out_buf, 0, out_lead + q_count + trail)?;
            if out_lead > 0 {
                for (i, &bits) in full_out[..out_lead].iter().enumerate() {
                    if bits != GUARD_BF16 {
                        return Err(format!(
                            "cross_attn_bf16[{}]: leading guard overwritten at {i} (bits=0x{bits:04x})",
                            spec.tag
                        ));
                    }
                }
                for (i, &bits) in full_out[out_lead + q_count..].iter().enumerate() {
                    if bits != GUARD_BF16 {
                        return Err(format!(
                            "cross_attn_bf16[{}]: trailing guard overwritten at {i} (bits=0x{bits:04x})",
                            spec.tag
                        ));
                    }
                }
            }
            let mut got: Vec<f32> = full_out[out_lead..out_lead + q_count]
                .iter()
                .map(|&b| bf16_to_f32(b))
                .collect();
            let (a, r) = check_parity(
                &format!("cross_attn_bf16[{}]", spec.tag),
                &ref_bf16,
                &mut got,
                TOLERANCE_BF16_ABS,
                TOLERANCE_BF16_REL,
                false,
            )?;
            max_abs = max_abs.max(a);
            max_rel = max_rel.max(r);
            cases += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs,
        max_rel,
        tol_abs: TOLERANCE_BF16_ABS,
        tol_rel: TOLERANCE_BF16_REL,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_attn_gate_passes_clean_and_rejects_perturbed_output() {
        let clean = verify_cross_attn(false).expect("clean cross_attn suite passes");
        match clean {
            SuiteOutcome::Passed { cases, .. } => assert_eq!(cases, 28),
            SuiteOutcome::Skipped { .. } => panic!("cross_attn must not skip on Apple Silicon GPU"),
        }
        match verify_cross_attn(true) {
            Err(err) => assert!(
                err.contains("cross_attn_f32"),
                "unexpected negative-control error: {err}"
            ),
            Ok(_) => panic!("negative control must fail cross_attn suite"),
        }
    }
}
