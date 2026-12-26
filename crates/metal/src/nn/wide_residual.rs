//! Model-agnostic host dispatch wrappers, 1:1 `#[repr(C)]` parameter structs,
//! and exact FP64 CPU references for N-stream Wide Residual kernels
//! (`nn_wide_residual.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::loop_ops::{check_buf_align16, check_buf_bytes};
use super::{q4_tensor_padded_rows, Buffer, Encoder, GpuError, RawF16Act};

/// Library stem for N-stream Wide Residual kernels (`genie.metallib`).
pub const WIDE_RESIDUAL_KERNEL_STEM: &str = "nn_wide_residual";

pub const WIDE_RESIDUAL_READ_F32_KERNEL: &str = "wide_residual_read_f32";
pub const WIDE_RESIDUAL_READ_RMSNORM_F32_KERNEL: &str = "wide_residual_read_rmsnorm_f32";
pub const WIDE_RESIDUAL_WRITE_F32_KERNEL: &str = "wide_residual_write_f32";
pub const WIDE_RESIDUAL_WRITE_READ_RMSNORM_F32_KERNEL: &str =
    "wide_residual_write_read_rmsnorm_f32";
pub const WIDE_RESIDUAL_READ_RMSNORM_TO_F16_KERNEL: &str = "wide_residual_read_rmsnorm_to_f16";

/// Every MSL entry point compiled from `nn_wide_residual.metal`.
pub const WIDE_RESIDUAL_KERNELS: &[&str] = &[
    WIDE_RESIDUAL_READ_F32_KERNEL,
    WIDE_RESIDUAL_READ_RMSNORM_F32_KERNEL,
    WIDE_RESIDUAL_WRITE_F32_KERNEL,
    WIDE_RESIDUAL_WRITE_READ_RMSNORM_F32_KERNEL,
    WIDE_RESIDUAL_READ_RMSNORM_TO_F16_KERNEL,
];

/// Collect all N-stream Wide Residual kernels for [`super::Device::open`].
pub fn required_wide_residual_kernels() -> Vec<&'static str> {
    WIDE_RESIDUAL_KERNELS.to_vec()
}

metal_params! {
    /// Mirrors `struct WideResidualReadParams` in `crates/metal/kernels/nn_wide_residual.metal`.
    struct WideResidualReadParams {
        hidden_size: u32,
        tokens: u32,
        num_streams: u32,
        eps: f32,
    }
}

metal_params! {
    /// Mirrors `struct WideResidualWriteParams` in `crates/metal/kernels/nn_wide_residual.metal`.
    struct WideResidualWriteParams {
        hidden_size: u32,
        tokens: u32,
        num_streams: u32,
        has_extra: u32,
        max_forget: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct WideResidualWriteReadNormParams` in `crates/metal/kernels/nn_wide_residual.metal`.
    struct WideResidualWriteReadNormParams {
        hidden_size: u32,
        tokens: u32,
        num_streams: u32,
        has_extra: u32,
        max_forget: f32,
        eps: f32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct WideResidualReadToF16Params` in `crates/metal/kernels/nn_wide_residual.metal`.
    struct WideResidualReadToF16Params {
        hidden_size: u32,
        tokens: u32,
        num_streams: u32,
        padded_rows: u32,
        eps: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

/// Geometry descriptor for N-stream Wide Residual operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideResidualShape {
    pub hidden_size: usize,
    pub tokens: usize,
    pub num_streams: usize,
}

impl WideResidualShape {
    pub fn new(hidden_size: usize, tokens: usize, num_streams: usize) -> Result<Self, GpuError> {
        if hidden_size == 0 || tokens == 0 || num_streams == 0 {
            return Err(GpuError::Encode(
                "WideResidualShape requires non-zero hidden_size, tokens, and num_streams".into(),
            ));
        }
        Ok(Self {
            hidden_size,
            tokens,
            num_streams,
        })
    }
}

/// Encode standalone N-stream wide-residual read (`sum_s sigmoid(read_logit[s]) * streams[t, s, d]`).
pub fn encode_wide_residual_read(
    encoder: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    read_logit: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let f32b = size_of::<f32>();
    check_buf_bytes(
        streams,
        shape.tokens * shape.num_streams * shape.hidden_size * f32b,
        "wide_residual streams",
    )?;
    check_buf_bytes(
        read_logit,
        shape.num_streams * f32b,
        "wide_residual read_logit",
    )?;
    check_buf_bytes(
        out,
        shape.tokens * shape.hidden_size * f32b,
        "wide_residual out",
    )?;
    let params = WideResidualReadParams {
        hidden_size: shape.hidden_size as u32,
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        eps: 1e-5,
    };
    encoder.bind(0, streams);
    encoder.bind(1, read_logit);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    let groups = (shape.tokens * shape.hidden_size).div_ceil(256);
    encoder.dispatch_threadgroups(WIDE_RESIDUAL_READ_F32_KERNEL, groups, 1, 256)
}

/// Encode fused N-stream wide-residual read + RMSNorm (also used for final readout).
pub fn encode_wide_residual_read_rmsnorm(
    encoder: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    read_logit: &Buffer,
    norm_weight: &Buffer,
    out: &Buffer,
    eps: f32,
) -> Result<(), GpuError> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "wide_residual_read_rmsnorm requires positive finite eps".into(),
        ));
    }
    let f32b = size_of::<f32>();
    check_buf_bytes(
        streams,
        shape.tokens * shape.num_streams * shape.hidden_size * f32b,
        "wide_residual streams",
    )?;
    check_buf_bytes(
        read_logit,
        shape.num_streams * f32b,
        "wide_residual read_logit",
    )?;
    check_buf_bytes(
        norm_weight,
        shape.hidden_size * f32b,
        "wide_residual norm_weight",
    )?;
    check_buf_bytes(
        out,
        shape.tokens * shape.hidden_size * f32b,
        "wide_residual out",
    )?;
    let params = WideResidualReadParams {
        hidden_size: shape.hidden_size as u32,
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        eps,
    };
    if shape.num_streams == 3 && shape.hidden_size.is_multiple_of(4) {
        check_buf_align16(streams, "wide_residual streams")?;
        check_buf_align16(norm_weight, "wide_residual norm_weight")?;
        check_buf_align16(out, "wide_residual out")?;
    }
    encoder.bind(0, streams);
    encoder.bind(1, read_logit);
    encoder.bind(2, norm_weight);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(WIDE_RESIDUAL_READ_RMSNORM_F32_KERNEL, shape.tokens, 1, 256)
}

/// Encode N-stream wide-residual write with retention discount (`keep = 1 - max_forget * sigmoid(-ret)`).
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_residual_write(
    encoder: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    update: &Buffer,
    extra: Option<&Buffer>,
    write_logit: &Buffer,
    retention_logit: &Buffer,
    max_forget: f32,
) -> Result<(), GpuError> {
    encode_wide_residual_write_predicated(
        encoder,
        shape,
        streams,
        update,
        extra,
        write_logit,
        retention_logit,
        max_forget,
        None,
    )
}

/// Encode abort-predicated N-stream wide-residual write (`abort_flag != 0` skips all writes).
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_residual_write_predicated(
    encoder: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    update: &Buffer,
    extra: Option<&Buffer>,
    write_logit: &Buffer,
    retention_logit: &Buffer,
    max_forget: f32,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if !max_forget.is_finite() || !(0.0..=1.0).contains(&max_forget) {
        return Err(GpuError::Encode(format!(
            "wide_residual_write max_forget ({max_forget}) must be in 0.0..=1.0"
        )));
    }
    let f32b = size_of::<f32>();
    check_buf_bytes(
        streams,
        shape.tokens * shape.num_streams * shape.hidden_size * f32b,
        "wide_residual streams",
    )?;
    check_buf_bytes(
        update,
        shape.tokens * shape.hidden_size * f32b,
        "wide_residual update",
    )?;
    if let Some(ex) = extra {
        check_buf_bytes(
            ex,
            shape.tokens * shape.hidden_size * f32b,
            "wide_residual extra",
        )?;
    }
    check_buf_bytes(
        write_logit,
        shape.num_streams * f32b,
        "wide_residual write_logit",
    )?;
    check_buf_bytes(
        retention_logit,
        shape.num_streams * f32b,
        "wide_residual retention_logit",
    )?;
    let abort_buf = if let Some(af) = abort_flag {
        check_buf_bytes(af, size_of::<u32>(), "wide_residual abort_flag")?;
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = WideResidualWriteParams {
        hidden_size: shape.hidden_size as u32,
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        has_extra: u32::from(extra.is_some()),
        max_forget,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    encoder.bind(0, streams);
    encoder.bind(1, update);
    encoder.bind(2, extra.unwrap_or(update));
    encoder.bind(3, write_logit);
    encoder.bind(4, retention_logit);
    encoder.set_bytes(5, params.as_bytes());
    encoder.bind(6, abort_buf);
    let groups = (shape.tokens * shape.hidden_size).div_ceil(256);
    encoder.dispatch_threadgroups(WIDE_RESIDUAL_WRITE_F32_KERNEL, groups, 1, 256)
}

/// Encode fused N-stream wide-residual write + next-sublayer read + RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_residual_write_read_rmsnorm(
    encoder: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    update: &Buffer,
    extra: Option<&Buffer>,
    write_logit: &Buffer,
    retention_logit: &Buffer,
    read_logit: &Buffer,
    norm_weight: &Buffer,
    out: &Buffer,
    max_forget: f32,
    eps: f32,
) -> Result<(), GpuError> {
    encode_wide_residual_write_read_rmsnorm_predicated(
        encoder,
        shape,
        streams,
        update,
        extra,
        write_logit,
        retention_logit,
        read_logit,
        norm_weight,
        out,
        max_forget,
        eps,
        None,
    )
}

/// Encode abort-predicated fused N-stream wide-residual write + next-sublayer read + RMSNorm
/// (`abort_flag != 0` skips all writes and output).
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_residual_write_read_rmsnorm_predicated(
    encoder: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    update: &Buffer,
    extra: Option<&Buffer>,
    write_logit: &Buffer,
    retention_logit: &Buffer,
    read_logit: &Buffer,
    norm_weight: &Buffer,
    out: &Buffer,
    max_forget: f32,
    eps: f32,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if !max_forget.is_finite() || !(0.0..=1.0).contains(&max_forget) {
        return Err(GpuError::Encode(format!(
            "wide_residual_write_read_rmsnorm max_forget ({max_forget}) must be in 0.0..=1.0"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "wide_residual_write_read_rmsnorm requires positive finite eps".into(),
        ));
    }
    let f32b = size_of::<f32>();
    check_buf_bytes(
        streams,
        shape.tokens * shape.num_streams * shape.hidden_size * f32b,
        "wide_residual streams",
    )?;
    check_buf_bytes(
        update,
        shape.tokens * shape.hidden_size * f32b,
        "wide_residual update",
    )?;
    if let Some(ex) = extra {
        check_buf_bytes(
            ex,
            shape.tokens * shape.hidden_size * f32b,
            "wide_residual extra",
        )?;
    }
    check_buf_bytes(
        write_logit,
        shape.num_streams * f32b,
        "wide_residual write_logit",
    )?;
    check_buf_bytes(
        retention_logit,
        shape.num_streams * f32b,
        "wide_residual retention_logit",
    )?;
    check_buf_bytes(
        read_logit,
        shape.num_streams * f32b,
        "wide_residual read_logit",
    )?;
    check_buf_bytes(
        norm_weight,
        shape.hidden_size * f32b,
        "wide_residual norm_weight",
    )?;
    check_buf_bytes(
        out,
        shape.tokens * shape.hidden_size * f32b,
        "wide_residual out",
    )?;
    let abort_buf = if let Some(af) = abort_flag {
        check_buf_bytes(af, size_of::<u32>(), "wide_residual abort_flag")?;
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = WideResidualWriteReadNormParams {
        hidden_size: shape.hidden_size as u32,
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        has_extra: u32::from(extra.is_some()),
        max_forget,
        eps,
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, streams);
    encoder.bind(1, update);
    encoder.bind(2, extra.unwrap_or(update));
    encoder.bind(3, write_logit);
    encoder.bind(4, retention_logit);
    encoder.bind(5, read_logit);
    encoder.bind(6, norm_weight);
    encoder.bind(7, out);
    encoder.set_bytes(8, params.as_bytes());
    encoder.bind(9, abort_buf);
    encoder.dispatch_threadgroups(
        WIDE_RESIDUAL_WRITE_READ_RMSNORM_F32_KERNEL,
        shape.tokens,
        1,
        256,
    )
}

/// Encode fused N-stream wide-residual read + RMSNorm writing both `out_f32` (`[tokens, hidden_size]`)
/// and zero-padded `out_f16` (`[q4_tensor_padded_rows(tokens), hidden_size]`) in one pass, returning
/// a typed [`RawF16Act`] ready for Metal 4 `LinearInput::RawF16` sibling projections.
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_residual_read_rmsnorm_to_f16(
    encoder: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    read_logit: &Buffer,
    norm_weight: &Buffer,
    out_f32: &Buffer,
    out_f16: &Buffer,
    eps: f32,
) -> Result<RawF16Act, GpuError> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "wide_residual_read_rmsnorm_to_f16 requires positive finite eps".into(),
        ));
    }
    let f32b = size_of::<f32>();
    let padded_rows = q4_tensor_padded_rows(shape.tokens);
    check_buf_bytes(
        streams,
        shape.tokens * shape.num_streams * shape.hidden_size * f32b,
        "wide_residual streams",
    )?;
    check_buf_bytes(
        read_logit,
        shape.num_streams * f32b,
        "wide_residual read_logit",
    )?;
    check_buf_bytes(
        norm_weight,
        shape.hidden_size * f32b,
        "wide_residual norm_weight",
    )?;
    check_buf_bytes(
        out_f32,
        shape.tokens * shape.hidden_size * f32b,
        "wide_residual out_f32",
    )?;
    let dst = RawF16Act::new(
        out_f16.clone(),
        shape.tokens,
        padded_rows,
        shape.hidden_size,
    )?;
    if shape.num_streams == 3 && shape.hidden_size.is_multiple_of(4) {
        check_buf_align16(streams, "wide_residual streams")?;
        check_buf_align16(norm_weight, "wide_residual norm_weight")?;
        check_buf_align16(out_f32, "wide_residual out_f32")?;
    }
    let params = WideResidualReadToF16Params {
        hidden_size: shape.hidden_size as u32,
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        padded_rows: padded_rows as u32,
        eps,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    encoder.bind(0, streams);
    encoder.bind(1, read_logit);
    encoder.bind(2, norm_weight);
    encoder.bind(3, out_f32);
    encoder.bind(4, out_f16);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        WIDE_RESIDUAL_READ_RMSNORM_TO_F16_KERNEL,
        padded_rows,
        1,
        256,
    )?;
    Ok(dst)
}

/// Exact FP64 CPU reference for N-stream wide-residual read + optional RMSNorm.
pub fn wide_residual_read_reference_f64(
    streams: &[f64],
    read_logit: &[f64],
    norm_weight: Option<&[f64]>,
    hidden_size: usize,
    tokens: usize,
    eps: f64,
) -> Vec<f64> {
    let num_streams = read_logit.len();
    let mut out = vec![0.0_f64; tokens * hidden_size];
    for t in 0..tokens {
        let row = &mut out[t * hidden_size..(t + 1) * hidden_size];
        for (s, &logit) in read_logit.iter().enumerate() {
            let g = 1.0 / (1.0 + (-logit).exp());
            let src = &streams
                [(t * num_streams + s) * hidden_size..(t * num_streams + s + 1) * hidden_size];
            for (dst, &v) in row.iter_mut().zip(src) {
                *dst += g * v;
            }
        }
        if let Some(w) = norm_weight {
            let mean_sq = row.iter().map(|x| x * x).sum::<f64>() / hidden_size as f64;
            let inv = (mean_sq + eps).sqrt().recip();
            for (dst, &wv) in row.iter_mut().zip(w) {
                *dst *= inv * wv;
            }
        }
    }
    out
}

/// Exact FP64 CPU reference for N-stream wide-residual write with discount/retention.
#[allow(clippy::too_many_arguments)]
pub fn wide_residual_write_reference_f64(
    streams: &mut [f64],
    update: &[f64],
    extra: Option<&[f64]>,
    write_logit: &[f64],
    retention_logit: &[f64],
    hidden_size: usize,
    tokens: usize,
    max_forget: f64,
) {
    let num_streams = write_logit.len();
    for t in 0..tokens {
        for s in 0..num_streams {
            let keep = 1.0 - max_forget / (1.0 + retention_logit[s].exp());
            let gain = 2.0 / (1.0 + (-write_logit[s]).exp());
            let dst = &mut streams
                [(t * num_streams + s) * hidden_size..(t * num_streams + s + 1) * hidden_size];
            for d in 0..hidden_size {
                let mut u = update[t * hidden_size + d];
                if let Some(ex) = extra {
                    u += ex[t * hidden_size + d];
                }
                dst[d] = keep * dst[d] + gain * u;
            }
        }
    }
}

#[cfg(test)]
mod h1_tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn wide_residual_read_rmsnorm_to_f16_and_predicated_writes_match_ref_and_abort() {
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(WIDE_RESIDUAL_KERNELS);
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };

        let tokens = 3usize;
        let num_streams = 3usize;
        let hidden = 64usize;
        let eps = 1e-5f32;
        let padded = q4_tensor_padded_rows(tokens);
        let shape = WideResidualShape::new(hidden, tokens, num_streams).unwrap();

        let streams_init: Vec<f32> = (0..tokens * num_streams * hidden)
            .map(|i| ((i as f32 * 0.13).sin()) * 0.7)
            .collect();
        let read_logit = [0.2f32, -0.4, 0.7];
        let write_logit = [-0.3f32, 0.1, 0.5];
        let retention_logit = [0.6f32, -0.2, 0.4];
        let norm_w: Vec<f32> = (0..hidden).map(|d| 0.8 + 0.01 * (d as f32)).collect();
        let update: Vec<f32> = (0..tokens * hidden)
            .map(|i| ((i as f32 * 0.21).cos()) * 0.5)
            .collect();

        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let streams_b = dev.buffer_from_bytes(&to_bytes(&streams_init)).unwrap();
        let read_b = dev.buffer_from_bytes(&to_bytes(&read_logit)).unwrap();
        let write_b = dev.buffer_from_bytes(&to_bytes(&write_logit)).unwrap();
        let ret_b = dev.buffer_from_bytes(&to_bytes(&retention_logit)).unwrap();
        let norm_b = dev.buffer_from_bytes(&to_bytes(&norm_w)).unwrap();
        let update_b = dev.buffer_from_bytes(&to_bytes(&update)).unwrap();
        let mut out_f32 = dev.buffer(tokens * hidden * size_of::<f32>()).unwrap();
        let out_f16 = dev.buffer(padded * hidden * size_of::<u16>()).unwrap();

        // 1. Fused read + rmsnorm to f32 + zero-padded f16
        {
            let enc = dev.encode().unwrap();
            let raw_f16 = encode_wide_residual_read_rmsnorm_to_f16(
                &enc, shape, &streams_b, &read_b, &norm_b, &out_f32, &out_f16, eps,
            )
            .unwrap();
            assert_eq!(raw_f16.rows(), tokens);
            assert_eq!(raw_f16.zero_padded_rows(), padded);
            enc.finish().unwrap();
        }
        let f16_to_f32 = |bits: u16| -> f32 {
            let sign = u32::from(bits >> 15) << 31;
            let exp = u32::from((bits >> 10) & 0x1F);
            let mant = u32::from(bits & 0x03FF);
            if exp == 0 {
                if mant == 0 {
                    f32::from_bits(sign)
                } else {
                    let v = (mant as f32) * 2.0f32.powi(-24);
                    if sign != 0 {
                        -v
                    } else {
                        v
                    }
                }
            } else if exp == 31 {
                f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
            } else {
                f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
            }
        };
        let s64: Vec<f64> = streams_init.iter().map(|&v| f64::from(v)).collect();
        let r64: Vec<f64> = read_logit.iter().map(|&v| f64::from(v)).collect();
        let nw64: Vec<f64> = norm_w.iter().map(|&v| f64::from(v)).collect();
        let ref_f64 =
            wide_residual_read_reference_f64(&s64, &r64, Some(&nw64), hidden, tokens, eps.into());
        let got32 = out_f32.read_f32().unwrap();
        let raw16_bytes = out_f16.read_bytes();
        let got16_bits: Vec<u16> = raw16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        for (i, (&want, &got)) in ref_f64.iter().zip(got32.iter()).enumerate() {
            assert!((got - want as f32).abs() <= 1e-4, "f32 mismatch@{i}");
            let h = f16_to_f32(got16_bits[i]);
            assert!((h - want as f32).abs() <= 2e-3, "f16 mismatch@{i}");
        }
        for &bits in &got16_bits[tokens * hidden..padded * hidden] {
            assert_eq!(bits, 0u16, "padded tail must be zero");
        }

        // 2. Predicated writes skip when abort_flag != 0
        let sentinel_out = vec![123.25f32; tokens * hidden];
        out_f32.write_f32(&sentinel_out).unwrap();
        let abort_on = dev.buffer_from_bytes(&1u32.to_le_bytes()).unwrap();
        {
            let enc = dev.encode().unwrap();
            encode_wide_residual_write_predicated(
                &enc,
                shape,
                &streams_b,
                &update_b,
                None,
                &write_b,
                &ret_b,
                0.5,
                Some(&abort_on),
            )
            .unwrap();
            encode_wide_residual_write_read_rmsnorm_predicated(
                &enc,
                shape,
                &streams_b,
                &update_b,
                None,
                &write_b,
                &ret_b,
                &read_b,
                &norm_b,
                &out_f32,
                0.5,
                eps,
                Some(&abort_on),
            )
            .unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(streams_b.read_f32().unwrap(), streams_init);
        assert_eq!(out_f32.read_f32().unwrap(), sentinel_out);
    }
}
