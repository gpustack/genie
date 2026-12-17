//! Host dispatch wrappers for model-agnostic bidirectional multi-head
//! cross-attention kernels (`nn_cross_attn.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{Buffer, Encoder, GpuError};

/// Kernel file stem for the portable bidirectional cross-attention library.
pub const CROSS_ATTN_KERNEL_STEM: &str = "nn_cross_attn";

/// Unmasked bidirectional multi-head scaled dot-product attention over `f32`
/// `Q [q_rows, num_heads, head_dim]`, `K/V [kv_rows, num_heads, head_dim]`,
/// and `out [q_rows, num_heads, head_dim]`.
pub const CROSS_ATTN_F32_KERNEL: &str = "cross_attn_f32";

/// Unmasked bidirectional multi-head scaled dot-product attention over `bf16`
/// inputs/outputs with `f32` dot-product, online-softmax, and value accumulation.
pub const CROSS_ATTN_BF16_KERNEL: &str = "cross_attn_bf16";

/// All MSL entry points compiled from `nn_cross_attn.metal`.
pub const CROSS_ATTN_KERNELS: &[&str] = &[CROSS_ATTN_F32_KERNEL, CROSS_ATTN_BF16_KERNEL];

/// Threads per threadgroup (`8` simdgroups × `32` lanes) for `nn_cross_attn.metal`.
const CROSS_ATTN_TG_THREADS: usize = 256;

/// Kernel-list collector for callers registering cross-attention pipelines at
/// `Device::open`.
pub const fn required_cross_attn_kernels() -> &'static [&'static str] {
    CROSS_ATTN_KERNELS
}

/// Shape, logit scale, and byte-offset descriptor for bidirectional multi-head
/// cross-attention.
///
/// Tensor layouts are contiguous row-major:
/// - `Q`, `out`: `[q_rows, num_heads, head_dim]`
/// - `K`, `V`: `[kv_rows, num_heads, head_dim]`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossAttnArgs {
    /// Number of query rows (`>= 1`).
    pub q_rows: usize,
    /// Number of key/value rows (`>= 1`).
    pub kv_rows: usize,
    /// Number of attention heads (`>= 1`).
    pub num_heads: usize,
    /// Per-head channel width (`>= 1`).
    pub head_dim: usize,
    /// Scaled dot-product multiplier (typically `1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Byte offset into `q`.
    pub q_offset_bytes: usize,
    /// Byte offset into `k`.
    pub k_offset_bytes: usize,
    /// Byte offset into `v`.
    pub v_offset_bytes: usize,
    /// Byte offset into `out`.
    pub out_offset_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CrossAttnParams {
    q_rows: u32,
    kv_rows: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const CROSS_ATTN_PARAMS_BYTES: usize = size_of::<CrossAttnParams>();

impl CrossAttnParams {
    fn to_le_bytes(self) -> [u8; CROSS_ATTN_PARAMS_BYTES] {
        let mut out = [0u8; CROSS_ATTN_PARAMS_BYTES];
        let mut pos = 0;
        for field in [
            self.q_rows.to_le_bytes(),
            self.kv_rows.to_le_bytes(),
            self.num_heads.to_le_bytes(),
            self.head_dim.to_le_bytes(),
            self.scale.to_le_bytes(),
            self.pad0.to_le_bytes(),
            self.pad1.to_le_bytes(),
            self.pad2.to_le_bytes(),
        ] {
            out[pos..pos + field.len()].copy_from_slice(&field);
            pos += field.len();
        }
        debug_assert_eq!(pos, CROSS_ATTN_PARAMS_BYTES);
        out
    }
}

impl CrossAttnArgs {
    /// Build a validated descriptor with default `scale = 1.0 / sqrt(head_dim)`
    /// and zero buffer offsets.
    pub fn new(
        q_rows: usize,
        kv_rows: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self, GpuError> {
        let args = Self {
            q_rows,
            kv_rows,
            num_heads,
            head_dim,
            scale: if head_dim > 0 {
                1.0 / (head_dim as f32).sqrt()
            } else {
                0.0
            },
            q_offset_bytes: 0,
            k_offset_bytes: 0,
            v_offset_bytes: 0,
            out_offset_bytes: 0,
        };
        args.validate_shape()?;
        Ok(args)
    }

    /// Override the dot-product logit scale.
    pub fn with_scale(mut self, scale: f32) -> Result<Self, GpuError> {
        if !scale.is_finite() {
            return Err(GpuError::Encode(format!(
                "cross_attn scale must be finite, got {scale}"
            )));
        }
        self.scale = scale;
        Ok(self)
    }

    /// Override the byte offsets into `q`, `k`, `v`, and `out`.
    pub const fn with_offsets(
        mut self,
        q_offset_bytes: usize,
        k_offset_bytes: usize,
        v_offset_bytes: usize,
        out_offset_bytes: usize,
    ) -> Self {
        self.q_offset_bytes = q_offset_bytes;
        self.k_offset_bytes = k_offset_bytes;
        self.v_offset_bytes = v_offset_bytes;
        self.out_offset_bytes = out_offset_bytes;
        self
    }

    /// Required byte length of `Q` or `out` for an element size of `elem_bytes`.
    pub fn q_bytes(&self, elem_bytes: usize) -> Result<usize, GpuError> {
        self.q_rows
            .checked_mul(self.num_heads)
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or_else(|| GpuError::Encode("cross_attn Q/out byte length overflow".to_owned()))
    }

    /// Required byte length of `K` or `V` for an element size of `elem_bytes`.
    pub fn kv_bytes(&self, elem_bytes: usize) -> Result<usize, GpuError> {
        self.kv_rows
            .checked_mul(self.num_heads)
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or_else(|| GpuError::Encode("cross_attn K/V byte length overflow".to_owned()))
    }

    fn validate_shape(&self) -> Result<(), GpuError> {
        if self.q_rows == 0 || self.kv_rows == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return Err(GpuError::Encode(format!(
                "cross_attn requires non-zero dimensions, got q_rows={} kv_rows={} num_heads={} head_dim={}",
                self.q_rows, self.kv_rows, self.num_heads, self.head_dim
            )));
        }
        for (field, value) in [
            ("q_rows", self.q_rows),
            ("kv_rows", self.kv_rows),
            ("num_heads", self.num_heads),
            ("head_dim", self.head_dim),
        ] {
            if u32::try_from(value).is_err() {
                return Err(GpuError::Encode(format!(
                    "cross_attn {field} ({value}) exceeds u32::MAX"
                )));
            }
        }
        if !self.scale.is_finite() {
            return Err(GpuError::Encode(format!(
                "cross_attn scale must be finite, got {}",
                self.scale
            )));
        }
        Ok(())
    }

    fn params_bytes(&self) -> [u8; CROSS_ATTN_PARAMS_BYTES] {
        CrossAttnParams {
            q_rows: self.q_rows as u32,
            kv_rows: self.kv_rows as u32,
            num_heads: self.num_heads as u32,
            head_dim: self.head_dim as u32,
            scale: self.scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
        .to_le_bytes()
    }
}

fn check_buffer_range(
    label: &'static str,
    buf: &Buffer,
    offset_bytes: usize,
    needed_bytes: usize,
    elem_align: usize,
) -> Result<(), GpuError> {
    if !offset_bytes.is_multiple_of(elem_align) {
        return Err(GpuError::Encode(format!(
            "cross_attn {label} offset ({offset_bytes}) must be {elem_align}-byte aligned"
        )));
    }
    let end = offset_bytes.checked_add(needed_bytes).ok_or_else(|| {
        GpuError::Encode(format!("cross_attn {label} offset + byte length overflow"))
    })?;
    if end > buf.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset: offset_bytes,
            len: needed_bytes,
            available: buf.len(),
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum CrossAttnDtype {
    F32,
    Bf16,
}

impl CrossAttnDtype {
    const fn kernel(self) -> &'static str {
        match self {
            Self::F32 => CROSS_ATTN_F32_KERNEL,
            Self::Bf16 => CROSS_ATTN_BF16_KERNEL,
        }
    }

    const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => size_of::<f32>(),
            Self::Bf16 => size_of::<u16>(),
        }
    }
}

fn encode_cross_attn_common(
    encoder: &Encoder<'_>,
    dtype: CrossAttnDtype,
    args: CrossAttnArgs,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    args.validate_shape()?;
    let elem_bytes = dtype.elem_bytes();
    let q_bytes = args.q_bytes(elem_bytes)?;
    let kv_bytes = args.kv_bytes(elem_bytes)?;
    check_buffer_range("q", q, args.q_offset_bytes, q_bytes, elem_bytes)?;
    check_buffer_range("k", k, args.k_offset_bytes, kv_bytes, elem_bytes)?;
    check_buffer_range("v", v, args.v_offset_bytes, kv_bytes, elem_bytes)?;
    check_buffer_range("out", out, args.out_offset_bytes, q_bytes, elem_bytes)?;

    let params = args.params_bytes();
    encoder.bind_at(0, q, args.q_offset_bytes);
    encoder.bind_at(1, k, args.k_offset_bytes);
    encoder.bind_at(2, v, args.v_offset_bytes);
    encoder.bind_at(3, out, args.out_offset_bytes);
    encoder.set_bytes(4, &params);
    encoder.dispatch_threadgroups(
        dtype.kernel(),
        args.num_heads,
        args.q_rows,
        CROSS_ATTN_TG_THREADS,
    )
}

/// Encode unmasked bidirectional multi-head cross-attention over `f32` tensors.
pub fn encode_cross_attn_f32(
    encoder: &Encoder<'_>,
    args: CrossAttnArgs,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_cross_attn_common(encoder, CrossAttnDtype::F32, args, q, k, v, out)
}

/// Encode unmasked bidirectional multi-head cross-attention over `bf16` tensors
/// (with `f32` accumulation for dot products, online softmax, and weighted values).
pub fn encode_cross_attn_bf16(
    encoder: &Encoder<'_>,
    args: CrossAttnArgs,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_cross_attn_common(encoder, CrossAttnDtype::Bf16, args, q, k, v, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn cross_attn_args_rejects_zero_dims_overflow_and_non_finite_scale() {
        assert!(CrossAttnArgs::new(0, 4, 4, 64).is_err());
        assert!(CrossAttnArgs::new(4, 0, 4, 64).is_err());
        assert!(CrossAttnArgs::new(4, 4, 0, 64).is_err());
        assert!(CrossAttnArgs::new(4, 4, 4, 0).is_err());

        let valid = CrossAttnArgs::new(4, 8, 16, 64).expect("valid shape");
        assert!((valid.scale - 0.125).abs() < 1e-6);
        assert!(valid.with_scale(f32::NAN).is_err());
        assert!(valid.with_scale(f32::INFINITY).is_err());
        assert!(valid.with_scale(f32::NEG_INFINITY).is_err());
        assert!(valid.with_scale(0.0).is_ok());
        assert!(valid.with_scale(-2.0).is_ok());

        // Byte-size overflow must return Err rather than wrap or panic.
        let huge = CrossAttnArgs {
            q_rows: u32::MAX as usize,
            kv_rows: u32::MAX as usize,
            num_heads: u32::MAX as usize,
            head_dim: 64,
            scale: 0.125,
            q_offset_bytes: 0,
            k_offset_bytes: 0,
            v_offset_bytes: 0,
            out_offset_bytes: 0,
        };
        assert!(huge.q_bytes(4).is_err());
        assert!(huge.kv_bytes(2).is_err());
    }

    #[test]
    fn cross_attn_encoder_validates_alignment_and_buffer_bounds() {
        let Ok(dev) = Device::open(required_cross_attn_kernels()) else {
            return;
        };
        let args = CrossAttnArgs::new(2, 3, 4, 64).expect("valid args");
        let q_ok = dev.buffer(args.q_bytes(4).unwrap()).unwrap();
        let kv_ok = dev.buffer(args.kv_bytes(4).unwrap()).unwrap();
        let out_ok = dev.buffer(args.q_bytes(4).unwrap()).unwrap();
        let tiny = dev.buffer(16).unwrap();

        // Undersized buffers rejected with RangeOutOfBounds.
        let enc = dev.encode().unwrap();
        assert!(matches!(
            encode_cross_attn_f32(&enc, args, &tiny, &kv_ok, &kv_ok, &out_ok),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            encode_cross_attn_f32(&enc, args, &q_ok, &tiny, &kv_ok, &out_ok),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            encode_cross_attn_f32(&enc, args, &q_ok, &kv_ok, &tiny, &out_ok),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            encode_cross_attn_f32(&enc, args, &q_ok, &kv_ok, &kv_ok, &tiny),
            Err(GpuError::RangeOutOfBounds { .. })
        ));

        // Misaligned offsets rejected with Encode.
        let bad_f32_off = args.with_offsets(2, 0, 0, 0);
        assert!(matches!(
            encode_cross_attn_f32(&enc, bad_f32_off, &q_ok, &kv_ok, &kv_ok, &out_ok),
            Err(GpuError::Encode(_))
        ));
        let bad_bf16_off = args.with_offsets(1, 0, 0, 0);
        assert!(matches!(
            encode_cross_attn_bf16(&enc, bad_bf16_off, &q_ok, &kv_ok, &kv_ok, &out_ok),
            Err(GpuError::Encode(_))
        ));

        // Offset + length past end of buffer rejected.
        let oob_off = args.with_offsets(4, 0, 0, 0);
        assert!(matches!(
            encode_cross_attn_f32(&enc, oob_off, &q_ok, &kv_ok, &kv_ok, &out_ok),
            Err(GpuError::RangeOutOfBounds { .. })
        ));

        // Zero-dim struct literal rejected before dispatch.
        let mut zero_q = args;
        zero_q.q_rows = 0;
        assert!(matches!(
            encode_cross_attn_f32(&enc, zero_q, &q_ok, &kv_ok, &kv_ok, &out_ok),
            Err(GpuError::Encode(_))
        ));
        drop(enc);

        // Verify constant-buffer params length matches `size_of::<CrossAttnParams>()`
        // and a valid F32 dispatch completes cleanly on Metal.
        assert_eq!(args.params_bytes().len(), size_of::<CrossAttnParams>());
        let enc_ok = dev.encode().unwrap();
        encode_cross_attn_f32(&enc_ok, args, &q_ok, &kv_ok, &kv_ok, &out_ok).unwrap();
        enc_ok.finish().unwrap();

        // Verify both PSOs compile with healthy threadgroup occupancy (>= 256).
        for &kernel in required_cross_attn_kernels() {
            let max_tg = dev
                .max_threads_per_threadgroup(kernel)
                .unwrap_or_else(|| panic!("missing PSO for {kernel}"));
            assert!(
                max_tg >= CROSS_ATTN_TG_THREADS,
                "{kernel} max_threads_per_threadgroup={max_tg} < {CROSS_ATTN_TG_THREADS}"
            );
        }
    }
}
