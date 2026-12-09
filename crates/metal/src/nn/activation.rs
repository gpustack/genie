//! Zero-cost value-held typed GPU activation views and staging helpers.
//!
//! Each activation wrapper holds ref-counted [`Buffer`] handle(s) by value so
//! sub-views sliced from a shared workspace require no lifetime gymnastics,
//! while enforcing shape bounds, zero-padded tail-row invariants, and
//! non-overlapping byte spans when sharing one underlying Metal allocation.

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{
    encode_f32_to_bf16, encode_f32_to_f16, encode_f32_to_f16_g64, encode_f32_to_i8_g64,
    encode_skinny_f32_to_f16_rowsums, q4_tensor_padded_rows, skinny_padded_rows,
    skinny_row_sums_bytes, w4a8_storage_rows, Buffer, Encoder, GpuError, Q4_GROUP,
    Q4_SKINNY_MAX_ROWS,
};

/// Validate that two [`Buffer`] handles do not overlap when backed by the same
/// underlying Metal allocation.
pub fn ensure_disjoint_buffers(
    a: &Buffer,
    a_label: &str,
    b: &Buffer,
    b_label: &str,
) -> Result<(), GpuError> {
    let same_alloc = std::ptr::eq(
        std::ptr::from_ref(a.raw_buffer()).cast::<u8>(),
        std::ptr::from_ref(b.raw_buffer()).cast::<u8>(),
    );
    if !same_alloc {
        return Ok(());
    }
    let a_start = a.span_offset();
    let a_end = a_start.saturating_add(a.len());
    let b_start = b.span_offset();
    let b_end = b_start.saturating_add(b.len());
    if a_start < b_end && b_start < a_end {
        return Err(GpuError::Encode(format!(
            "overlapping sub-views in shared Metal allocation: {a_label} [{a_start}..{a_end}) overlaps {b_label} [{b_start}..{b_end})"
        )));
    }
    Ok(())
}

/// Contiguous row-major FP32 activation matrix `[rows, cols]`.
#[derive(Clone, Debug)]
pub struct F32Act {
    buf: Buffer,
    rows: usize,
    cols: usize,
}

impl F32Act {
    pub fn new(buf: Buffer, rows: usize, cols: usize) -> Result<Self, GpuError> {
        let min_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                GpuError::Encode(format!("F32Act byte span overflow rows={rows} cols={cols}"))
            })?;
        if rows == 0 || cols == 0 || buf.len() < min_bytes {
            return Err(GpuError::Encode(format!(
                "F32Act invalid shape rows={rows} cols={cols} buf_len={}",
                buf.len()
            )));
        }
        Ok(Self { buf, rows, cols })
    }

    /// Share a contiguous row range `[first_row .. first_row + row_count)` from this matrix.
    pub fn slice_rows(&self, first_row: usize, row_count: usize) -> Result<Self, GpuError> {
        if row_count == 0
            || first_row
                .checked_add(row_count)
                .is_none_or(|end| end > self.rows)
        {
            return Err(GpuError::Encode(format!(
                "F32Act::slice_rows out of bounds first_row={first_row} row_count={row_count} rows={}",
                self.rows
            )));
        }
        let row_bytes = self.cols * size_of::<f32>();
        let sub = self
            .buf
            .byte_slice(first_row * row_bytes, row_count * row_bytes)?;
        Self::new(sub, row_count, self.cols)
    }

    pub fn buf(&self) -> &Buffer {
        &self.buf
    }

    pub fn into_buf(self) -> Buffer {
        self.buf
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }
}

/// Contiguous row-major FP16 (`half`) activation matrix with explicit zero-padded row count.
#[derive(Clone, Debug)]
pub struct RawF16Act {
    buf: Buffer,
    rows: usize,
    zero_padded_rows: usize,
    cols: usize,
}

impl RawF16Act {
    pub fn new(
        buf: Buffer,
        rows: usize,
        zero_padded_rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        let min_bytes = zero_padded_rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| {
                GpuError::Encode(format!(
                    "RawF16Act byte span overflow zero_padded_rows={zero_padded_rows} cols={cols}"
                ))
            })?;
        if rows == 0 || cols == 0 || zero_padded_rows < rows || buf.len() < min_bytes {
            return Err(GpuError::Encode(format!(
                "RawF16Act invalid shape rows={rows} zero_padded_rows={zero_padded_rows} cols={cols} buf_len={}",
                buf.len()
            )));
        }
        Ok(Self {
            buf,
            rows,
            zero_padded_rows,
            cols,
        })
    }

    /// Construct an unpadded FP16 activation matrix (`zero_padded_rows = rows`),
    /// suitable for fused epilogue producers and `sg_tensor` / `HalfMmaWide` consumers.
    pub fn unpadded(buf: Buffer, rows: usize, cols: usize) -> Result<Self, GpuError> {
        Self::new(buf, rows, rows, cols)
    }

    /// Enforce zero-padded tail rows before cooperative 2D-DMA `matmul_tensor` dispatch.
    pub fn require_zero_padded_rows(&self, min_padded_rows: usize) -> Result<&Buffer, GpuError> {
        if self.zero_padded_rows < min_padded_rows {
            return Err(GpuError::Encode(format!(
                "RawF16Act has zero_padded_rows={} < required {min_padded_rows}",
                self.zero_padded_rows
            )));
        }
        Ok(&self.buf)
    }

    /// Share a contiguous row range `[first_row .. first_row + row_count)` with
    /// `zero_padded_rows = row_count`.
    pub fn slice_rows(&self, first_row: usize, row_count: usize) -> Result<Self, GpuError> {
        if row_count == 0
            || first_row
                .checked_add(row_count)
                .is_none_or(|end| end > self.rows)
        {
            return Err(GpuError::Encode(format!(
                "RawF16Act::slice_rows out of bounds first_row={first_row} row_count={row_count} rows={}",
                self.rows
            )));
        }
        let row_bytes = self.cols * size_of::<u16>();
        let sub = self
            .buf
            .byte_slice(first_row * row_bytes, row_count * row_bytes)?;
        Self::new(sub, row_count, row_count, self.cols)
    }

    pub fn buf(&self) -> &Buffer {
        &self.buf
    }

    pub fn into_buf(self) -> Buffer {
        self.buf
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn zero_padded_rows(&self) -> usize {
        self.zero_padded_rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }
}

/// Contiguous row-major BF16 (`bfloat`) activation matrix with explicit zero-padded row count.
#[derive(Clone, Debug)]
pub struct RawBf16Act {
    buf: Buffer,
    rows: usize,
    zero_padded_rows: usize,
    cols: usize,
}

impl RawBf16Act {
    pub fn new(
        buf: Buffer,
        rows: usize,
        zero_padded_rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        let min_bytes = zero_padded_rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| {
                GpuError::Encode(format!(
                    "RawBf16Act byte span overflow zero_padded_rows={zero_padded_rows} cols={cols}"
                ))
            })?;
        if rows == 0 || cols == 0 || zero_padded_rows < rows || buf.len() < min_bytes {
            return Err(GpuError::Encode(format!(
                "RawBf16Act invalid shape rows={rows} zero_padded_rows={zero_padded_rows} cols={cols} buf_len={}",
                buf.len()
            )));
        }
        Ok(Self {
            buf,
            rows,
            zero_padded_rows,
            cols,
        })
    }

    /// Construct an unpadded BF16 activation matrix (`zero_padded_rows = rows`).
    pub fn unpadded(buf: Buffer, rows: usize, cols: usize) -> Result<Self, GpuError> {
        Self::new(buf, rows, rows, cols)
    }

    /// Enforce zero-padded tail rows before cooperative 2D-DMA `bf16_matmul_tensor` dispatch.
    pub fn require_zero_padded_rows(&self, min_padded_rows: usize) -> Result<&Buffer, GpuError> {
        if self.zero_padded_rows < min_padded_rows {
            return Err(GpuError::Encode(format!(
                "RawBf16Act has zero_padded_rows={} < required {min_padded_rows}",
                self.zero_padded_rows
            )));
        }
        Ok(&self.buf)
    }

    /// Share a contiguous row range `[first_row .. first_row + row_count)` with
    /// `zero_padded_rows = row_count`.
    pub fn slice_rows(&self, first_row: usize, row_count: usize) -> Result<Self, GpuError> {
        if row_count == 0
            || first_row
                .checked_add(row_count)
                .is_none_or(|end| end > self.rows)
        {
            return Err(GpuError::Encode(format!(
                "RawBf16Act::slice_rows out of bounds first_row={first_row} row_count={row_count} rows={}",
                self.rows
            )));
        }
        let row_bytes = self.cols * size_of::<u16>();
        let sub = self
            .buf
            .byte_slice(first_row * row_bytes, row_count * row_bytes)?;
        Self::new(sub, row_count, row_count, self.cols)
    }

    pub fn buf(&self) -> &Buffer {
        &self.buf
    }

    pub fn into_buf(self) -> Buffer {
        self.buf
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn zero_padded_rows(&self) -> usize {
        self.zero_padded_rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }
}

/// Padded FP16 activation matrix + per-64-group FP32 `row_sums` (`[cols / 64, 16]`)
/// consumed by skinny HMMA (`q4_matmul_skinny_f16_*`, `q8_matmul_skinny_f16_*`).
#[derive(Clone, Debug)]
pub struct SkinnyF16Act {
    half: Buffer,
    row_sums: Buffer,
    rows: usize,
    padded_rows: usize,
    cols: usize,
}

impl SkinnyF16Act {
    pub fn new(half: Buffer, row_sums: Buffer, rows: usize, cols: usize) -> Result<Self, GpuError> {
        Self::with_padded_rows(half, row_sums, rows, skinny_padded_rows(rows), cols)
    }

    pub fn with_padded_rows(
        half: Buffer,
        row_sums: Buffer,
        rows: usize,
        padded_rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        if rows == 0 || rows > Q4_SKINNY_MAX_ROWS {
            return Err(GpuError::Encode(format!(
                "SkinnyF16Act requires rows in 1..={Q4_SKINNY_MAX_ROWS}, got {rows}"
            )));
        }
        let expected_pad = skinny_padded_rows(rows);
        if padded_rows != expected_pad {
            return Err(GpuError::Encode(format!(
                "SkinnyF16Act requires padded_rows == {expected_pad} for rows={rows}, got {padded_rows}"
            )));
        }
        if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "SkinnyF16Act requires non-zero cols divisible by {Q4_GROUP}, got {cols}"
            )));
        }
        let min_half_bytes = padded_rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| GpuError::Encode("SkinnyF16Act half byte span overflow".to_owned()))?;
        let min_sums_bytes = skinny_row_sums_bytes(cols);
        if half.len() < min_half_bytes || row_sums.len() < min_sums_bytes {
            return Err(GpuError::Encode(format!(
                "SkinnyF16Act buffer too small (half {}/{min_half_bytes}, row_sums {}/{min_sums_bytes})",
                half.len(),
                row_sums.len()
            )));
        }
        ensure_disjoint_buffers(
            &half,
            "SkinnyF16Act.half",
            &row_sums,
            "SkinnyF16Act.row_sums",
        )?;
        Ok(Self {
            half,
            row_sums,
            rows,
            padded_rows,
            cols,
        })
    }

    pub fn half(&self) -> &Buffer {
        &self.half
    }

    pub fn row_sums(&self) -> &Buffer {
        &self.row_sums
    }

    pub fn into_parts(self) -> (Buffer, Buffer) {
        (self.half, self.row_sums)
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn padded_rows(&self) -> usize {
        self.padded_rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }
}

/// MXU nibble-deinterleaved FP16 activation matrix + per-64-group `float2` `scales`
/// (`[cols / 64, storage_rows]`) consumed by `W4A16_MXU` kernels.
#[derive(Clone, Debug)]
pub struct MxuF16G64Act {
    half: Buffer,
    scales: Buffer,
    rows: usize,
    storage_rows: usize,
    cols: usize,
}

impl MxuF16G64Act {
    pub fn new(half: Buffer, scales: Buffer, rows: usize, cols: usize) -> Result<Self, GpuError> {
        Self::with_storage_rows(half, scales, rows, w4a8_storage_rows(rows), cols)
    }

    pub fn with_storage_rows(
        half: Buffer,
        scales: Buffer,
        rows: usize,
        storage_rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "MxuF16G64Act requires non-zero rows and {Q4_GROUP}-aligned cols (got rows={rows}, cols={cols})"
            )));
        }
        let expected_storage_rows = w4a8_storage_rows(rows);
        if storage_rows != expected_storage_rows {
            return Err(GpuError::Encode(format!(
                "MxuF16G64Act requires storage_rows == {expected_storage_rows} for rows={rows}, got {storage_rows}"
            )));
        }
        let min_half_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| GpuError::Encode("MxuF16G64Act half byte span overflow".to_owned()))?;
        let min_scales_bytes = (cols / Q4_GROUP)
            .checked_mul(storage_rows)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| GpuError::Encode("MxuF16G64Act scales byte span overflow".to_owned()))?;
        if half.len() < min_half_bytes || scales.len() < min_scales_bytes {
            return Err(GpuError::Encode(format!(
                "MxuF16G64Act buffer too small (half {}/{min_half_bytes}, scales {}/{min_scales_bytes})",
                half.len(),
                scales.len()
            )));
        }
        ensure_disjoint_buffers(&half, "MxuF16G64Act.half", &scales, "MxuF16G64Act.scales")?;
        Ok(Self {
            half,
            scales,
            rows,
            storage_rows,
            cols,
        })
    }

    pub fn half(&self) -> &Buffer {
        &self.half
    }

    pub fn scales(&self) -> &Buffer {
        &self.scales
    }

    pub fn into_parts(self) -> (Buffer, Buffer) {
        (self.half, self.scales)
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn storage_rows(&self) -> usize {
        self.storage_rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }
}

/// Per-64-group quantized `int8` activation `codes` (32-row DMA tile-padded) + `float2(s_x, sum_x)`
/// `scales` (`[cols / 64, storage_rows]`) consumed by W4A8 TensorOps kernels.
#[derive(Clone, Debug)]
pub struct W4A8Int8Act {
    codes: Buffer,
    scales: Buffer,
    rows: usize,
    storage_rows: usize,
    cols: usize,
}

impl W4A8Int8Act {
    pub fn new(codes: Buffer, scales: Buffer, rows: usize, cols: usize) -> Result<Self, GpuError> {
        Self::with_storage_rows(codes, scales, rows, w4a8_storage_rows(rows), cols)
    }

    pub fn with_storage_rows(
        codes: Buffer,
        scales: Buffer,
        rows: usize,
        storage_rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "W4A8Int8Act requires non-zero rows and {Q4_GROUP}-aligned cols (got rows={rows}, cols={cols})"
            )));
        }
        let expected_storage_rows = w4a8_storage_rows(rows);
        if storage_rows != expected_storage_rows {
            return Err(GpuError::Encode(format!(
                "W4A8Int8Act requires storage_rows == {expected_storage_rows} for rows={rows}, got {storage_rows}"
            )));
        }
        let min_codes_bytes = rows
            .div_ceil(32)
            .checked_mul(32)
            .and_then(|padded_r| padded_r.checked_mul(cols))
            .ok_or_else(|| GpuError::Encode("W4A8Int8Act codes byte span overflow".to_owned()))?;
        let min_scales_bytes = (cols / Q4_GROUP)
            .checked_mul(storage_rows)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| GpuError::Encode("W4A8Int8Act scales byte span overflow".to_owned()))?;
        if codes.len() < min_codes_bytes || scales.len() < min_scales_bytes {
            return Err(GpuError::Encode(format!(
                "W4A8Int8Act buffer too small (codes {}/{min_codes_bytes}, scales {}/{min_scales_bytes})",
                codes.len(),
                scales.len()
            )));
        }
        ensure_disjoint_buffers(&codes, "W4A8Int8Act.codes", &scales, "W4A8Int8Act.scales")?;
        Ok(Self {
            codes,
            scales,
            rows,
            storage_rows,
            cols,
        })
    }

    pub fn codes(&self) -> &Buffer {
        &self.codes
    }

    pub fn scales(&self) -> &Buffer {
        &self.scales
    }

    pub fn into_parts(self) -> (Buffer, Buffer) {
        (self.codes, self.scales)
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn storage_rows(&self) -> usize {
        self.storage_rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }
}

/// Strongly typed populated activation operand passed to [`super::encode_linear_typed`].
#[derive(Clone, Debug)]
pub enum LinearInput {
    F32(F32Act),
    RawF16(RawF16Act),
    RawBf16(RawBf16Act),
    SkinnyF16(SkinnyF16Act),
    MxuF16G64(MxuF16G64Act),
    W4A8Int8(W4A8Int8Act),
}

impl LinearInput {
    pub const fn rows(&self) -> usize {
        match self {
            Self::F32(a) => a.rows(),
            Self::RawF16(a) => a.rows(),
            Self::RawBf16(a) => a.rows(),
            Self::SkinnyF16(a) => a.rows(),
            Self::MxuF16G64(a) => a.rows(),
            Self::W4A8Int8(a) => a.rows(),
        }
    }

    pub const fn cols(&self) -> usize {
        match self {
            Self::F32(a) => a.cols(),
            Self::RawF16(a) => a.cols(),
            Self::RawBf16(a) => a.cols(),
            Self::SkinnyF16(a) => a.cols(),
            Self::MxuF16G64(a) => a.cols(),
            Self::W4A8Int8(a) => a.cols(),
        }
    }
}

impl From<F32Act> for LinearInput {
    fn from(v: F32Act) -> Self {
        Self::F32(v)
    }
}

impl From<RawF16Act> for LinearInput {
    fn from(v: RawF16Act) -> Self {
        Self::RawF16(v)
    }
}

impl From<RawBf16Act> for LinearInput {
    fn from(v: RawBf16Act) -> Self {
        Self::RawBf16(v)
    }
}

impl From<SkinnyF16Act> for LinearInput {
    fn from(v: SkinnyF16Act) -> Self {
        Self::SkinnyF16(v)
    }
}

impl From<MxuF16G64Act> for LinearInput {
    fn from(v: MxuF16G64Act) -> Self {
        Self::MxuF16G64(v)
    }
}

impl From<W4A8Int8Act> for LinearInput {
    fn from(v: W4A8Int8Act) -> Self {
        Self::W4A8Int8(v)
    }
}

/// Convert `[rows, cols]` FP32 activations into zero-padded FP16 (`zero_padded_rows = q4_tensor_padded_rows(rows)`),
/// validating source and destination capacities before GPU dispatch.
pub fn encode_f32_to_f16_into(
    encoder: &Encoder<'_>,
    x: &Buffer,
    out: &Buffer,
    rows: usize,
    cols: usize,
) -> Result<RawF16Act, GpuError> {
    let _src = F32Act::new(x.clone(), rows, cols)?;
    let zero_padded_rows = q4_tensor_padded_rows(rows);
    let dst = RawF16Act::new(out.clone(), rows, zero_padded_rows, cols)?;
    encode_f32_to_f16(encoder, x, out, rows, cols)?;
    Ok(dst)
}

/// Convert `[rows, cols]` FP32 activations into 64-row-padded BF16 (`zero_padded_rows = rows.div_ceil(64) * 64`),
/// validating source and destination capacities before GPU dispatch.
pub fn encode_f32_to_bf16_into(
    encoder: &Encoder<'_>,
    x: &Buffer,
    out: &Buffer,
    rows: usize,
    cols: usize,
) -> Result<RawBf16Act, GpuError> {
    let _src = F32Act::new(x.clone(), rows, cols)?;
    let zero_padded_rows = rows
        .div_ceil(64)
        .checked_mul(64)
        .ok_or_else(|| GpuError::Encode("encode_f32_to_bf16_into padded rows overflow".into()))?;
    let dst = RawBf16Act::new(out.clone(), rows, zero_padded_rows, cols)?;
    encode_f32_to_bf16(encoder, x, out, rows, cols)?;
    Ok(dst)
}

/// Convert `[rows, cols]` FP32 activations into MXU nibble-deinterleaved `(x_half, scales)`,
/// validating capacities and non-overlapping spans before GPU dispatch.
pub fn encode_f32_to_f16_g64_into(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<MxuF16G64Act, GpuError> {
    let _src = F32Act::new(x.clone(), rows, cols)?;
    let dst = MxuF16G64Act::new(x_half.clone(), scales.clone(), rows, cols)?;
    encode_f32_to_f16_g64(encoder, rows, cols, x, x_half, scales)?;
    Ok(dst)
}

/// Quantize `[rows, cols]` FP32 activations into W4A8 `(codes, scales)`,
/// validating 32-row DMA tile padding and non-overlapping spans before GPU dispatch.
pub fn encode_f32_to_i8_g64_into(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<W4A8Int8Act, GpuError> {
    let _src = F32Act::new(x.clone(), rows, cols)?;
    let dst = W4A8Int8Act::new(codes.clone(), scales.clone(), rows, cols)?;
    encode_f32_to_i8_g64(encoder, rows, cols, x, codes, scales)?;
    Ok(dst)
}

/// Convert `[rows, cols]` FP32 activations into skinny-padded `(out_half, row_sums)`,
/// validating capacities and non-overlapping spans before GPU dispatch.
pub fn encode_skinny_f32_to_f16_rowsums_into(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
) -> Result<SkinnyF16Act, GpuError> {
    let _src = F32Act::new(x.clone(), rows, cols)?;
    let dst = SkinnyF16Act::new(out_half.clone(), row_sums.clone(), rows, cols)?;
    encode_skinny_f32_to_f16_rowsums(encoder, rows, cols, x, out_half, row_sums)?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::quant_tensor::F32_TO_F16_G64_KERNEL;
    use crate::nn::{
        encode_linear_typed, q4_tensor_padded_rows, skinny_padded_rows, skinny_row_sums_bytes,
        w4a8_codes_bytes, w4a8_scales_bytes, w4a8_storage_rows, Device, HardwareTier, LinearParams,
        LinearScratch, LinearWeight, WeightFormat, BF16_TENSOR_KERNEL, F32_TO_BF16_KERNEL,
        F32_TO_F16_KERNEL, F32_TO_I8_G64_KERNEL, Q4_ROW_KERNEL, SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
    };

    fn open_test_device() -> Option<Device> {
        Device::open(&[Q4_ROW_KERNEL]).ok()
    }

    #[test]
    fn valid_construction_and_bounds_rejection_across_all_six_activation_types() {
        let Some(device) = open_test_device() else {
            return;
        };

        // 1. F32Act
        let f32_buf = device.buffer(4 * 64 * 4).unwrap();
        let f32_ok = F32Act::new(f32_buf.clone(), 4, 64).expect("valid F32Act");
        assert_eq!((f32_ok.rows(), f32_ok.cols()), (4, 64));
        let f32_sub = f32_ok.slice_rows(1, 2).expect("valid F32Act slice_rows");
        assert_eq!((f32_sub.rows(), f32_sub.cols()), (2, 64));
        assert!(f32_ok.slice_rows(3, 2).is_err());
        assert!(f32_ok.slice_rows(0, 0).is_err());
        assert!(F32Act::new(f32_buf.clone(), 0, 64).is_err());
        assert!(F32Act::new(f32_buf.clone(), 4, 0).is_err());
        assert!(F32Act::new(device.buffer(4 * 64 * 4 - 4).unwrap(), 4, 64).is_err());

        // 2. RawF16Act
        let f16_buf = device.buffer(64 * 64 * 2).unwrap();
        let f16_ok = RawF16Act::new(f16_buf.clone(), 7, 64, 64).expect("valid padded RawF16Act");
        assert_eq!(
            (f16_ok.rows(), f16_ok.zero_padded_rows(), f16_ok.cols()),
            (7, 64, 64)
        );
        assert!(RawF16Act::new(f16_buf.clone(), 0, 64, 64).is_err());
        assert!(RawF16Act::new(f16_buf.clone(), 7, 64, 0).is_err());
        assert!(RawF16Act::new(f16_buf.clone(), 16, 8, 64).is_err());
        assert!(RawF16Act::new(device.buffer(64 * 64 * 2 - 2).unwrap(), 7, 64, 64).is_err());

        // 3. RawBf16Act
        let bf16_buf = device.buffer(64 * 64 * 2).unwrap();
        let bf16_ok =
            RawBf16Act::new(bf16_buf.clone(), 19, 64, 64).expect("valid padded RawBf16Act");
        assert_eq!(
            (bf16_ok.rows(), bf16_ok.zero_padded_rows(), bf16_ok.cols()),
            (19, 64, 64)
        );
        assert!(bf16_ok.require_zero_padded_rows(64).is_ok());
        assert!(bf16_ok.require_zero_padded_rows(128).is_err());
        assert!(RawBf16Act::new(bf16_buf.clone(), 0, 64, 64).is_err());
        assert!(RawBf16Act::new(bf16_buf.clone(), 19, 18, 64).is_err());
        assert!(RawBf16Act::new(device.buffer(64 * 64 * 2 - 2).unwrap(), 19, 64, 64).is_err());

        // 4. SkinnyF16Act
        let sk_half = device.buffer(skinny_padded_rows(5) * 128 * 2).unwrap();
        let sk_sums = device.buffer(skinny_row_sums_bytes(128)).unwrap();
        let sk_ok = SkinnyF16Act::new(sk_half.clone(), sk_sums.clone(), 5, 128)
            .expect("valid SkinnyF16Act");
        assert_eq!(
            (sk_ok.rows(), sk_ok.padded_rows(), sk_ok.cols()),
            (5, 8, 128)
        );
        assert!(SkinnyF16Act::new(sk_half.clone(), sk_sums.clone(), 0, 128).is_err());
        assert!(SkinnyF16Act::new(sk_half.clone(), sk_sums.clone(), 17, 128).is_err());
        assert!(SkinnyF16Act::new(sk_half.clone(), sk_sums.clone(), 5, 96).is_err());
        assert!(SkinnyF16Act::new(
            device.buffer(skinny_padded_rows(5) * 128 * 2 - 2).unwrap(),
            sk_sums.clone(),
            5,
            128
        )
        .is_err());
        assert!(SkinnyF16Act::new(
            sk_half,
            device.buffer(skinny_row_sums_bytes(128) - 4).unwrap(),
            5,
            128
        )
        .is_err());

        // 5. MxuF16G64Act
        let mxu_half = device.buffer(16 * 128 * 2).unwrap();
        let mxu_scales = device.buffer(w4a8_scales_bytes(16, 128)).unwrap();
        let mxu_ok = MxuF16G64Act::new(mxu_half.clone(), mxu_scales.clone(), 16, 128)
            .expect("valid MxuF16G64Act");
        assert_eq!(
            (mxu_ok.rows(), mxu_ok.storage_rows(), mxu_ok.cols()),
            (16, w4a8_storage_rows(16), 128)
        );
        assert!(MxuF16G64Act::new(mxu_half.clone(), mxu_scales.clone(), 0, 128).is_err());
        assert!(MxuF16G64Act::new(mxu_half.clone(), mxu_scales.clone(), 16, 96).is_err());
        assert!(MxuF16G64Act::new(
            device.buffer(16 * 128 * 2 - 2).unwrap(),
            mxu_scales,
            16,
            128
        )
        .is_err());

        // 6. W4A8Int8Act
        let codes = device.buffer(w4a8_codes_bytes(19, 128)).unwrap();
        let scales = device.buffer(w4a8_scales_bytes(19, 128)).unwrap();
        let w4a8_ok =
            W4A8Int8Act::new(codes.clone(), scales.clone(), 19, 128).expect("valid W4A8Int8Act");
        assert_eq!(
            (w4a8_ok.rows(), w4a8_ok.storage_rows(), w4a8_ok.cols()),
            (19, w4a8_storage_rows(19), 128)
        );
        // Unpadded 19*128 codes buffer (< 32*128 DMA tile) must be rejected.
        assert!(
            W4A8Int8Act::new(device.buffer(19 * 128).unwrap(), scales.clone(), 19, 128).is_err()
        );
        assert!(W4A8Int8Act::new(codes.clone(), scales.clone(), 0, 128).is_err());
        assert!(W4A8Int8Act::new(codes, scales, 19, 96).is_err());
    }

    #[test]
    fn raw_f16_require_zero_padded_rows_and_slice_rows_enforce_tail_padding() {
        let Some(device) = open_test_device() else {
            return;
        };
        let cols = 64usize;
        let padded_buf = device.buffer(q4_tensor_padded_rows(35) * cols * 2).unwrap();
        let padded = RawF16Act::new(padded_buf.clone(), 35, 64, cols).expect("64-padded M=35");
        assert!(padded.require_zero_padded_rows(64).is_ok());
        assert!(padded.require_zero_padded_rows(128).is_err());

        // Unpadded M=35 inside a 64-row allocation still carries zero_padded_rows=35
        // (e.g. from an unpadded fused producer where rows 35..64 hold stale NaNs) and MUST fail 64!
        let unpadded = RawF16Act::unpadded(padded_buf, 35, cols).expect("unpadded M=35");
        assert_eq!(unpadded.zero_padded_rows(), 35);
        assert!(unpadded.require_zero_padded_rows(35).is_ok());
        assert!(
            unpadded.require_zero_padded_rows(64).is_err(),
            "unpadded M=35 must fail require_zero_padded_rows(64)"
        );

        // Slicing a tail range sets zero_padded_rows = row_count.
        let big_buf = device.buffer(256 * cols * 2).unwrap();
        let big = RawF16Act::new(big_buf, 140, 256, cols).unwrap();
        let head = big.slice_rows(0, 128).expect("head 128 rows");
        assert_eq!((head.rows(), head.zero_padded_rows()), (128, 128));
        assert!(head
            .require_zero_padded_rows(q4_tensor_padded_rows(128))
            .is_ok());
        let tail = big.slice_rows(128, 12).expect("tail 12 rows");
        assert_eq!((tail.rows(), tail.zero_padded_rows()), (12, 12));
        assert!(tail.require_zero_padded_rows(64).is_err());
    }

    #[test]
    fn multi_buffer_constructors_reject_overlapping_same_buffer_subviews() {
        let Some(device) = open_test_device() else {
            return;
        };
        let cols = 128usize;
        let rows = 16usize;
        let workspace = device.buffer(16384).unwrap();

        // 1. MxuF16G64Act: disjoint views succeed, 16-byte overlap rejected.
        let half_len = rows * cols * 2;
        let scales_len = w4a8_scales_bytes(rows, cols);
        let half_view = device.buffer_view(&workspace, 0, half_len).unwrap();
        let disjoint_scales = device
            .buffer_view(&workspace, half_len, scales_len)
            .unwrap();
        assert!(
            MxuF16G64Act::new(half_view.clone(), disjoint_scales, rows, cols).is_ok(),
            "disjoint same-buffer views must succeed"
        );
        let overlapping_scales = device
            .buffer_view(&workspace, half_len - 16, scales_len)
            .unwrap();
        assert!(
            MxuF16G64Act::new(half_view, overlapping_scales, rows, cols).is_err(),
            "16-byte overlapping MxuF16G64Act views must be rejected"
        );

        // 2. SkinnyF16Act: disjoint byte_slice succeeds, 16-byte overlap rejected.
        let sk_half_len = skinny_padded_rows(8) * cols * 2;
        let sk_sums_len = skinny_row_sums_bytes(cols);
        let sk_half = workspace.byte_slice(0, sk_half_len).unwrap();
        let sk_disjoint = workspace.byte_slice(sk_half_len, sk_sums_len).unwrap();
        assert!(SkinnyF16Act::new(sk_half.clone(), sk_disjoint, 8, cols).is_ok());
        let sk_overlap = workspace.byte_slice(sk_half_len - 16, sk_sums_len).unwrap();
        assert!(SkinnyF16Act::new(sk_half, sk_overlap, 8, cols).is_err());

        // 3. W4A8Int8Act: disjoint byte_slice succeeds, 16-byte overlap rejected.
        let c_len = w4a8_codes_bytes(rows, cols);
        let s_len = w4a8_scales_bytes(rows, cols);
        let c_view = workspace.byte_slice(0, c_len).unwrap();
        let s_disjoint = workspace.byte_slice(c_len, s_len).unwrap();
        assert!(W4A8Int8Act::new(c_view.clone(), s_disjoint, rows, cols).is_ok());
        let s_overlap = workspace.byte_slice(c_len - 16, s_len).unwrap();
        assert!(W4A8Int8Act::new(c_view, s_overlap, rows, cols).is_err());
    }

    #[test]
    fn minicpm5_skinny_row_sums_size_rejected_by_mxu_f16_g64_for_m16() {
        let Some(device) = open_test_device() else {
            return;
        };
        let k = 2304usize;
        let m = 16usize;
        let half = device.buffer(m * k * 2).unwrap();
        let valid_scales = device.buffer(w4a8_scales_bytes(m, k)).unwrap();
        assert!(MxuF16G64Act::new(half.clone(), valid_scales, m, k).is_ok());

        let undersized_row_sums = device.buffer(skinny_row_sums_bytes(k)).unwrap();
        assert!(
            undersized_row_sums.len() < w4a8_scales_bytes(m, k),
            "skinny_row_sums_bytes({k})={} must be smaller than w4a8_scales_bytes({m}, {k})={}",
            undersized_row_sums.len(),
            w4a8_scales_bytes(m, k),
        );
        assert!(
            MxuF16G64Act::new(half, undersized_row_sums, m, k).is_err(),
            "MxuF16G64Act::new must reject skinny_row_sums-sized scales buffer at M=16"
        );
    }

    #[test]
    fn typed_staging_helpers_validate_padding_before_gpu_dispatch() {
        let mut kernels = vec![SKINNY_F32_TO_F16_ROWSUMS_KERNEL];
        let probe_tier = Device::open(&[Q4_ROW_KERNEL])
            .ok()
            .map(|d| HardwareTier::from_device(&d));
        if probe_tier == Some(HardwareTier::TensorOps) {
            kernels.extend_from_slice(&[
                F32_TO_F16_KERNEL,
                F32_TO_BF16_KERNEL,
                F32_TO_F16_G64_KERNEL,
                F32_TO_I8_G64_KERNEL,
            ]);
        }
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if HardwareTier::from_device(&device) != HardwareTier::TensorOps {
            return;
        }

        let cols = 128usize;
        let rows = 7usize;
        let x_f32 = device.buffer(rows * cols * 4).unwrap();
        let enc = device.encode_plain().unwrap();

        // Destination allocated only to 32 rows (the live qwen4 next_multiple_of(32) bug) must fail!
        let under_f16 = device.buffer(32 * cols * 2).unwrap();
        assert!(encode_f32_to_f16_into(&enc, &x_f32, &under_f16, rows, cols).is_err());

        let ok_f16 = device
            .buffer(q4_tensor_padded_rows(rows) * cols * 2)
            .unwrap();
        let f16_act = encode_f32_to_f16_into(&enc, &x_f32, &ok_f16, rows, cols)
            .expect("64-row f16 staging succeeds");
        assert_eq!(f16_act.rows(), rows);
        assert_eq!(f16_act.zero_padded_rows(), 64);

        // BF16 requires rows.div_ceil(64) * 64.
        let under_bf16 = device.buffer(32 * cols * 2).unwrap();
        assert!(encode_f32_to_bf16_into(&enc, &x_f32, &under_bf16, rows, cols).is_err());
        let ok_bf16 = device.buffer(64 * cols * 2).unwrap();
        let bf16_act = encode_f32_to_bf16_into(&enc, &x_f32, &ok_bf16, rows, cols)
            .expect("64-row bf16 staging succeeds");
        assert_eq!(bf16_act.zero_padded_rows(), 64);

        // MXU f16_g64 and W4A8 i8_g64 staging.
        let mxu_h = device.buffer(rows * cols * 2).unwrap();
        let mxu_s = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
        let mxu_act = encode_f32_to_f16_g64_into(&enc, rows, cols, &x_f32, &mxu_h, &mxu_s)
            .expect("mxu f16_g64 staging succeeds");
        assert_eq!(mxu_act.storage_rows(), w4a8_storage_rows(rows));

        let i8_c = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
        let i8_s = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
        let i8_act = encode_f32_to_i8_g64_into(&enc, rows, cols, &x_f32, &i8_c, &i8_s)
            .expect("w4a8 i8_g64 staging succeeds");
        assert_eq!(i8_act.storage_rows(), w4a8_storage_rows(rows));

        let sk_h = device.buffer(skinny_padded_rows(rows) * cols * 2).unwrap();
        let sk_s = device.buffer(skinny_row_sums_bytes(cols)).unwrap();
        let sk_act = encode_skinny_f32_to_f16_rowsums_into(&enc, rows, cols, &x_f32, &sk_h, &sk_s)
            .expect("skinny f16 staging succeeds");
        assert_eq!(sk_act.padded_rows(), 8);

        enc.finish().unwrap();
    }

    #[test]
    fn bf16_weight_rejects_raw_f16_activation_at_m16_and_m65_and_linear_rejects_mxu_f16_g64() {
        let Some(probe) = open_test_device() else {
            return;
        };
        let tier = HardwareTier::from_device(&probe);
        let kernels = crate::nn::required_linear_kernels(
            &[WeightFormat::Bf16, WeightFormat::Q4G64],
            tier,
            false,
        );
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let out_features = 128usize;
        let in_features = 128usize;
        let w_bf16 = device.buffer(out_features * in_features * 2).unwrap();
        let q4_packed = device.buffer(out_features * (in_features / 8) * 4).unwrap();
        let q4_sb = device
            .buffer(out_features * (in_features / 64) * 2)
            .unwrap();
        let out = device.buffer(128 * out_features * 4).unwrap();
        let enc = device.encode_plain().unwrap();

        for &m in &[16usize, 65usize] {
            let f16_buf = device
                .buffer(q4_tensor_padded_rows(m) * in_features * 2)
                .unwrap();
            let f16_act =
                RawF16Act::new(f16_buf, m, q4_tensor_padded_rows(m), in_features).unwrap();
            let res = encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, out_features, in_features),
                LinearInput::RawF16(f16_act),
                LinearWeight::Bf16 { weight: &w_bf16 },
                &out,
                LinearScratch::default(),
            );
            assert!(
                res.is_err(),
                "LinearWeight::Bf16 at M={m} must reject RawF16Act instead of feeding half bytes into bf16_matmul_tensor"
            );

            // MxuF16G64Act (even/odd nibble-deinterleaved) must never feed contiguous LinearWeight.
            let mxu_half = device.buffer(m * in_features * 2).unwrap();
            let mxu_scales = device.buffer(w4a8_scales_bytes(m, in_features)).unwrap();
            let mxu_act = MxuF16G64Act::new(mxu_half, mxu_scales, m, in_features).unwrap();
            assert!(
                encode_linear_typed(
                    &enc,
                    LinearParams::f32_out(m, out_features, in_features),
                    LinearInput::MxuF16G64(mxu_act),
                    LinearWeight::Q4G64 {
                        packed: &q4_packed,
                        scales: &q4_sb,
                        biases: &q4_sb,
                    },
                    &out,
                    LinearScratch::default(),
                )
                .is_err(),
                "MxuF16G64Act must be rejected by contiguous LinearWeight::Q4G64"
            );

            // Meanwhile, properly 64-row-padded RawBf16Act succeeds on Apple10 Bf16Tensor.
            if tier == HardwareTier::TensorOps
                && device
                    .max_threads_per_threadgroup(BF16_TENSOR_KERNEL)
                    .is_some()
            {
                let padded_bf16_rows = m.div_ceil(64) * 64;
                let bf16_buf = device.buffer(padded_bf16_rows * in_features * 2).unwrap();
                let bf16_act = RawBf16Act::new(bf16_buf, m, padded_bf16_rows, in_features).unwrap();
                let ok_res = encode_linear_typed(
                    &enc,
                    LinearParams::f32_out(m, out_features, in_features),
                    LinearInput::RawBf16(bf16_act),
                    LinearWeight::Bf16 { weight: &w_bf16 },
                    &out,
                    LinearScratch::default(),
                );
                assert!(
                    ok_res.is_ok(),
                    "RawBf16Act at M={m} must succeed on Bf16Tensor"
                );
            }
        }
        enc.finish().unwrap();
    }

    #[test]
    fn sg_tensor_accepts_unpadded_m7_with_stale_nan_tail_while_cooperative_m35_rejects_unpadded() {
        let Some(probe) = open_test_device() else {
            return;
        };
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        let kernels = crate::nn::required_linear_kernels(
            &[WeightFormat::Q6G64, WeightFormat::Q8G64],
            tier,
            false,
        );
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let out_f = 256usize;
        let in_f = 1024usize;
        let groups = in_f / 64;

        // Fill a 64-row FP16 allocation entirely with 0x7E00 (f16::NAN), then write finite 1.0h
        // (0x3C00) ONLY into rows 0..7!
        let mut f16_words = vec![0x7E00u16; 64 * in_f];
        f16_words[..7 * in_f].fill(0x3C00u16);
        let f16_bytes: Vec<u8> = f16_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let poisoned_64 = device.buffer_from_bytes(&f16_bytes).unwrap();

        // Also test an exact 7-row slice (verifying artificial 16-row / 32-row host guards are gone).
        let exact_7_view = poisoned_64.byte_slice(0, 7 * in_f * 2).unwrap();
        let unpadded_m7_exact = RawF16Act::unpadded(exact_7_view, 7, in_f).unwrap();
        let unpadded_m7_in_64 = RawF16Act::unpadded(poisoned_64.clone(), 7, in_f).unwrap();

        let q8_packed = device
            .buffer_from_bytes(&vec![0x02u8; out_f * in_f])
            .unwrap();
        let q6_packed = device
            .buffer_from_bytes(&vec![0x01u8; out_f * (in_f / 4) * 3])
            .unwrap();
        let s_u16 = (0.015625f32.to_bits() >> 16) as u16;
        let b_u16 = 0u16;
        let scales = device
            .buffer_from_bytes(
                &std::iter::repeat_n(s_u16, out_f * groups)
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
        let biases = device
            .buffer_from_bytes(
                &std::iter::repeat_n(b_u16, out_f * groups)
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();

        // 1. M = 7 unpadded on Q8G64 and Q6G64 sg_tensor must succeed AND produce zero NaNs!
        for act in [unpadded_m7_exact, unpadded_m7_in_64] {
            for weight in [
                LinearWeight::Q8G64 {
                    packed: &q8_packed,
                    scales: &scales,
                    biases: &biases,
                },
                LinearWeight::Q6G64 {
                    packed: &q6_packed,
                    scales: &scales,
                    biases: &biases,
                },
            ] {
                let out = device.buffer(7 * out_f * 4).unwrap();
                let enc = device.encode_plain().unwrap();
                encode_linear_typed(
                    &enc,
                    LinearParams::f32_out(7, out_f, in_f),
                    LinearInput::RawF16(act.clone()),
                    weight,
                    &out,
                    LinearScratch::default(),
                )
                .expect("unpadded M=7 must succeed on sg_tensor without 16/32-row host guard");
                enc.finish().unwrap();
                let vals = out.read_f32().unwrap();
                assert!(
                    vals.iter().all(|v| v.is_finite()),
                    "sg_tensor read stale NaN tail rows!"
                );
            }
        }

        // 2. M = 35 unpadded into cooperative matmul_tensor_m64 MUST be rejected before GPU dispatch!
        let mut f16_m35 = vec![0x7E00u16; 64 * in_f];
        f16_m35[..35 * in_f].fill(0x3C00u16);
        let buf_m35 = device
            .buffer_from_bytes(
                &f16_m35
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
        let unpadded_m35 = RawF16Act::unpadded(buf_m35, 35, in_f).unwrap();
        let out_m35 = device.buffer(35 * out_f * 4).unwrap();
        let enc = device.encode_plain().unwrap();
        for weight in [
            LinearWeight::Q8G64 {
                packed: &q8_packed,
                scales: &scales,
                biases: &biases,
            },
            LinearWeight::Q6G64 {
                packed: &q6_packed,
                scales: &scales,
                biases: &biases,
            },
        ] {
            assert!(
                encode_linear_typed(
                    &enc,
                    LinearParams::f32_out(35, out_f, in_f),
                    LinearInput::RawF16(unpadded_m35.clone()),
                    weight,
                    &out_m35,
                    LinearScratch::default(),
                )
                .is_err(),
                "cooperative matmul_tensor_m64 at M=35 must reject unpadded RawF16Act"
            );
        }
        enc.finish().unwrap();
    }

    #[test]
    fn linear_scratch_builders_separate_skinny_row_sums_and_mxu_w4a8_scales() {
        let Some(device) = open_test_device() else {
            return;
        };
        let act_buf = device.buffer(1024).unwrap();
        let sums_buf = device.buffer(256).unwrap();
        let codes_buf = device.buffer(2048).unwrap();
        let scales_buf = device.buffer(512).unwrap();

        let scratch = LinearScratch::new()
            .with_activation(Some(&act_buf))
            .with_skinny_row_sums(Some(&sums_buf))
            .with_w4a8_codes(Some(&codes_buf))
            .with_mxu_or_w4a8_scales(Some(&scales_buf));

        assert_eq!(scratch.skinny_row_sums().unwrap().len(), 256);
        assert_eq!(scratch.mxu_or_w4a8_scales().unwrap().len(), 512);
    }

    #[test]
    fn explicit_storage_rows_slice_rows_and_typed_moe_and_gated_hc_guards() {
        let Some(device) = open_test_device() else {
            return;
        };

        // RawBf16Act slice_rows bounds + LinearInput From conversions.
        let bf16_buf = device.buffer(64 * 64 * 2).unwrap();
        let bf16_act = RawBf16Act::new(bf16_buf, 20, 64, 64).unwrap();
        let bf16_sub = bf16_act.slice_rows(4, 8).expect("valid RawBf16Act slice");
        assert_eq!(
            (
                bf16_sub.rows(),
                bf16_sub.zero_padded_rows(),
                bf16_sub.cols()
            ),
            (8, 8, 64)
        );
        assert!(bf16_act.slice_rows(15, 8).is_err());
        assert!(bf16_act.slice_rows(0, 0).is_err());

        // SkinnyF16Act / MxuF16G64Act / W4A8Int8Act mismatched padded_rows / storage_rows rejected.
        let sk_h = device.buffer(16 * 128 * 2).unwrap();
        let sk_s = device.buffer(skinny_row_sums_bytes(128)).unwrap();
        assert!(SkinnyF16Act::with_padded_rows(sk_h.clone(), sk_s.clone(), 5, 16, 128).is_err());
        let sk_act = SkinnyF16Act::with_padded_rows(sk_h, sk_s, 10, 16, 128).unwrap();

        let mxu_h = device.buffer(19 * 128 * 2).unwrap();
        let mxu_s = device.buffer(w4a8_scales_bytes(19, 128)).unwrap();
        assert!(
            MxuF16G64Act::with_storage_rows(mxu_h.clone(), mxu_s.clone(), 19, 16, 128).is_err()
        );
        let mxu_act = MxuF16G64Act::with_storage_rows(mxu_h, mxu_s, 19, 32, 128).unwrap();

        let w_c = device.buffer(w4a8_codes_bytes(19, 128)).unwrap();
        let w_s = device.buffer(w4a8_scales_bytes(19, 128)).unwrap();
        assert!(W4A8Int8Act::with_storage_rows(w_c.clone(), w_s.clone(), 19, 16, 128).is_err());
        let w_act = W4A8Int8Act::with_storage_rows(w_c, w_s, 19, 32, 128).unwrap();

        let inputs: [LinearInput; 6] = [
            F32Act::new(device.buffer(3 * 64 * 4).unwrap(), 3, 64)
                .unwrap()
                .into(),
            RawF16Act::unpadded(device.buffer(5 * 64 * 2).unwrap(), 5, 64)
                .unwrap()
                .into(),
            bf16_sub.into(),
            sk_act.into(),
            mxu_act.into(),
            w_act.into(),
        ];
        assert_eq!(inputs[0].rows(), 3);
        assert_eq!(inputs[1].rows(), 5);
        assert_eq!(inputs[2].rows(), 8);
        assert_eq!(inputs[3].rows(), 10);
        assert_eq!(inputs[4].rows(), 19);
        assert_eq!(inputs[5].rows(), 19);

        // Shape mismatch between LinearInput and LinearParams rejected before GPU dispatch.
        let enc = device.encode_plain().unwrap();
        let dummy = device.buffer(4096).unwrap();
        let mismatched = F32Act::new(dummy.clone(), 3, 64).unwrap();
        assert!(encode_linear_typed(
            &enc,
            LinearParams::f32_out(4, 64, 64),
            mismatched.into(),
            LinearWeight::Q4G64 {
                packed: &dummy,
                scales: &dummy,
                biases: &dummy,
            },
            &dummy,
            LinearScratch::default(),
        )
        .is_err());

        // gated_hc typed producer rejects overlapping same-buffer (half, scales) before GPU dispatch.
        let shared = device.buffer(8192).unwrap();
        let h_sub = shared.byte_slice(0, 4 * 128 * 2).unwrap();
        let s_overlap = shared
            .byte_slice(4 * 128 * 2 - 16, w4a8_scales_bytes(4, 128))
            .unwrap();
        let shape = crate::nn::HcGatedMixShape::new(4, 4, 128).unwrap();
        assert!(crate::nn::encode_hc_gated_mix_to_f16_g64_into(
            &enc, shape, &shared, &shared, &shared, &h_sub, &s_overlap
        )
        .is_err());
        enc.finish().unwrap();
    }

    #[test]
    fn encode_linear_typed_pre_staged_views_match_f32_dispatch_bit_for_bit() {
        let Some(probe) = open_test_device() else {
            return;
        };
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        let kernels = crate::nn::required_linear_kernels(
            &[WeightFormat::Q4G64, WeightFormat::Bf16],
            tier,
            true,
        );
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let out_f = 128usize;
        let in_f = 512usize;
        let max_m = 65usize;

        let x_vals: Vec<f32> = (0..max_m * in_f)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.03125)
            .collect();
        let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_buf = device.buffer_from_bytes(&x_bytes).unwrap();

        let q4_packed = device
            .buffer_from_bytes(
                &(0..out_f * (in_f / 2))
                    .map(|i| ((i * 29 + 3) & 0xFF) as u8)
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
        let s_u16 = (0.03125f32.to_bits() >> 16) as u16;
        let b_u16 = ((-0.125f32).to_bits() >> 16) as u16;
        let q4_scales = device
            .buffer_from_bytes(
                &std::iter::repeat_n(s_u16, out_f * (in_f / 64))
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
        let q4_biases = device
            .buffer_from_bytes(
                &std::iter::repeat_n(b_u16, out_f * (in_f / 64))
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();

        let act_scratch = device
            .buffer(q4_tensor_padded_rows(max_m) * in_f * 2)
            .unwrap();
        let sums_scratch = device.buffer(skinny_row_sums_bytes(in_f)).unwrap();
        let codes_scratch = device.buffer(w4a8_codes_bytes(max_m, in_f)).unwrap();
        let scales_scratch = device.buffer(w4a8_scales_bytes(max_m, in_f)).unwrap();
        let scratch = LinearScratch::new()
            .with_activation(Some(&act_scratch))
            .with_skinny_row_sums(Some(&sums_scratch))
            .with_w4a8_codes(Some(&codes_scratch))
            .with_mxu_or_w4a8_scales(Some(&scales_scratch));

        let q4_w = LinearWeight::Q4G64 {
            packed: &q4_packed,
            scales: &q4_scales,
            biases: &q4_biases,
        };

        // 1. SkinnyF16Act (M = 5)
        {
            let m = 5usize;
            let ref_out = device.buffer(m * out_f * 4).unwrap();
            let got_out = device.buffer(m * out_f * 4).unwrap();
            let sk_h = device.buffer(skinny_padded_rows(m) * in_f * 2).unwrap();
            let sk_s = device.buffer(skinny_row_sums_bytes(in_f)).unwrap();
            let enc = device.encode_plain().unwrap();
            crate::nn::encode_linear(
                &enc,
                LinearParams::f32_out(m, out_f, in_f),
                &x_buf,
                q4_w,
                &ref_out,
                scratch,
            )
            .unwrap();
            let sk_act =
                encode_skinny_f32_to_f16_rowsums_into(&enc, m, in_f, &x_buf, &sk_h, &sk_s).unwrap();
            encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, out_f, in_f),
                sk_act.into(),
                q4_w,
                &got_out,
                LinearScratch::default(),
            )
            .unwrap();
            enc.finish().unwrap();
            assert_eq!(ref_out.read_bytes(), got_out.read_bytes());
        }

        // 2. RawF16Act (M = 19) and W4A8Int8Act (M = 35)
        {
            let m_f16 = 19usize;
            let ref_f16 = device.buffer(m_f16 * out_f * 4).unwrap();
            let got_f16 = device.buffer(m_f16 * out_f * 4).unwrap();
            let h_buf = device
                .buffer(q4_tensor_padded_rows(m_f16) * in_f * 2)
                .unwrap();

            let m_i8 = 35usize;
            let ref_i8 = device.buffer(m_i8 * out_f * 4).unwrap();
            let got_i8 = device.buffer(m_i8 * out_f * 4).unwrap();
            let c_buf = device.buffer(w4a8_codes_bytes(m_i8, in_f)).unwrap();
            let s_buf = device.buffer(w4a8_scales_bytes(m_i8, in_f)).unwrap();

            let enc = device.encode_plain().unwrap();
            crate::nn::encode_linear(
                &enc,
                LinearParams::f32_out(m_f16, out_f, in_f),
                &x_buf,
                q4_w,
                &ref_f16,
                scratch,
            )
            .unwrap();
            let f16_act = encode_f32_to_f16_into(&enc, &x_buf, &h_buf, m_f16, in_f).unwrap();
            encode_linear_typed(
                &enc,
                LinearParams::f32_out(m_f16, out_f, in_f),
                f16_act.into(),
                q4_w,
                &got_f16,
                LinearScratch::default(),
            )
            .unwrap();

            crate::nn::encode_linear(
                &enc,
                LinearParams::with_w4a8(m_i8, out_f, in_f, true),
                &x_buf,
                q4_w,
                &ref_i8,
                scratch,
            )
            .unwrap();
            let i8_act =
                encode_f32_to_i8_g64_into(&enc, m_i8, in_f, &x_buf, &c_buf, &s_buf).unwrap();
            encode_linear_typed(
                &enc,
                LinearParams::with_w4a8(m_i8, out_f, in_f, true),
                i8_act.into(),
                q4_w,
                &got_i8,
                LinearScratch::default(),
            )
            .unwrap();
            enc.finish().unwrap();

            assert_eq!(ref_f16.read_bytes(), got_f16.read_bytes());
            assert_eq!(ref_i8.read_bytes(), got_i8.read_bytes());
        }
    }
}
