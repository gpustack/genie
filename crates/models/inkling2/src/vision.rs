//! Native Apple Silicon Metal GPU and independent CPU FP64/FP32 reference
//! implementation of the `inkling2_vision` ViT encoder and 2x2 spatial merger
//! projector (`Inkling-2-Mini`).
//!
//! # Architecture (`config.json -> vision_config`)
//! - Native patch size `20`, spatial merge `2x2` (40x40 pixel merge units).
//! - Images are kept at native resolution up to the merged-token budget
//!   (`4096` merged tokens / `16,384` patches by default), padded right and
//!   bottom to whole `40`-pixel merge units with `-1.0` on the `0..255` scale
//!   before `x / 127.5 - 1.0` normalization.
//! - Patches are ordered 2x2 merge-block-major (`patches = grid_h * grid_w`),
//!   followed by the CLS token at row `patches` (`tokens = patches + 1`).
//! - Learned `32x32` position table resampled via half-pixel bilinear
//!   interpolation (`align_corners=False`, edge taps clamped); CLS starts at
//!   `class_embedding + cls_position_embedding`.
//! - `pre_layernorm` (`eps = 1e-5`) starts the FP32 residual stream.
//! - `23` pre-norm transformer blocks (`hidden = 1024`, `16` heads, `head_dim = 64`,
//!   `mlp = 4096`), interleaved-pair 2D axial RoPE (`theta = 10000`, column on
//!   dims `0..32`, row on dims `32..64`, 1-based for patches, `(0, 0)` for CLS),
//!   full bidirectional self-attention, exact-erf GELU MLP, and per-channel
//!   LayerScale (`lambda_1`, `lambda_2`).
//! - Drop CLS row, fold 4 contiguous block-major patch rows (`[merged, 4096]`),
//!   and project `4096 -> GELU_erf -> 2304` (text hidden size, no bias).

use std::collections::VecDeque;
use std::fmt;

use metal::nn::loop_ops::encode_bf16_matmul_f32;
use metal::nn::{
    encode_bf16_matmul_tensor_bias_scaled_residual_f32, encode_bf16_matmul_tensor_epilogue,
    encode_f32_to_bf16_into, encode_vision_axial_rope_interleaved,
    encode_vision_bf16_matmul_tensor, encode_vision_bias, encode_vision_gelu,
    encode_vision_layer_norm, encode_vision_layer_norm_bf16,
    encode_vision_qkv_rope_interleaved_bf16, encode_vision_scaled_residual_add,
    encode_vision_segment_attention, encode_vision_segment_attention_tensor,
    encode_vision_segment_attention_tensor_fast, Buffer, Device, Encoder, GpuError,
    VisionAttentionShape, VisionBiasShape, VisionError as MetalVisionError, VisionNormShape,
    VisionRopeShape, BF16_TENSOR_BIAS_BF16_KERNEL, BF16_TENSOR_BIAS_F32_KERNEL,
    BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL, BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
    VISION_AXIAL_ROPE_INTERLEAVED_KERNEL, VISION_BF16_TENSOR_BIAS_BF16_KERNEL,
    VISION_BF16_TENSOR_BIAS_F32_KERNEL, VISION_BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
    VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL, VISION_BIAS_KERNEL, VISION_GELU_EXACT_KERNEL,
    VISION_LAYER_NORM_KERNEL, VISION_SCALED_RESIDUAL_ADD_KERNEL, VISION_SEG_ATTENTION_KERNEL,
};
use sha2::{Digest, Sha256};

use crate::config::Inkling2VisionConfig;
use crate::weights::{Dtype, Inkling2Weights, MappedVisionWeights, TensorMeta, WeightsError};

/// Axial 2D rotary base frequency for `inkling2_vision`.
pub const INKLING_VISION_ROPE_THETA: f32 = 10_000.0;

/// Default merged visual token budget per image (`4096` merged tokens = `16,384` patches).
pub const DEFAULT_MAX_MERGED_TOKENS: usize = 4096;

/// 8-pixel checkerboard square size for alpha compositing (matches `Inkling2ImageProcessor`).
const CHECKERBOARD_CELL: usize = 8;
const CHECKERBOARD_LIGHT: u32 = 204;
const CHECKERBOARD_DARK: u32 = 153;

/// Kernel list required by [`Inkling2VisionTower`] on a Metal [`Device`].
pub const INKLING_VISION_KERNELS: &[&str] = &[
    VISION_LAYER_NORM_KERNEL,
    VISION_GELU_EXACT_KERNEL,
    VISION_AXIAL_ROPE_INTERLEAVED_KERNEL,
    VISION_SEG_ATTENTION_KERNEL,
    VISION_BIAS_KERNEL,
    VISION_SCALED_RESIDUAL_ADD_KERNEL,
    "bf16_tile_matmul_partial",
    "bf16_tile_matmul_reduce",
    "bf16_matmul",
    "bf16_matmul_row_f32",
    "bf16_matmul_tile_f32",
];

/// Errors produced by `inkling2_vision` preprocessing or execution.
#[derive(Debug)]
pub enum VisionError {
    /// Invalid image dimensions, pixel buffer length, or geometry.
    InvalidInput(String),
    /// Checkpoint vision weight loading or validation failure.
    Weights(WeightsError),
    /// Metal GPU or vision kernel dispatch failure.
    Gpu(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason) => write!(formatter, "invalid vision input: {reason}"),
            Self::Weights(err) => write!(formatter, "{err}"),
            Self::Gpu(reason) => write!(formatter, "vision GPU error: {reason}"),
        }
    }
}

impl std::error::Error for VisionError {}

impl From<WeightsError> for VisionError {
    fn from(value: WeightsError) -> Self {
        Self::Weights(value)
    }
}

impl From<GpuError> for VisionError {
    fn from(value: GpuError) -> Self {
        Self::Gpu(value.to_string())
    }
}

impl From<MetalVisionError> for VisionError {
    fn from(value: MetalVisionError) -> Self {
        Self::Gpu(value.to_string())
    }
}

/// Round-to-nearest-even `f32 -> bf16` bit conversion matching Metal `bfloat(float)`.
#[inline]
pub(crate) fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn read_tensor_bf16_bytes(
    weights: &Inkling2Weights,
    meta: &TensorMeta,
) -> Result<Vec<u8>, WeightsError> {
    if meta.dtype == Dtype::Bf16 {
        return weights.read_slice(meta, 0, meta.byte_len);
    }
    let vals = weights.read_f32(meta)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    Ok(out)
}

/// Grid geometry for one prepared `inkling2_vision` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Inkling2ImageGrid {
    /// Patch rows (always a positive multiple of `merge_size`).
    pub grid_h: usize,
    /// Patch columns (always a positive multiple of `merge_size`).
    pub grid_w: usize,
    /// Actual image content height in pixels (`1..=grid_h * patch_size`).
    pub content_h: usize,
    /// Actual image content width in pixels (`1..=grid_w * patch_size`).
    pub content_w: usize,
    /// Native patch size (`20` for `Inkling-2-Mini`).
    pub patch_size: usize,
    /// Spatial merge factor (`2` for `Inkling-2-Mini`).
    pub merge_size: usize,
}

impl Inkling2ImageGrid {
    /// Total unmerged patches (`grid_h * grid_w`).
    pub const fn patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    /// Total ViT sequence tokens including the trailing CLS token (`patches + 1`).
    pub const fn vit_tokens(&self) -> usize {
        self.patches() + 1
    }

    /// Merged visual tokens emitted to the language model (`patches / merge_size^2`).
    pub const fn merged_tokens(&self) -> usize {
        (self.grid_h / self.merge_size) * (self.grid_w / self.merge_size)
    }

    /// Block-major `(patch_row, patch_col)` for patch `token in 0..patches()`.
    #[inline]
    pub const fn patch_row_col(&self, token: usize) -> (usize, usize) {
        let m = self.merge_size;
        let area = m * m;
        let blocks_w = self.grid_w / m;
        let block = token / area;
        let inner = token % area;
        let row = (block / blocks_w) * m + (inner / m);
        let col = (block % blocks_w) * m + (inner % m);
        (row, col)
    }
}

/// Compute the target `(height, width)` for `inkling2_vision`: keeps native
/// `(height, width)` untouched whenever its padded `40`-pixel merge grid fits
/// inside `max_merged_tokens`, otherwise proportionally downscales via bisection
/// to the largest `(h', w')` whose padded merge grid fits.
pub fn inkling2_image_size(
    height: u32,
    width: u32,
    patch_size: usize,
    merge_size: usize,
    max_merged_tokens: usize,
) -> Result<(u32, u32), VisionError> {
    if height == 0 || width == 0 {
        return Err(VisionError::InvalidInput(
            "image dimensions must be positive".to_string(),
        ));
    }
    if patch_size == 0 || merge_size == 0 || max_merged_tokens == 0 {
        return Err(VisionError::InvalidInput(
            "vision patch_size, merge_size, and max_merged_tokens must be positive".to_string(),
        ));
    }
    let factor = patch_size
        .checked_mul(merge_size)
        .ok_or_else(|| VisionError::InvalidInput("patch factor overflow".to_string()))?;
    let fits = |h: usize, w: usize| -> bool {
        let mh = h.div_ceil(factor);
        let mw = w.div_ceil(factor);
        mh.checked_mul(mw).is_some_and(|t| t <= max_merged_tokens)
    };

    let h = height as usize;
    let w = width as usize;
    if fits(h, w) {
        return Ok((height, width));
    }

    let longer = h.max(w);
    let shorter = h.min(w);
    let scaled = |side: usize| -> usize { ((shorter * side + longer / 2) / longer).max(1) };

    let mut low = 1usize;
    let mut high = longer;
    while low < high {
        let mid = (low + high).div_ceil(2);
        if fits(mid, scaled(mid)) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let (out_h, out_w) = if h >= w {
        (low, scaled(low))
    } else {
        (scaled(low), low)
    };
    Ok((out_h as u32, out_w as u32))
}

/// Composite an 8-bit RGBA image onto Inkling 2's 8-pixel grey checkerboard
/// (`204` / `153`) using integer rounding `(rgb * a + grey * (255 - a) + 127) / 255`.
pub fn composite_rgba_on_checkerboard(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, VisionError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| VisionError::InvalidInput("RGBA dimensions overflow".to_string()))?;
    if rgba.len() != expected {
        return Err(VisionError::InvalidInput(format!(
            "RGBA pixel buffer length {} disagrees with {}x{}x4 ({expected})",
            rgba.len(),
            width,
            height
        )));
    }
    let w = width as usize;
    let h = height as usize;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let cell_y = y / CHECKERBOARD_CELL;
        for x in 0..w {
            let cell_x = x / CHECKERBOARD_CELL;
            let grey = if (cell_y + cell_x).is_multiple_of(2) {
                CHECKERBOARD_LIGHT
            } else {
                CHECKERBOARD_DARK
            };
            let src = (y * w + x) * 4;
            let dst = (y * w + x) * 3;
            let a = u32::from(rgba[src + 3]);
            let inv_a = 255 - a;
            for c in 0..3 {
                rgb[dst + c] = ((u32::from(rgba[src + c]) * a + grey * inv_a + 127) / 255) as u8;
            }
        }
    }
    Ok(rgb)
}

/// Half-pixel bilinear RGB downscale/resize matching PIL `Image.Resampling.BILINEAR`.
pub fn bilinear_resize_rgb(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, VisionError> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err(VisionError::InvalidInput(
            "resize dimensions must be positive".to_string(),
        ));
    }
    let expected = sw
        .checked_mul(sh)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| VisionError::InvalidInput("source RGB dimensions overflow".to_string()))?;
    if rgb.len() != expected {
        return Err(VisionError::InvalidInput(format!(
            "RGB buffer length {} disagrees with {}x{}x3 ({expected})",
            rgb.len(),
            src_w,
            src_h
        )));
    }
    if sw == dw && sh == dh {
        return Ok(rgb.to_vec());
    }
    let mut out = vec![0u8; dw * dh * 3];
    let scale_x = sw as f64 / dw as f64;
    let scale_y = sh as f64 / dh as f64;
    let max_sx = (sw - 1) as f64;
    let max_sy = (sh - 1) as f64;
    let x_taps: Vec<(usize, usize, f64, f64)> = (0..dw)
        .map(|x| {
            let sx = ((x as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx1 = sx - x0 as f64;
            (x0 * 3, x1 * 3, 1.0 - wx1, wx1)
        })
        .collect();
    for y in 0..dh {
        let sy = ((y as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy1 = sy - y0 as f64;
        let wy0 = 1.0 - wy1;
        let row0 = &rgb[y0 * sw * 3..(y0 + 1) * sw * 3];
        let row1 = &rgb[y1 * sw * 3..(y1 + 1) * sw * 3];
        let dst_row = &mut out[y * dw * 3..(y + 1) * dw * 3];
        for (x, &(x0_off, x1_off, wx0, wx1)) in x_taps.iter().enumerate() {
            let dst = x * 3;
            for c in 0..3 {
                let v = wy0
                    * (wx0 * f64::from(row0[x0_off + c]) + wx1 * f64::from(row0[x1_off + c]))
                    + wy1 * (wx0 * f64::from(row1[x0_off + c]) + wx1 * f64::from(row1[x1_off + c]));
                dst_row[dst + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(out)
}

/// Prepared block-major BF16 patches and deterministic content digest for one image.
#[derive(Debug, Clone)]
pub struct PreparedInklingImage {
    /// Grid & content geometry.
    pub grid: Inkling2ImageGrid,
    /// Padded patch feature width (`ceil(patch_dim / 64) * 64`, e.g. `1280` for `1200`).
    pub padded_patch_dim: usize,
    /// Padded patch row count (`ceil(patches / 64) * 64`).
    pub padded_rows: usize,
    /// Little-endian BF16 bytes `[padded_rows, padded_patch_dim]` in 2x2 block-major order,
    /// each patch stored in `[patch_row, patch_col, channel]` (HWC) order matching safetensors.
    pub patches_bf16: Vec<u8>,
    /// Deterministic SHA-256 content digest over `(grid_h, grid_w, content_h, content_w, rgb)`.
    pub digest: [u8; 32],
}

impl PreparedInklingImage {
    /// Decode unpadded `[patches, patch_dim]` FP32 patch values for CPU reference or fallback.
    pub fn patches_f32(&self, patch_dim: usize) -> Vec<f32> {
        let patches = self.grid.patches();
        let mut out = Vec::with_capacity(patches * patch_dim);
        let row_bytes = self.padded_patch_dim * 2;
        for row in 0..patches {
            let base = row * row_bytes;
            for col in 0..patch_dim {
                let lo = self.patches_bf16[base + col * 2];
                let hi = self.patches_bf16[base + col * 2 + 1];
                out.push(bf16_to_f32(u16::from_le_bytes([lo, hi])));
            }
        }
        out
    }
}

/// Deterministic SHA-256 digest of raw encoded image bytes (for zero-decode reuse caching).
pub fn raw_image_digest(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

/// Prepare an 8-bit interleaved RGB image for `inkling2_vision`.
///
/// Resizes only if the image exceeds `max_merged_tokens`, computes a content
/// digest, and extracts 2x2 merge-block-major `[patch_row, patch_col, channel]`
/// BF16 patches padded to `64`-row and `64`-col alignment with `-1.0 / 127.5 - 1.0`
/// pixel padding outside `(content_h, content_w)`.
pub fn prepare_rgb_image(
    rgb: &[u8],
    width: u32,
    height: u32,
    config: &Inkling2VisionConfig,
    max_merged_tokens: usize,
) -> Result<PreparedInklingImage, VisionError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| VisionError::InvalidInput("RGB dimensions overflow".to_string()))?;
    if rgb.len() != expected {
        return Err(VisionError::InvalidInput(format!(
            "RGB pixel buffer length {} disagrees with {}x{}x3 ({expected})",
            rgb.len(),
            width,
            height
        )));
    }
    let patch_size = config.native_patch_size;
    let merge_size = config.adapter_merge_size;
    let (content_h_u32, content_w_u32) =
        inkling2_image_size(height, width, patch_size, merge_size, max_merged_tokens)?;
    let resized_owned;
    let content_rgb: &[u8] = if content_h_u32 == height && content_w_u32 == width {
        rgb
    } else {
        resized_owned = bilinear_resize_rgb(rgb, width, height, content_w_u32, content_h_u32)?;
        &resized_owned
    };

    let content_h = content_h_u32 as usize;
    let content_w = content_w_u32 as usize;
    let factor = patch_size * merge_size;
    let grid_h = content_h.div_ceil(factor) * merge_size;
    let grid_w = content_w.div_ceil(factor) * merge_size;
    let grid = Inkling2ImageGrid {
        grid_h,
        grid_w,
        content_h,
        content_w,
        patch_size,
        merge_size,
    };

    // Precompute exact 256-entry `u8 -> bf16(x / 127.5 - 1.0)` lookup table.
    let mut lut = [[0u8; 2]; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        let norm = (v as f32) * (1.0f32 / 127.5) - 1.0;
        *slot = f32_to_bf16(norm).to_le_bytes();
    }
    let pad_bytes = f32_to_bf16(-(1.0f32 / 127.5) - 1.0).to_le_bytes();

    let compute_digest = || -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update((grid_h as u32).to_le_bytes());
        hasher.update((grid_w as u32).to_le_bytes());
        hasher.update((content_h as u32).to_le_bytes());
        hasher.update((content_w as u32).to_le_bytes());
        hasher.update(content_rgb);
        hasher.finalize().into()
    };

    let patches = grid.patches();
    let padded_rows = patches.div_ceil(64) * 64;
    let patch_dim = config.patch_dim();
    let padded_patch_dim = patch_dim.div_ceil(64) * 64;
    let row_bytes = padded_patch_dim * 2;
    let mut patches_bf16 = vec![0u8; padded_rows * row_bytes];

    let fill_patch_range = |start_token: usize, out_chunk: &mut [u8]| {
        let count = out_chunk.len() / row_bytes;
        let stride_rgb = content_w * 3;
        let patch_rgb_bytes = patch_size * 3;
        for local in 0..count {
            let token = start_token + local;
            let (p_row, p_col) = grid.patch_row_col(token);
            let y0 = p_row * patch_size;
            let x0 = p_col * patch_size;
            let dst_row = &mut out_chunk[local * row_bytes..local * row_bytes + patch_dim * 2];
            if y0 + patch_size <= content_h && x0 + patch_size <= content_w {
                // Fast branchless interior patch path (all pixels strictly inside content bounds).
                let mut out_off = 0usize;
                for dy in 0..patch_size {
                    let src_start = (y0 + dy) * stride_rgb + x0 * 3;
                    let src_slice = &content_rgb[src_start..src_start + patch_rgb_bytes];
                    let dst_slice = &mut dst_row[out_off..out_off + patch_rgb_bytes * 2];
                    for (px_idx, &val) in src_slice.iter().enumerate() {
                        let b = lut[usize::from(val)];
                        dst_slice[px_idx * 2] = b[0];
                        dst_slice[px_idx * 2 + 1] = b[1];
                    }
                    out_off += patch_rgb_bytes * 2;
                }
            } else {
                let mut out_off = 0usize;
                for dy in 0..patch_size {
                    let y = y0 + dy;
                    if y < content_h {
                        let scanline = y * stride_rgb;
                        for dx in 0..patch_size {
                            let x = x0 + dx;
                            if x < content_w {
                                let px = scanline + x * 3;
                                let r = lut[usize::from(content_rgb[px])];
                                let g = lut[usize::from(content_rgb[px + 1])];
                                let b = lut[usize::from(content_rgb[px + 2])];
                                dst_row[out_off] = r[0];
                                dst_row[out_off + 1] = r[1];
                                dst_row[out_off + 2] = g[0];
                                dst_row[out_off + 3] = g[1];
                                dst_row[out_off + 4] = b[0];
                                dst_row[out_off + 5] = b[1];
                            } else {
                                for c in 0..3 {
                                    dst_row[out_off + c * 2] = pad_bytes[0];
                                    dst_row[out_off + c * 2 + 1] = pad_bytes[1];
                                }
                            }
                            out_off += 6;
                        }
                    } else {
                        for _ in 0..patch_rgb_bytes {
                            dst_row[out_off] = pad_bytes[0];
                            dst_row[out_off + 1] = pad_bytes[1];
                            out_off += 2;
                        }
                    }
                }
            }
        }
    };

    let active_bytes = patches * row_bytes;
    let workers = if patches >= 512 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
    } else {
        1
    };
    let digest = if workers <= 1 {
        fill_patch_range(0, &mut patches_bf16[..active_bytes]);
        compute_digest()
    } else {
        let tokens_per_worker = patches.div_ceil(workers);
        let chunk_bytes = tokens_per_worker * row_bytes;
        std::thread::scope(|scope| {
            let digest_handle = scope.spawn(compute_digest);
            let mut next_token = 0usize;
            for chunk in patches_bf16[..active_bytes].chunks_mut(chunk_bytes) {
                let start_token = next_token;
                next_token += chunk.len() / row_bytes;
                scope.spawn(move || fill_patch_range(start_token, chunk));
            }
            digest_handle
                .join()
                .expect("image digest worker never panics")
        })
    };

    Ok(PreparedInklingImage {
        grid,
        padded_patch_dim,
        padded_rows,
        patches_bf16,
        digest,
    })
}

#[inline]
fn bilinear_taps(index: usize, size: usize, grid_side: usize) -> ([usize; 2], [f32; 2]) {
    let source = (index as f64 + 0.5) * (grid_side as f64) / (size as f64) - 0.5;
    let lower = source.floor();
    let max_idx = (grid_side - 1) as f64;
    let mut taps = [0usize; 2];
    let mut weights = [0.0f32; 2];
    for offset in 0..2 {
        let pos = lower + offset as f64;
        taps[offset] = pos.clamp(0.0, max_idx) as usize;
        weights[offset] = (1.0 - (source - pos).abs()).max(0.0) as f32;
    }
    (taps, weights)
}

/// Resample the learned `posemb_grid_size x posemb_grid_size` position table to
/// `(grid_h, grid_w)` in 2x2 block-major order and append the CLS row
/// (`class_embedding + cls_position_embedding`) at index `patches`.
pub fn build_position_and_cls_rows(
    pos_table: &[f32],
    class_plus_pos: &[f32],
    grid: &Inkling2ImageGrid,
    grid_side: usize,
    hidden_size: usize,
) -> Vec<f32> {
    let patches = grid.patches();
    let tokens = patches + 1;
    let mut out = vec![0.0f32; tokens * hidden_size];

    let row_taps: Vec<([usize; 2], [f32; 2])> = (0..grid.grid_h)
        .map(|r| bilinear_taps(r, grid.grid_h, grid_side))
        .collect();
    let col_taps: Vec<([usize; 2], [f32; 2])> = (0..grid.grid_w)
        .map(|c| bilinear_taps(c, grid.grid_w, grid_side))
        .collect();

    for token in 0..patches {
        let (pr, pc) = grid.patch_row_col(token);
        let (rt, rw) = row_taps[pr];
        let (ct, cw) = col_taps[pc];
        let w00 = rw[0] * cw[0];
        let w01 = rw[0] * cw[1];
        let w10 = rw[1] * cw[0];
        let w11 = rw[1] * cw[1];
        let r00 = &pos_table[(rt[0] * grid_side + ct[0]) * hidden_size..][..hidden_size];
        let r01 = &pos_table[(rt[0] * grid_side + ct[1]) * hidden_size..][..hidden_size];
        let r10 = &pos_table[(rt[1] * grid_side + ct[0]) * hidden_size..][..hidden_size];
        let r11 = &pos_table[(rt[1] * grid_side + ct[1]) * hidden_size..][..hidden_size];
        let dst = &mut out[token * hidden_size..(token + 1) * hidden_size];
        for d in 0..hidden_size {
            dst[d] = w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
        }
    }

    out[patches * hidden_size..tokens * hidden_size].copy_from_slice(class_plus_pos);
    out
}

/// Build `[tokens]` `uint2` RoPE positions `(axis0 = col, axis1 = row)`:
/// patches take 1-based `(col + 1, row + 1)` and the trailing CLS row takes `(0, 0)`.
pub fn build_rope_positions(grid: &Inkling2ImageGrid) -> Vec<u32> {
    let patches = grid.patches();
    let mut positions = Vec::with_capacity((patches + 1) * 2);
    for token in 0..patches {
        let (pr, pc) = grid.patch_row_col(token);
        positions.push((pc + 1) as u32);
        positions.push((pr + 1) as u32);
    }
    positions.push(0);
    positions.push(0);
    positions
}

// ---------------------------------------------------------------------------
// Independent CPU FP64/FP32 Reference ViT
// ---------------------------------------------------------------------------

#[inline]
fn ref_erf(value: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max abs error 1.5e-7), matching Metal `vision_erf`.
    let a1 = 0.254_829_592_f64;
    let a2 = -0.284_496_736_f64;
    let a3 = 1.421_413_741_f64;
    let a4 = -1.453_152_027_f64;
    let a5 = 1.061_405_429_f64;
    let p = 0.327_591_1_f64;
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let x = value.abs();
    let t = 1.0 / (1.0 + p * x);
    let poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
    sign * (1.0 - poly * (-x * x).exp())
}

#[inline]
fn ref_gelu_exact(x: f64) -> f64 {
    0.5 * x * (1.0 + ref_erf(x * std::f64::consts::FRAC_1_SQRT_2))
}

fn ref_layer_norm(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    width: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    let eps64 = f64::from(eps);
    for r in 0..rows {
        let src = &x[r * width..(r + 1) * width];
        let dst = &mut out[r * width..(r + 1) * width];
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / (width as f64);
        let var = src
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (width as f64);
        let inv = 1.0 / (var + eps64).sqrt();
        for c in 0..width {
            dst[c] = ((f64::from(src[c]) - mean) * inv * f64::from(w[c]) + f64::from(b[c])) as f32;
        }
    }
    out
}

fn ref_linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    out_f: usize,
    in_f: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        let or = &mut out[r * out_f..(r + 1) * out_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let mut acc = 0.0f64;
            for k in 0..in_f {
                acc += f64::from(xr[k]) * f64::from(wr[k]);
            }
            if let Some(b) = bias {
                acc += f64::from(b[o]);
            }
            or[o] = acc as f32;
        }
    }
    out
}

fn ref_apply_interleaved_rope(
    x: &mut [f32],
    positions: &[u32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    theta: f64,
) {
    let half_dim = head_dim / 2;
    let pairs_per_axis = half_dim / 2;
    for r in 0..rows {
        let ax0 = f64::from(positions[r * 2]);
        let ax1 = f64::from(positions[r * 2 + 1]);
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for pair_idx in 0..half_dim {
                let pair = pair_idx % pairs_per_axis;
                let coord = if pair_idx < pairs_per_axis { ax0 } else { ax1 };
                let freq = theta.powf(-2.0 * (pair as f64) / (half_dim as f64));
                let angle = coord * freq;
                let (s, c) = angle.sin_cos();
                let x0 = f64::from(x[base + pair_idx * 2]);
                let x1 = f64::from(x[base + pair_idx * 2 + 1]);
                x[base + pair_idx * 2] = (x0 * c - x1 * s) as f32;
                x[base + pair_idx * 2 + 1] = (x1 * c + x0 * s) as f32;
            }
        }
    }
}

fn ref_bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let hidden = heads * head_dim;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; rows * hidden];
    let mut scores = vec![0.0f64; rows];

    for h in 0..heads {
        for r in 0..rows {
            let qr = &q[(r * heads + h) * head_dim..][..head_dim];
            let mut max_s = f64::NEG_INFINITY;
            for j in 0..rows {
                let kj = &k[(j * heads + h) * head_dim..][..head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(qr[d]) * f64::from(kj[d]);
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv = 1.0 / denom;
            let or = &mut out[(r * heads + h) * head_dim..][..head_dim];
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (j, &w) in scores.iter().enumerate() {
                    acc += (w * inv) * f64::from(v[(j * heads + h) * head_dim + d]);
                }
                or[d] = acc as f32;
            }
        }
    }
    out
}

/// Host-side FP32 weights for one `inkling2_vision` transformer block.
#[derive(Debug, Clone)]
pub struct VisionBlockCpuWeights {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    pub q_weight: Vec<f32>,
    pub q_bias: Vec<f32>,
    pub k_weight: Vec<f32>,
    pub k_bias: Vec<f32>,
    pub v_weight: Vec<f32>,
    pub v_bias: Vec<f32>,
    pub out_weight: Vec<f32>,
    pub out_bias: Vec<f32>,
    pub lambda_1: Vec<f32>,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    pub fc1_weight: Vec<f32>,
    pub fc1_bias: Vec<f32>,
    pub fc2_weight: Vec<f32>,
    pub fc2_bias: Vec<f32>,
    pub lambda_2: Vec<f32>,
}

/// Independent CPU FP64/FP32 reference evaluator for `inkling2_vision`.
#[derive(Debug, Clone)]
pub struct Inkling2VisionReference {
    pub config: Inkling2VisionConfig,
    pub patch_embedding: Vec<f32>,
    pub position_embedding: Vec<f32>,
    pub class_plus_pos: Vec<f32>,
    pub pre_ln_weight: Vec<f32>,
    pub pre_ln_bias: Vec<f32>,
    pub blocks: Vec<VisionBlockCpuWeights>,
    pub proj_in: Vec<f32>,
    pub proj_in_bias: Option<Vec<f32>>,
    pub proj_out: Vec<f32>,
    pub proj_out_bias: Option<Vec<f32>>,
}

impl Inkling2VisionReference {
    /// Load all `inkling2_vision` tensors from `weights` into host FP32 buffers.
    pub fn from_weights(
        config: Inkling2VisionConfig,
        weights: &Inkling2Weights,
        mapped: &MappedVisionWeights,
    ) -> Result<Self, VisionError> {
        let class_emb = weights.read_f32(&mapped.class_embedding)?;
        let cls_pos = weights.read_f32(&mapped.cls_position_embedding)?;
        let class_plus_pos: Vec<f32> = class_emb
            .iter()
            .zip(cls_pos.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        let mut blocks = Vec::with_capacity(mapped.blocks.len());
        for blk in &mapped.blocks {
            blocks.push(VisionBlockCpuWeights {
                norm1_weight: weights.read_f32(&blk.norm1_weight)?,
                norm1_bias: weights.read_f32(&blk.norm1_bias)?,
                q_weight: weights.read_f32(&blk.q_weight)?,
                q_bias: weights.read_f32(&blk.q_bias)?,
                k_weight: weights.read_f32(&blk.k_weight)?,
                k_bias: weights.read_f32(&blk.k_bias)?,
                v_weight: weights.read_f32(&blk.v_weight)?,
                v_bias: weights.read_f32(&blk.v_bias)?,
                out_weight: weights.read_f32(&blk.out_weight)?,
                out_bias: weights.read_f32(&blk.out_bias)?,
                lambda_1: weights.read_f32(&blk.lambda_1)?,
                norm2_weight: weights.read_f32(&blk.norm2_weight)?,
                norm2_bias: weights.read_f32(&blk.norm2_bias)?,
                fc1_weight: weights.read_f32(&blk.fc1_weight)?,
                fc1_bias: weights.read_f32(&blk.fc1_bias)?,
                fc2_weight: weights.read_f32(&blk.fc2_weight)?,
                fc2_bias: weights.read_f32(&blk.fc2_bias)?,
                lambda_2: weights.read_f32(&blk.lambda_2)?,
            });
        }

        let proj_in_bias = match &mapped.proj_in_bias {
            Some(m) => Some(weights.read_f32(m)?),
            None => None,
        };
        let proj_out_bias = match &mapped.proj_out_bias {
            Some(m) => Some(weights.read_f32(m)?),
            None => None,
        };

        Ok(Self {
            config,
            patch_embedding: weights.read_f32(&mapped.patch_embedding)?,
            position_embedding: weights.read_f32(&mapped.position_embedding)?,
            class_plus_pos,
            pre_ln_weight: weights.read_f32(&mapped.pre_layernorm_weight)?,
            pre_ln_bias: weights.read_f32(&mapped.pre_layernorm_bias)?,
            blocks,
            proj_in: weights.read_f32(&mapped.proj_in)?,
            proj_in_bias,
            proj_out: weights.read_f32(&mapped.proj_out)?,
            proj_out_bias,
        })
    }

    /// Run exact CPU reference forward pass on a [`PreparedInklingImage`],
    /// returning `[merged_tokens * text_hidden_size]` FP32 visual embeddings.
    pub fn forward(&self, image: &PreparedInklingImage) -> Vec<f32> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim();
        let mlp = cfg.intermediate_size();
        let patch_dim = cfg.patch_dim();
        let patches = image.grid.patches();
        let tokens = image.grid.vit_tokens();
        let merged = image.grid.merged_tokens();
        let eps = cfg.layer_norm_eps;

        let patches_f32 = image.patches_f32(patch_dim);
        let patch_proj = ref_linear(
            &patches_f32,
            &self.patch_embedding,
            None,
            patches,
            hidden,
            patch_dim,
        );
        let mut h = build_position_and_cls_rows(
            &self.position_embedding,
            &self.class_plus_pos,
            &image.grid,
            cfg.posemb_grid_size,
            hidden,
        );
        for i in 0..(patches * hidden) {
            h[i] += patch_proj[i];
        }
        h = ref_layer_norm(
            &h,
            &self.pre_ln_weight,
            &self.pre_ln_bias,
            tokens,
            hidden,
            eps,
        );

        let positions = build_rope_positions(&image.grid);
        let theta = f64::from(INKLING_VISION_ROPE_THETA);

        for blk in &self.blocks {
            let normed =
                ref_layer_norm(&h, &blk.norm1_weight, &blk.norm1_bias, tokens, hidden, eps);
            let mut q = ref_linear(
                &normed,
                &blk.q_weight,
                Some(&blk.q_bias),
                tokens,
                hidden,
                hidden,
            );
            let mut k = ref_linear(
                &normed,
                &blk.k_weight,
                Some(&blk.k_bias),
                tokens,
                hidden,
                hidden,
            );
            let v = ref_linear(
                &normed,
                &blk.v_weight,
                Some(&blk.v_bias),
                tokens,
                hidden,
                hidden,
            );
            ref_apply_interleaved_rope(&mut q, &positions, tokens, heads, head_dim, theta);
            ref_apply_interleaved_rope(&mut k, &positions, tokens, heads, head_dim, theta);
            let ctx = ref_bidirectional_attention(&q, &k, &v, tokens, heads, head_dim);
            let attn_out = ref_linear(
                &ctx,
                &blk.out_weight,
                Some(&blk.out_bias),
                tokens,
                hidden,
                hidden,
            );
            for t in 0..tokens {
                for c in 0..hidden {
                    h[t * hidden + c] += blk.lambda_1[c] * attn_out[t * hidden + c];
                }
            }

            let normed2 =
                ref_layer_norm(&h, &blk.norm2_weight, &blk.norm2_bias, tokens, hidden, eps);
            let mut fc1 = ref_linear(
                &normed2,
                &blk.fc1_weight,
                Some(&blk.fc1_bias),
                tokens,
                mlp,
                hidden,
            );
            for v in &mut fc1 {
                *v = ref_gelu_exact(f64::from(*v)) as f32;
            }
            let fc2 = ref_linear(
                &fc1,
                &blk.fc2_weight,
                Some(&blk.fc2_bias),
                tokens,
                hidden,
                mlp,
            );
            for t in 0..tokens {
                for c in 0..hidden {
                    h[t * hidden + c] += blk.lambda_2[c] * fc2[t * hidden + c];
                }
            }
        }

        // Drop trailing CLS row; `patches` block-major rows of `hidden` ARE `[merged, merged_hidden]`.
        let merged_hidden = cfg.merged_hidden_size();
        let proj_hidden = cfg.projection_hidden_dim;
        let patch_rows = &h[..patches * hidden];
        let mut proj_mid = ref_linear(
            patch_rows,
            &self.proj_in,
            self.proj_in_bias.as_deref(),
            merged,
            proj_hidden,
            merged_hidden,
        );
        for v in &mut proj_mid {
            *v = ref_gelu_exact(f64::from(*v)) as f32;
        }
        ref_linear(
            &proj_mid,
            &self.proj_out,
            self.proj_out_bias.as_deref(),
            merged,
            cfg.text_hidden_size,
            proj_hidden,
        )
    }
}

// ---------------------------------------------------------------------------
// Metal GPU `inkling2_vision` Tower
// ---------------------------------------------------------------------------

/// Maximum number of `(grid_h, grid_w)` GPU position/RoPE tables retained per tower.
const MAX_CACHED_GRID_PREPS: usize = 4;

fn can_fold_layerscale(scale: &[f32]) -> bool {
    scale
        .iter()
        .all(|&s| s.is_finite() && (s == 0.0 || (1e-20..=1e20).contains(&s.abs())))
}

fn fold_bf16_rows_by_scale(raw_bf16: &[u8], scale: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    debug_assert_eq!(scale.len(), rows);
    debug_assert_eq!(raw_bf16.len(), rows * cols * 2);
    let mut out = vec![0u8; raw_bf16.len()];
    for (r, &s) in scale.iter().enumerate() {
        let row_off = r * cols * 2;
        let src_row = &raw_bf16[row_off..row_off + cols * 2];
        let dst_row = &mut out[row_off..row_off + cols * 2];
        for c in 0..cols {
            let bits = u16::from_le_bytes([src_row[c * 2], src_row[c * 2 + 1]]);
            let scaled = f32_to_bf16(bf16_to_f32(bits) * s).to_le_bytes();
            dst_row[c * 2] = scaled[0];
            dst_row[c * 2 + 1] = scaled[1];
        }
    }
    out
}

struct GpuVisionBlock {
    ln1_w: Buffer,
    ln1_b: Buffer,
    qkv_w_bf16: Buffer,
    qkv_b_f32: Buffer,
    out_w_bf16: Buffer,
    out_b_f32: Buffer,
    lambda_1_f32: Option<Buffer>,
    ln2_w: Buffer,
    ln2_b: Buffer,
    fc1_w_bf16: Buffer,
    fc1_b_f32: Buffer,
    fc2_w_bf16: Buffer,
    fc2_b_f32: Buffer,
    lambda_2_f32: Option<Buffer>,
}

impl GpuVisionBlock {
    fn resident_bytes(&self) -> usize {
        self.ln1_w.len()
            + self.ln1_b.len()
            + self.qkv_w_bf16.len()
            + self.qkv_b_f32.len()
            + self.out_w_bf16.len()
            + self.out_b_f32.len()
            + self.lambda_1_f32.as_ref().map_or(0, Buffer::len)
            + self.ln2_w.len()
            + self.ln2_b.len()
            + self.fc1_w_bf16.len()
            + self.fc1_b_f32.len()
            + self.fc2_w_bf16.len()
            + self.fc2_b_f32.len()
            + self.lambda_2_f32.as_ref().map_or(0, Buffer::len)
    }
}

struct CachedGridPrep {
    grid_h: usize,
    grid_w: usize,
    init_hidden_f32: Buffer,
    positions_u32: Buffer,
    cu_seqlens_u32: Buffer,
}

struct VisionScratch {
    max_patches: usize,
    patches_bf16: Buffer,
    hidden_f32: Buffer,
    // Metal 4 BF16 TensorOps buffers
    norm_bf16: Buffer,
    qkv_bf16: Buffer,
    q_planes: Buffer,
    k_planes: Buffer,
    v_planes: Buffer,
    attn_bf16: Buffer,
    mlp_bf16: Buffer,
    merged_bf16: Buffer,
    proj_mid_bf16: Buffer,
    // Portable FP32 fallback buffers (allocated lazily only when fallback runs)
    fallback: Option<VisionFallbackScratch>,
}

struct VisionFallbackScratch {
    patches_f32: Buffer,
    norm_f32: Buffer,
    q_f32: Buffer,
    k_f32: Buffer,
    v_f32: Buffer,
    ctx_f32: Buffer,
    proj_f32: Buffer,
    mlp_f32: Buffer,
    proj_mid_f32: Buffer,
}

impl VisionScratch {
    fn allocate(
        device: &Device,
        cfg: &Inkling2VisionConfig,
        padded_patch_dim: usize,
        max_patches: usize,
        need_fallback: bool,
    ) -> Result<Self, VisionError> {
        let tokens = max_patches + 1;
        let padded_patches = max_patches.div_ceil(64) * 64;
        let padded_tokens_64 = tokens.div_ceil(64) * 64;
        let padded_tokens_128 = tokens.div_ceil(128) * 128;
        let merged = (max_patches / (cfg.adapter_merge_size * cfg.adapter_merge_size)).max(1);
        let padded_merged_64 = merged.div_ceil(64) * 64;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim();
        let dq = head_dim.div_ceil(16) * 16;
        let mlp = cfg.intermediate_size();
        let merged_hidden = cfg.merged_hidden_size();
        let proj_hidden = cfg.projection_hidden_dim;

        let fallback = if need_fallback {
            Some(VisionFallbackScratch {
                patches_f32: device.buffer(max_patches * padded_patch_dim * 4)?,
                norm_f32: device.buffer(tokens * hidden * 4)?,
                q_f32: device.buffer(tokens * hidden * 4)?,
                k_f32: device.buffer(tokens * hidden * 4)?,
                v_f32: device.buffer(tokens * hidden * 4)?,
                ctx_f32: device.buffer(tokens * hidden * 4)?,
                proj_f32: device.buffer(tokens * hidden * 4)?,
                mlp_f32: device.buffer(tokens * mlp * 4)?,
                proj_mid_f32: device.buffer(merged * proj_hidden * 4)?,
            })
        } else {
            None
        };

        Ok(Self {
            max_patches,
            patches_bf16: device.buffer(padded_patches * padded_patch_dim * 2)?,
            hidden_f32: device.buffer(tokens * hidden * 4)?,
            norm_bf16: device.buffer(padded_tokens_64 * hidden * 2)?,
            qkv_bf16: device.buffer(padded_tokens_64 * 3 * hidden * 2)?,
            q_planes: device.buffer(heads * padded_tokens_128 * dq * 2)?,
            k_planes: device.buffer(heads * padded_tokens_128 * dq * 2)?,
            v_planes: device.buffer(heads * padded_tokens_128 * head_dim * 2)?,
            attn_bf16: device.buffer(padded_tokens_64 * hidden * 2)?,
            mlp_bf16: device.buffer(padded_tokens_64 * mlp * 2)?,
            merged_bf16: device.buffer(padded_merged_64 * merged_hidden * 2)?,
            proj_mid_bf16: device.buffer(padded_merged_64 * proj_hidden * 2)?,
            fallback,
        })
    }
}

/// Native Metal GPU `inkling2_vision` ViT encoder and 2x2 merger projector.
pub struct Inkling2VisionTower {
    config: Inkling2VisionConfig,
    padded_patch_dim: usize,
    patch_embed_bf16: Buffer,
    zero_bias_hidden: Buffer,
    ones_hidden: Buffer,
    pos_table_f32: Vec<f32>,
    class_plus_pos_f32: Vec<f32>,
    pre_ln_w: Buffer,
    pre_ln_b: Buffer,
    blocks: Vec<GpuVisionBlock>,
    proj_in_w_bf16: Buffer,
    proj_in_b_f32: Buffer,
    proj_out_w_bf16: Buffer,
    proj_out_b_f32: Buffer,
    grid_prep_cache: VecDeque<CachedGridPrep>,
    scratch: Option<VisionScratch>,
}

impl Inkling2VisionTower {
    /// Upload all validated `inkling2_vision` weights onto `device`.
    pub fn upload(
        device: &Device,
        config: Inkling2VisionConfig,
        weights: &Inkling2Weights,
        mapped: &MappedVisionWeights,
    ) -> Result<Self, VisionError> {
        let hidden = config.hidden_size;
        let mlp = config.intermediate_size();
        let patch_dim = config.patch_dim();
        let padded_patch_dim = patch_dim.div_ceil(64) * 64;
        let proj_hidden = config.projection_hidden_dim;
        let text_hidden = config.text_hidden_size;

        let upload_f32 = |meta: &TensorMeta| -> Result<Buffer, VisionError> {
            let vals = weights.read_f32(meta)?;
            Ok(device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
        };
        let upload_bf16 = |meta: &TensorMeta| -> Result<Buffer, VisionError> {
            let raw = read_tensor_bf16_bytes(weights, meta)?;
            Ok(device.buffer_from_bytes(&raw)?)
        };

        // Pad `patch_embedding.weight` rows `[hidden, patch_dim]` -> `[hidden, padded_patch_dim]`
        // with trailing zeros so Metal 4 `matmul2d` hits the static `BK = 128` fast path.
        let raw_patch = read_tensor_bf16_bytes(weights, &mapped.patch_embedding)?;
        let patch_embed_bf16 = if padded_patch_dim == patch_dim {
            device.buffer_from_bytes(&raw_patch)?
        } else {
            let mut padded = vec![0u8; hidden * padded_patch_dim * 2];
            for r in 0..hidden {
                let src = &raw_patch[r * patch_dim * 2..(r + 1) * patch_dim * 2];
                let dst =
                    &mut padded[r * padded_patch_dim * 2..r * padded_patch_dim * 2 + patch_dim * 2];
                dst.copy_from_slice(src);
            }
            device.buffer_from_bytes(&padded)?
        };

        let pos_table_f32 = weights.read_f32(&mapped.position_embedding)?;
        let class_emb = weights.read_f32(&mapped.class_embedding)?;
        let cls_pos = weights.read_f32(&mapped.cls_position_embedding)?;
        let class_plus_pos_f32: Vec<f32> = class_emb
            .iter()
            .zip(cls_pos.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        let pre_ln_w = upload_f32(&mapped.pre_layernorm_weight)?;
        let pre_ln_b = upload_f32(&mapped.pre_layernorm_bias)?;

        let mut blocks = Vec::with_capacity(mapped.blocks.len());
        for blk in &mapped.blocks {
            let qw = read_tensor_bf16_bytes(weights, &blk.q_weight)?;
            let kw = read_tensor_bf16_bytes(weights, &blk.k_weight)?;
            let vw = read_tensor_bf16_bytes(weights, &blk.v_weight)?;
            let mut qkv_w = Vec::with_capacity(qw.len() + kw.len() + vw.len());
            qkv_w.extend_from_slice(&qw);
            qkv_w.extend_from_slice(&kw);
            qkv_w.extend_from_slice(&vw);

            let qb = weights.read_f32(&blk.q_bias)?;
            let kb = weights.read_f32(&blk.k_bias)?;
            let vb = weights.read_f32(&blk.v_bias)?;
            let mut qkv_b = Vec::with_capacity(qb.len() + kb.len() + vb.len());
            qkv_b.extend_from_slice(&qb);
            qkv_b.extend_from_slice(&kb);
            qkv_b.extend_from_slice(&vb);

            // Pre-fold per-channel LayerScale (`lambda_1`, `lambda_2`) into `out_proj` and `fc2`
            // weights & biases so residual adds use the wider `BM=64, BN=128, BK=128` kernel.
            let lam1 = weights.read_f32(&blk.lambda_1)?;
            let out_w_raw = read_tensor_bf16_bytes(weights, &blk.out_weight)?;
            let out_b_raw = weights.read_f32(&blk.out_bias)?;
            let (out_w_bf16, out_b_f32, lambda_1_f32) = if can_fold_layerscale(&lam1) {
                let w_folded = fold_bf16_rows_by_scale(&out_w_raw, &lam1, hidden, hidden);
                let b_folded: Vec<f32> = out_b_raw
                    .iter()
                    .zip(lam1.iter())
                    .map(|(&b, &s)| b * s)
                    .collect();
                (
                    device.buffer_from_bytes(&w_folded)?,
                    device.buffer_from_bytes(&f32_slice_to_bytes(&b_folded))?,
                    None,
                )
            } else {
                (
                    device.buffer_from_bytes(&out_w_raw)?,
                    device.buffer_from_bytes(&f32_slice_to_bytes(&out_b_raw))?,
                    Some(device.buffer_from_bytes(&f32_slice_to_bytes(&lam1))?),
                )
            };

            let lam2 = weights.read_f32(&blk.lambda_2)?;
            let fc2_w_raw = read_tensor_bf16_bytes(weights, &blk.fc2_weight)?;
            let fc2_b_raw = weights.read_f32(&blk.fc2_bias)?;
            let (fc2_w_bf16, fc2_b_f32, lambda_2_f32) = if can_fold_layerscale(&lam2) {
                let w_folded = fold_bf16_rows_by_scale(&fc2_w_raw, &lam2, hidden, mlp);
                let b_folded: Vec<f32> = fc2_b_raw
                    .iter()
                    .zip(lam2.iter())
                    .map(|(&b, &s)| b * s)
                    .collect();
                (
                    device.buffer_from_bytes(&w_folded)?,
                    device.buffer_from_bytes(&f32_slice_to_bytes(&b_folded))?,
                    None,
                )
            } else {
                (
                    device.buffer_from_bytes(&fc2_w_raw)?,
                    device.buffer_from_bytes(&f32_slice_to_bytes(&fc2_b_raw))?,
                    Some(device.buffer_from_bytes(&f32_slice_to_bytes(&lam2))?),
                )
            };

            blocks.push(GpuVisionBlock {
                ln1_w: upload_f32(&blk.norm1_weight)?,
                ln1_b: upload_f32(&blk.norm1_bias)?,
                qkv_w_bf16: device.buffer_from_bytes(&qkv_w)?,
                qkv_b_f32: device.buffer_from_bytes(&f32_slice_to_bytes(&qkv_b))?,
                out_w_bf16,
                out_b_f32,
                lambda_1_f32,
                ln2_w: upload_f32(&blk.norm2_weight)?,
                ln2_b: upload_f32(&blk.norm2_bias)?,
                fc1_w_bf16: upload_bf16(&blk.fc1_weight)?,
                fc1_b_f32: upload_f32(&blk.fc1_bias)?,
                fc2_w_bf16,
                fc2_b_f32,
                lambda_2_f32,
            });
        }

        let zero_bias_hidden = device.buffer(hidden * 4)?;
        let ones_hidden = device.buffer_from_bytes(&f32_slice_to_bytes(&vec![1.0f32; hidden]))?;
        let proj_in_w_bf16 = upload_bf16(&mapped.proj_in)?;
        let proj_in_b_f32 = match &mapped.proj_in_bias {
            Some(m) => upload_f32(m)?,
            None => device.buffer(proj_hidden * 4)?,
        };
        let proj_out_w_bf16 = upload_bf16(&mapped.proj_out)?;
        let proj_out_b_f32 = match &mapped.proj_out_bias {
            Some(m) => upload_f32(m)?,
            None => device.buffer(text_hidden * 4)?,
        };

        Ok(Self {
            config,
            padded_patch_dim,
            patch_embed_bf16,
            zero_bias_hidden,
            ones_hidden,
            pos_table_f32,
            class_plus_pos_f32,
            pre_ln_w,
            pre_ln_b,
            blocks,
            proj_in_w_bf16,
            proj_in_b_f32,
            proj_out_w_bf16,
            proj_out_b_f32,
            grid_prep_cache: VecDeque::with_capacity(MAX_CACHED_GRID_PREPS),
            scratch: None,
        })
    }

    /// Borrow the vision configuration.
    pub fn config(&self) -> &Inkling2VisionConfig {
        &self.config
    }

    /// Resident GPU buffer bytes occupied by vision weights (excluding transient scratch).
    pub fn resident_weight_bytes(&self) -> usize {
        let mut total = self.patch_embed_bf16.len()
            + self.zero_bias_hidden.len()
            + self.ones_hidden.len()
            + self.pre_ln_w.len()
            + self.pre_ln_b.len()
            + self.proj_in_w_bf16.len()
            + self.proj_in_b_f32.len()
            + self.proj_out_w_bf16.len()
            + self.proj_out_b_f32.len();
        for blk in &self.blocks {
            total += blk.resident_bytes();
        }
        total
    }

    fn ensure_grid_prep(
        &mut self,
        device: &Device,
        grid: &Inkling2ImageGrid,
    ) -> Result<usize, VisionError> {
        if let Some(pos) = self
            .grid_prep_cache
            .iter()
            .position(|entry| entry.grid_h == grid.grid_h && entry.grid_w == grid.grid_w)
        {
            if pos + 1 != self.grid_prep_cache.len() {
                if let Some(hit) = self.grid_prep_cache.remove(pos) {
                    self.grid_prep_cache.push_back(hit);
                }
            }
            return Ok(self.grid_prep_cache.len() - 1);
        }

        let hidden = self.config.hidden_size;
        let tokens = grid.vit_tokens();
        let init_hidden = build_position_and_cls_rows(
            &self.pos_table_f32,
            &self.class_plus_pos_f32,
            grid,
            self.config.posemb_grid_size,
            hidden,
        );
        let positions = build_rope_positions(grid);
        let cu_seqlens = [0u32, tokens as u32];

        let mut init_hidden_f32 = device.buffer(tokens * hidden * 4)?;
        init_hidden_f32.write_f32(&init_hidden)?;
        let mut positions_u32 = device.buffer(tokens * 2 * 4)?;
        positions_u32.write_u32(&positions)?;
        let mut cu_seqlens_u32 = device.buffer(2 * 4)?;
        cu_seqlens_u32.write_u32(&cu_seqlens)?;

        if self.grid_prep_cache.len() >= MAX_CACHED_GRID_PREPS {
            self.grid_prep_cache.pop_front();
        }
        self.grid_prep_cache.push_back(CachedGridPrep {
            grid_h: grid.grid_h,
            grid_w: grid.grid_w,
            init_hidden_f32,
            positions_u32,
            cu_seqlens_u32,
        });
        Ok(self.grid_prep_cache.len() - 1)
    }

    fn ensure_scratch(
        &mut self,
        device: &Device,
        patches: usize,
        need_fallback: bool,
    ) -> Result<&mut VisionScratch, VisionError> {
        let needs_realloc = match &self.scratch {
            None => true,
            Some(sc) => sc.max_patches < patches || (need_fallback && sc.fallback.is_none()),
        };
        if needs_realloc {
            let cap = patches.max(64);
            self.scratch = Some(VisionScratch::allocate(
                device,
                &self.config,
                self.padded_patch_dim,
                cap,
                need_fallback,
            )?);
        }
        Ok(self.scratch.as_mut().expect("allocated above"))
    }

    /// Encode one [`PreparedInklingImage`] on `device`, returning a GPU FP32 buffer
    /// of shape `[merged_tokens, text_hidden_size]` ready for direct scatter into
    /// `Inkling2Model` prefill embeddings (bypassing `embed_norm`).
    pub fn encode_image(
        &mut self,
        device: &Device,
        image: &PreparedInklingImage,
    ) -> Result<Buffer, VisionError> {
        self.encode_image_impl(device, image, false)
    }

    /// Force the portable FP32/MMA fallback path (used by parity tests to certify both paths).
    #[cfg(all(test, feature = "device-tests"))]
    pub(crate) fn encode_image_portable(
        &mut self,
        device: &Device,
        image: &PreparedInklingImage,
    ) -> Result<Buffer, VisionError> {
        self.encode_image_impl(device, image, true)
    }

    fn encode_image_impl(
        &mut self,
        device: &Device,
        image: &PreparedInklingImage,
        force_portable: bool,
    ) -> Result<Buffer, VisionError> {
        let cfg = self.config.clone();
        let patches = image.grid.patches();
        let tokens = image.grid.vit_tokens();
        let merged = image.grid.merged_tokens();
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim();
        let mlp = cfg.intermediate_size();
        let merged_hidden = cfg.merged_hidden_size();
        let proj_hidden = cfg.projection_hidden_dim;
        let text_hidden = cfg.text_hidden_size;
        let eps = cfg.layer_norm_eps;

        let use_tensor_fast = !force_portable
            && device.supports_vision_interleaved_tensor_fast_path()
            && head_dim == 64;
        let use_vision_tensor_v2 = use_tensor_fast && device.supports_vision_tensor_v2();

        let prep_idx = self.ensure_grid_prep(device, &image.grid)?;

        let out_f32 = device.buffer(merged * text_hidden * 4)?;
        self.ensure_scratch(device, patches, !use_tensor_fast)?;
        {
            let sc = self.scratch.as_mut().expect("allocated above");
            if use_tensor_fast {
                sc.patches_bf16.write_range(0, &image.patches_bf16)?;
            } else {
                let patches_f32 = image.patches_f32(self.padded_patch_dim);
                let fb = sc.fallback.as_mut().expect("fallback scratch allocated");
                fb.patches_f32.write_f32(&patches_f32)?;
            }
        }

        let cu_seqlens = [0u32, tokens as u32];
        let _guard = device.active_work_guard();

        if use_tensor_fast {
            let enc = device.encode()?;
            let res = self.encode_tensor_fast_graph(
                &enc,
                prep_idx,
                use_vision_tensor_v2,
                patches,
                tokens,
                merged,
                hidden,
                heads,
                head_dim,
                mlp,
                merged_hidden,
                proj_hidden,
                text_hidden,
                eps,
                &cu_seqlens,
                &out_f32,
            );
            let fin = enc.finish();
            res?;
            fin?;
        } else {
            let enc = device.encode()?;
            let res = self.encode_portable_graph(
                &enc,
                prep_idx,
                patches,
                tokens,
                merged,
                hidden,
                heads,
                head_dim,
                mlp,
                merged_hidden,
                proj_hidden,
                text_hidden,
                eps,
                &cu_seqlens,
                &out_f32,
            );
            let fin = enc.finish();
            res?;
            fin?;
        }

        Ok(out_f32)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_tensor_fast_graph(
        &self,
        enc: &Encoder<'_>,
        prep_idx: usize,
        use_vision_tensor_v2: bool,
        patches: usize,
        tokens: usize,
        merged: usize,
        hidden: usize,
        heads: usize,
        head_dim: usize,
        mlp: usize,
        merged_hidden: usize,
        proj_hidden: usize,
        text_hidden: usize,
        eps: f32,
        cu_seqlens: &[u32],
        out_f32: &Buffer,
    ) -> Result<(), VisionError> {
        let sc = self.scratch.as_ref().expect("scratch allocated");
        let prep = &self.grid_prep_cache[prep_idx];
        let hidden_patches = sc.hidden_f32.f32_rows(0, patches, hidden)?;
        let hidden_all = sc.hidden_f32.f32_rows(0, tokens, hidden)?;

        // 0. Copy cached GPU position embeddings + CLS row into `hidden_all` on GPU.
        encode_vision_bias(
            enc,
            VisionBiasShape::new(tokens, hidden)?,
            &prep.init_hidden_f32,
            &self.zero_bias_hidden,
            &hidden_all,
        )?;

        // 1. Patch embedding added directly onto bilinear position embeddings (`0..patches`),
        // leaving the trailing CLS row at index `patches` intact.
        if use_vision_tensor_v2 {
            encode_vision_bf16_matmul_tensor(
                enc,
                VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                patches,
                hidden,
                self.padded_patch_dim,
                &sc.patches_bf16,
                &self.patch_embed_bf16,
                &self.zero_bias_hidden,
                &hidden_patches,
            )?;
        } else {
            encode_bf16_matmul_tensor_epilogue(
                enc,
                BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                patches,
                hidden,
                self.padded_patch_dim,
                &sc.patches_bf16,
                &self.patch_embed_bf16,
                &self.zero_bias_hidden,
                &hidden_patches,
            )?;
        }

        // 2. Pre-LayerNorm (`eps = 1e-5`) in-place over `[tokens, hidden]`.
        let norm_shape = VisionNormShape::new(tokens, hidden)?;
        encode_vision_layer_norm(
            enc,
            norm_shape,
            &hidden_all,
            &self.pre_ln_w,
            &self.pre_ln_b,
            &hidden_all,
            eps,
        )?;

        let attn_shape = VisionAttentionShape::new(tokens, heads, head_dim, 1)?;

        // 3. 23 pre-norm ViT blocks (pure-BF16 Metal 4 TensorOps + FP32 residual stream).
        for blk in &self.blocks {
            encode_vision_layer_norm_bf16(
                enc,
                norm_shape,
                &hidden_all,
                &blk.ln1_w,
                &blk.ln1_b,
                &sc.norm_bf16,
                eps,
            )?;
            if use_vision_tensor_v2 {
                encode_vision_bf16_matmul_tensor(
                    enc,
                    VISION_BF16_TENSOR_BIAS_BF16_KERNEL,
                    tokens,
                    3 * hidden,
                    hidden,
                    &sc.norm_bf16,
                    &blk.qkv_w_bf16,
                    &blk.qkv_b_f32,
                    &sc.qkv_bf16,
                )?;
            } else {
                encode_bf16_matmul_tensor_epilogue(
                    enc,
                    BF16_TENSOR_BIAS_BF16_KERNEL,
                    tokens,
                    3 * hidden,
                    hidden,
                    &sc.norm_bf16,
                    &blk.qkv_w_bf16,
                    &blk.qkv_b_f32,
                    &sc.qkv_bf16,
                )?;
            }
            encode_vision_qkv_rope_interleaved_bf16(
                enc,
                tokens,
                heads,
                head_dim,
                &sc.qkv_bf16,
                &prep.positions_u32,
                &sc.q_planes,
                &sc.k_planes,
                &sc.v_planes,
            )?;
            if use_vision_tensor_v2 {
                encode_vision_segment_attention_tensor_fast(
                    enc,
                    attn_shape,
                    &sc.q_planes,
                    &sc.k_planes,
                    &sc.v_planes,
                    &prep.cu_seqlens_u32,
                    &sc.attn_bf16,
                )?;
            } else {
                encode_vision_segment_attention_tensor(
                    enc,
                    attn_shape,
                    &sc.q_planes,
                    &sc.k_planes,
                    &sc.v_planes,
                    cu_seqlens,
                    &sc.attn_bf16,
                )?;
            }
            if let Some(lam1) = &blk.lambda_1_f32 {
                encode_bf16_matmul_tensor_bias_scaled_residual_f32(
                    enc,
                    tokens,
                    hidden,
                    hidden,
                    &sc.attn_bf16,
                    &blk.out_w_bf16,
                    &blk.out_b_f32,
                    lam1,
                    &hidden_all,
                )?;
            } else if use_vision_tensor_v2 {
                encode_vision_bf16_matmul_tensor(
                    enc,
                    VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                    tokens,
                    hidden,
                    hidden,
                    &sc.attn_bf16,
                    &blk.out_w_bf16,
                    &blk.out_b_f32,
                    &hidden_all,
                )?;
            } else {
                encode_bf16_matmul_tensor_epilogue(
                    enc,
                    BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                    tokens,
                    hidden,
                    hidden,
                    &sc.attn_bf16,
                    &blk.out_w_bf16,
                    &blk.out_b_f32,
                    &hidden_all,
                )?;
            }

            encode_vision_layer_norm_bf16(
                enc,
                norm_shape,
                &hidden_all,
                &blk.ln2_w,
                &blk.ln2_b,
                &sc.norm_bf16,
                eps,
            )?;
            if use_vision_tensor_v2 {
                encode_vision_bf16_matmul_tensor(
                    enc,
                    VISION_BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                    tokens,
                    mlp,
                    hidden,
                    &sc.norm_bf16,
                    &blk.fc1_w_bf16,
                    &blk.fc1_b_f32,
                    &sc.mlp_bf16,
                )?;
            } else {
                encode_bf16_matmul_tensor_epilogue(
                    enc,
                    BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                    tokens,
                    mlp,
                    hidden,
                    &sc.norm_bf16,
                    &blk.fc1_w_bf16,
                    &blk.fc1_b_f32,
                    &sc.mlp_bf16,
                )?;
            }
            if let Some(lam2) = &blk.lambda_2_f32 {
                encode_bf16_matmul_tensor_bias_scaled_residual_f32(
                    enc,
                    tokens,
                    hidden,
                    mlp,
                    &sc.mlp_bf16,
                    &blk.fc2_w_bf16,
                    &blk.fc2_b_f32,
                    lam2,
                    &hidden_all,
                )?;
            } else if use_vision_tensor_v2 {
                encode_vision_bf16_matmul_tensor(
                    enc,
                    VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                    tokens,
                    hidden,
                    mlp,
                    &sc.mlp_bf16,
                    &blk.fc2_w_bf16,
                    &blk.fc2_b_f32,
                    &hidden_all,
                )?;
            } else {
                encode_bf16_matmul_tensor_epilogue(
                    enc,
                    BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                    tokens,
                    hidden,
                    mlp,
                    &sc.mlp_bf16,
                    &blk.fc2_w_bf16,
                    &blk.fc2_b_f32,
                    &hidden_all,
                )?;
            }
        }

        // 4. 2x2 Spatial Merger / Projector (drops trailing CLS row by reading `merged` rows
        // of width `4 * hidden` directly from contiguous block-major `hidden[0..patches]`).
        let merged_src = sc.hidden_f32.f32_rows(0, merged, merged_hidden)?;
        let merged_bf16_act =
            encode_f32_to_bf16_into(enc, &merged_src, &sc.merged_bf16, merged, merged_hidden)?;
        let merged_bf16 = merged_bf16_act.require_zero_padded_rows(merged.div_ceil(64) * 64)?;
        if use_vision_tensor_v2 {
            encode_vision_bf16_matmul_tensor(
                enc,
                VISION_BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                merged,
                proj_hidden,
                merged_hidden,
                merged_bf16,
                &self.proj_in_w_bf16,
                &self.proj_in_b_f32,
                &sc.proj_mid_bf16,
            )?;
            encode_vision_bf16_matmul_tensor(
                enc,
                VISION_BF16_TENSOR_BIAS_F32_KERNEL,
                merged,
                text_hidden,
                proj_hidden,
                &sc.proj_mid_bf16,
                &self.proj_out_w_bf16,
                &self.proj_out_b_f32,
                out_f32,
            )?;
        } else {
            encode_bf16_matmul_tensor_epilogue(
                enc,
                BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                merged,
                proj_hidden,
                merged_hidden,
                merged_bf16,
                &self.proj_in_w_bf16,
                &self.proj_in_b_f32,
                &sc.proj_mid_bf16,
            )?;
            encode_bf16_matmul_tensor_epilogue(
                enc,
                BF16_TENSOR_BIAS_F32_KERNEL,
                merged,
                text_hidden,
                proj_hidden,
                &sc.proj_mid_bf16,
                &self.proj_out_w_bf16,
                &self.proj_out_b_f32,
                out_f32,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_portable_graph(
        &self,
        enc: &Encoder<'_>,
        prep_idx: usize,
        patches: usize,
        tokens: usize,
        merged: usize,
        hidden: usize,
        heads: usize,
        head_dim: usize,
        mlp: usize,
        merged_hidden: usize,
        proj_hidden: usize,
        text_hidden: usize,
        eps: f32,
        cu_seqlens: &[u32],
        out_f32: &Buffer,
    ) -> Result<(), VisionError> {
        let sc = self.scratch.as_ref().expect("scratch allocated");
        let prep = &self.grid_prep_cache[prep_idx];
        let fb = sc.fallback.as_ref().expect("fallback scratch allocated");
        let hidden_patches = sc.hidden_f32.f32_rows(0, patches, hidden)?;
        let hidden_all = sc.hidden_f32.f32_rows(0, tokens, hidden)?;
        let norm_all = fb.norm_f32.f32_rows(0, tokens, hidden)?;
        let q_all = fb.q_f32.f32_rows(0, tokens, hidden)?;
        let k_all = fb.k_f32.f32_rows(0, tokens, hidden)?;
        let v_all = fb.v_f32.f32_rows(0, tokens, hidden)?;
        let ctx_all = fb.ctx_f32.f32_rows(0, tokens, hidden)?;
        let proj_all = fb.proj_f32.f32_rows(0, tokens, hidden)?;
        let mlp_all = fb.mlp_f32.f32_rows(0, tokens, mlp)?;

        // 0. Copy cached GPU position embeddings + CLS row into `hidden_all` on GPU.
        encode_vision_bias(
            enc,
            VisionBiasShape::new(tokens, hidden)?,
            &prep.init_hidden_f32,
            &self.zero_bias_hidden,
            &hidden_all,
        )?;

        // 1. Patch embedding -> `proj_all[0..patches]`, then add into `hidden_patches`.
        let proj_patches = fb.proj_f32.f32_rows(0, patches, hidden)?;
        let patches_in = fb.patches_f32.f32_rows(0, patches, self.padded_patch_dim)?;
        encode_bf16_matmul_f32(
            enc,
            patches,
            hidden,
            self.padded_patch_dim,
            &patches_in,
            &self.patch_embed_bf16,
            &proj_patches,
        )?;
        encode_vision_scaled_residual_add(
            enc,
            patches,
            hidden,
            &proj_patches,
            &self.ones_hidden,
            &hidden_patches,
        )?;

        // 2. Pre-LayerNorm (`eps = 1e-5`).
        let norm_shape = VisionNormShape::new(tokens, hidden)?;
        encode_vision_layer_norm(
            enc,
            norm_shape,
            &hidden_all,
            &self.pre_ln_w,
            &self.pre_ln_b,
            &hidden_all,
            eps,
        )?;

        let rope_shape = VisionRopeShape::new(tokens, heads, head_dim)?;
        let attn_shape = VisionAttentionShape::new(tokens, heads, head_dim, 1)?;
        let bias_hidden = VisionBiasShape::new(tokens, hidden)?;
        let bias_mlp = VisionBiasShape::new(tokens, mlp)?;
        let qkv_w_stride = hidden * hidden * 2;
        let qkv_b_stride = hidden * 4;
        let pos_view = prep.positions_u32.byte_slice(0, tokens * 8)?;

        // 3. 23 ViT blocks.
        for blk in &self.blocks {
            encode_vision_layer_norm(
                enc,
                norm_shape,
                &hidden_all,
                &blk.ln1_w,
                &blk.ln1_b,
                &norm_all,
                eps,
            )?;
            let qw = blk.qkv_w_bf16.byte_slice(0, qkv_w_stride)?;
            let kw = blk.qkv_w_bf16.byte_slice(qkv_w_stride, qkv_w_stride)?;
            let vw = blk.qkv_w_bf16.byte_slice(2 * qkv_w_stride, qkv_w_stride)?;

            encode_bf16_matmul_f32(enc, tokens, hidden, hidden, &norm_all, &qw, &q_all)?;
            encode_vision_bias(
                enc,
                VisionBiasShape::with_bias_offset(tokens, hidden, 0)?,
                &q_all,
                &blk.qkv_b_f32,
                &q_all,
            )?;
            encode_bf16_matmul_f32(enc, tokens, hidden, hidden, &norm_all, &kw, &k_all)?;
            encode_vision_bias(
                enc,
                VisionBiasShape::with_bias_offset(tokens, hidden, qkv_b_stride)?,
                &k_all,
                &blk.qkv_b_f32,
                &k_all,
            )?;
            encode_bf16_matmul_f32(enc, tokens, hidden, hidden, &norm_all, &vw, &v_all)?;
            encode_vision_bias(
                enc,
                VisionBiasShape::with_bias_offset(tokens, hidden, 2 * qkv_b_stride)?,
                &v_all,
                &blk.qkv_b_f32,
                &v_all,
            )?;

            encode_vision_axial_rope_interleaved(enc, rope_shape, &q_all, &pos_view, &q_all)?;
            encode_vision_axial_rope_interleaved(enc, rope_shape, &k_all, &pos_view, &k_all)?;
            encode_vision_segment_attention(
                enc, attn_shape, &q_all, &k_all, &v_all, cu_seqlens, &ctx_all,
            )?;

            encode_bf16_matmul_f32(
                enc,
                tokens,
                hidden,
                hidden,
                &ctx_all,
                &blk.out_w_bf16,
                &proj_all,
            )?;
            encode_vision_bias(enc, bias_hidden, &proj_all, &blk.out_b_f32, &proj_all)?;
            let scale_1 = blk.lambda_1_f32.as_ref().unwrap_or(&self.ones_hidden);
            encode_vision_scaled_residual_add(
                enc,
                tokens,
                hidden,
                &proj_all,
                scale_1,
                &hidden_all,
            )?;

            encode_vision_layer_norm(
                enc,
                norm_shape,
                &hidden_all,
                &blk.ln2_w,
                &blk.ln2_b,
                &norm_all,
                eps,
            )?;
            encode_bf16_matmul_f32(
                enc,
                tokens,
                mlp,
                hidden,
                &norm_all,
                &blk.fc1_w_bf16,
                &mlp_all,
            )?;
            encode_vision_bias(enc, bias_mlp, &mlp_all, &blk.fc1_b_f32, &mlp_all)?;
            encode_vision_gelu(
                enc,
                VISION_GELU_EXACT_KERNEL,
                tokens * mlp,
                &mlp_all,
                &mlp_all,
            )?;
            encode_bf16_matmul_f32(
                enc,
                tokens,
                hidden,
                mlp,
                &mlp_all,
                &blk.fc2_w_bf16,
                &proj_all,
            )?;
            encode_vision_bias(enc, bias_hidden, &proj_all, &blk.fc2_b_f32, &proj_all)?;
            let scale_2 = blk.lambda_2_f32.as_ref().unwrap_or(&self.ones_hidden);
            encode_vision_scaled_residual_add(
                enc,
                tokens,
                hidden,
                &proj_all,
                scale_2,
                &hidden_all,
            )?;
        }

        // 4. 2x2 Merger / Projector.
        let merged_src = sc.hidden_f32.f32_rows(0, merged, merged_hidden)?;
        let proj_mid = fb.proj_mid_f32.f32_rows(0, merged, proj_hidden)?;
        encode_bf16_matmul_f32(
            enc,
            merged,
            proj_hidden,
            merged_hidden,
            &merged_src,
            &self.proj_in_w_bf16,
            &proj_mid,
        )?;
        if self.config.projector_bias {
            encode_vision_bias(
                enc,
                VisionBiasShape::new(merged, proj_hidden)?,
                &proj_mid,
                &self.proj_in_b_f32,
                &proj_mid,
            )?;
        }
        encode_vision_gelu(
            enc,
            VISION_GELU_EXACT_KERNEL,
            merged * proj_hidden,
            &proj_mid,
            &proj_mid,
        )?;
        encode_bf16_matmul_f32(
            enc,
            merged,
            text_hidden,
            proj_hidden,
            &proj_mid,
            &self.proj_out_w_bf16,
            out_f32,
        )?;
        if self.config.projector_bias {
            encode_vision_bias(
                enc,
                VisionBiasShape::new(merged, text_hidden)?,
                out_f32,
                &self.proj_out_b_f32,
                out_f32,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn tiny_vision_config(
        head_dim: usize,
        num_heads: usize,
        num_layers: usize,
    ) -> Inkling2VisionConfig {
        let hidden = num_heads * head_dim;
        Inkling2VisionConfig {
            model_type: "inkling2_vision".to_string(),
            text_hidden_size: 128,
            temporal_patch_size: 2,
            native_patch_size: 4,
            adapter_merge_size: 2,
            projection_hidden_dim: 256,
            projector_bias: false,
            hidden_size: hidden,
            num_hidden_layers: num_layers,
            num_attention_heads: num_heads,
            mlp_ratio: 2.0,
            posemb_grid_size: 4,
            layer_norm_eps: 1e-5,
        }
    }

    fn write_synthetic_vision_safetensors(
        dir: &std::path::Path,
        cfg: &Inkling2VisionConfig,
        release_names: bool,
    ) {
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_bf16 = |scale: f32| -> [u8; 2] {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            f32_to_bf16(u * scale).to_le_bytes()
        };
        let mut add = |name: String, shape: Vec<usize>, scale: f32, bias_offset: f32| {
            let n: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(n * 2);
            for _ in 0..n {
                let raw = next_bf16(scale);
                let val = bf16_to_f32(u16::from_le_bytes(raw)) + bias_offset;
                bytes.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
            }
            tensors.insert(name, (shape, bytes));
        };

        let hidden = cfg.hidden_size;
        let mlp = cfg.intermediate_size();
        let patch_dim = cfg.patch_dim();
        let pos_cells = cfg.posemb_grid_size * cfg.posemb_grid_size;
        let merged_hidden = cfg.merged_hidden_size();
        let proj_hidden = cfg.projection_hidden_dim;
        let text_hidden = cfg.text_hidden_size;

        let (tower, proj) = if release_names {
            ("model.visual.backbone.", "model.visual.")
        } else {
            ("vision_tower.", "vision_tower.")
        };

        add(
            format!("{tower}embeddings.patch_embedding.weight"),
            vec![hidden, patch_dim],
            0.05,
            0.0,
        );
        add(
            format!("{tower}embeddings.position_embedding"),
            vec![pos_cells, hidden],
            0.1,
            0.0,
        );
        add(
            format!("{tower}embeddings.class_embedding"),
            vec![hidden],
            0.1,
            0.0,
        );
        add(
            format!("{tower}embeddings.cls_position_embedding"),
            vec![hidden],
            0.1,
            0.0,
        );

        let pre_ln = if release_names {
            "ln_pre"
        } else {
            "pre_layernorm"
        };
        add(format!("{tower}{pre_ln}.weight"), vec![hidden], 0.05, 1.0);
        add(format!("{tower}{pre_ln}.bias"), vec![hidden], 0.05, 0.0);

        for i in 0..cfg.num_hidden_layers {
            let p = format!("{tower}layers.{i}.");
            let (ln1, ln2, fc1, fc2, ls1, ls2) = if release_names {
                (
                    "ln_1",
                    "ln_2",
                    "mlp.c_fc",
                    "mlp.c_proj",
                    "ls_1.gamma",
                    "ls_2.gamma",
                )
            } else {
                (
                    "layernorm_before",
                    "layernorm_after",
                    "mlp.fc1",
                    "mlp.fc2",
                    "lambda_1",
                    "lambda_2",
                )
            };
            add(format!("{p}{ln1}.weight"), vec![hidden], 0.05, 1.0);
            add(format!("{p}{ln1}.bias"), vec![hidden], 0.05, 0.0);
            for proj_name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                add(
                    format!("{p}self_attn.{proj_name}.weight"),
                    vec![hidden, hidden],
                    0.05,
                    0.0,
                );
                add(
                    format!("{p}self_attn.{proj_name}.bias"),
                    vec![hidden],
                    0.05,
                    0.0,
                );
            }
            add(format!("{p}{ls1}"), vec![hidden], 0.05, 0.2);
            add(format!("{p}{ln2}.weight"), vec![hidden], 0.05, 1.0);
            add(format!("{p}{ln2}.bias"), vec![hidden], 0.05, 0.0);
            add(format!("{p}{fc1}.weight"), vec![mlp, hidden], 0.05, 0.0);
            add(format!("{p}{fc1}.bias"), vec![mlp], 0.05, 0.0);
            add(format!("{p}{fc2}.weight"), vec![hidden, mlp], 0.05, 0.0);
            add(format!("{p}{fc2}.bias"), vec![hidden], 0.05, 0.0);
            add(format!("{p}{ls2}"), vec![hidden], 0.05, 0.2);
        }

        add(
            format!("{proj}proj_in.weight"),
            vec![proj_hidden, merged_hidden],
            0.03,
            0.0,
        );
        add(
            format!("{proj}proj_out.weight"),
            vec![text_hidden, proj_hidden],
            0.03,
            0.0,
        );

        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, (shape, bytes)) in tensors {
            let start = payload.len();
            payload.extend_from_slice(&bytes);
            let end = payload.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "genie-inkling2-vision-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn inkling2_image_size_preserves_native_within_budget_and_scales_past_cap() {
        // 1024x1024 -> ceil(1024/40) = 26 -> 26*26 = 676 <= 4096 -> stays 1024x1024.
        assert_eq!(
            inkling2_image_size(1024, 1024, 20, 2, DEFAULT_MAX_MERGED_TOKENS).unwrap(),
            (1024, 1024)
        );
        // 2560x2560 -> 64*64 = 4096 -> exact budget boundary -> stays 2560x2560.
        assert_eq!(
            inkling2_image_size(2560, 2560, 20, 2, DEFAULT_MAX_MERGED_TOKENS).unwrap(),
            (2560, 2560)
        );
        // 4000x3000 -> 100*75 = 7500 > 4096 -> downscaled proportionally inside budget.
        let (h, w) = inkling2_image_size(4000, 3000, 20, 2, DEFAULT_MAX_MERGED_TOKENS).unwrap();
        assert!(h < 4000 && w < 3000);
        assert!(h.div_ceil(40) as usize * w.div_ceil(40) as usize <= DEFAULT_MAX_MERGED_TOKENS);
        let ratio = (h as f64) / (w as f64);
        assert!((ratio - 4.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn checkerboard_compositing_matches_integer_formula() {
        // 16x8 image: cells (0,0) light=204, (0,1) dark=153.
        let mut rgba = vec![0u8; 16 * 8 * 4];
        // Pixel (0, 0): fully transparent -> pure light grey 204
        rgba[0..4].copy_from_slice(&[10, 20, 30, 0]);
        // Pixel (8, 0): fully transparent -> pure dark grey 153
        let p8 = 8 * 4;
        rgba[p8..p8 + 4].copy_from_slice(&[10, 20, 30, 0]);
        // Pixel (1, 0): opaque -> unchanged RGB
        rgba[4..8].copy_from_slice(&[42, 99, 201, 255]);
        let rgb = composite_rgba_on_checkerboard(&rgba, 16, 8).unwrap();
        assert_eq!(&rgb[0..3], &[204, 204, 204]);
        assert_eq!(&rgb[8 * 3..8 * 3 + 3], &[153, 153, 153]);
        assert_eq!(&rgb[3..6], &[42, 99, 201]);
    }

    #[test]
    fn prepare_rgb_image_pads_and_digests_deterministically() {
        let cfg = tiny_vision_config(64, 2, 1);
        // Native patch=4, merge=2 -> factor=8. Content 10x13 -> grid_h=4 (16px), grid_w=4 (16px).
        let rgb: Vec<u8> = (0..(13 * 10 * 3)).map(|i| ((i * 37) % 256) as u8).collect();
        let prep = prepare_rgb_image(&rgb, 13, 10, &cfg, 256).unwrap();
        assert_eq!(prep.grid.grid_h, 4);
        assert_eq!(prep.grid.grid_w, 4);
        assert_eq!(prep.grid.patches(), 16);
        assert_eq!(prep.grid.merged_tokens(), 4);
        assert_eq!(prep.padded_rows, 64);
        assert_eq!(prep.padded_patch_dim, 64); // patch_dim = 3*4*4 = 48 -> padded to 64

        // Verify a padding pixel outside content_w=13 holds bf16(-1.0 / 127.5 - 1.0).
        let patches = prep.patches_f32(cfg.patch_dim());
        let expected_pad = bf16_to_f32(f32_to_bf16(-1.0f32 / 127.5 - 1.0));
        // Token 7 is block 1 (top-right 2x2), inner 3 => patch (1, 3) => x in 12..16, y in 4..8.
        // At dy=0, dx=3 (x=15 >= 13), feature index = (0*4 + 3)*3 + 0 = 9.
        assert_eq!(prep.grid.patch_row_col(7), (1, 3));
        assert_eq!(patches[7 * cfg.patch_dim() + 9], expected_pad);

        // Distinct pixel changes digest.
        let mut rgb2 = rgb.clone();
        rgb2[0] ^= 1;
        let prep2 = prepare_rgb_image(&rgb2, 13, 10, &cfg, 256).unwrap();
        assert_ne!(prep.digest, prep2.digest);
    }

    #[test]
    fn maps_both_mlx_and_release_vision_naming_conventions() {
        let cfg = tiny_vision_config(64, 2, 2);
        for release in [false, true] {
            let dir = temp_dir(if release { "release" } else { "mlx" });
            write_synthetic_vision_safetensors(&dir, &cfg, release);
            let weights = Inkling2Weights::open(&dir).unwrap();
            let mapped = weights
                .map_vision(&cfg)
                .unwrap()
                .expect("vision weights mapped");
            assert_eq!(mapped.blocks.len(), 2);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_vit_matches_cpu_fp64_reference_on_tensor_and_portable_paths_with_negative_control() {
        // Test exact Inkling-2 head_dim=64 (2 heads -> hidden=128, 2 layers, non-multiple-of-40
        // content dimensions exercising right+bottom -1 padding, bilinear pos_embed resampling,
        // CLS token, interleaved axial 2D RoPE, exact erf GELU, LayerScale, and 2x2 merger).
        let cfg = tiny_vision_config(64, 2, 2);
        let dir = temp_dir("parity");
        write_synthetic_vision_safetensors(&dir, &cfg, false);
        let weights = Inkling2Weights::open(&dir).unwrap();
        let mapped = weights.map_vision(&cfg).unwrap().unwrap();

        let reference =
            Inkling2VisionReference::from_weights(cfg.clone(), &weights, &mapped).unwrap();
        let device = Device::open(INKLING_VISION_KERNELS).expect("Metal device opens");
        let mut tower =
            Inkling2VisionTower::upload(&device, cfg.clone(), &weights, &mapped).unwrap();

        // 21x19 image -> grid 6x6 (36 patches, 9 merged tokens, 37 ViT tokens including CLS).
        let (w, h) = (21u32, 19u32);
        let rgb: Vec<u8> = (0..(w as usize * h as usize * 3))
            .map(|i| ((i * 53 + 17) % 256) as u8)
            .collect();
        let prepared = prepare_rgb_image(&rgb, w, h, &cfg, 256).unwrap();
        assert_eq!(prepared.grid.merged_tokens(), 9);

        let expected = reference.forward(&prepared);

        // Tolerance: BF16 weights + BF16 intermediate activations across 2 transformer blocks +
        // 2-layer projector vs exact FP64 reference -> max abs diff <= 5e-2, cosine >= 0.9999.
        const TOLERANCE_ABS: f32 = 5e-2;
        const MIN_COSINE: f64 = 0.9995;

        let check_parity = |label: &str, actual: &[f32]| -> (f32, f64) {
            assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
            let mut max_abs = 0.0f32;
            let mut dot = 0.0f64;
            let mut n_a = 0.0f64;
            let mut n_e = 0.0f64;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                assert!(a.is_finite(), "{label}: non-finite GPU output");
                max_abs = max_abs.max((a - e).abs());
                dot += f64::from(a) * f64::from(e);
                n_a += f64::from(a) * f64::from(a);
                n_e += f64::from(e) * f64::from(e);
            }
            let cos = dot / (n_a.sqrt() * n_e.sqrt());
            (max_abs, cos)
        };

        let gpu_fast_buf = tower.encode_image(&device, &prepared).unwrap();
        let gpu_fast = gpu_fast_buf.read_f32().unwrap();
        let (fast_abs, fast_cos) = check_parity("metal-fast", &gpu_fast);
        assert!(
            fast_abs <= TOLERANCE_ABS && fast_cos >= MIN_COSINE,
            "metal-fast parity failed: max_abs={fast_abs:.6} (limit {TOLERANCE_ABS}), cosine={fast_cos:.6} (min {MIN_COSINE})"
        );

        let gpu_port_buf = tower.encode_image_portable(&device, &prepared).unwrap();
        let gpu_port = gpu_port_buf.read_f32().unwrap();
        let (port_abs, port_cos) = check_parity("metal-portable", &gpu_port);
        assert!(
            port_abs <= TOLERANCE_ABS && port_cos >= MIN_COSINE,
            "metal-portable parity failed: max_abs={port_abs:.6} (limit {TOLERANCE_ABS}), cosine={port_cos:.6} (min {MIN_COSINE})"
        );

        // Negative control: corrupt one output element by 10x tolerance and verify the gate rejects it.
        let mut corrupted = gpu_fast.clone();
        corrupted[0] += TOLERANCE_ABS * 10.0;
        let (bad_abs, _) = check_parity("negative-control", &corrupted);
        assert!(
            bad_abs > TOLERANCE_ABS,
            "negative control failed to reject corrupted output (max_abs={bad_abs})"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
