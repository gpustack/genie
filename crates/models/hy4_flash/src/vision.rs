#![forbid(unsafe_code)]

//! SigLIP2-400M + Perceive (`rmsnorm_mlp_adapter`) vision tower, 3D `(t, h, w)`
//! interleaved MRoPE position builder, and Engram vision-token masking helpers
//! for `hy_v4_flash` (`Hy4-flash`).
//!
//! # Verified `hy_v4_flash` Vision Contract
//! - **Preprocessing (`smart_resize` + PIL bicubic)**: dimensions are resized to
//!   multiples of `factor = patch_size * spatial_merge_size` (`32`), clamped to
//!   `[min_pixels, max_pixels]` (`4096 ..= 4_194_304` by default) with max aspect
//!   ratio `200.0`. RGB pixels are normalized as `(v / 255.0 - 0.5) / 0.5` and
//!   packed in raster patch order `(C, dy, dx)`.
//! - **Patch & position embeddings**: `patch_embedding.weight` accepts both MLX
//!   `[hidden, patch, patch, channels]` and HF `[hidden, channels, patch, patch]`
//!   layouts. `position_embedding` (`Q8G64` or dense `[16385, 1152]`) reserves
//!   row `0` as an unused CLS slot and interpolates rows `1..=edge^2` (`128x128`)
//!   bilinearly to `(grid_h, grid_w)` using PyTorch `align_corners=False` with
//!   `scale_factor = (grid + 0.1) / edge`.
//! - **27-layer SigLIP2 ViT**: pre-LayerNorm (`eps = rms_norm_eps = 1e-5`),
//!   16-head bidirectional attention (`head_dim = 72`, no 2D RoPE in ViT),
//!   biased Q/K/V/O (`Q8G64` or dense), biased MLP `dense_h_to_4h` (`Q8G64`) ->
//!   tanh-approximate GELU -> `dense_4h_to_h` (unquantized `BF16` for `4304`),
//!   with FP32 residual accumulation.
//! - **Perceive adapter (`rmsnorm_mlp_adapter`)**: optional pre-RMSNorm
//!   (`perceive.norm.weight`, `eps = rms_norm_eps`), 2x2 spatial merge (`proj.0`,
//!   accepting both MLX `[4608, 2, 2, 1152]` and HF `[4608, 1152, 2, 2]`) ->
//!   exact-erf GELU -> 1x1 projection (`proj.2`, `4608 -> 3072`), followed by
//!   appending `perceive.image_newline` (`[3072]`) at the end of every merged
//!   row to emit `[merged_h * (merged_w + 1), out_hidden_size]` FP32 embeddings.
//! - **3D `(t, h, w)` interleaved MRoPE & Engram masking**: each image span of
//!   `merged_h * (merged_w + 1)` slots starting at running coordinate `cur` takes
//!   `(cur, cur + r, cur + c)` for `r in 0..merged_h`, `c in 0..=merged_w` and
//!   advances `cur += max(merged_h, merged_w + 1)`; text tokens (including
//!   `<image_start>` and `<image_end>`) take `(cur, cur, cur)` and advance by `1`.
//!   Engram validity is zeroed across vision special tokens via
//!   [`blocks::engram::mask_engram_valid`].

use std::fmt;
use std::path::Path;

use blocks::engram::{mask_engram_valid, EngramError};
use blocks::gguf::{inspect_mmproj_gguf, GgmlType, GgufFile, GgufTensorInfo};
use metal::nn::ggml_linear::{
    encode_ggml_linear, GgmlLinearScratch, GgmlLinearShape, GgmlWeight, GgmlWeightFormat,
};
use metal::nn::loop_ops::{encode_bf16_matmul_f32, encode_f32_matmul_row};
use metal::nn::mla::{build_interleaved_mrope_selector, DEFAULT_TRAILING_MROPE_SECTION_64};
use metal::nn::{
    encode_add, encode_q8_matmul, encode_rmsnorm, encode_vision_bias, encode_vision_gelu,
    encode_vision_layer_norm, encode_vision_segment_attention, Buffer, Device, Encoder, GpuError,
    VisionAttentionShape, VisionBiasShape, VisionError as MetalVisionError, VisionNormShape,
    Q8_MMA_KERNEL, Q8_ROW_KERNEL, Q8_SKINNY_KERNEL, RMSNORM_KERNEL, VISION_BIAS_KERNEL,
    VISION_GELU_EXACT_KERNEL, VISION_GELU_TANH_KERNEL, VISION_LAYER_NORM_KERNEL,
    VISION_SEG_ATTENTION_KERNEL,
};
use sha2::{Digest, Sha256};

use crate::chat::{
    Hy4ImagePlaceholderGrid, TOK_IMAGE_END, TOK_IMAGE_NEWLINE, TOK_IMAGE_PAD, TOK_IMAGE_START,
    TOK_VIDEO_END, TOK_VIDEO_PAD, TOK_VIDEO_START,
};
use crate::config::{Hy4Config, Hy4VisionConfig, QUANT_GROUP};
use crate::weights::{
    dequantize_ggml_q8_0_to_f32, ggml_type_to_weight_format, map_gguf_shard_zero_copy,
    read_gguf_tensor_f32_from_path, read_gguf_tensor_raw_from_path, Dtype, Hy4Weights, Linear2d,
    Linear2dWithBias, MappedHy4VisionWeights, QuantBits, TensorMeta, WeightsError,
};
use crate::Hy4Tokenizer;

/// Default minimum image pixel budget (`processor_config.json`: `64 * 64`).
pub const DEFAULT_MIN_PIXELS: usize = 4_096;

/// Default maximum image pixel budget (`processor_config.json`: `2048 * 2048`).
pub const DEFAULT_MAX_PIXELS: usize = 4_194_304;

/// Maximum permitted image aspect ratio (`max(h, w) / min(h, w)`).
pub const MAX_ASPECT_RATIO: f64 = 200.0;

/// Default `Hy4-flash` special vision token IDs (`config.json`).
pub const DEFAULT_IMAGE_START_TOKEN_ID: u32 = 120_118;
pub const DEFAULT_IMAGE_END_TOKEN_ID: u32 = 120_119;
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 120_120;
pub const DEFAULT_IMAGE_NEWLINE_TOKEN_ID: u32 = 120_121;

/// Kernel manifest required by [`Hy4VisionEncoder`] on a Metal [`Device`].
pub const HY4_VISION_KERNELS: &[&str] = &[
    VISION_LAYER_NORM_KERNEL,
    VISION_BIAS_KERNEL,
    VISION_GELU_TANH_KERNEL,
    VISION_GELU_EXACT_KERNEL,
    VISION_SEG_ATTENTION_KERNEL,
    "vision_seg_attention_mma_d72",
    RMSNORM_KERNEL,
    "add",
    "add_vec4",
    Q8_ROW_KERNEL,
    Q8_SKINNY_KERNEL,
    Q8_MMA_KERNEL,
    "bf16_matmul_row_f32",
    "bf16_matmul_tile_f32",
    "f32_matmul_row",
];

/// Errors produced by `hy_v4_flash` vision preprocessing, weight loading,
/// encoder execution, 3D MRoPE planning, or Engram masking.
#[derive(Debug)]
pub enum VisionError {
    /// Invalid image dimensions, channel count, aspect ratio, or pixel buffer.
    InvalidInput(String),
    /// Invalid or corrupt vision checkpoint weights or geometry.
    InvalidWeights(String),
    /// Invalid prompt token stream, image span alignment, or Engram mask shape.
    InvalidSequence(String),
    /// Underlying safetensors weight loading error.
    Weights(WeightsError),
    /// Metal GPU or kernel dispatch failure.
    Gpu(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason) => write!(formatter, "invalid vision input: {reason}"),
            Self::InvalidWeights(reason) => write!(formatter, "invalid vision weights: {reason}"),
            Self::InvalidSequence(reason) => {
                write!(formatter, "invalid vision token sequence: {reason}")
            }
            Self::Weights(err) => fmt::Display::fmt(err, formatter),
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

impl From<EngramError> for VisionError {
    fn from(value: EngramError) -> Self {
        Self::InvalidSequence(value.to_string())
    }
}

// ---------------------------------------------------------------------------
// 1. Image Geometry, Smart Resize & RGB Patch Preprocessing
// ---------------------------------------------------------------------------

/// Validated spatial grid geometry for one prepared `Hy4-flash` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Hy4ImageGrid {
    /// Resized image height in pixels (positive multiple of `patch_size * spatial_merge_size`).
    pub height: usize,
    /// Resized image width in pixels (positive multiple of `patch_size * spatial_merge_size`).
    pub width: usize,
    /// Unmerged ViT patch rows (`height / patch_size`).
    pub grid_h: usize,
    /// Unmerged ViT patch columns (`width / patch_size`).
    pub grid_w: usize,
    /// Merged visual rows (`grid_h / spatial_merge_size`).
    pub merged_h: usize,
    /// Merged visual columns (`grid_w / spatial_merge_size`).
    pub merged_w: usize,
    /// ViT patch edge in pixels (`16`).
    pub patch_size: usize,
    /// Spatial merge factor (`2`).
    pub spatial_merge_size: usize,
}

impl Hy4ImageGrid {
    /// Construct and validate a grid from aligned pixel dimensions `(height, width)`.
    pub fn from_pixel_size(
        config: &Hy4VisionConfig,
        height: usize,
        width: usize,
    ) -> Result<Self, VisionError> {
        let patch_size = config.patch_size;
        let merge = config.spatial_merge_size;
        if patch_size == 0 || merge == 0 {
            return Err(VisionError::InvalidWeights(
                "patch_size and spatial_merge_size must be non-zero".to_string(),
            ));
        }
        let factor = patch_size
            .checked_mul(merge)
            .ok_or_else(|| VisionError::InvalidWeights("patch factor overflow".to_string()))?;
        if height == 0 || width == 0 {
            return Err(VisionError::InvalidInput(
                "image height and width must be positive".to_string(),
            ));
        }
        if !height.is_multiple_of(factor) || !width.is_multiple_of(factor) {
            return Err(VisionError::InvalidInput(format!(
                "image dimensions {height}x{width} must be multiples of patch_size*spatial_merge_size ({factor})"
            )));
        }
        let grid_h = height / patch_size;
        let grid_w = width / patch_size;
        let merged_h = grid_h / merge;
        let merged_w = grid_w / merge;
        let num_patches = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| VisionError::InvalidInput("patch count overflow".to_string()))?;
        if let Some(max_seq) = config.max_vit_seq_len {
            if num_patches > max_seq {
                return Err(VisionError::InvalidInput(format!(
                    "image patch count {num_patches} exceeds max_vit_seq_len {max_seq}"
                )));
            }
        }
        let visual_tokens = merged_h
            .checked_mul(merged_w + 1)
            .ok_or_else(|| VisionError::InvalidInput("visual token count overflow".to_string()))?;
        if let Some(max_tok) = config.img_max_token_num {
            if visual_tokens > max_tok {
                return Err(VisionError::InvalidInput(format!(
                    "image visual token count {visual_tokens} exceeds img_max_token_num {max_tok}"
                )));
            }
        }
        Ok(Self {
            height,
            width,
            grid_h,
            grid_w,
            merged_h,
            merged_w,
            patch_size,
            spatial_merge_size: merge,
        })
    }

    /// Construct a grid directly from merged dimensions `(merged_h, merged_w)` (useful for
    /// 3D MRoPE planning without constructing a full image).
    pub fn from_merged_size(
        merged_h: usize,
        merged_w: usize,
        patch_size: usize,
        spatial_merge_size: usize,
    ) -> Result<Self, VisionError> {
        if merged_h == 0 || merged_w == 0 || patch_size == 0 || spatial_merge_size == 0 {
            return Err(VisionError::InvalidInput(
                "merged grid dimensions, patch_size, and spatial_merge_size must be positive"
                    .to_string(),
            ));
        }
        let grid_h = merged_h
            .checked_mul(spatial_merge_size)
            .ok_or_else(|| VisionError::InvalidInput("grid_h overflow".to_string()))?;
        let grid_w = merged_w
            .checked_mul(spatial_merge_size)
            .ok_or_else(|| VisionError::InvalidInput("grid_w overflow".to_string()))?;
        let height = grid_h
            .checked_mul(patch_size)
            .ok_or_else(|| VisionError::InvalidInput("height overflow".to_string()))?;
        let width = grid_w
            .checked_mul(patch_size)
            .ok_or_else(|| VisionError::InvalidInput("width overflow".to_string()))?;
        Ok(Self {
            height,
            width,
            grid_h,
            grid_w,
            merged_h,
            merged_w,
            patch_size,
            spatial_merge_size,
        })
    }

    /// Total unmerged ViT patch rows (`grid_h * grid_w`).
    pub const fn num_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    /// Total merged spatial cells before newline insertion (`merged_h * merged_w`).
    pub const fn merged_cells(&self) -> usize {
        self.merged_h * self.merged_w
    }

    /// Total visual embeddings emitted to the language model (`merged_h * (merged_w + 1)`),
    /// including one trailing `image_newline` row per merged row.
    pub const fn visual_token_count(&self) -> usize {
        self.merged_h * (self.merged_w + 1)
    }

    /// Convert to [`Hy4ImagePlaceholderGrid`] for chat-template placeholder expansion.
    pub const fn placeholder_grid(&self) -> Hy4ImagePlaceholderGrid {
        Hy4ImagePlaceholderGrid {
            merged_height: self.merged_h,
            merged_width: self.merged_w,
            include_newline: true,
        }
    }
}

/// Compute target `(out_height, out_width)` aligned to `factor` (`32`), matching
/// `transformers` `image_processing_pil_hy_v4_vl.smart_resize`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), VisionError> {
    if height == 0 || width == 0 {
        return Err(VisionError::InvalidInput(
            "image height and width must be positive".to_string(),
        ));
    }
    if factor == 0 {
        return Err(VisionError::InvalidInput(
            "resize factor must be positive".to_string(),
        ));
    }
    if min_pixels == 0 || max_pixels == 0 || min_pixels > max_pixels {
        return Err(VisionError::InvalidInput(format!(
            "invalid pixel bounds min_pixels={min_pixels}, max_pixels={max_pixels}"
        )));
    }
    let long_side = height.max(width) as f64;
    let short_side = height.min(width) as f64;
    if long_side / short_side > MAX_ASPECT_RATIO {
        return Err(VisionError::InvalidInput(format!(
            "image {width}x{height} exceeds maximum aspect ratio {MAX_ASPECT_RATIO}"
        )));
    }
    let f = factor as f64;
    let h_f = height as f64;
    let w_f = width as f64;

    let mut h_bar = ((h_f / f).round_ties_even().max(0.0) as usize).saturating_mul(factor);
    let mut w_bar = ((w_f / f).round_ties_even().max(0.0) as usize).saturating_mul(factor);

    let area = (h_bar as u128) * (w_bar as u128);
    if area > max_pixels as u128 {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = (((h_f / beta / f).floor() as usize) * factor).max(factor);
        w_bar = (((w_f / beta / f).floor() as usize) * factor).max(factor);
    } else if area < min_pixels as u128 {
        let beta = ((min_pixels as f64) / (h_f * w_f)).sqrt();
        h_bar = (((h_f * beta / f).ceil() as usize) * factor).max(factor);
        w_bar = (((w_f * beta / f).ceil() as usize) * factor).max(factor);
    }

    if h_bar == 0 || w_bar == 0 {
        return Err(VisionError::InvalidInput(format!(
            "smart_resize produced degenerate size {h_bar}x{w_bar} for {height}x{width}"
        )));
    }
    Ok((h_bar, w_bar))
}

/// Prepared, normalized raster patch tensor ready for [`Hy4VisionEncoder`] or
/// [`Hy4VisionReference`].
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedHy4Image {
    /// Validated image and patch grid geometry.
    pub grid: Hy4ImageGrid,
    /// Channel count (`3` for RGB).
    pub num_channels: usize,
    /// Flattened raster patches `[num_patches, num_channels * patch_size * patch_size]`
    /// in `(C, dy, dx)` element order, normalized as `(pixel / 255.0 - 0.5) / 0.5`.
    pub patches_f32: Vec<f32>,
    /// Deterministic SHA-256 digest of the resized RGB payload and grid geometry.
    pub digest: [u8; 32],
}

impl PreparedHy4Image {
    /// Flattened patch input width (`num_channels * patch_size * patch_size`, `768` for SigLIP2).
    pub const fn patch_dim(&self) -> usize {
        self.num_channels * self.grid.patch_size * self.grid.patch_size
    }
}

fn patchify_rgb_u8(
    rgb: &[u8],
    grid: Hy4ImageGrid,
    num_channels: usize,
) -> Result<PreparedHy4Image, VisionError> {
    let expected_bytes = grid
        .height
        .checked_mul(grid.width)
        .and_then(|n| n.checked_mul(num_channels))
        .ok_or_else(|| VisionError::InvalidInput("RGB buffer size overflow".to_string()))?;
    if rgb.len() != expected_bytes {
        return Err(VisionError::InvalidInput(format!(
            "RGB buffer length {} disagrees with {}x{}x{} ({expected_bytes})",
            rgb.len(),
            grid.height,
            grid.width,
            num_channels
        )));
    }

    let p = grid.patch_size;
    let patch_area = p * p;
    let patch_dim = num_channels * patch_area;
    let num_patches = grid.num_patches();
    let mut patches_f32 = vec![0.0f32; num_patches * patch_dim];

    for py in 0..grid.grid_h {
        for px in 0..grid.grid_w {
            let pidx = py * grid.grid_w + px;
            let dst = &mut patches_f32[pidx * patch_dim..(pidx + 1) * patch_dim];
            for dy in 0..p {
                let row_base = (py * p + dy) * grid.width + px * p;
                for dx in 0..p {
                    let px_base = (row_base + dx) * num_channels;
                    for ch in 0..num_channels {
                        let v = f32::from(rgb[px_base + ch]) * (1.0f32 / 255.0f32);
                        dst[ch * patch_area + dy * p + dx] = (v - 0.5f32) / 0.5f32;
                    }
                }
            }
        }
    }

    let mut hasher = Sha256::new();
    hasher.update((grid.height as u32).to_le_bytes());
    hasher.update((grid.width as u32).to_le_bytes());
    hasher.update((num_channels as u32).to_le_bytes());
    hasher.update(rgb);
    let digest: [u8; 32] = hasher.finalize().into();

    Ok(PreparedHy4Image {
        grid,
        num_channels,
        patches_f32,
        digest,
    })
}

/// Validate, `smart_resize`, bicubic-resample (Pillow-exact via [`vision::resample`]),
/// normalize, and patchify an interleaved RGB `u8` buffer.
pub fn prepare_rgb_image(
    config: &Hy4VisionConfig,
    rgb: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<PreparedHy4Image, VisionError> {
    if channels != config.num_channels {
        return Err(VisionError::InvalidInput(format!(
            "unsupported channel count {channels}, expected {}",
            config.num_channels
        )));
    }
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidInput(
            "image width and height must be positive".to_string(),
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
        .ok_or_else(|| VisionError::InvalidInput("image pixel count overflow".to_string()))?;
    if rgb.len() != expected {
        return Err(VisionError::InvalidInput(format!(
            "RGB buffer length {} disagrees with {width}x{height}x{channels} ({expected})",
            rgb.len()
        )));
    }
    let factor = config
        .patch_size
        .checked_mul(config.spatial_merge_size)
        .ok_or_else(|| VisionError::InvalidWeights("patch factor overflow".to_string()))?;
    let (out_h, out_w) = smart_resize(height, width, factor, min_pixels, max_pixels)?;
    let grid = Hy4ImageGrid::from_pixel_size(config, out_h, out_w)?;

    let src_w = u32::try_from(width)
        .map_err(|_| VisionError::InvalidInput("image width exceeds u32".to_string()))?;
    let src_h = u32::try_from(height)
        .map_err(|_| VisionError::InvalidInput("image height exceeds u32".to_string()))?;
    let dst_w = u32::try_from(out_w)
        .map_err(|_| VisionError::InvalidInput("resized width exceeds u32".to_string()))?;
    let dst_h = u32::try_from(out_h)
        .map_err(|_| VisionError::InvalidInput("resized height exceeds u32".to_string()))?;

    let resized = vision::resample::resample_bicubic(rgb, src_w, src_h, channels, dst_w, dst_h)
        .map_err(|err| VisionError::InvalidInput(format!("bicubic resize failed: {err}")))?;
    patchify_rgb_u8(&resized, grid, channels)
}

/// Validate and patchify an already factor-aligned interleaved RGB `u8` buffer
/// without resampling (used by isolated parity tests and pre-resized callers).
pub fn prepare_aligned_rgb_image(
    config: &Hy4VisionConfig,
    rgb: &[u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<PreparedHy4Image, VisionError> {
    if channels != config.num_channels {
        return Err(VisionError::InvalidInput(format!(
            "unsupported channel count {channels}, expected {}",
            config.num_channels
        )));
    }
    let grid = Hy4ImageGrid::from_pixel_size(config, height, width)?;
    patchify_rgb_u8(rgb, grid, channels)
}

/// Decode compressed image bytes (PNG/JPEG/BMP/GIF/WebP) via [`vision::decode`]
/// and prepare them for `Hy4-flash`.
pub fn prepare_encoded_image(
    config: &Hy4VisionConfig,
    encoded_bytes: &[u8],
    min_pixels: usize,
    max_pixels: usize,
) -> Result<PreparedHy4Image, VisionError> {
    let (w, h, rgb) = vision::decode::decode_to_rgb(encoded_bytes)
        .map_err(|err| VisionError::InvalidInput(format!("image decode failed: {err}")))?;
    prepare_rgb_image(
        config, &rgb, w as usize, h as usize, 3, min_pixels, max_pixels,
    )
}

// ---------------------------------------------------------------------------
// 2. Bilinear Position Embedding Interpolation & Weight Canonicalization
// ---------------------------------------------------------------------------

/// Resolve `(has_cls_slot, grid_edge)` for `position_embedding` with `pos_rows` rows.
///
/// Real `Hy4-flash` checkpoints store `16385 = 128 * 128 + 1` rows where row `0`
/// is an unused CLS slot and rows `1..=16384` form the `128x128` 2D grid.
/// Square tables without a leading CLS slot (`edge^2`) are also supported.
pub fn resolve_position_grid_layout(pos_rows: usize) -> Result<(bool, usize), VisionError> {
    if pos_rows == 0 {
        return Err(VisionError::InvalidWeights(
            "position_embedding must be non-empty".to_string(),
        ));
    }
    if pos_rows >= 2 {
        let s1 = ((pos_rows - 1) as f64).sqrt().round() as usize;
        if s1 > 0 && s1.checked_mul(s1) == Some(pos_rows - 1) {
            return Ok((true, s1));
        }
    }
    let s0 = (pos_rows as f64).sqrt().round() as usize;
    if s0 > 0 && s0.checked_mul(s0) == Some(pos_rows) {
        return Ok((false, s0));
    }
    Err(VisionError::InvalidWeights(format!(
        "position_embedding row count {pos_rows} is neither edge^2 nor edge^2 + 1"
    )))
}

/// Bilinearly resample learned `position_embedding` `[pos_rows, hidden_size]`
/// to `[grid_h * grid_w, hidden_size]` matching PyTorch
/// `F.interpolate(..., scale_factor=(grid + 0.1) / edge, mode="bilinear", align_corners=False)`.
pub fn interpolate_position_embedding(
    pos_table: &[f32],
    pos_rows: usize,
    hidden_size: usize,
    grid_h: usize,
    grid_w: usize,
) -> Result<Vec<f32>, VisionError> {
    if hidden_size == 0 || grid_h == 0 || grid_w == 0 {
        return Err(VisionError::InvalidInput(
            "hidden_size, grid_h, and grid_w must be positive".to_string(),
        ));
    }
    let expected = pos_rows.checked_mul(hidden_size).ok_or_else(|| {
        VisionError::InvalidWeights("position_embedding size overflow".to_string())
    })?;
    if pos_table.len() != expected {
        return Err(VisionError::InvalidWeights(format!(
            "position_embedding length {} disagrees with {pos_rows}x{hidden_size} ({expected})",
            pos_table.len()
        )));
    }

    let (has_cls_slot, edge) = resolve_position_grid_layout(pos_rows)?;
    let grid_offset = if has_cls_slot { hidden_size } else { 0 };
    let grid_slice = &pos_table[grid_offset..];

    let sy = (1.0f64 / ((grid_h as f64 + 0.1) / edge as f64)) as f32;
    let sx = (1.0f64 / ((grid_w as f64 + 0.1) / edge as f64)) as f32;

    let mut out = vec![0.0f32; grid_h * grid_w * hidden_size];
    for y in 0..grid_h {
        let fy = (sy * (y as f32 + 0.5f32) - 0.5f32).max(0.0f32);
        let y0 = (fy as usize).min(edge - 1);
        let y1 = if y0 < edge - 1 { y0 + 1 } else { y0 };
        let ly = fy - y0 as f32;

        for x in 0..grid_w {
            let fx = (sx * (x as f32 + 0.5f32) - 0.5f32).max(0.0f32);
            let x0 = (fx as usize).min(edge - 1);
            let x1 = if x0 < edge - 1 { x0 + 1 } else { x0 };
            let lx = fx - x0 as f32;

            let r00 = &grid_slice[(y0 * edge + x0) * hidden_size..][..hidden_size];
            let r01 = &grid_slice[(y0 * edge + x1) * hidden_size..][..hidden_size];
            let r10 = &grid_slice[(y1 * edge + x0) * hidden_size..][..hidden_size];
            let r11 = &grid_slice[(y1 * edge + x1) * hidden_size..][..hidden_size];
            let dst = &mut out[(y * grid_w + x) * hidden_size..][..hidden_size];

            let om_ly = 1.0f32 - ly;
            let om_lx = 1.0f32 - lx;
            for c in 0..hidden_size {
                let top = om_lx * r00[c] + lx * r01[c];
                let bot = om_lx * r10[c] + lx * r11[c];
                dst[c] = om_ly * top + ly * bot;
            }
        }
    }
    Ok(out)
}

/// Canonicalize `patch_embedding.weight` into `[hidden_size, num_channels * patch_size * patch_size]`
/// (`[O, C, dy, dx]` order matching [`patchify_rgb_u8`]).
///
/// Accepts both HF/PyTorch `[O, C, P, P]` and MLX `[O, P, P, C]` layouts.
fn canonicalize_patch_weight_f32(
    config: &Hy4VisionConfig,
    meta: &TensorMeta,
    raw: &[f32],
) -> Result<Vec<f32>, VisionError> {
    let h = config.hidden_size;
    let c = config.num_channels;
    let p = config.patch_size;
    let expected = h * c * p * p;
    if raw.len() != expected {
        return Err(VisionError::InvalidWeights(format!(
            "patch_embedding.weight has {} elements, expected {expected}",
            raw.len()
        )));
    }
    if meta.shape == [h, c, p, p] {
        return Ok(raw.to_vec());
    }
    if meta.shape == [h, p, p, c] {
        let mut out = vec![0.0f32; expected];
        for o in 0..h {
            for dy in 0..p {
                for dx in 0..p {
                    for ch in 0..c {
                        let src = (((o * p + dy) * p + dx) * c) + ch;
                        let dst = (((o * c + ch) * p + dy) * p) + dx;
                        out[dst] = raw[src];
                    }
                }
            }
        }
        return Ok(out);
    }
    Err(VisionError::InvalidWeights(format!(
        "unsupported patch_embedding.weight shape {:?}, expected [{h}, {c}, {p}, {p}] or [{h}, {p}, {p}, {c}]",
        meta.shape
    )))
}

/// Canonicalize `perceive.proj.layers.0.weight` into `[merged_h, merge * merge * hidden]`
/// (`[O, dy, dx, C]` order matching 2x2 contiguous patch concatenation).
///
/// Accepts both MLX `[O, merge, merge, H]` (zero transpose) and HF/PyTorch `[O, H, merge, merge]`.
fn canonicalize_perceive_proj0_f32(
    config: &Hy4VisionConfig,
    meta: &TensorMeta,
    raw: &[f32],
) -> Result<Vec<f32>, VisionError> {
    let h = config.hidden_size;
    let merge = config.spatial_merge_size;
    let merged_h = config.merged_hidden_size();
    let expected = merged_h * merge * merge * h;
    if raw.len() != expected {
        return Err(VisionError::InvalidWeights(format!(
            "perceive.proj.layers.0.weight has {} elements, expected {expected}",
            raw.len()
        )));
    }
    if meta.shape == [merged_h, merge, merge, h] {
        return Ok(raw.to_vec());
    }
    if meta.shape == [merged_h, h, merge, merge] {
        let mut out = vec![0.0f32; expected];
        for o in 0..merged_h {
            for ch in 0..h {
                for dy in 0..merge {
                    for dx in 0..merge {
                        let src = (((o * h + ch) * merge + dy) * merge) + dx;
                        let dst = (((o * merge + dy) * merge + dx) * h) + ch;
                        out[dst] = raw[src];
                    }
                }
            }
        }
        return Ok(out);
    }
    Err(VisionError::InvalidWeights(format!(
        "unsupported perceive.proj.layers.0.weight shape {:?}",
        meta.shape
    )))
}

/// Reorder `[grid_h * grid_w, hidden]` into `[merged_h * merged_w, merge^2 * hidden]`
/// in `(dy, dx, c)` spatial-merge order.
fn spatial_merge_2d_f32(normed: &[f32], grid: &Hy4ImageGrid, hidden_size: usize) -> Vec<f32> {
    let merge = grid.spatial_merge_size;
    let merged_hidden = merge * merge * hidden_size;
    let mut out = vec![0.0f32; grid.merged_cells() * merged_hidden];
    for oy in 0..grid.merged_h {
        for ox in 0..grid.merged_w {
            let cell = oy * grid.merged_w + ox;
            let dst_cell = &mut out[cell * merged_hidden..(cell + 1) * merged_hidden];
            for dy in 0..merge {
                for dx in 0..merge {
                    let src_patch = (oy * merge + dy) * grid.grid_w + (ox * merge + dx);
                    let src = &normed[src_patch * hidden_size..(src_patch + 1) * hidden_size];
                    let slot = dy * merge + dx;
                    dst_cell[slot * hidden_size..(slot + 1) * hidden_size].copy_from_slice(src);
                }
            }
        }
    }
    out
}

/// Scatter `[merged_h * merged_w, out_hidden]` visual cells and `image_newline [out_hidden]`
/// into `[merged_h * (merged_w + 1), out_hidden]` row-major output embeddings.
fn insert_image_newlines_f32(
    cells: &[f32],
    image_newline: &[f32],
    merged_h: usize,
    merged_w: usize,
    out_hidden: usize,
) -> Vec<f32> {
    let row_stride = merged_w + 1;
    let mut out = vec![0.0f32; merged_h * row_stride * out_hidden];
    for r in 0..merged_h {
        let src_row_start = r * merged_w * out_hidden;
        let dst_row_start = r * row_stride * out_hidden;
        out[dst_row_start..dst_row_start + merged_w * out_hidden]
            .copy_from_slice(&cells[src_row_start..src_row_start + merged_w * out_hidden]);
        let nl_dst = dst_row_start + merged_w * out_hidden;
        out[nl_dst..nl_dst + out_hidden].copy_from_slice(image_newline);
    }
    out
}

// ---------------------------------------------------------------------------
// 3. Independent FP64-Accumulated CPU Reference (`Hy4VisionReference`)
// ---------------------------------------------------------------------------

/// Abramowitz & Stegun 7.1.26 `erf(x)` (max abs error `1.5e-7`), matching Metal `vision_erf`.
#[inline]
pub fn erf_f64(value: f64) -> f64 {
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

/// Exact-erf GELU used by `perceive.proj`: `0.5 * x * (1 + erf(x / sqrt(2)))`.
#[inline]
pub fn gelu_exact_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2))
}

/// Tanh-approximate GELU used by the SigLIP2 ViT MLP:
/// `0.5 * x * (1 + tanh(clamp(sqrt(2/pi) * (x + 0.044715 * x^3), -10, 10)))`.
#[inline]
pub fn gelu_tanh_f64(x: f64) -> f64 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let z = (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).clamp(-10.0, 10.0);
    0.5 * x * (1.0 + z.tanh())
}

fn ref_layer_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    width: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    let eps64 = f64::from(eps);
    for r in 0..rows {
        let src = &x[r * width..(r + 1) * width];
        let dst = &mut out[r * width..(r + 1) * width];
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
        let var = src
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / width as f64;
        let inv = 1.0 / (var + eps64).sqrt();
        for c in 0..width {
            dst[c] = ((f64::from(src[c]) - mean) * inv * f64::from(weight[c]) + f64::from(bias[c]))
                as f32;
        }
    }
    out
}

fn ref_rms_norm(x: &[f32], weight: &[f32], rows: usize, width: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    let eps64 = f64::from(eps);
    for r in 0..rows {
        let src = &x[r * width..(r + 1) * width];
        let dst = &mut out[r * width..(r + 1) * width];
        let sq = src
            .iter()
            .map(|&v| {
                let vf = f64::from(v);
                vf * vf
            })
            .sum::<f64>()
            / width as f64;
        let inv = 1.0 / (sq + eps64).sqrt();
        for c in 0..width {
            dst[c] = (f64::from(src[c]) * inv * f64::from(weight[c])) as f32;
        }
    }
    out
}

fn ref_linear(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_features];
    for r in 0..rows {
        let xr = &x[r * in_features..(r + 1) * in_features];
        let or = &mut out[r * out_features..(r + 1) * out_features];
        for o in 0..out_features {
            let wr = &weight[o * in_features..(o + 1) * in_features];
            let mut acc = 0.0f64;
            for k in 0..in_features {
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
            for (j, score_slot) in scores.iter_mut().enumerate() {
                let kj = &k[(j * heads + h) * head_dim..][..head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(qr[d]) * f64::from(kj[d]);
                }
                let s = dot * scale;
                *score_slot = s;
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

/// Host FP32 weights for one SigLIP2 transformer layer.
#[derive(Debug, Clone)]
pub struct Hy4VisionLayerCpuWeights {
    pub input_ln_weight: Vec<f32>,
    pub input_ln_bias: Vec<f32>,
    pub post_attn_ln_weight: Vec<f32>,
    pub post_attn_ln_bias: Vec<f32>,
    pub q_weight: Vec<f32>,
    pub q_bias: Option<Vec<f32>>,
    pub k_weight: Vec<f32>,
    pub k_bias: Option<Vec<f32>>,
    pub v_weight: Vec<f32>,
    pub v_bias: Option<Vec<f32>>,
    pub o_weight: Vec<f32>,
    pub o_bias: Option<Vec<f32>>,
    pub fc1_weight: Vec<f32>,
    pub fc1_bias: Option<Vec<f32>>,
    pub fc2_weight: Vec<f32>,
    pub fc2_bias: Option<Vec<f32>>,
}

/// Optional layer-by-layer trace produced by [`Hy4VisionReference::forward_with_trace`].
#[derive(Debug, Clone)]
pub struct Hy4VisionTrace {
    /// Post-patch + position embedding `[num_patches, hidden_size]`.
    pub after_embeddings: Vec<f32>,
    /// Residual stream `[num_patches, hidden_size]` after each ViT layer `0..num_hidden_layers`.
    pub after_layers: Vec<Vec<f32>>,
    /// Final visual embeddings `[merged_h * (merged_w + 1), out_hidden_size]`.
    pub output: Vec<f32>,
}

/// Independent FP64-accumulated CPU reference evaluator for `Hy4-flash` SigLIP2 + Perceive.
#[derive(Debug, Clone)]
pub struct Hy4VisionReference {
    pub config: Hy4VisionConfig,
    /// Canonical `[hidden_size, num_channels * patch_size * patch_size]` patch projection.
    pub patch_weight: Vec<f32>,
    pub patch_bias: Option<Vec<f32>>,
    /// Dequantized `[pos_rows, hidden_size]` position table.
    pub pos_table: Vec<f32>,
    pub pos_rows: usize,
    pub layers: Vec<Hy4VisionLayerCpuWeights>,
    pub perceive_norm: Option<Vec<f32>>,
    /// Canonical `[merged_hidden, merge * merge * hidden]` (`[O, dy, dx, C]`).
    pub perceive_proj0_weight: Vec<f32>,
    pub perceive_proj0_bias: Option<Vec<f32>>,
    /// `[out_hidden, merged_hidden]`.
    pub perceive_proj2_weight: Vec<f32>,
    pub perceive_proj2_bias: Option<Vec<f32>>,
    /// `[out_hidden]` row-end embedding.
    pub image_newline: Vec<f32>,
}

/// Alias for [`Hy4VisionReference`] matching the CPU vision tower naming convention.
pub type Hy4CpuVisionTower = Hy4VisionReference;

fn gguf_req_mmproj_tensor<'a>(
    file: &'a GgufFile,
    name: &str,
) -> Result<&'a GgufTensorInfo, VisionError> {
    file.tensor(name)
        .ok_or_else(|| VisionError::InvalidWeights(format!("mmproj missing tensor '{name}'")))
}

fn read_mmproj_linear_2d_f32(
    path: &Path,
    info: &GgufTensorInfo,
    expected_out: usize,
    expected_in: usize,
) -> Result<Vec<f32>, VisionError> {
    let expected_dims = [expected_in as u64, expected_out as u64];
    if info.dims.as_slice() != expected_dims {
        return Err(VisionError::InvalidWeights(format!(
            "mmproj tensor '{}' dims {:?} != expected {expected_dims:?}",
            info.name, info.dims
        )));
    }
    match info.ggml_type {
        GgmlType::F32 | GgmlType::Bf16 | GgmlType::F16 => {
            Ok(read_gguf_tensor_f32_from_path(path, info)?)
        }
        GgmlType::Q8_0 => {
            let raw = read_gguf_tensor_raw_from_path(path, info)?;
            Ok(dequantize_ggml_q8_0_to_f32(
                &raw,
                expected_out * expected_in,
                &info.name,
            )?)
        }
        other => Err(VisionError::InvalidWeights(format!(
            "mmproj tensor '{}' has unsupported dtype {other}",
            info.name
        ))),
    }
}

fn reorder_perceive_proj0_oihw_to_ohwi(
    config: &Hy4VisionConfig,
    raw: &[f32],
) -> Result<Vec<f32>, VisionError> {
    let h = config.hidden_size;
    let merge = config.spatial_merge_size;
    let merged_h = config.merged_hidden_size();
    let expected = merged_h * merge * merge * h;
    if raw.len() != expected {
        return Err(VisionError::InvalidWeights(format!(
            "mm.0.weight has {} elements, expected {expected}",
            raw.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    for o in 0..merged_h {
        for ch in 0..h {
            for dy in 0..merge {
                for dx in 0..merge {
                    let src = (((o * h + ch) * merge + dy) * merge) + dx;
                    let dst = (((o * merge + dy) * merge + dx) * h) + ch;
                    out[dst] = raw[src];
                }
            }
        }
    }
    Ok(out)
}

fn read_optional_f32(
    weights: &Hy4Weights,
    meta: &Option<TensorMeta>,
) -> Result<Option<Vec<f32>>, VisionError> {
    match meta {
        Some(m) => Ok(Some(weights.read_f32(m)?)),
        None => Ok(None),
    }
}

impl Hy4VisionReference {
    /// Load and dequantize all `vision_tower.*` weights into host FP32 buffers.
    pub fn from_weights(
        config: Hy4VisionConfig,
        weights: &Hy4Weights,
        mapped: &MappedHy4VisionWeights,
    ) -> Result<Self, VisionError> {
        let patch_raw = weights.read_f32(&mapped.patch_embedding_weight)?;
        let patch_weight =
            canonicalize_patch_weight_f32(&config, &mapped.patch_embedding_weight, &patch_raw)?;
        let patch_bias = read_optional_f32(weights, &mapped.patch_embedding_bias)?;

        let (pos_rows, pos_cols) = mapped.position_embedding.shape();
        if pos_cols != config.hidden_size {
            return Err(VisionError::InvalidWeights(format!(
                "position_embedding width {pos_cols} disagrees with hidden_size {}",
                config.hidden_size
            )));
        }
        resolve_position_grid_layout(pos_rows)?;
        let pos_table = weights.read_linear_2d_f32(&mapped.position_embedding)?;

        if mapped.layers.len() != config.num_hidden_layers {
            return Err(VisionError::InvalidWeights(format!(
                "mapped vision layers {} disagrees with config num_hidden_layers {}",
                mapped.layers.len(),
                config.num_hidden_layers
            )));
        }
        let mut layers = Vec::with_capacity(mapped.layers.len());
        for layer in &mapped.layers {
            layers.push(Hy4VisionLayerCpuWeights {
                input_ln_weight: weights.read_f32(&layer.input_layernorm_weight)?,
                input_ln_bias: weights.read_f32(&layer.input_layernorm_bias)?,
                post_attn_ln_weight: weights.read_f32(&layer.post_attention_layernorm_weight)?,
                post_attn_ln_bias: weights.read_f32(&layer.post_attention_layernorm_bias)?,
                q_weight: weights.read_linear_2d_f32(&layer.q_proj.weight)?,
                q_bias: read_optional_f32(weights, &layer.q_proj.bias)?,
                k_weight: weights.read_linear_2d_f32(&layer.k_proj.weight)?,
                k_bias: read_optional_f32(weights, &layer.k_proj.bias)?,
                v_weight: weights.read_linear_2d_f32(&layer.v_proj.weight)?,
                v_bias: read_optional_f32(weights, &layer.v_proj.bias)?,
                o_weight: weights.read_linear_2d_f32(&layer.o_proj.weight)?,
                o_bias: read_optional_f32(weights, &layer.o_proj.bias)?,
                fc1_weight: weights.read_linear_2d_f32(&layer.dense_h_to_4h.weight)?,
                fc1_bias: read_optional_f32(weights, &layer.dense_h_to_4h.bias)?,
                fc2_weight: weights.read_linear_2d_f32(&layer.dense_4h_to_h.weight)?,
                fc2_bias: read_optional_f32(weights, &layer.dense_4h_to_h.bias)?,
            });
        }

        let perceive_norm = read_optional_f32(weights, &mapped.perceive.norm)?;
        let proj0_raw = weights.read_f32(&mapped.perceive.proj_0_weight)?;
        let perceive_proj0_weight =
            canonicalize_perceive_proj0_f32(&config, &mapped.perceive.proj_0_weight, &proj0_raw)?;
        let perceive_proj0_bias = read_optional_f32(weights, &mapped.perceive.proj_0_bias)?;
        let perceive_proj2_weight = weights.read_f32(&mapped.perceive.proj_2_weight)?;
        let perceive_proj2_bias = read_optional_f32(weights, &mapped.perceive.proj_2_bias)?;
        let image_newline = weights.read_f32(&mapped.perceive.image_newline)?;

        Ok(Self {
            config,
            patch_weight,
            patch_bias,
            pos_table,
            pos_rows,
            layers,
            perceive_norm,
            perceive_proj0_weight,
            perceive_proj0_bias,
            perceive_proj2_weight,
            perceive_proj2_bias,
            image_newline,
        })
    }

    /// Load and dequantize a `mmproj-Hy4.1-flash-{BF16,Q8_0}.gguf` checkpoint into host FP32
    /// buffers for exact FP64-accumulated CPU reference evaluation.
    ///
    /// Handles pre-stripped `[hidden, 16384]` `v.position_embd.weight` (no CLS row 0 skip)
    /// and unaligned `GgmlType::F16` `v.blk.*.ffn_down.weight` in `Q8_0` `mmproj` files.
    pub fn from_mmproj_gguf(
        path: impl AsRef<Path>,
        expected_out_hidden: usize,
    ) -> Result<Self, VisionError> {
        let path = path.as_ref();
        let meta = inspect_mmproj_gguf(path)
            .map_err(|err| VisionError::InvalidWeights(format!("mmproj header invalid: {err}")))?;
        let file = GgufFile::open(path)
            .map_err(|err| VisionError::InvalidWeights(format!("mmproj open failed: {err}")))?;
        let config = Hy4VisionConfig::from_mmproj_gguf(&file, &meta, expected_out_hidden)
            .map_err(|err| VisionError::InvalidWeights(err.to_string()))?;

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let p = config.patch_size;
        let c = config.num_channels;
        let merge = config.spatial_merge_size;
        let merged_h = config.merged_hidden_size();
        let out_h = config.out_hidden_size;

        let patch_info = gguf_req_mmproj_tensor(&file, "v.patch_embd.weight")?;
        if patch_info.dims.as_slice() != [p as u64, p as u64, c as u64, h as u64] {
            return Err(VisionError::InvalidWeights(format!(
                "v.patch_embd.weight dims {:?} != [{p}, {p}, {c}, {h}]",
                patch_info.dims
            )));
        }
        let patch_weight = read_gguf_tensor_f32_from_path(path, patch_info)?;
        let patch_bias = match file.tensor("v.patch_embd.bias") {
            Some(b) => Some(read_gguf_tensor_f32_from_path(path, b)?),
            None => None,
        };

        let pos_info = gguf_req_mmproj_tensor(&file, "v.position_embd.weight")?;
        if pos_info.dims.len() != 2 || pos_info.dims[0] != h as u64 {
            return Err(VisionError::InvalidWeights(format!(
                "v.position_embd.weight dims {:?} disagrees with hidden_size {h}",
                pos_info.dims
            )));
        }
        let pos_rows = pos_info.dims[1] as usize;
        resolve_position_grid_layout(pos_rows)?;
        let pos_table = read_gguf_tensor_f32_from_path(path, pos_info)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let read_vec = |suffix: &str, expected: usize| -> Result<Vec<f32>, VisionError> {
                let name = format!("v.blk.{l}.{suffix}");
                let t = gguf_req_mmproj_tensor(&file, &name)?;
                if t.dims.as_slice() != [expected as u64] {
                    return Err(VisionError::InvalidWeights(format!(
                        "{name} dims {:?} != [{expected}]",
                        t.dims
                    )));
                }
                Ok(read_gguf_tensor_f32_from_path(path, t)?)
            };
            let read_opt_vec =
                |suffix: &str, expected: usize| -> Result<Option<Vec<f32>>, VisionError> {
                    let name = format!("v.blk.{l}.{suffix}");
                    match file.tensor(&name) {
                        Some(t) => {
                            if t.dims.as_slice() != [expected as u64] {
                                return Err(VisionError::InvalidWeights(format!(
                                    "{name} dims {:?} != [{expected}]",
                                    t.dims
                                )));
                            }
                            Ok(Some(read_gguf_tensor_f32_from_path(path, t)?))
                        }
                        None => Ok(None),
                    }
                };
            let read_mat =
                |suffix: &str, out_f: usize, in_f: usize| -> Result<Vec<f32>, VisionError> {
                    let name = format!("v.blk.{l}.{suffix}");
                    let t = gguf_req_mmproj_tensor(&file, &name)?;
                    read_mmproj_linear_2d_f32(path, t, out_f, in_f)
                };

            layers.push(Hy4VisionLayerCpuWeights {
                input_ln_weight: read_vec("ln1.weight", h)?,
                input_ln_bias: read_vec("ln1.bias", h)?,
                post_attn_ln_weight: read_vec("ln2.weight", h)?,
                post_attn_ln_bias: read_vec("ln2.bias", h)?,
                q_weight: read_mat("attn_q.weight", h, h)?,
                q_bias: read_opt_vec("attn_q.bias", h)?,
                k_weight: read_mat("attn_k.weight", h, h)?,
                k_bias: read_opt_vec("attn_k.bias", h)?,
                v_weight: read_mat("attn_v.weight", h, h)?,
                v_bias: read_opt_vec("attn_v.bias", h)?,
                o_weight: read_mat("attn_out.weight", h, h)?,
                o_bias: read_opt_vec("attn_out.bias", h)?,
                fc1_weight: read_mat("ffn_up.weight", inter, h)?,
                fc1_bias: read_opt_vec("ffn_up.bias", inter)?,
                fc2_weight: read_mat("ffn_down.weight", h, inter)?,
                fc2_bias: read_opt_vec("ffn_down.bias", h)?,
            });
        }

        let perceive_norm = match file.tensor("mm.pre_norm.weight") {
            Some(t) => Some(read_gguf_tensor_f32_from_path(path, t)?),
            None => None,
        };
        let mm0_info = gguf_req_mmproj_tensor(&file, "mm.0.weight")?;
        if mm0_info.dims.as_slice() != [merge as u64, merge as u64, h as u64, merged_h as u64] {
            return Err(VisionError::InvalidWeights(format!(
                "mm.0.weight dims {:?} != [{merge}, {merge}, {h}, {merged_h}]",
                mm0_info.dims
            )));
        }
        let mm0_raw = read_gguf_tensor_f32_from_path(path, mm0_info)?;
        let perceive_proj0_weight = reorder_perceive_proj0_oihw_to_ohwi(&config, &mm0_raw)?;
        let perceive_proj0_bias = match file.tensor("mm.0.bias") {
            Some(b) => Some(read_gguf_tensor_f32_from_path(path, b)?),
            None => None,
        };

        let mm2_info = gguf_req_mmproj_tensor(&file, "mm.2.weight")?;
        let mm2_valid_4d = mm2_info.dims.as_slice() == [1, 1, merged_h as u64, out_h as u64];
        let mm2_valid_2d = mm2_info.dims.as_slice() == [merged_h as u64, out_h as u64];
        if !mm2_valid_4d && !mm2_valid_2d {
            return Err(VisionError::InvalidWeights(format!(
                "mm.2.weight dims {:?} != [1, 1, {merged_h}, {out_h}] or [{merged_h}, {out_h}]",
                mm2_info.dims
            )));
        }
        let perceive_proj2_weight = read_gguf_tensor_f32_from_path(path, mm2_info)?;
        let perceive_proj2_bias = match file.tensor("mm.2.bias") {
            Some(b) => Some(read_gguf_tensor_f32_from_path(path, b)?),
            None => None,
        };

        let newline_info = gguf_req_mmproj_tensor(&file, "v.image_newline")?;
        let image_newline = read_gguf_tensor_f32_from_path(path, newline_info)?;
        if image_newline.len() != out_h {
            return Err(VisionError::InvalidWeights(format!(
                "v.image_newline length {} != out_hidden_size {out_h}",
                image_newline.len()
            )));
        }

        Ok(Self {
            config,
            patch_weight,
            patch_bias,
            pos_table,
            pos_rows,
            layers,
            perceive_norm,
            perceive_proj0_weight,
            perceive_proj0_bias,
            perceive_proj2_weight,
            perceive_proj2_bias,
            image_newline,
        })
    }

    /// Run the full reference forward pass, returning `[visual_token_count, out_hidden_size]` FP32.
    pub fn forward(&self, image: &PreparedHy4Image) -> Result<Vec<f32>, VisionError> {
        Ok(self.forward_with_trace(image)?.output)
    }

    /// Run the reference forward pass and capture intermediate checkpoints.
    pub fn forward_with_trace(
        &self,
        image: &PreparedHy4Image,
    ) -> Result<Hy4VisionTrace, VisionError> {
        if image.num_channels != self.config.num_channels {
            return Err(VisionError::InvalidInput(format!(
                "prepared image channels {} disagrees with config {}",
                image.num_channels, self.config.num_channels
            )));
        }
        let n = image.grid.num_patches();
        let d = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;
        let patch_dim = image.patch_dim();

        // 1. Patch projection + bilinear position embedding.
        let mut x = ref_linear(
            &image.patches_f32,
            &self.patch_weight,
            self.patch_bias.as_deref(),
            n,
            d,
            patch_dim,
        );
        let pos = interpolate_position_embedding(
            &self.pos_table,
            self.pos_rows,
            d,
            image.grid.grid_h,
            image.grid.grid_w,
        )?;
        for (xi, &pi) in x.iter_mut().zip(pos.iter()) {
            *xi += pi;
        }
        let after_embeddings = x.clone();

        // 2. SigLIP2 transformer layers.
        let mut after_layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let h = ref_layer_norm(&x, &layer.input_ln_weight, &layer.input_ln_bias, n, d, eps);
            let q = ref_linear(&h, &layer.q_weight, layer.q_bias.as_deref(), n, d, d);
            let k = ref_linear(&h, &layer.k_weight, layer.k_bias.as_deref(), n, d, d);
            let v = ref_linear(&h, &layer.v_weight, layer.v_bias.as_deref(), n, d, d);
            let attn = ref_bidirectional_attention(&q, &k, &v, n, heads, head_dim);
            let o = ref_linear(&attn, &layer.o_weight, layer.o_bias.as_deref(), n, d, d);
            for (xi, &oi) in x.iter_mut().zip(o.iter()) {
                *xi += oi;
            }

            let h2 = ref_layer_norm(
                &x,
                &layer.post_attn_ln_weight,
                &layer.post_attn_ln_bias,
                n,
                d,
                eps,
            );
            let mut ff = ref_linear(
                &h2,
                &layer.fc1_weight,
                layer.fc1_bias.as_deref(),
                n,
                inter,
                d,
            );
            for v in &mut ff {
                *v = gelu_tanh_f64(f64::from(*v)) as f32;
            }
            let mlp_out = ref_linear(
                &ff,
                &layer.fc2_weight,
                layer.fc2_bias.as_deref(),
                n,
                d,
                inter,
            );
            for (xi, &mo) in x.iter_mut().zip(mlp_out.iter()) {
                *xi += mo;
            }
            after_layers.push(x.clone());
        }

        // 3. Perceive adapter: RMSNorm -> 2x2 merge -> proj.0 -> GELU(erf) -> proj.2 -> image_newline.
        let normed = match &self.perceive_norm {
            Some(w) => ref_rms_norm(&x, w, n, d, eps),
            None => x,
        };
        let merged = spatial_merge_2d_f32(&normed, &image.grid, d);
        let cells = image.grid.merged_cells();
        let merged_h = self.config.merged_hidden_size();
        let mut mid = ref_linear(
            &merged,
            &self.perceive_proj0_weight,
            self.perceive_proj0_bias.as_deref(),
            cells,
            merged_h,
            merged_h,
        );
        for v in &mut mid {
            *v = gelu_exact_f64(f64::from(*v)) as f32;
        }
        let projected = ref_linear(
            &mid,
            &self.perceive_proj2_weight,
            self.perceive_proj2_bias.as_deref(),
            cells,
            self.config.out_hidden_size,
            merged_h,
        );
        let output = insert_image_newlines_f32(
            &projected,
            &self.image_newline,
            image.grid.merged_h,
            image.grid.merged_w,
            self.config.out_hidden_size,
        );

        Ok(Hy4VisionTrace {
            after_embeddings,
            after_layers,
            output,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. Metal GPU Vision Tower (`Hy4VisionEncoder`)
// ---------------------------------------------------------------------------

#[inline]
fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

enum GpuVisionLinear {
    Q8G64 {
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
        out_features: usize,
        in_features: usize,
    },
    Ggml {
        shard_buffer: Buffer,
        byte_offset: u64,
        byte_len: usize,
        format: GgmlWeightFormat,
        out_features: usize,
        in_features: usize,
    },
    Bf16 {
        weight: Buffer,
        out_features: usize,
        in_features: usize,
    },
    F32 {
        weight: Buffer,
        out_features: usize,
        in_features: usize,
    },
}

impl GpuVisionLinear {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Q8G64 {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Ggml { byte_len, .. } => *byte_len,
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.len(),
        }
    }

    fn upload_mmproj_gguf(
        device: &Device,
        path: &Path,
        shard_buf: Option<&Buffer>,
        info: &GgufTensorInfo,
        out_features: usize,
        in_features: usize,
    ) -> Result<(Self, bool), VisionError> {
        let expected_dims = [in_features as u64, out_features as u64];
        if info.dims.as_slice() != expected_dims {
            return Err(VisionError::InvalidWeights(format!(
                "mmproj tensor '{}' dims {:?} != {expected_dims:?}",
                info.name, info.dims
            )));
        }
        let byte_len = usize::try_from(info.byte_len).map_err(|_| {
            VisionError::InvalidWeights(format!("mmproj tensor '{}' byte_len overflow", info.name))
        })?;
        match info.ggml_type {
            GgmlType::Bf16 => {
                let weight =
                    if let (Some(sb), Ok(off)) = (shard_buf, usize::try_from(info.data_offset)) {
                        if off.is_multiple_of(16) {
                            if let Ok(view) = sb.byte_slice(off, byte_len) {
                                view
                            } else {
                                let raw = read_gguf_tensor_raw_from_path(path, info)?;
                                device.buffer_from_bytes(&raw)?
                            }
                        } else {
                            let raw = read_gguf_tensor_raw_from_path(path, info)?;
                            device.buffer_from_bytes(&raw)?
                        }
                    } else {
                        let raw = read_gguf_tensor_raw_from_path(path, info)?;
                        device.buffer_from_bytes(&raw)?
                    };
                Ok((
                    Self::Bf16 {
                        weight,
                        out_features,
                        in_features,
                    },
                    false,
                ))
            }
            GgmlType::F16 | GgmlType::F32 => {
                // Read F16/F32 via `F_NOCACHE` `pread` and promote F16 -> F32 losslessly
                // (preserving all 10 IEEE F16 mantissa bits for unaligned `4304`-wide
                // `ffn_down` in `Q8_0` mmproj without faulting `MAP_PRIVATE` pages).
                let vals = read_gguf_tensor_f32_from_path(path, info)?;
                Ok((
                    Self::F32 {
                        weight: device.buffer_from_bytes(&f32_slice_to_le_bytes(&vals))?,
                        out_features,
                        in_features,
                    },
                    false,
                ))
            }
            ty => {
                let format = ggml_type_to_weight_format(ty).ok_or_else(|| {
                    VisionError::InvalidWeights(format!(
                        "unsupported mmproj GGML dtype {ty} on '{}'",
                        info.name
                    ))
                })?;
                if let Some(sb) = shard_buf {
                    Ok((
                        Self::Ggml {
                            shard_buffer: sb.clone(),
                            byte_offset: info.data_offset,
                            byte_len,
                            format,
                            out_features,
                            in_features,
                        },
                        true,
                    ))
                } else {
                    let raw = read_gguf_tensor_raw_from_path(path, info)?;
                    Ok((
                        Self::Ggml {
                            shard_buffer: device.buffer_from_bytes(&raw)?,
                            byte_offset: 0,
                            byte_len,
                            format,
                            out_features,
                            in_features,
                        },
                        true,
                    ))
                }
            }
        }
    }

    fn upload_linear_2d(
        device: &Device,
        weights: &Hy4Weights,
        linear: &Linear2d,
    ) -> Result<Self, VisionError> {
        match linear {
            Linear2d::Quantized(q)
                if q.bits == QuantBits::Q8
                    && q.scales.dtype == Dtype::Bf16
                    && q.biases.dtype == Dtype::Bf16
                    && q.shape.1.is_multiple_of(QUANT_GROUP) =>
            {
                let packed_raw = weights.read_slice(&q.packed, 0, q.packed.byte_len)?;
                let scales_raw = weights.read_slice(&q.scales, 0, q.scales.byte_len)?;
                let biases_raw = weights.read_slice(&q.biases, 0, q.biases.byte_len)?;
                Ok(Self::Q8G64 {
                    packed: device.buffer_from_bytes(&packed_raw)?,
                    scales: device.buffer_from_bytes(&scales_raw)?,
                    biases: device.buffer_from_bytes(&biases_raw)?,
                    out_features: q.shape.0,
                    in_features: q.shape.1,
                })
            }
            Linear2d::Quantized(q) => {
                // Fallback for non-Q8 or F32-scale quantized vision tensors: dequantize once
                // to FP32 so exact numerical fidelity is preserved without extra kernels.
                let dense = weights.read_linear_2d_f32(linear)?;
                Ok(Self::F32 {
                    weight: device.buffer_from_bytes(&f32_slice_to_le_bytes(&dense))?,
                    out_features: q.shape.0,
                    in_features: q.shape.1,
                })
            }
            Linear2d::Dense { weight, shape } => match weight.dtype {
                Dtype::Bf16 => {
                    let raw = weights.read_slice(weight, 0, weight.byte_len)?;
                    Ok(Self::Bf16 {
                        weight: device.buffer_from_bytes(&raw)?,
                        out_features: shape.0,
                        in_features: shape.1,
                    })
                }
                Dtype::F32 => {
                    let raw = weights.read_slice(weight, 0, weight.byte_len)?;
                    Ok(Self::F32 {
                        weight: device.buffer_from_bytes(&raw)?,
                        out_features: shape.0,
                        in_features: shape.1,
                    })
                }
                _ => {
                    // Preserve exact values (matching the CPU reference) instead of
                    // silently rounding non-BF16 dtypes such as F16 down to BF16.
                    let vals = weights.read_f32(weight)?;
                    Ok(Self::F32 {
                        weight: device.buffer_from_bytes(&f32_slice_to_le_bytes(&vals))?,
                        out_features: shape.0,
                        in_features: shape.1,
                    })
                }
            },
        }
    }

    fn upload_canonical_dense(
        device: &Device,
        dtype: Dtype,
        values: &[f32],
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, VisionError> {
        if dtype == Dtype::Bf16 {
            Ok(Self::Bf16 {
                weight: device.buffer_from_bytes(&f32_slice_to_bf16_le_bytes(values))?,
                out_features,
                in_features,
            })
        } else {
            Ok(Self::F32 {
                weight: device.buffer_from_bytes(&f32_slice_to_le_bytes(values))?,
                out_features,
                in_features,
            })
        }
    }

    fn encode(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
        x_half: Option<&Buffer>,
    ) -> Result<(), VisionError> {
        match self {
            Self::Q8G64 {
                packed,
                scales,
                biases,
                out_features,
                in_features,
            } => {
                encode_q8_matmul(
                    encoder,
                    rows,
                    *out_features,
                    *in_features,
                    [input, packed, scales, biases, out],
                )?;
            }
            Self::Ggml {
                shard_buffer,
                byte_offset,
                format,
                out_features,
                in_features,
                ..
            } => {
                let shape = GgmlLinearShape::new(*format, rows, *out_features, *in_features)?;
                encode_ggml_linear(
                    encoder,
                    shape,
                    input,
                    GgmlWeight::new(*format, shard_buffer, *byte_offset),
                    out,
                    GgmlLinearScratch {
                        x_half,
                        w_tiled: None,
                    },
                )?;
            }
            Self::Bf16 {
                weight,
                out_features,
                in_features,
            } => {
                encode_bf16_matmul_f32(
                    encoder,
                    rows,
                    *out_features,
                    *in_features,
                    input,
                    weight,
                    out,
                )?;
            }
            Self::F32 {
                weight,
                out_features,
                in_features,
            } => {
                encode_f32_matmul_row(
                    encoder,
                    rows,
                    *out_features,
                    *in_features,
                    input,
                    weight,
                    out,
                )?;
            }
        }
        Ok(())
    }
}

struct MmprojUploadCtx<'a> {
    device: &'a Device,
    path: &'a Path,
    shard_buf: Option<&'a Buffer>,
    file: &'a GgufFile,
}

struct GpuVisionLinearWithBias {
    weight: GpuVisionLinear,
    bias: Option<Buffer>,
    out_features: usize,
}

impl GpuVisionLinearWithBias {
    fn resident_bytes(&self) -> usize {
        self.weight.resident_bytes() + self.bias.as_ref().map_or(0, Buffer::len)
    }

    fn upload(
        device: &Device,
        weights: &Hy4Weights,
        linear: &Linear2dWithBias,
    ) -> Result<Self, VisionError> {
        let out_features = linear.weight.shape().0;
        let weight = GpuVisionLinear::upload_linear_2d(device, weights, &linear.weight)?;
        let bias = match &linear.bias {
            Some(meta) => {
                let vals = weights.read_f32(meta)?;
                Some(device.buffer_from_bytes(&f32_slice_to_le_bytes(&vals))?)
            }
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            out_features,
        })
    }

    fn upload_mmproj_gguf(
        ctx: &MmprojUploadCtx<'_>,
        weight_name: &str,
        bias_name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<(Self, bool), VisionError> {
        let w_info = gguf_req_mmproj_tensor(ctx.file, weight_name)?;
        let (weight, is_ggml) = GpuVisionLinear::upload_mmproj_gguf(
            ctx.device,
            ctx.path,
            ctx.shard_buf,
            w_info,
            out_features,
            in_features,
        )?;
        let bias = match ctx.file.tensor(bias_name) {
            Some(b_info) => {
                if b_info.dims.as_slice() != [out_features as u64] {
                    return Err(VisionError::InvalidWeights(format!(
                        "{bias_name} dims {:?} != [{out_features}]",
                        b_info.dims
                    )));
                }
                let vals = read_gguf_tensor_f32_from_path(ctx.path, b_info)?;
                Some(
                    ctx.device
                        .buffer_from_bytes(&f32_slice_to_le_bytes(&vals))?,
                )
            }
            None => None,
        };
        Ok((
            Self {
                weight,
                bias,
                out_features,
            },
            is_ggml,
        ))
    }

    fn encode(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
        x_half: Option<&Buffer>,
    ) -> Result<(), VisionError> {
        self.weight.encode(encoder, rows, input, out, x_half)?;
        if let Some(bias) = &self.bias {
            let shape = VisionBiasShape::new(rows, self.out_features)?;
            encode_vision_bias(encoder, shape, out, bias, out)?;
        }
        Ok(())
    }
}

struct GpuVisionLayer {
    input_ln_w: Buffer,
    input_ln_b: Buffer,
    post_attn_ln_w: Buffer,
    post_attn_ln_b: Buffer,
    q_proj: GpuVisionLinearWithBias,
    k_proj: GpuVisionLinearWithBias,
    v_proj: GpuVisionLinearWithBias,
    o_proj: GpuVisionLinearWithBias,
    fc1: GpuVisionLinearWithBias,
    fc2: GpuVisionLinearWithBias,
}

impl GpuVisionLayer {
    fn resident_bytes(&self) -> usize {
        self.input_ln_w.len()
            + self.input_ln_b.len()
            + self.post_attn_ln_w.len()
            + self.post_attn_ln_b.len()
            + self.q_proj.resident_bytes()
            + self.k_proj.resident_bytes()
            + self.v_proj.resident_bytes()
            + self.o_proj.resident_bytes()
            + self.fc1.resident_bytes()
            + self.fc2.resident_bytes()
    }
}

/// Native Metal GPU encoder for `Hy4-flash`'s 27-layer SigLIP2-400M ViT + Perceive adapter.
pub struct Hy4VisionEncoder {
    config: Hy4VisionConfig,
    patch_proj: GpuVisionLinearWithBias,
    pos_table_f32: Vec<f32>,
    pos_rows: usize,
    layers: Vec<GpuVisionLayer>,
    perceive_norm: Option<Buffer>,
    perceive_proj0: GpuVisionLinearWithBias,
    perceive_proj2: GpuVisionLinearWithBias,
    image_newline_f32: Vec<f32>,
    has_ggml_weights: bool,
}

impl Hy4VisionEncoder {
    /// Upload all `vision_tower.*` weights to `device`, preserving native `Q8G64` and `BF16`
    /// representations without inflating quantized layers.
    pub fn upload(
        device: &Device,
        config: Hy4VisionConfig,
        weights: &Hy4Weights,
        mapped: &MappedHy4VisionWeights,
    ) -> Result<Self, VisionError> {
        let upload_f32_buf = |meta: &TensorMeta| -> Result<Buffer, VisionError> {
            let vals = weights.read_f32(meta)?;
            Ok(device.buffer_from_bytes(&f32_slice_to_le_bytes(&vals))?)
        };

        let patch_raw = weights.read_f32(&mapped.patch_embedding_weight)?;
        let patch_canon =
            canonicalize_patch_weight_f32(&config, &mapped.patch_embedding_weight, &patch_raw)?;
        let patch_dim = config.num_channels * config.patch_size * config.patch_size;
        let patch_weight = GpuVisionLinear::upload_canonical_dense(
            device,
            mapped.patch_embedding_weight.dtype,
            &patch_canon,
            config.hidden_size,
            patch_dim,
        )?;
        let patch_bias = match &mapped.patch_embedding_bias {
            Some(m) => Some(upload_f32_buf(m)?),
            None => None,
        };
        let patch_proj = GpuVisionLinearWithBias {
            weight: patch_weight,
            bias: patch_bias,
            out_features: config.hidden_size,
        };

        let (pos_rows, pos_cols) = mapped.position_embedding.shape();
        if pos_cols != config.hidden_size {
            return Err(VisionError::InvalidWeights(format!(
                "position_embedding width {pos_cols} disagrees with hidden_size {}",
                config.hidden_size
            )));
        }
        resolve_position_grid_layout(pos_rows)?;
        let pos_table_f32 = weights.read_linear_2d_f32(&mapped.position_embedding)?;

        if mapped.layers.len() != config.num_hidden_layers {
            return Err(VisionError::InvalidWeights(format!(
                "mapped vision layers {} disagrees with config num_hidden_layers {}",
                mapped.layers.len(),
                config.num_hidden_layers
            )));
        }
        let mut layers = Vec::with_capacity(mapped.layers.len());
        for layer in &mapped.layers {
            layers.push(GpuVisionLayer {
                input_ln_w: upload_f32_buf(&layer.input_layernorm_weight)?,
                input_ln_b: upload_f32_buf(&layer.input_layernorm_bias)?,
                post_attn_ln_w: upload_f32_buf(&layer.post_attention_layernorm_weight)?,
                post_attn_ln_b: upload_f32_buf(&layer.post_attention_layernorm_bias)?,
                q_proj: GpuVisionLinearWithBias::upload(device, weights, &layer.q_proj)?,
                k_proj: GpuVisionLinearWithBias::upload(device, weights, &layer.k_proj)?,
                v_proj: GpuVisionLinearWithBias::upload(device, weights, &layer.v_proj)?,
                o_proj: GpuVisionLinearWithBias::upload(device, weights, &layer.o_proj)?,
                fc1: GpuVisionLinearWithBias::upload(device, weights, &layer.dense_h_to_4h)?,
                fc2: GpuVisionLinearWithBias::upload(device, weights, &layer.dense_4h_to_h)?,
            });
        }

        let perceive_norm = match &mapped.perceive.norm {
            Some(m) => Some(upload_f32_buf(m)?),
            None => None,
        };
        let proj0_raw = weights.read_f32(&mapped.perceive.proj_0_weight)?;
        let proj0_canon =
            canonicalize_perceive_proj0_f32(&config, &mapped.perceive.proj_0_weight, &proj0_raw)?;
        let merged_h = config.merged_hidden_size();
        let perceive_proj0 = GpuVisionLinearWithBias {
            weight: GpuVisionLinear::upload_canonical_dense(
                device,
                mapped.perceive.proj_0_weight.dtype,
                &proj0_canon,
                merged_h,
                merged_h,
            )?,
            bias: match &mapped.perceive.proj_0_bias {
                Some(m) => Some(upload_f32_buf(m)?),
                None => None,
            },
            out_features: merged_h,
        };

        let proj2_raw = weights.read_f32(&mapped.perceive.proj_2_weight)?;
        let perceive_proj2 = GpuVisionLinearWithBias {
            weight: GpuVisionLinear::upload_canonical_dense(
                device,
                mapped.perceive.proj_2_weight.dtype,
                &proj2_raw,
                config.out_hidden_size,
                merged_h,
            )?,
            bias: match &mapped.perceive.proj_2_bias {
                Some(m) => Some(upload_f32_buf(m)?),
                None => None,
            },
            out_features: config.out_hidden_size,
        };

        let image_newline_f32 = weights.read_f32(&mapped.perceive.image_newline)?;
        if image_newline_f32.len() != config.out_hidden_size {
            return Err(VisionError::InvalidWeights(format!(
                "image_newline length {} disagrees with out_hidden_size {}",
                image_newline_f32.len(),
                config.out_hidden_size
            )));
        }

        Ok(Self {
            config,
            patch_proj,
            pos_table_f32,
            pos_rows,
            layers,
            perceive_norm,
            perceive_proj0,
            perceive_proj2,
            image_newline_f32,
            has_ggml_weights: false,
        })
    }

    /// Open and bind a `mmproj-Hy4.1-flash-{BF16,Q8_0}.gguf` vision projector on `device`
    /// using zero-copy `MAP_PRIVATE` buffers for `BF16` / `Q8_0` matrices and lossless
    /// `F_NOCACHE` `F16 -> F32` upload for unaligned `4304`-wide `ffn_down` matrices.
    pub fn open_mmproj_gguf(
        device: &Device,
        path: impl AsRef<Path>,
        expected_out_hidden: usize,
    ) -> Result<Self, VisionError> {
        let path = path.as_ref();
        let meta = inspect_mmproj_gguf(path)
            .map_err(|err| VisionError::InvalidWeights(format!("mmproj header invalid: {err}")))?;
        let file = GgufFile::open(path)
            .map_err(|err| VisionError::InvalidWeights(format!("mmproj open failed: {err}")))?;
        let config = Hy4VisionConfig::from_mmproj_gguf(&file, &meta, expected_out_hidden)
            .map_err(|err| VisionError::InvalidWeights(err.to_string()))?;

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let p = config.patch_size;
        let c = config.num_channels;
        let merge = config.spatial_merge_size;
        let merged_h = config.merged_hidden_size();
        let out_h = config.out_hidden_size;
        let patch_dim = c * p * p;

        let shard_buf = map_gguf_shard_zero_copy(device, path);
        let upload_f32_tensor = |name: &str, expected: &[u64]| -> Result<Buffer, VisionError> {
            let t = gguf_req_mmproj_tensor(&file, name)?;
            if t.dims.as_slice() != expected {
                return Err(VisionError::InvalidWeights(format!(
                    "{name} dims {:?} != {expected:?}",
                    t.dims
                )));
            }
            let vals = read_gguf_tensor_f32_from_path(path, t)?;
            Ok(device.buffer_from_bytes(&f32_slice_to_le_bytes(&vals))?)
        };

        let patch_info = gguf_req_mmproj_tensor(&file, "v.patch_embd.weight")?;
        if patch_info.dims.as_slice() != [p as u64, p as u64, c as u64, h as u64] {
            return Err(VisionError::InvalidWeights(format!(
                "v.patch_embd.weight dims {:?} != [{p}, {p}, {c}, {h}]",
                patch_info.dims
            )));
        }
        let patch_vals = read_gguf_tensor_f32_from_path(path, patch_info)?;
        let patch_bias = match file.tensor("v.patch_embd.bias") {
            Some(_) => Some(upload_f32_tensor("v.patch_embd.bias", &[h as u64])?),
            None => None,
        };
        let patch_proj = GpuVisionLinearWithBias {
            weight: GpuVisionLinear::F32 {
                weight: device.buffer_from_bytes(&f32_slice_to_le_bytes(&patch_vals))?,
                out_features: h,
                in_features: patch_dim,
            },
            bias: patch_bias,
            out_features: h,
        };

        let pos_info = gguf_req_mmproj_tensor(&file, "v.position_embd.weight")?;
        if pos_info.dims.len() != 2 || pos_info.dims[0] != h as u64 {
            return Err(VisionError::InvalidWeights(format!(
                "v.position_embd.weight dims {:?} disagrees with hidden_size {h}",
                pos_info.dims
            )));
        }
        let pos_rows = pos_info.dims[1] as usize;
        resolve_position_grid_layout(pos_rows)?;
        let pos_table_f32 = read_gguf_tensor_f32_from_path(path, pos_info)?;

        let upload_ctx = MmprojUploadCtx {
            device,
            path,
            shard_buf: shard_buf.as_ref(),
            file: &file,
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut has_ggml_weights = false;
        for l in 0..config.num_hidden_layers {
            let (q_proj, g_q) = GpuVisionLinearWithBias::upload_mmproj_gguf(
                &upload_ctx,
                &format!("v.blk.{l}.attn_q.weight"),
                &format!("v.blk.{l}.attn_q.bias"),
                h,
                h,
            )?;
            let (k_proj, g_k) = GpuVisionLinearWithBias::upload_mmproj_gguf(
                &upload_ctx,
                &format!("v.blk.{l}.attn_k.weight"),
                &format!("v.blk.{l}.attn_k.bias"),
                h,
                h,
            )?;
            let (v_proj, g_v) = GpuVisionLinearWithBias::upload_mmproj_gguf(
                &upload_ctx,
                &format!("v.blk.{l}.attn_v.weight"),
                &format!("v.blk.{l}.attn_v.bias"),
                h,
                h,
            )?;
            let (o_proj, g_o) = GpuVisionLinearWithBias::upload_mmproj_gguf(
                &upload_ctx,
                &format!("v.blk.{l}.attn_out.weight"),
                &format!("v.blk.{l}.attn_out.bias"),
                h,
                h,
            )?;
            let (fc1, g_1) = GpuVisionLinearWithBias::upload_mmproj_gguf(
                &upload_ctx,
                &format!("v.blk.{l}.ffn_up.weight"),
                &format!("v.blk.{l}.ffn_up.bias"),
                inter,
                h,
            )?;
            let (fc2, g_2) = GpuVisionLinearWithBias::upload_mmproj_gguf(
                &upload_ctx,
                &format!("v.blk.{l}.ffn_down.weight"),
                &format!("v.blk.{l}.ffn_down.bias"),
                h,
                inter,
            )?;
            has_ggml_weights |= g_q || g_k || g_v || g_o || g_1 || g_2;
            layers.push(GpuVisionLayer {
                input_ln_w: upload_f32_tensor(&format!("v.blk.{l}.ln1.weight"), &[h as u64])?,
                input_ln_b: upload_f32_tensor(&format!("v.blk.{l}.ln1.bias"), &[h as u64])?,
                post_attn_ln_w: upload_f32_tensor(&format!("v.blk.{l}.ln2.weight"), &[h as u64])?,
                post_attn_ln_b: upload_f32_tensor(&format!("v.blk.{l}.ln2.bias"), &[h as u64])?,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                fc1,
                fc2,
            });
        }

        let perceive_norm = match file.tensor("mm.pre_norm.weight") {
            Some(_) => Some(upload_f32_tensor("mm.pre_norm.weight", &[h as u64])?),
            None => None,
        };
        let mm0_info = gguf_req_mmproj_tensor(&file, "mm.0.weight")?;
        if mm0_info.dims.as_slice() != [merge as u64, merge as u64, h as u64, merged_h as u64] {
            return Err(VisionError::InvalidWeights(format!(
                "mm.0.weight dims {:?} != [{merge}, {merge}, {h}, {merged_h}]",
                mm0_info.dims
            )));
        }
        let mm0_raw = read_gguf_tensor_f32_from_path(path, mm0_info)?;
        let mm0_canon = reorder_perceive_proj0_oihw_to_ohwi(&config, &mm0_raw)?;
        let perceive_proj0 = GpuVisionLinearWithBias {
            weight: GpuVisionLinear::F32 {
                weight: device.buffer_from_bytes(&f32_slice_to_le_bytes(&mm0_canon))?,
                out_features: merged_h,
                in_features: merged_h,
            },
            bias: match file.tensor("mm.0.bias") {
                Some(_) => Some(upload_f32_tensor("mm.0.bias", &[merged_h as u64])?),
                None => None,
            },
            out_features: merged_h,
        };

        let mm2_info = gguf_req_mmproj_tensor(&file, "mm.2.weight")?;
        let mm2_valid_4d = mm2_info.dims.as_slice() == [1, 1, merged_h as u64, out_h as u64];
        let mm2_valid_2d = mm2_info.dims.as_slice() == [merged_h as u64, out_h as u64];
        if !mm2_valid_4d && !mm2_valid_2d {
            return Err(VisionError::InvalidWeights(format!(
                "mm.2.weight dims {:?} != [1, 1, {merged_h}, {out_h}] or [{merged_h}, {out_h}]",
                mm2_info.dims
            )));
        }
        let mm2_raw = read_gguf_tensor_f32_from_path(path, mm2_info)?;
        let perceive_proj2 = GpuVisionLinearWithBias {
            weight: GpuVisionLinear::F32 {
                weight: device.buffer_from_bytes(&f32_slice_to_le_bytes(&mm2_raw))?,
                out_features: out_h,
                in_features: merged_h,
            },
            bias: match file.tensor("mm.2.bias") {
                Some(_) => Some(upload_f32_tensor("mm.2.bias", &[out_h as u64])?),
                None => None,
            },
            out_features: out_h,
        };

        let newline_info = gguf_req_mmproj_tensor(&file, "v.image_newline")?;
        let image_newline_f32 = read_gguf_tensor_f32_from_path(path, newline_info)?;
        if image_newline_f32.len() != out_h {
            return Err(VisionError::InvalidWeights(format!(
                "v.image_newline length {} disagrees with out_hidden_size {out_h}",
                image_newline_f32.len()
            )));
        }

        Ok(Self {
            config,
            patch_proj,
            pos_table_f32,
            pos_rows,
            layers,
            perceive_norm,
            perceive_proj0,
            perceive_proj2,
            image_newline_f32,
            has_ggml_weights,
        })
    }

    /// Borrow the underlying [`Hy4VisionConfig`].
    pub const fn config(&self) -> &Hy4VisionConfig {
        &self.config
    }

    /// Resident Metal GPU buffer bytes held by this vision encoder (excluding transient scratch).
    pub fn resident_weight_bytes(&self) -> usize {
        let mut total = self.patch_proj.resident_bytes()
            + self.perceive_norm.as_ref().map_or(0, Buffer::len)
            + self.perceive_proj0.resident_bytes()
            + self.perceive_proj2.resident_bytes();
        for layer in &self.layers {
            total += layer.resident_bytes();
        }
        total
    }

    /// Encode one [`PreparedHy4Image`] on `device`, returning a Metal FP32 [`Buffer`]
    /// of shape `[merged_h * (merged_w + 1), out_hidden_size]` ready for direct
    /// 4-stream iHC injection into `Hy4FlashModel`.
    pub fn encode_image(
        &self,
        device: &Device,
        image: &PreparedHy4Image,
    ) -> Result<Buffer, VisionError> {
        if image.num_channels != self.config.num_channels {
            return Err(VisionError::InvalidInput(format!(
                "prepared image channels {} disagrees with config {}",
                image.num_channels, self.config.num_channels
            )));
        }
        let n = image.grid.num_patches();
        let d = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;

        let pos_f32 = interpolate_position_embedding(
            &self.pos_table_f32,
            self.pos_rows,
            d,
            image.grid.grid_h,
            image.grid.grid_w,
        )?;

        let patches_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(&image.patches_f32))?;
        let pos_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(&pos_f32))?;

        let x_buf = device.buffer(n * d * 4)?;
        let h_buf = device.buffer(n * d * 4)?;
        let q_buf = device.buffer(n * d * 4)?;
        let k_buf = device.buffer(n * d * 4)?;
        let v_buf = device.buffer(n * d * 4)?;
        let attn_buf = device.buffer(n * d * 4)?;
        let tmp_buf = device.buffer(n * d * 4)?;
        let ff_buf = device.buffer(n * inter * 4)?;
        let x_half_buf = if self.has_ggml_weights {
            let max_in = d.max(inter);
            let bytes = (n * max_in * 2).next_multiple_of(16).max(16);
            Some(device.buffer_untracked(bytes)?)
        } else {
            None
        };

        let norm_shape = VisionNormShape::new(n, d)?;
        let attn_shape = VisionAttentionShape::new(n, heads, head_dim, 1)?;
        let cu_seqlens = [0u32, n as u32];

        // Stage 1: Patch embedding + position embedding + 27-layer ViT + optional Perceive pre-RMSNorm.
        {
            let _guard = device.active_work_guard();
            let enc = device.encode()?;
            let res: Result<(), VisionError> = (|| {
                self.patch_proj
                    .encode(&enc, n, &patches_buf, &x_buf, x_half_buf.as_ref())?;
                encode_add(&enc, &x_buf, &pos_buf, &x_buf, n * d)?;

                for layer in &self.layers {
                    encode_vision_layer_norm(
                        &enc,
                        norm_shape,
                        &x_buf,
                        &layer.input_ln_w,
                        &layer.input_ln_b,
                        &h_buf,
                        eps,
                    )?;
                    layer
                        .q_proj
                        .encode(&enc, n, &h_buf, &q_buf, x_half_buf.as_ref())?;
                    layer
                        .k_proj
                        .encode(&enc, n, &h_buf, &k_buf, x_half_buf.as_ref())?;
                    layer
                        .v_proj
                        .encode(&enc, n, &h_buf, &v_buf, x_half_buf.as_ref())?;
                    encode_vision_segment_attention(
                        &enc,
                        attn_shape,
                        &q_buf,
                        &k_buf,
                        &v_buf,
                        &cu_seqlens,
                        &attn_buf,
                    )?;
                    layer
                        .o_proj
                        .encode(&enc, n, &attn_buf, &tmp_buf, x_half_buf.as_ref())?;
                    encode_add(&enc, &x_buf, &tmp_buf, &x_buf, n * d)?;

                    encode_vision_layer_norm(
                        &enc,
                        norm_shape,
                        &x_buf,
                        &layer.post_attn_ln_w,
                        &layer.post_attn_ln_b,
                        &h_buf,
                        eps,
                    )?;
                    layer
                        .fc1
                        .encode(&enc, n, &h_buf, &ff_buf, x_half_buf.as_ref())?;
                    encode_vision_gelu(&enc, VISION_GELU_TANH_KERNEL, n * inter, &ff_buf, &ff_buf)?;
                    layer
                        .fc2
                        .encode(&enc, n, &ff_buf, &tmp_buf, x_half_buf.as_ref())?;
                    encode_add(&enc, &x_buf, &tmp_buf, &x_buf, n * d)?;
                }

                if let Some(norm_w) = &self.perceive_norm {
                    encode_rmsnorm(&enc, &x_buf, norm_w, &h_buf, d, n, eps)?;
                }
                Ok(())
            })();
            let fin = enc.finish();
            res?;
            fin?;
        }

        // Stage 2: 2x2 spatial merge reorder on UMA, then GPU Perceive MLP (proj.0 -> GELU_erf -> proj.2).
        let normed_f32 = if self.perceive_norm.is_some() {
            h_buf.read_f32()?
        } else {
            x_buf.read_f32()?
        };
        let merged_f32 = spatial_merge_2d_f32(&normed_f32, &image.grid, d);
        let cells = image.grid.merged_cells();
        let merged_h = self.config.merged_hidden_size();
        let out_h = self.config.out_hidden_size;

        let merged_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(&merged_f32))?;
        let mid_buf = device.buffer(cells * merged_h * 4)?;
        let cells_out_buf = device.buffer(cells * out_h * 4)?;

        {
            let _guard = device.active_work_guard();
            let enc = device.encode()?;
            let res: Result<(), VisionError> = (|| {
                self.perceive_proj0
                    .encode(&enc, cells, &merged_buf, &mid_buf, None)?;
                encode_vision_gelu(
                    &enc,
                    VISION_GELU_EXACT_KERNEL,
                    cells * merged_h,
                    &mid_buf,
                    &mid_buf,
                )?;
                self.perceive_proj2
                    .encode(&enc, cells, &mid_buf, &cells_out_buf, None)?;
                Ok(())
            })();
            let fin = enc.finish();
            res?;
            fin?;
        }

        // Stage 3: Append `image_newline` at the end of every merged row -> `[merged_h * (merged_w + 1), out_hidden]`.
        let cells_f32 = cells_out_buf.read_f32()?;
        let final_rows = insert_image_newlines_f32(
            &cells_f32,
            &self.image_newline_f32,
            image.grid.merged_h,
            image.grid.merged_w,
            out_h,
        );
        let out_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(&final_rows))?;
        Ok(out_buf)
    }

    /// Convenience wrapper returning the encoded visual embeddings directly on host as `Vec<f32>`.
    pub fn encode_image_f32(
        &self,
        device: &Device,
        image: &PreparedHy4Image,
    ) -> Result<Vec<f32>, VisionError> {
        let buf = self.encode_image(device, image)?;
        Ok(buf.read_f32()?)
    }
}

// ---------------------------------------------------------------------------
// 5. 3D (t, h, w) Interleaved MRoPE Position Builder
// ---------------------------------------------------------------------------

/// One image placeholder span inside a rendered `Hy4-flash` prompt token sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy4ImageSpan {
    /// Starting token index inside the prompt (first image-pad token after `<image_start>`).
    pub start: usize,
    /// Number of visual tokens in the span (`merged_h * (merged_w + 1)`).
    pub len: usize,
    /// Merged grid height (`H / 32`).
    pub merged_h: usize,
    /// Merged grid width (`W / 32`).
    pub merged_w: usize,
    /// Starting row offset in the concatenated visual embedding buffer across all images.
    pub visual_row_offset: usize,
}

/// Complete 3D `(t, h, w)` interleaved MRoPE position table for a prompt and its
/// subsequent autoregressive decode tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4MropePositions {
    /// Interleaved `[T, 3]` `(t, h, w)` coordinates for every prompt token, matching
    /// `crates/metal` (`encode_mla_write_kv_mrope`, `encode_mla_rope_q_mrope`,
    /// `encode_dsa_idx_q_mrope`, `encode_dsa_idx_pool_mrope`).
    pub positions: Vec<[i32; 3]>,
    /// Verified image spans in prompt order.
    pub spans: Vec<Hy4ImageSpan>,
    /// Signed offset `next_pos - prompt_len` applied to generated tokens at index `>= prompt_len`.
    pub rope_delta: i32,
}

impl Hy4MropePositions {
    /// Number of prompt tokens covered by `positions`.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the prompt is empty.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Whether any multimodal image span is present.
    pub fn has_images(&self) -> bool {
        !self.spans.is_empty()
    }

    /// Total concatenated visual rows across all image spans.
    pub fn total_visual_rows(&self) -> usize {
        self.spans.iter().map(|s| s.len).sum()
    }

    /// Resolve the 3D `(t, h, w)` coordinate for any sequence position `token_index`
    /// (prompt token or post-prompt generated token).
    pub fn position_at(&self, token_index: usize) -> [i32; 3] {
        if let Some(&pos) = self.positions.get(token_index) {
            pos
        } else {
            let p = (token_index as i64 + i64::from(self.rope_delta)) as i32;
            [p, p, p]
        }
    }

    /// Flatten `positions` into `[T * 3]` `i32` (`[t0, h0, w0, t1, h1, w1, ...]`).
    pub fn to_flat_i32(&self) -> Vec<i32> {
        let mut flat = Vec::with_capacity(self.positions.len() * 3);
        for &[t, h, w] in &self.positions {
            flat.push(t);
            flat.push(h);
            flat.push(w);
        }
        flat
    }

    /// Serialize `positions` as little-endian bytes for direct upload to Metal `positions` buffers.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.positions.len() * 12);
        for &[t, h, w] in &self.positions {
            bytes.extend_from_slice(&t.to_le_bytes());
            bytes.extend_from_slice(&h.to_le_bytes());
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    /// Build a per-token visual-row scatter map of length `prompt_len`:
    /// `Some(row_idx)` inside an image span, `None` for text/delimiter tokens.
    pub fn visual_row_map(&self) -> Vec<Option<usize>> {
        let mut map = vec![None; self.positions.len()];
        for span in &self.spans {
            for offset in 0..span.len {
                map[span.start + offset] = Some(span.visual_row_offset + offset);
            }
        }
        map
    }
}

/// Build the per-pair 3D `(t, h, w)` interleaved MRoPE selector (`len = qk_rope_head_dim / 2`)
/// from [`Hy4Config`] (canonical `mrope_section = [12, 10, 10]` for `64`-dim trailing RoPE).
pub fn build_hy4_mrope_selector(config: &Hy4Config) -> Result<Vec<u8>, VisionError> {
    let section_usize = config
        .text
        .rope_parameters
        .values()
        .next()
        .map(|r| r.mrope_section)
        .unwrap_or([
            DEFAULT_TRAILING_MROPE_SECTION_64[0] as usize,
            DEFAULT_TRAILING_MROPE_SECTION_64[1] as usize,
            DEFAULT_TRAILING_MROPE_SECTION_64[2] as usize,
        ]);
    let section = [
        u32::try_from(section_usize[0])
            .map_err(|_| VisionError::InvalidSequence("mrope_section[0] overflow".to_string()))?,
        u32::try_from(section_usize[1])
            .map_err(|_| VisionError::InvalidSequence("mrope_section[1] overflow".to_string()))?,
        u32::try_from(section_usize[2])
            .map_err(|_| VisionError::InvalidSequence("mrope_section[2] overflow".to_string()))?,
    ];
    build_interleaved_mrope_selector(section, config.text.qk_rope_head_dim)
        .map_err(|err| VisionError::InvalidSequence(err.to_string()))
}

/// Construct exact 3D `(t, h, w)` MRoPE positions for a `Hy4-flash` prompt token sequence.
///
/// Supports both prompt placeholder encodings inside `<image_start> ... <image_end>`:
/// 1. Contiguous `merged_h * (merged_w + 1)` copies of `image_token_id` (`120120`), or
/// 2. `merged_h` rows of (`merged_w` copies of `image_token_id` + `1` `image_newline_token_id`).
///
/// When `image_newline_token_id` is `Some(nl_id)`, any newline token inside an image span
/// is strictly verified to sit at column `c == merged_w`.
pub fn build_hy4_mrope_positions(
    tokens: &[u32],
    image_token_id: u32,
    image_newline_token_id: Option<u32>,
    grids: &[Hy4ImageGrid],
) -> Result<Hy4MropePositions, VisionError> {
    let is_span_token = |tok: u32| -> bool {
        tok == image_token_id || image_newline_token_id.is_some_and(|nl| tok == nl)
    };

    let n = tokens.len();
    let mut spans = Vec::with_capacity(grids.len());
    let mut row_cursor = 0usize;
    let mut i = 0usize;

    while i < n {
        if !is_span_token(tokens[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_span_token(tokens[i]) {
            i += 1;
        }
        let span_len = i - start;
        let img_idx = spans.len();
        let Some(grid) = grids.get(img_idx) else {
            return Err(VisionError::InvalidSequence(format!(
                "prompt contains more image spans than supplied grids ({})",
                grids.len()
            )));
        };
        let expected_len = grid.visual_token_count();
        if span_len != expected_len {
            return Err(VisionError::InvalidSequence(format!(
                "image span {img_idx} has {span_len} visual tokens, expected {expected_len} ({}x({}+1))",
                grid.merged_h, grid.merged_w
            )));
        }
        if let Some(nl_id) = image_newline_token_id {
            let stride = grid.merged_w + 1;
            let has_any_nl = tokens[start..start + span_len].contains(&nl_id);
            if has_any_nl {
                for r in 0..grid.merged_h {
                    for c in 0..stride {
                        let tok = tokens[start + r * stride + c];
                        let expect_nl = c == grid.merged_w;
                        if expect_nl && tok != nl_id {
                            return Err(VisionError::InvalidSequence(format!(
                                "image span {img_idx} row {r} missing image_newline_token_id at col {c}"
                            )));
                        }
                        if !expect_nl && tok == nl_id {
                            return Err(VisionError::InvalidSequence(format!(
                                "image span {img_idx} row {r} has misplaced image_newline_token_id at col {c}"
                            )));
                        }
                    }
                }
            }
        }
        spans.push(Hy4ImageSpan {
            start,
            len: span_len,
            merged_h: grid.merged_h,
            merged_w: grid.merged_w,
            visual_row_offset: row_cursor,
        });
        row_cursor += span_len;
    }

    if spans.len() != grids.len() {
        return Err(VisionError::InvalidSequence(format!(
            "prompt contains {} image spans, expected {} grids",
            spans.len(),
            grids.len()
        )));
    }
    if n > 0 && is_span_token(tokens[n - 1]) {
        return Err(VisionError::InvalidSequence(
            "prompt cannot terminate on an unclosed visual placeholder token".to_string(),
        ));
    }

    let mut positions = vec![[0i32; 3]; n];
    let mut cur: i32 = 0;
    let mut span_idx = 0usize;
    let mut idx = 0usize;
    while idx < n {
        if let Some(span) = spans.get(span_idx) {
            if span.start == idx {
                let stride = span.merged_w + 1;
                for r in 0..span.merged_h {
                    for c in 0..stride {
                        let pos_idx = idx + r * stride + c;
                        positions[pos_idx] = [cur, cur + r as i32, cur + c as i32];
                    }
                }
                cur += span.merged_h.max(stride) as i32;
                idx += span.len;
                span_idx += 1;
                continue;
            }
        }
        positions[idx] = [cur, cur, cur];
        cur += 1;
        idx += 1;
    }

    let rope_delta = cur - n as i32;
    Ok(Hy4MropePositions {
        positions,
        spans,
        rope_delta,
    })
}

// ---------------------------------------------------------------------------
// 6. Engram Vision-Token Validity Mask Builder
// ---------------------------------------------------------------------------

/// Configured multimodal special token IDs whose Engram contributions must be masked out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy4VisionSpecialTokens {
    pub image_start: Option<u32>,
    pub image_pad: Option<u32>,
    pub image_newline: Option<u32>,
    pub image_end: Option<u32>,
    pub video_start: Option<u32>,
    pub video_pad: Option<u32>,
    pub video_end: Option<u32>,
}

impl Hy4VisionSpecialTokens {
    /// Resolve vision special token IDs from [`Hy4Config`], falling back to the
    /// canonical `Hy4-flash` image IDs (`120118..=120121`) when absent.
    pub fn from_config(config: &Hy4Config) -> Self {
        Self {
            image_start: Some(
                config
                    .image_start_token_id
                    .unwrap_or(DEFAULT_IMAGE_START_TOKEN_ID),
            ),
            image_pad: Some(config.image_token_id.unwrap_or(DEFAULT_IMAGE_TOKEN_ID)),
            image_newline: Some(
                config
                    .image_newline_token_id
                    .unwrap_or(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
            ),
            image_end: Some(
                config
                    .image_end_token_id
                    .unwrap_or(DEFAULT_IMAGE_END_TOKEN_ID),
            ),
            video_start: config.video_start_token_id,
            video_pad: config.video_token_id,
            video_end: config.video_end_token_id,
        }
    }

    /// Resolve vision special token IDs from [`Hy4Tokenizer`] added tokens (overlaying
    /// any IDs declared in [`Hy4Config`]).
    pub fn from_config_and_tokenizer(config: &Hy4Config, tokenizer: &Hy4Tokenizer) -> Self {
        let base = Self::from_config(config);
        Self {
            image_start: tokenizer.id_of(TOK_IMAGE_START).or(base.image_start),
            image_pad: tokenizer.id_of(TOK_IMAGE_PAD).or(base.image_pad),
            image_newline: tokenizer.id_of(TOK_IMAGE_NEWLINE).or(base.image_newline),
            image_end: tokenizer.id_of(TOK_IMAGE_END).or(base.image_end),
            video_start: tokenizer.id_of(TOK_VIDEO_START).or(base.video_start),
            video_pad: tokenizer.id_of(TOK_VIDEO_PAD).or(base.video_pad),
            video_end: tokenizer.id_of(TOK_VIDEO_END).or(base.video_end),
        }
    }

    /// Return `true` if `token_id` matches any configured image or video special token.
    #[inline]
    pub const fn is_vision_token(&self, token_id: u32) -> bool {
        matches_opt(self.image_start, token_id)
            || matches_opt(self.image_pad, token_id)
            || matches_opt(self.image_newline, token_id)
            || matches_opt(self.image_end, token_id)
            || matches_opt(self.video_start, token_id)
            || matches_opt(self.video_pad, token_id)
            || matches_opt(self.video_end, token_id)
    }
}

#[inline]
const fn matches_opt(opt: Option<u32>, value: u32) -> bool {
    match opt {
        Some(v) => v == value,
        None => false,
    }
}

/// Build a per-token boolean mask (`true` where Engram must be zeroed) for all
/// image/video special tokens in `tokens`.
pub fn build_hy4_engram_valid_mask(tokens: &[u32], special: &Hy4VisionSpecialTokens) -> Vec<bool> {
    tokens
        .iter()
        .map(|&tok| special.is_vision_token(tok))
        .collect()
}

/// Zero all `num_heads` Engram validity bytes for every image/video special token
/// in `tokens` via [`blocks::engram::mask_engram_valid`].
pub fn apply_hy4_engram_vision_mask(
    valid: &mut [u8],
    num_heads: usize,
    tokens: &[u32],
    special: &Hy4VisionSpecialTokens,
) -> Result<(), VisionError> {
    let is_masked = build_hy4_engram_valid_mask(tokens, special);
    mask_engram_valid(valid, num_heads, &is_masked)?;
    Ok(())
}
