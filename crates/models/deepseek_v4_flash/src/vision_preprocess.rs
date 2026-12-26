#![forbid(unsafe_code)]

//! `DeepSeek-V4.1-Flash` (`deepseek41v`) image preprocessing: dynamic grid
//! planning (`plan_grid`), Pillow-compatible bicubic resampling and
//! `ImageOps.pad` gray-127 centering, per-channel normalization, IEEE-754 BF16
//! round-to-nearest-even quantization, and domain-separated SHA-256 content
//! digests.
//!
//! Aligns with upstream `llama.cpp`
//! (`tools/mtmd/mtmd-image.cpp`, `mtmd_image_preprocessor_deepseek41v::plan_grid`
//! and `preprocess`). Note on bicubic arithmetic: [`vision::resample::resample_bicubic`]
//! implements Pillow's exact separable `Image.BICUBIC` (`a = -0.5`, half-pixel
//! centers, widened downscale support, and 8-bit horizontal intermediate rounding)
//! using `f64` filter weights rather than Pillow/llama.cpp's 22-bit signed
//! fixed-point weights, which agrees to 0 levels almost everywhere and differs
//! by at most 1/255 only on exact half-integer crossings.

use std::fmt;

use sha2::{Digest, Sha256};
use vision::decode::{
    decode_to_rgb, decoded_cost, probe_dimensions, DecodeError, HEADER_WINDOW_BYTES,
    RGB_BYTES_PER_PIXEL,
};
use vision::resample::{resample_bicubic, ResampleError, RGB_CHANNELS};

/// Default ViT patch edge in pixels (`14`).
pub const DEFAULT_VISION_PATCH_SIZE: usize = 14;
/// Default spatial patch merger factor per axis (`3`).
pub const DEFAULT_VISION_MERGE_SIZE: usize = 3;
/// Default minimum pixel area below which small images are upscaled (`295_936`).
pub const DEFAULT_VISION_MIN_PIXELS: usize = 295_936;
/// Default maximum visual token block budget per image (`1024`).
pub const DEFAULT_VISION_MAX_IMAGE_TOKENS: usize = 1024;
/// Default per-channel normalization mean (`[0.5, 0.5, 0.5]`).
pub const DEFAULT_VISION_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Default per-channel normalization standard deviation (`[0.5, 0.5, 0.5]`).
pub const DEFAULT_VISION_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];
/// Gray fill value (`127`) used by `PIL ImageOps.pad(..., color=(127, 127, 127))`.
pub const PAD_GRAY_VALUE: u8 = 127;

const DIGEST_DOMAIN_TAG: &[u8] = b"genie.deepseek41v.vision_preprocess.v1";

/// Configuration for `deepseek41v` image grid planning and preprocessing.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV4VisionPreprocessConfig {
    /// ViT patch edge in pixels (must be non-zero).
    pub patch_size: usize,
    /// Spatial merger factor per axis (must be non-zero).
    pub merge_size: usize,
    /// Minimum pixel area threshold for upscaling small images (`0` disables upscaling).
    pub image_min_pixels: usize,
    /// Maximum total image tokens (`merged_rows * (merged_cols + 1) + 2`), at least `4`.
    pub max_image_tokens: usize,
    /// Per-channel RGB normalization mean.
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization standard deviation (every channel must be finite and `> 0.0`).
    pub image_std: [f32; 3],
}

impl Default for DeepSeekV4VisionPreprocessConfig {
    fn default() -> Self {
        Self {
            patch_size: DEFAULT_VISION_PATCH_SIZE,
            merge_size: DEFAULT_VISION_MERGE_SIZE,
            image_min_pixels: DEFAULT_VISION_MIN_PIXELS,
            max_image_tokens: DEFAULT_VISION_MAX_IMAGE_TOKENS,
            image_mean: DEFAULT_VISION_IMAGE_MEAN,
            image_std: DEFAULT_VISION_IMAGE_STD,
        }
    }
}

impl DeepSeekV4VisionPreprocessConfig {
    /// Validates geometry, token budget, and normalization parameters.
    pub fn validate(&self) -> Result<(), VisionPreprocessError> {
        if self.patch_size == 0 {
            return Err(VisionPreprocessError::InvalidConfig(
                "patch_size must be greater than zero".to_string(),
            ));
        }
        if self.merge_size == 0 {
            return Err(VisionPreprocessError::InvalidConfig(
                "merge_size must be greater than zero".to_string(),
            ));
        }
        let cell = self.patch_size.checked_mul(self.merge_size).ok_or(
            VisionPreprocessError::ArithmeticOverflow("patch_size * merge_size"),
        )?;
        if u32::try_from(cell).is_err() {
            return Err(VisionPreprocessError::InvalidConfig(
                "patch_size * merge_size exceeds u32 range".to_string(),
            ));
        }
        // Minimum non-empty grid is 1x1 merged tokens: 1 * (1 + 1) + 2 = 4.
        if self.max_image_tokens < 4 {
            return Err(VisionPreprocessError::InvalidConfig(format!(
                "max_image_tokens must be at least 4, got {}",
                self.max_image_tokens
            )));
        }
        for (channel, (&mean, &std)) in self
            .image_mean
            .iter()
            .zip(self.image_std.iter())
            .enumerate()
        {
            if !mean.is_finite() {
                return Err(VisionPreprocessError::InvalidConfig(format!(
                    "image_mean[{channel}] must be finite"
                )));
            }
            if !std.is_finite() || std <= 0.0 {
                return Err(VisionPreprocessError::InvalidConfig(format!(
                    "image_std[{channel}] must be finite and greater than zero, got {std}"
                )));
            }
        }
        Ok(())
    }
}

/// Planned canvas, resized content dimensions, padding offsets, and token grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepSeekV4ImageGrid {
    /// Padded canvas width in pixels (divisible by `patch_size`).
    pub best_width: u32,
    /// Padded canvas height in pixels (divisible by `patch_size`).
    pub best_height: u32,
    /// Aspect-preserving resized content width before gray-127 centering pad.
    pub resized_width: u32,
    /// Aspect-preserving resized content height before gray-127 centering pad.
    pub resized_height: u32,
    /// Left gray-127 padding offset in pixels.
    pub pad_left: u32,
    /// Top gray-127 padding offset in pixels.
    pub pad_top: u32,
    /// Patch columns (`best_width / patch_size`).
    pub patch_cols: usize,
    /// Patch rows (`best_height / patch_size`).
    pub patch_rows: usize,
    /// Spatial-merged LLM columns (`patch_cols.div_ceil(merge_size)`).
    pub merged_cols: usize,
    /// Spatial-merged LLM rows (`patch_rows.div_ceil(merge_size)`).
    pub merged_rows: usize,
    /// Total visual tokens (`merged_rows * (merged_cols + 1) + 2`).
    pub token_count: usize,
}

/// Preprocessed `deepseek41v` image buffer, planned grid, and prefix-cache digest.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessedDeepSeekV4Image {
    /// Planned grid geometry and centering offsets.
    pub grid: DeepSeekV4ImageGrid,
    /// Normalized, BF16-RNE-rounded RGB interleaved `[H, W, 3]` (`best_height * best_width * 3`).
    pub pixels_rgb: Vec<f32>,
    /// Domain-separated SHA-256 over raw source bytes, decoded RGB, and canonical grid geometry.
    pub content_digest: [u8; 32],
}

/// Errors returned by `deepseek41v` vision grid planning and preprocessing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionPreprocessError {
    /// Invalid [`DeepSeekV4VisionPreprocessConfig`] parameter.
    InvalidConfig(String),
    /// Image dimensions are zero or collapse under extreme aspect ratio.
    InvalidDimensions {
        width: u32,
        height: u32,
        reason: String,
    },
    /// Supplied RGB slice length does not match `width * height * 3`.
    BufferLengthMismatch { expected: usize, found: usize },
    /// Encoded image decoded footprint exceeds the caller's byte budget.
    DecodedBytesExceeded { limit: usize, demand: u64 },
    /// Image decoding or bounded header probing failed.
    Decode(DecodeError),
    /// Bicubic resampling failed.
    Resample(ResampleError),
    /// Checked integer arithmetic overflowed.
    ArithmeticOverflow(&'static str),
}

impl fmt::Display for VisionPreprocessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => write!(f, "invalid vision preprocess config: {reason}"),
            Self::InvalidDimensions {
                width,
                height,
                reason,
            } => write!(f, "invalid image dimensions {width}x{height}: {reason}"),
            Self::BufferLengthMismatch { expected, found } => write!(
                f,
                "RGB buffer length {found} does not match expected {expected} bytes"
            ),
            Self::DecodedBytesExceeded { limit, demand } => write!(
                f,
                "decoded image byte demand {demand} exceeds caller budget {limit}"
            ),
            Self::Decode(err) => write!(f, "image decode error: {err}"),
            Self::Resample(err) => write!(f, "image resample error: {err}"),
            Self::ArithmeticOverflow(quantity) => {
                write!(f, "{quantity} overflowed checked arithmetic")
            }
        }
    }
}

impl std::error::Error for VisionPreprocessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(err) => Some(err),
            Self::Resample(err) => Some(err),
            _ => None,
        }
    }
}

impl From<DecodeError> for VisionPreprocessError {
    fn from(err: DecodeError) -> Self {
        Self::Decode(err)
    }
}

impl From<ResampleError> for VisionPreprocessError {
    fn from(err: ResampleError) -> Self {
        Self::Resample(err)
    }
}

/// Rounds an `f32` value to IEEE-754 `bfloat16` using round-to-nearest-even and
/// widens back to `f32`, matching `ggml_fp32_to_bf16` / `ggml_bf16_to_fp32`.
#[inline]
pub fn round_f32_to_bf16_rne(value: f32) -> f32 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        let quiet_nan_bf16 = ((bits >> 16) | 0x0040) as u16;
        return f32::from_bits(u32::from(quiet_nan_bf16) << 16);
    }
    let rounding_bias = 0x7fff_u32.wrapping_add((bits >> 16) & 1);
    let bf16_bits = (bits.wrapping_add(rounding_bias) >> 16) as u16;
    f32::from_bits(u32::from(bf16_bits) << 16)
}

fn token_count_for(
    best_height: usize,
    best_width: usize,
    patch_size: usize,
    merge_size: usize,
) -> Result<(usize, usize, usize, usize, usize), VisionPreprocessError> {
    let patch_rows = best_height / patch_size;
    let patch_cols = best_width / patch_size;
    let merged_rows = patch_rows.div_ceil(merge_size);
    let merged_cols = patch_cols.div_ceil(merge_size);
    let token_count = merged_cols
        .checked_add(1)
        .and_then(|row_tokens| merged_rows.checked_mul(row_tokens))
        .and_then(|grid_tokens| grid_tokens.checked_add(2))
        .ok_or(VisionPreprocessError::ArithmeticOverflow("token_count"))?;
    Ok((
        patch_cols,
        patch_rows,
        merged_cols,
        merged_rows,
        token_count,
    ))
}

/// Plans the `deepseek41v` canvas grid and `PIL ImageOps.pad` centering geometry.
///
/// Mirrors `mtmd_image_preprocessor_deepseek41v::plan_grid` and the sizing math
/// of `mtmd_image_preprocessor_deepseek41v::preprocess` verbatim.
pub fn plan_grid(
    width: u32,
    height: u32,
    config: &DeepSeekV4VisionPreprocessConfig,
) -> Result<DeepSeekV4ImageGrid, VisionPreprocessError> {
    config.validate()?;
    if width == 0 || height == 0 {
        return Err(VisionPreprocessError::InvalidDimensions {
            width,
            height,
            reason: "width and height must be greater than zero".to_string(),
        });
    }

    let p = config.patch_size;
    let r = config.merge_size;
    let min_pixels = config.image_min_pixels;
    let max_n_token = config.max_image_tokens;

    let mut w =
        usize::try_from(width).map_err(|_| VisionPreprocessError::ArithmeticOverflow("width"))?;
    let mut h =
        usize::try_from(height).map_err(|_| VisionPreprocessError::ArithmeticOverflow("height"))?;

    let area = (w as u64)
        .checked_mul(h as u64)
        .ok_or(VisionPreprocessError::ArithmeticOverflow("width * height"))?;
    if min_pixels > 0 && area > 0 && area < min_pixels as u64 {
        let ratio = (min_pixels as f64 / area as f64).sqrt();
        w = ((w as f64) * ratio) as usize;
        h = ((h as f64) * ratio) as usize;
        if w == 0 || h == 0 {
            return Err(VisionPreprocessError::InvalidDimensions {
                width,
                height,
                reason: "upscaled dimensions collapsed to zero".to_string(),
            });
        }
    }

    let mut best_width = w
        .div_ceil(p)
        .checked_mul(p)
        .ok_or(VisionPreprocessError::ArithmeticOverflow("best_width"))?;
    let mut best_height = h
        .div_ceil(p)
        .checked_mul(p)
        .ok_or(VisionPreprocessError::ArithmeticOverflow("best_height"))?;

    let (_, _, _, _, initial_tokens) = token_count_for(best_height, best_width, p, r)?;
    if initial_tokens > max_n_token {
        let ratio = (h as f64) / (w as f64);
        let max_w_f = (((max_n_token - 2) as f64) / ratio + 0.25).sqrt() - 0.5;
        let max_h_f = max_w_f * ratio;
        let cell = p
            .checked_mul(r)
            .ok_or(VisionPreprocessError::ArithmeticOverflow("cell"))?;
        if max_w_f < 1.0 {
            best_height = ((max_n_token - 2) / 2)
                .checked_mul(cell)
                .ok_or(VisionPreprocessError::ArithmeticOverflow("best_height"))?;
            best_width = cell;
        } else if max_h_f < 1.0 {
            best_height = cell;
            best_width = (max_n_token - 3)
                .checked_mul(cell)
                .ok_or(VisionPreprocessError::ArithmeticOverflow("best_width"))?;
        } else {
            let beta = ((max_w_f.floor() * (cell as f64)) / (w as f64))
                .min((max_h_f.floor() * (cell as f64)) / (h as f64));
            let bh_patches = ((h as f64) * beta / (p as f64)).floor() as usize;
            let bw_patches = ((w as f64) * beta / (p as f64)).floor() as usize;
            best_height = bh_patches
                .checked_mul(p)
                .ok_or(VisionPreprocessError::ArithmeticOverflow("best_height"))?;
            best_width = bw_patches
                .checked_mul(p)
                .ok_or(VisionPreprocessError::ArithmeticOverflow("best_width"))?;
        }
    }

    if best_width == 0 || best_height == 0 {
        return Err(VisionPreprocessError::InvalidDimensions {
            width,
            height,
            reason: "planned canvas collapsed to zero".to_string(),
        });
    }

    let (patch_cols, patch_rows, merged_cols, merged_rows, token_count) =
        token_count_for(best_height, best_width, p, r)?;
    if token_count > max_n_token {
        return Err(VisionPreprocessError::InvalidDimensions {
            width,
            height,
            reason: format!("planned token_count {token_count} exceeds budget {max_n_token}"),
        });
    }

    let best_width_u32 = u32::try_from(best_width)
        .map_err(|_| VisionPreprocessError::ArithmeticOverflow("best_width"))?;
    let best_height_u32 = u32::try_from(best_height)
        .map_err(|_| VisionPreprocessError::ArithmeticOverflow("best_height"))?;

    // PIL ImageOps.pad(color=127): ImageOps.contain then centered paste; Python round is half-to-even.
    let mut new_w = best_width;
    let mut new_h = best_height;
    let im_ratio = f64::from(width) / f64::from(height);
    let dest_ratio = (best_width as f64) / (best_height as f64);
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            new_h = (f64::from(height) / f64::from(width) * (best_width as f64)).round_ties_even()
                as usize;
        } else {
            new_w = (f64::from(width) / f64::from(height) * (best_height as f64)).round_ties_even()
                as usize;
        }
    }

    if new_w == 0 || new_h == 0 {
        return Err(VisionPreprocessError::InvalidDimensions {
            width,
            height,
            reason: "aspect-preserving resized extent collapsed to zero".to_string(),
        });
    }

    let resized_width = u32::try_from(new_w)
        .map_err(|_| VisionPreprocessError::ArithmeticOverflow("resized_width"))?;
    let resized_height = u32::try_from(new_h)
        .map_err(|_| VisionPreprocessError::ArithmeticOverflow("resized_height"))?;

    let (pad_left, pad_top) = if new_w == best_width && new_h == best_height {
        (0, 0)
    } else {
        let off_x = ((best_width - new_w) as f64 * 0.5).round_ties_even() as u32;
        let off_y = ((best_height - new_h) as f64 * 0.5).round_ties_even() as u32;
        (off_x, off_y)
    };

    Ok(DeepSeekV4ImageGrid {
        best_width: best_width_u32,
        best_height: best_height_u32,
        resized_width,
        resized_height,
        pad_left,
        pad_top,
        patch_cols,
        patch_rows,
        merged_cols,
        merged_rows,
        token_count,
    })
}

fn build_bf16_norm_lut(config: &DeepSeekV4VisionPreprocessConfig) -> [[f32; 256]; RGB_CHANNELS] {
    let mut lut = [[0.0f32; 256]; RGB_CHANNELS];
    for (channel_lut, (&mean, &std)) in lut
        .iter_mut()
        .zip(config.image_mean.iter().zip(config.image_std.iter()))
    {
        for (sample, slot) in channel_lut.iter_mut().enumerate() {
            let normalized = (f32::from(sample as u8) / 255.0f32 - mean) / std;
            *slot = round_f32_to_bf16_rne(normalized);
        }
    }
    lut
}

fn compute_content_digest(
    raw_source_bytes: &[u8],
    rgb: &[u8],
    grid: &DeepSeekV4ImageGrid,
    config: &DeepSeekV4VisionPreprocessConfig,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(DIGEST_DOMAIN_TAG);
    hasher.update((raw_source_bytes.len() as u64).to_le_bytes());
    hasher.update(raw_source_bytes);
    hasher.update((rgb.len() as u64).to_le_bytes());
    hasher.update(rgb);
    hasher.update(grid.best_width.to_le_bytes());
    hasher.update(grid.best_height.to_le_bytes());
    hasher.update((grid.merged_cols as u64).to_le_bytes());
    hasher.update((grid.merged_rows as u64).to_le_bytes());
    hasher.update((config.patch_size as u64).to_le_bytes());
    hasher.update((config.merge_size as u64).to_le_bytes());
    for &mean in &config.image_mean {
        hasher.update(mean.to_le_bytes());
    }
    for &std in &config.image_std {
        hasher.update(std.to_le_bytes());
    }
    hasher.finalize().into()
}

/// Preprocesses an interleaved 8-bit RGB buffer into normalized BF16-RNE `f32`
/// pixels on the planned `deepseek41v` canvas, along with its SHA-256 digest.
pub fn preprocess_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    raw_source_bytes: &[u8],
    config: &DeepSeekV4VisionPreprocessConfig,
) -> Result<PreprocessedDeepSeekV4Image, VisionPreprocessError> {
    config.validate()?;
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|px| px.checked_mul(RGB_CHANNELS))
        .ok_or(VisionPreprocessError::ArithmeticOverflow(
            "width * height * 3",
        ))?;
    if rgb.len() != expected {
        return Err(VisionPreprocessError::BufferLengthMismatch {
            expected,
            found: rgb.len(),
        });
    }

    let grid = plan_grid(width, height, config)?;
    let lut = build_bf16_norm_lut(config);

    let resized_owned;
    let content_rgb: &[u8] = if grid.resized_width == width && grid.resized_height == height {
        rgb
    } else {
        resized_owned = resample_bicubic(
            rgb,
            width,
            height,
            RGB_CHANNELS,
            grid.resized_width,
            grid.resized_height,
        )?;
        &resized_owned
    };

    let bw = grid.best_width as usize;
    let bh = grid.best_height as usize;
    let rw = grid.resized_width as usize;
    let rh = grid.resized_height as usize;
    let total_elems = bw
        .checked_mul(bh)
        .and_then(|px| px.checked_mul(RGB_CHANNELS))
        .ok_or(VisionPreprocessError::ArithmeticOverflow(
            "canvas element count",
        ))?;

    let mut pixels_rgb = if rw == bw && rh == bh {
        vec![0.0f32; total_elems]
    } else {
        let pad_pixel = [
            lut[0][usize::from(PAD_GRAY_VALUE)],
            lut[1][usize::from(PAD_GRAY_VALUE)],
            lut[2][usize::from(PAD_GRAY_VALUE)],
        ];
        let mut buf = Vec::with_capacity(total_elems);
        for _ in 0..bw.saturating_mul(bh) {
            buf.extend_from_slice(&pad_pixel);
        }
        buf
    };

    let dst_row_stride = bw * RGB_CHANNELS;
    let src_row_stride = rw * RGB_CHANNELS;
    let pad_top = grid.pad_top as usize;
    let pad_left_elems = (grid.pad_left as usize) * RGB_CHANNELS;

    for (dst_row, src_row) in pixels_rgb
        .chunks_exact_mut(dst_row_stride)
        .skip(pad_top)
        .take(rh)
        .zip(content_rgb.chunks_exact(src_row_stride))
    {
        let target = &mut dst_row[pad_left_elems..pad_left_elems + src_row_stride];
        for (dst_px, src_px) in target
            .as_chunks_mut::<RGB_CHANNELS>()
            .0
            .iter_mut()
            .zip(src_row.as_chunks::<RGB_CHANNELS>().0.iter())
        {
            dst_px[0] = lut[0][usize::from(src_px[0])];
            dst_px[1] = lut[1][usize::from(src_px[1])];
            dst_px[2] = lut[2][usize::from(src_px[2])];
        }
    }

    let content_digest = compute_content_digest(raw_source_bytes, rgb, &grid, config);

    Ok(PreprocessedDeepSeekV4Image {
        grid,
        pixels_rgb,
        content_digest,
    })
}

/// Probes, checks decoded byte budget, decodes an encoded image (`PNG`/`JPEG`/`WebP`),
/// and preprocesses it into a normalized BF16-RNE `PreprocessedDeepSeekV4Image`.
pub fn preprocess_encoded_image(
    encoded_bytes: &[u8],
    max_decoded_bytes: usize,
    config: &DeepSeekV4VisionPreprocessConfig,
) -> Result<PreprocessedDeepSeekV4Image, VisionPreprocessError> {
    config.validate()?;
    let window = &encoded_bytes[..encoded_bytes.len().min(HEADER_WINDOW_BYTES)];
    let probed = probe_dimensions(window)?;
    if probed.width == 0 || probed.height == 0 {
        return Err(VisionPreprocessError::InvalidDimensions {
            width: probed.width,
            height: probed.height,
            reason: "encoded header reports zero dimension".to_string(),
        });
    }
    let cost = decoded_cost(probed)?;
    let rgb_bytes = cost
        .pixels
        .checked_mul(RGB_BYTES_PER_PIXEL)
        .ok_or(VisionPreprocessError::ArithmeticOverflow("rgb_bytes"))?;
    let demand = cost.bytes.max(rgb_bytes);
    if demand > max_decoded_bytes as u64 {
        return Err(VisionPreprocessError::DecodedBytesExceeded {
            limit: max_decoded_bytes,
            demand,
        });
    }

    let (width, height, rgb) = decode_to_rgb(encoded_bytes)?;
    if (rgb.len() as u64) > max_decoded_bytes as u64 {
        return Err(VisionPreprocessError::DecodedBytesExceeded {
            limit: max_decoded_bytes,
            demand: rgb.len() as u64,
        });
    }
    preprocess_rgb(&rgb, width, height, encoded_bytes, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_cfg() -> DeepSeekV4VisionPreprocessConfig {
        DeepSeekV4VisionPreprocessConfig::default()
    }

    #[test]
    fn plan_grid_tiny_images_upscale_to_min_pixels() {
        let cfg = default_cfg();

        // 100x100 -> ratio=5.44 -> 544x544 -> align(14)=546x546 (39x39 patches, 13x13 merged)
        let g100 = plan_grid(100, 100, &cfg).expect("100x100");
        assert_eq!(g100.best_width, 546);
        assert_eq!(g100.best_height, 546);
        assert_eq!(g100.resized_width, 546);
        assert_eq!(g100.resized_height, 546);
        assert_eq!((g100.pad_left, g100.pad_top), (0, 0));
        assert_eq!((g100.patch_cols, g100.patch_rows), (39, 39));
        assert_eq!((g100.merged_cols, g100.merged_rows), (13, 13));
        assert_eq!(g100.token_count, 13 * 14 + 2);
        assert!(g100.token_count <= cfg.max_image_tokens);

        // 64x32 -> ratio=sqrt(295936/2048)=12.0208 -> w=769, h=384 -> align(14)=770x392
        // ImageOps.pad uses orig 64x32: im_ratio=2.0 > 770/392 -> new_h=round(385)=385, off_y=round_even(3.5)=4
        let g64 = plan_grid(64, 32, &cfg).expect("64x32");
        assert_eq!(g64.best_width, 770);
        assert_eq!(g64.best_height, 392);
        assert_eq!(g64.resized_width, 770);
        assert_eq!(g64.resized_height, 385);
        assert_eq!((g64.pad_left, g64.pad_top), (0, 4));
        assert_eq!((g64.patch_cols, g64.patch_rows), (55, 28));
        assert_eq!((g64.merged_cols, g64.merged_rows), (19, 10));
        assert_eq!(g64.token_count, 10 * 20 + 2);
        assert!(g64.token_count <= cfg.max_image_tokens);
    }

    #[test]
    fn plan_grid_standard_square_landscape_portrait_and_aspects() {
        let cfg = default_cfg();

        // 672x672: exact multiple of 42, above min_pixels, under max_image_tokens
        let g672 = plan_grid(672, 672, &cfg).expect("672x672");
        assert_eq!((g672.best_width, g672.best_height), (672, 672));
        assert_eq!((g672.resized_width, g672.resized_height), (672, 672));
        assert_eq!((g672.pad_left, g672.pad_top), (0, 0));
        assert_eq!((g672.merged_cols, g672.merged_rows), (16, 16));
        assert_eq!(g672.token_count, 16 * 17 + 2);

        // 1024x1024 -> align(14)=1036x1036 (74x74 patches, 25x25 merged, 652 tokens)
        let g1024 = plan_grid(1024, 1024, &cfg).expect("1024x1024");
        assert_eq!((g1024.best_width, g1024.best_height), (1036, 1036));
        assert_eq!((g1024.resized_width, g1024.resized_height), (1036, 1036));
        assert_eq!((g1024.pad_left, g1024.pad_top), (0, 0));
        assert_eq!((g1024.merged_cols, g1024.merged_rows), (25, 25));
        assert_eq!(g1024.token_count, 652);

        // 1920x1080 -> exceeds 1024 -> solver gives 1708x966, resized 1708x961, pad_top=round_even(2.5)=2
        let g1080p = plan_grid(1920, 1080, &cfg).expect("1920x1080");
        assert_eq!((g1080p.best_width, g1080p.best_height), (1708, 966));
        assert_eq!((g1080p.resized_width, g1080p.resized_height), (1708, 961));
        assert_eq!((g1080p.pad_left, g1080p.pad_top), (0, 2));
        assert_eq!((g1080p.merged_cols, g1080p.merged_rows), (41, 23));
        assert_eq!(g1080p.token_count, 23 * 42 + 2);
        assert!(g1080p.token_count <= cfg.max_image_tokens);

        // 4000x3000 -> solver gives 1512x1134 (36x27 merged, 1001 tokens)
        let g4k = plan_grid(4000, 3000, &cfg).expect("4000x3000");
        assert_eq!((g4k.best_width, g4k.best_height), (1512, 1134));
        assert_eq!((g4k.resized_width, g4k.resized_height), (1512, 1134));
        assert_eq!((g4k.pad_left, g4k.pad_top), (0, 0));
        assert_eq!((g4k.merged_cols, g4k.merged_rows), (36, 27));
        assert_eq!(g4k.token_count, 27 * 37 + 2);
        assert!(g4k.token_count <= cfg.max_image_tokens);

        // 1080x1920 -> solver gives 966x1708, resized 961x1708, pad_left=2
        let g_port = plan_grid(1080, 1920, &cfg).expect("1080x1920");
        assert_eq!((g_port.best_width, g_port.best_height), (966, 1708));
        assert_eq!((g_port.resized_width, g_port.resized_height), (961, 1708));
        assert_eq!((g_port.pad_left, g_port.pad_top), (2, 0));
        assert_eq!((g_port.merged_cols, g_port.merged_rows), (23, 41));
        assert_eq!(g_port.token_count, 41 * 24 + 2);
        assert!(g_port.token_count <= cfg.max_image_tokens);

        // 4000x100 -> 4004x112 (no stretch path in deepseek41v), 293 tokens <= 1024
        let g_wide = plan_grid(4000, 100, &cfg).expect("4000x100");
        assert_eq!((g_wide.best_width, g_wide.best_height), (4004, 112));
        assert_eq!((g_wide.merged_cols, g_wide.merged_rows), (96, 3));
        assert_eq!(g_wide.token_count, 3 * 97 + 2);
        assert!(g_wide.token_count <= cfg.max_image_tokens);

        // 100x4000 -> 112x4004, 386 tokens <= 1024
        let g_tall = plan_grid(100, 4000, &cfg).expect("100x4000");
        assert_eq!((g_tall.best_width, g_tall.best_height), (112, 4004));
        assert_eq!((g_tall.merged_cols, g_tall.merged_rows), (3, 96));
        assert_eq!(g_tall.token_count, 96 * 4 + 2);
        assert!(g_tall.token_count <= cfg.max_image_tokens);
    }

    #[test]
    fn plan_grid_extreme_solver_branches_match_llama_cpp() {
        let cfg = default_cfg();

        // max_h_f < 1.0 branch: best_height = cell (42), best_width = (max_n_token - 3) * cell
        let g_ultra_wide = plan_grid(60_000, 10, &cfg).expect("60000x10");
        assert_eq!(g_ultra_wide.best_height, 42);
        assert_eq!(g_ultra_wide.best_width, (1024 - 3) * 42);
        assert_eq!(g_ultra_wide.merged_rows, 1);
        assert_eq!(g_ultra_wide.merged_cols, 1021);
        assert_eq!(g_ultra_wide.token_count, 1024);

        // max_w_f < 1.0 branch: best_height = ((max_n_token - 2) / 2) * cell, best_width = cell (42)
        let g_ultra_tall = plan_grid(10, 60_000, &cfg).expect("10x60000");
        assert_eq!(g_ultra_tall.best_width, 42);
        assert_eq!(g_ultra_tall.best_height, ((1024 - 2) / 2) * 42);
        assert_eq!(g_ultra_tall.merged_cols, 1);
        assert_eq!(g_ultra_tall.merged_rows, 511);
        assert_eq!(g_ultra_tall.token_count, 1024);
    }

    #[test]
    fn bf16_round_to_nearest_even_handles_ties_signs_and_subnormals() {
        // +0.0 and -0.0 preserve sign
        assert_eq!(round_f32_to_bf16_rne(0.0_f32).to_bits(), 0x0000_0000);
        assert_eq!(round_f32_to_bf16_rne(-0.0_f32).to_bits(), 0x8000_0000);

        // Exact tie with even LSB (0x3f80_8000 -> 0x3f80_0000) rounds down to even
        let tie_even = f32::from_bits(0x3f80_8000);
        assert_eq!(round_f32_to_bf16_rne(tie_even).to_bits(), 0x3f80_0000);

        // Exact tie with odd LSB (0x3f81_8000 -> 0x3f82_0000) rounds up to even
        let tie_odd = f32::from_bits(0x3f81_8000);
        assert_eq!(round_f32_to_bf16_rne(tie_odd).to_bits(), 0x3f82_0000);

        // Negative ties mirror symmetry
        let neg_tie_even = f32::from_bits(0xbf80_8000);
        assert_eq!(round_f32_to_bf16_rne(neg_tie_even).to_bits(), 0xbf80_0000);
        let neg_tie_odd = f32::from_bits(0xbf81_8000);
        assert_eq!(round_f32_to_bf16_rne(neg_tie_odd).to_bits(), 0xbf82_0000);

        // Just above tie rounds up even when LSB is even
        let above_tie = f32::from_bits(0x3f80_8001);
        assert_eq!(round_f32_to_bf16_rne(above_tie).to_bits(), 0x3f81_0000);

        // Subnormal -> normal boundary: largest f32 subnormal-in-bf16 (0x007f_ffff -> 0x0080_0000)
        let sub_to_norm = f32::from_bits(0x007f_ffff);
        assert_eq!(round_f32_to_bf16_rne(sub_to_norm).to_bits(), 0x0080_0000);
        // Subnormal tie to even
        let sub_tie_even = f32::from_bits(0x0000_8000);
        assert_eq!(round_f32_to_bf16_rne(sub_tie_even).to_bits(), 0x0000_0000);
        let sub_tie_odd = f32::from_bits(0x0001_8000);
        assert_eq!(round_f32_to_bf16_rne(sub_tie_odd).to_bits(), 0x0002_0000);

        // Infinity and NaN
        assert_eq!(
            round_f32_to_bf16_rne(f32::INFINITY).to_bits(),
            f32::INFINITY.to_bits()
        );
        assert_eq!(
            round_f32_to_bf16_rne(f32::NEG_INFINITY).to_bits(),
            f32::NEG_INFINITY.to_bits()
        );
        assert!(round_f32_to_bf16_rne(f32::NAN).is_nan());
    }

    #[test]
    fn preprocess_rgb_applies_half_to_even_centering_and_gray_127_pad() {
        // Choose dimensions that produce asymmetric odd gaps (best_width - new_w = 5 => pad_left = 2)
        // and verify exact pad pixel coordinates equal BF16-RNE((127 / 255 - 0.5) / 0.5).
        let cfg = DeepSeekV4VisionPreprocessConfig {
            image_min_pixels: 0,
            ..default_cfg()
        };
        let src_w = 1920_u32;
        let src_h = 1080_u32;
        let rgb = vec![255_u8; (src_w as usize) * (src_h as usize) * 3];
        let out = preprocess_rgb(&rgb, src_w, src_h, b"white-1080p", &cfg).expect("preprocess");

        assert_eq!(out.grid.best_width, 1708);
        assert_eq!(out.grid.best_height, 966);
        assert_eq!(out.grid.resized_width, 1708);
        assert_eq!(out.grid.resized_height, 961);
        assert_eq!(out.grid.pad_left, 0);
        assert_eq!(out.grid.pad_top, 2);
        assert_eq!(out.pixels_rgb.len(), 1708 * 966 * 3);

        let expected_pad = round_f32_to_bf16_rne((127.0_f32 / 255.0_f32 - 0.5_f32) / 0.5_f32);
        let expected_white = round_f32_to_bf16_rne((255.0_f32 / 255.0_f32 - 0.5_f32) / 0.5_f32);
        assert_eq!(expected_white, 1.0_f32);

        let bw = out.grid.best_width as usize;
        // Top 2 rows (y = 0, 1) are gray-127 padding
        for row_idx in 0..2_usize {
            let row = &out.pixels_rgb[row_idx * bw * 3..(row_idx + 1) * bw * 3];
            assert!(row.iter().all(|&v| v == expected_pad));
        }
        // Interior rows (y = 2..963) are white (1.0)
        for row_idx in 2..963_usize {
            let row = &out.pixels_rgb[row_idx * bw * 3..(row_idx + 1) * bw * 3];
            assert!(row.iter().all(|&v| v == expected_white));
        }
        // Bottom 3 rows (y = 963, 964, 965) are gray-127 padding
        for row_idx in 963..966_usize {
            let row = &out.pixels_rgb[row_idx * bw * 3..(row_idx + 1) * bw * 3];
            assert!(row.iter().all(|&v| v == expected_pad));
        }

        // Also test horizontal half-to-even pad_left = 2 on portrait 1080x1920
        let p_rgb = vec![0_u8; 1080 * 1920 * 3];
        let p_out = preprocess_rgb(&p_rgb, 1080, 1920, b"black-portrait", &cfg).expect("portrait");
        assert_eq!(p_out.grid.pad_left, 2);
        assert_eq!(p_out.grid.pad_top, 0);
        assert_eq!(p_out.grid.resized_width, 961);
        let p_bw = p_out.grid.best_width as usize;
        let expected_black = round_f32_to_bf16_rne((0.0_f32 / 255.0_f32 - 0.5_f32) / 0.5_f32);
        assert_eq!(expected_black, -1.0_f32);
        for row in p_out.pixels_rgb.chunks_exact(p_bw * 3) {
            assert_eq!(&row[0..6], &[expected_pad; 6]);
            assert_eq!(&row[6..6 + 961 * 3], &vec![expected_black; 961 * 3][..]);
            assert_eq!(&row[6 + 961 * 3..], &[expected_pad; 9]);
        }
    }

    #[test]
    fn content_digest_distinguishes_one_pixel_changes_and_matches_identical_inputs() {
        let cfg = default_cfg();
        let rgb_a = vec![42_u8; 64 * 64 * 3];
        let mut rgb_b = rgb_a.clone();
        rgb_b[0] = 43;

        let out_a1 = preprocess_rgb(&rgb_a, 64, 64, &rgb_a, &cfg).expect("a1");
        let out_a2 = preprocess_rgb(&rgb_a, 64, 64, &rgb_a, &cfg).expect("a2");
        let out_b = preprocess_rgb(&rgb_b, 64, 64, &rgb_b, &cfg).expect("b");
        assert_eq!(out_a1.content_digest, out_a2.content_digest);
        assert_ne!(out_a1.content_digest, out_b.content_digest);

        // Even with identical raw_source_bytes slice, 1-pixel difference in rgb still changes digest
        let out_a_empty_raw = preprocess_rgb(&rgb_a, 64, 64, &[], &cfg).expect("a_empty");
        let out_b_empty_raw = preprocess_rgb(&rgb_b, 64, 64, &[], &cfg).expect("b_empty");
        assert_ne!(
            out_a_empty_raw.content_digest,
            out_b_empty_raw.content_digest
        );
    }

    #[test]
    fn failure_paths_refuse_invalid_inputs_cleanly() {
        let cfg = default_cfg();

        // 0x0 dimensions
        assert!(matches!(
            plan_grid(0, 0, &cfg),
            Err(VisionPreprocessError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            plan_grid(0, 64, &cfg),
            Err(VisionPreprocessError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            plan_grid(64, 0, &cfg),
            Err(VisionPreprocessError::InvalidDimensions { .. })
        ));

        // Wrong RGB buffer length
        let short_rgb = vec![0_u8; 64 * 64 * 3 - 1];
        assert!(matches!(
            preprocess_rgb(&short_rgb, 64, 64, &[], &cfg),
            Err(VisionPreprocessError::BufferLengthMismatch { .. })
        ));

        // Invalid config: patch_size = 0, merge_size = 0, std = 0.0, max_image_tokens < 4
        let bad_patch = DeepSeekV4VisionPreprocessConfig {
            patch_size: 0,
            ..default_cfg()
        };
        assert!(matches!(
            bad_patch.validate(),
            Err(VisionPreprocessError::InvalidConfig(_))
        ));
        assert!(matches!(
            plan_grid(64, 64, &bad_patch),
            Err(VisionPreprocessError::InvalidConfig(_))
        ));

        let bad_std = DeepSeekV4VisionPreprocessConfig {
            image_std: [0.5, 0.0, 0.5],
            ..default_cfg()
        };
        assert!(matches!(
            bad_std.validate(),
            Err(VisionPreprocessError::InvalidConfig(_))
        ));

        let bad_tokens = DeepSeekV4VisionPreprocessConfig {
            max_image_tokens: 3,
            ..default_cfg()
        };
        assert!(matches!(
            bad_tokens.validate(),
            Err(VisionPreprocessError::InvalidConfig(_))
        ));

        // Corrupt encoded image bytes
        assert!(matches!(
            preprocess_encoded_image(b"not-a-valid-image", 16 * 1024 * 1024, &cfg),
            Err(VisionPreprocessError::Decode(_))
        ));

        // Valid PNG header claiming large size exceeds decoded-size budget before decoding
        let png_bytes = make_minimal_png_bytes(16, 16);
        let decoded_ok =
            preprocess_encoded_image(&png_bytes, 16 * 16 * 3, &cfg).expect("fits exact");
        assert_eq!(decoded_ok.grid.best_width, 546);
        assert!(matches!(
            preprocess_encoded_image(&png_bytes, 16 * 16 * 3 - 1, &cfg),
            Err(VisionPreprocessError::DecodedBytesExceeded { .. })
        ));

        // Encoded PNG larger than HEADER_WINDOW_BYTES (64 KiB) still probes and preprocesses
        let large_png = make_minimal_png_bytes(200, 120);
        assert!(large_png.len() > HEADER_WINDOW_BYTES);
        let decoded_large =
            preprocess_encoded_image(&large_png, 200 * 120 * 3, &cfg).expect("large png fits");
        assert_eq!(decoded_large.grid.best_width, 714);
        assert_eq!(decoded_large.grid.best_height, 434);

        // Non-finite mean and negative std are rejected
        let nan_mean = DeepSeekV4VisionPreprocessConfig {
            image_mean: [f32::NAN, 0.5, 0.5],
            ..default_cfg()
        };
        assert!(matches!(
            nan_mean.validate(),
            Err(VisionPreprocessError::InvalidConfig(_))
        ));
        let neg_std = DeepSeekV4VisionPreprocessConfig {
            image_std: [0.5, -0.5, 0.5],
            ..default_cfg()
        };
        assert!(matches!(
            neg_std.validate(),
            Err(VisionPreprocessError::InvalidConfig(_))
        ));
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    }

    fn make_minimal_png_bytes(width: u32, height: u32) -> Vec<u8> {
        // Minimal uncompressed zlib stream inside IDAT for an 8-bit RGB image with filter=0 per row.
        let row_bytes = (width as usize) * 3 + 1;
        let raw_len = row_bytes * (height as usize);
        let mut raw = vec![0_u8; raw_len];
        for (idx, byte) in raw.iter_mut().enumerate() {
            *byte = if idx % row_bytes == 0 {
                0
            } else {
                (idx % 251) as u8
            };
        }
        let mut zlib = Vec::with_capacity(raw_len + 32);
        zlib.extend_from_slice(&[0x78, 0x01]);
        let mut chunks = raw.chunks(65_535).peekable();
        while let Some(block) = chunks.next() {
            let bfinal = u8::from(chunks.peek().is_none());
            zlib.push(bfinal);
            let len_u16 = block.len() as u16;
            zlib.extend_from_slice(&len_u16.to_le_bytes());
            zlib.extend_from_slice(&(!len_u16).to_le_bytes());
            zlib.extend_from_slice(block);
        }
        // Adler-32
        let mut s1 = 1_u32;
        let mut s2 = 0_u32;
        for &b in &raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        push_png_chunk(&mut out, b"IHDR", &ihdr);
        push_png_chunk(&mut out, b"IDAT", &zlib);
        push_png_chunk(&mut out, b"IEND", &[]);
        out
    }
}
