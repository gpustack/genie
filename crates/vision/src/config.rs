//! Checkpoint-parameterized vision processor configuration.
//!
//! [`VisionProcessorConfig`] carries checkpoint-derived patch geometry, image
//! token caps, video spatial compression ratios, sampling rate, and per-frame
//! token budgets explicitly so planning, resizing, sampling, and limit checks
//! derive their geometry and bounds from the active model without embedding
//! model-specific presets in this crate.

use crate::geometry::PatchGeometry;
use crate::limits::{
    LimitError, RequestLimits, MAX_IMAGES, MAX_MERGED_TOKENS, MAX_PLANNED_AREA, MAX_SAMPLED_FRAMES,
    SAMPLE_FPS,
};
use crate::resample::{OPENCLIP_MEAN, OPENCLIP_STD, PROCESSOR_MEAN, PROCESSOR_STD, RGB_CHANNELS};
use crate::resize::{
    ASPECT_LIMIT, MAX_FRAME_PIXELS, MAX_IMAGE_PIXELS, MIN_FRAME_PIXELS, MIN_IMAGE_PIXELS,
};

/// Default patch edge in source pixels.
pub const DEFAULT_PATCH_SIZE: u32 = 16;
/// Default spatial merge factor per axis.
pub const DEFAULT_MERGE_SIZE: u32 = 2;
/// Default temporal patch size.
pub const DEFAULT_PATCH_TEMPORAL: u32 = 2;
/// Default video spatial compression ratio (no extra pooling).
pub const DEFAULT_VIDEO_COMPRESSION_RATIO: u32 = 1;
/// Default per-image merged visual token cap (`1_048_576 / 32^2`).
pub const DEFAULT_MAX_IMAGE_TOKENS: u64 = 1_024;
/// Default Pixtral longest-edge image cap in pixels.
pub const DEFAULT_PIXTRAL_MAX_IMAGE_SIZE: u32 = 1_540;
/// Default Pixtral patch edge in pixels.
pub const DEFAULT_PIXTRAL_PATCH_SIZE: u32 = 14;
/// Default Pixtral spatial merge factor per axis.
pub const DEFAULT_PIXTRAL_MERGE_SIZE: u32 = 2;

/// Checkpoint-derived parameters controlling image and video preprocessing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionProcessorConfig {
    /// Patch edge in source pixels.
    pub patch_size: u32,
    /// Spatial merge factor per axis.
    pub merge_size: u32,
    /// Source frames folded into one temporal patch.
    pub patch_temporal: u32,
    /// Extra spatial token compression ratio applied to video frames after
    /// `merge_size` spatial merging (`1` = no extra pooling; `4` = `2x2`
    /// spatial pooling). Must be a non-zero perfect square.
    pub video_compression_ratio: u32,
    /// Maximum merged visual tokens admitted for one image.
    pub max_image_tokens: u64,
    /// Minimum planned spatial pixels for image resizing.
    pub min_image_pixels: u64,
    /// Maximum planned spatial pixels for image resizing.
    pub max_image_pixels: u64,
    /// Minimum planned pixels for frame-sequence resizing.
    pub min_frame_pixels: u64,
    /// Maximum planned pixels for frame-sequence resizing (aggregate across
    /// frames when `frame_tokens` is `None`; per-frame when `frame_tokens` is
    /// `Some`).
    pub max_frame_pixels: u64,
    /// Sampling rate over supplied frame timestamps in frames per second.
    pub fps: f64,
    /// Maximum sampled frames admitted per request.
    pub max_frames: u64,
    /// Optional per-temporal-group compressed visual token budget for video
    /// frames (`None` for aggregate pixel resizer; `Some(n)` for per-frame
    /// token budgeting after `merge_size` and `video_compression_ratio`).
    pub frame_tokens: Option<u64>,
    /// Maximum planned spatial area in pixels for one image or one frame.
    pub max_planned_area_pixels: u64,
    /// Maximum images admitted per request.
    pub max_images: u64,
    /// Maximum aggregate visual tokens admitted per request.
    pub max_merged_tokens: u64,
    /// Maximum absolute aspect ratio admitted for images and frames.
    pub max_aspect_ratio: u64,
    /// Optional longest-edge cap in pixels for downscale-only image resizing
    /// (when `Some(edge)`, resizes only if `max(width, height) > edge` and
    /// snaps dimensions up via `ceil` to `patch_size * merge_size` without
    /// applying a minimum-pixel upscale floor).
    pub max_image_size: Option<u32>,
    /// Per-channel normalization mean.
    pub mean: [f32; RGB_CHANNELS],
    /// Per-channel normalization standard deviation.
    pub std: [f32; RGB_CHANNELS],
}

impl Default for VisionProcessorConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl VisionProcessorConfig {
    /// Returns the crate's default processor configuration matching legacy
    /// aggregate-pixel resizing (`patch_size = 16`, `merge_size = 2`,
    /// `patch_temporal = 2`, `max_frames = 64`).
    pub const fn standard() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            patch_temporal: DEFAULT_PATCH_TEMPORAL,
            video_compression_ratio: DEFAULT_VIDEO_COMPRESSION_RATIO,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            min_image_pixels: MIN_IMAGE_PIXELS,
            max_image_pixels: MAX_IMAGE_PIXELS,
            min_frame_pixels: MIN_FRAME_PIXELS,
            max_frame_pixels: MAX_FRAME_PIXELS,
            fps: SAMPLE_FPS,
            max_frames: MAX_SAMPLED_FRAMES,
            frame_tokens: None,
            max_planned_area_pixels: MAX_PLANNED_AREA,
            max_images: MAX_IMAGES,
            max_merged_tokens: MAX_MERGED_TOKENS,
            max_aspect_ratio: ASPECT_LIMIT,
            max_image_size: None,
            mean: PROCESSOR_MEAN,
            std: PROCESSOR_STD,
        }
    }

    /// Build a Pixtral downscale-only longest-edge processor configuration with
    /// OpenCLIP RGB normalization.
    ///
    /// Images larger than `max_image_size` on either axis are downscaled
    /// proportionally so their longest edge fits within `max_image_size`, and
    /// all dimensions are snapped upward (`ceil`) to multiples of
    /// `patch_size * merge_size` without applying a minimum-pixel upscale
    /// floor.
    ///
    /// # Validation contract
    ///
    /// Because this constructor is `const fn` and cannot return `Result`,
    /// zero parameters are clamped only to keep arithmetic total; callers must
    /// run [`Self::validate`] before relying on derived bounds.
    pub const fn pixtral(max_image_size: u32, patch_size: u32, merge_size: u32) -> Self {
        let factor = (patch_size as u64).saturating_mul(merge_size as u64);
        let factor_safe = if factor == 0 { 1 } else { factor };
        let max_edge_snapped = (max_image_size as u64)
            .div_ceil(factor_safe)
            .saturating_mul(factor_safe);
        let max_tokens_per_side = max_edge_snapped / factor_safe;
        let max_image_tokens = max_tokens_per_side.saturating_mul(max_tokens_per_side);
        let max_image_tokens = if max_image_tokens == 0 {
            1
        } else {
            max_image_tokens
        };
        let min_image_pixels = factor_safe.saturating_mul(factor_safe);
        let max_image_pixels = max_edge_snapped.saturating_mul(max_edge_snapped);
        let max_image_pixels = if max_image_pixels == 0 {
            1
        } else {
            max_image_pixels
        };
        let max_merged_tokens = if MAX_MERGED_TOKENS > max_image_tokens {
            MAX_MERGED_TOKENS
        } else {
            max_image_tokens
        };

        Self {
            patch_size,
            merge_size,
            patch_temporal: 1,
            video_compression_ratio: DEFAULT_VIDEO_COMPRESSION_RATIO,
            max_image_tokens,
            min_image_pixels,
            max_image_pixels,
            min_frame_pixels: min_image_pixels,
            max_frame_pixels: max_image_pixels,
            fps: SAMPLE_FPS,
            max_frames: MAX_SAMPLED_FRAMES,
            frame_tokens: None,
            max_planned_area_pixels: max_image_pixels,
            max_images: MAX_IMAGES,
            max_merged_tokens,
            max_aspect_ratio: ASPECT_LIMIT,
            max_image_size: Some(max_image_size),
            mean: OPENCLIP_MEAN,
            std: OPENCLIP_STD,
        }
    }

    /// Build a per-frame-token-budgeted processor configuration from explicit
    /// patch geometry, spatial video compression ratio, image/frame token caps,
    /// sampling FPS, and maximum sampled frames.
    ///
    /// Derives `min_image_pixels`, `max_image_pixels`, `min_frame_pixels`,
    /// `max_frame_pixels`, `max_planned_area_pixels`, and `max_merged_tokens`
    /// from the supplied geometry so pixel ceilings always stay consistent with
    /// `patch_size`, `merge_size`, and `video_compression_ratio`.
    ///
    /// # Validation contract
    ///
    /// Because this constructor is `const fn` and cannot return `Result`,
    /// invalid geometry (such as `video_compression_ratio == 0`, a non-perfect
    /// square `video_compression_ratio` truncated by `isqrt`, or
    /// `patch_temporal == 0`) is coerced only to keep arithmetic total. Callers
    /// must run [`Self::validate`] before relying on derived pixel or token
    /// bounds.
    #[allow(clippy::too_many_arguments)]
    pub const fn with_per_frame_budget(
        patch_size: u32,
        merge_size: u32,
        patch_temporal: u32,
        video_compression_ratio: u32,
        max_image_tokens: u64,
        frame_tokens: u64,
        fps: f64,
        max_frames: u64,
    ) -> Self {
        let factor = (patch_size as u64) * (merge_size as u64);
        let pixels_per_image_token = factor * factor;
        let max_image_pixels = max_image_tokens.saturating_mul(pixels_per_image_token);
        let side = video_compression_ratio.isqrt() as u64;
        let video_factor = factor.saturating_mul(if side == 0 { 1 } else { side });
        let pixels_per_video_token = video_factor.saturating_mul(video_factor);
        let max_frame_pixels = frame_tokens.saturating_mul(pixels_per_video_token);
        let temporal = if patch_temporal == 0 {
            1
        } else {
            patch_temporal as u64
        };
        let max_video_groups = max_frames.div_ceil(temporal);
        let max_merged_tokens = max_video_groups.saturating_mul(frame_tokens);

        Self {
            patch_size,
            merge_size,
            patch_temporal,
            video_compression_ratio,
            max_image_tokens,
            min_image_pixels: pixels_per_image_token,
            max_image_pixels,
            min_frame_pixels: pixels_per_video_token,
            max_frame_pixels,
            fps,
            max_frames,
            frame_tokens: Some(frame_tokens),
            max_planned_area_pixels: max_image_pixels,
            max_images: MAX_IMAGES,
            max_merged_tokens,
            max_aspect_ratio: ASPECT_LIMIT,
            max_image_size: None,
            mean: PROCESSOR_MEAN,
            std: PROCESSOR_STD,
        }
    }

    /// Overrides the optional longest-edge downscale-only cap (`None` uses
    /// pixel-budget image resizing). Callers raising `max_image_size` above
    /// a preset's default should also update `max_image_pixels` /
    /// `max_merged_tokens` so downstream area and token bounds remain consistent.
    pub const fn with_max_image_size(mut self, max_image_size: Option<u32>) -> Self {
        self.max_image_size = max_image_size;
        self
    }

    /// Overrides per-channel normalization `mean` and `std`.
    pub const fn with_normalization(
        mut self,
        mean: [f32; RGB_CHANNELS],
        std: [f32; RGB_CHANNELS],
    ) -> Self {
        self.mean = mean;
        self.std = std;
        self
    }

    /// Overrides the aggregate visual token ceiling (for example to clamp to a
    /// model's active context window).
    pub const fn with_max_merged_tokens(mut self, max_merged_tokens: u64) -> Self {
        self.max_merged_tokens = max_merged_tokens;
        self
    }

    /// Overrides the per-request image count ceiling.
    pub const fn with_max_images(mut self, max_images: u64) -> Self {
        self.max_images = max_images;
        self
    }

    /// Validates all geometry, sampling, pixel, and normalization invariants.
    pub fn validate(&self) -> Result<(), LimitError> {
        let geometry = self.patch_geometry()?;
        let _ = self.video_factor()?;
        if let Some(max_image_size) = self.max_image_size {
            if max_image_size == 0 {
                return Err(LimitError::InvalidConfig {
                    field: "max_image_size",
                    reason: "must be greater than zero",
                });
            }
            if max_image_size < geometry.factor() {
                return Err(LimitError::InvalidConfig {
                    field: "max_image_size",
                    reason: "must be at least patch_size * merge_size",
                });
            }
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(LimitError::InvalidConfig {
                field: "fps",
                reason: "must be finite and positive",
            });
        }
        if self.max_frames == 0 {
            return Err(LimitError::InvalidConfig {
                field: "max_frames",
                reason: "must be greater than zero",
            });
        }
        if self.max_image_tokens == 0 {
            return Err(LimitError::InvalidConfig {
                field: "max_image_tokens",
                reason: "must be greater than zero",
            });
        }
        if self.min_image_pixels == 0 || self.min_image_pixels > self.max_image_pixels {
            return Err(LimitError::InvalidConfig {
                field: "min_image_pixels",
                reason: "must be positive and <= max_image_pixels",
            });
        }
        if self.min_frame_pixels == 0 || self.min_frame_pixels > self.max_frame_pixels {
            return Err(LimitError::InvalidConfig {
                field: "min_frame_pixels",
                reason: "must be positive and <= max_frame_pixels",
            });
        }
        if let Some(frame_tokens) = self.frame_tokens {
            if frame_tokens == 0 {
                return Err(LimitError::InvalidConfig {
                    field: "frame_tokens",
                    reason: "must be greater than zero when specified",
                });
            }
        } else if self.video_compression_ratio > 1 {
            return Err(LimitError::InvalidConfig {
                field: "frame_tokens",
                reason: "must be set when video_compression_ratio > 1",
            });
        }
        if self.max_planned_area_pixels == 0 {
            return Err(LimitError::InvalidConfig {
                field: "max_planned_area_pixels",
                reason: "must be greater than zero",
            });
        }
        if self.max_aspect_ratio == 0 {
            return Err(LimitError::InvalidConfig {
                field: "max_aspect_ratio",
                reason: "must be greater than zero",
            });
        }
        if self.mean.iter().any(|value| !value.is_finite()) {
            return Err(LimitError::InvalidConfig {
                field: "mean",
                reason: "must contain only finite values",
            });
        }
        if self
            .std
            .iter()
            .any(|value| !value.is_finite() || *value == 0.0)
        {
            return Err(LimitError::InvalidConfig {
                field: "std",
                reason: "must contain only finite non-zero values",
            });
        }
        Ok(())
    }

    /// Builds the checked [`PatchGeometry`] for this processor configuration.
    pub fn patch_geometry(&self) -> Result<PatchGeometry, LimitError> {
        PatchGeometry::new(self.patch_size, self.patch_temporal, self.merge_size)
    }

    /// Exact integer square root of `video_compression_ratio` (spatial pooling
    /// stride per axis after `merge_size`).
    pub fn video_compression_side(&self) -> Result<u32, LimitError> {
        if self.video_compression_ratio == 0 {
            return Err(LimitError::InvalidConfig {
                field: "video_compression_ratio",
                reason: "must be greater than zero",
            });
        }
        let side = self.video_compression_ratio.isqrt();
        if side.checked_mul(side) != Some(self.video_compression_ratio) {
            return Err(LimitError::InvalidConfig {
                field: "video_compression_ratio",
                reason: "must be a perfect square",
            });
        }
        Ok(side)
    }

    /// Pixel alignment granularity for video frames:
    /// `patch_size * merge_size * isqrt(video_compression_ratio)`.
    pub fn video_factor(&self) -> Result<u32, LimitError> {
        let geometry = self.patch_geometry()?;
        let side = self.video_compression_side()?;
        geometry
            .factor()
            .checked_mul(side)
            .ok_or(LimitError::ArithmeticOverflow {
                quantity: "video alignment factor",
            })
    }

    /// Returns the request-level image and merged-token limits derived from this
    /// configuration.
    pub const fn request_limits(&self) -> RequestLimits {
        RequestLimits::new(self.max_images, self.max_merged_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_default_matches_legacy_constants() {
        let cfg = VisionProcessorConfig::default();
        assert_eq!(cfg, VisionProcessorConfig::standard());
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.patch_temporal, 2);
        assert_eq!(cfg.video_compression_ratio, 1);
        assert_eq!(cfg.max_image_tokens, 1_024);
        assert_eq!(cfg.min_image_pixels, MIN_IMAGE_PIXELS);
        assert_eq!(cfg.max_image_pixels, MAX_IMAGE_PIXELS);
        assert_eq!(cfg.min_frame_pixels, MIN_FRAME_PIXELS);
        assert_eq!(cfg.max_frame_pixels, MAX_FRAME_PIXELS);
        assert_eq!(cfg.fps, SAMPLE_FPS);
        assert_eq!(cfg.max_frames, MAX_SAMPLED_FRAMES);
        assert_eq!(cfg.frame_tokens, None);
        assert_eq!(cfg.max_planned_area_pixels, MAX_PLANNED_AREA);
        assert_eq!(cfg.max_images, MAX_IMAGES);
        assert_eq!(cfg.max_merged_tokens, MAX_MERGED_TOKENS);
        assert_eq!(cfg.max_aspect_ratio, ASPECT_LIMIT);
        assert_eq!(cfg.mean, PROCESSOR_MEAN);
        assert_eq!(cfg.std, PROCESSOR_STD);
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.video_compression_side().expect("side"), 1);
        assert_eq!(cfg.video_factor().expect("factor"), 32);
    }

    #[test]
    fn per_frame_budget_derives_consistent_pixel_and_token_ceilings() {
        let cfg = VisionProcessorConfig::with_per_frame_budget(14, 2, 2, 4, 4_096, 256, 2.0, 600);
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.patch_temporal, 2);
        assert_eq!(cfg.video_compression_ratio, 4);
        assert_eq!(cfg.max_image_tokens, 4_096);
        assert_eq!(cfg.fps, 2.0);
        assert_eq!(cfg.max_frames, 600);
        assert_eq!(cfg.frame_tokens, Some(256));
        assert_eq!(cfg.max_image_pixels, 4_096 * 28 * 28);
        assert_eq!(cfg.max_planned_area_pixels, 3_211_264);
        assert_eq!(cfg.max_frame_pixels, 256 * 56 * 56);
        assert_eq!(cfg.max_merged_tokens, 300 * 256);
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.video_compression_side().expect("side"), 2);
        assert_eq!(cfg.video_factor().expect("video factor"), 56);
    }

    #[test]
    fn invalid_configs_are_refused_by_field_name() {
        let base = VisionProcessorConfig::with_per_frame_budget(14, 2, 2, 4, 4_096, 256, 2.0, 600);
        let mut bad = base;
        bad.video_compression_ratio = 3;
        assert_eq!(
            bad.validate(),
            Err(LimitError::InvalidConfig {
                field: "video_compression_ratio",
                reason: "must be a perfect square",
            })
        );

        let mut zero_fps = base;
        zero_fps.fps = 0.0;
        assert!(matches!(
            zero_fps.validate(),
            Err(LimitError::InvalidConfig { field: "fps", .. })
        ));

        let mut zero_frame_tokens = base;
        zero_frame_tokens.frame_tokens = Some(0);
        assert!(matches!(
            zero_frame_tokens.validate(),
            Err(LimitError::InvalidConfig {
                field: "frame_tokens",
                ..
            })
        ));

        let mut missing_frame_tokens = base;
        missing_frame_tokens.frame_tokens = None;
        assert!(matches!(
            missing_frame_tokens.validate(),
            Err(LimitError::InvalidConfig {
                field: "frame_tokens",
                ..
            })
        ));

        let mut zero_std = base;
        zero_std.std = [0.5, 0.0, 0.5];
        assert!(matches!(
            zero_std.validate(),
            Err(LimitError::InvalidConfig { field: "std", .. })
        ));
    }

    #[test]
    fn pixtral_preset_configures_longest_edge_and_openclip_normalization() {
        let cfg = VisionProcessorConfig::pixtral(1_540, 14, 2);
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.patch_temporal, 1);
        assert_eq!(cfg.video_compression_ratio, 1);
        assert_eq!(cfg.max_image_size, Some(1_540));
        assert_eq!(cfg.min_image_pixels, 28 * 28);
        assert_eq!(cfg.max_image_pixels, 1_540 * 1_540);
        assert_eq!(cfg.max_planned_area_pixels, 1_540 * 1_540);
        assert_eq!(cfg.max_image_tokens, 55 * 55);
        assert_eq!(cfg.mean, crate::resample::OPENCLIP_MEAN);
        assert_eq!(cfg.std, crate::resample::OPENCLIP_STD);
        assert!(cfg.validate().is_ok());

        let custom = VisionProcessorConfig::pixtral(784, 14, 2);
        assert_eq!(custom.max_image_size, Some(784));
        assert_eq!(custom.max_image_tokens, 28 * 28);
        assert!(custom.validate().is_ok());

        let zero_edge = VisionProcessorConfig::pixtral(0, 14, 2);
        assert_eq!(
            zero_edge.validate(),
            Err(LimitError::InvalidConfig {
                field: "max_image_size",
                reason: "must be greater than zero",
            })
        );
    }
}
