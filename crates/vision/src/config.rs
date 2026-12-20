//! Checkpoint-parameterized vision processor configuration.
//!
//! Qwen models share one fixed set of processor constants (`patch_size = 16`,
//! `merge_size = 2`, `patch_temporal = 2`, `max_frames = 64`), whereas other
//! multimodal architectures (such as Muse Glimmer's ViT-G/14 perception tower)
//! use different patch sizes, image token caps, video spatial compression
//! ratios, and per-frame token budgets.
//!
//! [`VisionProcessorConfig`] carries those checkpoint parameters explicitly so
//! every planning, resizing, sampling, and limit check derives its geometry and
//! bounds from the active model without altering existing Qwen defaults.

use crate::geometry::PatchGeometry;
use crate::limits::{
    LimitError, RequestLimits, MAX_IMAGES, MAX_MERGED_TOKENS, MAX_PLANNED_AREA, MAX_SAMPLED_FRAMES,
    SAMPLE_FPS,
};
use crate::resample::{PROCESSOR_MEAN, PROCESSOR_STD, RGB_CHANNELS};
use crate::resize::{
    ASPECT_LIMIT, MAX_FRAME_PIXELS, MAX_IMAGE_PIXELS, MIN_FRAME_PIXELS, MIN_IMAGE_PIXELS,
};

/// Default Qwen patch edge in source pixels.
pub const DEFAULT_QWEN_PATCH_SIZE: u32 = 16;
/// Default Qwen spatial merge factor per axis.
pub const DEFAULT_QWEN_MERGE_SIZE: u32 = 2;
/// Default Qwen temporal patch size.
pub const DEFAULT_QWEN_PATCH_TEMPORAL: u32 = 2;
/// Default Qwen video spatial compression ratio (no extra pooling).
pub const DEFAULT_QWEN_VIDEO_COMPRESSION_RATIO: u32 = 1;
/// Default Qwen per-image merged visual token cap (`1_048_576 / 32^2`).
pub const DEFAULT_QWEN_MAX_IMAGE_TOKENS: u64 = 1_024;

/// Muse Glimmer ViT-G/14 patch edge in source pixels.
pub const MUSE_GLIMMER_PATCH_SIZE: u32 = 14;
/// Muse Glimmer spatial merge factor per axis (`2x2` patches per spatial token).
pub const MUSE_GLIMMER_MERGE_SIZE: u32 = 2;
/// Muse Glimmer temporal patch size (frames folded per temporal group).
pub const MUSE_GLIMMER_PATCH_TEMPORAL: u32 = 2;
/// Muse Glimmer extra video spatial compression ratio (`2x2` pooling after merge).
pub const MUSE_GLIMMER_VIDEO_COMPRESSION_RATIO: u32 = 4;
/// Muse Glimmer per-image merged visual token cap (`4096 * 28^2 = 3_211_264` px).
pub const MUSE_GLIMMER_MAX_IMAGE_TOKENS: u64 = 4_096;
/// Muse Glimmer video sampling rate in frames per second.
pub const MUSE_GLIMMER_FPS: f64 = 2.0;
/// Muse Glimmer maximum sampled frames per video request.
pub const MUSE_GLIMMER_MAX_FRAMES: u64 = 600;
/// Muse Glimmer compressed visual token budget per video temporal group.
pub const MUSE_GLIMMER_FRAME_TOKENS: u64 = 256;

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
    /// `merge_size` spatial merging (`1` for Qwen, `4` for Muse Glimmer `2x2`
    /// pooling). Must be a non-zero perfect square.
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
    /// frames (`None` for Qwen's aggregate pixel resizer; `Some(256)` for Muse
    /// Glimmer after `2x2` merge and `video_compression_ratio = 4` pooling).
    pub frame_tokens: Option<u64>,
    /// Maximum planned spatial area in pixels for one image or one frame.
    pub max_planned_area_pixels: u64,
    /// Maximum images admitted per request.
    pub max_images: u64,
    /// Maximum aggregate visual tokens admitted per request.
    pub max_merged_tokens: u64,
    /// Maximum absolute aspect ratio admitted for images and frames.
    pub max_aspect_ratio: u64,
    /// Per-channel normalization mean.
    pub mean: [f32; RGB_CHANNELS],
    /// Per-channel normalization standard deviation.
    pub std: [f32; RGB_CHANNELS],
}

impl Default for VisionProcessorConfig {
    fn default() -> Self {
        Self::qwen_default()
    }
}

impl VisionProcessorConfig {
    /// Returns the Qwen processor defaults matching this crate's legacy constants.
    pub const fn qwen_default() -> Self {
        Self {
            patch_size: DEFAULT_QWEN_PATCH_SIZE,
            merge_size: DEFAULT_QWEN_MERGE_SIZE,
            patch_temporal: DEFAULT_QWEN_PATCH_TEMPORAL,
            video_compression_ratio: DEFAULT_QWEN_VIDEO_COMPRESSION_RATIO,
            max_image_tokens: DEFAULT_QWEN_MAX_IMAGE_TOKENS,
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
            mean: PROCESSOR_MEAN,
            std: PROCESSOR_STD,
        }
    }

    /// Returns the Muse Glimmer ViT-G/14 perception processor configuration.
    pub const fn muse_glimmer() -> Self {
        let factor = (MUSE_GLIMMER_PATCH_SIZE as u64) * (MUSE_GLIMMER_MERGE_SIZE as u64);
        let pixels_per_image_token = factor * factor;
        let max_image_pixels = MUSE_GLIMMER_MAX_IMAGE_TOKENS * pixels_per_image_token;
        // video_compression_ratio = 4 => 2x2 pooling => video_factor = 14 * 2 * 2 = 56.
        let video_factor = factor * 2;
        let pixels_per_video_token = video_factor * video_factor;
        let max_frame_pixels = MUSE_GLIMMER_FRAME_TOKENS * pixels_per_video_token;
        let max_video_groups = MUSE_GLIMMER_MAX_FRAMES / (MUSE_GLIMMER_PATCH_TEMPORAL as u64);
        let max_merged_tokens = max_video_groups * MUSE_GLIMMER_FRAME_TOKENS;

        Self {
            patch_size: MUSE_GLIMMER_PATCH_SIZE,
            merge_size: MUSE_GLIMMER_MERGE_SIZE,
            patch_temporal: MUSE_GLIMMER_PATCH_TEMPORAL,
            video_compression_ratio: MUSE_GLIMMER_VIDEO_COMPRESSION_RATIO,
            max_image_tokens: MUSE_GLIMMER_MAX_IMAGE_TOKENS,
            min_image_pixels: pixels_per_image_token,
            max_image_pixels,
            min_frame_pixels: pixels_per_video_token,
            max_frame_pixels,
            fps: MUSE_GLIMMER_FPS,
            max_frames: MUSE_GLIMMER_MAX_FRAMES,
            frame_tokens: Some(MUSE_GLIMMER_FRAME_TOKENS),
            max_planned_area_pixels: max_image_pixels,
            max_images: MAX_IMAGES,
            max_merged_tokens,
            max_aspect_ratio: ASPECT_LIMIT,
            mean: PROCESSOR_MEAN,
            std: PROCESSOR_STD,
        }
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
        let _ = self.patch_geometry()?;
        let _ = self.video_factor()?;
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
    fn qwen_default_matches_legacy_constants() {
        let cfg = VisionProcessorConfig::default();
        assert_eq!(cfg, VisionProcessorConfig::qwen_default());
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
    fn muse_glimmer_preset_matches_spec_contract() {
        let cfg = VisionProcessorConfig::muse_glimmer();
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
        let mut bad = VisionProcessorConfig::muse_glimmer();
        bad.video_compression_ratio = 3;
        assert_eq!(
            bad.validate(),
            Err(LimitError::InvalidConfig {
                field: "video_compression_ratio",
                reason: "must be a perfect square",
            })
        );

        let mut zero_fps = VisionProcessorConfig::muse_glimmer();
        zero_fps.fps = 0.0;
        assert!(matches!(
            zero_fps.validate(),
            Err(LimitError::InvalidConfig { field: "fps", .. })
        ));

        let mut zero_frame_tokens = VisionProcessorConfig::muse_glimmer();
        zero_frame_tokens.frame_tokens = Some(0);
        assert!(matches!(
            zero_frame_tokens.validate(),
            Err(LimitError::InvalidConfig {
                field: "frame_tokens",
                ..
            })
        ));

        let mut zero_std = VisionProcessorConfig::muse_glimmer();
        zero_std.std = [0.5, 0.0, 0.5];
        assert!(matches!(
            zero_std.validate(),
            Err(LimitError::InvalidConfig { field: "std", .. })
        ));
    }
}
