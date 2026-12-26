//! Multimodal vision input: a validated geometry plan, and the stages that
//! turn decoded pixels into the tensor a plan describes.
//!
//! The plan is the centre of this crate. It is computed from the processor's
//! own semantics and then checked against this crate's bounds, so a refusal
//! names the limit it broke and the value the caller demanded. Decoding,
//! resampling, normalisation and patch assembly are each public and each tested
//! alone; [`compose`] is the one function that runs them in the reference's
//! order, and it is the only place that order is stated.
//!
//! The visual tower itself is **not** here, and nothing in this crate is
//! evidence about it.

pub mod config;
pub mod decode;
pub mod geometry;
pub mod limits;
pub mod mrope;
pub mod patches;
pub mod positions;
pub mod resample;
pub mod resize;

use std::fmt;

use geometry::{Grid, PatchGeometry, TemporalPadding};
use limits::{InputKind, LimitError, PlanItem, SAMPLE_FPS};
use resize::{frame_size, frame_size_with_config, image_size, image_size_with_config, ResizedSize};

pub use config::{
    VisionProcessorConfig, DEFAULT_PIXTRAL_MAX_IMAGE_SIZE, DEFAULT_PIXTRAL_MERGE_SIZE,
    DEFAULT_PIXTRAL_PATCH_SIZE,
};
pub use limits::RequestLimits;
pub use positions::{
    axial_patch_positions, build_position_table_with_max_tokens, expand_frame_grid_with_max_tokens,
    ImageLayoutToken, ImageTokenIds, MergedImageTokenLayout, DEFAULT_PIXTRAL_IMAGE_BREAK_TOKEN_ID,
    DEFAULT_PIXTRAL_IMAGE_END_TOKEN_ID, DEFAULT_PIXTRAL_IMAGE_TOKEN_ID,
};
pub use resample::{OPENCLIP_MEAN, OPENCLIP_STD};

/// A computed plan for one image or one frame sequence.
///
/// Every count is derived from the planned geometry, never the raw extent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisualPlan {
    kind: InputKind,
    geometry: PatchGeometry,
    grid: Grid,
    resized: ResizedSize,
    temporal: TemporalPadding,
    sampled: Vec<u32>,
    video_compression_ratio: u32,
}

impl VisualPlan {
    /// Plans one image. Its grid is one temporal group, and the frame is
    /// duplicated along the temporal axis.
    pub fn image(geometry: PatchGeometry, width: u32, height: u32) -> Result<Self, LimitError> {
        let resized = image_size(geometry, width, height)?;
        Self::assemble(
            geometry,
            InputKind::Image,
            resized,
            TemporalPadding::image(geometry).ok_or(LimitError::ArithmeticOverflow {
                quantity: "image temporal padding",
            })?,
            Vec::new(),
            1,
        )
    }

    /// Plans one image using checkpoint-specific [`VisionProcessorConfig`]
    /// bounds and geometry.
    pub fn image_with_config(
        config: &VisionProcessorConfig,
        width: u32,
        height: u32,
    ) -> Result<Self, LimitError> {
        config.validate()?;
        let geometry = config.patch_geometry()?;
        let resized = image_size_with_config(config, width, height)?;
        Self::assemble(
            geometry,
            InputKind::Image,
            resized,
            TemporalPadding::image(geometry).ok_or(LimitError::ArithmeticOverflow {
                quantity: "image temporal padding",
            })?,
            Vec::new(),
            1,
        )
    }

    /// Plans one ordered frame sequence, sampling its timestamps at 2 fps.
    pub fn frame_sequence(
        geometry: PatchGeometry,
        width: u32,
        height: u32,
        timestamps: &[f64],
    ) -> Result<Self, LimitError> {
        let sampled = limits::sample_frames(geometry, timestamps, SAMPLE_FPS)?;
        let resized = frame_size(geometry, sampled.len() as u32, width, height)?;
        let temporal = TemporalPadding::for_frames(geometry, sampled.len() as u32).ok_or(
            LimitError::ArithmeticOverflow {
                quantity: "sampled frame count",
            },
        )?;
        Self::assemble(
            geometry,
            InputKind::FrameSequence,
            resized,
            temporal,
            sampled,
            1,
        )
    }

    /// Plans one ordered frame sequence using checkpoint-specific
    /// [`VisionProcessorConfig`] sampling rate, frame cap, video compression
    /// ratio, and resize bounds.
    pub fn frame_sequence_with_config(
        config: &VisionProcessorConfig,
        width: u32,
        height: u32,
        timestamps: &[f64],
    ) -> Result<Self, LimitError> {
        config.validate()?;
        let geometry = config.patch_geometry()?;
        let sampled =
            limits::sample_frames_with_max(geometry, timestamps, config.fps, config.max_frames)?;
        let raw_frames =
            u32::try_from(sampled.len()).map_err(|_| LimitError::ArithmeticOverflow {
                quantity: "sampled frame count",
            })?;
        let resized = frame_size_with_config(config, raw_frames, width, height)?;
        let temporal = TemporalPadding::for_frames(geometry, raw_frames).ok_or(
            LimitError::ArithmeticOverflow {
                quantity: "sampled frame count",
            },
        )?;
        Self::assemble(
            geometry,
            InputKind::FrameSequence,
            resized,
            temporal,
            sampled,
            config.video_compression_ratio,
        )
    }

    fn assemble(
        geometry: PatchGeometry,
        kind: InputKind,
        resized: ResizedSize,
        temporal: TemporalPadding,
        sampled: Vec<u32>,
        video_compression_ratio: u32,
    ) -> Result<Self, LimitError> {
        let grid = Grid::from_resized(
            geometry,
            temporal.padded_frames,
            resized.height,
            resized.width,
        )
        .ok_or(LimitError::GridMisaligned {
            dimension: "planned height",
            extent: u64::from(resized.height),
        })?;
        Ok(Self {
            kind,
            geometry,
            grid,
            resized,
            temporal,
            sampled,
            video_compression_ratio,
        })
    }

    pub fn kind(&self) -> InputKind {
        self.kind
    }

    /// The checkpoint geometry this plan was computed under.
    pub fn geometry(&self) -> PatchGeometry {
        self.geometry
    }

    pub fn grid(&self) -> Grid {
        self.grid
    }

    pub fn resized(&self) -> ResizedSize {
        self.resized
    }

    pub fn temporal(&self) -> TemporalPadding {
        self.temporal
    }

    /// Source frame indices kept by the sampler; empty for an image.
    pub fn sampled(&self) -> &[u32] {
        &self.sampled
    }

    /// Planned spatial pixels, `height * width` after the resize.
    pub fn planned_area(&self) -> u64 {
        u64::from(self.resized.height) * u64::from(self.resized.width)
    }

    /// Patches before the spatial merge.
    pub fn patches(&self) -> Option<u64> {
        self.grid.patches()
    }

    /// Spatial-merged visual tokens before any extra video compression ratio.
    pub fn spatial_merged_tokens(&self) -> Option<u64> {
        self.grid.merged_tokens(self.geometry)
    }

    /// Extra spatial compression ratio applied to video frames (`1` for images
    /// and Qwen sequences; `4` for Muse Glimmer videos).
    pub const fn video_compression_ratio(&self) -> u32 {
        self.video_compression_ratio
    }

    /// Decoder tokens this plan contributes, temporal padding and any
    /// `video_compression_ratio` included.
    pub fn merged_tokens(&self) -> Option<u64> {
        let spatial = self.spatial_merged_tokens()?;
        if self.kind == InputKind::FrameSequence && self.video_compression_ratio > 1 {
            let ratio = u64::from(self.video_compression_ratio);
            if !spatial.is_multiple_of(ratio) {
                return None;
            }
            Some(spatial / ratio)
        } else {
            Some(spatial)
        }
    }

    /// The reduced view the bounds are stated in.
    /// This plan reduced to what the request bounds are stated in.
    ///
    /// Private on purpose: its fields are the demands the bounds are written
    /// in, so a public one would let a caller assert a demand instead of
    /// having it computed here.
    ///
    /// A derived quantity that cannot be computed is a refusal rather than a
    /// zero. Reporting `0` would report the plan as smaller than it is and let
    /// it past a cap, which is the one direction this must never fail in.
    fn item(&self) -> Result<PlanItem, LimitError> {
        Ok(PlanItem {
            kind: self.kind,
            planned_area: self.planned_area(),
            merged_tokens: self.merged_tokens().ok_or(LimitError::GridMisaligned {
                dimension: "merged visual tokens",
                extent: self.planned_area(),
            })?,
            temporal_groups: u64::from(self.grid.t),
            sampled_frames: self.sampled.len() as u64,
        })
    }
}

/// Checks a whole request's plans against the default [`RequestLimits`] and
/// returns its aggregate merged tokens.
///
/// Planning and checking are separate steps on purpose: the processor's bounds
/// are never lowered to make a request fit, so an over-budget plan is refused
/// rather than silently rescaled or truncated.
///
/// It takes real [`VisualPlan`] values, so a caller cannot hand the validator a
/// demand it wrote itself; the reduction to counted quantities happens inside,
/// and a refusal names the whole request rather than the prefix that first
/// crossed a bound.
pub fn plan_request(plans: &[VisualPlan]) -> Result<u64, LimitError> {
    plan_request_with_limits(plans, RequestLimits::default())
}

/// Checks a whole request's plans against caller-configured [`RequestLimits`]
/// and returns its aggregate merged tokens.
///
/// Per-image [`limits::MAX_PLANNED_AREA`] and request-wide
/// [`limits::MAX_SAMPLED_FRAMES`] remain enforced alongside `limits.max_images`
/// and `limits.max_merged_tokens`.
pub fn plan_request_with_limits(
    plans: &[VisualPlan],
    limits: RequestLimits,
) -> Result<u64, LimitError> {
    let items = plans
        .iter()
        .map(VisualPlan::item)
        .collect::<Result<Vec<_>, _>>()?;
    limits::validate_with_limits(&items, limits)
}

/// Checks a whole request's plans against a checkpoint [`VisionProcessorConfig`]
/// and returns its aggregate decoder visual tokens.
pub fn plan_request_with_config(
    plans: &[VisualPlan],
    config: &VisionProcessorConfig,
) -> Result<u64, LimitError> {
    plan_request_with_config_and_limits(plans, config, config.request_limits())
}

/// Checks a whole request's plans against a checkpoint [`VisionProcessorConfig`]
/// and explicit caller [`RequestLimits`] (such as a context-clamped token budget).
pub fn plan_request_with_config_and_limits(
    plans: &[VisualPlan],
    config: &VisionProcessorConfig,
    limits: RequestLimits,
) -> Result<u64, LimitError> {
    let items = plans
        .iter()
        .map(VisualPlan::item)
        .collect::<Result<Vec<_>, _>>()?;
    limits::validate_with_config(&items, config, limits)
}

use crate::decode::{DecodeError, RGB_BYTES_PER_PIXEL};
use crate::patches::{PatchError, PatchTensor};
use crate::resample::{resample_bicubic, PROCESSOR_MEAN, PROCESSOR_STD, RGB_CHANNELS};

/// Why a composition could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum ComposeError {
    /// The frames are not a whole number of interleaved RGB triples.
    ///
    /// A short buffer would otherwise be read past its end, so the length is
    /// refused against the width rather than clamped.
    PixelLength {
        expected: u64,
        found: usize,
    },
    /// A frame's row is not the declared width, so it is not a whole image.
    ///
    /// The dimension and the value it held are both named: a caller that
    /// assumed a square, or a stride, needs to see which one it got wrong.
    RowWidth {
        dimension: &'static str,
        value: u32,
    },
    /// The channel count the caller supplied is not the three RGB channels
    /// every stage here is written for.
    ZeroChannels,
    ChannelCount {
        found: usize,
    },
    /// A buffer size that does not fit this platform's usize.
    ///
    /// Checked before any allocation, so a hostile extent is a named refusal
    /// rather than a wrapped length that then reads out of bounds.
    Overflow {
        quantity: &'static str,
    },
    /// The composed grid is not the grid the plan describes.
    ///
    /// A mismatch means the resize or the sampling disagreed with the plan. A
    /// tensor that is merely plausible is exactly what a caller would go on to
    /// trust, so this is refused rather than reported.
    GridMismatch {
        dimension: &'static str,
        expected: u64,
        found: u64,
    },
    /// The producer's stages.
    Decode(DecodeError),
    Resample(crate::resample::ResampleError),
    Assemble(PatchError),
}

impl fmt::Display for ComposeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PixelLength { expected, found } => write!(
                f,
                "the frames hold {found} bytes, which is not a whole number of {expected}-byte frames"
            ),
            Self::RowWidth { dimension, value } => {
                write!(f, "a frame's {dimension} is {value}, which the plan does not match")
            }
            Self::ZeroChannels => write!(f, "a frame must have one or more channels"),
            Self::ChannelCount { found } => write!(
                f,
                "this path composes {RGB_CHANNELS}-channel RGB and was given {found}"
            ),
            Self::Decode(error) => write!(f, "{error}"),
            Self::Overflow { quantity } => {
                write!(f, "{quantity} does not fit this platform's usize")
            }
            Self::GridMismatch {
                dimension,
                expected,
                found,
            } => write!(
                f,
                "the composed tensor has {found} {dimension}, but the plan describes {expected}"
            ),
            Self::Resample(error) => write!(f, "{error}"),
            Self::Assemble(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for ComposeError {}

/// Composes decoded frames into the patch tensor a plan describes.
///
/// `frames` must hold the plan's **sampled** frames — that is, `frames.len()`
/// equals `plan.sampled().len()`, and frame `i` is source frame
/// `plan.sampled()[i]` already decoded. Sampling is *not* repeated here: the
/// plan decided which frames to keep and holds their indices, and re-running the
/// sampler over already-selected frames would silently thin the sequence a
/// second time. An image plan reports one sampled frame, so a single decoded
/// image is the one-frame case of the same rule.
///
/// `mean` and `std` are the processor's own values and are taken from the
/// caller rather than assumed, because they are checkpoint metadata.
///
/// The result is the tensor only: acquiring the buffers a real decode or an
/// engine would reserve is the caller's step, not this one's.
pub fn compose(
    frames: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    plan: &VisualPlan,
    mean: &[f32; RGB_CHANNELS],
    std: &[f32; RGB_CHANNELS],
) -> Result<PatchTensor, ComposeError> {
    if channels == 0 {
        return Err(ComposeError::ZeroChannels);
    }
    if channels != RGB_CHANNELS {
        return Err(ComposeError::ChannelCount { found: channels });
    }
    if width == 0 || height == 0 {
        return Err(ComposeError::RowWidth {
            dimension: if width == 0 { "width" } else { "height" },
            value: if width == 0 { width } else { height },
        });
    }

    // Every size is computed with checked arithmetic before it is compared or
    // used to reserve anything. An extent whose product overflows would
    // otherwise wrap in release and panic in debug, and either way the caller
    // would get a length check against a meaningless number.
    //
    // The plan is the authority on its own frame count, so a caller that
    // selected twice, or not at all, is refused rather than padded.
    let selected = plan.sampled().len().max(1);
    let plane = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|value| value.checked_mul(channels as u64))
        .ok_or(ComposeError::Overflow {
            quantity: "one frame's sample count",
        })?;
    let expected =
        plane
            .checked_add(plane.checked_mul((selected - 1) as u64).ok_or(
                ComposeError::Overflow {
                    quantity: "the frames' sample count",
                },
            )?)
            .ok_or(ComposeError::Overflow {
                quantity: "the frames' sample count",
            })?;
    if frames.len() as u64 != expected {
        return Err(ComposeError::PixelLength {
            expected,
            found: frames.len(),
        });
    }

    let resized = plan.resized();
    let (target_width, target_height) = (resized.width, resized.height);
    if let Some(channel) = std.iter().position(|value| *value == 0.0) {
        return Err(ComposeError::Resample(
            crate::resample::ResampleError::ZeroStd { channel },
        ));
    }

    // Fused 1/255 rescale + (x - mean) / std + HWC-to-CHW + patch assembly using a
    // 256-entry per-channel lookup table that preserves bit-exact
    // `(f32::from(v) * RESCALE - mean) / std` arithmetic while eliminating the
    // full-image intermediate `Vec<f32>` allocations.
    let mut lut = [[0.0f32; 256]; RGB_CHANNELS];
    for (channel, channel_lut) in lut.iter_mut().enumerate() {
        for (sample, slot) in channel_lut.iter_mut().enumerate() {
            *slot =
                (f32::from(sample as u8) * crate::resample::RESCALE - mean[channel]) / std[channel];
        }
    }

    let resized_frame_bytes =
        (u64::from(target_width) * u64::from(target_height) * channels as u64) as usize;
    let tensor = if target_width == width && target_height == height {
        let frame_slices: Vec<&[u8]> = (0..selected)
            .map(|frame| &frames[frame * plane as usize..(frame + 1) * plane as usize])
            .collect();
        crate::patches::assemble_rgb_u8_with_lut(
            &frame_slices,
            target_width,
            target_height,
            plan.geometry(),
            &lut,
        )
        .map_err(ComposeError::Assemble)?
    } else {
        let mut owned_frames = Vec::with_capacity(selected);
        for frame in 0..selected {
            let source = &frames[frame * plane as usize..(frame + 1) * plane as usize];
            let owned_resized =
                resample_bicubic(source, width, height, channels, target_width, target_height)
                    .map_err(ComposeError::Resample)?;
            if owned_resized.len() != resized_frame_bytes {
                return Err(ComposeError::RowWidth {
                    dimension: "resized width",
                    value: target_width,
                });
            }
            owned_frames.push(owned_resized);
        }
        let frame_slices: Vec<&[u8]> = owned_frames.iter().map(Vec::as_slice).collect();
        crate::patches::assemble_rgb_u8_with_lut(
            &frame_slices,
            target_width,
            target_height,
            plan.geometry(),
            &lut,
        )
        .map_err(ComposeError::Assemble)?
    };

    verify_planned_grid(tensor, channels, plan)
}

/// Verifies the assembled tensor's grid matches the plan before returning it.
fn verify_planned_grid(
    tensor: PatchTensor,
    channels: usize,
    plan: &VisualPlan,
) -> Result<PatchTensor, ComposeError> {
    // The grid must be the one the plan asked for. A mismatch means the resize
    // or the sampling disagreed with the plan, and a tensor that is merely
    // plausible is exactly what the caller would go on to trust.
    let grid = plan.grid();
    let expected_rows = u64::from(grid.t) * u64::from(grid.h) * u64::from(grid.w);
    let expected_columns = crate::patches::patch_columns(plan.geometry(), channels);
    if tensor.rows != expected_rows {
        return Err(ComposeError::GridMismatch {
            dimension: "rows",
            expected: expected_rows,
            found: tensor.rows,
        });
    }
    if tensor.columns != expected_columns {
        return Err(ComposeError::GridMismatch {
            dimension: "columns",
            expected: expected_columns,
            found: tensor.columns,
        });
    }
    Ok(tensor)
}

/// The processor's own mean and standard deviation for a three-channel image.
pub const fn processor_normalization() -> ([f32; RGB_CHANNELS], [f32; RGB_CHANNELS]) {
    (PROCESSOR_MEAN, PROCESSOR_STD)
}

const _: () = {
    // The composer's buffer arithmetic and the decoder's footprint must agree,
    // or a frame the caps admit would not be the frame the buffer holds.
    assert!(RGB_BYTES_PER_PIXEL == RGB_CHANNELS as u64);
};

#[cfg(test)]
mod tests {
    use super::*;
    use limits::{MAX_IMAGES, MAX_MERGED_TOKENS, MAX_PLANNED_AREA, MAX_SAMPLED_FRAMES};

    /// The converted target's own `vision_config`, used as a fixture only.
    fn target() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("target geometry")
    }

    fn frames(count: usize, step: f64) -> Vec<f64> {
        (0..count).map(|i| i as f64 * step).collect()
    }

    #[test]
    fn one_image_at_the_per_image_cap_plans_1024_merged() {
        let plan = VisualPlan::image(target(), 1024, 1024).expect("planned");
        assert_eq!(plan.kind(), InputKind::Image);
        assert_eq!(plan.grid(), Grid { t: 1, h: 64, w: 64 });
        assert_eq!(plan.planned_area(), 1_048_576);
        assert_eq!(plan.patches(), Some(4096));
        assert_eq!(plan.merged_tokens(), Some(1024));
        // An image is one frame duplicated along the temporal axis.
        assert_eq!(plan.temporal().raw_frames, 1);
        assert_eq!(plan.temporal().groups, 1);
        assert!(plan.temporal().repeats_last);
        assert_eq!(plan.sampled(), &[] as &[u32]);
    }

    #[test]
    fn sixty_four_512_frames_saturate_the_request_cap_alone() {
        let plan =
            VisualPlan::frame_sequence(target(), 512, 512, &frames(64, 0.5)).expect("planned");
        assert_eq!(
            plan.grid(),
            Grid {
                t: 32,
                h: 32,
                w: 32
            }
        );
        assert_eq!(plan.patches(), Some(32768));
        assert_eq!(plan.merged_tokens(), Some(8192));
        assert_eq!(plan.sampled().len(), 64);
        assert_eq!(
            plan_request(std::slice::from_ref(&plan)).expect("admitted"),
            8192
        );
    }

    #[test]
    fn eight_images_at_the_cap_saturate_it_and_nine_are_refused() {
        // F3: eight images at the per-image cap are 8192 merged tokens, which is
        // exactly the request cap; a ninth is refused rather than truncated.
        let plans: Vec<VisualPlan> = (0..8)
            .map(|_| VisualPlan::image(target(), 1024, 1024).expect("planned"))
            .collect();
        assert_eq!(plan_request(&plans).expect("eight fit"), MAX_MERGED_TOKENS);

        let nine: Vec<VisualPlan> = (0..9)
            .map(|_| VisualPlan::image(target(), 1024, 1024).expect("planned"))
            .collect();
        let refusal = plan_request(&nine).expect_err("nine do not fit");
        assert_eq!(
            refusal,
            LimitError::Limit(limits::Limit {
                name: "merged visual tokens per request",
                value: MAX_MERGED_TOKENS,
                demand: 9216,
            })
        );
    }

    #[test]
    fn image_count_16_admitted_and_17_refused() {
        // A request of small images stays under the token cap so the image
        // count is the only limit under test.
        let small = || -> VisualPlan { VisualPlan::image(target(), 256, 256).expect("planned") };
        let admitted: Vec<VisualPlan> = (0..MAX_IMAGES as usize).map(|_| small()).collect();
        assert!(plan_request(&admitted).is_ok());
        let refused: Vec<VisualPlan> = (0..MAX_IMAGES as usize + 1).map(|_| small()).collect();
        assert_eq!(
            plan_request(&refused),
            Err(LimitError::Limit(limits::Limit {
                name: "images per request",
                value: 16,
                demand: 17,
            }))
        );
    }

    #[test]
    fn validator_consumes_the_planned_area_not_the_raw_extent() {
        // Raw 3056x336 is 1026816 pixels, inside the area cap, but 336/32 is an
        // exact 10.5 tie that rounds down to 320 and the height rounds up to
        // 3072, so the planned area is 983040 and the plan is admitted.
        let admitted = VisualPlan::image(target(), 336, 3056).expect("planned");
        assert_eq!(admitted.planned_area(), 983_040);
        assert!(admitted.planned_area() <= MAX_PLANNED_AREA);
        assert_eq!(plan_request(&[admitted]).expect("admitted"), 960);

        // One pixel wider on the raw side rounds the width up to 352, and the
        // same input now plans 1081344 pixels and is refused. The engine never
        // resizes it back to fit.
        let refused = VisualPlan::image(target(), 340, 3056).expect("planned");
        assert_eq!(refused.planned_area(), 1_081_344);
        assert_eq!(
            plan_request(&[refused]),
            Err(LimitError::Limit(limits::Limit {
                name: "planned spatial area",
                value: MAX_PLANNED_AREA,
                demand: 1_081_344,
            }))
        );
    }

    #[test]
    fn a_sequence_is_admitted_on_planned_area_while_its_raw_area_is_not() {
        // 64 frames of 512x512: raw aggregate 16777216 pixels is far past the
        // per-frame area cap, yet each planned frame is 262144 and the whole
        // sequence lands exactly on the token cap.
        let plan =
            VisualPlan::frame_sequence(target(), 512, 512, &frames(64, 0.5)).expect("planned");
        assert_eq!(plan.planned_area(), 262_144);
        const { assert!(16_777_216 > MAX_PLANNED_AREA) };
        assert!(plan_request(&[plan]).is_ok());
    }

    #[test]
    fn an_odd_already_two_fps_sequence_pads_the_last_frame_rather_than_dropping_one() {
        // Three frames at 2 fps are already the sampling rate, so all three are
        // sampled. Sampling is independent of temporal grouping: the odd count
        // is padded afterwards by repeating the last frame, never resolved by
        // dropping one during sampling.
        let plan =
            VisualPlan::frame_sequence(target(), 512, 512, &frames(3, 0.5)).expect("planned");
        assert_eq!(plan.sampled(), &[0, 1, 2]);
        assert_eq!(plan.temporal().raw_frames, 3);
        assert_eq!(plan.temporal().padded_frames, 4);
        assert_eq!(plan.temporal().groups, 2);
        assert_eq!(plan.grid().t, 2);
        assert!(plan.temporal().repeats_last);
        assert_eq!(plan.temporal().frame_indices(), vec![0, 1, 2, 2]);
    }

    #[test]
    fn a_five_frame_already_two_fps_sequence_pads_to_three_temporal_groups() {
        // Five sampled frames pad to six, which is three temporal groups under
        // the target's temporal patch size of two.
        let plan =
            VisualPlan::frame_sequence(target(), 512, 512, &frames(5, 0.5)).expect("planned");
        assert_eq!(plan.sampled(), &[0, 1, 2, 3, 4]);
        assert_eq!(plan.temporal().raw_frames, 5);
        assert_eq!(plan.temporal().padded_frames, 6);
        assert_eq!(plan.grid().t, 3);
        assert!(plan.temporal().repeats_last);
    }

    #[test]
    fn the_sampled_count_does_not_depend_on_the_temporal_patch_size() {
        // The same timestamps plan the same sampled frames under a different
        // temporal size; only the padded count and the grid differ.
        let alternate = PatchGeometry::new(16, 4, 2).expect("alternate geometry");
        let timestamps = frames(5, 0.5);
        let under_target =
            VisualPlan::frame_sequence(target(), 512, 512, &timestamps).expect("planned");
        let under_alternate =
            VisualPlan::frame_sequence(alternate, 512, 512, &timestamps).expect("planned");

        assert_eq!(under_target.sampled(), under_alternate.sampled());
        assert_eq!(under_target.sampled(), &[0, 1, 2, 3, 4]);
        assert_eq!(under_target.grid().t, 3);
        assert_eq!(under_alternate.grid().t, 2);
    }

    #[test]
    fn an_image_is_one_frame_duplicated_along_the_temporal_axis() {
        let plan = VisualPlan::image(target(), 512, 512).expect("planned");
        assert_eq!(plan.grid().t, 1);
        assert_eq!(plan.temporal().raw_frames, 1);
        assert_eq!(plan.temporal().padded_frames, 2);
        assert!(plan.temporal().repeats_last);
        assert_eq!(plan.temporal().frame_indices(), vec![0, 0]);
    }

    #[test]
    fn a_sequence_over_the_frame_cap_is_refused_on_planned_area_not_resized() {
        // 64 frames of 1024x1024 downscale to 608x608, whose grid merges to
        // 11552 tokens: past the token cap even though the area is fine.
        let plan =
            VisualPlan::frame_sequence(target(), 1024, 1024, &frames(64, 0.5)).expect("planned");
        assert_eq!(plan.planned_area(), 608 * 608);
        assert!(plan.planned_area() <= MAX_PLANNED_AREA);
        assert_eq!(plan.merged_tokens(), Some(11_552));
        assert_eq!(
            plan_request(&[plan]),
            Err(LimitError::Limit(limits::Limit {
                name: "merged visual tokens per request",
                value: MAX_MERGED_TOKENS,
                demand: 11_552,
            }))
        );
    }

    #[test]
    fn a_sequence_over_the_sampled_frame_cap_is_refused() {
        // Sixty-five already-2fps timestamps demand 65 sampled frames, which is
        // one past the cap. The refusal names 65 rather than rounding down to
        // 64, because a plan is never truncated to fit.
        let refusal =
            VisualPlan::frame_sequence(target(), 64, 64, &frames(65, 0.5)).expect_err("refused");
        assert_eq!(
            refusal,
            LimitError::Limit(limits::Limit {
                name: "sampled frames per request",
                value: MAX_SAMPLED_FRAMES,
                demand: 65,
            })
        );
        assert!(refusal.to_string().contains("65"));
    }

    #[test]
    fn exactly_64_frames_at_2fps_are_admitted() {
        // The admitted side of the same boundary.
        let plan = VisualPlan::frame_sequence(target(), 64, 64, &frames(64, 0.5)).expect("planned");
        assert_eq!(plan.sampled().len(), 64);
        assert_eq!(plan.temporal().padded_frames, 64);
    }

    #[test]
    fn an_empty_sequence_and_malformed_timestamps_are_refused_by_name() {
        assert_eq!(
            VisualPlan::frame_sequence(target(), 64, 64, &[]),
            Err(LimitError::NoFrames)
        );
        assert_eq!(
            VisualPlan::frame_sequence(target(), 64, 64, &[0.0, f64::NAN]),
            Err(LimitError::NonFiniteTimestamp { index: 1 })
        );
        assert_eq!(
            VisualPlan::frame_sequence(target(), 64, 64, &[1.0, 0.5]),
            Err(LimitError::TimestampOrder { index: 1 })
        );
    }

    #[test]
    fn sub_factor_frames_are_refused_where_sub_factor_images_are_not() {
        assert_eq!(
            VisualPlan::frame_sequence(target(), 16, 16, &frames(4, 0.5)),
            Err(LimitError::BelowFactor {
                limit: 32,
                demand: 16
            })
        );
        assert!(VisualPlan::image(target(), 16, 16).is_ok());
    }

    #[test]
    fn guards_reach_the_public_surface() {
        assert_eq!(
            VisualPlan::image(target(), 0, 100),
            Err(LimitError::ZeroDimension)
        );
        assert!(matches!(
            VisualPlan::image(target(), 6401, 32),
            Err(LimitError::AspectRatio { .. })
        ));
        assert!(matches!(
            VisualPlan::image(target(), u32::MAX, u32::MAX),
            Err(LimitError::ArithmeticOverflow { .. })
        ));
    }

    #[test]
    fn an_empty_request_is_admitted() {
        assert_eq!(plan_request(&[]).expect("empty"), 0);
    }

    // ---- Correction round, phase one ------------------------------------
    //
    // A caller only ever sees the refusal through `plan_request`, so the
    // reported demand is pinned here rather than only on the validator.

    #[test]
    fn request_of_20_images_names_20() {
        let plans: Vec<VisualPlan> = (0..20)
            .map(|_| VisualPlan::image(target(), 256, 256).expect("planned"))
            .collect();

        assert_eq!(
            plan_request(&plans),
            Err(LimitError::Limit(limits::Limit {
                name: "images per request",
                value: MAX_IMAGES,
                demand: 20,
            })),
            "a caller that shrank to the reported demand would be refused again"
        );
    }

    #[test]
    fn three_40_frame_sequences_name_120() {
        let sequence = || -> VisualPlan {
            VisualPlan::frame_sequence(target(), 64, 64, &frames(40, 0.5)).expect("planned")
        };
        let plans = vec![sequence(), sequence(), sequence()];

        assert!(
            plan_request(&[sequence()]).is_ok(),
            "one sequence alone is admitted"
        );
        assert_eq!(
            plan_request(&plans),
            Err(LimitError::Limit(limits::Limit {
                name: "sampled frames per request",
                value: MAX_SAMPLED_FRAMES,
                demand: 120,
            }))
        );
    }

    #[test]
    fn an_oversized_image_is_named_before_the_image_count_is() {
        let mut plans: Vec<VisualPlan> = (0..20)
            .map(|_| VisualPlan::image(target(), 256, 256).expect("planned"))
            .collect();
        plans[3] = VisualPlan::image(target(), 4000, 4000).expect("planned");

        let refusal = plan_request(&plans).expect_err("one image is far over the area cap");
        assert_eq!(
            refusal,
            LimitError::Limit(limits::Limit {
                name: "planned spatial area",
                value: MAX_PLANNED_AREA,
                demand: 4000 * 4000,
            }),
            "the stated order is area, then images, then frames, then tokens"
        );
    }

    // ---- the processor's stages, composed ----

    use crate::geometry::PatchGeometry;
    use crate::geometry::TemporalPadding;
    use crate::VisualPlan;

    /// The target checkpoint's own geometry: patch 16, two temporal slots,
    /// merge 2.
    fn tower_geometry() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("tower geometry")
    }

    /// A synthetic RGB source whose three channels differ, so a channel-order
    /// mistake cannot pass for a correct one.
    ///
    /// Red rises along x, green along y, blue is constant, so any channel
    /// permutation or channel-order slip moves the values.
    fn source_rgb(width: u32, height: u32, frames: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for frame in 0..frames {
            for y in 0..height {
                for x in 0..width {
                    out.push((x * 8 % 256) as u8);
                    out.push((y * 8 % 256) as u8);
                    out.push(((128 + frame * 40) % 256) as u8);
                }
            }
        }
        out
    }

    /// How far a composed value may sit from the same value derived
    /// independently.
    ///
    /// The implementation rescales by multiplying by the reciprocal of 255 and
    /// this derivation divides by 255. Those are algebraically equal and differ
    /// in the last bit of an f32, so an exact comparison would be comparing
    /// two rounding paths rather than two results. The bound is far wider than
    /// that bit and far narrower than any value the pipeline can produce, so a
    /// real layout or order error still fails by many orders of magnitude.
    const COMPOSITION_TOLERANCE: f32 = 1e-6;

    /// The processor's normalisation of one 8-bit sample.
    ///
    /// Stated as the arithmetic it is, so an expectation never depends on the
    /// order the implementation happens to apply its stages.
    fn normalised(value: u8, mean: f32, std: f32) -> f32 {
        (f32::from(value) / 255.0 - mean) / std
    }

    /// Where row `row` starts in the source grid, and what is inside a row.
    ///
    /// Row order is **not** recomputed by walking the implementation's loops.
    /// The reference leaves its axes as (gt, gh/ms, gw/ms, ms_h, ms_w, C, tps,
    /// ps, ps) after transposing (0,1,4,7,5,8,3,2,6,9), so a row index
    /// decomposes directly into its five position axes and a column index
    /// directly into its four. That derivation is the reference's, and it is
    /// the same one the pinned literal in `patches` checks independently.
    /// Resolves a (row, column) of the tensor to a (y, x, channel) in the
    /// resized image, and the source frame it reads.
    ///
    /// Row order is **not** recomputed by walking the implementation's loops.
    /// The reference leaves its axes as (gt, gh/ms, gw/ms, ms_h, ms_w, C, tps,
    /// ps, ps) after transposing (0,1,4,7,5,8,3,2,6,9), so a row index
    /// decomposes directly into its five position axes and a column index
    /// directly into its four. That derivation is the reference's, and
    /// `patches` pins the same order independently as a literal vector.
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        row: u64,
        column: u64,
        grid_h: u64,
        grid_w: u64,
        merge: u64,
        temporal: u64,
        patch: u64,
        frame_of: &[u32],
    ) -> (u64, u64, usize, u32) {
        let groups_h = grid_h / merge;
        let groups_w = grid_w / merge;
        let per_group_t = groups_h * groups_w * merge * merge;

        let group_t = row / per_group_t;
        let within = row % per_group_t;
        let group_row = within / (groups_w * merge * merge);
        let within = within % (groups_w * merge * merge);
        let group_column = within / (merge * merge);
        let within = within % (merge * merge);
        let inside_row = within / merge;
        let inside_column = within % merge;

        let patch_row = group_row * merge + inside_row;
        let patch_column = group_column * merge + inside_column;

        // Within one row the reference's order is C, tps, ps, ps with the
        // channel slowest and the patch's own pixels fastest, so the column
        // index divides from the outside in.
        let per_channel = temporal * patch * patch;
        let channel = column / per_channel;
        let rest = column % per_channel;
        let slot = rest / (patch * patch);
        let rest = rest % (patch * patch);
        let inside_y = rest / patch;
        let inside_x = rest % patch;

        let y = patch_row * patch + inside_y;
        let x = patch_column * patch + inside_x;
        let frame = frame_of[(group_t * temporal + slot) as usize];
        (y, x, channel as usize, frame)
    }

    /// The composed value at a tensor position, given a sampler for the 8-bit
    /// value that reached that position.
    #[allow(clippy::too_many_arguments)]
    fn expect_at(
        row: u64,
        column: u64,
        grid_h: u64,
        grid_w: u64,
        merge: u64,
        temporal: u64,
        patch: u64,
        frame_of: &[u32],
        sample: impl Fn(u32, u32, u32, usize) -> u8,
    ) -> f32 {
        let (y, x, channel, frame) = resolve(
            row, column, grid_h, grid_w, merge, temporal, patch, frame_of,
        );
        normalised(
            sample(frame, y as u32, x as u32, channel),
            PROCESSOR_MEAN[channel],
            PROCESSOR_STD[channel],
        )
    }

    #[test]
    fn a_no_resize_image_composes_into_the_planned_tensor() {
        let geometry = tower_geometry();
        let (mean, std) = processor_normalization();
        // The planner snaps an extent up to the minimum planned area, so a
        // no-resize case is one that is already whole: 256x256 is exactly that
        // minimum and is a whole number of 32-pixel merge groups.
        let plan = VisualPlan::image(geometry, 256, 256).expect("planned");
        assert_eq!(plan.resized().width, 256, "this case is the no-resize one");
        assert_eq!(plan.resized().height, 256);

        let frames = source_rgb(256, 256, 1);
        let tensor =
            compose(&frames, 256, 256, RGB_CHANNELS, &plan, &mean, &std).expect("composed");

        assert_eq!(tensor.rows, 256);
        assert_eq!(tensor.columns, 3 * 2 * 16 * 16);
        assert_eq!(tensor.grid_t, 1);
        assert_eq!(tensor.grid_h, 16);
        assert_eq!(tensor.grid_w, 16);

        // An image is one frame the temporal axis duplicates.
        let padding = TemporalPadding::for_frames(geometry, 1).expect("pads");
        assert_eq!(tensor.raw_frames, 1);
        assert_eq!(tensor.padded_frames, 2);

        let grid = plan.grid();
        let sample = |_frame: u32, y: u32, x: u32, channel: usize| {
            frames[((y * 256 + x) as usize) * 3 + channel]
        };
        let frame_of = padding.frame_indices();

        // Every element of every row, against a direct index derivation. This
        // is the full check, not a sample of it.
        for row in 0..tensor.rows {
            for column in 0..tensor.columns {
                let expected = expect_at(
                    row,
                    column,
                    u64::from(grid.h),
                    u64::from(grid.w),
                    2,
                    2,
                    16,
                    &frame_of,
                    sample,
                );
                let got = tensor.data[(row * tensor.columns + column) as usize];
                assert!(
                    (got - expected).abs() <= COMPOSITION_TOLERANCE,
                    "row {row} column {column}: got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn a_three_frame_sequence_pads_by_repeating_its_last_frame() {
        let geometry = tower_geometry();
        let (mean, std) = processor_normalization();
        let timestamps = [0.0f64, 0.5, 1.0];
        let plan = VisualPlan::frame_sequence(geometry, 64, 64, &timestamps).expect("planned");
        assert_eq!(plan.sampled(), &[0, 1, 2]);

        // Three frames pad to four, so the second temporal group reads frame 2
        // in both of its slots. The blue channel differs per frame, so a repeat
        // is visible rather than assumed.
        let padding = TemporalPadding::for_frames(geometry, 3).expect("pads");
        assert_eq!(padding.padded_frames, 4);
        assert_eq!(padding.frame_indices(), vec![0, 1, 2, 2]);

        let frames = source_rgb(64, 64, 3);
        let tensor = compose(&frames, 64, 64, RGB_CHANNELS, &plan, &mean, &std).expect("composed");
        assert_eq!(tensor.rows, 32, "two temporal groups");
        assert_eq!(tensor.raw_frames, 3);
        assert_eq!(tensor.padded_frames, 4);

        let grid = plan.grid();
        let sample = |frame: u32, y: u32, x: u32, channel: usize| {
            let plane = 64 * 64 * 3;
            frames[frame as usize * plane + (y as usize * 64 + x as usize) * 3 + channel]
        };

        // The padding the tensor must show is the literal [0, 1, 2, 2], not
        // `TemporalPadding::frame_indices()` read back from the code that built
        // the tensor. Deriving it from the same function would let a wrong pad
        // pass by agreeing with itself, which is the hole a maximum over a
        // channel block leaves open: a maximum survives both wrong answers.
        let padded_frames: &[u32] = &[0, 1, 2, 2];

        // Every element of every row, against a derivation that never walks the
        // implementation's loops. This is the full check, not a sample of it,
        // and it covers the mean and standard deviation because `expect_at`
        // applies the processor's own normalisation to the source byte.
        for row in 0..tensor.rows {
            for column in 0..tensor.columns {
                let expected = expect_at(
                    row,
                    column,
                    u64::from(grid.h),
                    u64::from(grid.w),
                    2,
                    2,
                    16,
                    padded_frames,
                    sample,
                );
                let got = tensor.data[(row * tensor.columns + column) as usize];
                assert!(
                    (got - expected).abs() <= COMPOSITION_TOLERANCE,
                    "row {row} column {column}: got {got}, expected {expected}"
                );
            }
        }

        // The padded slot on its own, so a regression names the slot instead of
        // a row number: the second temporal group's slot 1 must repeat frame 2.
        // The two wrong answers are separated from what the tensor holds while
        // the sweep runs, so the test also proves it can tell this tensor from a
        // zero-filled pad and from a frame-1 repeat without waiting for a
        // mutation to demonstrate it.
        let merge = 2u64;
        let temporal = 2u64;
        let patch = 16u64;
        let per_channel = temporal * patch * patch;
        let per_group_t = u64::from(grid.h) / merge * (u64::from(grid.w) / merge) * merge * merge;
        let wrong_frame: &[u32] = &[0, 1, 2, 1];
        let mut pad_elements = 0u64;
        let mut apart_from_zero_fill = 0u64;
        let mut apart_from_frame_one = 0u64;
        for row in per_group_t..tensor.rows {
            for column in 0..tensor.columns {
                if column % per_channel < patch * patch {
                    continue; // slot 0 of the channel block
                }
                let index = (row * tensor.columns + column) as usize;
                let got = tensor.data[index];
                let channel = (column / per_channel) as usize;
                let zero_filled = normalised(0, mean[channel], std[channel]);
                let repeated_frame_one = expect_at(
                    row,
                    column,
                    u64::from(grid.h),
                    u64::from(grid.w),
                    merge,
                    temporal,
                    patch,
                    wrong_frame,
                    sample,
                );
                pad_elements += 1;
                if (got - zero_filled).abs() > COMPOSITION_TOLERANCE {
                    apart_from_zero_fill += 1;
                }
                if (got - repeated_frame_one).abs() > COMPOSITION_TOLERANCE {
                    apart_from_frame_one += 1;
                }
            }
        }
        assert_eq!(
            pad_elements,
            per_group_t * RGB_CHANNELS as u64 * patch * patch,
            "slot 1 of the second temporal group must cover every element of its rows"
        );
        assert!(
            apart_from_zero_fill > 0 && apart_from_frame_one > 0,
            "the padded slot must be separable from a zero fill and from a frame-1 \
             repeat, or this oracle cannot detect either: {apart_from_zero_fill} of \
             {pad_elements} differ from zero fill, {apart_from_frame_one} from frame 1"
        );
    }

    /// Pillow 12.2.0's own bicubic answer for [`source_rgb`] 20x20 resized to
    /// 256x256, at twelve probed positions.
    ///
    /// The probed positions are (row, column) pairs into the composed tensor;
    /// each resolves to one (y, x, channel) in the resized image by the
    /// reference's axis order, and the byte here is what Pillow produced there.
    ///
    /// Pinned rather than recomputed so this crate's end-to-end claim does not
    /// depend on the Pillow build that happens to be installed. Regenerating:
    ///
    /// ```text
    /// Image.frombytes("RGB", (20, 20), source).resize((256, 256), BICUBIC)
    /// ```
    ///
    /// Only these positions are pinned rather than the whole 256x256 image,
    /// because a full golden would be 192 KiB of literals. The *filter* is
    /// pinned in full by `resample`'s own goldens; what this test adds is the
    /// composition around it.
    const RESIZE_PROBES: [(u64, u64); 12] = [
        (0, 0),
        (0, 1),
        (0, 512),
        (0, 1535),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (16, 0),
        (255, 0),
        (255, 1535),
        (100, 768),
    ];
    const RESIZE_REFERENCE: [u8; 12] = [0, 0, 0, 128, 6, 0, 6, 16, 76, 147, 128, 56];

    #[test]
    fn a_genuine_resize_composes_to_the_pinned_reference_answer() {
        let geometry = tower_geometry();
        let (mean, std) = processor_normalization();
        // 20 is not a whole number of 32-pixel merge groups, and the plan snaps
        // it up to the minimum planned area, so this really is a resize.
        let plan = VisualPlan::image(geometry, 20, 20).expect("planned");
        assert_eq!(
            (plan.resized().width, plan.resized().height),
            (256, 256),
            "this case must be a genuine resize"
        );

        let frames = source_rgb(20, 20, 1);
        let tensor = compose(&frames, 20, 20, RGB_CHANNELS, &plan, &mean, &std).expect("composed");
        assert_eq!(tensor.rows, 256);
        assert_eq!(tensor.columns, 1536);

        let grid = plan.grid();
        let padding = TemporalPadding::for_frames(geometry, 1).expect("pads");
        let frame_of = padding.frame_indices();

        for (probe, (row, column)) in RESIZE_PROBES.iter().enumerate() {
            let reference = RESIZE_REFERENCE[probe];
            let (y, x, channel, _) = resolve(
                *row,
                *column,
                u64::from(grid.h),
                u64::from(grid.w),
                2,
                2,
                16,
                &frame_of,
            );
            let expected = normalised(reference, PROCESSOR_MEAN[channel], PROCESSOR_STD[channel]);
            let got = tensor.data[(row * tensor.columns + column) as usize];
            assert!(
                (got - expected).abs() <= COMPOSITION_TOLERANCE,
                "row {row} column {column} is the resized sample at ({y},{x}) \
                 channel {channel}: got {got}, expected {expected}"
            );
        }
    }

    // ---- refusals -------------------------------------------------------

    #[test]
    fn a_partial_frame_is_refused_with_the_length_it_expected() {
        let (mean, std) = processor_normalization();
        let plan = VisualPlan::image(tower_geometry(), 64, 64).expect("planned");
        let frames = source_rgb(64, 64, 1);
        let short = &frames[..frames.len() - 1];

        assert_eq!(
            compose(short, 64, 64, RGB_CHANNELS, &plan, &mean, &std).expect_err("partial frame"),
            ComposeError::PixelLength {
                expected: 64 * 64 * 3,
                found: frames.len() - 1,
            }
        );
    }

    #[test]
    fn a_zero_or_wrong_channel_count_is_refused_by_name() {
        let (mean, std) = processor_normalization();
        let plan = VisualPlan::image(tower_geometry(), 64, 64).expect("planned");
        let frames = source_rgb(64, 64, 1);

        assert_eq!(
            compose(&frames, 64, 64, 0, &plan, &mean, &std).expect_err("no channels"),
            ComposeError::ZeroChannels
        );
        assert_eq!(
            compose(&frames, 64, 64, 4, &plan, &mean, &std).expect_err("rgba"),
            ComposeError::ChannelCount { found: 4 }
        );
    }

    #[test]
    fn a_zero_extent_names_the_dimension_and_its_value() {
        let (mean, std) = processor_normalization();
        let plan = VisualPlan::image(tower_geometry(), 64, 64).expect("planned");
        let frames = source_rgb(64, 64, 1);

        assert_eq!(
            compose(&frames, 0, 64, RGB_CHANNELS, &plan, &mean, &std).expect_err("no width"),
            ComposeError::RowWidth {
                dimension: "width",
                value: 0
            }
        );
        assert_eq!(
            compose(&frames, 64, 0, RGB_CHANNELS, &plan, &mean, &std).expect_err("no height"),
            ComposeError::RowWidth {
                dimension: "height",
                value: 0
            }
        );
    }

    #[test]
    fn a_frame_count_that_disagrees_with_the_plan_is_refused_rather_than_resampled_twice() {
        // The plan kept three source frames. Handing it one decoded frame must
        // be refused, not quietly padded or re-sampled.
        let (mean, std) = processor_normalization();
        let timestamps = [0.0f64, 0.5, 1.0];
        let plan =
            VisualPlan::frame_sequence(tower_geometry(), 64, 64, &timestamps).expect("planned");
        let frames = source_rgb(64, 64, 1);

        assert_eq!(
            compose(&frames, 64, 64, RGB_CHANNELS, &plan, &mean, &std)
                .expect_err("one frame for a three-frame plan"),
            ComposeError::PixelLength {
                expected: 64 * 64 * 3 * 3,
                found: 64 * 64 * 3,
            }
        );
    }

    #[test]
    fn compose_fused_lut_matches_unfused_reference_bit_exact() {
        let geometry = tower_geometry();
        let mean = [0.481_454_67f32, 0.457_827_5, 0.408_210_73];
        let std = [0.268_629_55f32, 0.261_302_6, 0.275_777_1];

        let unfused_reference = |frames: &[u8], width: u32, height: u32, plan: &VisualPlan| {
            let selected = plan.sampled().len().max(1);
            let plane = width as usize * height as usize * RGB_CHANNELS;
            let resized = plan.resized();
            let pixels = resized.width as usize * resized.height as usize;
            let mut chw = vec![0.0f32; pixels * RGB_CHANNELS * selected];
            for frame in 0..selected {
                let src = &frames[frame * plane..(frame + 1) * plane];
                let resampled = resample_bicubic(
                    src,
                    width,
                    height,
                    RGB_CHANNELS,
                    resized.width,
                    resized.height,
                )
                .expect("resample");
                let mut norm = crate::resample::rescale_to_unit(&resampled);
                crate::resample::normalize_in_place(&mut norm, RGB_CHANNELS, &mean, &std)
                    .expect("normalize");
                let dst_base = frame * pixels * RGB_CHANNELS;
                for px in 0..pixels {
                    chw[dst_base + px] = norm[px * 3];
                    chw[dst_base + pixels + px] = norm[px * 3 + 1];
                    chw[dst_base + 2 * pixels + px] = norm[px * 3 + 2];
                }
            }
            crate::patches::assemble(
                &chw,
                selected as u32,
                resized.width,
                resized.height,
                RGB_CHANNELS,
                plan.geometry(),
            )
            .expect("assemble")
        };

        // Single images: no-resize small, genuine resize, multi-threaded no-resize,
        // and multi-threaded genuine resize.
        for (w, h) in [(256u32, 256u32), (100, 77), (512, 512), (640, 480)] {
            let plan = VisualPlan::image(geometry, w, h).expect("plan");
            let frames = source_rgb(w, h, 1);
            let got = compose(&frames, w, h, RGB_CHANNELS, &plan, &mean, &std).expect("composed");
            let expected = unfused_reference(&frames, w, h, &plan);
            assert_eq!(got.rows, expected.rows, "rows for {w}x{h}");
            assert_eq!(got.columns, expected.columns, "columns for {w}x{h}");
            assert_eq!(got.data.len(), expected.data.len());
            assert!(
                got.data
                    .iter()
                    .zip(&expected.data)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "bit-exact mismatch for image {w}x{h}"
            );
        }

        // Multi-frame sequences with temporal padding (small and multi-threaded large).
        for (w, h, frame_count) in [(64u32, 64u32, 3usize), (320, 256, 3)] {
            let timestamps: Vec<f64> = (0..frame_count).map(|i| i as f64 * 0.5).collect();
            let plan = VisualPlan::frame_sequence(geometry, w, h, &timestamps).expect("plan");
            let frames = source_rgb(w, h, frame_count as u32);
            let got = compose(&frames, w, h, RGB_CHANNELS, &plan, &mean, &std).expect("composed");
            let expected = unfused_reference(&frames, w, h, &plan);
            assert_eq!(got.rows, expected.rows);
            assert_eq!(got.columns, expected.columns);
            assert!(
                got.data
                    .iter()
                    .zip(&expected.data)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "bit-exact mismatch for {frame_count}-frame sequence {w}x{h}"
            );
        }
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    /// The tower's own geometry: patch 16, two temporal slots, merge 2.
    fn tower() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("tower geometry")
    }

    // ---- Correction round, phase one -------------------------------------

    #[test]
    fn hostile_dimensions_are_a_named_overflow_rather_than_a_panic() {
        // An empty buffer with a perfectly ordinary plan, and dimensions whose
        // product overflows u64 once the channel count is applied. The length
        // check must be able to refuse, which it cannot do if the product it
        // compares against is itself unchecked.
        let (mean, std) = processor_normalization();
        let plan = VisualPlan::image(tower(), 256, 256).expect("planned");

        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compose(&[], u32::MAX, u32::MAX, RGB_CHANNELS, &plan, &mean, &std)
        }));

        assert!(
            outcome.is_ok(),
            "hostile dimensions panicked instead of refusing"
        );
        assert!(
            outcome.expect("no panic").is_err(),
            "hostile dimensions must be a refusal, not Ok"
        );
    }

    #[test]
    fn a_frame_count_that_overflows_the_expected_size_is_refused() {
        // The second unchecked product: a plan holding several sampled frames
        // multiplies the plane by the frame count.
        let (mean, std) = processor_normalization();
        let timestamps = [0.0f64, 0.5, 1.0];
        let plan = VisualPlan::frame_sequence(tower(), 64, 64, &timestamps).expect("planned");

        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compose(&[], u32::MAX, u32::MAX, RGB_CHANNELS, &plan, &mean, &std)
        }));

        assert!(outcome.is_ok(), "hostile dimensions panicked");
        assert!(outcome.expect("no panic").is_err());
    }

    #[test]
    fn an_empty_frame_list_is_refused_before_any_buffer_is_reserved() {
        // The ordinary refusal this replaces: a zero-length input against a
        // plan that wants real pixels.
        let (mean, std) = processor_normalization();
        let plan = VisualPlan::image(tower(), 256, 256).expect("planned");

        assert_eq!(
            compose(&[], 256, 256, RGB_CHANNELS, &plan, &mean, &std).expect_err("empty"),
            ComposeError::PixelLength {
                expected: 256 * 256 * 3,
                found: 0,
            }
        );
    }

    #[test]
    fn plan_request_with_limits_admits_32_images_at_64k_context() {
        let limits = RequestLimits::for_geometry(32, 65_536, tower());
        assert_eq!(limits, RequestLimits::new(32, 32_768));

        let thirty_two: Vec<VisualPlan> = (0..32)
            .map(|_| VisualPlan::image(tower(), 1024, 1024).expect("planned"))
            .collect();
        assert_eq!(
            plan_request_with_limits(&thirty_two, limits).expect("32 images fit in 64k context"),
            32_768
        );

        // Default plan_request still refuses at 16 images.
        assert_eq!(
            plan_request(&thirty_two),
            Err(LimitError::Limit(limits::Limit {
                name: "images per request",
                value: limits::MAX_IMAGES,
                demand: 32,
            }))
        );

        // 33 images refused naming configured limit 32 (not hardcoded 16).
        let thirty_three: Vec<VisualPlan> = (0..33)
            .map(|_| VisualPlan::image(tower(), 256, 256).expect("planned"))
            .collect();
        let err = plan_request_with_limits(&thirty_three, limits).expect_err("33 refused");
        assert_eq!(
            err,
            LimitError::Limit(limits::Limit {
                name: "images per request",
                value: 32,
                demand: 33,
            })
        );
        assert!(err.to_string().contains("limit 32 exceeded by demand 33"));

        // Per-image area cap still enforced even with raised limits.
        let oversized = VisualPlan::image(tower(), 4000, 4000).expect("planned");
        assert_eq!(
            plan_request_with_limits(&[oversized], limits),
            Err(LimitError::Limit(limits::Limit {
                name: "planned spatial area",
                value: limits::MAX_PLANNED_AREA,
                demand: 4000 * 4000,
            }))
        );
    }

    #[test]
    fn standard_config_matches_legacy_image_and_frame_plans() {
        let std_cfg = VisionProcessorConfig::standard();
        let geometry = std_cfg.patch_geometry().expect("geometry");

        for (width, height) in [(1024u32, 1024u32), (336, 3056), (1296, 80), (64, 64)] {
            let legacy = VisualPlan::image(geometry, width, height).expect("legacy");
            let configured =
                VisualPlan::image_with_config(&std_cfg, width, height).expect("configured");
            assert_eq!(configured, legacy, "image {width}x{height}");
            assert_eq!(
                plan_request(std::slice::from_ref(&legacy)),
                plan_request_with_config(std::slice::from_ref(&configured), &std_cfg),
                "plan_request parity for image {width}x{height}"
            );
        }

        let timestamps: Vec<f64> = (0..64).map(|i| i as f64 * 0.5).collect();
        let legacy_seq =
            VisualPlan::frame_sequence(geometry, 512, 512, &timestamps).expect("legacy seq");
        let cfg_seq = VisualPlan::frame_sequence_with_config(&std_cfg, 512, 512, &timestamps)
            .expect("cfg seq");
        assert_eq!(cfg_seq, legacy_seq);
        assert_eq!(
            plan_request(&[legacy_seq]).expect("legacy"),
            plan_request_with_config(&[cfg_seq], &std_cfg).expect("cfg")
        );
    }

    #[test]
    fn per_frame_budget_image_plans_up_to_4096_tokens_at_patch_14_merge_2() {
        let cfg = VisionProcessorConfig::with_per_frame_budget(14, 2, 2, 4, 4_096, 256, 2.0, 600);

        // 1792 x 1792 = (64 * 28) x (64 * 28) -> 128 x 128 patches -> 4096 merged tokens.
        let at_cap = VisualPlan::image_with_config(&cfg, 1792, 1792).expect("at cap");
        assert_eq!(
            at_cap.resized(),
            ResizedSize {
                height: 1792,
                width: 1792
            }
        );
        assert_eq!(
            at_cap.grid(),
            Grid {
                t: 1,
                h: 128,
                w: 128
            }
        );
        assert_eq!(at_cap.patches(), Some(16_384));
        assert_eq!(at_cap.merged_tokens(), Some(4_096));
        assert_eq!(at_cap.video_compression_ratio(), 1);
        assert_eq!(
            plan_request_with_config(&[at_cap], &cfg).expect("admitted"),
            4_096
        );

        // Oversized 4096 x 4096 downscales into <= 4096 merged tokens aligned to 28.
        let large = VisualPlan::image_with_config(&cfg, 4096, 4096).expect("downscaled");
        assert_eq!(large.resized().width % 28, 0);
        assert_eq!(large.resized().height % 28, 0);
        let tokens = large.merged_tokens().expect("tokens");
        assert!(tokens <= 4_096, "expected <= 4096 tokens, got {tokens}");
        assert_eq!(
            plan_request_with_config(&[large], &cfg).expect("admitted"),
            tokens
        );

        // A plan built with a higher image ceiling is refused against a tighter config cap.
        let mut tighter = cfg;
        tighter.max_image_tokens = 256;
        let big_img = VisualPlan::image_with_config(&cfg, 1792, 1792).expect("planned");
        assert_eq!(
            plan_request_with_config(&[big_img], &tighter),
            Err(LimitError::Limit(limits::Limit {
                name: "image visual tokens",
                value: 256,
                demand: 4_096,
            }))
        );
    }

    #[test]
    fn per_frame_budget_video_plans_256_frame_tokens_with_compression_4_and_600_frames() {
        let cfg = VisionProcessorConfig::with_per_frame_budget(14, 2, 2, 4, 4_096, 256, 2.0, 600);

        // 896 x 896 = (16 * 56) x (16 * 56) -> 64 x 64 patches -> 1024 spatial merged -> 256 compressed.
        let ts_600: Vec<f64> = (0..600).map(|i| i as f64 * 0.5).collect();
        let full =
            VisualPlan::frame_sequence_with_config(&cfg, 896, 896, &ts_600).expect("600 frames");
        assert_eq!(full.sampled().len(), 600);
        assert_eq!(
            full.grid(),
            Grid {
                t: 300,
                h: 64,
                w: 64
            }
        );
        assert_eq!(full.video_compression_ratio(), 4);
        assert_eq!(full.spatial_merged_tokens(), Some(300 * 1_024));
        assert_eq!(full.merged_tokens(), Some(300 * 256));
        assert_eq!(
            plan_request_with_config(&[full], &cfg).expect("admitted"),
            76_800
        );

        // 601 frames at 2 fps is refused by name.
        let ts_601: Vec<f64> = (0..601).map(|i| i as f64 * 0.5).collect();
        assert_eq!(
            VisualPlan::frame_sequence_with_config(&cfg, 896, 896, &ts_601),
            Err(LimitError::Limit(limits::Limit {
                name: "sampled frames per request",
                value: 600,
                demand: 601,
            }))
        );

        // 1920 x 1080 resizes to multiples of video_factor (56) with <= 256 tokens per group.
        let hd = VisualPlan::frame_sequence_with_config(&cfg, 1920, 1080, &[0.0, 0.5, 1.0])
            .expect("1080p 3 frames");
        assert_eq!(hd.resized().width % 56, 0);
        assert_eq!(hd.resized().height % 56, 0);
        assert_eq!(hd.sampled(), &[0, 1, 2]);
        assert_eq!(hd.temporal().padded_frames, 4);
        assert!(hd.temporal().repeats_last);
        assert_eq!(hd.grid().t, 2);
        let tokens_per_group = hd.merged_tokens().expect("tokens") / u64::from(hd.grid().t);
        assert!(
            tokens_per_group <= 256,
            "1080p frame must fit in <= 256 compressed tokens, got {tokens_per_group}"
        );
        assert!(plan_request_with_config(&[hd], &cfg).is_ok());

        // Composition works end-to-end with Muse Glimmer patch_size = 14.
        let small_clip =
            VisualPlan::frame_sequence_with_config(&cfg, 112, 112, &[0.0, 0.5, 1.0]).expect("clip");
        let rgb = vec![128u8; 112 * 112 * 3 * 3];
        let tensor = compose(
            &rgb,
            112,
            112,
            RGB_CHANNELS,
            &small_clip,
            &cfg.mean,
            &cfg.std,
        )
        .expect("composed");
        // 112/14 = 8 patches per side, t = 2 groups => 2 * 8 * 8 = 128 rows;
        // columns = 3 * 2 * 14 * 14 = 1176.
        assert_eq!(tensor.rows, 128);
        assert_eq!(tensor.columns, 3 * 2 * 14 * 14);
        assert_eq!(small_clip.merged_tokens(), Some(2 * 4));
    }

    #[test]
    fn pixtral_plan_coordinates_and_token_layout_agree_end_to_end() {
        let cfg = VisionProcessorConfig::pixtral(1_540, 14, 2);

        // 100x80 -> 112x84 -> 6x8 patches -> 3x4 merged tokens.
        let small = VisualPlan::image_with_config(&cfg, 100, 80).expect("100x80");
        assert_eq!(
            small.resized(),
            ResizedSize {
                height: 84,
                width: 112
            }
        );
        assert_eq!(small.grid(), Grid { t: 1, h: 6, w: 8 });
        assert_eq!(small.patches(), Some(48));
        assert_eq!(small.merged_tokens(), Some(12));
        assert_eq!(
            plan_request_with_config(std::slice::from_ref(&small), &cfg).expect("admitted"),
            12
        );

        let coords = axial_patch_positions(small.grid().h, small.grid().w).expect("2d coords");
        assert_eq!(coords.len(), 48);
        assert_eq!(coords[0], [0, 0]);
        assert_eq!(coords[7], [0, 7]);
        assert_eq!(coords[8], [1, 0]);
        assert_eq!(coords[47], [5, 7]);

        let layout = MergedImageTokenLayout::from_visual_plan(&small).expect("layout");
        assert_eq!(layout.merged_rows(), 3);
        assert_eq!(layout.merged_cols(), 4);
        assert_eq!(layout.image_token_count(), 12);
        assert_eq!(layout.break_token_count(), 2);
        assert_eq!(layout.end_token_count(), 1);
        assert_eq!(layout.total_tokens(), 15);
        assert_eq!(
            layout.token_ids(ImageTokenIds::pixtral_default()),
            vec![10, 10, 10, 10, 12, 10, 10, 10, 10, 12, 10, 10, 10, 10, 13]
        );

        // 3000x1500 -> 1540x784 -> 56x110 patches -> 28x55 merged (1540 [IMG] + 27 [IMG_BREAK] + 1 [IMG_END]).
        let wide = VisualPlan::image_with_config(&cfg, 3_000, 1_500).expect("3000x1500");
        assert_eq!(
            wide.resized(),
            ResizedSize {
                height: 784,
                width: 1_540
            }
        );
        assert_eq!(
            wide.grid(),
            Grid {
                t: 1,
                h: 56,
                w: 110
            }
        );
        let wide_layout = MergedImageTokenLayout::from_visual_plan(&wide).expect("wide layout");
        assert_eq!(wide_layout.merged_rows(), 28);
        assert_eq!(wide_layout.merged_cols(), 55);
        assert_eq!(wide_layout.image_token_count(), 1_540);
        assert_eq!(wide_layout.break_token_count(), 27);
        assert_eq!(wide_layout.end_token_count(), 1);
        assert_eq!(wide_layout.total_tokens(), 1_568);
        let wide_ids = wide_layout.token_ids(ImageTokenIds::pixtral_default());
        assert_eq!(wide_ids.len(), 1_568);
        assert_eq!(wide_ids.iter().filter(|&&id| id == 10).count(), 1_540);
        assert_eq!(wide_ids.iter().filter(|&&id| id == 12).count(), 27);
        assert_eq!(wide_ids.iter().filter(|&&id| id == 13).count(), 1);
        assert_eq!(wide_ids.last(), Some(&13));

        // 1000x2500 -> 616x1540 -> 110x44 patches -> 55x22 merged.
        let tall = VisualPlan::image_with_config(&cfg, 1_000, 2_500).expect("1000x2500");
        assert_eq!(
            tall.resized(),
            ResizedSize {
                height: 1_540,
                width: 616
            }
        );
        assert_eq!(
            tall.grid(),
            Grid {
                t: 1,
                h: 110,
                w: 44
            }
        );
        let tall_layout = MergedImageTokenLayout::from_visual_plan(&tall).expect("tall layout");
        assert_eq!(tall_layout.merged_rows(), 55);
        assert_eq!(tall_layout.merged_cols(), 22);
        assert_eq!(tall_layout.image_token_count(), 1_210);
        assert_eq!(tall_layout.break_token_count(), 54);
        assert_eq!(tall_layout.end_token_count(), 1);
        assert_eq!(tall_layout.total_tokens(), 1_265);
        assert!(plan_request_with_config(&[tall], &cfg).is_ok());
    }
}
