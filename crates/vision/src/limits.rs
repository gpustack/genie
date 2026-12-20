//! Input bounds, the plan validator and every named refusal.
//!
//! The validator consumes **computed plans**, not raw source extents: an input
//! that rounds up past a cap is refused on the area it planned. Nothing here
//! silently rescales or drops content to fit a budget.
//!
//! The pre-decode source caps (extent, source pixels, decoded bytes) are
//! deliberately absent. They are `decode.rs`'s, they bound a buffer that must
//! not exist yet, and they do not substitute for the limits below.

use std::fmt;

use crate::config::VisionProcessorConfig;
use crate::geometry::PatchGeometry;

/// Planned spatial pixels admitted for one image or one frame.
pub const MAX_PLANNED_AREA: u64 = 1_048_576;

/// Images admitted per request.
pub const MAX_IMAGES: u64 = 16;

/// Frames sampled per request, after 2 fps sampling.
pub const MAX_SAMPLED_FRAMES: u64 = 64;

/// Sampling rate over the supplied timestamps.
pub const SAMPLE_FPS: f64 = 2.0;

/// How far a frame moment may fall short of a whole count before the shortfall
/// is treated as real rather than as floating-point noise.
///
/// Timestamps arrive as presentation times multiplied by a time base, so a span
/// that is exactly one second commonly subtracts to 0.9999999999999999 rather
/// than 1.0. Flooring that product turns a three-frame sequence into a
/// two-frame plan and silently drops a frame the caller actually supplied.
///
/// The bound is in **moments**, not seconds. It sits about seven orders of
/// magnitude above the ~1e-16 relative error of subtracting two doubles, and far
/// below any real frame interval, so a sequence genuinely short of a whole
/// count is still downsampled. That is what
/// `a_true_short_interval_is_still_downsampled` pins: 0.98 s is 0.02 s short of
/// two intervals, four orders of magnitude wider than this bound.
const FRAME_MOMENT_TOLERANCE: f64 = 1e-9;

/// Merged visual tokens admitted per request, counting temporal padding.
pub const MAX_MERGED_TOKENS: u64 = 8192;

/// Request-level visual bounds derived from `--max-images` and `--context`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestLimits {
    /// Images admitted per request (defaults to [`MAX_IMAGES`]).
    pub max_images: u64,
    /// Aggregate merged visual tokens admitted per request (defaults to
    /// [`MAX_MERGED_TOKENS`]).
    pub max_merged_tokens: u64,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            max_images: MAX_IMAGES,
            max_merged_tokens: MAX_MERGED_TOKENS,
        }
    }
}

impl RequestLimits {
    /// Construct explicit request-level visual bounds.
    pub const fn new(max_images: u64, max_merged_tokens: u64) -> Self {
        Self {
            max_images,
            max_merged_tokens,
        }
    }

    /// Derive request-level visual bounds from `max_images`, `context_tokens`,
    /// and the per-image merged-token ceiling (`max_tokens_per_image`).
    ///
    /// - When `max_images <= MAX_IMAGES` (including the default `16`), keeps
    ///   [`MAX_MERGED_TOKENS`] (`8192`) bounded by `context_tokens`.
    /// - When `max_images > MAX_IMAGES`, allows up to
    ///   `max(MAX_MERGED_TOKENS, max_images * max_tokens_per_image)` bounded by
    ///   `context_tokens`, while per-image [`MAX_PLANNED_AREA`] remains intact.
    pub const fn for_context(
        max_images: u64,
        context_tokens: u64,
        max_tokens_per_image: u64,
    ) -> Self {
        let visual_budget = if max_images > MAX_IMAGES {
            let scaled = max_images.saturating_mul(max_tokens_per_image);
            if scaled > MAX_MERGED_TOKENS {
                scaled
            } else {
                MAX_MERGED_TOKENS
            }
        } else {
            MAX_MERGED_TOKENS
        };
        let max_merged_tokens = if visual_budget < context_tokens {
            visual_budget
        } else {
            context_tokens
        };
        Self {
            max_images,
            max_merged_tokens,
        }
    }

    /// Derive request-level visual bounds from `max_images`, `context_tokens`,
    /// and a checkpoint's [`PatchGeometry`].
    ///
    /// Computes `max_tokens_per_image` directly from [`MAX_PLANNED_AREA`] and
    /// `geometry.factor()^2` (for example `1_048_576 / 32^2 = 1024` for
    /// `patch_size = 16, spatial_merge_size = 2`).
    pub const fn for_geometry(
        max_images: u64,
        context_tokens: u64,
        geometry: PatchGeometry,
    ) -> Self {
        let factor = geometry.factor() as u64;
        let pixels_per_merged_token = factor.saturating_mul(factor);
        let max_tokens_per_image = match MAX_PLANNED_AREA.checked_div(pixels_per_merged_token) {
            Some(tokens) => tokens,
            None => 0,
        };
        Self::for_context(max_images, context_tokens, max_tokens_per_image)
    }
}

/// Which input a plan came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    /// A single image. `grid.t` is 1.
    Image,
    /// An ordered frame sequence.
    FrameSequence,
}

/// One computed plan, reduced to what the bounds are stated in.
///
/// Internal by design. Its fields are the quantities the bounds are written in,
/// so a public one would let a caller assert its own demand instead of having
/// it computed from a real plan. [`crate::plan_request`] is the entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlanItem {
    pub kind: InputKind,
    /// `height * width` of the *planned* resize.
    pub planned_area: u64,
    /// Decoder tokens this item contributes, temporal padding included.
    pub merged_tokens: u64,
    /// Temporal groups (`grid.t`), used to verify per-group frame token caps.
    pub temporal_groups: u64,
    /// Frames kept by the sampler; 0 for an image.
    pub sampled_frames: u64,
}

/// A refused demand, naming the limit it broke and the value it asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limit {
    /// The bound's name, as the caller sees it.
    pub name: &'static str,
    /// The admitted value.
    pub value: u64,
    /// The value actually demanded.
    pub demand: u64,
}

impl fmt::Display for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} limit {} exceeded by demand {}",
            self.name, self.value, self.demand
        )
    }
}

/// Every way a plan or its input is refused.
///
/// Each variant names what was demanded, because a caller must be able to
/// downscale or shorten its input rather than guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitError {
    /// Absolute aspect ratio above the processor's guard.
    AspectRatio {
        limit: u64,
        longest: u64,
        shortest: u64,
    },
    /// The frame path's extra guard: a dimension below `factor`.
    BelowFactor { limit: u64, demand: u64 },
    /// A zero extent, which would make the aspect ratio undefined.
    ZeroDimension,
    /// A planned geometry that is not a whole number of patches.
    GridMisaligned {
        dimension: &'static str,
        extent: u64,
    },
    /// A patch geometry member that cannot describe a usable grid.
    PatchGeometry { field: &'static str, value: u64 },
    /// A processor configuration parameter that violates an invariant.
    InvalidConfig {
        field: &'static str,
        reason: &'static str,
    },
    /// A frame sequence with no frames.
    NoFrames,
    /// A timestamp that is NaN or infinite.
    NonFiniteTimestamp { index: usize },
    /// A timestamp that goes backwards.
    TimestampOrder { index: usize },
    /// A checked product that did not fit.
    ArithmeticOverflow { quantity: &'static str },
    /// A numeric bound was exceeded.
    Limit(Limit),
}

impl fmt::Display for LimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AspectRatio {
                limit,
                longest,
                shortest,
            } => write!(
                f,
                "absolute aspect ratio limit {limit} exceeded by demand {} ({longest}/{shortest})",
                *longest as f64 / *shortest as f64
            ),
            Self::BelowFactor { limit, demand } => {
                write!(f, "dimension limit {limit} exceeded by demand {demand}")
            }
            Self::ZeroDimension => write!(f, "extent must be greater than zero"),
            Self::GridMisaligned { dimension, extent } => {
                write!(f, "{dimension} {extent} is not a whole number of patches")
            }
            Self::PatchGeometry { field, value } => {
                write!(f, "{field} {value} cannot describe a usable patch grid")
            }
            Self::InvalidConfig { field, reason } => {
                write!(f, "invalid vision processor config for {field}: {reason}")
            }
            Self::NoFrames => write!(f, "a frame sequence needs at least one frame"),
            Self::NonFiniteTimestamp { index } => {
                write!(f, "timestamp {index} is not finite")
            }
            Self::TimestampOrder { index } => {
                write!(f, "timestamp {index} goes backwards")
            }
            Self::ArithmeticOverflow { quantity } => {
                write!(f, "{quantity} overflowed the checked arithmetic")
            }
            Self::Limit(limit) => limit.fmt(f),
        }
    }
}

impl std::error::Error for LimitError {}

fn refuse(name: &'static str, value: u64, demand: u64) -> LimitError {
    LimitError::Limit(Limit {
        name,
        value,
        demand,
    })
}

/// Checks a set of computed plans against the request-level bounds.
///
/// Returns the aggregate merged-token count, which is itself a limit, so a
/// caller that wants the total does not have to re-sum the plans.
///
/// The sampled-frame cap is a **request-wide** bound, not a per-sequence one:
/// two sequences that each stay under it can still add up past it, and the
/// refusal names the combined demand.
///
/// A refusal names the **whole** request, never the prefix at which a running
/// total first crossed a cap. A caller told "demand 17" for twenty images would
/// shrink to seventeen and be refused again, which makes the message useless for
/// the only thing it is for. So every demand is computed in full first, and the
/// bounds are compared afterwards.
///
/// The refusal order is fixed and is stated here because a caller acts on the
/// first one: a single oversized item, then the image count, then the sampled
/// frames, then the merged tokens.
#[cfg(test)]
pub(crate) fn validate(items: &[PlanItem]) -> Result<u64, LimitError> {
    validate_with_limits(items, RequestLimits::default())
}

/// Checks a set of computed plans against caller-configured request-level bounds.
pub(crate) fn validate_with_limits(
    items: &[PlanItem],
    limits: RequestLimits,
) -> Result<u64, LimitError> {
    validate_with_bounds(
        items,
        MAX_PLANNED_AREA,
        None,
        None,
        MAX_SAMPLED_FRAMES,
        limits,
    )
}

/// Checks a set of computed plans against a [`VisionProcessorConfig`] and
/// caller-configured [`RequestLimits`].
pub(crate) fn validate_with_config(
    items: &[PlanItem],
    config: &VisionProcessorConfig,
    limits: RequestLimits,
) -> Result<u64, LimitError> {
    config.validate()?;
    validate_with_bounds(
        items,
        config.max_planned_area_pixels,
        Some(config.max_image_tokens),
        config.frame_tokens,
        config.max_frames,
        limits,
    )
}

fn validate_with_bounds(
    items: &[PlanItem],
    max_planned_area_pixels: u64,
    max_image_tokens: Option<u64>,
    max_frame_tokens: Option<u64>,
    max_sampled_frames: u64,
    limits: RequestLimits,
) -> Result<u64, LimitError> {
    // The per-item area check runs first and in order, because it is about one
    // plan rather than about the request as a whole: the caller can fix that one
    // image without rethinking the request.
    for item in items {
        if item.planned_area > max_planned_area_pixels {
            return Err(refuse(
                "planned spatial area",
                max_planned_area_pixels,
                item.planned_area,
            ));
        }
        if item.kind == InputKind::Image {
            if let Some(cap) = max_image_tokens {
                if item.merged_tokens > cap {
                    return Err(refuse("image visual tokens", cap, item.merged_tokens));
                }
            }
        } else if let Some(cap) = max_frame_tokens {
            let per_group = if item.temporal_groups == 0 {
                item.merged_tokens
            } else {
                item.merged_tokens.div_ceil(item.temporal_groups)
            };
            if per_group > cap {
                return Err(refuse("frame visual tokens", cap, per_group));
            }
        }
    }

    // Every demand, in full, before any bound is compared.
    let mut images: u64 = 0;
    let mut sampled_frames: u64 = 0;
    let mut merged: u64 = 0;

    for item in items {
        if item.kind == InputKind::Image {
            images = images
                .checked_add(1)
                .ok_or(LimitError::ArithmeticOverflow {
                    quantity: "image count",
                })?;
        } else {
            sampled_frames = sampled_frames.checked_add(item.sampled_frames).ok_or(
                LimitError::ArithmeticOverflow {
                    quantity: "sampled frame count",
                },
            )?;
        }
        merged = merged
            .checked_add(item.merged_tokens)
            .ok_or(LimitError::ArithmeticOverflow {
                quantity: "aggregate merged tokens",
            })?;
    }

    if images > limits.max_images {
        return Err(refuse("images per request", limits.max_images, images));
    }
    if sampled_frames > max_sampled_frames {
        return Err(refuse(
            "sampled frames per request",
            max_sampled_frames,
            sampled_frames,
        ));
    }
    if merged > limits.max_merged_tokens {
        return Err(refuse(
            "merged visual tokens per request",
            limits.max_merged_tokens,
            merged,
        ));
    }
    Ok(merged)
}

/// Plans which supplied frames a sequence samples, at `fps`, as source indices.
///
/// This is timestamp **planning** only: it names which frames survive and in
/// what order, and touches no pixel. Reading, decoding and holding those frames
/// is `decode.rs`'s.
///
/// The count is a rate question alone: how many moments the span holds at `fps`,
/// counting both endpoints. It is deliberately **not** a whole number of
/// temporal patches. Grouping the sampled frames into patches belongs to
/// [`crate::geometry::TemporalPadding`], which pads by repeating the last frame;
/// folding that grouping in here is what made an odd already-2fps sequence lose
/// one of its frames to reach a whole patch count.
///
/// Selection is uniform in **time**, not in index: the moments are spread evenly
/// across the span and each is matched to the nearest supplied timestamp, so an
/// unevenly spaced sequence keeps the frames that actually cover its duration.
///
/// `geometry` is taken and deliberately not consulted, so that changing a
/// checkpoint's temporal patch size cannot move a sampled index. It is named
/// `_geometry` because leaving it unread is the whole point of this change.
///
/// Exceeding the sampled-frame cap is a refusal naming the demand, never a
/// truncation of the plan to fit.
pub fn sample_frames(
    geometry: PatchGeometry,
    timestamps: &[f64],
    fps: f64,
) -> Result<Vec<u32>, LimitError> {
    sample_frames_with_max(geometry, timestamps, fps, MAX_SAMPLED_FRAMES)
}

/// Plans which supplied frames a sequence samples at `fps`, bounded by a
/// caller-supplied `max_sampled_frames` ceiling.
pub fn sample_frames_with_max(
    _geometry: PatchGeometry,
    timestamps: &[f64],
    fps: f64,
    max_sampled_frames: u64,
) -> Result<Vec<u32>, LimitError> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(LimitError::InvalidConfig {
            field: "fps",
            reason: "must be finite and positive",
        });
    }
    if max_sampled_frames == 0 {
        return Err(LimitError::InvalidConfig {
            field: "max_frames",
            reason: "must be greater than zero",
        });
    }
    let Some(head) = timestamps.first() else {
        return Err(LimitError::NoFrames);
    };
    for (index, ts) in timestamps.iter().enumerate() {
        if !ts.is_finite() {
            return Err(LimitError::NonFiniteTimestamp { index });
        }
        if index > 0 && *ts < timestamps[index - 1] {
            return Err(LimitError::TimestampOrder { index });
        }
    }

    let supplied = timestamps.len();
    let first = *head;
    let duration = timestamps[supplied - 1] - first;

    // Whole `fps` steps that fit in the span, plus the first moment. The float
    // cast saturates, so an absurd span cannot wrap.
    //
    // The tolerance absorbs the representation error of `last - first` on a
    // span that is a whole number of intervals, so a pts-derived sequence is
    // not shortened by one frame.
    let demand = ((duration * fps + FRAME_MOMENT_TOLERANCE).floor() as u64).saturating_add(1);

    // The available input bounds the plan **before** the cap is consulted. A
    // span long enough to hold more moments than the caller supplied can only
    // ever select the frames that exist, so restricting here is what keeps a
    // two-frame input from being refused for a demand of 201 that it never
    // makes. Nothing is allocated beyond what the caller supplied.
    let wanted = demand.min(supplied as u64).max(1) as usize;
    if wanted == 1 {
        return Ok(vec![0]);
    }

    let step = duration / (wanted - 1) as f64;
    // Storage is bounded by the cap, not by the caller's timestamp length: the
    // traversal is bounded by the input, but only the admitted indices are ever
    // held. Distinct selections past the cap are still counted, so a refusal
    // names the real total rather than the first number past it.
    let cap_hint = usize::try_from(max_sampled_frames)
        .unwrap_or(wanted)
        .min(wanted);
    let mut sampled: Vec<u32> = Vec::with_capacity(cap_hint);
    let mut previous: Option<usize> = None;
    let mut distinct: u64 = 0;

    for moment in 0..wanted {
        let index = nearest_timestamp(timestamps, first + step * moment as f64);
        // The moments are ordered and the timestamps are non-decreasing, so the
        // matched indices are too; two moments can still land on one frame when
        // the input is sparser than the rate, and that frame is kept once.
        // `previous` rather than the stored tail, because storage stops at the
        // cap while counting does not.
        if previous == Some(index) {
            continue;
        }
        previous = Some(index);
        distinct += 1;
        if (sampled.len() as u64) < max_sampled_frames {
            sampled.push(index as u32);
        }
    }

    // The cap names what the plan actually selects, not what the clock could
    // hold: a long span crowded into two clusters selects few distinct frames
    // and is admitted. Exceeding the cap is still a refusal naming the demand,
    // never a truncation of the plan to fit.
    if distinct > max_sampled_frames {
        return Err(refuse(
            "sampled frames per request",
            max_sampled_frames,
            distinct,
        ));
    }
    Ok(sampled)
}

/// The index of the supplied timestamp closest to `target`.
///
/// The timestamps are non-decreasing once `sample_frames` has checked them, so
/// this is a binary search. An exact tie takes the earlier frame, so the choice
/// is deterministic rather than dependent on scan order.
fn nearest_timestamp(timestamps: &[f64], target: f64) -> usize {
    let upper = timestamps.partition_point(|ts| *ts < target);
    if upper == 0 {
        return 0;
    }
    if upper == timestamps.len() {
        return timestamps.len() - 1;
    }
    let lower = upper - 1;
    if target - timestamps[lower] <= timestamps[upper] - target {
        lower
    } else {
        upper
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::TemporalPadding;

    fn target() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("target geometry")
    }

    fn image(planned_area: u64, merged_tokens: u64) -> PlanItem {
        PlanItem {
            kind: InputKind::Image,
            planned_area,
            merged_tokens,
            temporal_groups: 1,
            sampled_frames: 0,
        }
    }

    fn sequence(planned_area: u64, merged_tokens: u64, sampled_frames: u64) -> PlanItem {
        PlanItem {
            kind: InputKind::FrameSequence,
            planned_area,
            merged_tokens,
            temporal_groups: sampled_frames.div_ceil(2).max(1),
            sampled_frames,
        }
    }

    // ---- limits: exact cap accepted, one unit past refused ----

    #[test]
    fn planned_area_cap_is_exact() {
        assert_eq!(MAX_PLANNED_AREA, 1_048_576);
        assert!(validate(&[image(MAX_PLANNED_AREA, 1)]).is_ok());
        let refusal = validate(&[image(MAX_PLANNED_AREA + 1, 1)]).expect_err("one unit past");
        assert_eq!(
            refusal,
            refuse(
                "planned spatial area",
                MAX_PLANNED_AREA,
                MAX_PLANNED_AREA + 1
            )
        );
        assert!(refusal.to_string().contains("1048576"));
        assert!(refusal.to_string().contains("1048577"));
    }

    #[test]
    fn image_cap_is_16() {
        let items = |n: usize| -> Vec<PlanItem> { (0..n).map(|_| image(1024, 1)).collect() };
        assert!(validate(&items(MAX_IMAGES as usize)).is_ok());
        let refusal = validate(&items(MAX_IMAGES as usize + 1)).expect_err("seventeen");
        assert_eq!(refusal, refuse("images per request", 16, 17));
    }

    #[test]
    fn merged_token_cap_is_8192() {
        assert!(validate(&[image(1, MAX_MERGED_TOKENS)]).is_ok());
        let refusal = validate(&[image(1, MAX_MERGED_TOKENS + 1)]).expect_err("one unit past");
        assert_eq!(
            refusal,
            refuse("merged visual tokens per request", 8192, 8193)
        );
    }

    #[test]
    fn sampled_frame_cap_is_64() {
        assert!(validate(&[sequence(1, 1, MAX_SAMPLED_FRAMES)]).is_ok());
        let refusal = validate(&[sequence(1, 1, MAX_SAMPLED_FRAMES + 1)]).expect_err("one past");
        assert_eq!(refusal, refuse("sampled frames per request", 64, 65));
    }

    #[test]
    fn sampled_frame_cap_is_request_wide_not_per_sequence() {
        // Each sequence is individually inside the cap; the request is not.
        let items = vec![sequence(1, 1, 33), sequence(1, 1, 33)];
        assert!(validate(&items[..1]).is_ok());
        assert_eq!(
            validate(&items),
            Err(refuse("sampled frames per request", 64, 66))
        );

        // Exactly at the cap across two sequences is admitted, and the token
        // bound is unchanged by the split.
        let at_cap = vec![sequence(1, 4096, 32), sequence(1, 4096, 32)];
        assert_eq!(validate(&at_cap).expect("at cap"), 8192);
    }

    #[test]
    fn images_do_not_count_toward_the_sampled_frame_cap() {
        let items: Vec<PlanItem> = (0..MAX_IMAGES as usize)
            .map(|_| image(1, MAX_MERGED_TOKENS / MAX_IMAGES))
            .collect();
        assert_eq!(validate(&items).expect("admitted"), MAX_MERGED_TOKENS);
    }

    #[test]
    fn eight_images_at_the_per_image_cap_saturate_the_request_cap() {
        let items: Vec<PlanItem> = (0..8).map(|_| image(1_048_576, 1024)).collect();
        assert_eq!(validate(&items).expect("eight fit"), 8192);
        let nine: Vec<PlanItem> = (0..9).map(|_| image(1_048_576, 1024)).collect();
        let refusal = validate(&nine).expect_err("nine do not");
        assert_eq!(
            refusal,
            refuse("merged visual tokens per request", 8192, 9216)
        );
    }

    #[test]
    fn aggregate_is_checked_not_wrapped() {
        let items = vec![image(1, u64::MAX), image(1, 1)];
        assert_eq!(
            validate(&items),
            Err(LimitError::ArithmeticOverflow {
                quantity: "aggregate merged tokens"
            })
        );
    }

    #[test]
    fn empty_request_is_vacuously_admitted() {
        assert_eq!(validate(&[]).expect("empty"), 0);
    }

    // ---- 2 fps uniform sampling ----

    #[test]
    fn sampling_reproduces_the_f5_fixture() {
        // F5: source frames [0.0, 0.5, 1.0, 1.5] at 2 fps give grid t 2, so all
        // four frames are kept.
        let timestamps = [0.0, 0.5, 1.0, 1.5];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn sampling_is_uniform_over_supplied_timestamps() {
        let timestamps: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        let sampled = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled");
        assert_eq!(sampled.len(), 20);
        assert_eq!(sampled.first(), Some(&0));
        assert_eq!(sampled.last(), Some(&99));
        assert!(sampled.windows(2).all(|w| w[0] < w[1]));
        let times: Vec<f64> = sampled.iter().map(|i| timestamps[*i as usize]).collect();
        assert_eq!(times.len(), 20);
        assert_eq!(times.first(), Some(&0.0));
        assert_eq!(times.last(), Some(&9.9));
    }

    #[test]
    fn sampling_never_asks_for_frames_that_were_not_supplied() {
        // 200 frames spread over 5 s want 10 at 2 fps, and only those exist.
        let timestamps: Vec<f64> = (0..200).map(|i| i as f64 * 0.025).collect();
        let sampled = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled");
        assert_eq!(sampled.len(), 10);
        assert!(sampled.iter().all(|i| (*i as usize) < timestamps.len()));
    }

    #[test]
    fn sampling_refuses_malformed_timestamps() {
        assert_eq!(
            sample_frames(target(), &[], SAMPLE_FPS),
            Err(LimitError::NoFrames)
        );
        assert_eq!(
            sample_frames(target(), &[0.0, f64::NAN], SAMPLE_FPS),
            Err(LimitError::NonFiniteTimestamp { index: 1 })
        );
        assert_eq!(
            sample_frames(target(), &[0.0, f64::INFINITY], SAMPLE_FPS),
            Err(LimitError::NonFiniteTimestamp { index: 1 })
        );
        assert_eq!(
            sample_frames(target(), &[1.0, 0.5], SAMPLE_FPS),
            Err(LimitError::TimestampOrder { index: 1 })
        );
    }

    #[test]
    fn sampling_accepts_repeated_timestamps() {
        // Distinct frames can share a timestamp; that is not a refusal.
        let sampled = sample_frames(target(), &[0.0, 0.0, 0.0, 0.0], SAMPLE_FPS).expect("sampled");
        assert!(!sampled.is_empty());
        assert!(sampled.iter().all(|i| *i < 4));
    }

    #[test]
    fn sampling_keeps_every_already_two_fps_input() {
        // Three frames at 2 fps are already the sampling rate, so all three are
        // kept. The temporal grid pads afterwards; it does not decide here.
        let timestamps = [0.0, 0.5, 1.0];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn an_odd_already_two_fps_count_is_not_quantized_to_temporal_patches() {
        // 1, 2, 3, 4 and 5 frames at 2 fps all survive whole. Quantizing to the
        // temporal patch size would drop one of the three and of the five.
        for count in 1..=5u32 {
            let timestamps: Vec<f64> = (0..count).map(|i| i as f64 * 0.5).collect();
            let sampled = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled");
            let expected: Vec<u32> = (0..count).collect();
            assert_eq!(
                sampled, expected,
                "{count} frames at 2 fps must all be selected"
            );
        }
    }

    #[test]
    fn sampling_is_independent_of_the_temporal_patch_geometry() {
        // Sampling names frames in time. Grouping them into temporal patches is
        // `TemporalPadding`'s job, so a different temporal size must not move a
        // single index.
        let alternate = PatchGeometry::new(16, 4, 2).expect("alternate geometry");
        for count in [3usize, 5, 6, 7] {
            let timestamps: Vec<f64> = (0..count).map(|i| i as f64 * 0.5).collect();
            let under_target = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled");
            let under_alternate =
                sample_frames(alternate, &timestamps, SAMPLE_FPS).expect("sampled");
            assert_eq!(
                under_target, under_alternate,
                "{count} frames sample the same under both temporal sizes"
            );
        }
    }

    #[test]
    fn sampling_is_uniform_over_timestamps_not_over_indices() {
        // Four frames share t=0 and one sits at t=10. Uniform *index* positions
        // would answer [0,1,2,3,4]; uniform *timestamps* have to land near t=0,
        // because that is where the sequence actually is.
        let timestamps = [0.0, 0.0, 0.0, 0.0, 10.0];
        let sampled = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled");
        assert_ne!(
            sampled,
            vec![0, 1, 2, 3, 4],
            "index positions are not time positions"
        );
        assert_eq!(sampled.first(), Some(&0), "the first frame is kept");
        assert_eq!(sampled.last(), Some(&4), "the last frame is kept");
        assert!(
            sampled.windows(2).all(|w| w[0] < w[1]),
            "no supplied frame is selected twice: {sampled:?}"
        );
    }

    #[test]
    fn sampling_admits_64_and_refuses_65_named() {
        // Sixty-four already-2fps timestamps are exactly the cap. Sixty-five is
        // refused naming 65, not rounded down to 64 and not up to 66.
        let admitted: Vec<f64> = (0..=63).map(|i| i as f64 * 0.5).collect();
        assert_eq!(
            sample_frames(target(), &admitted, SAMPLE_FPS)
                .expect("at cap")
                .len(),
            64
        );

        let refused: Vec<f64> = (0..=64).map(|i| i as f64 * 0.5).collect();
        let refusal = sample_frames(target(), &refused, SAMPLE_FPS).expect_err("one past");
        assert_eq!(refusal, refuse("sampled frames per request", 64, 65));
        assert!(refusal.to_string().contains("64"));
        assert!(refusal.to_string().contains("65"));
    }

    #[test]
    fn sampling_never_drops_a_frame_when_the_input_is_sparser_than_the_rate() {
        // Three frames spread over ten seconds cannot supply 2 fps, so every
        // supplied frame is kept rather than the count being invented upward.
        let timestamps = [0.0, 5.0, 10.0];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn a_sparse_input_long_enough_to_demand_over_the_cap_is_admitted() {
        // Two frames 100 s apart hold 201 moments at 2 fps, but only two frames
        // exist. The plan is two frames and allocates two, so it is admitted:
        // refusing here would invent a duration cap the specification does not
        // state, and would turn a two-frame input into an error.
        let timestamps = [0.0, 100.0];
        let sampled = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("admitted");
        assert_eq!(sampled, vec![0, 1]);
    }

    #[test]
    fn the_cap_names_the_frames_actually_selected_not_the_moments_the_span_would_hold() {
        // A very long span crowded into two clusters selects few distinct
        // frames even though the span alone demands far more than the cap. The
        // refusal names what the plan selects, not what the clock could hold.
        let timestamps = [0.0, 0.0, 0.0, 0.0, 0.0, 10_000.0];
        let sampled = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("admitted");
        assert!(sampled.len() as u64 <= MAX_SAMPLED_FRAMES);
        assert_eq!(sampled.first(), Some(&0), "the first frame is kept");
        assert_eq!(sampled.last(), Some(&5), "the last frame is kept");
        assert!(
            sampled.windows(2).all(|w| w[0] < w[1]),
            "no supplied frame is selected twice: {sampled:?}"
        );
    }

    #[test]
    fn sampled_frame_count_drives_temporal_padding() {
        let timestamps: Vec<f64> = (0..=63).map(|i| i as f64 * 0.5).collect();
        let sampled = sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled");
        let padding = TemporalPadding::for_frames(target(), sampled.len() as u32).expect("pads");
        assert_eq!(padding.padded_frames, 64);
        assert_eq!(padding.groups, 32);
        assert!(!padding.repeats_last);

        // An odd sampled count pads up rather than dropping a frame.
        let odd = TemporalPadding::for_frames(target(), 63).expect("pads");
        assert_eq!(odd.padded_frames, 64);
        assert!(odd.repeats_last);
    }

    // ---- Correction round, phase one ------------------------------------
    //
    // Written against the interface this file already has, so they compile
    // before the corrections land, and each asserts the behaviour the
    // corrections require.

    #[test]
    fn an_already_two_fps_sequence_survives_pts_times_time_base_noise() {
        // `(37 + 500*i) * 0.001` is the shape a decoder's presentation
        // timestamps take once they are multiplied by a time base. Subtracting
        // the first from the last gives 0.9999999999999999 rather than 1.0, so
        // an exact floor turns a three-frame sequence into a two-frame plan and
        // silently drops the middle frame.
        let timestamps = [0.037, 0.537, 1.037];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
            vec![0, 1, 2],
            "a pts-derived three-frame sequence must keep all three"
        );
    }

    #[test]
    fn an_already_two_fps_sequence_survives_a_last_frame_below_one() {
        let timestamps = [0.0, 0.5, 0.9999999999999999];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn a_five_frame_pts_sequence_survives_the_same_noise() {
        let timestamps = [0.037, 0.537, 1.037, 1.537, 2.037];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
            vec![0, 1, 2, 3, 4],
            "a five-frame pts sequence must keep all five"
        );
    }

    #[test]
    fn a_true_short_interval_is_still_downsampled() {
        // 0.98 s is 0.02 s short of the full two intervals, which is far wider
        // than any floating-point noise. This is a real shortfall and the plan
        // really does hold two moments, so a tolerance must not swallow it.
        let timestamps = [0.0, 0.5, 0.98];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
            vec![0, 2]
        );
    }

    #[test]
    fn a_dense_sequence_is_still_downsampled() {
        let timestamps: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS)
                .expect("sampled")
                .len(),
            20
        );
    }

    #[test]
    fn request_of_20_images_names_20() {
        let items: Vec<PlanItem> = (0..20).map(|_| image(1024, 1)).collect();
        assert_eq!(
            validate(&items),
            Err(refuse("images per request", MAX_IMAGES, 20)),
            "the refusal must name the whole request, not where it stopped counting"
        );
    }

    #[test]
    fn three_40_frame_sequences_name_120() {
        let items = vec![sequence(1, 1, 40), sequence(1, 1, 40), sequence(1, 1, 40)];
        assert_eq!(
            validate(&items),
            Err(refuse(
                "sampled frames per request",
                MAX_SAMPLED_FRAMES,
                120
            ))
        );
    }

    #[test]
    fn an_oversized_item_is_named_before_any_aggregate() {
        // The order is stated: a per-item area refusal comes first, even when
        // the request also breaks the image count.
        let mut items: Vec<PlanItem> = (0..20).map(|_| image(1024, 1)).collect();
        items[3] = image(MAX_PLANNED_AREA + 1, 1);
        assert_eq!(
            validate(&items),
            Err(refuse(
                "planned spatial area",
                MAX_PLANNED_AREA,
                MAX_PLANNED_AREA + 1
            ))
        );
    }

    // Positive controls: these hold before the corrections and must hold after.
    #[test]
    fn frame_cap_64_and_65_boundary_is_unchanged() {
        let admitted: Vec<f64> = (0..=63).map(|i| i as f64 * 0.5).collect();
        assert_eq!(
            sample_frames(target(), &admitted, SAMPLE_FPS)
                .expect("at cap")
                .len(),
            64
        );

        let refused: Vec<f64> = (0..=64).map(|i| i as f64 * 0.5).collect();
        assert_eq!(
            sample_frames(target(), &refused, SAMPLE_FPS),
            Err(refuse("sampled frames per request", MAX_SAMPLED_FRAMES, 65))
        );
    }

    #[test]
    fn an_odd_already_two_fps_count_is_still_not_quantized() {
        for count in 1..=5u32 {
            let timestamps: Vec<f64> = (0..count).map(|i| i as f64 * 0.5).collect();
            assert_eq!(
                sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
                (0..count).collect::<Vec<u32>>(),
                "{count} frames at 2 fps must all be selected"
            );
        }
    }

    #[test]
    fn a_sparse_long_span_is_still_admitted_without_a_duration_cap() {
        let timestamps = [0.0, 100.0];
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS).expect("admitted"),
            vec![0, 1]
        );
    }

    #[test]
    fn sampling_is_still_independent_of_the_temporal_patch_geometry() {
        let alternate = PatchGeometry::new(16, 4, 2).expect("alternate geometry");
        for count in [3usize, 5, 6, 7] {
            let timestamps: Vec<f64> = (0..count).map(|i| i as f64 * 0.5).collect();
            assert_eq!(
                sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled"),
                sample_frames(alternate, &timestamps, SAMPLE_FPS).expect("sampled"),
                "{count} frames sample the same under both temporal sizes"
            );
        }
    }

    // ---- Correction round, phase three -----------------------------------
    //
    // The phase-one tests establish that each input is handled correctly. These
    // pin the values, so a later tolerance change cannot quietly re-shorten a
    // sequence or re-truncate a demand.

    #[test]
    fn the_coordinator_probe_scenarios_are_all_corrected() {
        // The three assertions of raw/T2-coordinator-R1-reproduction/probe.rs,
        // kept together so the recorded reproduction can be re-checked.

        assert_eq!(
            sample_frames(target(), &[0.037, 0.537, 1.037], SAMPLE_FPS).expect("sampled"),
            vec![0, 1, 2],
            "probe: sample [0.037, 0.537, 1.037]"
        );

        let twenty: Vec<PlanItem> = (0..20).map(|_| image(1024, 1)).collect();
        assert!(
            validate(&twenty)
                .expect_err("twenty images")
                .to_string()
                .contains("demand 20"),
            "probe: 20 images"
        );

        let sequences = [sequence(1, 1, 40), sequence(1, 1, 40), sequence(1, 1, 40)];
        assert!(
            validate(&sequences)
                .expect_err("120 frames")
                .to_string()
                .contains("demand 120"),
            "probe: 120 frames"
        );
    }

    #[test]
    fn a_sequence_selecting_well_past_the_cap_names_every_frame_it_selected() {
        // Storage stops at the cap, but counting does not: a refusal names the
        // real total rather than the first number past the cap. Two hundred
        // already-2fps frames select two hundred distinct indices.
        let timestamps: Vec<f64> = (0..200).map(|i| i as f64 * 0.5).collect();
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS),
            Err(refuse(
                "sampled frames per request",
                MAX_SAMPLED_FRAMES,
                200
            )),
            "counting must not stop at 65 to save storage"
        );
    }

    #[test]
    fn a_refusal_after_the_cap_still_names_a_count_above_the_cap() {
        // The same property one unit past the admitted bound, where the count
        // and the cap are adjacent rather than far apart.
        let timestamps: Vec<f64> = (0..=70).map(|i| i as f64 * 0.5).collect();
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS),
            Err(refuse("sampled frames per request", MAX_SAMPLED_FRAMES, 71))
        );
    }

    #[test]
    fn repeated_timestamps_after_the_cap_are_not_double_counted() {
        // Counting distinct indices rather than moments is what keeps a sparse
        // input admitted, and it has to keep working once storage stops.
        let mut timestamps = vec![0.0; 100];
        timestamps.extend((1..100).map(|i| i as f64 * 0.5));
        assert_eq!(
            sample_frames(target(), &timestamps, SAMPLE_FPS),
            Err(refuse(
                "sampled frames per request",
                MAX_SAMPLED_FRAMES,
                100
            )),
            "a hundred identical leading frames are one index, not a hundred"
        );
    }

    #[test]
    fn the_tolerance_is_named_and_small_against_a_real_shortfall() {
        // The bound is a documented constant, and a real shortfall is four
        // orders of magnitude wider than it.
        const { assert!(FRAME_MOMENT_TOLERANCE > 0.0) };
        let true_shortfall = (1.0 - 0.98) * SAMPLE_FPS;
        assert!(
            true_shortfall > FRAME_MOMENT_TOLERANCE * 1000.0,
            "the tolerance must not approach a genuine shortfall"
        );
    }

    /// The four ways a decoder commonly derives presentation timestamps.
    ///
    /// Each yields an already-2fps sequence, so every supplied frame must
    /// survive. The odd offsets are the interesting ones: multiplying a frame
    /// index by a time base does not land on an exact binary fraction.
    fn pts_sequences(count: usize, start: u32) -> Vec<Vec<f64>> {
        vec![
            // (37 + 500*i) * 0.001
            (0..count)
                .map(|i| f64::from(start + 37 + 500 * i as u32) * 0.001)
                .collect(),
            // (40 + 500*i) * 0.001
            (0..count)
                .map(|i| f64::from(start + 40 + 500 * i as u32) * 0.001)
                .collect(),
            // an exact tenth of a second apart, offset by a third
            (0..count)
                .map(|i| f64::from(start) * 0.1 + 0.3 + i as f64 * 0.5)
                .collect(),
            // integral milliseconds divided by 1000
            (0..count)
                .map(|i| f64::from(start + 1000 * i as u32) / 1000.0)
                .collect(),
        ]
    }

    #[test]
    fn every_pts_derived_already_two_fps_sequence_keeps_all_its_frames() {
        // The review measured 185 dropped frames across four timestamp
        // generators, six lengths and 109 starting offsets. This sweeps the
        // same shape against the real sampler rather than a transcription.
        let mut checked = 0usize;
        for count in [3usize, 5, 7, 9, 33, 63] {
            for start in 0..12u32 {
                for timestamps in pts_sequences(count, start) {
                    let sampled =
                        sample_frames(target(), &timestamps, SAMPLE_FPS).expect("sampled");
                    assert_eq!(
                        sampled,
                        (0..count as u32).collect::<Vec<u32>>(),
                        "{count} frames from start {start} lost one: {timestamps:?} -> {sampled:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 6 * 12 * 4, "every generated sequence was checked");
    }

    #[test]
    fn request_limits_defaults_and_context_alignment() {
        assert_eq!(
            RequestLimits::default(),
            RequestLimits {
                max_images: MAX_IMAGES,
                max_merged_tokens: MAX_MERGED_TOKENS,
            }
        );

        // Default image count keeps 8192 capped by context.
        assert_eq!(
            RequestLimits::for_context(16, 65_536, 1024),
            RequestLimits::new(16, 8192)
        );
        assert_eq!(
            RequestLimits::for_context(16, 4096, 1024),
            RequestLimits::new(16, 4096)
        );
        assert_eq!(
            RequestLimits::for_context(8, 65_536, 1024),
            RequestLimits::new(8, 8192)
        );

        // Raising max_images above 16 scales with max_tokens_per_image bounded by context.
        assert_eq!(
            RequestLimits::for_context(32, 65_536, 1024),
            RequestLimits::new(32, 32_768)
        );
        assert_eq!(
            RequestLimits::for_context(32, 16_384, 1024),
            RequestLimits::new(32, 16_384)
        );
        assert_eq!(
            RequestLimits::for_context(u64::MAX, 65_536, 1024),
            RequestLimits::new(u64::MAX, 65_536)
        );

        // Geometry-derived helper yields 1024 tokens/image for 16x2x2 (factor 32).
        assert_eq!(
            RequestLimits::for_geometry(32, 65_536, target()),
            RequestLimits::new(32, 32_768)
        );
        assert_eq!(
            RequestLimits::for_geometry(16, 65_536, target()),
            RequestLimits::new(16, 8192)
        );
    }

    #[test]
    fn validate_with_limits_enforces_configured_bounds_and_names_them() {
        let limits = RequestLimits::for_context(32, 65_536, 1024);
        let thirty_two: Vec<PlanItem> = (0..32).map(|_| image(MAX_PLANNED_AREA, 1024)).collect();
        assert_eq!(
            validate_with_limits(&thirty_two, limits).expect("32 full-cap images admitted"),
            32_768
        );

        let thirty_three: Vec<PlanItem> = (0..33).map(|_| image(1024, 64)).collect();
        let img_err =
            validate_with_limits(&thirty_three, limits).expect_err("33 images refused at limit 32");
        assert_eq!(img_err, refuse("images per request", 32, 33));
        assert!(img_err
            .to_string()
            .contains("limit 32 exceeded by demand 33"));

        let tight_ctx = RequestLimits::for_context(32, 16_384, 1024);
        let tok_err = validate_with_limits(&thirty_two, tight_ctx)
            .expect_err("32768 tokens refused at 16384 context");
        assert_eq!(
            tok_err,
            refuse("merged visual tokens per request", 16_384, 32_768)
        );
        assert!(tok_err
            .to_string()
            .contains("limit 16384 exceeded by demand 32768"));

        // Per-image area cap remains intact regardless of elevated RequestLimits.
        let area_err = validate_with_limits(&[image(MAX_PLANNED_AREA + 1, 1)], limits)
            .expect_err("per-image area cap still enforced");
        assert_eq!(
            area_err,
            refuse(
                "planned spatial area",
                MAX_PLANNED_AREA,
                MAX_PLANNED_AREA + 1
            )
        );
    }
}
