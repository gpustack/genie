//! The two resizers, their bounds, their guards and tie-to-even rounding.
//!
//! They are separate functions, not one rule with a flag: the image and frame
//! paths disagree on bounds, on guards, on the area test and on what `beta` is
//! computed from, and a flag would hide exactly what changes the grid.

use crate::config::VisionProcessorConfig;
use crate::geometry::{PatchGeometry, TemporalPadding};
use crate::limits::LimitError;

/// Image `min_pixels`, from the checkpoint's `shortest_edge`.
pub const MIN_IMAGE_PIXELS: u64 = 65_536;

/// Image `max_pixels`, from the checkpoint's `longest_edge`.
pub const MAX_IMAGE_PIXELS: u64 = 16_777_216;

/// Frame `min_pixels`, from the video checkpoint's `shortest_edge`.
pub const MIN_FRAME_PIXELS: u64 = 4_096;

/// Frame `max_pixels`, from the video checkpoint's `longest_edge`.
pub const MAX_FRAME_PIXELS: u64 = 25_165_824;

/// Both paths refuse an absolute aspect ratio above this.
pub const ASPECT_LIMIT: u64 = 200;

/// A planned, `factor`-aligned resize target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizedSize {
    pub height: u32,
    pub width: u32,
}

/// How a scaled length is snapped onto the `factor` grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Snap {
    /// Python's `round`: exact halves go to the even neighbour.
    TiesEven,
    /// `math.floor`, as the reference downscale branch uses.
    Floor,
    /// `math.ceil`, as the reference upscale branch uses.
    Ceil,
}

/// Rounds with Python's tie-to-even semantics.
///
/// `f64::round` rounds halves away from zero, which diverges on an exact half
/// and would move the grid, the merged count and every position after it.
pub fn round_ties_even(value: f64) -> i64 {
    let floor = value.floor();
    let fraction = value - floor;
    let lower = floor as i64;
    if fraction > 0.5 {
        return lower + 1;
    }
    if fraction < 0.5 {
        return lower;
    }
    // An exact half goes to the even neighbour. `f64::round` sends it away from
    // zero instead, which would move the grid, the merged count and everything
    // positioned after it.
    if lower % 2 == 0 {
        lower
    } else {
        lower + 1
    }
}

fn snap_to_factor(
    factor: u32,
    value: f64,
    snap: Snap,
    quantity: &'static str,
) -> Result<u32, LimitError> {
    let step = f64::from(factor);
    let steps = match snap {
        Snap::TiesEven => round_ties_even(value / step),
        Snap::Floor => (value / step).floor() as i64,
        Snap::Ceil => (value / step).ceil() as i64,
    };
    let scaled = steps
        .checked_mul(i64::from(factor))
        .ok_or(LimitError::ArithmeticOverflow { quantity })?;
    u32::try_from(scaled).map_err(|_| LimitError::ArithmeticOverflow { quantity })
}

fn area_of(height: u32, width: u32, quantity: &'static str) -> Result<u64, LimitError> {
    u64::from(height)
        .checked_mul(u64::from(width))
        .ok_or(LimitError::ArithmeticOverflow { quantity })
}

fn check_extent(width: u32, height: u32) -> Result<(), LimitError> {
    if width == 0 || height == 0 {
        return Err(LimitError::ZeroDimension);
    }
    Ok(())
}

/// The shared absolute-aspect guard, checked in integers so no ratio is formed
/// before the zero extent has been refused.
fn check_aspect_with_limit(width: u32, height: u32, aspect_limit: u64) -> Result<(), LimitError> {
    let longest = u64::from(width.max(height));
    let shortest = u64::from(width.min(height));
    let limit = shortest
        .checked_mul(aspect_limit)
        .ok_or(LimitError::ArithmeticOverflow {
            quantity: "aspect ratio guard",
        })?;
    if longest > limit {
        return Err(LimitError::AspectRatio {
            limit: aspect_limit,
            longest,
            shortest,
        });
    }
    Ok(())
}

/// The image resize parameterized by [`VisionProcessorConfig`].
pub fn image_size_with_config(
    config: &VisionProcessorConfig,
    width: u32,
    height: u32,
) -> Result<ResizedSize, LimitError> {
    config.validate()?;
    let geometry = config.patch_geometry()?;
    if let Some(max_image_size) = config.max_image_size {
        return image_size_longest_edge(
            geometry,
            width,
            height,
            max_image_size,
            config.max_aspect_ratio,
        );
    }
    image_size_with_bounds(
        geometry,
        width,
        height,
        config.min_image_pixels,
        config.max_image_pixels,
        config.max_aspect_ratio,
    )
}

/// Downscale-only longest-edge image resize matching `PixtralImageProcessor`:
/// downscales with `floor(dim / ratio)` only when `max(width, height) > max_image_size`,
/// then snaps both axes upward (`ceil`) to whole multiples of `patch_size * merge_size`
/// clamped back to the factor-aligned `max_image_size` cap so near-cap inputs
/// never exceed `max_image_size`, `max_image_pixels`, or `max_image_tokens`.
fn image_size_longest_edge(
    geometry: PatchGeometry,
    width: u32,
    height: u32,
    max_image_size: u32,
    aspect_limit: u64,
) -> Result<ResizedSize, LimitError> {
    let factor = geometry.factor();
    check_extent(width, height)?;
    check_aspect_with_limit(width, height, aspect_limit)?;

    let max_edge = f64::from(max_image_size);
    let ratio = (f64::from(height) / max_edge).max(f64::from(width) / max_edge);
    let (scaled_height, scaled_width) = if ratio > 1.0 {
        let h = (f64::from(height) / ratio).floor() as u32;
        let w = (f64::from(width) / ratio).floor() as u32;
        (h.max(1), w.max(1))
    } else {
        (height, width)
    };

    let aligned_cap = (max_image_size / factor) * factor;
    if aligned_cap < factor {
        return Err(LimitError::InvalidConfig {
            field: "max_image_size",
            reason: "must be at least patch_size * merge_size",
        });
    }
    let snap = |dim: u32, quantity: &'static str| -> Result<u32, LimitError> {
        let snapped = dim
            .div_ceil(factor)
            .checked_mul(factor)
            .ok_or(LimitError::ArithmeticOverflow { quantity })?;
        Ok(snapped.min(aligned_cap))
    };
    let h_bar = snap(scaled_height, "planned image height")?;
    let w_bar = snap(scaled_width, "planned image width")?;

    Ok(ResizedSize {
        height: h_bar,
        width: w_bar,
    })
}

fn image_size_with_bounds(
    geometry: PatchGeometry,
    width: u32,
    height: u32,
    min_image_pixels: u64,
    max_image_pixels: u64,
    aspect_limit: u64,
) -> Result<ResizedSize, LimitError> {
    let factor = geometry.factor();
    check_extent(width, height)?;
    check_aspect_with_limit(width, height, aspect_limit)?;

    let mut h_bar = snap_to_factor(
        factor,
        f64::from(height),
        Snap::TiesEven,
        "planned image height",
    )?;
    let mut w_bar = snap_to_factor(
        factor,
        f64::from(width),
        Snap::TiesEven,
        "planned image width",
    )?;
    let pixels = f64::from(height) * f64::from(width);
    let area = area_of(h_bar, w_bar, "planned image area")?;

    if area > max_image_pixels {
        let beta = (pixels / max_image_pixels as f64).sqrt();
        h_bar = snap_to_factor(
            factor,
            f64::from(height) / beta,
            Snap::Floor,
            "planned image height",
        )?
        .max(factor);
        w_bar = snap_to_factor(
            factor,
            f64::from(width) / beta,
            Snap::Floor,
            "planned image width",
        )?
        .max(factor);
    } else if area < min_image_pixels {
        let beta = (min_image_pixels as f64 / pixels).sqrt();
        h_bar = snap_to_factor(
            factor,
            f64::from(height) * beta,
            Snap::Ceil,
            "planned image height",
        )?;
        w_bar = snap_to_factor(
            factor,
            f64::from(width) * beta,
            Snap::Ceil,
            "planned image width",
        )?;
    }
    Ok(ResizedSize {
        height: h_bar,
        width: w_bar,
    })
}

/// The image resize.
///
/// Bounds 65536 and 16777216. The area test has no temporal factor, `beta`
/// comes from the raw extent, and the downscale branch keeps a `factor` floor.
pub fn image_size(
    geometry: PatchGeometry,
    width: u32,
    height: u32,
) -> Result<ResizedSize, LimitError> {
    image_size_with_bounds(
        geometry,
        width,
        height,
        MIN_IMAGE_PIXELS,
        MAX_IMAGE_PIXELS,
        ASPECT_LIMIT,
    )
}

/// The frame-sequence resize parameterized by [`VisionProcessorConfig`].
///
/// When `config.frame_tokens` is `None`, applies the Qwen aggregate-frame pixel
/// resizer. When `config.frame_tokens` is `Some(frame_tokens)`, snaps to
/// `config.video_factor()` (`patch_size * merge_size * isqrt(video_compression_ratio)`)
/// and bounds each frame's spatial area to at most `frame_tokens` compressed
/// visual tokens.
pub fn frame_size_with_config(
    config: &VisionProcessorConfig,
    raw_frames: u32,
    width: u32,
    height: u32,
) -> Result<ResizedSize, LimitError> {
    config.validate()?;
    let geometry = config.patch_geometry()?;
    let Some(frame_tokens) = config.frame_tokens else {
        return frame_size_with_bounds(
            geometry,
            raw_frames,
            width,
            height,
            config.min_frame_pixels,
            config.max_frame_pixels,
            config.max_aspect_ratio,
        );
    };

    let factor = config.video_factor()?;
    check_extent(width, height)?;
    for extent in [height, width] {
        if extent < factor {
            return Err(LimitError::BelowFactor {
                limit: u64::from(factor),
                demand: u64::from(extent),
            });
        }
    }
    check_aspect_with_limit(width, height, config.max_aspect_ratio)?;

    let factor_area =
        u64::from(factor)
            .checked_mul(u64::from(factor))
            .ok_or(LimitError::ArithmeticOverflow {
                quantity: "video factor area",
            })?;
    let token_pixel_cap =
        frame_tokens
            .checked_mul(factor_area)
            .ok_or(LimitError::ArithmeticOverflow {
                quantity: "frame token pixel cap",
            })?;
    let max_per_frame_pixels = token_pixel_cap.min(config.max_frame_pixels);

    let mut h_bar = snap_to_factor(
        factor,
        f64::from(height),
        Snap::TiesEven,
        "planned frame height",
    )?;
    let mut w_bar = snap_to_factor(
        factor,
        f64::from(width),
        Snap::TiesEven,
        "planned frame width",
    )?;
    let pixels = f64::from(height) * f64::from(width);
    let area = area_of(h_bar, w_bar, "planned frame area")?;

    if area > max_per_frame_pixels {
        let beta = (pixels / max_per_frame_pixels as f64).sqrt();
        h_bar = snap_to_factor(
            factor,
            f64::from(height) / beta,
            Snap::Floor,
            "planned frame height",
        )?
        .max(factor);
        w_bar = snap_to_factor(
            factor,
            f64::from(width) / beta,
            Snap::Floor,
            "planned frame width",
        )?
        .max(factor);

        // If one axis hit the `factor` floor on an extreme aspect ratio, clamp
        // the longer axis (and the shorter axis if needed) so the per-frame
        // compressed token cap always holds.
        (h_bar, w_bar) = clamp_frame_tokens(h_bar, w_bar, frame_tokens, factor)?;
    } else if area < config.min_frame_pixels {
        let beta = (config.min_frame_pixels as f64 / pixels).sqrt();
        h_bar = snap_to_factor(
            factor,
            f64::from(height) * beta,
            Snap::Ceil,
            "planned frame height",
        )?;
        w_bar = snap_to_factor(
            factor,
            f64::from(width) * beta,
            Snap::Ceil,
            "planned frame width",
        )?;
        // `Snap::Ceil` can round both axes up past `max_per_frame_pixels` when
        // `min_frame_pixels` is close to `max_per_frame_pixels`; re-clamp so the
        // per-frame compressed token ceiling holds across both branches.
        let upscaled_area = area_of(h_bar, w_bar, "planned frame area")?;
        if upscaled_area > max_per_frame_pixels {
            (h_bar, w_bar) = clamp_frame_tokens(h_bar, w_bar, frame_tokens, factor)?;
        }
    }

    Ok(ResizedSize {
        height: h_bar,
        width: w_bar,
    })
}

/// Clamps `(h_bar, w_bar)` down to multiples of `factor` whose compressed
/// factor-grid token product stays within `frame_tokens`.
fn clamp_frame_tokens(
    h_bar: u32,
    w_bar: u32,
    frame_tokens: u64,
    factor: u32,
) -> Result<(u32, u32), LimitError> {
    let mut h_tokens = u64::from(h_bar / factor).max(1);
    let mut w_tokens = u64::from(w_bar / factor).max(1);
    if h_tokens.saturating_mul(w_tokens) <= frame_tokens {
        return Ok((h_bar, w_bar));
    }
    if w_tokens >= h_tokens {
        h_tokens = h_tokens.min(frame_tokens);
        w_tokens = (frame_tokens / h_tokens).max(1);
    } else {
        w_tokens = w_tokens.min(frame_tokens);
        h_tokens = (frame_tokens / w_tokens).max(1);
    }
    let h_clamped = u32::try_from(h_tokens.checked_mul(u64::from(factor)).ok_or(
        LimitError::ArithmeticOverflow {
            quantity: "planned frame height",
        },
    )?)
    .map_err(|_| LimitError::ArithmeticOverflow {
        quantity: "planned frame height",
    })?;
    let w_clamped = u32::try_from(w_tokens.checked_mul(u64::from(factor)).ok_or(
        LimitError::ArithmeticOverflow {
            quantity: "planned frame width",
        },
    )?)
    .map_err(|_| LimitError::ArithmeticOverflow {
        quantity: "planned frame width",
    })?;
    Ok((h_clamped, w_clamped))
}

/// The frame-sequence resize.
///
/// Bounds 4096 and 25165824. It refuses a dimension below `factor`, its area
/// test multiplies by the **padded** frame count while `beta` comes from the
/// **raw** frame count, and it keeps the reference's `factor` floor on the
/// downscale branch (pinned `processing_qwen3_vl.py:203-205`).
pub fn frame_size(
    geometry: PatchGeometry,
    raw_frames: u32,
    width: u32,
    height: u32,
) -> Result<ResizedSize, LimitError> {
    frame_size_with_bounds(
        geometry,
        raw_frames,
        width,
        height,
        MIN_FRAME_PIXELS,
        MAX_FRAME_PIXELS,
        ASPECT_LIMIT,
    )
}

fn frame_size_with_bounds(
    geometry: PatchGeometry,
    raw_frames: u32,
    width: u32,
    height: u32,
    min_frame_pixels: u64,
    max_frame_pixels: u64,
    aspect_limit: u64,
) -> Result<ResizedSize, LimitError> {
    let factor = geometry.factor();
    check_extent(width, height)?;
    for extent in [height, width] {
        if extent < factor {
            return Err(LimitError::BelowFactor {
                limit: u64::from(factor),
                demand: u64::from(extent),
            });
        }
    }
    check_aspect_with_limit(width, height, aspect_limit)?;

    // The area test uses the PADDED frame count, not the group count
    // ceil(raw / temporal_patch_size). `beta` below uses the raw count instead.
    let t_bar = TemporalPadding::for_frames(geometry, raw_frames)
        .map(|padding| u64::from(padding.padded_frames))
        .ok_or(LimitError::ArithmeticOverflow {
            quantity: "padded frame count",
        })?;

    let mut h_bar = snap_to_factor(
        factor,
        f64::from(height),
        Snap::TiesEven,
        "planned frame height",
    )?;
    let mut w_bar = snap_to_factor(
        factor,
        f64::from(width),
        Snap::TiesEven,
        "planned frame width",
    )?;
    let pixels = f64::from(raw_frames) * f64::from(height) * f64::from(width);
    let area = t_bar
        .checked_mul(u64::from(h_bar))
        .and_then(|area| area.checked_mul(u64::from(w_bar)))
        .ok_or(LimitError::ArithmeticOverflow {
            quantity: "planned frame area",
        })?;

    if area > max_frame_pixels {
        let beta = (pixels / max_frame_pixels as f64).sqrt();
        h_bar = snap_to_factor(
            factor,
            f64::from(height) / beta,
            Snap::Floor,
            "planned frame height",
        )?
        .max(factor);
        w_bar = snap_to_factor(
            factor,
            f64::from(width) / beta,
            Snap::Floor,
            "planned frame width",
        )?
        .max(factor);
    } else if area < min_frame_pixels {
        let beta = (min_frame_pixels as f64 / pixels).sqrt();
        h_bar = snap_to_factor(
            factor,
            f64::from(height) * beta,
            Snap::Ceil,
            "planned frame height",
        )?;
        w_bar = snap_to_factor(
            factor,
            f64::from(width) * beta,
            Snap::Ceil,
            "planned frame width",
        )?;
    }
    Ok(ResizedSize {
        height: h_bar,
        width: w_bar,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The converted target's own `vision_config`, used as a fixture only.
    fn target() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("target geometry")
    }

    /// A different valid checkpoint, so no count can come from a hardcoded shape.
    fn alternate() -> PatchGeometry {
        PatchGeometry::new(8, 4, 4).expect("alternate geometry")
    }

    // ---- tie-to-even, with f64::round as the control ----

    #[test]
    fn tie_to_even_where_f64_round_would_differ() {
        // 2.5 goes to 2 and 3.5 to 4 under Python's round.
        assert_eq!(round_ties_even(2.5), 2);
        assert_eq!(round_ties_even(3.5), 4);
        assert_eq!(round_ties_even(0.5), 0);
        assert_eq!(round_ties_even(-2.5), -2);

        // The control: f64::round sends every one of those the other way.
        assert_ne!(round_ties_even(2.5), 2.5f64.round() as i64);
        assert_ne!(round_ties_even(0.5), 0.5f64.round() as i64);
    }

    #[test]
    fn image_rounds_ties_to_even_on_both_axes() {
        // Both extents land inside the image bounds, so neither branch runs and
        // the rounding is the only thing under test. 1296/32 = 40.5 -> 40 and
        // 80/32 = 2.5 -> 2, giving 1280x64 where f64::round would give
        // 1312x96.
        assert_eq!(
            image_size(target(), 1296, 80).expect("planned"),
            ResizedSize {
                height: 64,
                width: 1280
            }
        );
        assert_eq!(1296.0 / 32.0, 40.5);
        assert_eq!(80.0 / 32.0, 2.5);
        assert_eq!((1296.0f64 / 32.0).round() * 32.0, 1312.0);
        assert_eq!((80.0f64 / 32.0).round() * 32.0, 96.0);
    }

    #[test]
    fn image_rounds_a_single_tie_to_even() {
        assert_eq!(
            image_size(target(), 2048, 80).expect("planned"),
            ResizedSize {
                height: 64,
                width: 2048
            }
        );
    }

    #[test]
    fn frame_path_also_rounds_ties_to_even() {
        // Four frames of 2048x80: t_bar is 4, so 4*64*2048 = 524288, inside
        // the frame bounds, and no branch runs.
        assert_eq!(
            frame_size(target(), 4, 2048, 80).expect("planned"),
            ResizedSize {
                height: 64,
                width: 2048
            }
        );
    }

    // ---- image branches ----

    #[test]
    fn image_rescales_above_its_max_pixels() {
        // 8192^2 is 4x max_pixels, so beta is exactly 2 and the halving lands.
        assert_eq!(
            image_size(target(), 8192, 8192).expect("planned"),
            ResizedSize {
                height: 4096,
                width: 4096
            }
        );
    }

    #[test]
    fn image_rescales_below_its_min_pixels() {
        // 64^2 = 4096 is below 65536, so beta is exactly 4.
        assert_eq!(
            image_size(target(), 64, 64).expect("planned"),
            ResizedSize {
                height: 256,
                width: 256
            }
        );
    }

    #[test]
    fn image_inside_its_bounds_is_untouched() {
        assert_eq!(
            image_size(target(), 1024, 1024).expect("planned"),
            ResizedSize {
                height: 1024,
                width: 1024
            }
        );
    }

    #[test]
    fn image_below_factor_is_not_refused_because_the_upscale_branch_recovers_it() {
        // 16/32 = 0.5 is a tie that rounds down to 0, and the upscale branch
        // then brings it back. Only the frame path refuses a sub-factor extent.
        assert_eq!(
            image_size(target(), 16, 16).expect("planned"),
            ResizedSize {
                height: 256,
                width: 256
            }
        );
    }

    #[test]
    fn image_never_lowers_the_processor_bounds_to_the_area_cap() {
        // The engine must not fit the processor's output to its own area cap;
        // 8192^2 still resizes on the processor's 16777216 bound.
        let size = image_size(target(), 8192, 8192).expect("planned");
        assert_eq!(size.height * size.width, 16_777_216);
        assert!(u64::from(size.height) * u64::from(size.width) > 1_048_576);
    }

    // ---- frame branches ----

    #[test]
    fn frame_refuses_a_dimension_below_factor() {
        assert_eq!(
            frame_size(target(), 4, 32, 16),
            Err(LimitError::BelowFactor {
                limit: 32,
                demand: 16
            })
        );
        assert_eq!(
            frame_size(target(), 4, 16, 32),
            Err(LimitError::BelowFactor {
                limit: 32,
                demand: 16
            })
        );
    }

    #[test]
    fn frame_rescales_below_its_min_pixels() {
        // 32x32 with one frame pads to 2 frames, so 2048 < 4096 and beta is 2.
        assert_eq!(
            frame_size(target(), 1, 32, 32).expect("planned"),
            ResizedSize {
                height: 64,
                width: 64
            }
        );
    }

    #[test]
    fn one_frame_of_32x47_separates_the_raw_frame_count_from_the_padded_one() {
        // The 32x32 case above cannot do this, and saying so is the point of
        // adding an odd extent. At 32x32 the upscale `beta` is exactly 2 under
        // the raw count and exactly sqrt(2) under the padded one, yet both ceil
        // to two `factor` steps, so 64x64 is reached either way and the result
        // says nothing about which count fed `beta`.
        //
        // 32x47 separates them. The snapped extent is still 32x32, so the area
        // test sees 2048 under either count and is below `MIN_FRAME_PIXELS`
        // either way; but `beta`'s numerator is `raw_frames * height * width`,
        // and the odd extent is what moves it.
        let size = frame_size(target(), 1, 32, 47).expect("planned");
        // 64 wide by 96 tall.
        assert_eq!(
            size,
            ResizedSize {
                height: 96,
                width: 64
            }
        );

        // One frame pads to two, and the area test is below the bound on both
        // counts, so neither can explain the difference above.
        assert_eq!(
            TemporalPadding::for_frames(target(), 1)
                .expect("pads")
                .padded_frames,
            2
        );
        const { assert!(2 * 32 * 32 < MIN_FRAME_PIXELS) };
        // The paired `1 * 32 * 32` form is omitted to avoid
        // `clippy::identity_op`; the one-frame vs two-frame meaning
        // is carried by the comment above.
        const { assert!(32 * 32 < MIN_FRAME_PIXELS) };

        // Only the raw count reaches 96. Under the padded count `beta` is
        // sqrt(4096 / 3008) and both axes ceil to a single step. The upscale
        // branch divides the bound by `pixels`, so that is the way round here.
        let raw = (MIN_FRAME_PIXELS as f64 / (f64::from(1) * 47.0 * 32.0)).sqrt();
        let padded = (MIN_FRAME_PIXELS as f64 / (f64::from(2) * 47.0 * 32.0)).sqrt();
        assert_eq!((47.0 * raw / 32.0).ceil() as u64 * 32, 96);
        assert_eq!((32.0 * raw / 32.0).ceil() as u64 * 32, 64);
        assert_eq!((47.0 * padded / 32.0).ceil() as u64 * 32, 64);
        assert_eq!((32.0 * padded / 32.0).ceil() as u64 * 32, 64);

        // The control this replaces: at 32x32 the two counts agree, so that
        // case cannot pin the raw count.
        let square_raw = (MIN_FRAME_PIXELS as f64 / (f64::from(1) * 32.0 * 32.0)).sqrt();
        let square_padded = (MIN_FRAME_PIXELS as f64 / (f64::from(2) * 32.0 * 32.0)).sqrt();
        assert_eq!(
            (32.0 * square_raw / 32.0).ceil() as u64 * 32,
            (32.0 * square_padded / 32.0).ceil() as u64 * 32,
            "32x32 lands on the same extent under either count"
        );
    }

    #[test]
    fn frame_area_test_uses_padded_t_and_beta_uses_raw_frames() {
        // Three frames of 4000x4000. t_bar is 4, so the area test sees
        // 4*4000*4000 = 64000000 > 25165824 and the downscale branch runs.
        let size = frame_size(target(), 3, 4000, 4000).expect("planned");
        assert_eq!(size.height, 2880);
        assert_eq!(size.width, 2880);

        // Control A: had the area test used t_bar == 1, no branch would run and
        // the extent would stay 4000.
        const { assert!(16_000_000 < MAX_FRAME_PIXELS) };
        const { assert!(64_000_000 > MAX_FRAME_PIXELS) };

        // Control B: had beta used the padded count of 4 instead of the raw 3,
        // the branch would have landed on 2496.
        let raw = (f64::from(3) * 4000.0 * 4000.0 / MAX_FRAME_PIXELS as f64).sqrt();
        let padded = (f64::from(4) * 4000.0 * 4000.0 / MAX_FRAME_PIXELS as f64).sqrt();
        assert_eq!((4000.0 / raw / 32.0).floor() as u64 * 32, 2880);
        assert_eq!((4000.0 / padded / 32.0).floor() as u64 * 32, 2496);
    }

    #[test]
    fn frame_area_test_uses_the_padded_count_not_the_group_count() {
        // The padded count is ceil(123/2)*2 = 124, not the 62 groups, and only
        // 124 crosses max_pixels at 32x6400. So an implementation that divided
        // by the temporal patch size without re-multiplying would never enter
        // the branch and would leave the extent alone.
        let padded = u64::from(
            TemporalPadding::for_frames(target(), 123)
                .expect("pads")
                .padded_frames,
        );
        assert_eq!(padded, 124);
        assert_eq!(padded * 32 * 6400, 25_395_200);
        assert!(padded * 32 * 6400 > MAX_FRAME_PIXELS);
        assert!((padded / 2) * 32 * 6400 < MAX_FRAME_PIXELS);

        assert_eq!(
            frame_size(target(), 123, 6400, 32).expect("planned"),
            ResizedSize {
                height: 32,
                width: 6368
            }
        );
    }

    #[test]
    fn the_two_resizers_disagree_on_a_64_frame_sequence() {
        // 64 frames of 1024x1024: the frame area test sees 64*1024*1024 and
        // downscales, while the image path never leaves 1024x1024.
        assert_eq!(
            frame_size(target(), 64, 1024, 1024).expect("planned"),
            ResizedSize {
                height: 608,
                width: 608
            }
        );
        assert_eq!(
            image_size(target(), 1024, 1024).expect("planned"),
            ResizedSize {
                height: 1024,
                width: 1024
            }
        );
    }

    #[test]
    fn frames_64_of_512_are_left_alone_under_frame_bounds() {
        // 64*512*512 = 16777216 is below the frame max of 25165824, so the
        // maximal sequence keeps its extent and saturates the token cap alone.
        assert_eq!(
            frame_size(target(), 64, 512, 512).expect("planned"),
            ResizedSize {
                height: 512,
                width: 512
            }
        );
    }

    #[test]
    fn frame_downscale_keeps_the_reference_factor_floor_outside_the_admitted_domain() {
        // The admission cap is 64 sampled frames, so 123 frames is NOT an
        // admitted input. This case exists only to show the pinned reference's
        // max(factor, floor(...)*factor) at processing_qwen3_vl.py:204-205 is
        // actually carried by this implementation.
        let size = frame_size(target(), 123, 6400, 32).expect("planned");
        assert_eq!(
            size,
            ResizedSize {
                height: 32,
                width: 6368
            }
        );

        // Without the floor the short axis computes to 0, which is why the
        // reference has one and why parity was chosen over the spec's prose.
        let beta = (f64::from(123) * 32.0 * 6400.0 / MAX_FRAME_PIXELS as f64).sqrt();
        let unfloored = (32.0 / beta / 32.0).floor() as u64 * 32;
        assert_eq!(unfloored, 0);
        assert_eq!(u64::from(size.height), u64::from(target().factor()));
    }

    // ---- shared guards ----

    #[test]
    fn both_paths_refuse_an_absolute_aspect_ratio_above_200() {
        let expected = LimitError::AspectRatio {
            limit: 200,
            longest: 6401,
            shortest: 32,
        };
        assert_eq!(image_size(target(), 6401, 32), Err(expected));
        assert_eq!(frame_size(target(), 4, 6401, 32), Err(expected));
        let message = expected.to_string();
        assert!(message.contains("200"));
        assert!(message.contains("6401"));
    }

    #[test]
    fn both_paths_accept_an_absolute_aspect_ratio_of_exactly_200() {
        // The guard is strictly above 200, so the boundary is admitted.
        assert_eq!(
            image_size(target(), 6400, 32).expect("planned"),
            ResizedSize {
                height: 32,
                width: 6400
            }
        );
        assert_eq!(
            frame_size(target(), 4, 6400, 32).expect("planned"),
            ResizedSize {
                height: 32,
                width: 6400
            }
        );
    }

    #[test]
    fn zero_extent_is_refused_before_any_ratio_is_formed() {
        assert_eq!(image_size(target(), 0, 100), Err(LimitError::ZeroDimension));
        assert_eq!(image_size(target(), 100, 0), Err(LimitError::ZeroDimension));
        assert_eq!(
            frame_size(target(), 2, 0, 100),
            Err(LimitError::ZeroDimension)
        );
    }

    #[test]
    fn absurd_extents_are_refused_rather_than_overflowing() {
        assert_eq!(
            image_size(target(), u32::MAX, u32::MAX),
            Err(LimitError::ArithmeticOverflow {
                quantity: "planned image height"
            })
        );
        assert!(frame_size(target(), 2, u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn the_upscale_branch_is_bounded_by_the_guard_it_already_applied() {
        // A 1x1 source rounds to zero and is then recovered by the upscale
        // branch: beta is exactly 256, so the plan is 256x256. The aspect guard
        // keeps this branch inside a u32 extent, which is why the only reachable
        // overflow is on the round path above.
        assert_eq!(
            image_size(target(), 1, 1).expect("planned"),
            ResizedSize {
                height: 256,
                width: 256
            }
        );
    }

    #[test]
    fn the_factor_and_temporal_padding_come_from_the_supplied_geometry() {
        // 32 and 64 divide by nothing in particular: 80 snaps to the nearest
        // multiple of each geometry's own factor.
        assert_eq!(alternate().factor(), 32);
        // A geometry whose factor is not 32, so no count can be a hardcoded 32.
        let wide = PatchGeometry::new(14, 2, 4).expect("geometry");
        assert_eq!(wide.factor(), 56);

        // 364/56 = 6.5 is an exact tie, and ties-to-even sends it down to 6, so
        // the plan is 336x336. f64::round would have sent it to 7 and 392, and
        // the target's factor of 32 lands on 352 instead.
        assert_eq!(364.0f64 / 56.0, 6.5);
        assert_eq!((364.0f64 / 56.0).round(), 7.0);
        assert_eq!(
            image_size(wide, 364, 364).expect("planned"),
            ResizedSize {
                height: 336,
                width: 336
            }
        );
        assert_eq!(image_size(target(), 364, 364).expect("planned").height, 352);

        // Temporal padding follows temporal_patch_size, so the same frame count
        // pads differently and the frame area test fires on a different value.
        let three = TemporalPadding::for_frames(wide, 3).expect("pads");
        assert_eq!(three.padded_frames, 4);
        let five = TemporalPadding::for_frames(wide, 5).expect("pads");
        assert_eq!(five.padded_frames, 6);
    }

    #[test]
    fn source_pre_decode_caps_are_not_implemented_here() {
        // 40000 exceeds the 32768 source-extent cap, which is decode.rs's and
        // runs before any buffer exists. T2 only computes the resize, so this
        // is admitted by the guards and refused later on planned area.
        assert_eq!(
            image_size(target(), 40_000, 40_000).expect("planned"),
            ResizedSize {
                height: 4096,
                width: 4096
            }
        );
    }

    #[test]
    fn frame_size_with_config_enforces_token_cap_on_extreme_aspect_and_upscale() {
        let mut cfg = crate::config::VisionProcessorConfig::with_per_frame_budget(
            14, 2, 2, 4, 4_096, 4, 2.0, 600,
        );
        cfg.max_aspect_ratio = 200;
        // Extreme aspect ratio downscale must stay within `frame_tokens = 4`
        // for both portrait and landscape orientations.
        let factor = cfg.video_factor().expect("video_factor");
        let down_portrait = frame_size_with_config(&cfg, 1, 200, 20_000).expect("downscale");
        assert!(
            u64::from(down_portrait.height / factor) * u64::from(down_portrait.width / factor) <= 4,
            "portrait downscale exceeded frame_tokens: {down_portrait:?}"
        );
        let down_landscape = frame_size_with_config(&cfg, 1, 20_000, 200).expect("downscale");
        assert!(
            u64::from(down_landscape.height / factor) * u64::from(down_landscape.width / factor)
                <= 4,
            "landscape downscale exceeded frame_tokens: {down_landscape:?}"
        );

        // Upscale where `min_frame_pixels == max_per_frame_pixels` must not overshoot after Ceil.
        let mut tight = crate::config::VisionProcessorConfig::with_per_frame_budget(
            14, 2, 2, 4, 4_096, 4, 2.0, 600,
        );
        let max_per_frame = 4 * u64::from(factor) * u64::from(factor);
        tight.min_frame_pixels = max_per_frame;
        let up = frame_size_with_config(&tight, 1, 70, 90).expect("upscale");
        assert!(
            u64::from(up.height / factor) * u64::from(up.width / factor) <= 4,
            "upscale exceeded frame_tokens after Ceil snap: {up:?}"
        );
    }

    #[test]
    fn pixtral_downscale_only_resize_snaps_small_images_without_upscale_floor() {
        let cfg = crate::config::VisionProcessorConfig::pixtral(1_540, 14, 2);

        // Already 28px-aligned small image stays at 56x56 (NOT upscaled to >= 65_536 px).
        assert_eq!(
            image_size_with_config(&cfg, 56, 56).expect("56x56"),
            ResizedSize {
                height: 56,
                width: 56
            }
        );

        // Unaligned 100x80 snaps up via ceil to 28px multiples: 112x84.
        assert_eq!(
            image_size_with_config(&cfg, 100, 80).expect("100x80"),
            ResizedSize {
                height: 84,
                width: 112
            }
        );

        // Tiny 10x10 snaps to a single 28x28 merge cell.
        assert_eq!(
            image_size_with_config(&cfg, 10, 10).expect("10x10"),
            ResizedSize {
                height: 28,
                width: 28
            }
        );
    }

    #[test]
    fn pixtral_downscale_only_resize_caps_longest_edge_and_snaps_to_28() {
        let cfg = crate::config::VisionProcessorConfig::pixtral(1_540, 14, 2);

        // Landscape 3000x1500 -> ratio = 3000/1540 -> floor=(1540, 770) -> snap=(1540, 784).
        let landscape = image_size_with_config(&cfg, 3_000, 1_500).expect("3000x1500");
        assert_eq!(
            landscape,
            ResizedSize {
                height: 784,
                width: 1_540
            }
        );
        assert_eq!(landscape.width % 28, 0);
        assert_eq!(landscape.height % 28, 0);
        assert!(landscape.width.max(landscape.height) <= 1_540);

        // Portrait 1000x2500 -> ratio = 2500/1540 -> floor=(616, 1540) -> snap=(616, 1540).
        let portrait = image_size_with_config(&cfg, 1_000, 2_500).expect("1000x2500");
        assert_eq!(
            portrait,
            ResizedSize {
                height: 1_540,
                width: 616
            }
        );
        assert_eq!(portrait.width % 28, 0);
        assert_eq!(portrait.height % 28, 0);
        assert!(portrait.width.max(portrait.height) <= 1_540);

        // Boundary 1540x1540 stays 1540x1540; 1541x1541 downscales to 1540x1540.
        assert_eq!(
            image_size_with_config(&cfg, 1_540, 1_540).expect("1540x1540"),
            ResizedSize {
                height: 1_540,
                width: 1_540
            }
        );
        assert_eq!(
            image_size_with_config(&cfg, 1_541, 1_541).expect("1541x1541"),
            ResizedSize {
                height: 1_540,
                width: 1_540
            }
        );

        // Near-cap unaligned inputs (e.g. 1530x1530, 1541x1540) clamp to the
        // factor-aligned cap (1540) so ceil-snapping never exceeds max_image_size,
        // max_image_pixels, or max_image_tokens.
        for (w, h) in [(1_530, 1_530), (1_541, 1_540), (1_539, 1_539)] {
            let resized = image_size_with_config(&cfg, w, h).expect("near-cap resize");
            assert!(
                resized.width <= 1_540 && resized.height <= 1_540,
                "near-cap ({w}x{h}) exceeded cap: {resized:?}"
            );
            assert_eq!(resized.width % 28, 0);
            assert_eq!(resized.height % 28, 0);
            let planned_area = u64::from(resized.width) * u64::from(resized.height);
            assert!(planned_area <= cfg.max_image_pixels);
            assert!(
                u64::from(resized.width / 28) * u64::from(resized.height / 28)
                    <= cfg.max_image_tokens
            );
        }

        // Configurable max_image_size (e.g. 784 = 28*28) downscales 3000x1500 to 784x392.
        let half_cfg = crate::config::VisionProcessorConfig::pixtral(784, 14, 2);
        assert_eq!(
            image_size_with_config(&half_cfg, 3_000, 1_500).expect("784 cap"),
            ResizedSize {
                height: 392,
                width: 784
            }
        );

        // Guards still fire on zero, sub-factor max_image_size, and extreme aspect ratios.
        assert_eq!(
            image_size_with_config(&cfg, 0, 100),
            Err(LimitError::ZeroDimension)
        );
        let sub_factor_cfg = crate::config::VisionProcessorConfig::pixtral(20, 14, 2);
        assert_eq!(
            image_size_with_config(&sub_factor_cfg, 19, 19),
            Err(LimitError::InvalidConfig {
                field: "max_image_size",
                reason: "must be at least patch_size * merge_size",
            })
        );
        assert!(matches!(
            image_size_with_config(&cfg, 6_401, 32),
            Err(LimitError::AspectRatio { .. })
        ));
    }
}
