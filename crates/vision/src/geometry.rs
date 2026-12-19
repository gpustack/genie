//! Grid and merged-token arithmetic for the visual tower's input.
//!
//! The patch geometry is **supplied by the caller**, because it comes from the
//! checkpoint's `vision_config` and this crate may not depend on the model
//! crate to read it. Nothing here assumes the converted target's values.
//!
//! Every count is derived from the *planned* geometry, never from the raw source
//! extent, and every product is checked so untrusted input cannot panic.

use crate::limits::LimitError;

/// Patch geometry, read from a checkpoint's `vision_config`.
///
/// Values are checked once here and every downstream module takes this type,
/// so a checkpoint with a different patch size plans its own grid instead of
/// silently reusing another model's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchGeometry {
    patch_size: u32,
    temporal_patch_size: u32,
    spatial_merge_size: u32,
    factor: u32,
    merge_area: u64,
}

impl PatchGeometry {
    /// Rejects a geometry that cannot describe a usable patch grid.
    pub fn new(
        patch_size: u32,
        temporal_patch_size: u32,
        spatial_merge_size: u32,
    ) -> Result<Self, LimitError> {
        for (field, value) in [
            ("patch_size", patch_size),
            ("temporal_patch_size", temporal_patch_size),
            ("spatial_merge_size", spatial_merge_size),
        ] {
            if value == 0 {
                return Err(LimitError::PatchGeometry {
                    field,
                    value: u64::from(value),
                });
            }
        }
        let factor =
            patch_size
                .checked_mul(spatial_merge_size)
                .ok_or(LimitError::ArithmeticOverflow {
                    quantity: "patch_size * spatial_merge_size",
                })?;
        let merge_area = u64::from(spatial_merge_size)
            .checked_mul(u64::from(spatial_merge_size))
            .ok_or(LimitError::ArithmeticOverflow {
                quantity: "spatial_merge_size squared",
            })?;
        Ok(Self {
            patch_size,
            temporal_patch_size,
            spatial_merge_size,
            factor,
            merge_area,
        })
    }

    /// Patch edge in source pixels.
    pub const fn patch_size(&self) -> u32 {
        self.patch_size
    }

    /// Source frames folded into one temporal patch.
    pub const fn temporal_patch_size(&self) -> u32 {
        self.temporal_patch_size
    }

    /// Patches merged into one decoder token, per spatial axis.
    pub const fn spatial_merge_size(&self) -> u32 {
        self.spatial_merge_size
    }

    /// `patch_size * spatial_merge_size`: the granularity both resizers round
    /// to, checked once so it can never overflow at use.
    pub const fn factor(&self) -> u32 {
        self.factor
    }

    /// Tokens a spatial merge folds into one, across both axes.
    pub const fn merge_area(&self) -> u64 {
        self.merge_area
    }
}

/// The patch grid `model.visual.patch_embed` consumes.
///
/// `h` and `w` count patches, not pixels, and `t` counts temporal groups, so a
/// single image has `t == 1` and two source frames share one group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// Temporal groups.
    pub t: u32,
    /// Patch rows.
    pub h: u32,
    /// Patch columns.
    pub w: u32,
}

impl Grid {
    /// Derives the grid from a planned geometry, or `None` when a dimension is
    /// not a whole number of patches and could not be assembled at all.
    pub fn from_resized(
        geometry: PatchGeometry,
        padded_frames: u32,
        height: u32,
        width: u32,
    ) -> Option<Self> {
        if !padded_frames.is_multiple_of(geometry.temporal_patch_size)
            || !height.is_multiple_of(geometry.patch_size)
            || !width.is_multiple_of(geometry.patch_size)
        {
            return None;
        }
        Some(Self {
            t: padded_frames / geometry.temporal_patch_size,
            h: height / geometry.patch_size,
            w: width / geometry.patch_size,
        })
    }

    /// Patches the grid is folded from, before the spatial merge.
    pub fn patches(&self) -> Option<u64> {
        u64::from(self.t)
            .checked_mul(u64::from(self.h))?
            .checked_mul(u64::from(self.w))
    }

    /// Decoder tokens this grid contributes, after the spatial merge.
    pub fn merged_tokens(&self, geometry: PatchGeometry) -> Option<u64> {
        Some(self.patches()? / geometry.merge_area)
    }
}

/// How a source frame count became a temporal patch count.
///
/// A count that is not a whole number of temporal patches pads by **repeating
/// the last frame**; a frame is never dropped to reach one. The repeated index
/// is recorded rather than implied, because patch assembly has to read the same
/// frame twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalPadding {
    /// Frames the caller supplied.
    pub raw_frames: u32,
    /// Frames the temporal patch grid consumes.
    pub padded_frames: u32,
    /// Temporal groups.
    pub groups: u32,
    /// Whether the last source frame is read more than once.
    pub repeats_last: bool,
}

impl TemporalPadding {
    /// One image is a single frame the temporal axis duplicates, so `t` is 1.
    pub fn image(geometry: PatchGeometry) -> Option<Self> {
        Self::for_frames(geometry, 1)
    }

    /// Pads `raw_frames` up to a whole number of temporal patches.
    pub fn for_frames(geometry: PatchGeometry, raw_frames: u32) -> Option<Self> {
        let temporal = u64::from(geometry.temporal_patch_size);
        let raw = u64::from(raw_frames);
        let padded = raw
            .checked_add(temporal - 1)?
            .checked_div(temporal)?
            .checked_mul(temporal)?;
        Some(Self {
            raw_frames,
            padded_frames: u32::try_from(padded).ok()?,
            groups: u32::try_from(padded / temporal).ok()?,
            repeats_last: padded != raw,
        })
    }

    /// Source frame indices in patch order, with the last frame repeated.
    pub fn frame_indices(&self) -> Vec<u32> {
        let last = self.raw_frames.saturating_sub(1);
        (0..self.padded_frames).map(|i| i.min(last)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The converted target's own `vision_config`, used as a fixture only.
    fn target() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("target geometry")
    }

    /// A different valid checkpoint, so no test can pass on a hardcoded shape.
    fn alternate() -> PatchGeometry {
        PatchGeometry::new(8, 4, 4).expect("alternate geometry")
    }

    #[test]
    fn factor_and_merge_area_are_derived_not_assumed() {
        assert_eq!(target().factor(), 32);
        assert_eq!(target().merge_area(), 4);
        assert_eq!(target().patch_size(), 16);
        assert_eq!(target().temporal_patch_size(), 2);
        assert_eq!(target().spatial_merge_size(), 2);

        assert_eq!(alternate().factor(), 32);
        assert_eq!(alternate().merge_area(), 16);
        assert_eq!(alternate().temporal_patch_size(), 4);
    }

    #[test]
    fn a_zero_geometry_member_is_refused_by_name() {
        assert_eq!(
            PatchGeometry::new(0, 2, 2),
            Err(LimitError::PatchGeometry {
                field: "patch_size",
                value: 0
            })
        );
        assert_eq!(
            PatchGeometry::new(16, 0, 2),
            Err(LimitError::PatchGeometry {
                field: "temporal_patch_size",
                value: 0
            })
        );
        assert_eq!(
            PatchGeometry::new(16, 2, 0),
            Err(LimitError::PatchGeometry {
                field: "spatial_merge_size",
                value: 0
            })
        );
    }

    #[test]
    fn an_overflowing_geometry_is_refused_rather_than_wrapping() {
        assert!(matches!(
            PatchGeometry::new(u32::MAX, 2, 2),
            Err(LimitError::ArithmeticOverflow { .. })
        ));
    }

    #[test]
    fn an_alternate_geometry_plans_its_own_grid() {
        // 512x512 under patch 8, temporal 4, merge 4 is a 64x64 patch grid and
        // 32 temporal groups, merged 16 at a time.
        let geometry = alternate();
        let padding = TemporalPadding::for_frames(geometry, 64).expect("pads");
        let grid = Grid::from_resized(geometry, padding.padded_frames, 512, 512).expect("grid");
        assert_eq!(
            grid,
            Grid {
                t: 16,
                h: 64,
                w: 64
            }
        );
        assert_eq!(grid.patches(), Some(65_536));
        assert_eq!(grid.merged_tokens(geometry), Some(4096));

        // The same extents under the target geometry give a different grid, so
        // no count here can have come from a hardcoded shape.
        let target_grid = Grid::from_resized(target(), 64, 512, 512).expect("grid");
        assert_eq!(
            target_grid,
            Grid {
                t: 32,
                h: 32,
                w: 32
            }
        );
        assert_eq!(target_grid.merged_tokens(target()), Some(8192));
    }

    #[test]
    fn image_at_the_per_image_cap_is_1024_merged() {
        // F3: one image at the cap is 1024x1024, a 64x64 grid, 4096 patches and
        // 1024 merged tokens.
        let geometry = target();
        let grid = Grid::from_resized(geometry, 2, 1024, 1024).expect("grid aligns");
        assert_eq!(grid, Grid { t: 1, h: 64, w: 64 });
        assert_eq!(grid.patches(), Some(4096));
        assert_eq!(grid.merged_tokens(geometry), Some(1024));
    }

    #[test]
    fn sixty_four_512_frames_saturate_the_request_token_cap() {
        // F3: 64 frames at 512x512 is grid 32x32x32, 32768 patches, 8192 merged.
        let geometry = target();
        let grid = Grid::from_resized(geometry, 64, 512, 512).expect("grid aligns");
        assert_eq!(
            grid,
            Grid {
                t: 32,
                h: 32,
                w: 32
            }
        );
        assert_eq!(grid.patches(), Some(32768));
        assert_eq!(grid.merged_tokens(geometry), Some(8192));
    }

    #[test]
    fn merged_tokens_are_the_merge_area_fraction_of_patches() {
        let geometry = target();
        let grid = Grid { t: 2, h: 4, w: 4 };
        assert_eq!(grid.patches(), Some(32));
        assert_eq!(grid.merged_tokens(geometry), Some(8));
        assert_eq!(grid.merged_tokens(alternate()), Some(2));
    }

    #[test]
    fn grid_rejects_a_dimension_that_is_not_whole_patches() {
        let geometry = target();
        assert_eq!(Grid::from_resized(geometry, 2, 1023, 1024), None);
        assert_eq!(Grid::from_resized(geometry, 2, 1024, 40), None);
        // A patch edge of 8 is whole for the alternate geometry and not for the
        // target's, so alignment is judged against the supplied geometry.
        assert_eq!(Grid::from_resized(geometry, 4, 8, 1024), None);
        assert!(Grid::from_resized(alternate(), 4, 8, 1024).is_some());
    }

    #[test]
    fn grid_rejects_a_frame_count_that_is_not_whole_temporal_patches() {
        let geometry = target();
        assert_eq!(Grid::from_resized(geometry, 3, 512, 512), None);
        // Two frames is whole for temporal 2 but not for temporal 4.
        assert!(Grid::from_resized(geometry, 2, 512, 512).is_some());
        assert_eq!(Grid::from_resized(alternate(), 2, 512, 512), None);
        assert!(Grid::from_resized(alternate(), 4, 512, 512).is_some());
    }

    #[test]
    fn checked_products_refuse_instead_of_wrapping() {
        let geometry = target();
        let huge = Grid {
            t: u32::MAX,
            h: u32::MAX,
            w: u32::MAX,
        };
        assert_eq!(huge.patches(), None);
        assert_eq!(huge.merged_tokens(geometry), None);
    }

    #[test]
    fn even_frame_count_needs_no_repeat() {
        let padding = TemporalPadding::for_frames(target(), 4).expect("pads");
        assert_eq!(padding.raw_frames, 4);
        assert_eq!(padding.padded_frames, 4);
        assert_eq!(padding.groups, 2);
        assert!(!padding.repeats_last);
        assert_eq!(padding.frame_indices(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn odd_frame_count_repeats_the_last_frame_and_drops_none() {
        let padding = TemporalPadding::for_frames(target(), 3).expect("pads");
        assert_eq!(padding.raw_frames, 3);
        assert_eq!(padding.padded_frames, 4);
        assert_eq!(padding.groups, 2);
        assert!(padding.repeats_last);
        // 0,1,2 then 2 again: padded by repeating, never by dropping.
        assert_eq!(padding.frame_indices(), vec![0, 1, 2, 2]);
    }

    #[test]
    fn a_larger_temporal_patch_pads_further() {
        // Same 5 frames, two different temporal patch sizes.
        let target_padding = TemporalPadding::for_frames(target(), 5).expect("pads");
        assert_eq!(target_padding.padded_frames, 6);
        assert_eq!(target_padding.frame_indices(), vec![0, 1, 2, 3, 4, 4]);

        let alternate_padding = TemporalPadding::for_frames(alternate(), 5).expect("pads");
        assert_eq!(alternate_padding.padded_frames, 8);
        assert_eq!(
            alternate_padding.frame_indices(),
            vec![0, 1, 2, 3, 4, 4, 4, 4]
        );
    }

    #[test]
    fn single_frame_pads_to_one_group_and_duplicates_along_temporal() {
        let padding = TemporalPadding::image(target()).expect("pads");
        assert_eq!(padding.raw_frames, 1);
        assert_eq!(padding.padded_frames, 2);
        assert_eq!(padding.groups, 1);
        assert!(padding.repeats_last);
        assert_eq!(padding.frame_indices(), vec![0, 0]);
    }

    #[test]
    fn padding_is_ceiling_not_nearest() {
        let geometry = target();
        for raw in 1..=9u32 {
            let padding = TemporalPadding::for_frames(geometry, raw).expect("pads");
            assert_eq!(
                padding.padded_frames,
                raw.div_ceil(geometry.temporal_patch_size) * geometry.temporal_patch_size
            );
            assert!(padding.padded_frames >= raw);
            assert_eq!(
                padding.groups * geometry.temporal_patch_size,
                padding.padded_frames
            );
            let indices = padding.frame_indices();
            assert_eq!(indices.len() as u32, padding.padded_frames);
            assert_eq!(*indices.last().expect("non-empty"), raw - 1);
        }
    }

    #[test]
    fn padding_refuses_a_frame_count_that_cannot_be_padded() {
        assert_eq!(TemporalPadding::for_frames(target(), u32::MAX), None);
    }
}
