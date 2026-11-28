//! Temporal padding and the patch transpose the tower's projection consumes.
//!
//! The assembly reproduces the reference's reshape and transpose exactly:
//!
//! ```text
//! (1, grid_t, tps, C, gh/ms, ms, ps, gw/ms, ms, ps)
//!   -> (1, grid_t, gh/ms, gw/ms, ms, ms, C, tps, ps, ps)
//!   -> flatten to (grid_t * gh * gw, C * tps * ps * ps)
//! ```
//!
//! Every patch size comes from the caller's [`PatchGeometry`], so a checkpoint
//! with a different patch, temporal or merge size assembles its own tensor
//! instead of reusing another model's shape.
//!
//! A raw frame count that is not a whole number of temporal patches pads by
//! **repeating the last frame**. A frame is never dropped to reach one.

use std::fmt;

use crate::geometry::{Grid, PatchGeometry, TemporalPadding};

/// The flattened patch width the reference's projection consumes.
///
/// Derived from the geometry and the channel count, never assumed.
pub fn patch_columns(geometry: PatchGeometry, channels: usize) -> u64 {
    (channels as u64)
        .saturating_mul(u64::from(geometry.temporal_patch_size()))
        .saturating_mul(u64::from(geometry.patch_size()))
        .saturating_mul(u64::from(geometry.patch_size()))
}

/// The assembled patch tensor.
///
/// `data` is row-major: `rows` rows of `columns` values each, in the reference's
/// post-transpose order.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchTensor {
    pub rows: u64,
    pub columns: u64,
    pub grid_t: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    /// Raw frames the caller supplied, before temporal padding.
    pub raw_frames: u32,
    /// Frames the temporal grid consumes.
    pub padded_frames: u32,
    /// Whether the last supplied frame is read more than once.
    pub repeats_last: bool,
    pub data: Vec<f32>,
}

/// Why a patch tensor could not be assembled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchError {
    /// The channel count is zero.
    ZeroChannels,
    /// A frame sequence with no frames.
    NoFrames,
    /// The frame buffer's length does not match the declared shape.
    FrameLength { expected: u64, found: u64 },
    /// The planned height or width is not a whole number of patches.
    NotWholePatches {
        dimension: &'static str,
        extent: u64,
    },
    /// The patch grid is not a whole number of merged groups.
    NotWholeMergeGroups {
        dimension: &'static str,
        grid: u64,
        merge: u64,
    },
    /// A checked product did not fit.
    Overflow { quantity: &'static str },
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroChannels => write!(f, "a patch tensor needs at least one channel"),
            Self::NoFrames => write!(f, "a patch tensor needs at least one frame"),
            Self::FrameLength { expected, found } => write!(
                f,
                "frame buffer length {expected} does not match the declared shape {found}"
            ),
            Self::NotWholePatches { dimension, extent } => {
                write!(f, "{dimension} {extent} is not a whole number of patches")
            }
            Self::NotWholeMergeGroups {
                dimension,
                grid,
                merge,
            } => write!(
                f,
                "{dimension} grid {grid} is not a whole number of {merge}-way merge groups"
            ),
            Self::Overflow { quantity } => {
                write!(f, "{quantity} overflowed the checked arithmetic")
            }
        }
    }
}

impl std::error::Error for PatchError {}

/// Assembles the patch tensor for a frame sequence.
///
/// `frames` is frame-major and channel-planar: frame `f`, channel `c`, row `y`,
/// column `x` is at `((f * channels + c) * height + y) * width + x`, which is
/// the reference's `(C, H, W)` layout per frame.
pub fn assemble(
    frames: &[f32],
    raw_frames: u32,
    width: u32,
    height: u32,
    channels: usize,
    geometry: PatchGeometry,
) -> Result<PatchTensor, PatchError> {
    if channels == 0 {
        return Err(PatchError::ZeroChannels);
    }
    if raw_frames == 0 {
        return Err(PatchError::NoFrames);
    }

    let padding =
        TemporalPadding::for_frames(geometry, raw_frames).ok_or(PatchError::Overflow {
            quantity: "temporal padding",
        })?;
    // Both axes are checked here, by name, before the grid is asked at all.
    // `Grid::from_resized` answers only yes-or-no for the pair, so a width that
    // is not whole patches was previously reported as a height that was.
    let patch = u64::from(geometry.patch_size());
    for (dimension, extent) in [
        ("planned width", u64::from(width)),
        ("planned height", u64::from(height)),
    ] {
        if !extent.is_multiple_of(patch) {
            return Err(PatchError::NotWholePatches { dimension, extent });
        }
    }
    let grid = Grid::from_resized(geometry, padding.padded_frames, height, width).ok_or(
        PatchError::NotWholePatches {
            dimension: "planned height",
            extent: u64::from(height),
        },
    )?;

    let merge = u64::from(geometry.spatial_merge_size());
    for (dimension, extent) in [("height", grid.h), ("width", grid.w)] {
        if u64::from(extent) % merge != 0 {
            return Err(PatchError::NotWholeMergeGroups {
                dimension,
                grid: u64::from(extent),
                merge,
            });
        }
    }

    let plane = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(PatchError::Overflow {
            quantity: "width * height",
        })?;
    let expected = plane
        .checked_mul(channels as u64)
        .and_then(|value| value.checked_mul(u64::from(raw_frames)))
        .ok_or(PatchError::Overflow {
            quantity: "frames * channels * height * width",
        })?;
    if frames.len() as u64 != expected {
        return Err(PatchError::FrameLength {
            expected,
            found: frames.len() as u64,
        });
    }

    let rows = grid.patches().ok_or(PatchError::Overflow {
        quantity: "grid patches",
    })?;
    let columns = patch_columns(geometry, channels);
    let total = rows.checked_mul(columns).ok_or(PatchError::Overflow {
        quantity: "patch tensor size",
    })?;
    let total = usize::try_from(total).map_err(|_| PatchError::Overflow {
        quantity: "patch tensor size",
    })?;

    let patch = u64::from(geometry.patch_size());
    let temporal = u64::from(geometry.temporal_patch_size());
    let channel_count = channels as u64;
    // The padding's own index list is what makes a repeated last frame
    // explicit rather than implied.
    let frame_of = padding.frame_indices();

    let mut data = vec![0.0f32; total];

    // Row order is the reference's transposed order: temporal group, then merge
    // group row, then merge group column, then the positions inside that group.
    // A raster order over patches reads the same for the first group and
    // diverges from the second, so it is wrong for every grid wider or taller
    // than one merge group — which is the normal case.
    let group_rows = (u64::from(grid.h) / merge) as usize;
    let group_columns = (u64::from(grid.w) / merge) as usize;
    let total_group_rows = (grid.t as usize) * group_rows;
    let rows_per_group_row = group_columns * (merge as usize) * (merge as usize);
    let row_width = columns as usize;
    let group_row_elems = rows_per_group_row * row_width;
    let workers = crate::resample::worker_count(total / channels.max(1), total_group_rows);

    #[allow(clippy::too_many_arguments)]
    fn fill_planar_group_rows(
        frames: &[f32],
        dst: &mut [f32],
        start_global_group_row: usize,
        count: usize,
        group_rows: usize,
        group_columns: usize,
        merge: usize,
        patch: usize,
        temporal: usize,
        channels: usize,
        width: usize,
        plane: usize,
        frame_of: &[u32],
    ) {
        let mut cursor = 0usize;
        for idx in start_global_group_row..start_global_group_row + count {
            let group_t = idx / group_rows;
            let group_row = idx % group_rows;
            for group_column in 0..group_columns {
                for inside_row in 0..merge {
                    for inside_column in 0..merge {
                        let patch_row = group_row * merge + inside_row;
                        let patch_column = group_column * merge + inside_column;
                        for channel in 0..channels {
                            for slot in 0..temporal {
                                let frame = frame_of[group_t * temporal + slot] as usize;
                                let frame_base = frame * channels * plane + channel * plane;
                                for within_row in 0..patch {
                                    let y = patch_row * patch + within_row;
                                    let row_start = frame_base + y * width + patch_column * patch;
                                    dst[cursor..cursor + patch]
                                        .copy_from_slice(&frames[row_start..row_start + patch]);
                                    cursor += patch;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if workers == 1 {
        fill_planar_group_rows(
            frames,
            &mut data,
            0,
            total_group_rows,
            group_rows,
            group_columns,
            merge as usize,
            patch as usize,
            temporal as usize,
            channel_count as usize,
            width as usize,
            plane as usize,
            &frame_of,
        );
    } else {
        let chunks_per_worker = total_group_rows.div_ceil(workers);
        let elems_per_worker = chunks_per_worker * group_row_elems;
        let frame_of_ref = &frame_of;
        std::thread::scope(|scope| {
            for (worker_idx, dst_chunk) in data.chunks_mut(elems_per_worker).enumerate() {
                let start_g = worker_idx * chunks_per_worker;
                let count = (total_group_rows - start_g).min(chunks_per_worker);
                scope.spawn(move || {
                    fill_planar_group_rows(
                        frames,
                        dst_chunk,
                        start_g,
                        count,
                        group_rows,
                        group_columns,
                        merge as usize,
                        patch as usize,
                        temporal as usize,
                        channel_count as usize,
                        width as usize,
                        plane as usize,
                        frame_of_ref,
                    );
                });
            }
        });
    }

    Ok(PatchTensor {
        rows,
        columns,
        grid_t: grid.t,
        grid_h: grid.h,
        grid_w: grid.w,
        raw_frames,
        padded_frames: padding.padded_frames,
        repeats_last: padding.repeats_last,
        data,
    })
}

/// Fused RGB `u8` LUT normalisation + HWC-to-CHW + patch assembly.
///
/// Consumes interleaved RGB `u8` frames directly and writes the transposed
/// `PatchTensor` in one pass, avoiding the full-image `Vec<f32>` CHW
/// intermediate while preserving bit-exact `lut[c][v]` outputs.
pub(crate) fn assemble_rgb_u8_with_lut(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    geometry: PatchGeometry,
    lut: &[[f32; 256]; crate::resample::RGB_CHANNELS],
) -> Result<PatchTensor, PatchError> {
    let channels = crate::resample::RGB_CHANNELS;
    let raw_frames = u32::try_from(frames.len()).map_err(|_| PatchError::Overflow {
        quantity: "raw frame count",
    })?;
    if raw_frames == 0 {
        return Err(PatchError::NoFrames);
    }

    let padding =
        TemporalPadding::for_frames(geometry, raw_frames).ok_or(PatchError::Overflow {
            quantity: "temporal padding",
        })?;
    let patch = u64::from(geometry.patch_size());
    for (dimension, extent) in [
        ("planned width", u64::from(width)),
        ("planned height", u64::from(height)),
    ] {
        if !extent.is_multiple_of(patch) {
            return Err(PatchError::NotWholePatches { dimension, extent });
        }
    }
    let grid = Grid::from_resized(geometry, padding.padded_frames, height, width).ok_or(
        PatchError::NotWholePatches {
            dimension: "planned height",
            extent: u64::from(height),
        },
    )?;

    let merge = u64::from(geometry.spatial_merge_size());
    for (dimension, extent) in [("height", grid.h), ("width", grid.w)] {
        if u64::from(extent) % merge != 0 {
            return Err(PatchError::NotWholeMergeGroups {
                dimension,
                grid: u64::from(extent),
                merge,
            });
        }
    }

    let plane = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(PatchError::Overflow {
            quantity: "width * height",
        })?;
    let expected_frame_bytes = plane
        .checked_mul(channels as u64)
        .ok_or(PatchError::Overflow {
            quantity: "channels * height * width",
        })?;
    for frame in frames {
        if frame.len() as u64 != expected_frame_bytes {
            return Err(PatchError::FrameLength {
                expected: expected_frame_bytes,
                found: frame.len() as u64,
            });
        }
    }

    let rows = grid.patches().ok_or(PatchError::Overflow {
        quantity: "grid patches",
    })?;
    let columns = patch_columns(geometry, channels);
    let total = rows.checked_mul(columns).ok_or(PatchError::Overflow {
        quantity: "patch tensor size",
    })?;
    let total = usize::try_from(total).map_err(|_| PatchError::Overflow {
        quantity: "patch tensor size",
    })?;

    let frame_of = padding.frame_indices();
    let mut data = vec![0.0f32; total];

    let group_rows = (u64::from(grid.h) / merge) as usize;
    let group_columns = (u64::from(grid.w) / merge) as usize;
    let total_group_rows = (grid.t as usize) * group_rows;
    let merge_usize = merge as usize;
    let patch_usize = patch as usize;
    let temporal_usize = geometry.temporal_patch_size() as usize;
    let row_width = columns as usize;
    let rows_per_group_row = group_columns * merge_usize * merge_usize;
    let group_row_elems = rows_per_group_row * row_width;
    let width_usize = width as usize;

    #[allow(clippy::too_many_arguments)]
    fn fill_rgb_group_rows(
        frames: &[&[u8]],
        dst: &mut [f32],
        start_global_group_row: usize,
        count: usize,
        group_rows: usize,
        group_columns: usize,
        merge: usize,
        patch: usize,
        temporal: usize,
        width: usize,
        row_width: usize,
        frame_of: &[u32],
        lut: &[[f32; 256]; 3],
    ) {
        let patch_area = patch * patch;
        let channel_stride = temporal * patch_area;
        let lut_r = &lut[0];
        let lut_g = &lut[1];
        let lut_b = &lut[2];
        let mut row_iter = dst.chunks_exact_mut(row_width);

        for idx in start_global_group_row..start_global_group_row + count {
            let group_t = idx / group_rows;
            let group_row = idx % group_rows;
            for group_column in 0..group_columns {
                for inside_row in 0..merge {
                    for inside_column in 0..merge {
                        let dst_row = row_iter.next().expect("exact row count");
                        let patch_row = group_row * merge + inside_row;
                        let patch_column = group_column * merge + inside_column;
                        let y0 = patch_row * patch;
                        let x0 = patch_column * patch;

                        let (row_r, rest) = dst_row.split_at_mut(channel_stride);
                        let (row_g, row_b) = rest.split_at_mut(channel_stride);

                        for slot in 0..temporal {
                            let frame_idx = frame_of[group_t * temporal + slot] as usize;
                            let slot_off = slot * patch_area;
                            if slot > 0
                                && frame_idx == frame_of[group_t * temporal + slot - 1] as usize
                            {
                                let prev_off = (slot - 1) * patch_area;
                                row_r.copy_within(prev_off..prev_off + patch_area, slot_off);
                                row_g.copy_within(prev_off..prev_off + patch_area, slot_off);
                                row_b.copy_within(prev_off..prev_off + patch_area, slot_off);
                                continue;
                            }
                            let frame = frames[frame_idx];
                            for within_row in 0..patch {
                                let src_start = ((y0 + within_row) * width + x0) * 3;
                                let src_slice = &frame[src_start..src_start + patch * 3];
                                let dst_off = slot_off + within_row * patch;
                                for (within_col, px) in
                                    src_slice.as_chunks::<3>().0.iter().enumerate()
                                {
                                    row_r[dst_off + within_col] = lut_r[usize::from(px[0])];
                                    row_g[dst_off + within_col] = lut_g[usize::from(px[1])];
                                    row_b[dst_off + within_col] = lut_b[usize::from(px[2])];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let workers = crate::resample::worker_count(total / channels, total_group_rows);
    if workers == 1 {
        fill_rgb_group_rows(
            frames,
            &mut data,
            0,
            total_group_rows,
            group_rows,
            group_columns,
            merge_usize,
            patch_usize,
            temporal_usize,
            width_usize,
            row_width,
            &frame_of,
            lut,
        );
    } else {
        let chunks_per_worker = total_group_rows.div_ceil(workers);
        let elems_per_worker = chunks_per_worker * group_row_elems;
        let frame_of_ref = &frame_of;
        std::thread::scope(|scope| {
            for (worker_idx, dst_chunk) in data.chunks_mut(elems_per_worker).enumerate() {
                let start_g = worker_idx * chunks_per_worker;
                let count = (total_group_rows - start_g).min(chunks_per_worker);
                scope.spawn(move || {
                    fill_rgb_group_rows(
                        frames,
                        dst_chunk,
                        start_g,
                        count,
                        group_rows,
                        group_columns,
                        merge_usize,
                        patch_usize,
                        temporal_usize,
                        width_usize,
                        row_width,
                        frame_of_ref,
                        lut,
                    );
                });
            }
        });
    }

    Ok(PatchTensor {
        rows,
        columns,
        grid_t: grid.t,
        grid_h: grid.h,
        grid_w: grid.w,
        raw_frames,
        padded_frames: padding.padded_frames,
        repeats_last: padding.repeats_last,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHANNELS: usize = 3;

    fn target() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("target geometry")
    }

    /// An alternate valid geometry: patch 8, temporal 4, merge 4.
    fn alternate() -> PatchGeometry {
        PatchGeometry::new(8, 4, 4).expect("alternate geometry")
    }

    /// A frame buffer whose every value encodes its own source coordinate, so a
    /// test can decode the ordering from the tensor instead of recomputing it.
    ///
    /// The fields are spaced far enough apart that no coordinate can overflow
    /// into the next: a 64-pixel row reaches 6363, well under the channel's
    /// 10_000 step.
    fn tagged(frames: u32, height: u32, width: u32, channels: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for frame in 0..frames {
            for channel in 0..channels as u32 {
                for y in 0..height {
                    for x in 0..width {
                        out.push(
                            (frame as f32) * 1_000_000.0
                                + (channel as f32) * 10_000.0
                                + (y as f32) * 100.0
                                + x as f32,
                        );
                    }
                }
            }
        }
        out
    }

    /// Decodes a tagged value back into `(frame, channel, y, x)`.
    fn decode(value: f32) -> (u32, u32, u32, u32) {
        let round = value.round();
        let frame = (round / 1_000_000.0) as u32;
        let rest = round - frame as f32 * 1_000_000.0;
        let channel = (rest / 10_000.0) as u32;
        let rest = rest - channel as f32 * 10_000.0;
        let y = (rest / 100.0) as u32;
        let x = (rest - y as f32 * 100.0) as u32;
        (frame, channel, y, x)
    }

    /// The column of `(channel, slot, inside_row, inside_column)` inside a row.
    fn column_of(channel: u64, slot: u64, y: u64, x: u64, geometry: PatchGeometry) -> u64 {
        let patch = u64::from(geometry.patch_size());
        let temporal = u64::from(geometry.temporal_patch_size());
        ((channel * temporal + slot) * patch + y) * patch + x
    }

    #[test]
    fn the_shape_comes_from_the_geometry_not_a_constant() {
        let frames = tagged(2, 64, 64, CHANNELS);
        let target = assemble(&frames, 2, 64, 64, CHANNELS, target()).expect("assembled");
        // 3 * 2 * 16 * 16
        assert_eq!(target.columns, 1536);
        assert_eq!(target.grid_h, 4);
        assert_eq!(target.grid_w, 4);

        let alternate = assemble(&frames, 2, 64, 64, CHANNELS, alternate()).expect("assembled");
        // 3 * 4 * 8 * 8
        assert_eq!(alternate.columns, 768);
        assert_eq!(alternate.grid_h, 8);
        assert_eq!(alternate.grid_w, 8);
        assert_ne!(target.columns, alternate.columns);
    }

    #[test]
    fn an_odd_frame_count_pads_by_repeating_the_last_frame() {
        // Three frames pad to four under the target's temporal size of two.
        let frames = tagged(3, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 3, 64, 64, CHANNELS, target()).expect("assembled");
        assert_eq!(tensor.raw_frames, 3);
        assert_eq!(tensor.padded_frames, 4);
        assert!(tensor.repeats_last);
        assert_eq!(tensor.grid_t, 2);
        assert_eq!(tensor.rows, 2 * 4 * 4);
        assert_eq!(tensor.data.len(), 32 * 1536);

        // The second temporal group is the repeat: its first element decodes to
        // frame 2, the last frame supplied, not to a frame that does not exist.
        let first_of_second_group = tensor.data[16 * 1536];
        let (frame, channel, y, x) = decode(first_of_second_group);
        assert_eq!((frame, channel, y, x), (2, 0, 0, 0));
    }

    #[test]
    fn an_image_is_duplicated_along_the_temporal_axis() {
        // One raw frame pads to one temporal group of the target's size two.
        let frames = tagged(1, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 1, 64, 64, CHANNELS, target()).expect("assembled");
        assert_eq!(tensor.raw_frames, 1);
        assert_eq!(tensor.padded_frames, 2);
        assert_eq!(tensor.grid_t, 1);
        assert!(tensor.repeats_last);
        assert_eq!(tensor.rows, 16);

        // Both temporal slots read frame 0, because there is no other frame.
        let geometry = target();
        let slot_zero = tensor.data[column_of(0, 0, 0, 0, geometry) as usize];
        let slot_one = tensor.data[column_of(0, 1, 0, 0, geometry) as usize];
        assert_eq!(decode(slot_zero), (0, 0, 0, 0));
        assert_eq!(decode(slot_one), (0, 0, 0, 0));
    }

    #[test]
    fn the_transposed_order_is_channel_slot_pixel_block() {
        // The reference's transposed row order is (ms, ms, C, tps, ps, ps), so
        // inside a row the channel moves slowest and the pixel block fastest.
        let geometry = target();
        let frames = tagged(4, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 4, 64, 64, CHANNELS, geometry).expect("assembled");

        // Row 0 is temporal group 0, patch row 0, patch column 0.
        for (channel, slot, inside_row, inside_column) in [
            (0u64, 0u64, 0u64, 0u64),
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (0, 1, 0, 0),
            (1, 0, 0, 0),
            (2, 1, 15, 15),
        ] {
            let column = column_of(channel, slot, inside_row, inside_column, geometry);
            let value = tensor.data[column as usize];
            let expected_frame = slot; // temporal group 0, so frame == slot
            assert_eq!(
                decode(value),
                (
                    expected_frame as u32,
                    channel as u32,
                    inside_row as u32,
                    inside_column as u32
                ),
                "channel {channel} slot {slot} pixel ({inside_row},{inside_column})"
            );
        }
    }

    #[test]
    fn rows_are_merge_group_major() {
        // The transposed row order is (gt, gh/ms, gw/ms, ms, ms, ...), so
        // within one merge group the 2x2 patch positions are adjacent and the
        // next group starts only after all four. Patch 16 over 64 gives a 4x4
        // grid, so two merge groups a side and sixteen rows per temporal group.
        let geometry = target();
        let frames = tagged(4, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 4, 64, 64, CHANNELS, geometry).expect("assembled");
        let row_width = tensor.columns as usize;

        for row in 0..tensor.rows as usize {
            // Row index -> (grid_t, merge group row, merge group column,
            // position inside the group). The first two temporal groups restart
            // the same order, so the decomposition is done within one group.
            let expected_t = (row / 16) as u32;
            let within = row % 16;
            let group_row = (within / 8) as u32;
            let group_column = ((within % 8) / 4) as u32;
            let inside_row = ((within % 4) / 2) as u32;
            let inside_column = ((within % 4) % 2) as u32;

            let (frame, _, y, x) = decode(tensor.data[row * row_width]);
            assert_eq!(
                (y, x),
                (
                    (group_row * 2 + inside_row) * 16,
                    (group_column * 2 + inside_column) * 16
                ),
                "row {row} must start at its merge-group position"
            );
            // Its first frame is the first temporal slot of that group.
            assert_eq!(frame, expected_t * 2);
        }
    }

    #[test]
    fn the_first_row_is_the_reference_transpose_of_a_known_grid() {
        // An independently stated expectation for the first row: the reference
        // reshapes to (tps, C, gh/ms, ms, ps, gw/ms, ms, ps) and transposes to
        // (gh/ms, gw/ms, ms, ms, C, tps, ps, ps). Row 0 is group (0,0) and patch
        // position (0,0), so it walks channels, then temporal slots, then the
        // 16x16 pixel block of patch (0,0) in row-major order.
        let geometry = target();
        let patch = 16usize;
        let temporal = 2usize;
        let channels = CHANNELS;
        let frames = tagged(4, 64, 64, channels);

        // Build the expected first row straight from the source buffer.
        let mut expected = Vec::with_capacity(1536);
        for channel in 0..channels {
            for slot in 0..temporal {
                for y in 0..patch {
                    for x in 0..patch {
                        let index = ((slot * channels + channel) * 64 + y) * 64 + x;
                        expected.push(frames[index]);
                    }
                }
            }
        }
        assert_eq!(expected.len(), 1536);

        let tensor = assemble(&frames, 4, 64, 64, channels, geometry).expect("assembled");
        assert_eq!(&tensor.data[..1536], &expected[..]);
    }

    #[test]
    fn an_alternate_geometry_assembles_its_own_tensor() {
        let geometry = alternate();
        let frames = tagged(4, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 4, 64, 64, CHANNELS, geometry).expect("assembled");
        // temporal 4, patch 8, merge 4: grid 8x8 patches, four merged groups a side.
        assert_eq!(tensor.columns, 3 * 4 * 8 * 8);
        assert_eq!(tensor.grid_t, 1);
        assert_eq!(tensor.grid_h, 8);
        assert_eq!(tensor.rows, 64);

        let value = tensor.data[column_of(0, 0, 0, 0, geometry) as usize];
        assert_eq!(decode(value), (0, 0, 0, 0));
    }

    #[test]
    fn a_frame_buffer_of_the_wrong_length_is_refused() {
        let frames = tagged(4, 64, 64, CHANNELS);
        assert_eq!(
            assemble(&frames[..100], 4, 64, 64, CHANNELS, target()).expect_err("short"),
            PatchError::FrameLength {
                expected: 4 * 3 * 64 * 64,
                found: 100
            }
        );
    }

    #[test]
    fn an_extent_that_is_not_whole_patches_is_refused() {
        let frames = tagged(4, 64, 64, CHANNELS);
        let error = assemble(&frames, 4, 64, 63, CHANNELS, target()).expect_err("63 rows");
        assert!(
            matches!(error, PatchError::NotWholePatches { .. }),
            "got {error:?}"
        );
    }

    #[test]
    fn a_grid_that_is_not_whole_merge_groups_is_refused() {
        // Patch 16 and merge 2 make the factor 32, so a 48-pixel extent is whole
        // patches (three) but not a whole number of merge groups.
        let geometry = target();
        let frames = tagged(2, 48, 48, CHANNELS);
        let error = assemble(&frames, 2, 48, 48, CHANNELS, geometry).expect_err("odd grid");
        assert!(
            matches!(error, PatchError::NotWholeMergeGroups { .. }),
            "got {error:?}"
        );
    }

    #[test]
    fn a_zero_frame_or_channel_count_is_refused() {
        let frames = tagged(1, 64, 64, CHANNELS);
        assert_eq!(
            assemble(&frames, 0, 64, 64, CHANNELS, target()).expect_err("no frames"),
            PatchError::NoFrames
        );
        assert_eq!(
            assemble(&frames, 1, 64, 64, 0, target()).expect_err("no channels"),
            PatchError::ZeroChannels
        );
    }

    #[test]
    fn the_tensor_is_exactly_as_long_as_its_declared_shape() {
        for geometry in [target(), alternate()] {
            for raw in 1..=5u32 {
                let frames = tagged(raw, 64, 64, CHANNELS);
                let tensor = assemble(&frames, raw, 64, 64, CHANNELS, geometry).expect("assembled");
                assert_eq!(
                    tensor.data.len() as u64,
                    tensor.rows * tensor.columns,
                    "raw {raw} under {geometry:?}"
                );
                // Padded, never truncated.
                assert!(tensor.padded_frames >= tensor.raw_frames);
                assert_eq!(
                    tensor.padded_frames % u64::from(geometry.temporal_patch_size()) as u32,
                    0
                );
            }
        }
    }

    // ---- Correction round, phase one: merge-group-major row order --------
    //
    // The reference reshapes to (1, gt, tps, C, gh/ms, ms, ps, gw/ms, ms, ps)
    // and transposes (0,1,4,7,5,8,3,2,6,9), which leaves the axes in the order
    // (gt, gh/ms, gw/ms, ms_h, ms_w, C, tps, ps, ps). Rows therefore run
    // temporal group, group row, group column, inside-group row, inside-group
    // column; the contents of a row are C, tps, ps, ps. The contents were
    // already right. The row order was raster.

    #[test]
    fn a_four_by_four_grid_matches_the_stated_merge_order_vector() {
        // The coordinator's frozen probe, as a unit test. Patch 1, one channel,
        // one temporal slot, merge 2 over a 4x4 grid of patches, with each
        // patch's single value being its own raster index. Stated as a literal
        // so it is not recomputed by the loop under test.
        let geometry = PatchGeometry::new(1, 1, 2).expect("probe geometry");
        let source: Vec<f32> = (0..16).map(|value| value as f32).collect();

        let expected = [
            0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0, 12.0, 13.0, 10.0, 11.0, 14.0, 15.0,
        ];
        let tensor = assemble(&source, 1, 4, 4, 1, geometry).expect("assembled");

        assert_eq!(tensor.data, expected.to_vec());
    }

    #[test]
    fn rows_of_a_target_grid_start_at_merge_group_positions() {
        // Rows 0..4 start at patches (0,0), (0,1), (1,0), (1,1) and row 4 starts
        // at (0,2). Under a raster order row 2 would start at (0,2) instead, so
        // these are the assertions that separate the two.
        let geometry = target();
        let frames = tagged(4, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 4, 64, 64, CHANNELS, geometry).expect("assembled");
        let row_width = tensor.columns as usize;

        for (row, (patch_row, patch_column)) in [
            (0usize, (0u32, 0u32)),
            (1, (0, 1)),
            (2, (1, 0)),
            (3, (1, 1)),
            (4, (0, 2)),
        ] {
            let (_, _, y, x) = decode(tensor.data[row * row_width]);
            assert_eq!(
                (y, x),
                (patch_row * 16, patch_column * 16),
                "row {row} must start at patch ({patch_row},{patch_column})"
            );
        }
    }

    #[test]
    fn an_alternate_geometry_starts_its_rows_at_merge_group_positions() {
        // Patch 8 and merge 4 over a 64x64 extent is an 8x8 grid, so two merge
        // groups a side. Row 4 starts at patch (1,0); only row 16 reaches (0,4).
        let geometry = alternate();
        let frames = tagged(4, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 4, 64, 64, CHANNELS, geometry).expect("assembled");
        let row_width = tensor.columns as usize;

        for (row, (patch_row, patch_column)) in [
            (0usize, (0u32, 0u32)),
            (4, (1, 0)),
            (15, (3, 3)),
            (16, (0, 4)),
        ] {
            let (_, _, y, x) = decode(tensor.data[row * row_width]);
            assert_eq!(
                (y, x),
                (patch_row * 8, patch_column * 8),
                "row {row} must start at patch ({patch_row},{patch_column})"
            );
        }
    }

    #[test]
    fn the_merge_order_repeats_inside_every_temporal_group() {
        // Two temporal groups, so the second group restarts the same row order.
        let geometry = target();
        let frames = tagged(4, 64, 64, CHANNELS);
        let tensor = assemble(&frames, 4, 64, 64, CHANNELS, geometry).expect("assembled");
        let row_width = tensor.columns as usize;
        assert_eq!(tensor.grid_t, 2);
        assert_eq!(tensor.rows, 32);

        // Row 2 of group 0 and row 2 of group 1 start at the same patch but read
        // different frames, which is the only thing that distinguishes them.
        let (frame, _, y, x) = decode(tensor.data[2 * row_width]);
        assert_eq!((frame, y, x), (0, 16, 0));
        let (frame, _, y, x) = decode(tensor.data[(2 + 16) * row_width]);
        assert_eq!((frame, y, x), (2, 16, 0));
    }
}

#[cfg(test)]
mod guard_tests {
    use super::tests_support::*;
    use super::*;

    // ---- Correction round, phase one -------------------------------------

    #[test]
    fn a_width_only_misalignment_names_the_width_and_its_value() {
        // Both axes must be validated separately. A single call reports the
        // height for whichever axis failed, so a width-only fault is described
        // in terms of a height that was perfectly fine.
        let geometry = PatchGeometry::new(16, 2, 2).expect("geometry");
        let frames = tagged_frames(2, 64, 64, 3);

        let error = assemble(&frames, 2, 63, 64, 3, geometry).expect_err("63 columns");
        match error {
            PatchError::NotWholePatches { dimension, extent } => {
                assert_eq!(dimension, "planned width", "the offending axis");
                assert_eq!(extent, 63, "the offending value");
            }
            other => panic!("expected a whole-patches refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_height_only_misalignment_names_the_height_and_its_value() {
        let geometry = PatchGeometry::new(16, 2, 2).expect("geometry");
        let frames = tagged_frames(2, 64, 64, 3);

        let error = assemble(&frames, 2, 64, 63, 3, geometry).expect_err("63 rows");
        match error {
            PatchError::NotWholePatches { dimension, extent } => {
                assert_eq!(dimension, "planned height");
                assert_eq!(extent, 63);
            }
            other => panic!("expected a whole-patches refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_both_axes_misalignment_names_the_width_first() {
        let geometry = PatchGeometry::new(16, 2, 2).expect("geometry");
        let frames = tagged_frames(2, 64, 64, 3);

        let error = assemble(&frames, 2, 63, 63, 3, geometry).expect_err("both");
        assert!(matches!(
            error,
            PatchError::NotWholePatches {
                dimension: "planned width",
                extent: 63
            }
        ));
    }

    // Positive control.
    #[test]
    fn a_whole_extent_on_both_axes_still_assembles() {
        let geometry = PatchGeometry::new(16, 2, 2).expect("geometry");
        let frames = tagged_frames(2, 64, 64, 3);
        let tensor = assemble(&frames, 2, 64, 64, 3, geometry).expect("assembled");
        assert_eq!(tensor.rows, 16);
    }
}

#[cfg(test)]
mod tests_support {
    /// Coordinate-tagged frames, shared by the guard tests.
    pub fn tagged_frames(frames: u32, height: u32, width: u32, channels: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for frame in 0..frames {
            for channel in 0..channels as u32 {
                for y in 0..height {
                    for x in 0..width {
                        out.push(
                            (frame as f32) * 1_000_000.0
                                + (channel as f32) * 10_000.0
                                + (y as f32) * 100.0
                                + x as f32,
                        );
                    }
                }
            }
        }
        out
    }
}
