//! The per-row M-RoPE position table and the row's signed rotary offset.
//!
//! After a visual span the **rotary coordinate** and the **token counter**
//! diverge. This module builds the first from the second: it walks one rendered
//! request row once, emits a `[t, h, w]` coordinate for every token, and returns
//! the single signed offset that keeps generated tokens on the compact
//! sequence's line.
//!
//! # The walk
//!
//! The row is read **from the rendered token stream**, never from the geometry
//! that produced it. A renderer that emits the wrong placeholder count is
//! refused by name rather than reconciled with the plan, because a silently
//! reconciled mismatch is a tensor that is merely plausible.
//!
//! Per span, following the pinned `get_rope_index`:
//!
//! 1. `ed` is the first placeholder at or after `st`.
//! 2. `llm_grid_h` and `llm_grid_w` are the span's `h` and `w` divided by the
//!    merge size; `llm_grid_t` is its `t`.
//! 3. `text_len = ed - st`, and `st_idx` is the maximum emitted so far plus one,
//!    or zero for the first span.
//! 4. Text before the span is `arange(text_len) + st_idx` on all three axes.
//! 5. The span is `stack([t_index, h_index, w_index]) + text_len + st_idx`, each
//!    a **zero-based** `arange` broadcast over the other two axes.
//! 6. `st = ed + llm_grid_t * llm_grid_h * llm_grid_w`; trailing text continues
//!    from the running maximum.
//!
//! Two consequences are worth stating because they are what the spec calls
//! traps. **Spatial axes start at zero** and continuity comes from the offset
//! and the running maximum, never from starting at one. **Temporal is
//! zero-relative inside every span**, because a renderer emits one span per
//! temporal group and each has `llm_grid_t` 1; `temporal_patch_size` shapes the
//! patch grid and the frame-to-group split and never advances a rotary axis.
//!
//! # The offset
//!
//! One signed value per request row, from that row's maximum over all spans:
//! `compact_max + 1 - row_len`. It is a **rotary** value, not a token counter.
//! It compresses coordinates; it never removes cache rows, and nothing here may
//! be used to bound cache.

use std::fmt;

/// The rotary axes: temporal, height and width.
pub const AXES: usize = 3;

/// Which codec a placeholder run belongs to.
///
/// The reference resolves an image and a video placeholder against each other
/// and takes whichever comes first, so a span must say which kind it expects;
/// a stream that puts a video where an image was declared is a rendering bug,
/// not something to reconcile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceholderKind {
    /// An image placeholder.
    Image,
    /// A video placeholder.
    Video,
}

impl fmt::Display for PlaceholderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Image => f.write_str("image"),
            Self::Video => f.write_str("video"),
        }
    }
}

/// One token of a rendered request row, as the position walk sees it.
///
/// This is deliberately not a content type and carries no identifier: the
/// renderer owns tokenisation, and a checkpoint's placeholder identifiers are
/// its own. What the walk needs is only *which tokens are placeholders*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowToken {
    /// Any token that is not a vision placeholder. Takes one position on all
    /// three axes, including the markers, the vision delimiters and any text.
    Text,
    /// A vision placeholder of the given kind.
    Placeholder(PlaceholderKind),
}

/// One vision block's geometry, **before** the spatial merge is applied.
///
/// `h` and `w` are **patch-grid** extents — the number of patches
/// along the height and width axes of this span, **not** source pixels.
/// They enter the renderer divided by the architectural
/// `merge_size` so `merged_rows = h * w / merge^2`. `t` is the span's
/// own temporal patch count, which is 1 for a single image and for
/// one temporal group of a frame sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGrid {
    /// Temporal patch count of this span.
    pub t: u32,
    /// Height in **patch-grid** units (number of patches along the
    /// height axis of this span — **not** source pixels).
    pub h: u32,
    /// Width in **patch-grid** units (number of patches along the
    /// width axis of this span — **not** source pixels).
    pub w: u32,
}

/// One vision block in the rendered row, with the geometry that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionSpan {
    /// Which codec's placeholder this span expects.
    pub kind: PlaceholderKind,
    /// The block's geometry.
    pub grid: VisionGrid,
}

/// The position table for one request row, and its signed offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PositionTable {
    positions: Vec<[u32; AXES]>,
    offset: i64,
}

impl PositionTable {
    /// One `[t, h, w]` coordinate per token, in row order.
    pub fn positions(&self) -> &[[u32; AXES]] {
        &self.positions
    }

    /// The row's signed rotary offset, `compact_max + 1 - row_len`.
    ///
    /// Usually negative once a visual span is present. It is a rotary value:
    /// adding it to a token counter yields that token's rotary coordinate, and
    /// using it as a cache or capacity bound is a category error.
    pub fn offset(&self) -> i64 {
        self.offset
    }

    /// How many tokens the row holds, as far as this table is concerned.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the row produced no positions at all.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// Why a position table could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PositionError {
    /// The merge size is zero, so no extent can be divided by it.
    ZeroMergeSize,
    /// A span's extent does not divide into whole merge groups.
    GridNotDivisible {
        /// Which span carried the grid.
        span: usize,
        /// Which axis.
        axis: &'static str,
        /// The extent the caller gave.
        grid: u32,
        /// The merge size it was divided by.
        merge: u32,
    },
    /// A declared span has no placeholder left in the stream.
    MissingPlaceholder {
        /// Which span.
        span: usize,
        /// The kind it expected.
        kind: PlaceholderKind,
    },
    /// The stream carries the other codec's placeholder where this span begins.
    WrongPlaceholderKind {
        /// Which span.
        span: usize,
        /// The kind the span declared.
        expected: PlaceholderKind,
        /// The kind the stream actually carries.
        found: PlaceholderKind,
    },
    /// The placeholder run does not hold the span's merged token count.
    PlaceholderCount {
        /// Which span.
        span: usize,
        /// `llm_grid_t * llm_grid_h * llm_grid_w`.
        expected: u64,
        /// Consecutive placeholders of that kind actually rendered.
        found: u64,
    },
    /// The stream holds placeholders no declared span accounts for.
    UnclaimedPlaceholder {
        /// Index of the first such placeholder.
        index: usize,
        /// Its kind.
        kind: PlaceholderKind,
        /// How many spans were declared.
        spans: usize,
    },
    /// Position arithmetic would wrap.
    Overflow {
        /// What was being computed.
        quantity: &'static str,
    },
    /// A frame group size of zero was supplied.
    ZeroTemporalPatchSize,
    /// No frame times were supplied where at least one group is required.
    NoFrames,
    /// A frame time is not finite, so a group mean would be meaningless.
    NonFiniteSeconds {
        /// Index of the offending frame.
        index: usize,
    },
    /// Both frames of a group were finite, but their mean is not.
    ///
    /// Two finite times can still overflow when added — `f64::MAX + f64::MAX`
    /// is infinite — and an infinite group would render as `<inf seconds>`,
    /// which is a marker no tokenizer can round-trip. The group is refused
    /// instead, so no non-finite value ever reaches [`seconds_marker`].
    NonFiniteGroup {
        /// Index of the group, counting from the first.
        group: usize,
    },
    /// A grid extent is zero, so the span could hold no merged token at all.
    ZeroExtent {
        /// Which span carried the grid.
        span: usize,
        /// Which axis was zero.
        axis: &'static str,
    },
    /// A frame grid asks for more spans than one request could ever hold.
    ///
    /// Every valid span contributes at least one merged token, so a span count
    /// above the configured merged-token ceiling cannot describe an admitted
    /// request. The check runs before any allocation.
    TooManySpans {
        /// The span ceiling.
        limit: u64,
        /// The count the grid asked for.
        demand: u64,
    },
    /// Aggregate merged visual tokens across all spans exceed the configured ceiling.
    TooManyMergedTokens {
        /// The configured merged visual token ceiling.
        limit: u64,
        /// Total merged visual tokens demanded across all spans.
        demand: u64,
    },
}

impl fmt::Display for PositionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroMergeSize => f.write_str("spatial merge size must not be zero"),
            Self::GridNotDivisible {
                span,
                axis,
                grid,
                merge,
            } => write!(
                f,
                "span {span} grid {axis} {grid} is not a whole multiple of merge {merge}"
            ),
            Self::MissingPlaceholder { span, kind } => {
                write!(f, "span {span} expects a {kind} placeholder, found none")
            }
            Self::WrongPlaceholderKind {
                span,
                expected,
                found,
            } => write!(
                f,
                "span {span} declares {expected} but the stream carries {found}"
            ),
            Self::PlaceholderCount {
                span,
                expected,
                found,
            } => write!(
                f,
                "span {span} needs {expected} placeholders, the stream rendered {found}"
            ),
            Self::UnclaimedPlaceholder { index, kind, spans } => write!(
                f,
                "{kind} placeholder at index {index} is claimed by no span of the {spans} declared"
            ),
            Self::Overflow { quantity } => {
                write!(f, "position arithmetic overflowed on {quantity}")
            }
            Self::ZeroTemporalPatchSize => f.write_str("temporal patch size must not be zero"),
            Self::NoFrames => f.write_str("a frame sequence needs at least one frame time"),
            Self::NonFiniteSeconds { index } => {
                write!(f, "frame time {index} is not finite")
            }
            Self::NonFiniteGroup { group } => {
                write!(f, "temporal group {group} has a mean that is not finite")
            }
            Self::ZeroExtent { span, axis } => {
                write!(f, "span {span} has a zero {axis} extent")
            }
            Self::TooManySpans { limit, demand } => {
                write!(f, "a frame grid asks for {demand} spans, limit {limit}")
            }
            Self::TooManyMergedTokens { limit, demand } => {
                write!(
                    f,
                    "merged visual tokens per request limit {limit} exceeded by demand {demand}"
                )
            }
        }
    }
}

impl std::error::Error for PositionError {}

/// Builds the position table for one rendered request row under the default
/// [`crate::limits::MAX_MERGED_TOKENS`] ceiling.
///
/// `row` is the rendered stream; `spans` are the vision blocks in the order
/// they appear; `merge_size` is the checkpoint's spatial merge size, supplied
/// by the caller because this crate hard-codes no checkpoint dimension.
///
/// On success `positions().len() == row.len()`: every token, placeholder or
/// not, takes exactly one coordinate.
pub fn build_position_table(
    row: &[RowToken],
    spans: &[VisionSpan],
    merge_size: u32,
) -> Result<PositionTable, PositionError> {
    build_position_table_with_max_tokens(row, spans, merge_size, crate::limits::MAX_MERGED_TOKENS)
}

/// Builds the position table for one rendered request row with a caller-configured
/// `max_merged_tokens` ceiling.
///
/// Validates span geometry and checks aggregate merged visual tokens against
/// `max_merged_tokens` before allocating the output table, so an over-budget
/// request is refused by name (`PositionError::TooManyMergedTokens`) reporting
/// the configured ceiling and total demand.
pub fn build_position_table_with_max_tokens(
    row: &[RowToken],
    spans: &[VisionSpan],
    merge_size: u32,
    max_merged_tokens: u64,
) -> Result<PositionTable, PositionError> {
    if merge_size == 0 {
        return Err(PositionError::ZeroMergeSize);
    }

    // Validate every span's merged geometry and check the aggregate merged-token
    // bound before allocating the full position table.
    let mut total_merged_tokens: u64 = 0;
    for (index, span) in spans.iter().enumerate() {
        for (axis, extent) in [("t", span.grid.t), ("h", span.grid.h), ("w", span.grid.w)] {
            if extent == 0 {
                return Err(PositionError::ZeroExtent { span: index, axis });
            }
        }
        for (axis, extent) in [("h", span.grid.h), ("w", span.grid.w)] {
            if !extent.is_multiple_of(merge_size) {
                return Err(PositionError::GridNotDivisible {
                    span: index,
                    axis,
                    grid: extent,
                    merge: merge_size,
                });
            }
        }
        let span_tokens = u64::from(span.grid.t)
            .checked_mul(u64::from(span.grid.h / merge_size))
            .and_then(|value| value.checked_mul(u64::from(span.grid.w / merge_size)))
            .ok_or(PositionError::Overflow {
                quantity: "llm_grid_t * llm_grid_h * llm_grid_w",
            })?;
        total_merged_tokens =
            total_merged_tokens
                .checked_add(span_tokens)
                .ok_or(PositionError::Overflow {
                    quantity: "aggregate merged tokens",
                })?;
    }
    if total_merged_tokens > max_merged_tokens {
        return Err(PositionError::TooManyMergedTokens {
            limit: max_merged_tokens,
            demand: total_merged_tokens,
        });
    }

    let mut positions: Vec<[u32; AXES]> = Vec::with_capacity(row.len());
    let mut running_max: Option<u32> = None;
    let mut st = 0usize;

    for (index, span) in spans.iter().enumerate() {
        // `ed` comes from the stream. The geometry says where this block *ought*
        // to be; only the rendered tokens say where it *is*.
        let Some(ed) = row
            .iter()
            .enumerate()
            .skip(st)
            .find(|(_, token)| matches!(token, RowToken::Placeholder(_)))
            .map(|(at, _)| at)
        else {
            return Err(PositionError::MissingPlaceholder {
                span: index,
                kind: span.kind,
            });
        };
        let RowToken::Placeholder(found_kind) = row[ed] else {
            return Err(PositionError::MissingPlaceholder {
                span: index,
                kind: span.kind,
            });
        };
        if found_kind != span.kind {
            return Err(PositionError::WrongPlaceholderKind {
                span: index,
                expected: span.kind,
                found: found_kind,
            });
        }

        // The merged grid. Only the spatial extents are divided: the reference
        // takes `t` as it stands and divides `h` and `w` by the merge size, so
        // a temporal count of one is not asked to divide by two. Divisibility is
        // checked rather than rounded, because a grid that does not land on
        // whole merge groups is a renderer/plan disagreement, and rounding it
        // would silently change the span's token count.
        let grid_t = span.grid.t;
        for (axis, extent) in [("t", grid_t), ("h", span.grid.h), ("w", span.grid.w)] {
            if extent == 0 {
                return Err(PositionError::ZeroExtent { span: index, axis });
            }
        }
        let mut grid_h = span.grid.h;
        let mut grid_w = span.grid.w;
        for (axis, extent) in [("h", &mut grid_h), ("w", &mut grid_w)] {
            if !(*extent).is_multiple_of(merge_size) {
                return Err(PositionError::GridNotDivisible {
                    span: index,
                    axis,
                    grid: *extent,
                    merge: merge_size,
                });
            }
            *extent /= merge_size;
        }

        let span_tokens = u64::from(grid_t)
            .checked_mul(u64::from(grid_h))
            .and_then(|value| value.checked_mul(u64::from(grid_w)))
            .ok_or(PositionError::Overflow {
                quantity: "llm_grid_t * llm_grid_h * llm_grid_w",
            })?;
        let rendered = row[ed..]
            .iter()
            .take_while(|token| **token == RowToken::Placeholder(span.kind))
            .count() as u64;
        if rendered != span_tokens {
            return Err(PositionError::PlaceholderCount {
                span: index,
                expected: span_tokens,
                found: rendered,
            });
        }

        let text_len = ed - st;
        let st_idx = match running_max {
            Some(max) => max
                .checked_add(1)
                .ok_or(PositionError::Overflow { quantity: "st_idx" })?,
            None => 0,
        };

        for offset in 0..text_len {
            let at = axis_coordinate(
                st_idx,
                u32::try_from(offset).map_err(|_| PositionError::Overflow {
                    quantity: "text position",
                })?,
                "text position",
            )?;
            push(&mut positions, &mut running_max, [at, at, at]);
        }

        let base = (u32::try_from(text_len).map_err(|_| PositionError::Overflow {
            quantity: "text length",
        })?)
        .checked_add(st_idx)
        .ok_or(PositionError::Overflow {
            quantity: "span base",
        })?;
        for t in 0..grid_t {
            for h in 0..grid_h {
                for w in 0..grid_w {
                    // Each coordinate is `base + axis`, checked: a base near the
                    // end of the range must be refused, never wrapped.
                    push(
                        &mut positions,
                        &mut running_max,
                        [
                            axis_coordinate(base, t, "temporal coordinate")?,
                            axis_coordinate(base, h, "height coordinate")?,
                            axis_coordinate(base, w, "width coordinate")?,
                        ],
                    );
                }
            }
        }

        st = ed
            .checked_add(
                usize::try_from(span_tokens).map_err(|_| PositionError::Overflow {
                    quantity: "span token count",
                })?,
            )
            .ok_or(PositionError::Overflow {
                quantity: "next span start",
            })?;
    }

    // Trailing text continues from the running maximum. A placeholder still
    // standing here is a span the caller declared too few of.
    if st < row.len() {
        if let Some(at) = row[st..]
            .iter()
            .enumerate()
            .find(|(_, token)| matches!(token, RowToken::Placeholder(_)))
            .map(|(offset, token)| match token {
                RowToken::Placeholder(kind) => (st + offset, *kind),
                RowToken::Text => unreachable!("filtered to placeholders"),
            })
        {
            return Err(PositionError::UnclaimedPlaceholder {
                index: at.0,
                kind: at.1,
                spans: spans.len(),
            });
        }
        let trailing = row.len() - st;
        let st_idx = match running_max {
            Some(max) => max.checked_add(1).ok_or(PositionError::Overflow {
                quantity: "trailing st_idx",
            })?,
            None => 0,
        };
        for offset in 0..trailing {
            let at = axis_coordinate(
                st_idx,
                u32::try_from(offset).map_err(|_| PositionError::Overflow {
                    quantity: "trailing position",
                })?,
                "trailing position",
            )?;
            push(&mut positions, &mut running_max, [at, at, at]);
        }
    }

    // An empty row has no maximum and reports zero, as the reference does; the
    // length conversion and the subtraction are both checked.
    let offset = row_offset(running_max, row.len())?;
    Ok(PositionTable { positions, offset })
}

/// `base + axis`, refused rather than wrapped.
///
/// Every coordinate in a span is this one expression, so it is a named helper
/// with a boundary of its own: a caller can test `u32::MAX` here without
/// building a row anywhere near it.
fn axis_coordinate(base: u32, axis: u32, quantity: &'static str) -> Result<u32, PositionError> {
    base.checked_add(axis)
        .ok_or(PositionError::Overflow { quantity })
}

/// The row's signed rotary offset: `compact_max + 1 - row_len`.
///
/// An empty table has no maximum and reports zero, as the reference does.
/// The length is converted explicitly so a row this crate could never admit is
/// a named refusal instead of a wrapped negative.
fn row_offset(compact_max: Option<u32>, row_len: usize) -> Result<i64, PositionError> {
    let Some(max) = compact_max else {
        return Ok(0);
    };
    let len = i64::try_from(row_len).map_err(|_| PositionError::Overflow {
        quantity: "row length",
    })?;
    i64::from(max)
        .checked_add(1)
        .and_then(|value| value.checked_sub(len))
        .ok_or(PositionError::Overflow {
            quantity: "rotary offset",
        })
}

fn push(positions: &mut Vec<[u32; AXES]>, running_max: &mut Option<u32>, position: [u32; AXES]) {
    for axis in position {
        if running_max.is_none_or(|max| axis > max) {
            *running_max = Some(axis);
        }
    }
    positions.push(position);
}

/// Expands one frame-sequence grid into the spans a renderer emits under the
/// default [`crate::limits::MAX_MERGED_TOKENS`] ceiling.
///
/// The processor emits **one vision block per temporal patch group**, so a grid
/// of `t` becomes `t` spans of `t = 1`. This mirrors the expansion the pinned
/// `get_rope_index` performs on `video_grid_thw` before indexing, and it is why
/// a group can be checked against its own placeholder run at all.
pub fn expand_frame_grid(
    kind: PlaceholderKind,
    grid: VisionGrid,
) -> Result<Vec<VisionSpan>, PositionError> {
    expand_frame_grid_with_max_tokens(kind, grid, crate::limits::MAX_MERGED_TOKENS)
}

/// Expands one frame-sequence grid into spans using a caller-configured
/// `max_merged_tokens` ceiling.
pub fn expand_frame_grid_with_max_tokens(
    kind: PlaceholderKind,
    grid: VisionGrid,
    max_merged_tokens: u64,
) -> Result<Vec<VisionSpan>, PositionError> {
    // Geometry is validated before a single span is built. A zero extent
    // describes a block that cannot hold a merged token at all.
    for (axis, extent) in [("t", grid.t), ("h", grid.h), ("w", grid.w)] {
        if extent == 0 {
            return Err(PositionError::ZeroExtent { span: 0, axis });
        }
    }
    // Every span carries at least one merged token and a request admits at
    // most `max_merged_tokens` of them, so a larger span count cannot describe
    // an admitted request. The bound is checked before the spans are
    // collected, so an absurd `t` costs one comparison rather than an
    // allocation sized by it. This does not relax the request bound: it
    // refuses strictly more than that bound could ever admit.
    let demand = u64::from(grid.t);
    if demand > max_merged_tokens {
        return Err(PositionError::TooManySpans {
            limit: max_merged_tokens,
            demand,
        });
    }
    Ok((0..grid.t)
        .map(|_| VisionSpan {
            kind,
            grid: VisionGrid { t: 1, ..grid },
        })
        .collect())
}

/// The seconds each temporal patch group represents: the **mean of its first
/// and last frame time**.
///
/// `frame_seconds` are the times of the frames already **selected** for the
/// request, in order. Sampling is not this function's business and it does not
/// resample: a frame that policy chose is the frame that lands here.
///
/// Groups are read straight off the caller's frames, so the result is never
/// larger than the slice handed in and **no padding buffer is built**. A group
/// size far past the frame count therefore costs one group, not one frame per
/// missing slot: the processor's pad is *repeating the last frame*, which for a
/// final incomplete group is exactly the last real frame, so the index is read
/// with a bound instead of materialised.
///
/// A mean that is not finite — two finite times can still overflow when added —
/// is refused by name, so no non-finite value ever reaches [`seconds_marker`].
pub fn temporal_group_seconds(
    frame_seconds: &[f64],
    temporal_patch_size: u32,
) -> Result<Vec<f64>, PositionError> {
    if temporal_patch_size == 0 {
        return Err(PositionError::ZeroTemporalPatchSize);
    }
    if frame_seconds.is_empty() {
        return Err(PositionError::NoFrames);
    }
    for (index, seconds) in frame_seconds.iter().enumerate() {
        if !seconds.is_finite() {
            return Err(PositionError::NonFiniteSeconds { index });
        }
    }

    let size = usize::try_from(temporal_patch_size).map_err(|_| PositionError::Overflow {
        quantity: "temporal patch size",
    })?;
    let count = frame_seconds.len();
    // Bounded by the caller's own slice length, which already exists.
    let mut groups = Vec::with_capacity(count.div_ceil(size));
    let mut first = 0usize;
    while first < count {
        // The final, incomplete group ends on the last real frame: the same
        // frame the repeat-the-last-frame padding would have supplied.
        let last = first.saturating_add(size - 1).min(count - 1);
        let mean = (frame_seconds[first] + frame_seconds[last]) / 2.0;
        if !mean.is_finite() {
            return Err(PositionError::NonFiniteGroup {
                group: groups.len(),
            });
        }
        groups.push(mean);
        // `size` is at least one, so this terminates.
        first += size;
    }
    Ok(groups)
}

/// The marker a group renders into the prompt: `<{seconds:.1} seconds>`.
///
/// The one-decimal form is the processor's own `f"<{seconds:.1f} seconds>"`,
/// reproduced with Rust's `{:.1}`. Both round a tie to even, which is what
/// makes `0.25` render as `0.2` rather than `0.3`.
pub fn seconds_marker(seconds: f64) -> String {
    format!("<{seconds:.1} seconds>")
}

/// Upper bound on 2D axial patch grid coordinates built in one call.
pub const MAX_AXIAL_PATCHES: u64 = 1_048_576;

/// Upper bound on total tokens in a [`MergedImageTokenLayout`].
pub const MAX_IMAGE_LAYOUT_TOKENS: u64 = 1_048_576;

/// Default Pixtral `[IMG]` placeholder token ID.
pub const DEFAULT_PIXTRAL_IMAGE_TOKEN_ID: u32 = 10;

/// Default Pixtral `[IMG_BREAK]` row-separator token ID.
pub const DEFAULT_PIXTRAL_IMAGE_BREAK_TOKEN_ID: u32 = 12;

/// Default Pixtral `[IMG_END]` terminator token ID.
pub const DEFAULT_PIXTRAL_IMAGE_END_TOKEN_ID: u32 = 13;

/// Builds row-major 2D axial `(row, col)` patch coordinates for a
/// `patch_rows × patch_cols` grid (`[0..patch_rows, 0..patch_cols]`), matching
/// Pixtral 2D RoPE indexing.
pub fn axial_patch_positions(
    patch_rows: u32,
    patch_cols: u32,
) -> Result<Vec<[u32; 2]>, PositionError> {
    if patch_rows == 0 {
        return Err(PositionError::ZeroExtent { span: 0, axis: "h" });
    }
    if patch_cols == 0 {
        return Err(PositionError::ZeroExtent { span: 0, axis: "w" });
    }
    let total = u64::from(patch_rows)
        .checked_mul(u64::from(patch_cols))
        .ok_or(PositionError::Overflow {
            quantity: "patch_rows * patch_cols",
        })?;
    if total > MAX_AXIAL_PATCHES {
        return Err(PositionError::TooManySpans {
            limit: MAX_AXIAL_PATCHES,
            demand: total,
        });
    }
    let cap = usize::try_from(total).map_err(|_| PositionError::Overflow {
        quantity: "patch_rows * patch_cols",
    })?;
    let mut coords = Vec::with_capacity(cap);
    for row in 0..patch_rows {
        for col in 0..patch_cols {
            coords.push([row, col]);
        }
    }
    Ok(coords)
}

/// Checkpoint token IDs used to materialize a merged 2D image token sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageTokenIds {
    /// Image patch placeholder token ID (`[IMG]`).
    pub image: u32,
    /// Merged-row separator token ID (`[IMG_BREAK]`).
    pub image_break: u32,
    /// Image sequence terminator token ID (`[IMG_END]`).
    pub image_end: u32,
}

impl ImageTokenIds {
    /// Constructs explicit token IDs for merged image layout emission.
    pub const fn new(image: u32, image_break: u32, image_end: u32) -> Self {
        Self {
            image,
            image_break,
            image_end,
        }
    }

    /// Returns Pixtral's default multimodal delimiter IDs (`10`, `12`, `13`).
    pub const fn pixtral_default() -> Self {
        Self {
            image: DEFAULT_PIXTRAL_IMAGE_TOKEN_ID,
            image_break: DEFAULT_PIXTRAL_IMAGE_BREAK_TOKEN_ID,
            image_end: DEFAULT_PIXTRAL_IMAGE_END_TOKEN_ID,
        }
    }
}

/// Semantic token role in a row-delimited merged 2D image layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageLayoutToken {
    /// Merged visual patch token (`[IMG]`).
    Image,
    /// End-of-row separator for rows `0..(merged_rows - 1)` (`[IMG_BREAK]`).
    ImageBreak,
    /// End-of-image terminator after the final row (`[IMG_END]`).
    ImageEnd,
}

/// Exact merged token layout for a 2D `merged_rows × merged_cols` visual grid.
///
/// Each of the `merged_rows` rows emits `merged_cols` [`ImageLayoutToken::Image`]
/// tokens followed by [`ImageLayoutToken::ImageBreak`] on non-final rows and
/// [`ImageLayoutToken::ImageEnd`] after the final row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergedImageTokenLayout {
    merged_rows: u32,
    merged_cols: u32,
}

impl MergedImageTokenLayout {
    /// Plans a merged token layout directly from `(merged_rows, merged_cols)`.
    pub fn from_merged_grid(merged_rows: u32, merged_cols: u32) -> Result<Self, PositionError> {
        if merged_rows == 0 {
            return Err(PositionError::ZeroExtent { span: 0, axis: "h" });
        }
        if merged_cols == 0 {
            return Err(PositionError::ZeroExtent { span: 0, axis: "w" });
        }
        let cols_plus_sep =
            u64::from(merged_cols)
                .checked_add(1)
                .ok_or(PositionError::Overflow {
                    quantity: "merged_cols + 1",
                })?;
        let total =
            u64::from(merged_rows)
                .checked_mul(cols_plus_sep)
                .ok_or(PositionError::Overflow {
                    quantity: "merged image token layout",
                })?;
        if total > MAX_IMAGE_LAYOUT_TOKENS {
            return Err(PositionError::TooManyMergedTokens {
                limit: MAX_IMAGE_LAYOUT_TOKENS,
                demand: total,
            });
        }
        let _ = usize::try_from(total).map_err(|_| PositionError::Overflow {
            quantity: "merged image token layout",
        })?;
        Ok(Self {
            merged_rows,
            merged_cols,
        })
    }

    /// Plans a merged token layout from a pre-merge `(patch_rows, patch_cols)`
    /// grid and `merge_size`.
    pub fn from_patch_grid(
        patch_rows: u32,
        patch_cols: u32,
        merge_size: u32,
    ) -> Result<Self, PositionError> {
        if merge_size == 0 {
            return Err(PositionError::ZeroMergeSize);
        }
        if patch_rows == 0 {
            return Err(PositionError::ZeroExtent { span: 0, axis: "h" });
        }
        if patch_cols == 0 {
            return Err(PositionError::ZeroExtent { span: 0, axis: "w" });
        }
        if !patch_rows.is_multiple_of(merge_size) {
            return Err(PositionError::GridNotDivisible {
                span: 0,
                axis: "h",
                grid: patch_rows,
                merge: merge_size,
            });
        }
        if !patch_cols.is_multiple_of(merge_size) {
            return Err(PositionError::GridNotDivisible {
                span: 0,
                axis: "w",
                grid: patch_cols,
                merge: merge_size,
            });
        }
        Self::from_merged_grid(patch_rows / merge_size, patch_cols / merge_size)
    }

    /// Plans a merged token layout from a [`crate::VisualPlan`].
    pub fn from_visual_plan(plan: &crate::VisualPlan) -> Result<Self, PositionError> {
        let grid = plan.grid();
        Self::from_patch_grid(grid.h, grid.w, plan.geometry().spatial_merge_size())
    }

    /// Number of merged token rows (`H_merged`).
    pub const fn merged_rows(&self) -> u32 {
        self.merged_rows
    }

    /// Number of merged token columns (`W_merged`).
    pub const fn merged_cols(&self) -> u32 {
        self.merged_cols
    }

    /// Number of `[IMG]` tokens (`H_merged * W_merged`).
    pub const fn image_token_count(&self) -> u64 {
        (self.merged_rows as u64) * (self.merged_cols as u64)
    }

    /// Number of `[IMG_BREAK]` tokens (`H_merged - 1`).
    pub const fn break_token_count(&self) -> u64 {
        (self.merged_rows - 1) as u64
    }

    /// Number of `[IMG_END]` tokens (`1`).
    pub const fn end_token_count(&self) -> u64 {
        1
    }

    /// Total sequence length (`H_merged * W_merged + (H_merged - 1) + 1`).
    pub const fn total_tokens(&self) -> u64 {
        (self.merged_rows as u64) * ((self.merged_cols as u64) + 1)
    }

    /// Materializes the semantic token layout sequence.
    pub fn tokens(&self) -> Vec<ImageLayoutToken> {
        self.emit_layout(
            ImageLayoutToken::Image,
            ImageLayoutToken::ImageBreak,
            ImageLayoutToken::ImageEnd,
        )
    }

    /// Materializes the concrete token ID sequence using `ids`.
    pub fn token_ids(&self, ids: ImageTokenIds) -> Vec<u32> {
        self.emit_layout(ids.image, ids.image_break, ids.image_end)
    }

    fn emit_layout<T: Copy>(&self, image: T, row_break: T, end: T) -> Vec<T> {
        let total = self.total_tokens() as usize;
        let rows = self.merged_rows as usize;
        let cols = self.merged_cols as usize;
        let mut out = Vec::with_capacity(total);
        for row in 0..rows {
            out.extend(std::iter::repeat_n(image, cols));
            out.push(if row + 1 < rows { row_break } else { end });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint's own spatial merge size, from `preprocessor_config.json`.
    const MERGE: u32 = 2;

    /// The F5 fixture's grid, `[[2, 4, 4]]`, before expansion.
    const F5_GRID: VisionGrid = VisionGrid { t: 2, h: 4, w: 4 };

    /// The F5 fixture's twenty-token row, written out token by token.
    ///
    /// `T` is an ordinary token and `P` a vision placeholder. Three `T` before
    /// each placeholder run are the timestamp marker, the next `T` the vision
    /// delimiter that opens it, and the `T` after it the closing delimiter —
    /// exactly the shape the processor renders.
    const F5_ROW: [RowToken; 20] = [
        RowToken::Text,                                // 0  X
        RowToken::Text,                                // 1  <0.2 seconds>
        RowToken::Text,                                // 2
        RowToken::Text,                                // 3
        RowToken::Text,                                // 4  vision_start
        RowToken::Placeholder(PlaceholderKind::Image), // 5
        RowToken::Placeholder(PlaceholderKind::Image), // 6
        RowToken::Placeholder(PlaceholderKind::Image), // 7
        RowToken::Placeholder(PlaceholderKind::Image), // 8
        RowToken::Text,                                // 9  vision_end
        RowToken::Text,                                // 10 <1.2 seconds>
        RowToken::Text,                                // 11
        RowToken::Text,                                // 12
        RowToken::Text,                                // 13 vision_start
        RowToken::Placeholder(PlaceholderKind::Image), // 14
        RowToken::Placeholder(PlaceholderKind::Image), // 15
        RowToken::Placeholder(PlaceholderKind::Image), // 16
        RowToken::Placeholder(PlaceholderKind::Image), // 17
        RowToken::Text,                                // 18 vision_end
        RowToken::Text,                                // 19 Y
    ];

    /// The F5 fixture's twenty positions, coordinate by coordinate.
    ///
    /// Transcribed from the approved spec's F5 table and independently recorded
    /// in the coordinator's `REFERENCE.json` from the pinned `get_rope_index`.
    /// The comparison is exact: every coordinate is a small integer and the
    /// tolerance is zero, because nothing here is an approximation.
    const F5_POSITIONS: [[u32; 3]; 20] = [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
        [5, 5, 6],
        [5, 6, 5],
        [5, 6, 6],
        [7, 7, 7],
        [8, 8, 8],
        [9, 9, 9],
        [10, 10, 10],
        [11, 11, 11],
        [12, 12, 12],
        [12, 12, 13],
        [12, 13, 12],
        [12, 13, 13],
        [14, 14, 14],
        [15, 15, 15],
    ];

    fn f5_spans() -> Vec<VisionSpan> {
        expand_frame_grid(PlaceholderKind::Image, F5_GRID).expect("expanded")
    }

    #[test]
    fn the_f5_fixture_matches_the_specified_table_position_by_position() {
        let table = build_position_table(&F5_ROW, &f5_spans(), MERGE).expect("table");
        assert_eq!(table.positions(), F5_POSITIONS.as_slice());
        assert_eq!(table.len(), F5_ROW.len());
    }

    #[test]
    fn the_f5_fixture_offset_is_minus_four() {
        let table = build_position_table(&F5_ROW, &f5_spans(), MERGE).expect("table");
        let compact_max = table
            .positions()
            .iter()
            .flat_map(|position| position.iter().copied())
            .max()
            .expect("a maximum over a non-empty table");
        assert_eq!(compact_max, 15);
        assert_eq!(table.offset(), -4);
        assert_eq!(
            i64::from(compact_max) + 1 - F5_ROW.len() as i64,
            table.offset(),
            "the offset must be compact_max + 1 - row_len, not a token counter"
        );
    }

    /// Temporal is constant and zero-relative inside every group, and the second
    /// group continues from the first rather than restarting.
    #[test]
    fn temporal_is_constant_per_group_and_the_second_group_does_not_restart() {
        let table = build_position_table(&F5_ROW, &f5_spans(), MERGE).expect("table");
        let positions = table.positions();

        // Group 0 is rows 5..8 and group 1 is rows 14..17, each four tokens.
        let group_temporal = |rows: std::ops::Range<usize>| -> Vec<u32> {
            rows.map(|row| positions[row][0]).collect()
        };
        assert_eq!(group_temporal(5..9), vec![5, 5, 5, 5]);
        assert_eq!(group_temporal(14..18), vec![12, 12, 12, 12]);

        // The second group's temporal base is the running maximum, not zero.
        assert_ne!(
            positions[14][0], 0,
            "the second group must continue from the previous maximum"
        );
        assert_eq!(positions[14][0] - positions[5][0], 7);

        // Both groups walk the same relative (h, w) shape.
        let relative = |rows: std::ops::Range<usize>, base: u32| -> Vec<(u32, u32)> {
            rows.map(|row| (positions[row][1] - base, positions[row][2] - base))
                .collect()
        };
        assert_eq!(relative(5..9, 5), relative(14..18, 12));
        assert_eq!(relative(5..9, 5), vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    }

    /// Markers are asserted from an **independent** input: four frame times and
    /// a group size, with nothing borrowed from the position fixture's tokens.
    #[test]
    fn markers_come_from_frame_times_and_one_decimal_formatting_alone() {
        let frame_seconds = [0.0f64, 0.5, 1.0, 1.5];
        let groups = temporal_group_seconds(&frame_seconds, 2).expect("group seconds");
        assert_eq!(groups, vec![0.25, 1.25]);
        let markers: Vec<String> = groups.iter().copied().map(seconds_marker).collect();
        assert_eq!(markers, vec!["<0.2 seconds>", "<1.2 seconds>"]);

        // The group count is the frame count over the group size, which is what
        // makes the F5 row carry two blocks.
        assert_eq!(groups.len(), F5_GRID.t as usize);
    }

    /// A frame count that is not a whole number of groups pads by repeating the
    /// last frame, and the repeated frame participates in the mean.
    #[test]
    fn an_odd_frame_count_repeats_the_last_frame_into_the_final_group_mean() {
        let groups = temporal_group_seconds(&[0.0, 0.5, 1.0], 2).expect("groups");
        assert_eq!(groups, vec![0.25, 1.0]);
        assert_eq!(
            seconds_marker(groups[1]),
            "<1.0 seconds>",
            "the repeated frame is the last one, so the final mean is its own time"
        );
    }

    #[test]
    fn a_text_only_row_counts_plainly_and_offsets_zero() {
        let row = [RowToken::Text; 6];
        let table = build_position_table(&row, &[], MERGE).expect("table");
        assert_eq!(
            table.positions(),
            &[
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [4, 4, 4],
                [5, 5, 5]
            ]
        );
        assert_eq!(table.offset(), 0);
    }

    #[test]
    fn an_empty_row_yields_an_empty_table_and_no_offset() {
        let table = build_position_table(&[], &[], MERGE).expect("table");
        assert!(table.is_empty());
        assert_eq!(table.offset(), 0);
    }

    /// A single image still moves the offset, which is the whole point of it.
    #[test]
    fn one_image_in_a_short_prompt_moves_the_offset_negative() {
        let mut row = vec![RowToken::Text; 3];
        row.extend(std::iter::repeat_n(
            RowToken::Placeholder(PlaceholderKind::Image),
            4,
        ));
        row.extend(std::iter::repeat_n(RowToken::Text, 2));
        let spans = [VisionSpan {
            kind: PlaceholderKind::Image,
            grid: VisionGrid { t: 1, h: 4, w: 4 },
        }];
        let table = build_position_table(&row, &spans, MERGE).expect("table");
        // Three text tokens, then a (1, 2, 2) span based at 3. The spatial axes
        // start at zero *inside* the span, so the walk is 3,3,3 / 3,3,4 / 3,4,3
        // / 3,4,4 — never 4,4,4 first.
        assert_eq!(
            table.positions(),
            &[
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
                [5, 5, 5],
                [6, 6, 6],
            ]
        );
        assert_eq!(table.offset(), -2);
    }

    /// Mixed image and video spans are resolved in stream order, whichever
    /// codec each block belongs to.
    #[test]
    fn image_and_video_spans_interleave_in_stream_order() {
        let row = [
            RowToken::Text,
            RowToken::Placeholder(PlaceholderKind::Video),
            RowToken::Placeholder(PlaceholderKind::Video),
            RowToken::Text,
            RowToken::Placeholder(PlaceholderKind::Image),
            RowToken::Placeholder(PlaceholderKind::Image),
            RowToken::Text,
        ];
        let spans = [
            VisionSpan {
                kind: PlaceholderKind::Video,
                grid: VisionGrid { t: 1, h: 2, w: 4 },
            },
            VisionSpan {
                kind: PlaceholderKind::Image,
                grid: VisionGrid { t: 1, h: 2, w: 4 },
            },
        ];
        let table = build_position_table(&row, &spans, MERGE).expect("table");
        // The video span sits after one text token, so it is based at 1; the
        // image span follows one text token past the running maximum, so it is
        // based at 4 rather than restarting.
        assert_eq!(
            table.positions(),
            &[
                [0, 0, 0],
                [1, 1, 1],
                [1, 1, 2],
                [3, 3, 3],
                [4, 4, 4],
                [4, 4, 5],
                [6, 6, 6],
            ]
        );
        assert_eq!(table.offset(), 0);
    }

    #[test]
    fn a_placeholder_run_that_is_too_short_is_refused_with_both_counts() {
        let mut row = F5_ROW;
        row[8] = RowToken::Text; // one placeholder of group 0 disappears
        let error = build_position_table(&row, &f5_spans(), MERGE).expect_err("short");
        assert_eq!(
            error,
            PositionError::PlaceholderCount {
                span: 0,
                expected: 4,
                found: 3
            }
        );
    }

    #[test]
    fn a_placeholder_run_that_is_too_long_is_refused_with_both_counts() {
        let mut row = [RowToken::Text; 10];
        row[0..5].fill(RowToken::Placeholder(PlaceholderKind::Image));
        row[5] = RowToken::Text;
        let spans = [VisionSpan {
            kind: PlaceholderKind::Image,
            grid: VisionGrid { t: 1, h: 4, w: 4 },
        }];
        let error = build_position_table(&row, &spans, MERGE).expect_err("long");
        assert_eq!(
            error,
            PositionError::PlaceholderCount {
                span: 0,
                expected: 4,
                found: 5
            }
        );
    }

    #[test]
    fn a_span_that_meets_the_other_codec_is_refused_rather_than_taken() {
        let mut row = F5_ROW;
        row[5] = RowToken::Placeholder(PlaceholderKind::Video);
        let error = build_position_table(&row, &f5_spans(), MERGE).expect_err("kind");
        assert_eq!(
            error,
            PositionError::WrongPlaceholderKind {
                span: 0,
                expected: PlaceholderKind::Image,
                found: PlaceholderKind::Video
            }
        );
    }

    #[test]
    fn a_span_with_no_placeholder_left_in_the_stream_is_refused() {
        let row = [RowToken::Text; 9];
        let error = build_position_table(&row, &f5_spans(), MERGE).expect_err("absent");
        assert_eq!(
            error,
            PositionError::MissingPlaceholder {
                span: 0,
                kind: PlaceholderKind::Image
            }
        );
    }

    #[test]
    fn a_placeholder_no_span_accounts_for_is_refused_with_its_index() {
        let row = [
            RowToken::Text,
            RowToken::Placeholder(PlaceholderKind::Image),
            RowToken::Placeholder(PlaceholderKind::Image),
            RowToken::Text,
        ];
        let error = build_position_table(&row, &[], MERGE).expect_err("unclaimed");
        assert_eq!(
            error,
            PositionError::UnclaimedPlaceholder {
                index: 1,
                kind: PlaceholderKind::Image,
                spans: 0
            }
        );
    }

    #[test]
    fn a_grid_that_does_not_divide_into_whole_merge_groups_is_refused() {
        // Five is not a whole number of merge-two groups, so the span is
        // refused before any placeholder count is compared. The temporal axis is
        // not divided, so a count of one is not itself a problem.
        let spans = [VisionSpan {
            kind: PlaceholderKind::Image,
            grid: VisionGrid { t: 1, h: 5, w: 4 },
        }];
        let error = build_position_table(&F5_ROW, &spans, MERGE).expect_err("ragged");
        assert_eq!(
            error,
            PositionError::GridNotDivisible {
                span: 0,
                axis: "h",
                grid: 5,
                merge: 2
            }
        );
    }

    #[test]
    fn a_zero_merge_size_is_refused_before_any_division() {
        let error = build_position_table(&F5_ROW, &f5_spans(), 0).expect_err("zero");
        assert_eq!(error, PositionError::ZeroMergeSize);
    }

    /// Arithmetic that would wrap is refused rather than wrapping, and the
    /// refusal happens before a buffer the size of the product is built.
    #[test]
    fn an_oversized_grid_is_refused_without_allocating_for_it() {
        let row = [RowToken::Placeholder(PlaceholderKind::Image)];
        let spans = [VisionSpan {
            kind: PlaceholderKind::Image,
            grid: VisionGrid {
                t: u32::MAX / 2,
                h: u32::MAX,
                w: u32::MAX,
            },
        }];
        // The merged product is far beyond any row, so this is refused. Which
        // error it is does not matter as much as that it is an error and not an
        // allocation of `t * h * w` entries.
        let error = build_position_table(&row, &spans, 1).expect_err("huge");
        assert!(
            matches!(
                error,
                PositionError::PlaceholderCount { .. }
                    | PositionError::Overflow { .. }
                    | PositionError::UnclaimedPlaceholder { .. }
            ),
            "an unreachable size must be refused by name, got {error:?}"
        );
    }

    #[test]
    fn a_zero_group_size_or_empty_frame_list_is_refused() {
        assert_eq!(
            temporal_group_seconds(&[0.0], 0).expect_err("zero"),
            PositionError::ZeroTemporalPatchSize
        );
        assert_eq!(
            temporal_group_seconds(&[], 2).expect_err("empty"),
            PositionError::NoFrames
        );
    }

    #[test]
    fn a_non_finite_frame_time_is_refused_with_its_index() {
        let error = temporal_group_seconds(&[0.0, f64::NAN], 2).expect_err("nan");
        assert_eq!(error, PositionError::NonFiniteSeconds { index: 1 });
    }

    /// A frame-sequence grid expands to one span per temporal group, which is
    /// the only reason a group can be checked against its own placeholder run.
    #[test]
    fn a_frame_grid_expands_to_one_span_per_temporal_group() {
        let spans = expand_frame_grid(PlaceholderKind::Video, F5_GRID).expect("expanded");
        assert_eq!(spans.len(), F5_GRID.t as usize);
        for span in &spans {
            assert_eq!(span.kind, PlaceholderKind::Video);
            assert_eq!(span.grid.t, 1);
            assert_eq!(span.grid.h, F5_GRID.h);
            assert_eq!(span.grid.w, F5_GRID.w);
        }
    }
    /// Two finite frame times can still overflow when averaged, and an infinite
    /// group would render as `<inf seconds>` — a marker nothing can tokenise.
    #[test]
    fn a_group_that_overflows_even_though_both_frames_are_finite_is_refused() {
        let error = temporal_group_seconds(&[f64::MAX, f64::MAX], 2).expect_err("infinite mean");
        assert_eq!(error, PositionError::NonFiniteGroup { group: 0 });
        assert!(
            error.to_string().contains("not finite"),
            "the refusal must say why: {error}"
        );
    }

    /// A grid whose temporal count could never be admitted must be refused
    /// **before** the spans are collected, not after trying to build them.
    #[test]
    fn a_frame_grid_past_the_span_bound_is_refused_before_allocating() {
        let error = expand_frame_grid(
            PlaceholderKind::Video,
            VisionGrid {
                t: u32::MAX,
                h: 4,
                w: 4,
            },
        )
        .expect_err("far past any admitted request");
        assert_eq!(
            error,
            PositionError::TooManySpans {
                limit: crate::limits::MAX_MERGED_TOKENS,
                demand: u64::from(u32::MAX),
            },
            "the refusal must carry both the ceiling and the demand"
        );
    }

    /// The bound is a real ceiling, not a formality: one span past it is
    /// refused and the bound itself is admitted.
    #[test]
    fn the_span_bound_is_admitted_exactly_at_its_limit() {
        let at_limit = u32::try_from(crate::limits::MAX_MERGED_TOKENS).expect("limit fits");
        let spans = expand_frame_grid(
            PlaceholderKind::Image,
            VisionGrid {
                t: at_limit,
                h: 4,
                w: 4,
            },
        )
        .expect("at the limit");
        assert_eq!(spans.len(), at_limit as usize);

        let error = expand_frame_grid(
            PlaceholderKind::Image,
            VisionGrid {
                t: at_limit + 1,
                h: 4,
                w: 4,
            },
        )
        .expect_err("one past");
        assert_eq!(
            error,
            PositionError::TooManySpans {
                limit: crate::limits::MAX_MERGED_TOKENS,
                demand: u64::from(at_limit) + 1,
            }
        );
    }

    /// A zero extent describes a span that cannot hold a merged token, so it is
    /// refused by name rather than dividing cleanly to zero.
    #[test]
    fn a_zero_grid_extent_is_refused_by_axis() {
        for (grid, axis) in [
            (VisionGrid { t: 1, h: 0, w: 4 }, "h"),
            (VisionGrid { t: 1, h: 4, w: 0 }, "w"),
        ] {
            let mut row = vec![RowToken::Text; 4];
            row.extend(std::iter::repeat_n(
                RowToken::Placeholder(PlaceholderKind::Image),
                2,
            ));
            let spans = [VisionSpan {
                kind: PlaceholderKind::Image,
                grid,
            }];
            assert_eq!(
                build_position_table(&row, &spans, MERGE).expect_err("zero extent"),
                PositionError::ZeroExtent { span: 0, axis }
            );
        }
    }

    /// A group size far larger than the frame count must finish in constant
    /// memory: one group whose last frame is the last frame.
    #[test]
    fn a_group_size_far_past_the_frame_count_uses_the_last_frame() {
        let groups = temporal_group_seconds(&[0.0, 0.5, 1.0, 1.5], u32::MAX).expect("groups");
        assert_eq!(
            groups,
            vec![0.75],
            "one group, mean of the first and last frame"
        );

        let single = temporal_group_seconds(&[2.0], u32::MAX).expect("groups");
        assert_eq!(single, vec![2.0]);
    }

    /// The row offset is a pure function of a maximum and a length, so its
    /// boundary is testable without building a row at all.
    #[test]
    fn the_rotary_offset_is_checked_at_its_own_boundary() {
        assert_eq!(row_offset(None, 0).expect("empty"), 0);
        assert_eq!(row_offset(None, 9).expect("no positions"), 0);
        // The F5 fixture: a maximum of 15 over twenty tokens.
        assert_eq!(row_offset(Some(15), 20).expect("the F5 offset"), -4);
        assert_eq!(row_offset(Some(0), 1).expect("single"), 0);
        assert_eq!(row_offset(Some(19), 20).expect("flat"), 0);
        // A row longer than `i64::MAX` cannot be a row this crate admits, and
        // the conversion is refused rather than wrapped.
        let huge = usize::try_from(i64::MAX).expect("fits") + 1;
        assert_eq!(
            row_offset(Some(1), huge).expect_err("unrepresentable length"),
            PositionError::Overflow {
                quantity: "row length"
            }
        );
    }

    /// `base + axis` is the only coordinate arithmetic that can wrap, so it is
    /// a named helper with a boundary test of its own.
    #[test]
    fn a_coordinate_offset_that_would_wrap_is_refused() {
        assert_eq!(
            axis_coordinate(u32::MAX - 1, 1, "h").expect("fits"),
            u32::MAX
        );
        assert_eq!(
            axis_coordinate(u32::MAX, 1, "h").expect_err("wrap"),
            PositionError::Overflow { quantity: "h" }
        );
    }

    /// Hand-computed oracle for the **non-chat t>1** case. The F5 fixture
    /// is `t=2 h=4 w=4`, which `expand_frame_grid` lowers to two spans
    /// each carrying `t=1 h=4 w=4`; with `MERGE=2`, each span becomes
    /// `merged_t=1 merged_h=2 merged_w=2` and yields **four**
    /// placeholders. The renderer places the four placeholders of each
    /// span at the `(base, base, base)` origin and walks `h ∈ {0,1}`
    /// outer × `w ∈ {0,1}` inner in row-major order (per
    /// `build_position_table`'s `for t { for h { for w { ... } } }` loop
    /// with `grid_t == 1`): four positions per span, eight total.
    ///
    /// The per-coordinate expected values are derived **independently**
    /// of any recorded oracle (this test was written after the structure
    /// was understood, not by transcribing `F5_POSITIONS`). It pins:
    ///
    /// 1. The first group's `t` base (`t0`) equals the running
    ///    temporal maximum before the span (= 5, the closing
    ///    `vision_start` token's 1-based index plus the prior
    ///    timestamp).
    /// 2. The first span iterates the same `(h, w)` shape as a single
    ///    frame: `[base, base, base]`, `[base, base, base+1]`,
    ///    `[base, base+1, base]`, `[base, base+1, base+1]`.
    /// 3. The second group's `t` base equals the **running temporal
    ///    maximum after the first group's placeholders** (= 7, the last
    ///    placeholder's `t` axis of 5 plus the next two: vision_end
    ///    and the marker for the next frame). The second span's four
    ///    placeholders carry the same `(h, w)` walk relative to the new
    ///    `t` base.
    /// 4. Across both groups the total placeholder count is 8
    ///    (2 spans × 4 placeholders); the maximum `t` coordinate after
    ///    the table is 12 (start of the second frame) and the table
    ///    offset is `-4` (compact_max + 1 − row_len).
    #[test]
    fn oracle_non_chat_t_greater_than_one_each_span_has_one_t_frame() {
        // Build the spans independently of `F5_POSITIONS`.
        let spans = expand_frame_grid(PlaceholderKind::Image, F5_GRID)
            .expect("expand succeeds for the F5 fixture");
        // F5_GRID `t=2 → 2 spans; MERGE=2 → merged h=2, merged w=2 →
        // 4 placeholders per span, 8 total.
        assert_eq!(spans.len(), 2, "F5_GRID t=2 yields 2 spans");
        for span in &spans {
            assert_eq!(span.grid.t, 1, "each expanded span carries t=1");
            assert_eq!(span.grid.h, 4, "merged extents are divided later");
            assert_eq!(span.grid.w, 4, "merged extents are divided later");
            assert_eq!(
                span.grid.h / MERGE * (span.grid.w / MERGE),
                4,
                "after MERGE=2, h/m * w/m = 4 placeholders"
            );
        }

        let table = build_position_table(&F5_ROW, &spans, MERGE).expect("table builds");
        assert_eq!(table.len(), F5_ROW.len(), "table length equals row length");

        // First span (rows 5..9). The t base (= 5) is the running
        // maximum before the span starts plus one (5 = 4 + 1).
        let first_group: &[[u32; 3]] = &table.positions()[5..9];
        let first_base: u32 = 5;
        assert_eq!(
            first_group,
            &[
                [first_base, first_base, first_base],
                [first_base, first_base, first_base + 1],
                [first_base, first_base + 1, first_base],
                [first_base, first_base + 1, first_base + 1],
            ],
            "first span walks (h, w) row-major over {{0,1}}×{{0,1}}"
        );

        // Between spans: vision_end row and timestamp-marker rows
        // each have `t = current_position` (text position is its own
        // index), and the running maximum at the second span starts
        // from the new temporal index.
        assert_eq!(table.positions()[9], [7, 7, 7], "vision_end row t = 7");
        assert_eq!(
            table.positions()[10],
            [8, 8, 8],
            "next timestamp-marker row t = 8"
        );

        // Second span (rows 14..18). The t base (= 12) is the
        // running maximum before this span plus one: 12 = 11 + 1.
        let second_group: &[[u32; 3]] = &table.positions()[14..18];
        let second_base: u32 = 12;
        assert_eq!(
            second_group,
            &[
                [second_base, second_base, second_base],
                [second_base, second_base, second_base + 1],
                [second_base, second_base + 1, second_base],
                [second_base, second_base + 1, second_base + 1],
            ],
            "second span walks the same (h, w) shape from a fresh t base"
        );

        // The two spans together carry 8 placeholders; closing vision_end
        // and trailing text fall outside.
        assert_eq!(
            second_group.len() + first_group.len(),
            8,
            "two spans × four placeholders = eight placeholder positions"
        );

        // Cross-span invariant: the running maximum after the first
        // span, plus the count of intervening rows + 2, equals the
        // second span's `t` base. The two extra counts cover the
        // immediate post-span position (vision_end moves max from
        // first_span_max_t to first_span_max_t + 1) and the boundary
        // advance one position before the next span's first placeholder
        // (second_base = running_max_before_placeholder + 1).
        let first_span_max_t = first_group.iter().map(|p| p[0]).max().expect("non-empty");
        let rows_between = 14 - 9; // rows 9..14 are 5 text rows
        assert_eq!(
            second_base - first_span_max_t,
            rows_between + 2, // running max increments by 1 per text row + 2 boundary steps
            "second_base = first_span_max_t + (intervening_rows + 2)"
        );

        // Closing invariant: the maximum compact coordinate is 15,
        // the row has 20 tokens, the offset is `-4`.
        let compact_max = table
            .positions()
            .iter()
            .flat_map(|position| position.iter().copied())
            .max()
            .expect("the table is non-empty");
        assert_eq!(
            compact_max, 15,
            "the maximum compact coordinate is the second span's max"
        );
        assert_eq!(table.offset(), -4, "offset = compact_max + 1 − row_len");
    }

    #[test]
    fn build_position_table_with_max_tokens_enforces_and_reports_custom_limit() {
        // 32 images at 1024x1024 (patch=16, merge=2 -> grid 1x64x64 -> 1024 merged tokens each)
        // yield 32,768 merged visual tokens.
        let num_images = 32usize;
        let tokens_per_image = 1024usize;
        let total_visual = (num_images * tokens_per_image) as u64;
        let spans = vec![
            VisionSpan {
                kind: PlaceholderKind::Image,
                grid: VisionGrid { t: 1, h: 64, w: 64 },
            };
            num_images
        ];
        let mut row = Vec::with_capacity(num_images * (tokens_per_image + 2));
        for _ in 0..num_images {
            row.push(RowToken::Text);
            row.extend(std::iter::repeat_n(
                RowToken::Placeholder(PlaceholderKind::Image),
                tokens_per_image,
            ));
            row.push(RowToken::Text);
        }

        // Default build_position_table enforces MAX_MERGED_TOKENS (8192).
        let default_err = build_position_table(&row, &spans, MERGE).expect_err("over 8192");
        assert_eq!(
            default_err,
            PositionError::TooManyMergedTokens {
                limit: crate::limits::MAX_MERGED_TOKENS,
                demand: total_visual,
            }
        );
        assert!(default_err
            .to_string()
            .contains("limit 8192 exceeded by demand 32768"));

        // Custom limit 32,768 admits all 32 images.
        let table =
            build_position_table_with_max_tokens(&row, &spans, MERGE, 32_768).expect("admitted");
        assert_eq!(table.len(), row.len());

        // Custom limit 16,384 refuses and names 16384 (not 8192).
        let custom_err =
            build_position_table_with_max_tokens(&row, &spans, MERGE, 16_384).expect_err("refused");
        assert_eq!(
            custom_err,
            PositionError::TooManyMergedTokens {
                limit: 16_384,
                demand: total_visual,
            }
        );
        assert!(custom_err
            .to_string()
            .contains("limit 16384 exceeded by demand 32768"));
    }

    #[test]
    fn expand_frame_grid_with_max_tokens_honors_custom_limit() {
        let custom_limit = 16_384u64;
        let spans = expand_frame_grid_with_max_tokens(
            PlaceholderKind::Video,
            VisionGrid {
                t: custom_limit as u32,
                h: 4,
                w: 4,
            },
            custom_limit,
        )
        .expect("admitted at custom limit");
        assert_eq!(spans.len(), custom_limit as usize);

        let err = expand_frame_grid_with_max_tokens(
            PlaceholderKind::Video,
            VisionGrid {
                t: custom_limit as u32 + 1,
                h: 4,
                w: 4,
            },
            custom_limit,
        )
        .expect_err("refused above custom limit");
        assert_eq!(
            err,
            PositionError::TooManySpans {
                limit: custom_limit,
                demand: custom_limit + 1,
            }
        );
        assert!(err.to_string().contains("limit 16384"));
    }

    #[test]
    fn axial_patch_positions_emit_row_major_coordinates_and_reject_invalid_extents() {
        let coords = axial_patch_positions(2, 3).expect("2x3 grid");
        assert_eq!(coords, vec![[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]);

        assert_eq!(
            axial_patch_positions(0, 3),
            Err(PositionError::ZeroExtent { span: 0, axis: "h" })
        );
        assert_eq!(
            axial_patch_positions(2, 0),
            Err(PositionError::ZeroExtent { span: 0, axis: "w" })
        );
        assert!(matches!(
            axial_patch_positions(u32::MAX, 2),
            Err(PositionError::Overflow { .. } | PositionError::TooManySpans { .. })
        ));
    }

    #[test]
    fn merged_image_token_layout_plans_img_break_and_end_tokens() {
        let ids = ImageTokenIds::pixtral_default();
        assert_eq!(ids.image, DEFAULT_PIXTRAL_IMAGE_TOKEN_ID);
        assert_eq!(ids.image_break, DEFAULT_PIXTRAL_IMAGE_BREAK_TOKEN_ID);
        assert_eq!(ids.image_end, DEFAULT_PIXTRAL_IMAGE_END_TOKEN_ID);
        assert_eq!((ids.image, ids.image_break, ids.image_end), (10, 12, 13));

        // 3x4 merged grid -> 12 [IMG], 2 [IMG_BREAK], 1 [IMG_END] = 15 tokens.
        let layout = MergedImageTokenLayout::from_merged_grid(3, 4).expect("3x4 layout");
        assert_eq!(layout.merged_rows(), 3);
        assert_eq!(layout.merged_cols(), 4);
        assert_eq!(layout.image_token_count(), 12);
        assert_eq!(layout.break_token_count(), 2);
        assert_eq!(layout.end_token_count(), 1);
        assert_eq!(layout.total_tokens(), 15);
        assert_eq!(
            layout.tokens(),
            vec![
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::ImageBreak,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::ImageBreak,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::Image,
                ImageLayoutToken::ImageEnd,
            ]
        );
        assert_eq!(
            layout.token_ids(ids),
            vec![10, 10, 10, 10, 12, 10, 10, 10, 10, 12, 10, 10, 10, 10, 13]
        );

        // Single merged row (1x1) has 0 [IMG_BREAK] and 1 [IMG_END].
        let single = MergedImageTokenLayout::from_merged_grid(1, 1).expect("1x1 layout");
        assert_eq!(single.image_token_count(), 1);
        assert_eq!(single.break_token_count(), 0);
        assert_eq!(single.end_token_count(), 1);
        assert_eq!(single.total_tokens(), 2);
        assert_eq!(single.token_ids(ids), vec![10, 13]);

        // Deriving from patch grid divides by merge_size and rejects misaligned grids.
        let from_patches =
            MergedImageTokenLayout::from_patch_grid(6, 8, 2).expect("6x8 patches / 2");
        assert_eq!(from_patches, layout);
        assert_eq!(
            MergedImageTokenLayout::from_patch_grid(5, 8, 2),
            Err(PositionError::GridNotDivisible {
                span: 0,
                axis: "h",
                grid: 5,
                merge: 2,
            })
        );
        assert_eq!(
            MergedImageTokenLayout::from_patch_grid(6, 8, 0),
            Err(PositionError::ZeroMergeSize)
        );
        assert_eq!(
            MergedImageTokenLayout::from_merged_grid(0, 4),
            Err(PositionError::ZeroExtent { span: 0, axis: "h" })
        );
    }
}
