//! The M-RoPE frequency selector and the axis counts it implies.
//!
//! A rotary frequency dimension is partitioned into three axes — temporal,
//! height and width — and each frequency index is assigned to exactly one of
//! them. The assignment is a **selector**: a vector of length `freq_dim` whose
//! entries are axis indices. The rotary implementation takes each row's
//! `[t, h, w]` position with `mx.take(position_ids, position_selector)` and
//! multiplies by the frequency, so this vector is the whole contract between
//! the position table and the rotary kernels.
//!
//! Two facts about the reference are load-bearing and easy to get wrong.
//!
//! **Axis 0 is the default, not a section.** The reference starts from an
//! all-zero vector and only *writes* axes 1 and 2. `mrope_section[0]` is never
//! read by the selector, so the temporal axis is every frequency the other two
//! axes do not claim — its count is a consequence, not an input.
//!
//! **The axes are interleaved, not chunked.** Axis 1 is written at indices
//! `1, 4, 7, …` and axis 2 at `2, 5, 8, …`, each bounded by *its own* section
//! count times three and clipped to `freq_dim`. The two lattices are disjoint
//! because one is `≡ 1 (mod 3)` and the other `≡ 2 (mod 3)`, so no frequency is
//! ever claimed twice.
//!
//! This is why `[11, 11, 10]` at 32 is a **weak** fixture: for that section the
//! answer coincides with the naive `index % 3`, so an implementation that
//! ignores the sections entirely passes it. `[16, 8, 8]` at 32 does not
//! coincide, and is what actually pins the semantics. Both are asserted.

use std::fmt;

/// The number of rotary axes: temporal, height and width.
pub const AXES: usize = 3;

/// Longest selector this crate will build.
///
/// A rotary frequency dimension is `head_dim / 2`, so a real checkpoint lands
/// in the low hundreds. The limit exists so a malformed section sum is refused
/// by name **before** a `freq_dim` taken from untrusted configuration can ask
/// for a gigabyte-scale vector. It is checked before any allocation.
pub const MAX_SELECTOR_LEN: usize = 65_536;

/// Why an interleaved selector could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MropeError {
    /// The section list does not hold one count per axis.
    SectionCount {
        /// Axes a selector needs.
        expected: usize,
        /// Sections the caller supplied.
        found: usize,
    },
    /// The sections do not partition `freq_dim`.
    SectionSum {
        /// `freq_dim`, the sum the sections must reach.
        expected: u32,
        /// What the sections add up to.
        found: u64,
    },
    /// A section count is too large to multiply by three without wrapping.
    SectionOverflow {
        /// Which axis carried the count.
        axis: usize,
        /// The count that would not fit.
        section: u32,
    },
    /// The selector's own axis counts disagree with the sections asked for.
    ///
    /// A section sum that reaches `freq_dim` is necessary but not sufficient.
    /// The two axes the reference writes are bounded by their own counts and
    /// clipped to `freq_dim`, so some section lists cannot be realised at all —
    /// `[0, 32, 0]` at 32 produces `[21, 11, 0]`, not `[0, 32, 0]`. Reporting
    /// that as a selector would hand the rotary kernels a layout the
    /// configuration never asked for, so it is refused by name.
    SectionCounts {
        /// The lowest axis whose realised count differs from the request.
        axis: usize,
        /// The count the caller asked for.
        expected: u32,
        /// The count the reference algorithm actually produces.
        actual: u32,
    },
    /// `freq_dim` is beyond [`MAX_SELECTOR_LEN`].
    FrequencyDimTooLarge {
        /// The requested length.
        freq_dim: u32,
        /// The ceiling.
        limit: usize,
    },
}

impl fmt::Display for MropeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SectionCount { expected, found } => {
                write!(f, "mrope needs {expected} sections, found {found}")
            }
            Self::SectionSum { expected, found } => {
                write!(f, "mrope sections sum to {found}, expected {expected}")
            }
            Self::SectionOverflow { axis, section } => write!(
                f,
                "mrope section {axis} of {section} overflows when scaled by three"
            ),
            Self::SectionCounts {
                axis,
                expected,
                actual,
            } => write!(
                f,
                "mrope section {axis} asks for {expected} frequencies but the \
                 interleaved layout gives it {actual}"
            ),
            Self::FrequencyDimTooLarge { freq_dim, limit } => {
                write!(f, "freq_dim {freq_dim} exceeds the limit {limit}")
            }
        }
    }
}

impl std::error::Error for MropeError {}

/// Builds the interleaved selector the reference's
/// `_interleaved_position_selector` produces.
///
/// `mrope_section` carries one count per axis and must sum to `freq_dim`. See
/// the module docs for why the sum is checked even though the reference does not
/// check it: the reference trusts a configuration this crate is asked not to.
pub fn interleaved_position_selector(
    mrope_section: &[u32],
    freq_dim: u32,
) -> Result<Vec<u8>, MropeError> {
    if mrope_section.len() != AXES {
        return Err(MropeError::SectionCount {
            expected: AXES,
            found: mrope_section.len(),
        });
    }
    let sum = mrope_section
        .iter()
        .try_fold(0u64, |acc, value| acc.checked_add(u64::from(*value)));
    let Some(sum) = sum else {
        // Four sections cannot overflow u64, so only a caller that widened the
        // slice type could reach this; refuse rather than wrap either way.
        return Err(MropeError::SectionSum {
            expected: freq_dim,
            found: u64::MAX,
        });
    };
    if sum != u64::from(freq_dim) {
        return Err(MropeError::SectionSum {
            expected: freq_dim,
            found: sum,
        });
    }
    // Each non-default axis owns a stride-3 lattice starting at its own offset,
    // bounded by its own section count times three and clipped to `freq_dim`.
    // The bound is computed with checked arithmetic, and before any allocation,
    // so a section that would wrap is refused by name instead of silently
    // selecting the wrong frequencies.
    let mut bounds = [(0u32, 1usize); AXES - 1];
    for (slot, (_offset, dim)) in [(1u32, 1usize), (2u32, 2usize)].iter().enumerate() {
        let scaled = mrope_section[*dim].checked_mul(3);
        let Some(scaled) = scaled else {
            return Err(MropeError::SectionOverflow {
                axis: *dim,
                section: mrope_section[*dim],
            });
        };
        bounds[slot] = (scaled.min(freq_dim), *dim);
    }

    let length = usize::try_from(freq_dim).map_err(|_| MropeError::FrequencyDimTooLarge {
        freq_dim,
        limit: MAX_SELECTOR_LEN,
    })?;
    if length > MAX_SELECTOR_LEN {
        return Err(MropeError::FrequencyDimTooLarge {
            freq_dim,
            limit: MAX_SELECTOR_LEN,
        });
    }

    let mut selector = vec![0u8; length];
    for ((bound, dim), offset) in bounds.iter().zip([1u32, 2u32]) {
        let mut index = offset;
        while index < *bound {
            selector[index as usize] = *dim as u8;
            index += 3;
        }
    }

    // A section sum that reaches `freq_dim` is necessary but not sufficient.
    // The two written axes are bounded by their own counts and clipped to
    // `freq_dim`, so some section lists sum correctly and still cannot be
    // realised. Returning one anyway would hand the rotary kernels a layout the
    // configuration never asked for, so the realised counts are checked against
    // what was asked and the lowest mismatch is refused by name.
    let mut counts = [0u32; AXES];
    for axis in &selector {
        counts[*axis as usize] += 1;
    }
    for (axis, actual) in counts.iter().enumerate() {
        if *actual != mrope_section[axis] {
            return Err(MropeError::SectionCounts {
                axis,
                expected: mrope_section[axis],
                actual: *actual,
            });
        }
    }
    Ok(selector)
}

/// How many frequencies each axis claims in a selector.
///
/// Every entry must name a real axis; anything else is a caller error rather
/// than a frequency this crate would silently drop from the count.
pub fn axis_counts(selector: &[u8]) -> Result<[u32; AXES], MropeError> {
    let mut counts = [0u32; AXES];
    for axis in selector {
        let axis = *axis as usize;
        if axis >= AXES {
            return Err(MropeError::SectionCount {
                expected: AXES,
                found: axis + 1,
            });
        }
        counts[axis] = counts[axis].checked_add(1).ok_or(MropeError::SectionSum {
            expected: selector.len() as u32,
            found: u64::MAX,
        })?;
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The target checkpoint's own sections at its own frequency dimension,
    /// executed against the pinned reference. T1 parses both.
    const TARGET_SECTIONS: [u32; AXES] = [11, 11, 10];
    const TARGET_FREQ_DIM: u32 = 32;

    /// The pinned reference's own output for `TARGET_SECTIONS`.
    ///
    /// Transcribed from `mlx_vlm/models/rope_utils.py`
    /// `_interleaved_position_selector`, executed at
    /// `fb4b1e2f340249ca2ff17ba2e70e61049d6d4d33` and recorded in the
    /// coordinator's `REFERENCE.json`. The tolerance is exact equality: this is
    /// a pure index computation with no arithmetic to approximate.
    const TARGET_SELECTOR: [u8; 32] = [
        0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
        0, 1,
    ];

    /// A section set the naive `index % 3` does **not** reproduce.
    ///
    /// Axis 1 claims indices `1, 4, …, 22` and axis 2 claims `2, 5, …, 23`, so
    /// the last eight frequencies are axis 0. A global cycle would put a 1 at
    /// index 25. This is the fixture that distinguishes the real selector from a
    /// naive one; `[11, 11, 10]` alone cannot.
    const LAYOUT_SECTIONS: [u32; AXES] = [16, 8, 8];

    /// The pinned reference's output for `LAYOUT_SECTIONS`.
    const LAYOUT_SELECTOR: [u8; 32] = [
        0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0,
        0, 0,
    ];

    #[test]
    fn the_target_selector_matches_the_pinned_reference_exactly() {
        let selector =
            interleaved_position_selector(&TARGET_SECTIONS, TARGET_FREQ_DIM).expect("selector");
        assert_eq!(selector, TARGET_SELECTOR.to_vec());
    }

    #[test]
    fn the_target_axis_counts_are_exactly_11_11_10() {
        let selector =
            interleaved_position_selector(&TARGET_SECTIONS, TARGET_FREQ_DIM).expect("selector");
        assert_eq!(axis_counts(&selector).expect("counts"), [11, 11, 10]);
    }

    #[test]
    fn a_non_cyclic_section_layout_matches_the_pinned_reference() {
        let selector =
            interleaved_position_selector(&LAYOUT_SECTIONS, TARGET_FREQ_DIM).expect("selector");
        assert_eq!(selector, LAYOUT_SELECTOR.to_vec());
        assert_eq!(axis_counts(&selector).expect("counts"), [16, 8, 8]);
    }

    /// The two fixtures together rule out the naive cycle. Asserted directly so
    /// the reason the second fixture exists is not lost with it.
    #[test]
    fn only_the_non_cyclic_fixture_separates_the_real_selector_from_a_naive_cycle() {
        let naive: Vec<u8> = (0..TARGET_FREQ_DIM)
            .map(|index| (index % 3) as u8)
            .collect();
        let real =
            interleaved_position_selector(&TARGET_SECTIONS, TARGET_FREQ_DIM).expect("selector");
        assert_eq!(
            naive, real,
            "for [11, 11, 10] a naive index % 3 cycle agrees with the reference, \
             which is exactly why this fixture alone is insufficient"
        );

        let naive: Vec<u8> = (0..TARGET_FREQ_DIM)
            .map(|index| (index % 3) as u8)
            .collect();
        let real =
            interleaved_position_selector(&LAYOUT_SECTIONS, TARGET_FREQ_DIM).expect("selector");
        assert_ne!(
            naive, real,
            "for [16, 8, 8] the naive cycle differs, so this fixture does pin the semantics"
        );
    }

    #[test]
    fn a_wrong_section_count_is_refused_by_name() {
        let error = interleaved_position_selector(&[11, 11], TARGET_FREQ_DIM)
            .expect_err("two sections is not three axes");
        assert_eq!(
            error,
            MropeError::SectionCount {
                expected: 3,
                found: 2
            }
        );
        assert!(
            error.to_string().contains("needs 3 sections, found 2"),
            "the message must name both counts: {error}"
        );
    }

    #[test]
    fn a_section_sum_that_does_not_reach_the_frequency_dimension_is_refused() {
        let error = interleaved_position_selector(&[11, 11, 11], TARGET_FREQ_DIM)
            .expect_err("33 sections cannot partition 32 frequencies");
        assert_eq!(
            error,
            MropeError::SectionSum {
                expected: 32,
                found: 33
            }
        );
    }

    #[test]
    fn a_section_that_would_overflow_is_refused_rather_than_wrapping() {
        // The sections sum to `u32::MAX`, so the sum check passes, and the
        // middle section is one past the point where scaling by three wraps.
        // The bounds are computed before any allocation, so nothing large is
        // built for an input this size.
        let section = u32::MAX / 3 + 1;
        let sections = [u32::MAX - section - 1, section, 1];
        let error = interleaved_position_selector(&sections, u32::MAX)
            .expect_err("scaling by three would wrap");
        assert_eq!(
            error,
            MropeError::SectionOverflow { axis: 1, section },
            "the offending axis and count must both be named"
        );
    }

    #[test]
    fn a_frequency_dimension_beyond_the_limit_is_refused_before_allocating() {
        let huge = u32::try_from(MAX_SELECTOR_LEN).expect("limit fits") + 1;
        // Sections sum to `huge` so the sum check passes and the capacity check
        // is what refuses. Nothing is allocated for a value this size.
        let error = interleaved_position_selector(&[huge, 0, 0], huge)
            .expect_err("a gigabyte selector is not built");
        assert_eq!(
            error,
            MropeError::FrequencyDimTooLarge {
                freq_dim: huge,
                limit: MAX_SELECTOR_LEN
            }
        );
    }

    /// Every legal section list partitions the frequencies with no gap.
    ///
    /// `[1, 1, 30]` was previously in this list and has been **removed**: it
    /// sums to 32 and so passed the sum check, but axis 2's stride-3 lattice is
    /// clipped to `freq_dim` and yields ten frequencies where thirty were asked
    /// for, so the layout the reference produces is `[21, 1, 10]`. Treating that
    /// as a valid selector would have handed the rotary kernels a partition the
    /// configuration never requested. It is now refused by name, which is what
    /// `a_section_list_the_interleaved_layout_cannot_realise_is_refused` pins.
    #[test]
    fn every_frequency_is_claimed_exactly_once() {
        for sections in [TARGET_SECTIONS, LAYOUT_SECTIONS, [30, 1, 1], [12, 10, 10]] {
            let selector =
                interleaved_position_selector(&sections, TARGET_FREQ_DIM).expect("selector");
            assert_eq!(selector.len(), TARGET_FREQ_DIM as usize);
            let counts = axis_counts(&selector).expect("counts");
            assert_eq!(
                counts, sections,
                "sections {sections:?} must be realised exactly, not approximately"
            );
            assert_eq!(
                u64::from(counts[0]) + u64::from(counts[1]) + u64::from(counts[2]),
                u64::from(TARGET_FREQ_DIM),
                "sections {sections:?} left a frequency unclaimed"
            );
        }
    }

    /// Axis 0 is a leftover, not a section. The temporal count is never read by
    /// the selector, so it can only be whatever the other two axes do not
    /// claim, and the sum check is what makes that observable: a caller cannot
    /// vary axis 0 on its own without changing the total.
    #[test]
    fn axis_zero_is_every_frequency_the_other_axes_do_not_claim() {
        // `[30, 1, 1]`: each written axis takes one frequency and axis 0 keeps
        // the remaining thirty.
        let sections = [30u32, 1, 1];
        let selector = interleaved_position_selector(&sections, TARGET_FREQ_DIM).expect("selector");
        let counts = axis_counts(&selector).expect("counts");
        assert_eq!(counts[1], 1);
        assert_eq!(counts[2], 1);
        assert_eq!(counts[0], 30);
        assert_eq!(
            u64::from(counts[0]) + u64::from(counts[1]) + u64::from(counts[2]),
            u64::from(TARGET_FREQ_DIM),
            "axis 0 must be exactly the remainder"
        );
    }

    /// A section list that does not reach `freq_dim` is refused, so a caller
    /// cannot shrink axis 0 by under-reporting the temporal section.
    #[test]
    fn sections_that_do_not_reach_the_frequency_dimension_are_refused() {
        let error = interleaved_position_selector(&[0, 4, 4], TARGET_FREQ_DIM)
            .expect_err("a sum of eight cannot partition thirty-two");
        assert_eq!(
            error,
            MropeError::SectionSum {
                expected: 32,
                found: 8
            }
        );
    }
    /// A section sum that reaches `freq_dim` is necessary but not sufficient.
    /// These two lists cannot be realised by the interleaved layout, so the
    /// selector must refuse them by name rather than return a layout the
    /// configuration never asked for.
    #[test]
    fn a_section_list_the_interleaved_layout_cannot_realise_is_refused() {
        // Axis 1 claims `1, 4, 7, ...` and axis 2 claims `2, 5, 8, ...`, each
        // clipped to `freq_dim`. For `[0, 32, 0]` at 32 the reference produces
        // `[21, 11, 0]`: axis 1 can only take eleven of the stride-3 lattice and
        // axis 0 keeps the twenty-one it leaves behind.
        let error = interleaved_position_selector(&[0, 32, 0], 32).expect_err("unrealisable");
        assert_eq!(
            error,
            MropeError::SectionCounts {
                axis: 0,
                expected: 0,
                actual: 21
            },
            "the lowest mismatching axis must be named with both counts"
        );

        // `[1, 1, 30]` sums to 32 and passes the sum check, yet axis 2's
        // lattice stops at 30 and yields ten, leaving axis 0 with twenty-one.
        let error = interleaved_position_selector(&[1, 1, 30], 32).expect_err("unrealisable");
        assert_eq!(
            error,
            MropeError::SectionCounts {
                axis: 0,
                expected: 1,
                actual: 21
            }
        );
    }

    /// The refusal must survive to the message, naming the axis and both counts.
    #[test]
    fn an_unrealisable_section_list_names_its_axis_and_both_counts() {
        let error = interleaved_position_selector(&[0, 32, 0], 32).expect_err("unrealisable");
        let text = error.to_string();
        assert!(text.contains('0'), "the axis must be named: {text}");
        assert!(
            text.contains("21"),
            "the realised count must be named: {text}"
        );
    }
}
