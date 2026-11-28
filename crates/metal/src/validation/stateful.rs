//! The state a stateful kernel keeps, and the contract around it.
//!
//! Two of the gate's checks live here.
//!
//! **The layout.** A state buffer is not just bytes: it is a number of pages,
//! a number of slots per page, an element type and, for a quantized layout, a
//! group size. A candidate whose state layout differs from the baseline's is
//! not compatible with it, so the layout is part of the cache key and a
//! different layout lands in a different namespace.
//!
//! **The transaction.** A verification run reads the state and writes it back.
//! Running the verification twice must therefore not double-write: the run
//! restores the state it found before it returns. The ledger records what the
//! state looked like before the first run and after every run, so a
//! double-write is a fact the ledger can state rather than a suspicion.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::validation::types::KernelDtype;

/// The layout of a state buffer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateLayout {
    pages: usize,
    slots: usize,
    element_bytes: usize,
    dtype: KernelDtype,
    group_size: usize,
}

impl StateLayout {
    /// The layout of a buffer with no state at all.
    ///
    /// An operator that keeps no state has one of these, so "the layout is
    /// empty" is a stated fact rather than an absent one.
    pub fn none() -> Self {
        Self {
            pages: 0,
            slots: 0,
            element_bytes: 0,
            dtype: KernelDtype::F32,
            group_size: 0,
        }
    }

    /// A layout with `pages` pages of `slots` elements each.
    pub fn new(
        pages: usize,
        slots: usize,
        element_bytes: usize,
        dtype: KernelDtype,
        group_size: usize,
    ) -> Self {
        Self {
            pages,
            slots,
            element_bytes,
            dtype,
            group_size,
        }
    }

    /// How many pages the state holds.
    pub fn pages(&self) -> usize {
        self.pages
    }

    /// How many elements one page holds.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// How many bytes one element occupies.
    pub fn element_bytes(&self) -> usize {
        self.element_bytes
    }

    /// The element type the state holds.
    pub fn dtype(&self) -> KernelDtype {
        self.dtype
    }

    /// The quantization group the state is laid out in, or zero.
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// How many elements the whole state holds.
    pub fn element_count(&self) -> usize {
        self.pages * self.slots
    }

    /// How many bytes the whole state holds.
    pub fn byte_len(&self) -> usize {
        self.element_count() * self.element_bytes
    }

    /// Whether the layout holds no state.
    pub fn is_empty(&self) -> bool {
        self.pages == 0 || self.slots == 0
    }

    /// Whether two layouts can hold each other's state.
    ///
    /// Two layouts are compatible when they agree on every field. A candidate
    /// whose layout is not compatible with the baseline's cannot share a
    /// compiled pipeline or a cache namespace with it.
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        self == other
    }

    /// The canonical encoding of this layout.
    ///
    /// Every field is written as its byte length, a colon, then its value, so
    /// no two different layouts can produce the same string by moving a
    /// delimiter from one field into the next.
    pub fn namespace(&self) -> String {
        let fields = [
            self.pages.to_string(),
            self.slots.to_string(),
            self.element_bytes.to_string(),
            self.dtype.name().to_owned(),
            self.group_size.to_string(),
        ];

        let mut encoding = String::new();
        for field in &fields {
            encoding.push_str(&field.len().to_string());
            encoding.push(':');
            encoding.push_str(field);
            encoding.push(' ');
        }
        encoding.pop();
        encoding
    }
}

/// A snapshot of a state buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSnapshot {
    values: Vec<f32>,
}

impl StateSnapshot {
    /// A snapshot of `values`.
    pub fn capture(values: &[f32]) -> Self {
        Self {
            values: values.to_vec(),
        }
    }

    /// The captured values.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// How many values the snapshot holds.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the snapshot holds nothing.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Whether `values` holds exactly what the snapshot holds.
    ///
    /// The comparison is over the bit patterns, not the magnitudes, so a
    /// negative zero is not the same state as a positive zero and two NaNs
    /// with different payloads are not the same state either.
    pub fn matches(&self, values: &[f32]) -> bool {
        if self.values.len() != values.len() {
            return false;
        }
        self.values
            .iter()
            .zip(values.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
    }

    /// Put the captured values back into `values`.
    ///
    /// # Errors
    ///
    /// Returns [`StateError::LengthMismatch`] when `values` is not the buffer
    /// the snapshot was taken from. A restore that silently wrote a prefix
    /// would leave the rest of the state as the run left it, which is the
    /// double-write this check exists to prevent.
    pub fn restore(&self, values: &mut [f32]) -> Result<(), StateError> {
        if values.len() != self.values.len() {
            return Err(StateError::LengthMismatch {
                expected: self.values.len(),
                found: values.len(),
            });
        }
        values.copy_from_slice(&self.values);
        Ok(())
    }
}

/// The ledger of a verification's effect on the state.
///
/// The ledger is opened before the first run and records the state after
/// every run. A second run that starts from a restored state produces the
/// state the first run produced; a second run that starts from the state the
/// first run left produces something else, and the ledger says so.
#[derive(Debug, Clone)]
pub struct StateLedger {
    layout: StateLayout,
    before: StateSnapshot,
    runs: Vec<StateSnapshot>,
}

impl StateLedger {
    /// Open a ledger over the state a verification is about to use.
    pub fn begin(layout: StateLayout, values: &[f32]) -> Self {
        Self {
            layout,
            before: StateSnapshot::capture(values),
            runs: Vec::new(),
        }
    }

    /// The layout this ledger covers.
    pub fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// The state as it was before the first run.
    pub fn before(&self) -> &StateSnapshot {
        &self.before
    }

    /// Record the state after a run.
    pub fn record(&mut self, values: &[f32]) {
        self.runs.push(StateSnapshot::capture(values));
    }

    /// How many runs have been recorded.
    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    /// Whether every run after the first produced the state the first produced.
    ///
    /// A ledger with fewer than two runs is trivially stable.
    pub fn is_stable(&self) -> bool {
        let Some(first) = self.runs.first() else {
            return true;
        };
        self.runs.iter().all(|run| run.matches(first.values()))
    }

    /// Whether the verification double-wrote the state.
    ///
    /// The answer is only meaningful once two runs have been recorded. One run
    /// cannot double-write, so the answer is false until then.
    pub fn double_wrote(&self) -> bool {
        self.runs.len() >= 2 && !self.is_stable()
    }

    /// Whether the state is back where the verification found it.
    pub fn is_restored(&self) -> bool {
        self.before
            .matches(self.runs.last().map(StateSnapshot::values).unwrap_or(&[]))
    }
}

/// Check that a state address lies inside the state buffer.
///
/// # Errors
///
/// Returns [`StateError::OutOfBounds`] when the range overflows its offset
/// sum or runs past the end of the buffer, and [`StateError::Misaligned`]
/// when the address does not fall on a quantization group boundary. An
/// overflowing sum is refused for its own sake: a wrapped sum is small enough
/// to pass a bounds test and still point outside the buffer.
pub fn check_state_range(
    offset: usize,
    len: usize,
    capacity: usize,
    group_size: usize,
) -> Result<(), StateError> {
    let Some(end) = offset.checked_add(len) else {
        return Err(StateError::OutOfBounds {
            offset,
            len,
            capacity,
        });
    };
    if end > capacity {
        return Err(StateError::OutOfBounds {
            offset,
            len,
            capacity,
        });
    }
    if group_size > 0 && !offset.is_multiple_of(group_size) {
        return Err(StateError::Misaligned { offset, group_size });
    }
    Ok(())
}

/// Why a state operation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateError {
    /// The address leaves the state buffer.
    OutOfBounds {
        /// The first byte the range covers.
        offset: usize,
        /// How many bytes the range covers.
        len: usize,
        /// How many bytes the buffer holds.
        capacity: usize,
    },
    /// The address does not fall on a quantization group boundary.
    Misaligned {
        /// The address that was refused.
        offset: usize,
        /// The group size the layout requires.
        group_size: usize,
    },
    /// The buffer is not the one the snapshot was taken from.
    LengthMismatch {
        /// How many elements the snapshot holds.
        expected: usize,
        /// How many elements the buffer holds.
        found: usize,
    },
}

impl fmt::Display for StateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds {
                offset,
                len,
                capacity,
            } => write!(
                formatter,
                "the state range starting at {offset} and running {len} bytes leaves a \
                 buffer of {capacity} bytes"
            ),
            Self::Misaligned { offset, group_size } => write!(
                formatter,
                "the state address {offset} does not fall on a group of {group_size}"
            ),
            Self::LengthMismatch { expected, found } => write!(
                formatter,
                "the state buffer holds {found} elements but {expected} were expected"
            ),
        }
    }
}

impl std::error::Error for StateError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_inside_the_buffer_is_accepted() {
        assert!(check_state_range(8, 16, 64, 0).is_ok());
    }

    #[test]
    fn a_range_past_the_buffer_is_refused() {
        assert_eq!(
            check_state_range(56, 16, 64, 0),
            Err(StateError::OutOfBounds {
                offset: 56,
                len: 16,
                capacity: 64
            })
        );
    }

    #[test]
    fn an_overflowing_range_is_refused() {
        assert!(check_state_range(usize::MAX, 2, 64, 0).is_err());
    }

    #[test]
    fn an_address_off_the_group_boundary_is_refused() {
        assert_eq!(
            check_state_range(8, 16, 64, 64),
            Err(StateError::Misaligned {
                offset: 8,
                group_size: 64
            })
        );
    }

    #[test]
    fn two_layouts_differ_in_their_namespace() {
        let one = StateLayout::new(3, 16, 4, KernelDtype::F32, 0);
        let other = StateLayout::new(3, 32, 4, KernelDtype::F32, 0);
        assert_ne!(one.namespace(), other.namespace());
        assert!(!one.is_compatible_with(&other));
    }

    #[test]
    fn a_snapshot_restores_the_bits_it_took() {
        let values = vec![0.0, -0.0, f32::NAN];
        let snapshot = StateSnapshot::capture(&values);
        let mut target = vec![1.0, 1.0, 1.0];
        snapshot.restore(&mut target).expect("the lengths agree");
        assert!(snapshot.matches(&target));
    }
}
