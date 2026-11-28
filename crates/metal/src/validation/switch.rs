//! The switch protocol: a validated candidate replaces the baseline at a
//! request boundary.
//!
//! # The rules
//!
//! **A swap takes effect at a request boundary.** A request is in flight from
//! the moment it begins to the moment it ends. A swap asked for while
//! requests are in flight is deferred and lands at the boundary that follows
//! the last of them.
//!
//! **An in-flight request keeps its handle.** The handle a request captured
//! when it started is the handle it keeps until it ends, even if a swap
//! lands in between. The handle is shared, so the old pipeline stays alive
//! for as long as the request that is using it.
//!
//! **A failed swap falls back.** Bringing the candidate up can fail. When it
//! does, the candidate is rolled back, the previous handle stays in place,
//! and the outcome says so.
//!
//! **Only a validated candidate can be swapped in.** The switcher takes a
//! `ValidatedCandidate`, and the only way to make one is to hand it a passing
//! gate verdict. A candidate that failed the gate has no path into the
//! switcher at all.

use std::sync::Arc;

use crate::validation::gate::ValidatedCandidate;
use crate::validation::key::ValidationKey;

/// The version of a pipeline handle.
///
/// The version only ever rises, so a reader can tell a newer handle from an
/// older one without comparing anything else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PipelineVersion(u64);

impl PipelineVersion {
    /// The version with the given number.
    pub fn new(number: u64) -> Self {
        Self(number)
    }

    /// The version's number.
    pub fn number(self) -> u64 {
        self.0
    }
}

/// The state a swap has to be able to bring up and to put back.
///
/// A candidate's `activate` may fail part way through, and `rollback` has to
/// leave the world as it was. The trait is what makes the fallback part of
/// the contract rather than a hope.
pub trait SwapState: Clone + Send + Sync {
    /// Bring the candidate up.
    ///
    /// # Errors
    ///
    /// Returns [`SwapError::ActivationFailed`] when the candidate could not be
    /// brought up. The switcher rolls the candidate back and keeps the
    /// previous handle.
    fn activate(&self) -> Result<(), SwapError>;

    /// Put back whatever `activate` changed.
    fn rollback(&self);
}

/// A versioned handle to a pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct VersionedHandle<T> {
    version: PipelineVersion,
    key: ValidationKey,
    state: Arc<T>,
}

impl<T> VersionedHandle<T> {
    /// A handle with a version, a key and the state it names.
    pub fn new(version: PipelineVersion, key: ValidationKey, state: T) -> Self {
        Self {
            version,
            key,
            state: Arc::new(state),
        }
    }

    /// The handle's version.
    pub fn version(&self) -> PipelineVersion {
        self.version
    }

    /// The key of the pipeline the handle names.
    pub fn key(&self) -> &ValidationKey {
        &self.key
    }

    /// The state the handle names.
    pub fn state(&self) -> &Arc<T> {
        &self.state
    }
}

/// Why a candidate could not be brought up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwapError {
    /// The candidate could not be brought up.
    ActivationFailed(String),
}

impl std::fmt::Display for SwapError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ActivationFailed(detail) => {
                write!(formatter, "the candidate could not be brought up: {detail}")
            }
        }
    }
}

impl std::error::Error for SwapError {}

/// What a swap did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwapOutcome {
    /// The candidate is now the current handle.
    Applied {
        /// The version that took effect.
        version: PipelineVersion,
    },
    /// The swap is waiting for the requests that are in flight to finish.
    Deferred {
        /// The version that will take effect at the next boundary.
        version: PipelineVersion,
    },
    /// The swap did not happen and the previous handle is still in place.
    Failed {
        /// Why it did not happen.
        reason: String,
    },
}

impl SwapOutcome {
    /// Whether the candidate is now the current handle.
    pub fn is_applied(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }

    /// Whether the swap is waiting for a boundary.
    pub fn is_deferred(&self) -> bool {
        matches!(self, Self::Deferred { .. })
    }
}

/// The handle a request captured when it began.
///
/// The guard holds the handle, so the handle stays alive for as long as the
/// request does, whatever happens to the switcher in the meantime.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestGuard<T> {
    handle: VersionedHandle<T>,
}

impl<T> RequestGuard<T> {
    /// The handle this request is using.
    pub fn handle(&self) -> &VersionedHandle<T> {
        &self.handle
    }
}

/// The switcher: it holds the current handle and applies swaps at boundaries.
#[derive(Debug)]
pub struct Switcher<T> {
    current: VersionedHandle<T>,
    next_version: u64,
    in_flight: usize,
    pending: Option<(VersionedHandle<T>, Option<ValidatedCandidate>)>,
}

impl<T: SwapState> Switcher<T> {
    /// A switcher holding one handle.
    pub fn new(handle: VersionedHandle<T>) -> Self {
        let next_version = handle.version().number() + 1;
        Self {
            current: handle,
            next_version,
            in_flight: 0,
            pending: None,
        }
    }

    /// The handle that is in force.
    pub fn current(&self) -> &VersionedHandle<T> {
        &self.current
    }

    /// How many requests are in flight.
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Whether a swap is waiting for a boundary.
    pub fn has_pending_swap(&self) -> bool {
        self.pending.is_some()
    }

    /// Begin a request and capture the handle it will use.
    ///
    /// The captured handle is the one in force now, and it stays the
    /// request's handle until the request ends.
    pub fn begin_request(&mut self) -> RequestGuard<T> {
        self.in_flight += 1;
        RequestGuard {
            handle: self.current.clone(),
        }
    }

    /// End a request.
    ///
    /// When the last in-flight request ends, that is a request boundary, and
    /// a swap that was waiting for one is applied there. The outcome is the
    /// swap's outcome, or `None` when nothing was waiting.
    pub fn end_request(&mut self, _guard: RequestGuard<T>) -> Option<SwapOutcome> {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.apply_pending()
    }

    /// Apply a swap that was waiting for a boundary.
    ///
    /// This is the explicit boundary hook. It applies the pending swap only
    /// when no request is in flight, so a caller with its own boundary
    /// notion can use it without the ordering being left to chance.
    pub fn apply_pending(&mut self) -> Option<SwapOutcome> {
        if self.in_flight != 0 {
            return None;
        }
        let (handle, _) = self.pending.take()?;
        Some(self.commit(handle))
    }

    /// Ask for a swap to a validated candidate.
    ///
    /// The swap takes effect at a request boundary. When a request is in
    /// flight the swap waits for the boundary that follows the last of them.
    pub fn request_swap(&mut self, candidate: ValidatedCandidate, state: T) -> SwapOutcome {
        let version = PipelineVersion::new(self.next_version);
        self.next_version += 1;
        let handle = VersionedHandle::new(version, candidate.key().clone(), state);

        if self.in_flight != 0 {
            self.pending = Some((handle, Some(candidate)));
            return SwapOutcome::Deferred { version };
        }

        self.commit(handle)
    }

    /// Apply a swap now.
    ///
    /// The candidate is brought up first. If that fails the candidate is
    /// rolled back and the previous handle stays in place.
    fn commit(&mut self, handle: VersionedHandle<T>) -> SwapOutcome {
        match handle.state.activate() {
            Ok(()) => {
                self.current = handle;
                SwapOutcome::Applied {
                    version: self.current.version(),
                }
            }
            Err(error) => {
                handle.state.rollback();
                SwapOutcome::Failed {
                    reason: error.to_string(),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::GpuFamily;
    use crate::validation::key::{CandidateIdentity, CandidateOptions, SdkIdentity};
    use crate::validation::stateful::StateLayout;
    use crate::validation::types::KernelShape;
    use std::sync::Mutex;

    #[derive(Debug, Clone)]
    struct FakeState {
        name: String,
        live: Arc<Mutex<Vec<String>>>,
        fails: bool,
    }

    impl SwapState for FakeState {
        fn activate(&self) -> Result<(), SwapError> {
            if self.fails {
                return Err(SwapError::ActivationFailed(self.name.clone()));
            }
            self.live
                .lock()
                .expect("the lock is free")
                .push(self.name.clone());
            Ok(())
        }

        fn rollback(&self) {
            let mut live = self.live.lock().expect("the lock is free");
            if let Some(position) = live.iter().rposition(|entry| entry == &self.name) {
                live.remove(position);
            }
        }
    }

    fn key(name: &str) -> ValidationKey {
        ValidationKey::new(
            CandidateIdentity::new(
                name,
                "digest",
                "scale_add",
                CandidateOptions::new(),
                vec![KernelShape::new(1, 4, 4)],
                vec![],
                vec![],
            ),
            GpuFamily::Metal4,
            "Test Device",
            SdkIdentity::new("macosx", "15.5"),
            "24A335",
            StateLayout::none(),
        )
    }

    fn validated(name: &str) -> ValidatedCandidate {
        let verdict = crate::validation::gate::GateVerdict {
            verdict: crate::validation::equivalence::Verdict::Pass,
            candidate: name.to_owned(),
            stages: vec![],
            failures: vec![],
            elapsed: std::time::Duration::ZERO,
        };
        ValidatedCandidate::from_verdict(&verdict, key(name)).expect("the verdict is a pass")
    }

    fn state(name: &str, live: &Arc<Mutex<Vec<String>>>, fails: bool) -> FakeState {
        FakeState {
            name: name.to_owned(),
            live: live.clone(),
            fails,
        }
    }

    #[test]
    fn a_swap_with_no_request_in_flight_takes_effect_at_once() {
        let live = Arc::new(Mutex::new(Vec::new()));
        let mut switcher = Switcher::new(VersionedHandle::new(
            PipelineVersion::new(1),
            key("base"),
            state("base", &live, false),
        ));
        let outcome =
            switcher.request_swap(validated("candidate"), state("candidate", &live, false));
        assert!(outcome.is_applied());
        assert_eq!(switcher.current().version(), PipelineVersion::new(2));
        assert_eq!(
            live.lock().expect("the lock is free").as_slice(),
            &["candidate"]
        );
    }

    #[test]
    fn a_swap_during_a_request_is_deferred_to_the_boundary() {
        let live = Arc::new(Mutex::new(Vec::new()));
        let mut switcher = Switcher::new(VersionedHandle::new(
            PipelineVersion::new(1),
            key("base"),
            state("base", &live, false),
        ));
        let guard = switcher.begin_request();
        let outcome =
            switcher.request_swap(validated("candidate"), state("candidate", &live, false));
        assert!(outcome.is_deferred());
        assert_eq!(switcher.current().version(), PipelineVersion::new(1));

        let applied = switcher
            .end_request(guard)
            .expect("the boundary applied the swap");
        assert!(applied.is_applied());
        assert_eq!(switcher.current().version(), PipelineVersion::new(2));
    }

    #[test]
    fn an_in_flight_request_keeps_the_handle_it_started_with() {
        let live = Arc::new(Mutex::new(Vec::new()));
        let mut switcher = Switcher::new(VersionedHandle::new(
            PipelineVersion::new(1),
            key("base"),
            state("base", &live, false),
        ));
        let guard = switcher.begin_request();
        switcher.request_swap(validated("candidate"), state("candidate", &live, false));
        // The swap cannot land while the request is running.
        assert!(switcher.apply_pending().is_none());
        assert_eq!(switcher.current().version(), PipelineVersion::new(1));

        let applied = switcher
            .end_request(guard.clone())
            .expect("the boundary applied the swap");
        assert!(applied.is_applied());
        assert_eq!(guard.handle().version(), PipelineVersion::new(1));
        assert_eq!(switcher.current().version(), PipelineVersion::new(2));
    }

    #[test]
    fn a_failed_swap_falls_back_and_rolls_the_candidate_back() {
        let live = Arc::new(Mutex::new(Vec::new()));
        let mut switcher = Switcher::new(VersionedHandle::new(
            PipelineVersion::new(1),
            key("base"),
            state("base", &live, false),
        ));
        let outcome =
            switcher.request_swap(validated("candidate"), state("candidate", &live, true));
        assert!(matches!(outcome, SwapOutcome::Failed { .. }));
        assert_eq!(switcher.current().version(), PipelineVersion::new(1));
        assert!(live.lock().expect("the lock is free").is_empty());
    }
}
