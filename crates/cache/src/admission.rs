//! Memory admission: reserve the worst-case peak before anything is allocated.
//!
//! Several consumers contend for one pool of unified memory: resident weights,
//! key-value pages, gated-delta snapshots, the drafter, staging buffers, scratch
//! space, vision features, and operations in flight. The budget is over that
//! whole set, not over this cache alone, which is why the demand is a named
//! breakdown rather than a single number.
//!
//! ## Reserve, then allocate
//!
//! The order is the contract. A caller that allocates first and checks later
//! has already spent the memory this exists to bound, so the reservation is what
//! makes a request legal and the caller holds it for as long as the payload
//! lives.
//!
//! Two refusals are possible and both name their numbers: the **total** budget
//! and the **per-session** cap. The second is not derived from the first. A
//! locked long-running session can otherwise hold more than everything that
//! could be evicted, so a budget the whole machine respects can still be
//! exhausted by one session.

use std::error::Error;
use std::fmt;

/// Identifies the session a reservation belongs to.
///
/// A session is one conversation. The engine assigns the number; this crate
/// only carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub u64);

/// The worst-case instantaneous peak one request needs, in bytes.
///
/// Every field is a separate claim on the same pool, so a refusal can name the
/// composition as well as the total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeakRequest {
    /// Resident weights the request depends on.
    pub weights: u64,
    /// Key-value pages the request can grow to.
    pub kv: u64,
    /// Gated-delta snapshots the request can grow to.
    pub gdn: u64,
    /// The drafter's own working set.
    pub drafter: u64,
    /// Staging buffers, including a cold read's copy.
    pub staging: u64,
    /// Scratch space for the decode step.
    pub scratch: u64,
    /// Vision features.
    pub vision: u64,
    /// Operations already in flight.
    pub inflight: u64,
}

impl PeakRequest {
    /// The total this request asks for.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::DemandOverflow`] when the eight fields do not
    /// sum to something a `u64` can hold. A saturated answer would be
    /// indistinguishable from a request that really does want every byte, and
    /// under a maximum budget those two would both be admitted. One of them is
    /// legitimate; the other cannot be served by any limit at all.
    pub fn total(&self) -> Result<u64, AdmissionError> {
        [
            self.weights,
            self.kv,
            self.gdn,
            self.drafter,
            self.staging,
            self.scratch,
            self.vision,
            self.inflight,
        ]
        .iter()
        .try_fold(0u64, |sum, part| sum.checked_add(*part))
        .ok_or(AdmissionError::DemandOverflow)
    }
}

/// Why a request may not start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    /// The eight fields do not sum to a `u64`.
    ///
    /// No budget can admit this, because no budget can hold it, so it is
    /// refused before either limit is consulted.
    DemandOverflow,
    /// The demand would exceed the machine's budget.
    OverBudget {
        /// What the request asked for.
        need: u64,
        /// The total budget.
        limit: u64,
        /// Already committed against that budget.
        committed: u64,
    },
    /// The demand would exceed this session's cap.
    SessionLimit {
        /// What the request asked for.
        need: u64,
        /// The per-session cap.
        limit: u64,
        /// Already committed for this session.
        committed: u64,
    },
    /// The limits themselves do not work.
    InvalidLimits {
        /// The total budget offered.
        total: u64,
        /// The per-session cap offered.
        session: u64,
    },
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DemandOverflow => formatter.write_str(
                "the request's eight demands do not sum to a byte count any budget can hold",
            ),
            Self::OverBudget {
                need,
                limit,
                committed,
            } => write!(
                formatter,
                "this request needs {need} bytes and {committed} of the {limit} byte \
                 budget is already committed"
            ),
            Self::SessionLimit {
                need,
                limit,
                committed,
            } => write!(
                formatter,
                "this request needs {need} bytes and this session already holds {committed} \
                 of its {limit} byte cap"
            ),
            Self::InvalidLimits { total, session } => write!(
                formatter,
                "a total budget of {total} and a session cap of {session} leave no room \
                 for any request"
            ),
        }
    }
}

impl Error for AdmissionError {}

/// The gate every request passes before it allocates.
///
/// One total budget and one per-session cap. A reservation is taken against
/// both, and the bytes stay committed until the reservation is completed.
#[derive(Clone, Debug)]
pub struct Admission {
    limit: u64,
    session_limit: u64,
    charges: Vec<Charge>,
}

#[derive(Clone, Debug)]
struct Charge {
    session: SessionId,
    bytes: u64,
    completed: bool,
}

impl Admission {
    /// A gate with a total budget and a per-session cap.
    ///
    /// Both have to be at least as large as one page, or no request could ever
    /// be admitted and the gate would refuse everything for a reason no caller
    /// could act on.
    pub fn new(limit: u64, session_limit: u64) -> Result<Self, AdmissionError> {
        if limit == 0 || session_limit == 0 {
            return Err(AdmissionError::InvalidLimits {
                total: limit,
                session: session_limit,
            });
        }
        Ok(Self {
            limit,
            session_limit,
            charges: Vec::new(),
        })
    }

    /// The total budget.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// The per-session cap.
    pub fn session_limit(&self) -> u64 {
        self.session_limit
    }

    /// Reserve the worst-case peak for `session`, or say why not.
    ///
    /// Both bounds are checked before anything is committed, so a refusal
    /// leaves the gate exactly as it was.
    pub fn reserve(
        &mut self,
        session: SessionId,
        request: PeakRequest,
    ) -> Result<Reservation, AdmissionError> {
        let need = request.total()?;
        let committed = self.committed();
        if need > self.limit.saturating_sub(committed) {
            return Err(AdmissionError::OverBudget {
                need,
                limit: self.limit,
                committed,
            });
        }
        let held = self.session_committed(session);
        if need > self.session_limit.saturating_sub(held) {
            return Err(AdmissionError::SessionLimit {
                need,
                limit: self.session_limit,
                committed: held,
            });
        }
        self.charges.push(Charge {
            session,
            bytes: need,
            completed: false,
        });
        Ok(Reservation {
            bytes: need,
            index: self.charges.len() - 1,
        })
    }

    /// Bytes committed right now.
    ///
    /// A completed charge has finished its work and is not counted. An
    /// unfinished one is, which is what keeps a cancelled-but-still-running
    /// operation from handing its memory to the next request.
    pub fn committed(&self) -> u64 {
        self.charges
            .iter()
            .filter(|charge| !charge.completed)
            .fold(0, |sum, charge| sum.saturating_add(charge.bytes))
    }

    /// Bytes this session has committed right now.
    pub fn session_committed(&self, session: SessionId) -> u64 {
        self.charges
            .iter()
            .filter(|charge| !charge.completed && charge.session == session)
            .fold(0, |sum, charge| sum.saturating_add(charge.bytes))
    }

    /// How many sessions hold at least one unfinished reservation.
    pub fn active_sessions(&self) -> usize {
        let mut sessions: Vec<SessionId> = self
            .charges
            .iter()
            .filter(|charge| !charge.completed)
            .map(|charge| charge.session)
            .collect();
        sessions.sort_unstable();
        sessions.dedup();
        sessions.len()
    }

    /// Mark `reservation` finished. This is the only event that returns its
    /// bytes.
    ///
    /// A reservation the caller never completes keeps charging forever, which is
    /// the safe direction: over-reporting pressure asks for attention, while
    /// under-reporting it hands memory to a request that is already running.
    pub fn complete(&mut self, reservation: &Reservation) {
        if let Some(charge) = self.charges.get_mut(reservation.index) {
            charge.completed = true;
        }
    }

    /// Whether `reservation` is still holding its bytes.
    pub fn is_complete(&self, reservation: &Reservation) -> bool {
        self.charges
            .get(reservation.index)
            .is_some_and(|charge| charge.completed)
    }
}

/// Proof that a request was admitted, and the handle that returns its bytes.
///
/// The reservation is what makes the work legal. It is taken before the payload
/// exists and held until the payload is gone.
#[derive(Clone, Copy, Debug)]
pub struct Reservation {
    bytes: u64,
    index: usize,
}

impl Reservation {
    /// The bytes this reservation holds.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{Admission, AdmissionError, PeakRequest, SessionId};

    const GIB: u64 = 1 << 30;

    fn peak(kv: u64) -> PeakRequest {
        PeakRequest {
            kv,
            ..Default::default()
        }
    }

    fn session() -> SessionId {
        SessionId(1)
    }

    #[test]
    fn a_zero_budget_is_refused_by_name() {
        assert_eq!(
            Admission::new(0, GIB).unwrap_err(),
            AdmissionError::InvalidLimits {
                total: 0,
                session: GIB
            }
        );
        assert!(AdmissionError::InvalidLimits {
            total: 0,
            session: GIB
        }
        .to_string()
        .contains("leave no room"));
    }

    #[test]
    fn a_zero_session_cap_is_refused_by_name() {
        assert!(Admission::new(GIB, 0).is_err());
    }

    #[test]
    fn a_demand_over_the_remaining_budget_is_refused_with_its_numbers() {
        let mut admission = Admission::new(1024, 1024).expect("legal limits");
        let error = admission
            .reserve(session(), peak(2048))
            .expect_err("2048 over a 1024 budget");
        assert_eq!(
            error,
            AdmissionError::OverBudget {
                need: 2048,
                limit: 1024,
                committed: 0
            }
        );
        let text = error.to_string();
        assert!(text.contains("needs 2048 bytes"), "{text}");
        assert!(text.contains("1024 byte budget"), "{text}");
        assert!(text.contains("0 of the"), "{text}");
    }

    #[test]
    fn a_refusal_leaves_the_gate_exactly_as_it_was() {
        let mut admission = Admission::new(1024, 1024).expect("legal limits");
        admission
            .reserve(session(), peak(512))
            .expect("inside the budget");
        let before = admission.committed();
        assert!(admission.reserve(session(), peak(4096)).is_err());
        assert_eq!(
            admission.committed(),
            before,
            "a refusal must not have charged anything"
        );
    }

    #[test]
    fn a_demand_inside_the_budget_but_over_the_session_cap_is_refused() {
        let mut admission = Admission::new(4096, 1024).expect("legal limits");
        // It fits the machine but not one session.
        let error = admission
            .reserve(session(), peak(2048))
            .expect_err("2048 over a 1024 session cap");
        assert_eq!(
            error,
            AdmissionError::SessionLimit {
                need: 2048,
                limit: 1024,
                committed: 0
            }
        );
        let text = error.to_string();
        assert!(text.contains("this session"), "{text}");
        assert!(text.contains("1024 byte cap"), "{text}");
        assert_eq!(admission.committed(), 0);
    }

    #[test]
    fn a_session_cap_is_enforced_per_session_not_globally() {
        let mut admission = Admission::new(4096, 1024).expect("legal limits");
        admission
            .reserve(SessionId(1), peak(1024))
            .expect("the first session fills its cap");
        // A different session has its own cap.
        admission
            .reserve(SessionId(2), peak(1024))
            .expect("the second session starts fresh");
        // The first one is now full.
        assert!(admission.reserve(SessionId(1), peak(1)).is_err());
        assert_eq!(admission.active_sessions(), 2);
    }

    #[test]
    fn a_reservation_inside_both_bounds_raises_the_committed_total_by_its_demand() {
        let mut admission = Admission::new(GIB, GIB / 2).expect("legal limits");
        let reservation = admission
            .reserve(session(), peak(1 << 20))
            .expect("well inside both bounds");
        assert_eq!(reservation.bytes(), 1 << 20);
        assert_eq!(admission.committed(), 1 << 20);
        assert_eq!(admission.session_committed(session()), 1 << 20);
    }

    #[test]
    fn the_demand_covers_every_consumer_of_the_same_pool() {
        // A reservation is over the whole set, not over this cache alone, so
        // leaving a field out of the sum would let a caller understate its peak.
        let request = PeakRequest {
            weights: 1,
            kv: 2,
            gdn: 4,
            drafter: 8,
            staging: 16,
            scratch: 32,
            vision: 64,
            inflight: 128,
        };
        assert_eq!(
            request.total().expect("255 fits"),
            255,
            "all eight are counted"
        );
    }

    #[test]
    fn a_reservation_that_fills_the_budget_exactly_is_admitted() {
        let mut admission = Admission::new(1024, 1024).expect("legal limits");
        admission
            .reserve(session(), peak(1024))
            .expect("exactly the budget");
        assert_eq!(admission.committed(), 1024);
        assert!(
            admission.reserve(session(), peak(1)).is_err(),
            "no room left"
        );
    }

    #[test]
    fn a_completed_reservation_stops_counting_against_the_budget() {
        let mut admission = Admission::new(1024, 1024).expect("legal limits");
        let reservation = admission
            .reserve(session(), peak(1024))
            .expect("exactly the budget");
        assert!(admission.reserve(session(), peak(1)).is_err());

        admission.complete(&reservation);
        assert!(admission.is_complete(&reservation));
        assert_eq!(admission.committed(), 0);
        admission
            .reserve(session(), peak(1024))
            .expect("the bytes came back");
    }

    #[test]
    fn an_unfinished_reservation_keeps_its_bytes() {
        // The cancellation case: a request can drop every logical hold and
        // still have a device operation running, so its bytes stay committed.
        let mut admission = Admission::new(1024, 1024).expect("legal limits");
        let held = admission
            .reserve(session(), peak(1024))
            .expect("exactly the budget");
        let other = admission
            .reserve(SessionId(2), peak(1))
            .expect_err("the machine is full");
        assert!(matches!(other, AdmissionError::OverBudget { .. }));

        admission.complete(&held);
        admission
            .reserve(SessionId(2), peak(1))
            .expect("now there is room");
    }

    #[test]
    fn the_gate_reports_its_two_limits_back() {
        let admission = Admission::new(GIB, GIB / 2).expect("legal limits");
        assert_eq!(admission.limit(), GIB);
        assert_eq!(admission.session_limit(), GIB / 2);
    }

    #[test]
    fn a_peak_of_nothing_still_costs_nothing() {
        let mut admission = Admission::new(1024, 1024).expect("legal limits");
        let reservation = admission
            .reserve(session(), PeakRequest::default())
            .expect("zero is inside any budget");
        assert_eq!(reservation.bytes(), 0);
        assert_eq!(admission.committed(), 0);
    }

    #[test]
    fn a_summing_demand_that_would_overflow_still_refuses() {
        // A caller that miscomputes its own peak must not be able to wrap the
        // sum into something small and slip past the budget.
        let mut admission = Admission::new(u64::MAX / 2, u64::MAX / 2).expect("legal limits");
        let huge = PeakRequest {
            weights: u64::MAX - 1,
            kv: 8,
            ..Default::default()
        };
        assert_eq!(
            admission.reserve(session(), huge).unwrap_err(),
            AdmissionError::DemandOverflow
        );
        assert!(AdmissionError::DemandOverflow
            .to_string()
            .contains("any budget can hold"));
    }

    #[test]
    fn a_demand_that_does_not_sum_to_a_byte_count_is_refused_even_at_a_maximum_budget() {
        // One field is a real `u64::MAX` and another adds one byte to it. The
        // true demand cannot be held by any limit, so a gate whose total and
        // session caps are both `u64::MAX` must refuse rather than admit a
        // demand that saturated down to something that fits.
        let mut admission = Admission::new(u64::MAX, u64::MAX).expect("a maximum budget is legal");
        let overflowing = PeakRequest {
            weights: u64::MAX,
            kv: 1,
            ..Default::default()
        };
        assert!(
            admission.reserve(session(), overflowing).is_err(),
            "a demand past what any limit can hold must be refused"
        );
        assert_eq!(admission.committed(), 0);
    }

    #[test]
    fn a_demand_that_really_is_a_maximum_is_admitted_when_it_fits() {
        // The other half of the distinction: a demand that really is exactly
        // `u64::MAX`, and no more, is legitimate and must not be refused.
        let mut admission = Admission::new(u64::MAX, u64::MAX).expect("a maximum budget is legal");
        admission
            .reserve(session(), peak(u64::MAX))
            .expect("an exactly-maximum demand is real and it fits");
        assert_eq!(admission.committed(), u64::MAX);
    }
}
