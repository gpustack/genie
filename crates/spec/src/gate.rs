//! The memory gate.
//!
//! # The drafter loads only when it fits
//!
//! The drafter is a large resident set that the target pays for even when the
//! drafter drafts nothing. The R9 verdict measured that cost on a machine
//! that had not run out of memory: the target's own prefill ran about 7x
//! slower with the drafter resident. So the question is not "does the
//! allocation fail" but "does the drafter fit alongside the target with
//! headroom to spare".
//!
//! The gate answers that before a single drafter byte is resident. It is pure
//! arithmetic over byte counts and a device report, so it can be exercised
//! with a mocked device and no hardware at all.
//!
//! # What is added up
//!
//! - the drafter's own resident set, plus the target-side allocations the
//!   speculative path causes;
//! - the target model's own bytes;
//! - the target's key-value cache;
//! - a stated headroom, never zero.
//!
//! The headroom is what the verdict asks for: the damage arrives before any
//! allocation fails, so a gate that only checked for the fit would admit a
//! drafter that slows the target down. The margin's value is carried as an
//! open item in the specification and is a stated number here rather than a
//! hidden one.
//!
//! # The override
//!
//! `GENIE_SPEC_FORCE=1` forces the gate open for a measurement leg. It
//! overrides the **gate** and nothing else: the feature is still off unless a
//! caller asked for it, so the override can never turn speculation on by
//! itself. A forced load is reported, because a run that loaded a drafter the
//! machine could not carry has to say so.

/// The headroom the gate keeps free, in bytes.
///
/// Two gibibytes. The specification carries the margin's value as an open
/// item, so this is a stated number and not a derived one: a reader can see
/// what was reserved and argue with it.
pub const HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// The environment variable that forces the gate open.
///
/// `1` is the whole contract. Any other value, including an absent one, leaves
/// the gate exactly as it stands.
pub const SPEC_FORCE_ENV: &str = "GENIE_SPEC_FORCE";

/// What the device says about itself.
///
/// This is the device's own report and nothing else: the recommended maximum
/// working set size is the largest set of allocations the device wants
/// resident at once, and a caller that allocates more than this is asking the
/// device to spill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceReport {
    /// The device's recommended maximum working set size, in bytes.
    pub max_working_set_bytes: u64,
}

/// The bytes the gate adds up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GateBytes {
    /// The drafter's own resident set, plus the target-side allocations the
    /// speculative path causes.
    ///
    /// Both are counted here because both are caused by the drafter: the
    /// gated-delta snapshot the rollback restores from and the capture buffers
    /// sit in the target's memory, but nothing about either is named
    /// "drafter" and neither exists until this path asks for it.
    pub drafter: u64,
    /// The target model's own bytes, not counting its key-value cache.
    pub target: u64,
    /// The target's key-value cache.
    pub kv_cache: u64,
}

impl GateBytes {
    /// The bytes the drafter's own path adds, without the headroom.
    pub fn speculative(&self) -> u64 {
        self.drafter
    }

    /// Every byte the device has to hold, without the headroom.
    pub fn resident(&self) -> u64 {
        self.drafter
            .saturating_add(self.target)
            .saturating_add(self.kv_cache)
    }
}

/// What the gate decided, and on what numbers.
///
/// The figures are kept whatever the decision was, because a refusal that
/// cannot say what it refused on is not evidence, and an admission that
/// cannot say what it cost is not a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateDecision {
    /// Whether the drafter may be loaded.
    pub admitted: bool,
    /// The bytes the device had to hold, headroom included.
    pub required: u64,
    /// The bytes the device had.
    pub available: u64,
    /// The headroom the gate kept.
    pub headroom_bytes: u64,
    /// Whether the environment forced the gate open.
    pub forced: bool,
}

impl GateDecision {
    /// The bytes the device was asked to hold, without the headroom.
    pub fn resident(&self) -> u64 {
        self.required.saturating_sub(self.headroom_bytes)
    }
}

/// The gate, with its headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryGate {
    headroom_bytes: u64,
}

impl Default for MemoryGate {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryGate {
    /// The gate with the stated headroom.
    pub fn new() -> Self {
        Self {
            headroom_bytes: HEADROOM_BYTES,
        }
    }

    /// The gate with a stated headroom of its own.
    pub fn with_headroom_bytes(headroom_bytes: u64) -> Self {
        Self { headroom_bytes }
    }

    /// The headroom this gate keeps.
    pub fn headroom_bytes(&self) -> u64 {
        self.headroom_bytes
    }

    /// Decide whether the drafter may be loaded.
    ///
    /// The drafter is admitted when the bytes it needs — its own, the
    /// target's, the key-value cache and the headroom — fit inside what the
    /// device reports.
    ///
    /// A forced gate admits the drafter whatever the numbers say, and says in
    /// the decision that it was forced.
    pub fn evaluate(&self, bytes: &GateBytes, device: &DeviceReport, forced: bool) -> GateDecision {
        // A sum that overflows is a sum that does not fit on any device, so it
        // is the one case where the gate refuses whatever the device reports.
        let resident = bytes
            .drafter
            .checked_add(bytes.target)
            .and_then(|sum| sum.checked_add(bytes.kv_cache));
        let Some(resident) = resident else {
            return GateDecision {
                admitted: forced,
                required: u64::MAX,
                available: device.max_working_set_bytes,
                headroom_bytes: self.headroom_bytes,
                forced,
            };
        };
        let required = resident.saturating_add(self.headroom_bytes);
        GateDecision {
            admitted: forced || required <= device.max_working_set_bytes,
            required,
            available: device.max_working_set_bytes,
            headroom_bytes: self.headroom_bytes,
            forced,
        }
    }
}

/// Whether an environment value asks for the gate to be forced open.
///
/// The whole contract is `1`. Anything else — `0`, `true`, an empty string, an
/// absent variable — leaves the gate as it stands.
pub fn forced_by(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Whether the environment asks for the gate to be forced open.
pub fn forced_by_environment() -> bool {
    forced_by(std::env::var(SPEC_FORCE_ENV).ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device report with a stated working set, so every test below says
    /// what the machine looked like.
    fn device(bytes: u64) -> DeviceReport {
        DeviceReport {
            max_working_set_bytes: bytes,
        }
    }

    /// The bytes a test works with, so the arithmetic is readable.
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn a_drafter_that_fits_is_admitted() {
        let gate = MemoryGate::new();
        let bytes = GateBytes {
            drafter: 3 * GIB,
            target: 10 * GIB,
            kv_cache: GIB,
        };
        let decision = gate.evaluate(&bytes, &device(64 * GIB), false);
        assert!(
            decision.admitted,
            "a drafter that fits with headroom must be admitted: {decision:?}"
        );
        assert_eq!(decision.headroom_bytes, HEADROOM_BYTES);
        assert_eq!(decision.required, 14 * GIB + HEADROOM_BYTES);
        assert_eq!(decision.available, 64 * GIB);
        assert!(!decision.forced, "an unforced gate is not forced");
    }

    #[test]
    fn a_drafter_that_does_not_fit_is_refused() {
        let gate = MemoryGate::new();
        let bytes = GateBytes {
            drafter: 3 * GIB,
            target: 60 * GIB,
            kv_cache: GIB,
        };
        let decision = gate.evaluate(&bytes, &device(64 * GIB), false);
        assert!(
            !decision.admitted,
            "a drafter that does not fit must be refused: {decision:?}"
        );
        assert_eq!(decision.required, 64 * GIB + HEADROOM_BYTES);
        assert_eq!(decision.available, 64 * GIB);
        assert_eq!(decision.resident(), 64 * GIB);
    }

    #[test]
    fn a_budget_short_by_one_byte_refuses() {
        // The negative control the specification asks for: a device that is
        // one byte short of what the drafter needs must not admit it.
        let gate = MemoryGate::with_headroom_bytes(0);
        let bytes = GateBytes {
            drafter: 100,
            target: 100,
            kv_cache: 100,
        };
        let decision = gate.evaluate(&bytes, &device(299), false);
        assert!(
            !decision.admitted,
            "a device one byte short must refuse the drafter: {decision:?}"
        );
        let admitted = gate.evaluate(&bytes, &device(300), false);
        assert!(
            admitted.admitted,
            "a device with exactly enough room must admit the drafter: {admitted:?}"
        );
    }

    #[test]
    fn the_headroom_is_what_refuses_a_drafter_that_would_otherwise_fit() {
        let gate = MemoryGate::with_headroom_bytes(2 * GIB);
        let bytes = GateBytes {
            drafter: GIB,
            target: GIB,
            kv_cache: GIB,
        };
        let without = MemoryGate::with_headroom_bytes(0);
        assert!(
            without.evaluate(&bytes, &device(3 * GIB), false).admitted,
            "without a margin the drafter fits exactly"
        );
        assert!(
            !gate.evaluate(&bytes, &device(3 * GIB), false).admitted,
            "with the stated margin the same drafter does not fit"
        );
        assert!(
            gate.evaluate(&bytes, &device(5 * GIB), false).admitted,
            "the margin is the only difference, so one more byte of device fits it"
        );
    }

    #[test]
    fn a_forced_gate_admits_a_drafter_the_device_cannot_carry() {
        let gate = MemoryGate::new();
        let bytes = GateBytes {
            drafter: 100 * GIB,
            target: 10 * GIB,
            kv_cache: GIB,
        };
        let decision = gate.evaluate(&bytes, &device(8 * GIB), true);
        assert!(
            decision.admitted,
            "a forced gate admits the drafter whatever the numbers say: {decision:?}"
        );
        assert!(
            decision.forced,
            "a forced decision says it was forced: {decision:?}"
        );
        // The numbers are still reported: a run that loaded a drafter the
        // machine could not carry has to say so.
        assert_eq!(decision.required, 111 * GIB + HEADROOM_BYTES);
        assert_eq!(decision.available, 8 * GIB);
    }

    #[test]
    fn only_the_value_one_forces_the_gate() {
        assert!(forced_by(Some("1")), "1 forces the gate");
        for value in ["0", "true", "yes", "", " 1", "1 "] {
            assert!(!forced_by(Some(value)), "{value:?} must not force the gate");
        }
        assert!(
            !forced_by(None),
            "an absent variable does not force the gate"
        );
    }

    #[test]
    fn a_sum_that_overflows_refuses() {
        let gate = MemoryGate::with_headroom_bytes(0);
        let bytes = GateBytes {
            drafter: u64::MAX,
            target: 1,
            kv_cache: 0,
        };
        let decision = gate.evaluate(&bytes, &device(u64::MAX), false);
        assert!(
            !decision.admitted,
            "bytes that do not fit in a u64 cannot fit on a device: {decision:?}"
        );
    }
}
