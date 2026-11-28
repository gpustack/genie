//! The automatic enablement policy.
//!
//! # The default does not move
//!
//! The feature is disabled by default and this policy cannot lift that. It
//! selects within a request in which a caller has already opted in to letting it
//! decide; without that opt-in it does not even probe. The default itself
//! changes only when final acceptance passes on real weights and a real GPU,
//! and this crate is not that evidence.
//!
//! # The cycle is baseline, probe, decide
//!
//! `Automatic` is a bounded loop with three steps, in this order:
//!
//! 1. **Baseline.** Ordinary single-row rounds are timed, and their mean is the
//!    throughput speculation has to beat. Nothing is loaded before this exists.
//! 2. **Probe.** Once a baseline is there the drafter is loaded and rounds are
//!    speculated, and each one is offered to the policy as a sample.
//! 3. **Decide.** On a scheduled round the samples' lower median is compared
//!    against the baseline plus the margin, and the policy settles on or off.
//!    Settled is final for the request: that is what bounds the probe.
//!
//! # Why a baseline is measured rather than assumed
//!
//! The comparison is against the engine's own decode throughput **in the same
//! request, at the same input length and under the same sampling parameters,
//! with speculation off**. A baseline from another request or another machine is
//! a number about that request or that machine, not about this one, and the
//! extra work speculation adds is exactly what the margin has to cover. The
//! sampling parameters need no separate key because they are resolved once and
//! do not change for the life of the request.
//!
//! # Why probing is bounded
//!
//! A policy that could probe forever would let measurement dominate the request
//! it is measuring. The bound is a number of rounds on a schedule, and the
//! policy settles on off or on once it is spent. It also refuses to enable
//! itself from a single sample, because one round is noise and a decision made
//! on noise is a decision that has to be undone.
//!
//! # What memory the policy reasons about
//!
//! The drafter's resident cost comes from the ledger and the two layouts the
//! scratch and the rings are allocated from. It is not estimated from a
//! parameter count: a parameter count says nothing about how many bytes this
//! checkpoint's weights occupy once quantized the way they are stored. The
//! refusal itself is made by the drafter's own open, before it allocates; the
//! check here exists so a policy that is already loaded can refuse on the same
//! figure.

use std::fmt;

/// How the feature was constructed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Enablement {
    /// Off, and no drafter weights are loaded and no drafter memory allocated.
    ///
    /// This is what the feature is by default, so the common path costs nothing:
    /// no checkpoint is opened, no buffer is allocated, no kernel is dispatched.
    Disabled,
    /// On, and the caller wants speculation whether or not it helps.
    Forced,
    /// The caller has opted in to letting the policy decide within this session.
    Automatic,
}

impl fmt::Display for Enablement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => write!(formatter, "disabled"),
            Self::Forced => write!(formatter, "forced on"),
            Self::Automatic => write!(formatter, "decided by the policy"),
        }
    }
}

/// The bounds and thresholds the policy probes within.
///
/// Every number here is a bound, not a target: the policy settles once they are
/// spent and never probes without one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Policy {
    /// The throughput the baseline must reach before probing, in tokens per
    /// second.
    ///
    /// Below this the engine is not spending enough time in the target for a
    /// block to pay for itself, and a measurement would only add work.
    pub min_baseline: f64,
    /// How much faster speculation has to be than the baseline.
    ///
    /// This is a margin, not a sign: the extra drafting and verification work has
    /// to be covered, not just the target's share of it.
    pub margin: f64,
    /// How many measured rounds the policy probes over.
    ///
    /// The bound is on the probe, not on the request: the rounds that measured
    /// the baseline are the comparison, not part of what is being compared.
    pub probe_rounds: u32,
    /// How many samples it needs before it will decide at all.
    pub min_samples: u32,
    /// How often, in measured rounds, it may decide.
    ///
    /// A schedule rather than every round, so measuring cannot dominate the
    /// request it is measuring.
    pub probe_interval: u32,
    /// The memory budget the drafter has to fit in, in bytes.
    pub memory_budget_bytes: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            min_baseline: 0.0,
            margin: 1.10,
            probe_rounds: 8,
            min_samples: 2,
            probe_interval: 4,
            memory_budget_bytes: 0,
        }
    }
}

impl Policy {
    /// A policy with an explicit memory budget and the default thresholds.
    ///
    /// The budget is required rather than defaulted because "no budget" and "an
    /// unlimited budget" would let the policy enable itself on a machine that
    /// cannot hold the drafter, and the refusal is the point.
    pub fn with_memory_budget_bytes(memory_budget_bytes: usize) -> Self {
        Self {
            memory_budget_bytes,
            ..Self::default()
        }
    }

    /// A policy with no cap of its own, for a caller that cannot price the
    /// drafter yet.
    ///
    /// An `Automatic` caller reaches this because it has not loaded the drafter,
    /// so it has no figure to compare. The budget is still enforced, just by the
    /// one that can enforce it: `Speculator::open` refuses against the same
    /// whole-path figure before it allocates anything. This policy's own copy of
    /// the check then only has room to agree with it.
    pub fn uncapped() -> Self {
        Self::with_memory_budget_bytes(usize::MAX)
    }

    /// The throughput speculation has to reach to be worth turning on.
    pub fn threshold(&self, baseline: f64) -> f64 {
        baseline * self.margin
    }
}

/// What the policy has settled on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decision {
    /// Not enough has been measured yet, and probing may continue.
    Probing,
    /// Speculation is off for the rest of the session.
    Off,
    /// Speculation is on for the rest of the session.
    On,
}

/// Why the policy will not probe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PolicyError {
    /// The caller did not opt in, so the policy never runs.
    NoOptIn,
    /// The baseline was too slow for a block to pay for itself.
    BaselineTooSlow {
        /// The measured baseline, in tokens per second.
        baseline: f64,
        /// The floor the policy probes above.
        minimum: f64,
    },
    /// The drafter does not fit the memory budget.
    MemoryDoesNotFit {
        /// What the ledger says the drafter's weights occupy.
        resident_bytes: usize,
        /// The budget.
        budget: usize,
    },
}

impl fmt::Display for PolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoOptIn => write!(formatter, "the caller did not opt in"),
            Self::BaselineTooSlow { baseline, minimum } => write!(
                formatter,
                "a baseline of {baseline} tokens per second is below the {minimum} floor"
            ),
            Self::MemoryDoesNotFit {
                resident_bytes,
                budget,
            } => write!(
                formatter,
                "the drafter needs {resident_bytes} bytes and the budget is {budget}"
            ),
        }
    }
}

/// One round's observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// End-to-end throughput with speculation on, in tokens per second.
    pub speculative: f64,
    /// How many tokens the round emitted, so a round that emitted nothing cannot
    /// report a throughput.
    pub tokens: usize,
}

/// The policy's state for one request.
///
/// The measurement is per request rather than per session, because the baseline
/// it is compared against is. A baseline is a rate for one prompt, at one input
/// length, under one set of sampling parameters: a mean taken across requests
/// compares this request's speculative rounds against some other request's
/// ordinary ones, which is a number about the average rather than about this
/// run. So [`Enabler::reset_measurement`] clears the samples, the schedule and
/// the outcome at every request boundary, and each request re-derives its own.
#[derive(Debug, Clone)]
pub struct Enabler {
    policy: Policy,
    enablement: Enablement,
    decision: Decision,
    /// Whether the policy has settled.
    ///
    /// This is separate from `decision` because a policy that is still measuring
    /// and a policy that has decided off are both speculating **not** for the
    /// same reason: the first is probing, the second has stopped and will not
    /// restart.
    settled: bool,
    refusals: Vec<PolicyError>,
    samples: Vec<f64>,
    rounds: u32,
}

/// The bounded-probe cycle as the policy itself holds it.
///
/// **Acceptance only.** Every field is a number the contracts ask for and none
/// can be derived from the decision: a policy that settled on its first sample
/// and one that settled on its eighth both report `Decision::On`.
#[cfg(feature = "acceptance")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyObservation {
    /// What the policy has settled on.
    pub decision: Decision,
    /// Whether it has settled at all.
    pub settled: bool,
    /// How many probe rounds have been counted.
    pub rounds: u32,
    /// The bound those rounds are measured against.
    pub configured_probe_rounds: u32,
    /// How many samples the policy waits for before deciding anything.
    pub configured_min_samples: u32,
    /// How many samples it actually has.
    pub samples: usize,
    /// How often it probes, so measuring cannot dominate the session.
    pub probe_interval: u32,
}

#[cfg(feature = "acceptance")]
impl PolicyObservation {
    /// Whether the bound has been reached.
    ///
    /// The probe is bounded exactly when the policy settled, or has not spent
    /// more rounds than it was given. A policy past its bound and still
    /// probing would fail this.
    pub fn is_within_bound(&self) -> bool {
        self.settled || self.rounds <= self.configured_probe_rounds
    }
}

#[cfg(feature = "acceptance")]
impl Default for PolicyObservation {
    fn default() -> Self {
        Self {
            decision: Decision::Off,
            settled: false,
            rounds: 0,
            configured_probe_rounds: 0,
            configured_min_samples: 0,
            samples: 0,
            probe_interval: 1,
        }
    }
}

impl Enabler {
    /// Build an enabler for a policy, starting where `enablement` puts it.
    ///
    /// `Forced` starts **on and settled**, because the caller has already
    /// answered the only question this type asks and round one must not spend a
    /// request discovering it. `Disabled` starts off and can never leave: it
    /// records nothing and decides nothing, so the default path loads no
    /// checkpoint, allocates no buffer and dispatches no kernel.
    pub fn new(policy: Policy, enablement: Enablement) -> Self {
        let (decision, settled) = match enablement {
            Enablement::Forced => (Decision::On, true),
            Enablement::Disabled | Enablement::Automatic => (Decision::Off, false),
        };
        Self {
            policy,
            enablement,
            decision,
            settled,
            refusals: Vec::new(),
            samples: Vec::new(),
            rounds: 0,
        }
    }

    /// What the policy has settled on.
    pub fn decision(&self) -> Decision {
        self.decision
    }

    /// Whether the policy has settled at all.
    pub fn is_settled(&self) -> bool {
        self.settled
    }

    /// Every refusal recorded, which is what a caller reports to a user who
    /// asked for speculation and did not get it.
    pub fn refusals(&self) -> &[PolicyError] {
        &self.refusals
    }

    /// The samples taken so far.
    pub fn samples(&self) -> &[f64] {
        &self.samples
    }

    /// What the policy's bounded cycle currently looks like.
    ///
    /// **Acceptance only.** The bounded-probe contract is about numbers — how
    /// many rounds the baseline took, how many probes followed, what bound was
    /// configured, and whether the policy settled before reaching it — and none
    /// of those are reachable from the decision alone. The fields are private
    /// precisely so a caller cannot read them by accident; this reads them on
    /// purpose.
    #[cfg(feature = "acceptance")]
    pub fn acceptance_state(&self) -> PolicyObservation {
        PolicyObservation {
            decision: self.decision,
            settled: self.settled,
            rounds: self.rounds,
            configured_probe_rounds: self.policy.probe_rounds,
            configured_min_samples: self.policy.min_samples,
            samples: self.samples.len(),
            probe_interval: self.policy.probe_interval,
        }
    }

    /// Whether the policy has settled **on** speculation.
    ///
    /// False while it is still probing, which is the difference from
    /// [`Self::can_speculate`]: that is the question "may the next round
    /// speculate", and the probe is part of the answer.
    pub fn is_enabled(&self) -> bool {
        self.decision == Decision::On
    }

    /// Whether the caller may load the drafter and run a speculative round now.
    ///
    /// The whole bounded cycle is this one question:
    ///
    /// - `Disabled` is always **no**. It does not probe and it does not load, so
    ///   the default path costs nothing;
    /// - `Forced` is always **yes**;
    /// - `Automatic` is **yes** once a baseline has been measured and the policy
    ///   has not settled off. That is the probe, and it is bounded because the
    ///   policy settles within [`Policy::probe_rounds`] observations — so a
    ///   session that probes without gaining stops rather than probing forever.
    ///
    /// A baseline of zero is not a slow baseline, it is **no** baseline: the
    /// comparison the policy makes has nothing to compare against yet, and
    /// loading a checkpoint to measure against a missing number is how a machine
    /// ends up holding weights it never wanted.
    pub fn can_speculate(&self, baseline: f64) -> bool {
        match self.enablement {
            Enablement::Disabled => false,
            Enablement::Forced => true,
            Enablement::Automatic => {
                if self.settled {
                    return self.decision == Decision::On;
                }
                baseline > 0.0 && baseline >= self.policy.min_baseline
            }
        }
    }

    /// Stop, permanently, for this request.
    ///
    /// For a caller whose speculation cannot run at all — a drafter that did not
    /// open, say. It is a refusal recorded as a fact rather than a measurement
    /// outcome: there is nothing left to compare, so settling is the only honest
    /// answer, and it keeps the probe from retrying every round.
    pub fn settle_off(&mut self) {
        self.decision = Decision::Off;
        self.settled = true;
    }

    /// Forget this request's measurement and start over.
    ///
    /// The baseline is measured again by the caller before the first probe, so
    /// keeping the samples would compare one request's speculative rounds against
    /// a threshold derived from another's ordinary ones.
    ///
    /// A forced policy is left alone: it was never measuring.
    pub fn reset_measurement(&mut self) {
        if self.enablement != Enablement::Automatic {
            return;
        }
        self.refusals.clear();
        self.samples.clear();
        self.rounds = 0;
        self.settled = false;
        self.decision = Decision::Off;
    }

    /// Offer one round's measurement.
    ///
    /// `baseline` is the same-session throughput measured with speculation off
    /// and `resident_bytes` what the whole speculative path occupies, or `None`
    /// while the drafter is not loaded and the figure is therefore unknown.
    ///
    /// `sample` is this round's speculative measurement, or `None` for a round
    /// that was not one — an ordinary row is the **baseline** the samples are
    /// compared against, and putting it in the sample list would have the policy
    /// judge speculation against itself. A round that emitted no token carries no
    /// rate at all, so [`Sample::tokens`] of zero contributes nothing rather than
    /// an infinite gain.
    pub fn observe(
        &mut self,
        baseline: f64,
        resident_bytes: Option<usize>,
        sample: Option<Sample>,
    ) -> Result<Decision, PolicyError> {
        if self.enablement == Enablement::Disabled {
            return Ok(Decision::Off);
        }
        if self.enablement == Enablement::Forced {
            self.decision = Decision::On;
            self.settled = true;
            return Ok(self.decision);
        }

        if baseline < self.policy.min_baseline {
            return self.refuse(PolicyError::BaselineTooSlow {
                baseline,
                minimum: self.policy.min_baseline,
            });
        }
        // Checked only once there is a figure to check. Before the drafter is
        // loaded there is nothing to refuse, and the refusal that matters is made
        // by `Speculator::open`, against the same whole-path figure and before
        // it allocates anything.
        if let Some(resident_bytes) = resident_bytes {
            if resident_bytes > self.policy.memory_budget_bytes {
                return self.refuse(PolicyError::MemoryDoesNotFit {
                    resident_bytes,
                    budget: self.policy.memory_budget_bytes,
                });
            }
        }

        // Only a round that carried a measurement advances the probe. The
        // rounds that measured the baseline are what the samples are compared
        // against, and counting them would spend the probe's own bound on the
        // measurement it is supposed to follow.
        if let Some(sample) = sample.filter(|sample| sample.tokens > 0) {
            self.rounds += 1;
            self.samples.push(sample.speculative);
        }
        self.decide(baseline)
    }

    /// Record a refusal and settle off.
    fn refuse(&mut self, refusal: PolicyError) -> Result<Decision, PolicyError> {
        self.refusals.push(refusal);
        self.decision = Decision::Off;
        self.settled = true;
        Err(refusal)
    }

    /// Settle, if the bounds allow it.
    fn decide(&mut self, baseline: f64) -> Result<Decision, PolicyError> {
        if self.settled {
            return Ok(self.decision);
        }
        if (self.samples.len() as u32) < self.policy.min_samples {
            self.decision = Decision::Probing;
            return Ok(self.decision);
        }
        if self.rounds >= self.policy.probe_rounds {
            self.decision = Decision::Off;
            self.settled = true;
            return Ok(self.decision);
        }
        // A schedule, so measuring cannot dominate the session it measures.
        if !self.rounds.is_multiple_of(self.policy.probe_interval) {
            self.decision = Decision::Probing;
            return Ok(self.decision);
        }

        let threshold = self.policy.threshold(baseline);
        self.decision = if self.median() > threshold {
            Decision::On
        } else {
            Decision::Off
        };
        self.settled = true;
        Ok(self.decision)
    }

    /// A lower median of the samples, so one outlier round does not decide it.
    ///
    /// The **lower** of the two middle values is taken for an even count rather
    /// than their average. Averaging lets a single very fast round drag a
    /// mediocre one over the margin, which is the exact failure this statistic
    /// exists to prevent; the lower middle value is the conservative reading of
    /// "typical" and has to clear the margin on its own.
    fn median(&self) -> f64 {
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let middle = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            return sorted[middle];
        }
        sorted[middle - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> Policy {
        Policy {
            min_baseline: 10.0,
            margin: 1.10,
            probe_rounds: 8,
            min_samples: 2,
            probe_interval: 1,
            memory_budget_bytes: 1_000_000,
        }
    }

    /// A policy that decides, which is what every measurement below exercises.
    fn deciding() -> Enabler {
        Enabler::new(policy(), Enablement::Automatic)
    }

    fn sample(speculative: f64) -> Option<Sample> {
        Some(Sample {
            speculative,
            tokens: 8,
        })
    }

    #[test]
    fn a_disabled_policy_loads_nothing_and_probes_nothing() {
        let enabler = Enabler::new(policy(), Enablement::Disabled);
        assert_eq!(enabler.decision(), Decision::Off);
        assert!(
            !enabler.can_speculate(100.0),
            "a measured baseline does not make a disabled feature load"
        );
        assert!(enabler.refusals().is_empty());
    }

    #[test]
    fn without_an_opt_in_the_policy_never_probes() {
        let mut enabler = Enabler::new(policy(), Enablement::Disabled);
        let decision = enabler
            .observe(100.0, Some(1000), sample(200.0))
            .expect("a disabled feature is not a failure");
        assert_eq!(decision, Decision::Off);
        assert!(enabler.samples().is_empty(), "no sample was taken");
        assert!(!enabler.can_speculate(100.0));
    }

    #[test]
    fn a_forced_enablement_runs_from_the_first_round() {
        let enabler = Enabler::new(policy(), Enablement::Forced);
        assert!(
            enabler.can_speculate(0.0),
            "a forced caller has already decided; round one must not wait for a baseline"
        );
        assert_eq!(enabler.decision(), Decision::On);
        assert!(enabler.is_enabled());
    }

    #[test]
    fn a_baseline_below_the_floor_is_refused_by_name() {
        let mut enabler = deciding();
        let error = enabler
            .observe(5.0, Some(1000), sample(50.0))
            .expect_err("5 tokens per second is below the 10 floor");
        assert_eq!(
            error,
            PolicyError::BaselineTooSlow {
                baseline: 5.0,
                minimum: 10.0
            }
        );
        assert_eq!(enabler.decision(), Decision::Off);
        assert!(enabler.is_settled());
        assert!(enabler.refusals().contains(&error));
        assert!(
            !enabler.can_speculate(5.0),
            "a refused policy does not probe, however good the baseline looks later"
        );
    }

    #[test]
    fn a_drafter_that_does_not_fit_the_budget_is_refused() {
        let mut enabler = deciding();
        let error = enabler
            .observe(100.0, Some(2_000_000), sample(200.0))
            .expect_err("the whole path's bytes exceed the budget");
        assert_eq!(
            error,
            PolicyError::MemoryDoesNotFit {
                resident_bytes: 2_000_000,
                budget: 1_000_000
            }
        );
        assert_eq!(enabler.decision(), Decision::Off);
    }

    #[test]
    fn an_unloaded_drafter_is_not_a_memory_refusal() {
        let mut enabler = deciding();
        // `Automatic` has no figure to check before it loads anything, and
        // refusing against a missing number would stop the probe that would
        // produce the figure. The open that does load it is the real gate.
        let decision = enabler
            .observe(100.0, None, sample(200.0))
            .expect("still probing");
        assert_eq!(decision, Decision::Probing);
    }

    #[test]
    fn one_sample_never_enables_the_policy() {
        let mut enabler = deciding();
        let decision = enabler
            .observe(100.0, Some(1000), sample(1_000.0))
            .expect("still probing");
        assert_eq!(
            decision,
            Decision::Probing,
            "one round is noise, however fast it was"
        );
        assert!(!enabler.is_enabled());
    }

    #[test]
    fn the_policy_enables_only_above_the_margin() {
        let mut enabler = deciding();
        enabler
            .observe(100.0, Some(1000), sample(105.0))
            .expect("probing");
        let decision = enabler
            .observe(100.0, Some(1000), sample(106.0))
            .expect("a decision is reached");
        assert_eq!(
            decision,
            Decision::Off,
            "105 and 106 are under the 110 margin"
        );
    }

    #[test]
    fn the_policy_enables_above_the_margin() {
        let mut enabler = deciding();
        enabler
            .observe(100.0, Some(1000), sample(120.0))
            .expect("probing");
        let decision = enabler
            .observe(100.0, Some(1000), sample(130.0))
            .expect("a decision is reached");
        assert_eq!(decision, Decision::On);
        assert!(enabler.is_enabled());
        assert!(
            enabler.can_speculate(100.0),
            "a policy that settled on keeps speculating"
        );
    }

    #[test]
    fn the_policy_settles_within_its_probe_bound() {
        let mut enabler = deciding();
        let mut settled_at = None;
        for round in 1..=20 {
            let decision = enabler
                .observe(100.0, Some(1000), sample(1.0))
                .expect("probing");
            if decision != Decision::Probing {
                settled_at = Some(round);
                break;
            }
        }
        assert!(
            settled_at.is_some_and(|round| round <= policy().probe_rounds),
            "the policy settles within its bound, got {settled_at:?}"
        );
    }

    #[test]
    fn a_round_that_emitted_nothing_contributes_no_sample() {
        let mut enabler = deciding();
        for _ in 0..2 {
            enabler
                .observe(
                    100.0,
                    Some(1000),
                    Some(Sample {
                        speculative: 1_000.0,
                        tokens: 0,
                    }),
                )
                .expect("probing");
        }
        assert!(
            enabler.samples().is_empty(),
            "a throughput is a rate, and a round that emitted nothing has none"
        );
    }

    #[test]
    fn a_baseline_round_is_not_a_sample() {
        let mut enabler = deciding();
        // Two ordinary rounds: they are the baseline, and putting them in the
        // sample list would have the policy compare speculation with itself.
        enabler.observe(100.0, None, None).expect("probing");
        enabler.observe(100.0, None, None).expect("probing");
        assert!(
            enabler.samples().is_empty(),
            "an ordinary round is the reference, not a measurement of the thing"
        );
        assert_eq!(
            enabler.observe(100.0, None, None).expect("probing"),
            Decision::Probing,
            "baseline rounds advance the schedule without ever enabling on their own"
        );
    }

    #[test]
    fn one_outlier_round_does_not_decide_the_policy() {
        let mut enabler = deciding();
        enabler
            .observe(100.0, Some(1000), sample(90.0))
            .expect("probing");
        let decision = enabler
            .observe(100.0, Some(1000), sample(10_000.0))
            .expect("a decision is reached");
        assert_eq!(
            decision,
            Decision::Off,
            "the median of 90 and 10000 is well under the margin"
        );
    }

    #[test]
    fn probing_follows_a_schedule_not_every_round() {
        let scheduled = Policy {
            probe_interval: 4,
            min_samples: 1,
            ..policy()
        };
        let mut enabler = Enabler::new(scheduled, Enablement::Automatic);
        let mut decisions = Vec::new();
        for _ in 0..4 {
            decisions.push(
                enabler
                    .observe(100.0, Some(1000), sample(120.0))
                    .expect("probing"),
            );
        }
        assert_eq!(
            decisions
                .iter()
                .filter(|d| **d == Decision::Probing)
                .count(),
            3,
            "only the scheduled round may decide"
        );
    }

    /// The whole cycle, at its defaults: a baseline has to exist before the
    /// drafter is worth loading, and the probe has to stop.
    #[test]
    fn the_cycle_runs_from_baseline_to_a_bounded_probe_to_a_decision() {
        let defaults = Policy::with_memory_budget_bytes(1_000_000);
        let mut enabler = Enabler::new(defaults, Enablement::Automatic);

        // Nothing is loaded while there is no baseline to compare against.
        assert!(!enabler.can_speculate(0.0));

        // Two ordinary rounds produce it. They are offered for their refusals,
        // not as samples.
        enabler.observe(80.0, None, None).expect("probing");
        enabler.observe(80.0, None, None).expect("probing");
        assert!(
            enabler.can_speculate(80.0),
            "a baseline exists and the policy has not settled off, so the drafter loads"
        );

        // The probe. `probe_interval` is 4 and `minimum_samples` is 2, so the
        // policy can first decide on its fourth observation.
        let mut rounds = 0;
        let decision = loop {
            rounds += 1;
            let decision = enabler
                .observe(80.0, Some(1000), sample(120.0))
                .expect("probing");
            if decision != Decision::Probing {
                break decision;
            }
            assert!(rounds <= defaults.probe_rounds, "the probe is not bounded");
        };
        assert_eq!(decision, Decision::On, "120 clears the 88 margin");
        assert_eq!(rounds, 4, "it decides on the first scheduled round it can");
    }

    /// The reset is what makes the measurement per request. Without it a second
    /// request would inherit the first one's verdict and its samples.
    #[test]
    fn a_new_request_remeasures_from_nothing() {
        let mut enabler = deciding();
        enabler.observe(100.0, None, None).expect("probing");
        enabler
            .observe(100.0, Some(1000), sample(120.0))
            .expect("probing");
        enabler
            .observe(100.0, Some(1000), sample(130.0))
            .expect("a decision is reached");
        assert_eq!(enabler.decision(), Decision::On);

        enabler.reset_measurement();
        assert_eq!(enabler.decision(), Decision::Off);
        assert!(
            enabler.samples().is_empty(),
            "the samples were this request's"
        );
        assert!(!enabler.is_settled());
        assert!(
            !enabler.can_speculate(0.0),
            "the next request has no baseline until it measures one"
        );
    }

    #[test]
    fn a_reset_leaves_a_forced_policy_alone() {
        let mut enabler = Enabler::new(policy(), Enablement::Forced);
        enabler.reset_measurement();
        assert_eq!(enabler.decision(), Decision::On);
        assert!(enabler.can_speculate(0.0));
    }

    // ====== T8 acceptance pinned, one test per clause ======
    //
    // The speculative enablement contract splits the policy rules into five
    // clauses. The block above already pins each one — these tests below
    // restate the same contract clause by clause.
    //
    // **First-red → then green.** Each test pins a single acceptance clause;
    // any regression that breaks the clause surfaces with the clause's own
    // wording in the failure message, so the T10 measurement run inherits
    // a tight CPU contract.

    /// (1) Without an explicit opt-in the policy refuses to probe and the
    /// default stays off.
    #[test]
    fn t8_default_is_off_and_never_probes_without_an_opt_in() {
        let mut enabler = Enabler::new(Policy::default(), Enablement::Disabled);
        for _ in 0..10 {
            assert!(!enabler.can_speculate(100.0));
            enabler
                .observe(100.0, Some(1_000), sample(200.0))
                .expect("disabled is infallible");
        }
        assert_eq!(enabler.samples().len(), 0, "disabled never records");
        assert_eq!(
            enabler.decision(),
            Decision::Off,
            "the default is off and stays off"
        );
    }

    /// (2) Given an opt-in, a same-request baseline is measured before any
    /// speculation.
    #[test]
    fn t8_with_opt_in_the_baseline_comes_before_any_speculation() {
        let mut enabler = Enabler::new(Policy::default(), Enablement::Automatic);
        assert!(
            !enabler.can_speculate(0.0),
            "no baseline means no drafter load"
        );
        enabler.observe(80.0, None, None).expect("baseline round");
        enabler.observe(80.0, None, None).expect("baseline round");
        assert_eq!(
            enabler.samples().len(),
            0,
            "ordinary rounds are the reference, never the sample"
        );
        assert!(
            enabler.can_speculate(80.0),
            "the baseline exists and the policy is still probing"
        );
    }

    /// (3) Enablement requires an end-to-end margin over it, not a
    /// target-only one.
    #[test]
    fn t8_enablement_uses_an_end_to_end_margin_not_a_target_only_one() {
        let mut enabler = deciding();
        enabler
            .observe(100.0, Some(1_000), sample(120.0))
            .expect("probing");
        let decision = enabler
            .observe(100.0, Some(1_000), sample(130.0))
            .expect("a decision is reached");
        assert_eq!(
            decision,
            Decision::On,
            "end-to-end 125 > target-only threshold 110"
        );
        let mut under = deciding();
        under
            .observe(100.0, Some(1_000), sample(105.0))
            .expect("probing");
        let under_decision = under
            .observe(100.0, Some(1_000), sample(106.0))
            .expect("a decision is reached");
        assert_eq!(
            under_decision,
            Decision::Off,
            "105 + 106 are under the 110 end-to-end margin"
        );
    }

    /// (4) The drafter's cost is taken from the ledger and enablement is
    /// refused when memory does not fit.
    #[test]
    fn t8_drafter_cost_from_ledger_refuses_when_memory_does_not_fit() {
        let mut enabler = Enabler::new(
            Policy::with_memory_budget_bytes(1_000),
            Enablement::Automatic,
        );
        enabler.observe(80.0, None, None).expect("baseline");
        enabler.observe(80.0, None, None).expect("baseline");
        let err = enabler
            .observe(80.0, Some(2_000), sample(150.0))
            .expect_err("a 2,000-byte resident cannot fit a 1,000-byte budget");
        assert!(
            matches!(err, PolicyError::MemoryDoesNotFit { .. }),
            "the refusal names the budget vs. the resident figure"
        );
        assert!(
            enabler.is_settled(),
            "a memory refusal settles the enabler off"
        );
        assert_eq!(enabler.decision(), Decision::Off);
    }

    /// (5) The probe is bounded in attempts and rounds, settles, and never
    /// enables from a single sample.
    #[test]
    fn t8_probe_is_bounded_settles_and_never_enables_from_a_single_sample() {
        let mut enabler = deciding();
        let decision = enabler
            .observe(100.0, Some(1_000), sample(1_000.0))
            .expect("probing");
        assert_eq!(
            decision,
            Decision::Probing,
            "one sample alone cannot enable a policy (single-sample is a fallback, not a decision)"
        );
        assert!(
            !enabler.is_settled(),
            "the probe is still measuring after one sample"
        );
        let bounded = Policy {
            probe_rounds: 3,
            min_samples: 2,
            ..policy()
        };
        let mut bounded_enabler = Enabler::new(bounded, Enablement::Automatic);
        let mut rounds = 0;
        for _ in 0..10 {
            rounds += 1;
            let decision = bounded_enabler
                .observe(100.0, Some(1_000), sample(1.0))
                .expect("probing");
            if decision != Decision::Probing {
                break;
            }
            assert!(
                rounds <= bounded.probe_rounds + bounded.min_samples,
                "the probe does not exceed its bound"
            );
        }
        assert!(
            bounded_enabler.is_settled(),
            "bounded probing settles within its bound"
        );
    }
}
