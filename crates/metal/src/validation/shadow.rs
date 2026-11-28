//! The shadow A/B timing.
//!
//! A candidate runs shadow-side: it does the same work, on its own state,
//! while the real path keeps running the baseline. Two things are measured,
//! end to end: the throughput the candidate sustains and the time it takes to
//! produce its first token.
//!
//! The isolation is the load-bearing part. The shadow owns its own state
//! buffer, and a write on the shadow side never reaches the buffer a real
//! request reads. A candidate that was allowed to write into the live state
//! would corrupt the requests it was supposed to be measuring.
//!
//! A candidate that is slower is reported as a regression rather than
//! quietly accepted. The numbers are measurements, not a verdict: the gate
//! decides correctness and this decides whether the swap is worth making.

use std::time::Duration;

/// One timing sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimingSample {
    /// How long the sample took.
    pub elapsed: Duration,
}

impl TimingSample {
    /// A sample of the given duration.
    pub fn new(elapsed: Duration) -> Self {
        Self { elapsed }
    }
}

/// The summary of a set of samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimingSummary {
    /// How many samples the summary covers.
    pub count: usize,
    /// The mean of the samples.
    pub mean: Duration,
    /// The middle sample.
    pub median: Duration,
    /// The ninety-fifth percentile sample.
    pub p95: Duration,
    /// The fastest sample.
    pub fastest: Duration,
    /// The slowest sample.
    pub slowest: Duration,
}

impl TimingSummary {
    /// The summary of the given samples.
    ///
    /// An empty set has a summary of zero, which says "nothing was measured"
    /// rather than claiming a time nobody observed.
    pub fn of(samples: &[TimingSample]) -> Self {
        if samples.is_empty() {
            return Self {
                count: 0,
                mean: Duration::ZERO,
                median: Duration::ZERO,
                p95: Duration::ZERO,
                fastest: Duration::ZERO,
                slowest: Duration::ZERO,
            };
        }

        let mut ordered: Vec<Duration> = samples.iter().map(|sample| sample.elapsed).collect();
        ordered.sort();

        let total: Duration = ordered.iter().copied().sum();
        let middle = ordered.len() / 2;
        // The nearest-rank percentile: the smallest sample at or above the
        // share of the set the percentile names.
        let percentile_index = (ordered.len() * 95).div_ceil(100).saturating_sub(1);

        Self {
            count: ordered.len(),
            mean: total / ordered.len() as u32,
            median: ordered[middle],
            p95: ordered[percentile_index],
            fastest: ordered[0],
            slowest: ordered[ordered.len() - 1],
        }
    }
}

/// A throughput measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Throughput {
    /// How many tokens were produced.
    pub tokens: u64,
    /// How long producing them took.
    pub elapsed: Duration,
}

impl Throughput {
    /// A measurement over the given tokens and duration.
    pub fn new(tokens: u64, elapsed: Duration) -> Self {
        Self { tokens, elapsed }
    }

    /// The tokens per second the measurement works out to.
    ///
    /// A measurement with no time in it has no rate, and the answer says so
    /// rather than dividing by zero.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let seconds = self.elapsed.as_secs_f64();
        if seconds <= 0.0 {
            return None;
        }
        Some(self.tokens as f64 / seconds)
    }
}

/// The state the shadow side owns.
///
/// The shadow's state is a buffer of its own. It is never the buffer the real
/// path reads, and a write here cannot reach it.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowState {
    values: Vec<f32>,
}

impl ShadowState {
    /// A shadow state of `len` elements.
    pub fn new(len: usize) -> Self {
        Self {
            values: vec![0.0; len],
        }
    }

    /// Write one element of the shadow's state.
    ///
    /// # Errors
    ///
    /// Returns [`ShadowError::OutOfBounds`] when the index leaves the buffer.
    pub fn write(&mut self, index: usize, value: f32) -> Result<(), ShadowError> {
        let Some(slot) = self.values.get_mut(index) else {
            return Err(ShadowError::OutOfBounds {
                index,
                len: self.values.len(),
            });
        };
        *slot = value;
        Ok(())
    }

    /// The shadow's state.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// A session that holds both the live state and the shadow's state.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowSession {
    live: Vec<f32>,
    shadow: ShadowState,
}

impl ShadowSession {
    /// A session whose live and shadow states hold `len` elements each.
    pub fn new(len: usize) -> Self {
        Self {
            live: vec![0.0; len],
            shadow: ShadowState::new(len),
        }
    }

    /// Write one element of the live state.
    ///
    /// # Errors
    ///
    /// Returns [`ShadowError::OutOfBounds`] when the index leaves the buffer.
    pub fn live_write(&mut self, index: usize, value: f32) -> Result<(), ShadowError> {
        let Some(slot) = self.live.get_mut(index) else {
            return Err(ShadowError::OutOfBounds {
                index,
                len: self.live.len(),
            });
        };
        *slot = value;
        Ok(())
    }

    /// Write one element of the shadow's state.
    ///
    /// # Errors
    ///
    /// Returns [`ShadowError::OutOfBounds`] when the index leaves the buffer.
    pub fn shadow_write(&mut self, index: usize, value: f32) -> Result<(), ShadowError> {
        self.shadow.write(index, value)
    }

    /// The live state.
    pub fn live_values(&self) -> &[f32] {
        &self.live
    }

    /// The shadow's state.
    pub fn shadow_values(&self) -> &[f32] {
        self.shadow.values()
    }
}

/// The outcome of a shadow A/B comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowOutcome {
    /// How long the baseline took to produce its first token.
    pub baseline_ttft: Duration,
    /// How long the candidate took to produce its first token.
    pub candidate_ttft: Duration,
    /// The throughput the baseline sustained.
    pub baseline_throughput: Throughput,
    /// The throughput the candidate sustained.
    pub candidate_throughput: Throughput,
}

impl ShadowOutcome {
    /// How much slower the candidate's first token is, as a fraction.
    ///
    /// The answer is `None` when the baseline produced no first token, because
    /// there is no ratio to state then.
    pub fn ttft_regression(&self) -> Option<f64> {
        let baseline = self.baseline_ttft.as_secs_f64();
        if baseline <= 0.0 {
            return None;
        }
        Some((self.candidate_ttft.as_secs_f64() - baseline) / baseline)
    }

    /// How much slower the candidate's throughput is, as a fraction.
    ///
    /// The answer is `None` when either side has no measurable rate.
    pub fn throughput_regression(&self) -> Option<f64> {
        let baseline = self.baseline_throughput.tokens_per_second()?;
        let candidate = self.candidate_throughput.tokens_per_second()?;
        if baseline <= 0.0 {
            return None;
        }
        Some((candidate - baseline) / baseline)
    }

    /// Whether the candidate is slower on either measure.
    pub fn is_regression(&self) -> bool {
        self.ttft_regression().is_some_and(|value| value > 0.0)
            || self
                .throughput_regression()
                .is_some_and(|value| value < 0.0)
    }
}

/// Why a shadow operation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShadowError {
    /// The index leaves the buffer.
    OutOfBounds {
        /// The index that was refused.
        index: usize,
        /// How many elements the buffer holds.
        len: usize,
    },
}

impl std::fmt::Display for ShadowError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfBounds { index, len } => {
                write!(
                    formatter,
                    "the index {index} leaves a buffer of {len} elements"
                )
            }
        }
    }
}

impl std::error::Error for ShadowError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shadow_write_does_not_reach_the_live_state() {
        let mut session = ShadowSession::new(4);
        session.shadow_write(0, 7.0).expect("the index is inside");
        assert_eq!(session.live_values()[0], 0.0);
        assert_eq!(session.shadow_values()[0], 7.0);
    }

    #[test]
    fn a_slower_candidate_is_a_regression() {
        let outcome = ShadowOutcome {
            baseline_ttft: Duration::from_millis(10),
            candidate_ttft: Duration::from_millis(20),
            baseline_throughput: Throughput::new(100, Duration::from_secs(1)),
            candidate_throughput: Throughput::new(50, Duration::from_secs(1)),
        };
        assert!(outcome.is_regression());
        assert_eq!(outcome.ttft_regression(), Some(1.0));
        assert_eq!(outcome.throughput_regression(), Some(-0.5));
    }

    #[test]
    fn a_faster_candidate_is_not_a_regression() {
        let outcome = ShadowOutcome {
            baseline_ttft: Duration::from_millis(20),
            candidate_ttft: Duration::from_millis(10),
            baseline_throughput: Throughput::new(50, Duration::from_secs(1)),
            candidate_throughput: Throughput::new(100, Duration::from_secs(1)),
        };
        assert!(!outcome.is_regression());
    }

    #[test]
    fn the_summary_reports_the_middle_and_the_tail() {
        let samples: Vec<TimingSample> = (1..=5)
            .map(|value| TimingSample::new(Duration::from_millis(value)))
            .collect();
        let summary = TimingSummary::of(&samples);
        assert_eq!(summary.count, 5);
        assert_eq!(summary.median, Duration::from_millis(3));
        assert_eq!(summary.p95, Duration::from_millis(5));
        assert_eq!(summary.fastest, Duration::from_millis(1));
    }
}
