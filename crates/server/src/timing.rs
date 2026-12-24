//! The request's time to first token, and the total time beside it.
//!
//! The server has two clocks for a request, and both are read from the
//! same instant: the request's arrival at the handler, and the moment the
//! first sampled token completes. The difference is the time to first token.
//!
//! The measurement lives here rather than in the handler because the handler
//! is not the only place a token arrives: pre-prefill admission preflight
//! pulls the first event before the producer starts, so the mark has to sit on
//! the stream itself rather than on one code path.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::engine::{EngineError, Job, StreamEvent};

/// The timings one request reports.
///
/// The two numbers share one origin, so a reader can compare them without
/// knowing where the clock started.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timings {
    /// Milliseconds from the request's arrival to the first sampled token.
    ///
    /// `None` when the request produced no token at all. A zero would claim
    /// the token arrived with the request, which is a different claim.
    pub ttft_ms: Option<f64>,
    /// Milliseconds from the request's arrival to the generation's end.
    pub total_ms: f64,
}

impl Timings {
    /// The metric for a request that started at `start`.
    ///
    /// `first_token` is the instant the first sampled token completed, and
    /// `end` is the instant the generation finished. A clock that runs
    /// backwards is clamped at zero rather than reported as a negative
    /// time, so a reader never sees a duration that cannot have happened.
    pub fn measure(start: Instant, first_token: Option<Instant>, end: Instant) -> Self {
        Self {
            ttft_ms: first_token.map(|first| millis_between(start, first)),
            total_ms: millis_between(start, end),
        }
    }
}

/// The milliseconds between two instants, rounded to the microsecond.
///
/// The rounding keeps the reported number short and stable: two runs that
/// differ by a nanosecond report the same value.
fn millis_between(start: Instant, end: Instant) -> f64 {
    let elapsed = end.saturating_duration_since(start);
    (elapsed.as_secs_f64() * 1_000_000.0).round() / 1_000.0
}

/// The clock one request runs on.
///
/// The clock starts when the request arrives and is marked once, when the
/// first sampled token completes. It is shared between the handler and the
/// blocking thread that pulls the engine's events.
pub struct RequestTimer {
    started: Instant,
    first_token: Mutex<Option<Instant>>,
}

impl RequestTimer {
    /// Start the clock.
    pub fn start() -> Arc<Self> {
        Arc::new(Self {
            started: Instant::now(),
            first_token: Mutex::new(None),
        })
    }

    /// Mark the first sampled token.
    ///
    /// Only the first mark counts. A later token does not move the time to
    /// first token, and the mark is not taken twice for the same token.
    pub fn mark_first_token(&self) {
        if let Ok(mut slot) = self.first_token.lock() {
            if slot.is_none() {
                *slot = Some(Instant::now());
            }
        }
    }

    /// The metric as of now.
    pub fn timings(&self) -> Timings {
        let first_token = self.first_token.lock().ok().and_then(|slot| *slot);
        Timings::measure(self.started, first_token, Instant::now())
    }
}

/// A job that records when its first sampled token completed.
///
/// The wrapper is the one place that knows when a token arrived, so the
/// admission preflight and the producer mark the same clock.
pub struct TimedJob {
    inner: Box<dyn Job + Send>,
    timer: Arc<RequestTimer>,
}

impl TimedJob {
    /// Wrap a job with the clock it reports into.
    pub fn new(inner: Box<dyn Job + Send>, timer: Arc<RequestTimer>) -> Self {
        Self { inner, timer }
    }

    /// The job the wrapper holds.
    pub fn inner_mut(&mut self) -> &mut Box<dyn Job + Send> {
        &mut self.inner
    }
}

impl Job for TimedJob {
    fn next_event(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        let event = self.inner.next_event()?;
        if matches!(event, Some(StreamEvent::Delta(_))) {
            self.timer.mark_first_token();
        }
        Ok(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// The instant the clocks below count from.
    fn base() -> Instant {
        Instant::now()
    }

    #[test]
    fn the_metric_counts_the_first_token_and_the_total() {
        let start = base();
        let first = start + Duration::from_millis(120);
        let end = start + Duration::from_millis(456);

        let timings = Timings::measure(start, Some(first), end);

        assert_eq!(timings.ttft_ms, Some(120.0));
        assert_eq!(timings.total_ms, 456.0);
    }

    #[test]
    fn a_request_without_a_token_has_no_time_to_first_token() {
        let start = base();
        let end = start + Duration::from_millis(456);

        let timings = Timings::measure(start, None, end);

        assert_eq!(timings.ttft_ms, None);
        assert_eq!(timings.total_ms, 456.0);
    }

    #[test]
    fn the_total_never_falls_below_the_time_to_first_token() {
        let start = base();
        let first = start + Duration::from_millis(120);
        let end = start + Duration::from_millis(456);

        let timings = Timings::measure(start, Some(first), end);

        assert!(timings.total_ms >= timings.ttft_ms.expect("a first token"));
    }

    #[test]
    fn a_clock_that_runs_backwards_reports_zero_rather_than_a_negative_time() {
        let start = base();
        let end = start - Duration::from_millis(5);

        let timings = Timings::measure(start, None, end);

        assert_eq!(timings.total_ms, 0.0);
    }

    #[test]
    fn the_first_token_is_marked_once() {
        let timer = RequestTimer::start();
        timer.mark_first_token();
        let first = timer.timings().ttft_ms.expect("a marked first token");
        timer.mark_first_token();
        let second = timer.timings().ttft_ms.expect("a marked first token");

        assert_eq!(first, second, "a later token must not move the first one");
    }

    #[test]
    fn an_unmarked_clock_has_no_time_to_first_token() {
        let timer = RequestTimer::start();

        assert_eq!(timer.timings().ttft_ms, None);
    }
}
