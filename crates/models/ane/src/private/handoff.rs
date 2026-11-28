//! The handoff of a Metal command's work to the Neural Engine, over one
//! shared event.
//!
//! Only the GPU, the service and this handoff raise the event. Each of a
//! command's evaluations waits for the GPU to raise the event to its `ready`
//! — the point its inputs are written — and raises it to its `done`, which
//! the GPU's join waits on. Any failure — an evaluation that cannot start,
//! one the service reports as failed, a host wait that outlives its bound —
//! retires the handoff for the life of the process: the event is raised at
//! once to the highest value it has allocated, so every later wait of the
//! GPU passes, and no evaluation starts again. The event never decreases, so
//! the release holds whatever the GPU or the service signals after it; an
//! evaluation whose wait it meets runs on inputs nothing reads once the
//! command's results are discarded.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use mtl::prelude::{ProtocolObject, Retained};
use mtl::MTLSharedEvent;

/// Why the handoff stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandoffError {
    /// The handoff already stopped, for this reason.
    Retired(String),
    /// A job could not start.
    Start(String),
    /// The service reported a failure.
    Failed(String),
    /// A job did not report within the bound.
    Deadline(String),
}

impl std::fmt::Display for HandoffError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HandoffError::Retired(reason) => write!(formatter, "the lane stopped ({reason})"),
            HandoffError::Start(reason) => {
                write!(formatter, "an evaluation could not start: {reason}")
            }
            HandoffError::Failed(reason) => write!(formatter, "an evaluation failed: {reason}"),
            HandoffError::Deadline(reason) => write!(formatter, "{reason}"),
        }
    }
}

/// One job's phase, from the queue's point of view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Queued,
    Succeeded,
    Failed,
}

/// The state under the lock.
struct Inner {
    /// The highest value of the event the handoff has allocated.
    value: u64,
    /// The jobs of the command queued last, by id, until `finish`.
    jobs: HashMap<u64, Phase>,
    /// The jobs of any command the service started and has not reported.
    outstanding: HashSet<u64>,
    last_job: u64,
    retired: bool,
    reason: String,
}

/// The shared state, which the service's report thread reaches on its own.
struct State {
    /// The event, held for the handoff's life.
    ///
    /// A Metal shared event is documented sendable: the lane signals it from
    /// the host's threads and the GPU from the device's own.
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    bound: Duration,
    inner: Mutex<Inner>,
    changed: Condvar,
}

/// The id the next `queue` will hand out, read under the lock.
fn inner_last(state: &Arc<State>) -> u64 {
    let inner = state.inner.lock().expect("the handoff's lock holds");
    inner.last_job
}

impl State {
    /// The service's report of job `id`; only its first counts.
    fn reported(state: &Arc<State>, id: u64, success: bool) {
        let mut inner = state.inner.lock().expect("the handoff's lock holds");
        if !inner.outstanding.remove(&id) {
            return;
        }
        if let Some(phase) = inner.jobs.get_mut(&id) {
            if *phase == Phase::Queued {
                *phase = if success {
                    Phase::Succeeded
                } else {
                    Phase::Failed
                };
                if !success && !inner.retired {
                    inner.retired = true;
                    inner.reason = "the service reported a failure".into();
                }
            }
        }
        state.changed.notify_all();
    }

    /// The retirement under the lock: set it once, release the event.
    ///
    /// The release is the host's raise of the event to the highest value it
    /// has allocated, joined with whatever has been raised already, so a
    /// wait the GPU holds passes at once.
    fn retire_locked(state: &State, mut inner: MutexGuard<'_, Inner>, reason: String) -> String {
        if !inner.retired {
            inner.retired = true;
            inner.reason = reason;
        }
        let release = inner.value.max(state.event.signaled_value()).max(1);
        state.event.set_signaled_value(release);
        state.changed.notify_all();
        inner.reason.clone()
    }
}

/// The report of one evaluation: true once it ran, false if it failed. Only
/// the first call counts.
pub(crate) type Report = Arc<dyn Fn(bool) + Send + Sync>;

/// The handoff of a lane's commands.
pub struct Handoff {
    state: Arc<State>,
}

impl Handoff {
    /// A handoff over `event`, whose waits each live at most `bound`.
    pub fn new(event: Retained<ProtocolObject<dyn MTLSharedEvent>>, bound: Duration) -> Handoff {
        Handoff {
            state: Arc::new(State {
                event,
                bound,
                inner: Mutex::new(Inner {
                    value: 0,
                    jobs: HashMap::new(),
                    outstanding: HashSet::new(),
                    last_job: 0,
                    retired: false,
                    reason: String::new(),
                }),
                changed: Condvar::new(),
            }),
        }
    }

    /// The event the GPU's encoder signals and waits on.
    pub fn event(&self) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
        self.state.event.clone()
    }

    /// A value of the event no step has taken.
    ///
    /// Once retired, the value is one the event has already reached, so a
    /// wait on it passes at once.
    pub fn next(&self) -> u64 {
        let mut inner = self.state.inner.lock().expect("the handoff's lock holds");
        inner.value += 1;
        let value = inner.value;
        if inner.retired {
            State::retire_locked(&self.state, inner, String::new());
        }
        value
    }

    /// Start one job of the command being encoded.
    ///
    /// `start` enqueues the evaluation with the service; it runs here, on
    /// the encoding thread, and is not kept. The report runs on the
    /// service's own thread once the evaluation settles, first call only. A
    /// job that cannot start, or one queued once retired, fails the
    /// handoff: this never reports an error for the service's faults, which
    /// arrive through the report instead.
    pub fn queue(
        &self,
        ready: u64,
        done: u64,
        start: impl FnOnce(&ProtocolObject<dyn MTLSharedEvent>, u64, u64, Report) -> Result<(), String>,
    ) -> Result<u64, HandoffError> {
        let report: Report = {
            let state = Arc::clone(&self.state);
            let mut inner = self.state.inner.lock().expect("the handoff's lock holds");
            inner.last_job += 1;
            let id = inner.last_job;
            if inner.retired {
                return Err(HandoffError::Retired(inner.reason.clone()));
            }
            inner.jobs.insert(id, Phase::Queued);
            inner.outstanding.insert(id);
            Arc::new(move |success: bool| State::reported(&state, id, success))
        };
        let id = inner_last(&self.state);
        match start(self.state.event.as_ref(), ready, done, report) {
            Ok(()) => Ok(id),
            Err(reason) => {
                let mut inner = self.state.inner.lock().expect("the handoff's lock holds");
                // A start that failed retires the handoff: the release
                // frees the GPU's waits, and the reports the service still
                // owes are not waited for, because a service that cannot
                // start a job may never send them.
                inner.outstanding.clear();
                Err(HandoffError::Start(State::retire_locked(
                    &self.state,
                    inner,
                    reason,
                )))
            }
        }
    }

    /// Wait, within the handoff's bound, for job `id` to report.
    ///
    /// This is the lane's per-layer wait: the caller encodes its beside work
    /// first, so the GPU has work queued while the host waits here.
    pub fn wait_job(&self, id: u64) -> Result<(), HandoffError> {
        let inner = self.state.inner.lock().expect("the handoff's lock holds");
        if !inner.outstanding.contains(&id) {
            // Already settled (or forgotten): `finish` judges the phases.
            return Ok(());
        }
        let (guard, wait) = self
            .state
            .changed
            .wait_timeout_while(inner, self.state.bound, |current: &mut Inner| {
                current.outstanding.contains(&id)
            })
            .expect("the handoff's lock holds");
        if wait.timed_out() && guard.outstanding.contains(&id) {
            let reason = format!(
                "an evaluation did not report within {:?} of its command",
                self.state.bound
            );
            return Err(HandoffError::Deadline(State::retire_locked(
                &self.state,
                guard,
                reason,
            )));
        }
        drop(guard);
        Ok(())
    }

    /// After the command has completed: whether every job it queued
    /// succeeded.
    ///
    /// Waits at most one bound for the reports; a job that has not reported
    /// by then has failed. Forgets the command's jobs either way, so the
    /// next command starts clean.
    pub fn finish(&self) -> Result<(), HandoffError> {
        let mut inner = self.state.inner.lock().expect("the handoff's lock holds");
        // One lock scope for the whole judgment: the wait hands the guard
        // back, so the phases are read under the same acquisition.
        if !inner.outstanding.is_empty() {
            inner = {
                let (returned, wait) = self
                    .state
                    .changed
                    .wait_timeout_while(inner, self.state.bound, |current: &mut Inner| {
                        !current.outstanding.is_empty()
                    })
                    .expect("the handoff's lock holds");
                let mut inner = returned;
                if wait.timed_out() && !inner.outstanding.is_empty() {
                    let reason = format!(
                        "an evaluation did not report within {:?} of its command",
                        self.state.bound
                    );
                    inner.outstanding.clear();
                    return Err(HandoffError::Deadline(State::retire_locked(
                        &self.state,
                        inner,
                        reason,
                    )));
                }
                inner
            };
        }
        let mut failed = None;
        for phase in inner.jobs.values() {
            if *phase == Phase::Failed {
                failed = Some(inner.reason.clone());
                break;
            }
        }
        inner.jobs.clear();
        if let Some(reason) = failed {
            return Err(HandoffError::Failed(reason));
        }
        if inner.retired {
            return Err(HandoffError::Retired(inner.reason.clone()));
        }
        Ok(())
    }

    /// Retire with `reason`, and raise the event so every wait passes.
    pub fn retire(&self, reason: String) {
        let inner = self.state.inner.lock().expect("the handoff's lock holds");
        State::retire_locked(&self.state, inner, reason);
    }

    /// Whether the handoff stopped, and why.
    pub fn reason(&self) -> Option<String> {
        let inner = self.state.inner.lock().expect("the handoff's lock holds");
        inner.retired.then(|| inner.reason.clone())
    }

    /// Whether no ANE evaluations are currently outstanding.
    pub fn is_idle(&self) -> bool {
        let inner = self.state.inner.lock().expect("the handoff's lock holds");
        inner.outstanding.is_empty()
    }
}
