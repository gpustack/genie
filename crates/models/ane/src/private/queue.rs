//! The lane's serial work queue.
//!
//! Every client call — compile, load, describe, evaluate, unload — runs on
//! one worker thread, in the order it was sent. A caller waits for its own
//! answer under a deadline; a caller whose deadline passes goes on without
//! the answer, and the worker finishes or fails on its own. That is why the
//! queued work holds nothing that borrows from the caller: the objects it
//! touches are retained, and the caller's only state across the boundary is
//! the reply channel.

use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::time::Duration;

/// One queued unit of work.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// Why a call the lane sent did not answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaitError {
    /// The deadline passed before the worker answered.
    Deadline,
    /// The worker thread is gone: a queued job panicked and took it with it.
    WorkerGone,
}

impl std::fmt::Display for WaitError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WaitError::Deadline => write!(formatter, "the deadline passed before an answer"),
            WaitError::WorkerGone => write!(formatter, "the lane's worker thread is gone"),
        }
    }
}

/// The lane's serial worker.
#[derive(Clone)]
pub struct SerialQueue {
    sender: Arc<Sender<Job>>,
}

impl SerialQueue {
    /// Start the worker.
    pub fn new(name: &str) -> SerialQueue {
        let (sender, receiver) = channel::<Job>();
        let sender = Arc::new(sender);
        let worker_sender = Arc::clone(&sender);
        std::thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                while let Ok(job) = receiver.recv() {
                    // A job that panics must not take the worker down: the
                    // lane carries on, and the call that panicked simply
                    // never answers. Its caller's deadline does the rest.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                }
                let _ = worker_sender;
            })
            .expect("the lane's worker thread starts");
        SerialQueue { sender }
    }

    /// Run `body` on the worker and wait at most `deadline` for its answer.
    ///
    /// The worker runs the body even if the caller stops waiting, so the
    /// body must not borrow from the caller's frame.
    pub fn call<R, F>(&self, body: F, deadline: Duration) -> Result<R, WaitError>
    where
        R: Send + 'static,
        F: FnOnce() -> R + Send + 'static,
    {
        let (reply, answer) = channel();
        let job: Job = Box::new(move || {
            let _ = reply.send(body());
        });
        if self.sender.send(job).is_err() {
            return Err(WaitError::WorkerGone);
        }
        match answer.recv_timeout(deadline) {
            Ok(value) => Ok(value),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(WaitError::Deadline),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(WaitError::WorkerGone),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SerialQueue, WaitError};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// A call comes back with its value.
    #[test]
    fn a_call_answers() {
        let queue = SerialQueue::new("test-ane");
        let answer = queue
            .call(|| 7_u32, Duration::from_secs(1))
            .expect("answered");
        assert_eq!(answer, 7);
    }

    /// Two calls run in the order they were sent: the serial order the
    /// interface's own samples rely on.
    #[test]
    fn calls_run_in_order() {
        let queue = SerialQueue::new("test-ane");
        let order = Arc::new(AtomicU32::new(0));
        let first = Arc::clone(&order);
        let _ = queue.call(
            move || {
                std::thread::sleep(Duration::from_millis(20));
                first.store(1, Ordering::SeqCst);
                0_u8
            },
            Duration::from_secs(2),
        );
        let second = Arc::clone(&order);
        let seen = queue
            .call(
                move || second.load(Ordering::SeqCst),
                Duration::from_secs(2),
            )
            .expect("answered");
        assert_eq!(seen, 1, "the second call ran after the first");
    }

    /// A call whose deadline passes comes back as a deadline, and the worker
    /// carries on serving later calls.
    #[test]
    fn a_slow_call_times_out_and_the_worker_survives() {
        let queue = SerialQueue::new("test-ane");
        let slow = queue.call(
            || {
                std::thread::sleep(Duration::from_millis(200));
                0_u8
            },
            Duration::from_millis(10),
        );
        assert_eq!(slow, Err(WaitError::Deadline));
        let later = queue
            .call(|| 9_u8, Duration::from_secs(2))
            .expect("answered");
        assert_eq!(later, 9);
    }
}
