//! Streaming, and the two ways to stop a request.
//!
//! A `Stream` is a bounded queue of events fed by the execution thread. Two
//! things must never happen: a worker must not block forever on a consumer
//! that stopped reading, and a reader must not block forever after a cancel.
//!
//! The queue handles the first by refusing chunks once the request is
//! cancelled, and by making room for the terminal event instead of waiting
//! for it. It handles the second by waking blocked waiters whenever a cancel
//! is raised—including through a `Cancel` clone held outside the crate—and
//! re-reading the cancel flag on every wake.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Duration;

/// Safety-net poll interval for condition-variable waits.
///
/// [`Cancel::cancel`] wakes registered queues directly through their condition
/// variables after synchronizing with the queue mutex, so external cancels
/// unblock waiters immediately. This bounded timeout remains as a fallback
/// guard against unexpected waits.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Shared cancellation flag and weak handles to attached queues.
#[derive(Debug, Default)]
struct CancelInner {
    cancelled: AtomicBool,
    waiters: Mutex<Vec<Weak<QueueSync>>>,
}

/// A shared stop flag.
///
/// A server that owns the client connection can hold its own `Cancel` and hand
/// a clone to the engine, or simply drop the `Stream`. Both stop the worker at
/// the next token boundary, wake any queue waiter parked on admission or
/// backpressure, and let the next request run on the same engine.
#[derive(Debug, Clone, Default)]
pub struct Cancel(Arc<CancelInner>);

impl Cancel {
    /// A flag that is not yet cancelled.
    pub fn new() -> Self {
        Self(Arc::new(CancelInner::default()))
    }

    /// Ask the worker to stop and wake any attached queue waiters. Idempotent.
    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::Release);
        let waiters = {
            let mut guard = self
                .0
                .waiters
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::take(&mut *guard)
        };
        for weak in waiters {
            if let Some(sync) = weak.upgrade() {
                sync.wake_all();
            }
        }
    }

    /// Whether a stop has been asked for.
    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::Acquire)
    }

    fn register(&self, sync: &Arc<QueueSync>) {
        if self.is_cancelled() {
            return;
        }
        let mut guard = self
            .0
            .waiters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.is_cancelled() {
            return;
        }
        guard.retain(|entry| entry.strong_count() > 0);
        guard.push(Arc::downgrade(sync));
    }
}

/// Why generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model emitted an end-of-sequence identifier.
    Eos,
    /// The model asked for one or more tools and stopped.
    ToolCalls,
    /// One of the request's stop strings matched. The string is never emitted.
    StopString,
    /// The request's `max_tokens` was reached.
    MaxTokens,
    /// The prompt plus the generated tokens filled the context.
    ContextFull,
    /// A cancel arrived before the request finished.
    Cancelled,
}

impl FinishReason {
    /// The wire name of this reason.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::ToolCalls => "tool_calls",
            Self::StopString => "stop",
            Self::MaxTokens => "max_tokens",
            Self::ContextFull => "context_full",
            Self::Cancelled => "cancelled",
        }
    }
}

impl fmt::Display for FinishReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How a request ended, and what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// Why generation stopped.
    pub finish_reason: FinishReason,
    /// How many tokens the rendered prompt took.
    pub prompt_tokens: usize,
    /// How many tokens the model produced.
    pub generated_tokens: usize,
    /// Prompt tokens reused from the prefix cache (hot or cold restore).
    pub cached_tokens: usize,
    /// New prompt tokens newly written into prefix cache checkpoints.
    pub cache_creation_tokens: usize,
    /// The matched stop string, when one ended the request.
    pub stop_string: Option<String>,
    /// The generated token ids, in an acceptance build.
    ///
    /// Acceptance-only, and behind the feature: at temperature zero the contract
    /// is **exact equality on ids**, and two different id sequences can decode to
    /// the same text when a tokenizer merges or splits, so the text the default
    /// protocol carries cannot stand in for it.
    ///
    /// Recorded on **every** run an acceptance build serves, armed or not. The
    /// ids are the product of the build rather than part of arming a trace: a
    /// consumer that only wants the sequence a run produced should not have to
    /// arm assertions, injection counters and block records to see it.
    ///
    /// `None` in a default build, which has no such field, no such allocation and
    /// no such copy.
    #[cfg(feature = "acceptance")]
    pub token_ids: Option<Vec<u32>>,
}

/// One event on a stream. One `Done` or one `Failed` ends it.
#[derive(Debug)]
pub enum StreamEvent {
    /// Decoded text. Never contains a stop string. A character split across
    /// tokens is emitted whole.
    Chunk {
        /// The decoded text for this piece of the answer.
        text: String,
    },
    /// The request finished normally.
    Done(Outcome),
    /// The request failed.
    Failed(crate::error::GenerationError),
}

impl Outcome {
    /// Build an outcome, with the acceptance-only fields at their defaults.
    ///
    /// One constructor rather than struct literals at each return site, because
    /// the token ids are behind a feature and a literal at each site would need
    /// its own `cfg` on a field the default path never reads.
    pub(crate) fn new(
        finish_reason: FinishReason,
        prompt_tokens: usize,
        generated_tokens: usize,
        stop_string: Option<String>,
    ) -> Self {
        Self {
            finish_reason,
            prompt_tokens,
            generated_tokens,
            cached_tokens: 0,
            cache_creation_tokens: 0,
            stop_string,
            #[cfg(feature = "acceptance")]
            token_ids: None,
        }
    }

    /// Attach prefix-cache reuse and cache-creation counts, bounded by `prompt_tokens`.
    pub fn with_cache_usage(mut self, cached_tokens: usize, cache_creation_tokens: usize) -> Self {
        let cached = cached_tokens.min(self.prompt_tokens);
        let created = cache_creation_tokens.min(self.prompt_tokens.saturating_sub(cached));
        self.cached_tokens = cached;
        self.cache_creation_tokens = created;
        self
    }

    /// The outcome with the generated token ids, for an acceptance build.
    ///
    /// The ids are recorded on every run an acceptance build serves, so the
    /// engine attaches them as the run ends rather than leaving them to the
    /// caller. The vector is moved, not copied: it is the same vector the
    /// response's text was decoded from.
    ///
    /// A default build has no such field, so the method drops the ids there
    /// and the outcome is unchanged.
    #[cfg(feature = "acceptance")]
    pub fn with_token_ids(mut self, ids: Vec<u32>) -> Self {
        self.token_ids = Some(ids);
        self
    }

    /// A default build has no ids field, so the ids are dropped.
    #[cfg(not(feature = "acceptance"))]
    pub fn with_token_ids(self, _ids: Vec<u32>) -> Self {
        self
    }
}

impl StreamEvent {
    /// The chunk text, when this is a chunk.
    pub fn chunk_text(&self) -> Option<&str> {
        match self {
            Self::Chunk { text } => Some(text),
            _ => None,
        }
    }

    /// The outcome, when this ended a request normally.
    pub fn outcome(&self) -> Option<&Outcome> {
        match self {
            Self::Done(outcome) => Some(outcome),
            _ => None,
        }
    }

    /// The error, when this ended a request with a failure.
    pub fn failure(&self) -> Option<&crate::error::GenerationError> {
        match self {
            Self::Failed(error) => Some(error),
            _ => None,
        }
    }

    /// Whether this is the event that ends the stream.
    pub fn is_terminal(&self) -> bool {
        !matches!(self, Self::Chunk { .. })
    }
}

/// Synchronization primitives shared between [`EventQueue`] and [`Cancel`].
#[derive(Debug, Default)]
struct QueueSync {
    state: Mutex<EventState>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl QueueSync {
    fn lock(&self) -> std::sync::MutexGuard<'_, EventState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Synchronize with waiters checking the cancel flag under `state`, then
    /// wake every blocked reader and producer.
    fn wake_all(&self) {
        drop(self.lock());
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

/// The bounded queue between the execution thread and one reader.
#[derive(Debug)]
pub(crate) struct EventQueue {
    sync: Arc<QueueSync>,
    capacity: usize,
    cancel: Cancel,
}

#[derive(Debug, Default)]
struct EventState {
    /// Bounded output. A chunk that was accepted here is never dropped.
    events: VecDeque<StreamEvent>,
    /// The outcome, held apart from the chunks so that delivering it can
    /// never displace output a slow client has not read yet.
    terminal: Option<StreamEvent>,
    /// The execution thread has started serving this request.
    started: bool,
    /// Pre-prefill admission (validation, template rendering, tokenization,
    /// context-bound checks, and visual planning) succeeded.
    admitted: bool,
    closed: bool,
}

impl EventQueue {
    /// `capacity` is raised to at least one, because a queue that can never
    /// hold an event would make every send wait.
    pub(crate) fn new(capacity: usize, cancel: Cancel) -> Self {
        let sync = Arc::new(QueueSync::default());
        cancel.register(&sync);
        Self {
            sync,
            capacity: capacity.max(1),
            cancel,
        }
    }

    /// Queue a chunk for a live reader.
    ///
    /// Returns false once the request is cancelled or the reader has closed
    /// the stream. That is what keeps a worker from blocking forever on a
    /// consumer that stopped reading: after a cancel it simply stops offering.
    /// An external `Cancel` wakes `not_full` directly, with `CANCEL_POLL_INTERVAL`
    /// retained as a fallback safety net.
    pub(crate) fn send_chunk(&self, event: StreamEvent) -> bool {
        self.send_chunk_with_poll_interval(event, CANCEL_POLL_INTERVAL)
    }

    fn send_chunk_with_poll_interval(&self, event: StreamEvent, poll_interval: Duration) -> bool {
        let mut state = self.lock();
        while state.events.len() >= self.capacity {
            if state.closed || self.cancel.is_cancelled() {
                return false;
            }
            let (next, _) = self
                .sync
                .not_full
                .wait_timeout(state, poll_interval)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
        }
        // Checked again after the wait: a cancel that arrives while there was
        // still room must stop the offer too, not only a cancel that had to
        // wait for room.
        if state.closed || self.cancel.is_cancelled() {
            return false;
        }
        state.events.push_back(event);
        self.sync.not_empty.notify_one();
        true
    }

    /// Queue the event that ends the stream.
    ///
    /// Never waits and never drops a queued chunk. The outcome lives in its
    /// own slot, so a reader that is behind still receives every chunk it was
    /// sent, in order, before the outcome.
    pub(crate) fn send_terminal(&self, event: StreamEvent) {
        let mut state = self.lock();
        if state.closed {
            return;
        }
        state.terminal = Some(event);
        state.closed = true;
        self.sync.not_empty.notify_all();
    }

    /// The execution thread has taken this request and owns its outcome.
    pub(crate) fn mark_started(&self) {
        let mut state = self.lock();
        state.started = true;
    }

    /// Record that request validation, prompt rendering, tokenization,
    /// context-length checks, and visual planning succeeded.
    pub(crate) fn mark_admitted(&self) {
        let mut state = self.lock();
        if state.closed || state.admitted {
            return;
        }
        state.admitted = true;
        self.sync.not_empty.notify_all();
    }

    /// Answer this request at shutdown, unless the execution thread has it.
    ///
    /// Reports whether it answered. A request the worker never reached has no
    /// other answer coming, so it is cancelled here; one the worker is running
    /// keeps the real usage that worker reports, and if that worker never
    /// comes back the guard on its way out fails it.
    ///
    /// Asking and answering happen under one lock, which is the whole point.
    /// Asked with one call and answered with another, the worker can take the
    /// request between the two: the answer is then declined because the worker
    /// now owns it, and the request has already been taken off the registry
    /// that the guard would have failed. Its reader would wait for an outcome
    /// that nobody owes it.
    pub(crate) fn claim_for_shutdown(&self) -> bool {
        let mut state = self.lock();
        if state.started || state.closed {
            return false;
        }
        state.terminal = Some(StreamEvent::Done(crate::stream::Outcome::new(
            FinishReason::Cancelled,
            0,
            0,
            None,
        )));
        state.closed = true;
        self.sync.not_empty.notify_all();
        true
    }

    /// Stop the request and release both a blocked reader and a blocked
    /// producer at once.
    pub(crate) fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Close without an outcome. The reader stops waiting at once.
    pub(crate) fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.events.clear();
        state.terminal = None;
        self.sync.not_empty.notify_all();
        self.sync.not_full.notify_all();
    }

    /// Block until request admission succeeds (`mark_admitted`), output or
    /// non-cancelled completion is queued, a pre-admission failure arrives, or
    /// cancellation is requested.
    pub(crate) fn wait_admitted(&self) -> Result<(), crate::error::GenerationError> {
        self.wait_admitted_with_poll_interval(CANCEL_POLL_INTERVAL)
    }

    fn wait_admitted_with_poll_interval(
        &self,
        poll_interval: Duration,
    ) -> Result<(), crate::error::GenerationError> {
        let mut state = self.lock();
        loop {
            if state.admitted || !state.events.is_empty() {
                state.admitted = true;
                return Ok(());
            }
            match state.terminal.take() {
                Some(StreamEvent::Failed(error)) => return Err(error),
                Some(StreamEvent::Done(outcome))
                    if outcome.finish_reason == FinishReason::Cancelled =>
                {
                    return Err(crate::error::GenerationError::Cancelled);
                }
                Some(other) => {
                    // Zero-token normal completion (e.g. max_tokens == 0 or immediate Eos)
                    // or scripted resident: restore `state.terminal` for `recv()`.
                    state.terminal = Some(other);
                    state.admitted = true;
                    return Ok(());
                }
                None => {}
            }
            if state.closed {
                // Closed via `EventQueue::close()` without terminal; let `recv()` see `None`.
                state.admitted = true;
                return Ok(());
            }
            if self.cancel.is_cancelled() {
                return Err(crate::error::GenerationError::Cancelled);
            }
            let (next, _) = self
                .sync
                .not_empty
                .wait_timeout(state, poll_interval)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
        }
    }

    /// The next event, or `None` once the stream has ended and drained.
    pub(crate) fn recv(&self) -> Option<StreamEvent> {
        let mut state = self.lock();
        loop {
            if let Some(event) = state.events.pop_front() {
                self.sync.not_full.notify_one();
                return Some(event);
            }
            if let Some(terminal) = state.terminal.take() {
                return Some(terminal);
            }
            if state.closed {
                return None;
            }
            // Waking on a timeout keeps a blocked reader bounded even if an
            // unexpected wake is missed.
            let (next, _) = self
                .sync
                .not_empty
                .wait_timeout(state, CANCEL_POLL_INTERVAL)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, EventState> {
        self.sync.lock()
    }
}

/// One in-flight request's output.
///
/// Dropping the stream cancels the request, which is what makes a dropped
/// connection free the worker without the server having to say anything.
#[derive(Debug)]
pub struct Stream {
    queue: Arc<EventQueue>,
    cancel: Cancel,
}

impl Stream {
    pub(crate) fn new(queue: Arc<EventQueue>, cancel: Cancel) -> Self {
        Self { queue, cancel }
    }

    /// Block until pre-prefill request admission succeeds or fails.
    pub fn wait_admitted(&self) -> Result<(), crate::error::GenerationError> {
        self.queue.wait_admitted()
    }

    /// Block for the next event. `None` once the stream has ended.
    pub fn next_event(&self) -> Option<StreamEvent> {
        self.queue.recv()
    }

    /// Ask the worker to stop at the next token boundary. Non-blocking.
    pub fn cancel(&self) {
        self.queue.cancel();
    }

    /// A clone of the flag, for a caller that wants to stop the request
    /// without holding the stream.
    pub fn cancel_handle(&self) -> Cancel {
        self.cancel.clone()
    }

    /// Whether this stream has been asked to stop.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Stop waiting and ask the worker to stop.
    pub fn close(self) {
        self.cancel.cancel();
        self.queue.close();
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_cancel_is_not_cancelled() {
        let cancel = Cancel::new();
        assert!(!cancel.is_cancelled());
    }

    #[test]
    fn cancelling_one_clone_is_seen_by_the_other() {
        let cancel = Cancel::new();
        let clone = cancel.clone();
        clone.cancel();
        assert!(cancel.is_cancelled());
        assert!(clone.is_cancelled());
    }

    #[test]
    fn cancelling_twice_is_harmless() {
        let cancel = Cancel::new();
        cancel.cancel();
        cancel.cancel();
        assert!(cancel.is_cancelled());
    }

    #[test]
    fn a_default_cancel_is_not_cancelled() {
        assert!(!Cancel::default().is_cancelled());
    }

    #[test]
    fn finish_reasons_render_as_their_wire_names() {
        assert_eq!(FinishReason::Eos.as_str(), "eos");
        assert_eq!(FinishReason::StopString.as_str(), "stop");
        assert_eq!(FinishReason::MaxTokens.as_str(), "max_tokens");
        assert_eq!(FinishReason::ContextFull.as_str(), "context_full");
        assert_eq!(FinishReason::Cancelled.as_str(), "cancelled");
    }

    /// A request the worker never took is the shutdown's to answer, and it
    /// is answered the moment it is claimed. A request the worker has taken
    /// is the worker's, and claiming it must decline so the request keeps the
    /// real usage that worker reports — or, if the worker is lost, the
    /// failure the guard raises in its place.
    #[test]
    fn a_queue_is_claimed_exactly_once_and_only_while_untaken() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(8, cancel.clone()));
        assert!(queue.claim_for_shutdown(), "an untaken queue is claimed");
        assert!(
            !queue.claim_for_shutdown(),
            "a queue already answered is not claimed twice"
        );
        match queue.recv() {
            Some(StreamEvent::Done(outcome)) => assert_eq!(
                outcome.finish_reason,
                FinishReason::Cancelled,
                "a request the worker never reached is cancelled"
            ),
            other => panic!("a claimed queue owes its reader an outcome, got {other:?}"),
        }

        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(8, cancel.clone()));
        queue.mark_started();
        assert!(
            !queue.claim_for_shutdown(),
            "a queue the worker owns is left for the worker"
        );
        // Closed rather than read, because a queue with no outcome and no
        // end would block a reader, and the worker is the one who ends it.
        queue.close();
        assert!(
            queue.recv().is_none(),
            "a declined queue owes nothing to the shutdown"
        );
    }

    #[test]
    fn a_live_stream_hands_over_chunks_then_ends() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(8, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);

        assert!(
            queue.send_chunk(StreamEvent::Chunk {
                text: "a".to_string()
            }),
            "queued"
        );
        queue.send_terminal(StreamEvent::Done(Outcome::new(
            FinishReason::Eos,
            3,
            1,
            None,
        )));

        assert_eq!(stream.next_event().expect("chunk").chunk_text(), Some("a"));
        let outcome = stream
            .next_event()
            .expect("done")
            .outcome()
            .expect("an outcome")
            .clone();
        assert_eq!(outcome.finish_reason, FinishReason::Eos);
        assert_eq!(outcome.prompt_tokens, 3);
        assert_eq!(outcome.generated_tokens, 1);
        assert!(
            stream.next_event().is_none(),
            "the stream ends after the outcome"
        );
    }

    #[test]
    fn a_failed_stream_ends_on_its_error() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);
        queue.send_terminal(StreamEvent::Failed(
            crate::error::GenerationError::Cancelled,
        ));
        assert!(matches!(
            stream.next_event().expect("failed"),
            StreamEvent::Failed(crate::error::GenerationError::Cancelled)
        ));
        assert!(stream.next_event().is_none());
    }

    #[test]
    fn a_cancelled_stream_refuses_further_chunks() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        cancel.cancel();
        assert!(
            !queue.send_chunk(StreamEvent::Chunk {
                text: "x".to_string()
            }),
            "a cancelled request must not queue more output"
        );
    }

    #[test]
    fn a_terminal_event_never_waits_for_room() {
        let cancel = Cancel::new();
        // Room for one event only, so the queue is already full below.
        let queue = Arc::new(EventQueue::new(1, cancel.clone()));
        assert!(
            queue.send_chunk(StreamEvent::Chunk {
                text: "first".to_string()
            }),
            "queued"
        );

        let sender = {
            let queue = Arc::clone(&queue);
            std::thread::spawn(move || {
                queue.send_terminal(StreamEvent::Done(Outcome::new(
                    FinishReason::Cancelled,
                    0,
                    1,
                    None,
                )));
            })
        };
        sender
            .join()
            .expect("the worker must not block on the outcome");

        let stream = Stream::new(Arc::clone(&queue), cancel);
        // The queued chunk is delivered first, because the outcome sits in
        // its own slot rather than taking the chunk's place.
        assert_eq!(
            stream.next_event().expect("a chunk").chunk_text(),
            Some("first")
        );
        assert!(stream.next_event().expect("the outcome").is_terminal());
    }

    #[test]
    fn an_outcome_never_displaces_queued_output() {
        let cancel = Cancel::new();
        // Room for four chunks. A reader that has fallen behind must still
        // receive every one of them, in order, and then the outcome.
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);
        for index in 0..4 {
            assert!(
                queue.send_chunk(StreamEvent::Chunk {
                    text: index.to_string()
                }),
                "chunk {index} is accepted"
            );
        }
        queue.send_terminal(StreamEvent::Done(Outcome::new(
            FinishReason::Eos,
            2,
            4,
            None,
        )));

        let mut seen = Vec::new();
        while let Some(event) = stream.next_event() {
            if event.is_terminal() {
                assert_eq!(
                    event.outcome().expect("an outcome").generated_tokens,
                    4,
                    "the outcome reports every chunk"
                );
                break;
            }
            seen.push(event.chunk_text().expect("a chunk").to_string());
        }
        assert_eq!(seen, vec!["0", "1", "2", "3"], "no accepted chunk is lost");
    }

    #[test]
    fn a_cancel_releases_a_producer_parked_on_a_full_queue() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(1, cancel.clone()));
        assert!(queue.send_chunk(StreamEvent::Chunk {
            text: "fills it".to_string()
        }));

        // The producer is parked because nobody is reading. A cancel through
        // the queue's own path wakes it, which is what shutdown uses.
        let parked = {
            let queue = Arc::clone(&queue);
            std::thread::spawn(move || {
                queue.send_chunk(StreamEvent::Chunk {
                    text: "late".to_string(),
                })
            })
        };
        std::thread::sleep(Duration::from_millis(30));
        queue.cancel();
        assert!(
            !parked.join().expect("the producer was released"),
            "a cancelled producer stops offering"
        );
    }

    #[test]
    fn an_external_cancel_releases_a_parked_producer_too() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(1, cancel.clone()));
        assert!(queue.send_chunk(StreamEvent::Chunk {
            text: "fills it".to_string()
        }));

        let parked = {
            let queue = Arc::clone(&queue);
            std::thread::spawn(move || {
                queue.send_chunk(StreamEvent::Chunk {
                    text: "late".to_string(),
                })
            })
        };
        // An external clone wakes the registered queue directly.
        cancel.cancel();
        assert!(
            !parked.join().expect("the producer was released"),
            "an external cancel releases the producer"
        );
    }

    #[test]
    fn closing_stops_a_reader_at_once() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);
        assert!(
            queue.send_chunk(StreamEvent::Chunk {
                text: "dropped".to_string()
            }),
            "queued"
        );
        // A reader that closes gives up its queued events too, so the next
        // request is not held up behind output nobody will read.
        stream.close();
    }

    #[test]
    fn a_closed_queue_hands_over_nothing_after_closing() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);
        assert!(
            queue.send_chunk(StreamEvent::Chunk {
                text: "dropped".to_string()
            }),
            "queued"
        );
        queue.close();
        assert!(stream.next_event().is_none(), "close stops waiting at once");
        assert!(!queue.send_chunk(StreamEvent::Chunk {
            text: "late".to_string()
        }));
    }

    #[test]
    fn a_cancelled_outcome_still_reaches_a_blocked_reader() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel.clone());

        let worker = {
            let queue = Arc::clone(&queue);
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                // Stands in for a worker sitting on a token boundary.
                while !cancel.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                queue.send_terminal(StreamEvent::Done(Outcome::new(
                    FinishReason::Cancelled,
                    12,
                    4,
                    None,
                )));
            })
        };

        std::thread::sleep(Duration::from_millis(20));
        stream.cancel();
        let event = stream
            .next_event()
            .expect("the outcome arrives after a cancel");
        let outcome = event.outcome().expect("an outcome");
        assert_eq!(outcome.finish_reason, FinishReason::Cancelled);
        assert_eq!(outcome.prompt_tokens, 12);
        worker.join().expect("the worker ends");
    }

    #[test]
    fn an_external_cancel_handle_reaches_a_blocked_reader() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel.clone());
        // The handle a server holds while the request runs.
        let handle = stream.cancel_handle();
        handle.cancel();

        assert!(stream.is_cancelled());
        let worker = {
            let queue = Arc::clone(&queue);
            std::thread::spawn(move || {
                queue.send_terminal(StreamEvent::Done(Outcome::new(
                    FinishReason::Cancelled,
                    1,
                    0,
                    None,
                )));
            })
        };
        assert!(stream
            .next_event()
            .expect("the outcome arrives")
            .is_terminal());
        worker.join().expect("the worker ends");
    }

    #[test]
    fn dropping_a_stream_cancels_the_request() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        {
            let _stream = Stream::new(Arc::clone(&queue), cancel.clone());
            assert!(!cancel.is_cancelled());
        }
        assert!(
            cancel.is_cancelled(),
            "dropping the stream asks the worker to stop"
        );
    }

    #[test]
    fn a_stop_string_is_reported_on_the_outcome() {
        let outcome = Outcome::new(FinishReason::StopString, 5, 7, Some("</tool>".to_string()));
        assert_eq!(outcome.stop_string.as_deref(), Some("</tool>"));
    }

    #[test]
    fn event_accessors_name_the_variant_they_matched() {
        let chunk = StreamEvent::Chunk {
            text: "hi".to_string(),
        };
        assert_eq!(chunk.chunk_text(), Some("hi"));
        assert!(chunk.outcome().is_none());
        assert!(chunk.failure().is_none());
        assert!(!chunk.is_terminal());

        let done = StreamEvent::Done(Outcome::new(FinishReason::MaxTokens, 1, 1, None));
        assert!(done.chunk_text().is_none());
        assert!(done.outcome().is_some());
        assert!(done.is_terminal());

        let failed = StreamEvent::Failed(crate::error::GenerationError::NoCandidates);
        assert!(failed.failure().is_some());
        assert!(failed.is_terminal());
    }

    #[test]
    fn outcome_defaults_and_bounds_cache_usage() {
        let default = Outcome::new(FinishReason::Eos, 100, 12, None);
        assert_eq!(default.cached_tokens, 0);
        assert_eq!(default.cache_creation_tokens, 0);

        let partial = default.clone().with_cache_usage(64, 32);
        assert_eq!(partial.cached_tokens, 64);
        assert_eq!(partial.cache_creation_tokens, 32);

        let bounded = default.with_cache_usage(120, 40);
        assert_eq!(bounded.cached_tokens, 100);
        assert_eq!(bounded.cache_creation_tokens, 0);
    }

    #[test]
    fn wait_admitted_unblocks_before_chunks_and_preserves_subsequent_stream() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);

        let worker = {
            let queue = Arc::clone(&queue);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(10));
                queue.mark_admitted();
            })
        };

        assert!(stream.wait_admitted().is_ok());
        worker.join().expect("worker joined");

        assert!(queue.send_chunk(StreamEvent::Chunk {
            text: "hello".to_string(),
        }));
        queue.send_terminal(StreamEvent::Done(Outcome::new(
            FinishReason::Eos,
            5,
            1,
            None,
        )));

        assert_eq!(
            stream
                .next_event()
                .as_ref()
                .and_then(StreamEvent::chunk_text),
            Some("hello")
        );
        assert!(matches!(stream.next_event(), Some(StreamEvent::Done(_))));
        assert!(stream.next_event().is_none());
    }

    #[test]
    fn wait_admitted_returns_pre_admission_failure_and_closes_cleanly() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);

        queue.send_terminal(StreamEvent::Failed(
            crate::error::GenerationError::PromptTooLong {
                prompt_tokens: 100,
                context: 64,
            },
        ));

        assert!(matches!(
            stream.wait_admitted(),
            Err(crate::error::GenerationError::PromptTooLong {
                prompt_tokens: 100,
                context: 64,
            })
        ));
        assert!(stream.next_event().is_none());
    }

    #[test]
    fn wait_admitted_aborts_promptly_on_external_cancel_when_unadmitted() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);
        let cancel_handle = stream.cancel_handle();

        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            let cancelled_at = std::time::Instant::now();
            cancel_handle.cancel();
            cancelled_at
        });

        let result = stream.wait_admitted();
        let returned_at = std::time::Instant::now();
        let cancelled_at = canceller.join().expect("canceller joined");
        let observed_delay = returned_at.saturating_duration_since(cancelled_at);

        assert!(matches!(
            result,
            Err(crate::error::GenerationError::Cancelled)
        ));
        assert!(
            observed_delay < Duration::from_secs(1),
            "wait_admitted took {observed_delay:?} to observe external cancel"
        );
    }

    #[test]
    fn wait_admitted_wakes_directly_on_external_cancel_without_polling() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);
        let cancel_handle = stream.cancel_handle();

        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            let cancelled_at = std::time::Instant::now();
            cancel_handle.cancel();
            cancelled_at
        });

        let result = queue.wait_admitted_with_poll_interval(Duration::from_secs(10));
        let returned_at = std::time::Instant::now();
        let cancelled_at = canceller.join().expect("canceller joined");
        let observed_delay = returned_at.saturating_duration_since(cancelled_at);

        assert!(matches!(
            result,
            Err(crate::error::GenerationError::Cancelled)
        ));
        assert!(
            observed_delay < Duration::from_secs(2),
            "wait_admitted took {observed_delay:?} after external cancel (expected direct wakeup)"
        );
    }

    #[test]
    fn send_chunk_wakes_directly_on_external_cancel_without_polling() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(1, cancel.clone()));
        assert!(queue.send_chunk(StreamEvent::Chunk {
            text: "fills it".to_string(),
        }));

        let canceller = {
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                let cancelled_at = std::time::Instant::now();
                cancel.cancel();
                cancelled_at
            })
        };

        let accepted = queue.send_chunk_with_poll_interval(
            StreamEvent::Chunk {
                text: "late".to_string(),
            },
            Duration::from_secs(10),
        );
        let returned_at = std::time::Instant::now();
        let cancelled_at = canceller.join().expect("canceller joined");
        let observed_delay = returned_at.saturating_duration_since(cancelled_at);

        assert!(!accepted, "cancelled producer must stop offering");
        assert!(
            observed_delay < Duration::from_secs(2),
            "send_chunk took {observed_delay:?} after external cancel (expected direct wakeup)"
        );
    }

    #[test]
    fn wait_admitted_is_non_destructive_when_chunk_or_done_arrives_without_mark_admitted() {
        let cancel = Cancel::new();
        let queue = Arc::new(EventQueue::new(4, cancel.clone()));
        let stream = Stream::new(Arc::clone(&queue), cancel);

        assert!(queue.send_chunk(StreamEvent::Chunk {
            text: "hi".to_string(),
        }));
        assert!(stream.wait_admitted().is_ok());
        assert_eq!(
            stream
                .next_event()
                .as_ref()
                .and_then(StreamEvent::chunk_text),
            Some("hi")
        );

        let done_cancel = Cancel::new();
        let done_queue = Arc::new(EventQueue::new(4, done_cancel.clone()));
        let done_stream = Stream::new(Arc::clone(&done_queue), done_cancel);
        done_queue.send_terminal(StreamEvent::Done(Outcome::new(
            FinishReason::MaxTokens,
            3,
            0,
            None,
        )));
        assert!(done_stream.wait_admitted().is_ok());
        assert!(matches!(
            done_stream.next_event(),
            Some(StreamEvent::Done(outcome)) if outcome.finish_reason == FinishReason::MaxTokens
        ));
    }
}
