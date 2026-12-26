//! Engine-level tests.
//!
//! They drive a scripted resident on the execution thread, so the scheduling
//! contract is exercised without a device: submission order, the bounded
//! queue, cancellation, and shutdown. No test here runs a model or touches
//! Metal.

use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::sleep;
use std::time::{Duration, Instant};

use crate::config::EngineConfig;
use crate::engine::{Job, Resident};
use crate::error::{EngineError, GenerationError};
use crate::info::EngineInfo;
use crate::request::{GenerationRequest, Message, Role, Tool, ToolCall, ToolChoice};
use crate::sampling::{SamplingOverrides, SamplingResolution, NEUTRAL};
use crate::stream::{FinishReason, Outcome, StreamEvent};
use crate::Engine;

/// What the scripted resident does with a request.
#[derive(Clone, Copy)]
enum Script {
    /// Emit these chunks, then finish with `Eos`.
    Chunks(&'static [&'static str]),
    /// Sit on a token boundary until the request is cancelled, then finish
    /// with `Cancelled`. Stands in for a long generation.
    UntilCancelled,
    /// Answer with an outcome and no wait, so a request can be finished and
    /// taken off the registry before the submitting thread records it.
    Instant,
}

struct ScriptedResident {
    info: EngineInfo,
    script: Script,
    served: Arc<AtomicUsize>,
}

impl Resident for ScriptedResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn run(&mut self, job: Job) {
        self.served.fetch_add(1, Ordering::SeqCst);

        // The resident validates before it touches a device, so a bad field
        // costs a queue slot and nothing else.
        if let Err(error) = job.request.validate() {
            job.fail(error);
            return;
        }
        job.mark_admitted();

        match self.script {
            Script::Chunks(chunks) => {
                for text in chunks {
                    if job.is_cancelled() {
                        job.finish(Outcome::new(FinishReason::Cancelled, 1, 0, None));
                        return;
                    }
                    if !job.send_chunk((*text).to_string()) {
                        // The reader stopped listening; end the stream
                        // anyway rather than leaving it open.
                        job.finish(Outcome::new(FinishReason::Cancelled, 1, 0, None));
                        return;
                    }
                    sleep(Duration::from_millis(1));
                }
                job.finish(Outcome::new(FinishReason::Eos, 1, chunks.len(), None));
            }
            Script::Instant => job.finish(Outcome::new(FinishReason::Eos, 1, 1, None)),
            Script::UntilCancelled => loop {
                if job.is_cancelled() {
                    job.finish(Outcome::new(FinishReason::Cancelled, 4, 9, None));
                    return;
                }
                if !job.send_chunk("tick".to_string()) {
                    // The reader stopped listening. A resident still ends the
                    // stream, or the reader waits for an outcome that never
                    // comes.
                    job.finish(Outcome::new(FinishReason::Cancelled, 4, 9, None));
                    return;
                }
                sleep(Duration::from_millis(2));
            },
        }
    }
}

fn config(context: usize, queue_capacity: usize) -> EngineConfig {
    EngineConfig {
        context,
        queue_capacity,
        max_concurrency: crate::engine::GROUP_LIMIT,
        ignore_model_generation_config: false,
        overrides: SamplingOverrides::default(),
        // The scripted residents these tests run against hold no real model, so
        // there is no weight identity for a namespace to name and no cache to
        // build. The device path is covered by `no_run` tests elsewhere.
        prefix_cache: None,
        // Speculative decoding is off, so the scripted residents keep taking the
        // single-row path they took before it existed.
        speculative: None,
        disable_ane_accelerate: false,
        kv_format: metal::kv_pool::KvFormat::Bf16,
        activation_format: Default::default(),
        kv_pool_bytes: None,
        gpu_keepalive: false,
        max_images: crate::config::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    }
}

/// The model description the scripted residents report.
fn scripted_info(config: &EngineConfig) -> EngineInfo {
    EngineInfo {
        hidden_size: 64,
        num_hidden_layers: 2,
        full_attention_layers: 1,
        vocab_size: 128,
        context: config.context,
        max_context: 32_768,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        // The reported defaults are resolved, never guessed.
        sampling: SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &config.overrides,
            &SamplingOverrides::default(),
        )
        .params,
        eos_token_ids: vec![127],
        device_name: "scripted".to_string(),
    }
}

fn open_scripted(script: Script, config: EngineConfig) -> (Engine, Arc<AtomicUsize>) {
    let served = Arc::new(AtomicUsize::new(0));
    let served_for_loader = Arc::clone(&served);
    let engine = Engine::spawn(
        std::path::PathBuf::from("/scripted"),
        config,
        move |_directory: &Path, config: &EngineConfig| {
            Ok(Box::new(ScriptedResident {
                info: scripted_info(config),
                script,
                served: Arc::clone(&served_for_loader),
            }) as Box<dyn Resident>)
        },
    )
    .expect("the scripted resident loads");
    (engine, served)
}

/// Wait until `predicate` holds, so a test never races the execution thread.
fn wait_until(mut predicate: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if predicate() {
            return true;
        }
        sleep(Duration::from_millis(2));
    }
    false
}

/// Drain a stream into its chunks and its terminal event.
fn collect(stream: &crate::Stream) -> (Vec<String>, Option<StreamEvent>) {
    let mut chunks = Vec::new();
    loop {
        let Some(event) = stream.next_event() else {
            return (chunks, None);
        };
        if event.is_terminal() {
            return (chunks, Some(event));
        }
        chunks.push(event.chunk_text().expect("a chunk").to_string());
    }
}

/// How a test drives a resident that stops the execution thread.
#[derive(Default)]
struct StoppingGate {
    /// Raised once the worker has taken a request and is inside it.
    entered: AtomicBool,
    /// Raised to make the worker stop, by unwinding out of `run`.
    release: AtomicBool,
}

/// A resident that stops the execution thread the way a device fault does,
/// so the engine's handling of a dead worker can be observed without one.
struct StoppingResident {
    info: EngineInfo,
    gate: Arc<StoppingGate>,
}

impl Resident for StoppingResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn run(&mut self, _job: Job) {
        self.gate.entered.store(true, Ordering::SeqCst);
        // Park until the test releases it. The thread is only lost after the
        // test has seen it take a request, so the ordering under test does
        // not depend on how fast the worker unwinds.
        while !self.gate.release.load(Ordering::SeqCst) {
            sleep(Duration::from_millis(2));
        }
        panic!("the resident stopped unexpectedly");
    }
}

fn open_stopping(config: EngineConfig) -> (Engine, Arc<StoppingGate>) {
    let gate = Arc::new(StoppingGate::default());
    let gate_for_loader = Arc::clone(&gate);
    let engine = Engine::spawn(
        std::path::PathBuf::from("/scripted"),
        config,
        move |_directory: &Path, config: &EngineConfig| {
            Ok(Box::new(StoppingResident {
                info: scripted_info(config),
                gate: Arc::clone(&gate_for_loader),
            }) as Box<dyn Resident>)
        },
    )
    .expect("the stopping resident loads");
    (engine, gate)
}

/// A resident that records the groups the engine hands it.
///
/// The engine's grouping is the thing under test: a burst has to become one
/// group, and the group has to reach the resident as one call rather than as
/// one call per request.
struct GroupingResident {
    info: EngineInfo,
    /// The size of every group the resident was given.
    groups: Arc<Mutex<Vec<usize>>>,
    /// Raised to release the first group, so the rest of a burst can arrive
    /// while the worker is still inside it.
    release: Arc<AtomicBool>,
}

impl Resident for GroupingResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn run(&mut self, job: Job) {
        job.finish(Outcome::new(FinishReason::Eos, 1, 1, None));
    }

    fn run_group(&mut self, jobs: Vec<Job>) {
        let size = jobs.len();
        self.groups
            .lock()
            .expect("the group lock is not poisoned")
            .push(size);
        // The whole group is served at once, so the whole group is marked
        // started at once.
        for job in &jobs {
            job.mark_started();
        }
        // The first group waits for the test. The worker is inside it while
        // the rest of the burst arrives, which is what makes the next group
        // a group of more than one rather than a run of singles.
        if size == 1 && !self.release.load(Ordering::SeqCst) {
            while !self.release.load(Ordering::SeqCst) {
                sleep(Duration::from_millis(2));
            }
        }
        for job in jobs {
            job.finish(Outcome::new(FinishReason::Eos, 1, 1, None));
        }
    }
}

fn open_grouping(config: EngineConfig) -> (Engine, Arc<Mutex<Vec<usize>>>, Arc<AtomicBool>) {
    let groups = Arc::new(Mutex::new(Vec::new()));
    let release = Arc::new(AtomicBool::new(false));
    let groups_for_loader = Arc::clone(&groups);
    let release_for_loader = Arc::clone(&release);
    let engine = Engine::spawn(
        std::path::PathBuf::from("/scripted"),
        config,
        move |_directory: &Path, config: &EngineConfig| {
            Ok(Box::new(GroupingResident {
                info: scripted_info(config),
                groups: Arc::clone(&groups_for_loader),
                release: Arc::clone(&release_for_loader),
            }) as Box<dyn Resident>)
        },
    )
    .expect("the grouping resident loads");
    (engine, groups, release)
}

/// What a reader saw while waiting for a stream to end.
#[derive(Debug)]
enum Terminal {
    /// A terminal event arrived.
    Delivered(StreamEvent),
    /// The stream ended without one.
    Closed,
    /// Nothing arrived before the deadline.
    TimedOut,
}

/// Drain a stream on its own thread, so a worker that never answers shows up
/// as a failed deadline instead of a hung test.
fn terminal_within(stream: crate::Stream, limit: Duration) -> Terminal {
    let (tx, rx) = std::sync::mpsc::channel::<Option<StreamEvent>>();
    std::thread::spawn(move || loop {
        match stream.next_event() {
            Some(event) => {
                let terminal = event.is_terminal();
                if tx.send(Some(event)).is_err() || terminal {
                    return;
                }
            }
            None => {
                let _ = tx.send(None);
                return;
            }
        }
    });
    match rx.recv_timeout(limit) {
        Ok(Some(event)) => Terminal::Delivered(event),
        Ok(None) => Terminal::Closed,
        Err(_) => Terminal::TimedOut,
    }
}

#[test]
fn open_names_the_missing_file_rather_than_returning_a_stub() {
    // The resident is real now, so an unusable directory has to say which
    // file it wanted rather than handing back a handle that cannot generate.
    let error = Engine::open(Path::new("/nonexistent"), config(4096, 8))
        .expect_err("a directory with no model cannot open");
    assert!(matches!(error, EngineError::Model(_)), "got {error:?}");
    let message = error.to_string();
    assert!(
        message.contains("chat_template.jinja") || message.contains("tokenizer.json"),
        "the refusal must name the missing file, got {message:?}"
    );
}

#[test]
fn open_rejects_a_bad_configuration_before_starting_anything() {
    let error = Engine::open(Path::new("/scripted"), config(0, 8)).expect_err("zero context");
    assert!(
        matches!(error, EngineError::InvalidConfig(_)),
        "got {error:?}"
    );
    let message = error.to_string();
    assert!(message.contains("EngineConfig.context"), "got {message:?}");
}

#[test]
fn a_request_streams_its_chunks_then_its_outcome() {
    let (engine, served) = open_scripted(Script::Chunks(&["Hel", "lo", "!"]), config(4096, 8));
    let stream = engine
        .submit(GenerationRequest::from_user("hi"))
        .expect("submit accepts the request");
    let (chunks, terminal) = collect(&stream);
    assert_eq!(chunks, vec!["Hel", "lo", "!"]);
    let outcome = terminal
        .as_ref()
        .and_then(StreamEvent::outcome)
        .expect("an outcome ends the stream");
    assert_eq!(outcome.finish_reason, FinishReason::Eos);
    assert_eq!(outcome.generated_tokens, 3);
    assert!(stream.next_event().is_none(), "nothing follows the outcome");
    assert_eq!(served.load(Ordering::SeqCst), 1);
    engine.shutdown();
}

#[test]
fn info_reports_resolved_defaults_and_capacity() {
    let mut startup = config(4096, 8);
    startup.overrides = SamplingOverrides {
        top_k: Some(40),
        temperature: Some(0.7),
        ..Default::default()
    };
    let (engine, _served) = open_scripted(Script::Chunks(&["x"]), startup);
    let info = engine.info();
    // Resolved from the startup layer, not guessed by the caller.
    assert_eq!(info.sampling.top_k, 40);
    assert_eq!(info.sampling.temperature, 0.7);
    // Unset fields fall through to the neutral default.
    assert_eq!(info.sampling.top_p, NEUTRAL.top_p);
    // Capacity limits, so a server never has to invent them.
    assert_eq!(info.context, 4096);
    assert_eq!(info.max_context, 32_768);
    assert_eq!(info.queue_capacity, 8);
    assert_eq!(info.max_concurrency, crate::engine::GROUP_LIMIT);
    engine.shutdown();
}

#[test]
fn max_concurrency_caps_group_size_while_queue_capacity_admits_waiting_burst() {
    let mut cfg = config(4096, 16);
    cfg.max_concurrency = 2;
    let (engine, groups, release) = open_grouping(cfg);
    assert_eq!(engine.info().max_concurrency, 2);
    assert_eq!(engine.info().queue_capacity, 16);

    let held = engine
        .submit(GenerationRequest::from_user("first"))
        .expect("accepted");
    assert!(
        wait_until(|| groups.lock().expect("the lock is not poisoned").len() == 1),
        "the worker took the first request"
    );

    // Submit 5 queued requests (within queue_capacity=16, above max_concurrency=2).
    let burst: Vec<crate::Stream> = (0..5)
        .map(|index| {
            engine
                .submit(GenerationRequest::from_user(format!("burst {index}")))
                .expect("accepted within queue_capacity")
        })
        .collect();
    release.store(true, Ordering::SeqCst);

    assert!(collect(&held).1.is_some());
    for stream in &burst {
        assert!(collect(stream).1.is_some());
    }

    let sizes = groups.lock().expect("the lock is not poisoned").clone();
    assert_eq!(sizes.iter().sum::<usize>(), 6);
    assert!(
        sizes.iter().all(|&size| size <= 2),
        "every group must respect max_concurrency=2, got {sizes:?}"
    );
    assert!(
        sizes.contains(&2),
        "queued burst should fill groups up to max_concurrency=2, got {sizes:?}"
    );
    engine.shutdown();
}

#[test]
fn an_invalid_request_fails_through_the_stream() {
    let (engine, _served) = open_scripted(Script::Chunks(&["never"]), config(4096, 8));
    let mut request = GenerationRequest::from_user("hi");
    request.max_tokens = Some(0);
    let stream = engine.submit(request).expect("submit takes the request");
    let (_chunks, terminal) = collect(&stream);
    let error = terminal
        .as_ref()
        .and_then(StreamEvent::failure)
        .expect("an invalid request fails");
    assert!(
        matches!(error, GenerationError::InvalidRequest(_)),
        "got {error:?}"
    );
    assert!(error.to_string().contains("max_tokens"), "got {error}");
    engine.shutdown();
}

#[test]
fn a_tool_conversation_reaches_the_worker_intact() {
    let (engine, _served) = open_scripted(Script::Chunks(&["ok"]), config(4096, 8));
    let request = GenerationRequest {
        messages: vec![
            Message::new(Role::User, "weather in Oslo?"),
            Message {
                role: Role::Assistant,
                content: Default::default(),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: json!({"city": "Oslo"}),
                }],
                ..Default::default()
            },
            Message::tool_result("call_1", r#"{"temp_c":3}"#),
        ],
        tools: vec![Tool {
            name: "get_weather".to_string(),
            description: Some("Read the weather".to_string()),
            parameters: Some(serde_json::json!({"type": "object"})),
        }],
        tool_choice: Some(ToolChoice::Auto),
        ..GenerationRequest::from_user("")
    };
    let stream = engine
        .submit(request)
        .expect("a tool conversation is accepted");
    let (chunks, terminal) = collect(&stream);
    assert_eq!(chunks, vec!["ok"]);
    assert!(terminal
        .as_ref()
        .and_then(StreamEvent::outcome)
        .is_some_and(|outcome| outcome.finish_reason == FinishReason::Eos));
    engine.shutdown();
}

#[test]
fn a_full_queue_refuses_the_submission_and_states_the_capacity() {
    // Capacity one, and the worker is held busy, so the second request fills
    // the queue and the third has nowhere to go.
    let (engine, served) = open_scripted(Script::UntilCancelled, config(4096, 1));
    let held = engine
        .submit(GenerationRequest::from_user("first"))
        .expect("the first request is accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );

    let queued = engine
        .submit(GenerationRequest::from_user("second"))
        .expect("the second request fills the queue");
    let error = engine
        .submit(GenerationRequest::from_user("third"))
        .expect_err("the queue is full");

    match error {
        EngineError::QueueFull { capacity } => assert_eq!(capacity, 1),
        other => panic!("expected QueueFull, got {other:?}"),
    }

    // Releasing the held request drains the queue and the engine serves on.
    held.cancel();
    let _ = collect(&held);
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 2),
        "the queued request ran"
    );
    // This script never ends on its own, so the reader has to ask it to
    // stop; otherwise the wait below is for an outcome nobody will send.
    queued.cancel();
    assert!(collect(&queued).1.is_some());
    engine.shutdown();
}

#[test]
fn dropping_a_stream_cancels_and_the_engine_serves_the_next_request() {
    let (engine, served) = open_scripted(Script::UntilCancelled, config(4096, 8));
    let abandoned = engine
        .submit(GenerationRequest::from_user("abandon me"))
        .expect("accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );
    drop(abandoned);

    let next = engine
        .submit(GenerationRequest::from_user("next"))
        .expect("the next request is accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 2),
        "the worker moved on"
    );
    next.cancel();
    assert!(collect(&next).1.is_some());
    engine.shutdown();
}

#[test]
fn a_cancel_handle_stops_a_blocked_reader_and_reports_the_reason() {
    let (engine, served) = open_scripted(Script::UntilCancelled, config(4096, 8));
    let stream = engine
        .submit(GenerationRequest::from_user("long"))
        .expect("accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );

    let handle = stream.cancel_handle();
    handle.cancel();

    // The reader was blocked; a cancel must still reach it.
    let (_chunks, terminal) = collect(&stream);
    let outcome = terminal
        .as_ref()
        .and_then(StreamEvent::outcome)
        .expect("a cancelled request still reports an outcome");
    assert_eq!(outcome.finish_reason, FinishReason::Cancelled);
    assert_eq!(outcome.generated_tokens, 9);
    engine.shutdown();
}

#[test]
fn a_cancelled_holder_of_a_cancel_handle_can_stop_the_request() {
    let (engine, served) = open_scripted(Script::UntilCancelled, config(4096, 8));
    let stream = engine
        .submit(GenerationRequest::from_user("long"))
        .expect("accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );

    // The server owns the connection and holds its own flag.
    let server_side = stream.cancel_handle();
    server_side.cancel();
    assert!(stream.is_cancelled());
    assert!(collect(&stream).1.is_some());
    engine.shutdown();
}

#[test]
fn closing_a_stream_stops_the_reader_at_once() {
    let (engine, served) = open_scripted(Script::UntilCancelled, config(4096, 8));
    let stream = engine
        .submit(GenerationRequest::from_user("long"))
        .expect("accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );
    stream.close();
    engine.shutdown();
}

#[test]
fn shutdown_joins_the_thread_and_refuses_later_requests() {
    let (engine, _served) = open_scripted(Script::Chunks(&["a"]), config(4096, 8));
    let stream = engine
        .submit(GenerationRequest::from_user("hi"))
        .expect("accepted");
    assert!(collect(&stream).1.is_some());

    engine.shutdown();
    let error = engine
        .submit(GenerationRequest::from_user("after"))
        .expect_err("a stopped engine refuses work");
    assert!(matches!(error, EngineError::WorkerGone), "got {error:?}");
}

#[test]
fn shutdown_is_safe_to_call_twice_and_through_a_clone() {
    let (engine, _served) = open_scripted(Script::Chunks(&["a"]), config(4096, 8));
    let clone = engine.clone();
    engine.shutdown();
    clone.shutdown();
    assert!(matches!(
        clone
            .submit(GenerationRequest::from_user("x"))
            .expect_err("gone"),
        EngineError::WorkerGone
    ));
}

#[test]
fn the_handle_is_clonable_send_and_sync() {
    fn assert_clonable_send_sync<T: Clone + Send + Sync>() {}
    assert_clonable_send_sync::<Engine>();
    assert_clonable_send_sync::<crate::Cancel>();
    assert_clonable_send_sync::<crate::EngineInfo>();
}

#[test]
fn a_cloned_handle_shares_one_resident_model() {
    let (engine, served) = open_scripted(Script::Chunks(&["a"]), config(4096, 8));
    let clone = engine.clone();
    let stream = clone
        .submit(GenerationRequest::from_user("hi"))
        .expect("a clone submits to the same engine");
    assert!(collect(&stream).1.is_some());
    assert_eq!(served.load(Ordering::SeqCst), 1);
    engine.shutdown();
}

#[test]
fn requests_are_served_in_submission_order() {
    let (engine, served) = open_scripted(Script::Chunks(&["a", "b"]), config(4096, 8));
    let first = engine
        .submit(GenerationRequest::from_user("1"))
        .expect("accepted");
    let second = engine
        .submit(GenerationRequest::from_user("2"))
        .expect("accepted");
    assert!(collect(&first).1.is_some());
    assert!(collect(&second).1.is_some());
    assert_eq!(served.load(Ordering::SeqCst), 2);
    engine.shutdown();
}

#[test]
fn a_burst_is_served_as_one_group() {
    // The worker holds the first request, so the rest of the burst arrives
    // while it is still busy. The next group therefore holds more than one
    // request, which is the whole point: the device reads the model's
    // weights once for the group rather than once per request.
    let (engine, groups, release) = open_grouping(config(4096, 8));
    let held = engine
        .submit(GenerationRequest::from_user("first"))
        .expect("accepted");
    assert!(
        wait_until(|| groups.lock().expect("the lock is not poisoned").len() == 1),
        "the worker took the first request"
    );

    let burst: Vec<crate::Stream> = (0..3)
        .map(|index| {
            engine
                .submit(GenerationRequest::from_user(format!("burst {index}")))
                .expect("accepted")
        })
        .collect();
    release.store(true, Ordering::SeqCst);

    assert!(collect(&held).1.is_some());
    for stream in &burst {
        assert!(collect(stream).1.is_some());
    }

    let sizes = groups.lock().expect("the lock is not poisoned").clone();
    assert!(
        sizes.iter().any(|size| *size > 1),
        "a burst must reach the resident as one group, got {sizes:?}"
    );
    engine.shutdown();
}

#[test]
fn a_cancelled_request_is_answered_before_the_group_runs() {
    // The worker holds the first request, so the second one is cancelled
    // while it is still queued. A request cancelled while it waited is
    // finished as cancelled and never reaches the resident: the group that
    // runs holds only the live request.
    let (engine, groups, release) = open_grouping(config(4096, 8));
    let held = engine
        .submit(GenerationRequest::from_user("first"))
        .expect("accepted");
    assert!(
        wait_until(|| groups.lock().expect("the lock is not poisoned").len() == 1),
        "the worker took the first request"
    );

    let cancelled = engine
        .submit(GenerationRequest::from_user("cancelled while queued"))
        .expect("accepted");
    cancelled.cancel();
    release.store(true, Ordering::SeqCst);

    let (_chunks, terminal) = collect(&cancelled);
    assert!(
        terminal
            .as_ref()
            .and_then(StreamEvent::outcome)
            .is_some_and(|outcome| outcome.finish_reason == FinishReason::Cancelled),
        "a request cancelled while it queued ends as cancelled"
    );
    assert!(collect(&held).1.is_some());

    let sizes = groups.lock().expect("the lock is not poisoned").clone();
    assert!(
        sizes.iter().all(|size| *size == 1),
        "a cancelled request is not part of the group, got {sizes:?}"
    );
    engine.shutdown();
}

#[test]
fn the_default_group_runs_every_job_on_its_own() {
    // The scripted residents in this tree do not override `run_group`, so
    // the default has to run each job through `run` by itself. A default
    // that dropped the jobs would leave the requests unanswered.
    let (engine, served) = open_scripted(Script::Instant, config(4096, 8));
    let held = engine
        .submit(GenerationRequest::from_user("first"))
        .expect("accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );
    let burst: Vec<crate::Stream> = (0..3)
        .map(|index| {
            engine
                .submit(GenerationRequest::from_user(format!("burst {index}")))
                .expect("accepted")
        })
        .collect();

    assert!(collect(&held).1.is_some());
    for stream in &burst {
        assert!(collect(stream).1.is_some());
    }
    assert_eq!(
        served.load(Ordering::SeqCst),
        4,
        "every job in the group ran on its own"
    );
    engine.shutdown();
}

#[test]
fn a_burst_that_finds_the_worker_idle_is_served_as_one_group() {
    // A burst does not arrive in one instant: the requests are submitted one
    // at a time by their own threads, so the queue holds the first request a
    // moment before it holds the rest. The worker waits a short window for
    // the rest of the burst, or the burst is served one request at a time,
    // which is the serialisation the grouping exists to remove.
    //
    // The worker is idle here, which is the case the burst finds on a server
    // that has just finished a request.
    let (engine, groups, release) = open_grouping(config(4096, 8));
    let mut streams = Vec::new();
    for index in 0..4 {
        streams.push(
            engine
                .submit(GenerationRequest::from_user(format!("burst {index}")))
                .expect("accepted"),
        );
    }
    assert!(
        wait_until(|| groups.lock().expect("the lock is not poisoned").len() == 1),
        "the worker took the burst"
    );
    release.store(true, Ordering::SeqCst);

    for stream in &streams {
        assert!(collect(stream).1.is_some());
    }

    let sizes = groups.lock().expect("the lock is not poisoned").clone();
    assert!(
        sizes.first().copied().unwrap_or(0) > 1,
        "a burst that finds the worker idle must reach the resident as one group, got {sizes:?}"
    );
    engine.shutdown();
}

#[test]
fn shutdown_releases_a_worker_parked_on_a_full_queue() {
    // Nothing reads this request, so the worker fills its output queue and
    // parks. Shutdown has to release it, or the join never returns.
    let (engine, served) = open_scripted(Script::UntilCancelled, config(4096, 8));
    let _abandoned = engine
        .submit(GenerationRequest::from_user("unread"))
        .expect("accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );

    let started = Instant::now();
    engine.shutdown();
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "shutdown must not wait on a full output queue"
    );
}

#[test]
fn shutdown_gives_a_queued_request_an_outcome() {
    // The second request never reaches the worker, so shutdown has to end
    // its stream rather than leave a reader blocked on nothing.
    let (engine, served) = open_scripted(Script::UntilCancelled, config(4096, 4));
    let held = engine
        .submit(GenerationRequest::from_user("running"))
        .expect("accepted");
    assert!(
        wait_until(|| served.load(Ordering::SeqCst) == 1),
        "the worker started"
    );
    let queued = engine
        .submit(GenerationRequest::from_user("never starts"))
        .expect("accepted");

    engine.shutdown();

    let (_chunks, terminal) = collect(&queued);
    assert!(
        terminal
            .as_ref()
            .and_then(StreamEvent::outcome)
            .is_some_and(|outcome| outcome.finish_reason == FinishReason::Cancelled),
        "a queued request is cancelled by shutdown, not left hanging"
    );
    drop(held);
}

#[test]
fn every_error_renders_a_message_a_server_can_return() {
    let engine_errors = [
        EngineError::Model("m".to_string()),
        EngineError::Device("d".to_string()),
        EngineError::InvalidConfig("c".to_string()),
        EngineError::QueueFull { capacity: 4 },
        EngineError::Overloaded("o".to_string()),
        EngineError::WorkerGone,
    ];
    for error in engine_errors {
        assert!(!error.to_string().is_empty(), "{error:?} needs a message");
        let _: &dyn std::error::Error = &error;
    }

    let generation_errors = [
        GenerationError::InvalidRequest("i".to_string()),
        GenerationError::Unsupported("u".to_string()),
        GenerationError::PromptTooLong {
            prompt_tokens: 9,
            context: 8,
        },
        GenerationError::NoCandidates,
        GenerationError::Device("d".to_string()),
        GenerationError::Tokenizer("t".to_string()),
        GenerationError::Cancelled,
    ];
    for error in generation_errors {
        assert!(!error.to_string().is_empty(), "{error:?} needs a message");
        let _: &dyn std::error::Error = &error;
    }
}

#[test]
fn a_lost_worker_still_answers_every_request_it_accepted() {
    // A worker that stops takes the request in flight and everything queued
    // behind it with it. Neither reader may be left waiting for an outcome
    // that can no longer be produced.
    let (engine, gate) = open_stopping(config(4096, 4));
    let in_flight = engine
        .submit(GenerationRequest::from_user("in flight"))
        .expect("the first request is accepted");
    let queued = engine
        .submit(GenerationRequest::from_user("queued"))
        .expect("the second request is accepted");
    gate.release.store(true, Ordering::SeqCst);

    for (name, stream) in [("in flight", in_flight), ("queued", queued)] {
        match terminal_within(stream, Duration::from_secs(10)) {
            Terminal::Delivered(StreamEvent::Failed(_)) => {}
            other => panic!(
                "the {name} request must be answered with a failure once the \
                 worker is gone, got {other:?}"
            ),
        }
    }
    assert!(
        matches!(
            engine.submit(GenerationRequest::from_user("later")),
            Err(EngineError::WorkerGone)
        ),
        "a request offered after the worker is gone is refused, not queued"
    );
    // The join must not hang on the thread that is already gone.
    engine.shutdown();
}

#[test]
fn shutdown_after_a_lost_worker_returns() {
    // The registry the shutdown walks is the one the dead worker left behind,
    // so this covers shutdown running against a thread that is not waiting.
    let (engine, gate) = open_stopping(config(4096, 4));
    let stream = engine
        .submit(GenerationRequest::from_user("1"))
        .expect("accepted");
    gate.release.store(true, Ordering::SeqCst);
    assert!(matches!(
        terminal_within(stream, Duration::from_secs(10)),
        Terminal::Delivered(StreamEvent::Failed(_))
    ));
    engine.shutdown();
}

#[test]
fn shutdown_still_joins_a_worker_that_was_lost() {
    // The thread raises the engine's closed flag when it stops, and `shutdown`
    // once read that same flag to decide whether it had already run. A worker
    // lost to a fault would then talk `shutdown` out of the one call that
    // joins it, and the handle would sit unjoined in the engine forever.
    let (engine, gate) = open_stopping(config(4096, 4));
    let stream = engine
        .submit(GenerationRequest::from_user("1"))
        .expect("accepted");
    gate.release.store(true, Ordering::SeqCst);
    assert!(wait_until(|| matches!(
        engine.submit(GenerationRequest::from_user("2")),
        Err(EngineError::WorkerGone)
    )));
    // Both calls have to run and return. A shutdown that bailed out early on
    // the second one would leave this one unjoined, so the test covers the
    // pair: once when the worker was lost first, once when the caller was.
    engine.shutdown();
    assert!(
        engine.worker_is_joined(),
        "a worker that was lost is still joined by the shutdown that follows"
    );
    engine.shutdown();
    assert!(engine.worker_is_joined(), "shutdown stays idempotent");
    assert!(
        matches!(
            terminal_within(stream, Duration::from_secs(10)),
            Terminal::Delivered(StreamEvent::Failed(_))
        ),
        "the in-flight request is still answered"
    );
}

#[test]
fn a_worker_lost_during_shutdown_still_answers_the_running_request() {
    // `shutdown` used to take every request off the registry and answer only
    // the ones the worker had not reached. A worker that died afterwards had
    // nothing left to fail, so the reader of the request it was running waited
    // for an outcome that could no longer be produced.
    let (engine, gate) = open_stopping(config(4096, 4));
    let in_flight = engine
        .submit(GenerationRequest::from_user("running"))
        .expect("accepted");
    let queued = engine
        .submit(GenerationRequest::from_user("queued"))
        .expect("accepted");
    // The worker is parked inside the first request, so the first is the one
    // it owns and the second is the one it has not reached.
    assert!(
        wait_until(|| gate.entered.load(Ordering::SeqCst)),
        "the worker must take a request before the shutdown starts"
    );
    // Released while `shutdown` is joining, which is the overlap under test.
    let release = Arc::clone(&gate);
    std::thread::spawn(move || {
        sleep(Duration::from_millis(50));
        release.release.store(true, Ordering::SeqCst);
    });
    engine.shutdown();

    // The request the worker never reached is answered as a cancellation,
    // which is what a shutdown means for it.
    match terminal_within(queued, Duration::from_secs(10)) {
        Terminal::Delivered(StreamEvent::Done(outcome)) => {
            assert_eq!(
                outcome.finish_reason.as_str(),
                "cancelled",
                "a request the worker never reached is cancelled"
            );
        }
        other => panic!("the queued request needs an outcome, got {other:?}"),
    }
    // The request it was running was its to answer, and the worker never
    // came back, so it has to arrive as a failure rather than not at all.
    match terminal_within(in_flight, Duration::from_secs(10)) {
        Terminal::Delivered(StreamEvent::Failed(_)) => {}
        other => {
            panic!("the running request needs a terminal once the worker is gone, got {other:?}")
        }
    }
}

#[test]
fn a_request_faster_than_its_own_registration_is_not_left_on_the_registry() {
    // The submission records the request after the queue accepted it, and the
    // worker drops it once it owes nothing. A request that finishes inside
    // that window is finished before it is ever recorded, so the drop finds
    // nothing and the record outlives the request.
    let (engine, _served) = open_scripted(Script::Instant, config(4096, 8));
    for index in 0..500 {
        let stream = engine
            .submit(GenerationRequest::from_user(format!("{index}")))
            .expect("accepted");
        assert!(collect(&stream).1.is_some(), "request {index} finished");
    }
    assert!(
        wait_until(|| engine.outstanding_len() == 0),
        "500 finished requests left {} on the registry",
        engine.outstanding_len()
    );
    engine.shutdown();
}

struct LpmGate {
    entered: AtomicBool,
    release: AtomicBool,
}

struct LpmResident {
    info: EngineInfo,
    gate: Arc<LpmGate>,
    order: Arc<Mutex<Vec<String>>>,
}

fn first_user_text(request: &GenerationRequest) -> &str {
    request
        .messages
        .first()
        .and_then(|m| {
            m.content.parts().iter().find_map(|p| match p {
                crate::request::ContentPart::Text(t) => Some(t.as_str()),
                crate::request::ContentPart::Visual(_) => None,
            })
        })
        .unwrap_or("")
}

impl Resident for LpmResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn is_lpm_enabled(&self) -> bool {
        true
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> crate::engine::PrefixAffinity {
        let prompt = first_user_text(request);
        if prompt.starts_with("HOT:") {
            crate::engine::PrefixAffinity {
                matched_tokens: 128,
                prefix_hash: 0x1111,
            }
        } else if prompt.starts_with("COHORT:") {
            crate::engine::PrefixAffinity {
                matched_tokens: 0,
                prefix_hash: 0x2222,
            }
        } else {
            crate::engine::PrefixAffinity {
                matched_tokens: 0,
                prefix_hash: 0x9999,
            }
        }
    }

    fn run_group(&mut self, jobs: Vec<Job>) {
        // Gate the first job so the test can deterministically fill the queue
        // behind it before the next LPM scheduling round selects a group.
        let mut prompts = Vec::with_capacity(jobs.len());
        for job in jobs {
            job.mark_started();
            let text = first_user_text(&job.request).to_string();
            if text == "BLOCKER" {
                self.gate.entered.store(true, Ordering::SeqCst);
                while !self.gate.release.load(Ordering::SeqCst) {
                    sleep(Duration::from_millis(2));
                }
            } else {
                prompts.push(text);
            }
            job.finish(Outcome::new(FinishReason::Eos, 1, 1, None));
        }
        if !prompts.is_empty() {
            self.order.lock().expect("order lock").extend(prompts);
        }
    }
}

#[test]
fn lpm_scheduler_prioritizes_cached_prefix_and_groups_cohorts_without_starvation() {
    let gate = Arc::new(LpmGate {
        entered: AtomicBool::new(false),
        release: AtomicBool::new(false),
    });
    let order = Arc::new(Mutex::new(Vec::<String>::new()));
    let cfg = config(4096, 32);
    let info = scripted_info(&cfg);
    let gate_for_worker = Arc::clone(&gate);
    let order_for_worker = Arc::clone(&order);
    let engine = Engine::spawn(std::path::PathBuf::from("lpm"), cfg, move |_, _| {
        Ok(Box::new(LpmResident {
            info,
            gate: gate_for_worker,
            order: order_for_worker,
        }))
    })
    .expect("lpm engine opens");

    // Hold the worker on one blocking job so all subsequent submissions queue up.
    let blocker = engine
        .submit(GenerationRequest::from_user("BLOCKER"))
        .expect("blocker submits");
    assert!(
        wait_until(|| gate.entered.load(Ordering::SeqCst)),
        "blocker reached the worker"
    );

    // Queue 1 cold unrelated request first, followed by 24 HOT cached-prefix
    // requests (3 full groups of GROUP_LIMIT = 8) so COLD would be pushed to
    // round 4 (index 24) without the starvation guard (`LPM_STARVATION_ROUNDS = 2`).
    let mut streams = Vec::new();
    streams.push(
        engine
            .submit(GenerationRequest::from_user("COLD:unrelated"))
            .expect("cold submits"),
    );
    for i in 0..24 {
        streams.push(
            engine
                .submit(GenerationRequest::from_user(format!("HOT:{i}")))
                .expect("hot submits"),
        );
    }

    gate.release.store(true, Ordering::SeqCst);
    assert!(collect(&blocker).1.is_some());
    for stream in &streams {
        assert!(collect(stream).1.is_some());
    }
    engine.shutdown();

    let served = order.lock().expect("order lock").clone();
    assert_eq!(served.len(), 25);
    assert!(
        served[..crate::engine::GROUP_LIMIT]
            .iter()
            .all(|p| p.starts_with("HOT:")),
        "first LPM group should prioritize HOT cached prefixes: {:?}",
        &served[..crate::engine::GROUP_LIMIT]
    );
    let cold_pos = served
        .iter()
        .position(|p| p == "COLD:unrelated")
        .expect("cold was served");
    assert_eq!(
        cold_pos,
        crate::engine::LPM_STARVATION_ROUNDS * crate::engine::GROUP_LIMIT,
        "starvation guard must promote COLD right after LPM_STARVATION_ROUNDS groups: {served:?}"
    );
}

struct ContinuousLpmResident {
    info: EngineInfo,
    anchor_entered: Arc<AtomicBool>,
    queue_loaded: Arc<AtomicBool>,
    admitted_order: Arc<Mutex<Vec<String>>>,
    outstanding_snapshots: Arc<Mutex<Vec<usize>>>,
    engine_weak: Arc<Mutex<Option<Engine>>>,
}

impl Resident for ContinuousLpmResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn is_lpm_enabled(&self) -> bool {
        true
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> crate::engine::PrefixAffinity {
        let prompt = first_user_text(request);
        if prompt.starts_with("HOT:") {
            crate::engine::PrefixAffinity {
                matched_tokens: 128,
                prefix_hash: 0x1111,
            }
        } else {
            crate::engine::PrefixAffinity {
                matched_tokens: 0,
                prefix_hash: 0x9999,
            }
        }
    }

    fn run_continuous(
        &mut self,
        first_batch: Vec<Job>,
        intake: &mut crate::engine::ContinuousIntake<'_>,
    ) {
        assert_eq!(first_batch.len(), 1);
        let anchor = first_batch.into_iter().next().expect("anchor job");
        anchor.mark_started();
        self.anchor_entered.store(true, Ordering::SeqCst);

        while !self.queue_loaded.load(Ordering::SeqCst) {
            sleep(Duration::from_millis(2));
        }

        // Poll in 2-slot increments while `anchor` remains in flight (`outstanding`
        // keeps `anchor`, while every cancelled or early-finishing job is forgotten
        // immediately!).
        loop {
            let admitted = intake.try_admit(self, 2);
            if admitted.is_empty() {
                break;
            }
            for job in admitted {
                job.mark_started();
                let events = Arc::clone(&job.events);
                let text = first_user_text(&job.request).to_string();
                self.admitted_order.lock().expect("order lock").push(text);
                job.finish(Outcome::new(FinishReason::Eos, 1, 1, None));
                intake.forget_job(&events);
            }
            if let Some(engine) = self.engine_weak.lock().expect("engine handle").as_ref() {
                self.outstanding_snapshots
                    .lock()
                    .expect("snapshots lock")
                    .push(engine.outstanding_len());
            }
        }

        let anchor_events = Arc::clone(&anchor.events);
        anchor.finish(Outcome::new(FinishReason::Eos, 1, 1, None));
        intake.forget_job(&anchor_events);
    }
}

#[test]
fn continuous_intake_admits_mid_run_with_lpm_starvation_guard_and_immediate_forget() {
    let anchor_entered = Arc::new(AtomicBool::new(false));
    let queue_loaded = Arc::new(AtomicBool::new(false));
    let admitted_order = Arc::new(Mutex::new(Vec::<String>::new()));
    let outstanding_snapshots = Arc::new(Mutex::new(Vec::<usize>::new()));
    let engine_slot = Arc::new(Mutex::new(None));

    let cfg = config(4096, 32);
    let info = scripted_info(&cfg);
    let entered_w = Arc::clone(&anchor_entered);
    let loaded_w = Arc::clone(&queue_loaded);
    let order_w = Arc::clone(&admitted_order);
    let snaps_w = Arc::clone(&outstanding_snapshots);
    let slot_w = Arc::clone(&engine_slot);

    let engine = Engine::spawn(std::path::PathBuf::from("cont-lpm"), cfg, move |_, _| {
        Ok(Box::new(ContinuousLpmResident {
            info,
            anchor_entered: entered_w,
            queue_loaded: loaded_w,
            admitted_order: order_w,
            outstanding_snapshots: snaps_w,
            engine_weak: slot_w,
        }))
    })
    .expect("continuous lpm engine opens");
    *engine_slot.lock().expect("engine slot") = Some(engine.clone());

    // 1. Submit `ANCHOR` and wait until it is actively running inside `run_continuous`.
    let anchor_stream = engine
        .submit(GenerationRequest::from_user("ANCHOR"))
        .expect("submit anchor");
    assert!(
        wait_until(|| anchor_entered.load(Ordering::SeqCst)),
        "anchor entered run_continuous"
    );

    // 2. While `ANCHOR` is in flight, enqueue:
    //    - 1 cancelled request (must be answered as Cancelled & forgotten on first `try_admit`),
    //    - 1 `COLD:starved` request,
    //    - 5 `HOT:0..5` cached-prefix requests.
    let cancelled = engine
        .submit(GenerationRequest::from_user("CANCELLED:mid_queue"))
        .expect("submit cancelled");
    cancelled.cancel();

    let cold = engine
        .submit(GenerationRequest::from_user("COLD:starved"))
        .expect("submit cold");
    let hot_streams: Vec<_> = (0..5)
        .map(|i| {
            engine
                .submit(GenerationRequest::from_user(format!("HOT:{i}")))
                .expect("submit hot")
        })
        .collect();

    // All 8 requests (1 anchor + 1 cancelled + 1 cold + 5 hot) are currently tracked in `outstanding`.
    assert_eq!(engine.outstanding_len(), 8);

    // Release the mid-run polling rounds (`max_slots = 2` per round).
    queue_loaded.store(true, Ordering::SeqCst);

    let (_c_chunks, c_term) = collect(&cancelled);
    assert_eq!(
        c_term
            .as_ref()
            .and_then(StreamEvent::outcome)
            .map(|o| o.finish_reason),
        Some(FinishReason::Cancelled),
        "cancelled queued request must finish as Cancelled during try_admit"
    );
    assert!(collect(&cold).1.is_some());
    for s in &hot_streams {
        assert!(collect(s).1.is_some());
    }
    assert!(collect(&anchor_stream).1.is_some());
    assert!(wait_until(|| engine.outstanding_len() == 0));

    let order = admitted_order.lock().expect("order lock").clone();
    // 6 live requests admitted in 3 rounds of `max_slots = 2`:
    // Round 1: HOT:0, HOT:1 (COLD skipped_rounds -> 1; CANCELLED swept -> outstanding drops 8 -> 5)
    // Round 2: HOT:2, HOT:3 (COLD skipped_rounds -> 2 == LPM_STARVATION_ROUNDS; outstanding drops 5 -> 3)
    // Round 3: COLD:starved promoted FIRST by starvation guard ahead of HOT:4! (outstanding drops 3 -> 1 = anchor only!)
    assert_eq!(
        order,
        vec!["HOT:0", "HOT:1", "HOT:2", "HOT:3", "COLD:starved", "HOT:4"],
        "ContinuousIntake must cap LPM selection to max_slots and enforce LPM_STARVATION_ROUNDS=2"
    );

    let snaps = outstanding_snapshots.lock().expect("snapshots").clone();
    assert_eq!(
        snaps,
        vec![5, 3, 1],
        "outstanding must shrink immediately as cancelled and mid-run jobs complete while anchor stays in flight"
    );

    *engine_slot.lock().expect("engine slot") = None;
    engine.shutdown();
}

#[test]
fn scripted_resident_signals_admitted_before_long_generation_finishes() {
    let (engine, _served) = open_scripted(Script::UntilCancelled, config(64, 4));

    let stream = engine
        .submit(GenerationRequest::from_user("keep going"))
        .expect("submit succeeds");

    assert!(stream.wait_admitted().is_ok());

    stream.cancel();
    let (_chunks, terminal) = collect(&stream);
    assert_eq!(
        terminal
            .as_ref()
            .and_then(StreamEvent::outcome)
            .map(|o| o.finish_reason),
        Some(FinishReason::Cancelled),
        "long generation must terminate cleanly when cancelled after admission"
    );

    engine.shutdown();
}
