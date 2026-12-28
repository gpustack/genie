//! The engine handle and the thread that owns the model.
//!
//! One model per engine, one execution thread per engine, requests served in
//! submission order. The public handle is `Send + Sync + Clone` and carries
//! no device: the device is opened and the weights are uploaded on the
//! execution thread and never leave it.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::config::EngineConfig;
use crate::error::{EngineError, GenerationError};
use crate::info::EngineInfo;
use crate::memory_guard::{MacOsMemoryPressure, MemoryPressureLevel, MemoryPressureSource};
use crate::request::GenerationRequest;
use crate::stream::{Cancel, EventQueue, FinishReason, Stream, StreamEvent};

/// How many events one stream buffers before its worker waits for the reader.
///
/// A slow reader throttles its own request instead of growing the queue
/// without bound. It is not configurable: a caller tunes the request queue
/// through `EngineConfig::queue_capacity`, and a second knob here would only
/// invite the two to disagree.
pub const EVENT_QUEUE_CAPACITY: usize = 64;

/// How many jobs one group holds.
///
/// Eight is the level the concurrency acceptance is measured at, and it is
/// where the device's weight traffic amortises best: a group reads the
/// model's weights once for the whole group, so a bigger group reads them
/// once for more tokens. It is not bigger because every request in a group
/// holds its own key-value cache, so the group's device memory grows with
/// its size, and the measurement kit's largest level is eight.
///
/// Eight is also the number of tokens the batched decode's row kernel folds
/// against one read of the weight, so a group of eight is the largest group
/// the kernel serves in one dispatch.
///
/// It is a constant rather than a startup value because
/// `EngineConfig` is built by callers outside this crate, and a field
/// there would break every one of them for a number the measurement fixes
/// anyway.
pub const GROUP_LIMIT: usize = 8;

/// How long the worker waits for the rest of a burst.
///
/// A burst of requests does not arrive in one instant. Each request is read,
/// rendered and submitted on its own thread, so a burst of four reaches the
/// queue spread over a few milliseconds. The worker takes the first request
/// of the burst with `recv`, and without a wait it finds the queue empty and
/// serves that request alone — which is the serialisation this rework exists
/// to remove.
///
/// The wait is bounded, and it is paid once per group rather than once per
/// request. A request that arrives on its own waits the window once, which is
/// less than a quarter of one decode step, and it is then served.
///
/// Four milliseconds is the window because that is the spread a burst of
/// eight threads shows on the reference machine: the threads are released
/// together and the server reads their bodies within a few milliseconds of
/// each other. A longer window would group more aggressively and cost more
/// latency to every request that arrives alone.
pub(crate) const GROUP_WINDOW: Duration = Duration::from_millis(4);

/// Maximum number of scheduling rounds a waiting request may be bypassed by
/// Longest Prefix Match (LPM) before being promoted unconditionally to the
/// front of the next group.
pub(crate) const LPM_STARVATION_ROUNDS: usize = 2;

/// Read-only prefix cache affinity computed for cache-aware LPM scheduling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PrefixAffinity {
    /// Number of leading prompt tokens already resident in the hot radix tree.
    pub(crate) matched_tokens: usize,
    /// Hash of the leading prompt page (`0` when unavailable), used to group
    /// waiting requests that share a cold system prompt back-to-back.
    pub(crate) prefix_hash: u64,
}

/// One accepted request, handed to the execution thread.
pub(crate) struct Job {
    pub(crate) request: GenerationRequest,
    pub(crate) events: Arc<EventQueue>,
    pub(crate) cancel: Cancel,
}

impl Job {
    /// Offer a chunk of text. False once the reader stopped listening.
    ///
    /// Nothing in this build emits a chunk yet: the resident scheduler
    /// supplies the only caller, and it lands with the device layer.
    #[allow(dead_code)]
    pub(crate) fn send_chunk(&self, text: String) -> bool {
        self.events.send_chunk(StreamEvent::Chunk { text })
    }

    /// End the request normally.
    pub(crate) fn finish(&self, outcome: crate::stream::Outcome) {
        self.events.send_terminal(StreamEvent::Done(outcome));
    }

    /// End the request with a failure.
    pub(crate) fn fail(&self, error: GenerationError) {
        self.events.send_terminal(StreamEvent::Failed(error));
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Say that the execution thread has started serving this request.
    ///
    /// A request the worker is serving belongs to the worker: a shutdown
    /// leaves it alone, and the worker answers it. A request the worker has
    /// not reached is cancelled by the shutdown instead, because no other
    /// answer is coming for it.
    ///
    /// The resident marks a request when it starts serving it, rather than
    /// the engine marking it when the request leaves the queue. A group is
    /// taken out of the queue before it is served, and a request in a group
    /// the worker never reached is a request the worker never served.
    pub(crate) fn mark_started(&self) {
        self.events.mark_started();
    }

    /// Signal that pre-prefill request validation, template rendering,
    /// tokenization, context-bound checks, and visual planning succeeded.
    pub(crate) fn mark_admitted(&self) {
        self.events.mark_admitted();
    }
}

/// The resident model, owned by the execution thread.
///
/// The production resident loads the weights once, on the execution thread,
/// and serves each request as reset, prefill and decode. `run` keeps a
/// default that validates and then refuses, so a resident which forgets to
/// implement it fails loudly instead of returning empty output. The tests
/// drive the trait through a scripted resident, which is why the default
/// path is not exercised by them.
///
/// It carries no `Send` bound on purpose. The resident is constructed on the
/// execution thread and used there, so it never crosses a thread boundary and
/// a device inside it needs no unsafe wrapper to prove otherwise.
pub(crate) trait Resident: 'static {
    /// The resolved description a server renders into `/v1/models`.
    fn info(&self) -> EngineInfo;

    /// Actual post-open planned GPU UMA footprint in bytes (weights + active
    /// MoE expert slot pool + workspace + drafter + KV/prefix budgets,
    /// excluding offloaded mmap/NVMe tables), or `None` when unreported.
    fn planned_uma_bytes(&self) -> Option<u64> {
        None
    }

    /// Serve one request to completion.
    ///
    /// The default refuses rather than inventing output. It validates first,
    /// because that is the order every resident has to follow before it
    /// touches a device, and it reports a cancelled request as cancelled
    /// because that is the more accurate reason it ended.
    fn run(&mut self, job: Job) {
        if let Err(error) = job.request.validate() {
            job.fail(error);
            return;
        }
        if job.is_cancelled() {
            job.finish(crate::stream::Outcome::new(
                FinishReason::Cancelled,
                0,
                0,
                None,
            ));
            return;
        }
        job.fail(GenerationError::Unsupported(
            "this resident does not implement the request path".to_string(),
        ));
    }

    /// Serve several jobs together.
    ///
    /// The default runs them one at a time, and that is the whole contract:
    /// a group is an opportunity, not a requirement. The scripted residents
    /// in this tree do not override it, so they keep answering one request
    /// at a time, and a resident that has nothing to batch loses nothing by
    /// inheriting this.
    ///
    /// The jobs arrive in submission order, and every one of them has already
    /// been checked for cancellation, so a resident that groups them does not
    /// have to check again.
    ///
    /// **A resident that overrides this marks each job started as it starts
    /// serving it** — see [`Job::mark_started`]. The default marks each job
    /// as it runs it, and a resident that serves a group together marks the
    /// whole group when it takes it.
    fn run_group(&mut self, jobs: Vec<Job>) {
        for job in jobs {
            job.mark_started();
            self.run(job);
        }
    }

    /// Serve an initial batch while polling `intake` for newly arrived work.
    ///
    /// The default delegates to [`Resident::run_group`] and forgets each job's
    /// outstanding event queue once the group finishes, keeping scripted and
    /// single-request residents working unchanged.
    fn run_continuous(&mut self, first_batch: Vec<Job>, intake: &mut ContinuousIntake<'_>) {
        let queues: Vec<Arc<EventQueue>> = first_batch
            .iter()
            .map(|job| Arc::clone(&job.events))
            .collect();
        self.run_group(first_batch);
        for events in &queues {
            intake.forget_job(events);
        }
    }

    /// Whether cache-aware Longest Prefix Match (LPM) scheduling should reorder
    /// waiting bursts to maximize radix prefix reuse.
    ///
    /// Defaults to `false` so residents without an active prefix cache preserve
    /// strict FIFO submission order.
    fn is_lpm_enabled(&self) -> bool {
        false
    }

    /// Cheap read-only prefix affinity probe used by LPM scheduling.
    fn prefix_affinity(&self, _request: &GenerationRequest) -> PrefixAffinity {
        PrefixAffinity::default()
    }

    /// Enforce memory-pressure policy (e.g. shedding unpinned prefix cache).
    fn on_memory_pressure(&mut self) {}

    /// How many decode forwards the resident ran, under test.
    ///
    /// A group that advances together runs one forward per round; the same
    /// requests served one after the other run one each. The count is what
    /// tells the two apart.
    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        0
    }

    /// How many physical KV pages the resident's pool currently holds in use,
    /// under test.
    #[cfg(test)]
    fn kv_used_pages(&self) -> usize {
        0
    }

    /// Execute one chunk of text prefill, then cancel before the next chunk,
    /// under test.
    #[cfg(test)]
    fn step_one_prefill_then_cancel(&mut self, _job: Job) -> crate::stream::Outcome {
        panic!("step_one_prefill_then_cancel is only implemented on QwenResident")
    }
}

/// Non-blocking admission and completion handle passed into
/// [`Resident::run_continuous`].
pub(crate) struct ContinuousIntake<'a> {
    source: Option<IntakeSource<'a>>,
}

struct IntakeSource<'a> {
    intake: &'a (Mutex<IntakeQueue>, Condvar),
    outstanding: &'a Outstanding,
    closed: &'a AtomicBool,
}

impl<'a> ContinuousIntake<'a> {
    fn new(
        intake: &'a (Mutex<IntakeQueue>, Condvar),
        outstanding: &'a Outstanding,
        closed: &'a AtomicBool,
    ) -> Self {
        Self {
            source: Some(IntakeSource {
                intake,
                outstanding,
                closed,
            }),
        }
    }

    /// Build a detached handle with no backing intake queue (used when
    /// [`Resident::run_group`] runs directly in tests).
    pub(crate) fn empty() -> ContinuousIntake<'static> {
        ContinuousIntake { source: None }
    }

    /// Immediately remove a completed, failed, or cancelled job's event queue
    /// from the engine's `outstanding` shutdown registry.
    pub(crate) fn forget_job(&self, events: &Arc<EventQueue>) {
        if let Some(source) = &self.source {
            forget(source.outstanding, events);
        }
    }

    /// Poll the intake queue without blocking, immediately finishing and
    /// forgetting any cancelled jobs, and return up to `max_slots` live jobs
    /// ordered by LPM (when enabled on `resident`) or FIFO.
    pub(crate) fn try_admit(&mut self, resident: &dyn Resident, max_slots: usize) -> Vec<Job> {
        if max_slots == 0 {
            return Vec::new();
        }
        let Some(source) = &self.source else {
            return Vec::new();
        };
        if source.closed.load(Ordering::Acquire) {
            return Vec::new();
        }
        let (lock, _cvar) = source.intake;
        let selected = {
            let mut queue = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if source.closed.load(Ordering::Acquire) || queue.entries.is_empty() {
                return Vec::new();
            }

            let mut live_entries = VecDeque::with_capacity(queue.entries.len());
            while let Some(entry) = queue.entries.pop_front() {
                if entry.job.is_cancelled() {
                    let events = Arc::clone(&entry.job.events);
                    entry.job.finish(crate::stream::Outcome::new(
                        FinishReason::Cancelled,
                        0,
                        0,
                        None,
                    ));
                    forget(source.outstanding, &events);
                } else {
                    live_entries.push_back(entry);
                }
            }
            queue.entries = live_entries;
            if queue.entries.is_empty() {
                return Vec::new();
            }

            if resident.is_lpm_enabled() {
                select_lpm_group(resident, &mut queue.entries, max_slots)
            } else {
                let take = queue.entries.len().min(max_slots);
                (0..take)
                    .filter_map(|_| queue.entries.pop_front().map(|q| q.job))
                    .collect()
            }
        };

        let mut live = Vec::with_capacity(selected.len());
        for job in selected {
            if job.is_cancelled() {
                let events = Arc::clone(&job.events);
                job.finish(crate::stream::Outcome::new(
                    FinishReason::Cancelled,
                    0,
                    0,
                    None,
                ));
                forget(source.outstanding, &events);
                continue;
            }
            live.push(job);
        }
        live
    }
}

/// Detected resident model family for a local checkpoint path (directory or
/// GGUF shard file).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    /// Qwen3.5 / default ChatML dense backbone.
    Qwen3_5,
    /// Qwen4 sparse MoE (`qwen4_moe`).
    Qwen4,
    /// Hy4-flash (`hy_v4_flash`).
    Hy4Flash,
    /// MiniCPM5 (`minicpm5`).
    MiniCpm5,
    /// Clover self-speculative sparse MoE (`clover_moe`).
    Clover,
    /// MuseGlimmer (`muse_glimmer`).
    MuseGlimmer,
    /// DeepSeek-V4.1-Flash GGUF (`deepseek41`).
    DeepSeekV4Flash,
    /// Mistral 5 Nano (`mistral_large5`).
    MistralLarge5,
}

impl ModelFamily {
    /// Canonical lowercase architecture identifier for routing and logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3_5 => "qwen3_5",
            Self::Qwen4 => "qwen4_moe",
            Self::Hy4Flash => "hy_v4_flash",
            Self::MiniCpm5 => "minicpm5",
            Self::Clover => "clover_moe",
            Self::MuseGlimmer => "muse_glimmer",
            Self::DeepSeekV4Flash => deepseek_v4_flash::ARCHITECTURE,
            Self::MistralLarge5 => "mistral_large5",
        }
    }
}

impl std::fmt::Display for ModelFamily {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Detect the resident [`ModelFamily`] for a local model directory or GGUF shard
/// path without loading weights or requiring `config.json` on GGUF checkpoints.
pub fn detect_model_family(path: &Path) -> ModelFamily {
    if crate::deepseek_v4_flash_resident::is_deepseek_v4_flash_path(path) {
        ModelFamily::DeepSeekV4Flash
    } else if crate::hy4_flash_resident::is_hy4_flash_directory(path) {
        ModelFamily::Hy4Flash
    } else if crate::minicpm5_resident::is_minicpm5_directory(path) {
        ModelFamily::MiniCpm5
    } else if crate::clover_resident::is_clover_directory(path) {
        ModelFamily::Clover
    } else if crate::qwen4_resident::is_qwen4_directory(path) {
        ModelFamily::Qwen4
    } else if crate::muse_glimmer_resident::is_muse_glimmer_directory(path) {
        ModelFamily::MuseGlimmer
    } else if crate::mistral_large5_resident::is_mistral_large5_directory(path) {
        ModelFamily::MistralLarge5
    } else {
        ModelFamily::Qwen3_5
    }
}

/// A cloneable handle to one resident model.
#[derive(Debug, Clone)]
pub struct Engine {
    inner: Arc<EngineInner>,
}

/// The queues of every request the engine still owes an outcome to.
type Outstanding = Arc<Mutex<Vec<Arc<EventQueue>>>>;

struct QueuedJob {
    job: Job,
    skipped_rounds: usize,
}

impl std::fmt::Debug for QueuedJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueuedJob")
            .field("skipped_rounds", &self.skipped_rounds)
            .finish()
    }
}

#[derive(Debug)]
struct IntakeQueue {
    entries: VecDeque<QueuedJob>,
    capacity: usize,
    closed: bool,
}

struct EngineInner {
    info: EngineInfo,
    planned_uma_bytes: Option<u64>,
    /// Bounded intake queue shared with the execution thread. Setting `closed`
    /// and notifying the condvar disconnects the worker loop cleanly.
    intake: Arc<(Mutex<IntakeQueue>, Condvar)>,
    /// Requests that are running or still queued. `shutdown` cancels these
    /// before it joins, because a worker parked on a full output queue would
    /// otherwise never come back.
    outstanding: Outstanding,
    worker: Mutex<Option<JoinHandle<()>>>,
    /// Shared with the execution thread, which raises it when it stops for any
    /// reason. `shutdown` raises it too. It means "no request will be
    /// accepted", not "the thread has been waited for".
    closed: Arc<AtomicBool>,
    /// Whether `shutdown` has already run. Separate from `closed` because the
    /// thread raises `closed` by itself, and a thread that stopped on its own
    /// still has to be joined.
    shutting_down: AtomicBool,
    /// macOS (or injected) memory-pressure source checked on submission.
    pressure: Arc<dyn MemoryPressureSource>,
}

impl std::fmt::Debug for EngineInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineInner")
            .field("info", &self.info)
            .field("closed", &self.closed)
            .field("shutting_down", &self.shutting_down)
            .field("pressure_level", &self.pressure.level())
            .finish()
    }
}

impl Engine {
    /// Open the device, compile every kernel, upload the model, and start the
    /// execution thread. Nothing else uploads weights.
    pub fn open(directory: &Path, config: EngineConfig) -> Result<Self, EngineError> {
        Self::spawn(directory.to_path_buf(), config, |directory, config| {
            if crate::deepseek_v4_flash_resident::is_deepseek_v4_flash_path(directory) {
                return crate::deepseek_v4_flash_resident::load_deepseek_v4_flash_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::hy4_flash_resident::is_hy4_flash_directory(directory) {
                return crate::hy4_flash_resident::load_hy4_flash_with_pressure_and_options(
                    directory,
                    config,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::minicpm5_resident::is_minicpm5_directory(directory) {
                return crate::minicpm5_resident::load_minicpm5_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::clover_resident::is_clover_directory(directory) {
                return crate::clover_resident::load_clover_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::qwen4_resident::is_qwen4_path_with_auxiliary(
                directory,
                &config.extra_gguf_shards,
            ) {
                return crate::qwen4_resident::load_qwen4_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::muse_glimmer_resident::is_muse_glimmer_directory(directory) {
                return crate::muse_glimmer_resident::load_muse_glimmer_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::mistral_large5_resident::is_mistral_large5_directory(directory) {
                return crate::mistral_large5_resident::load_mistral_large5_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            crate::qwen3_5_resident::load(directory, config)
        })
    }

    /// Open a serving resident with an explicit single-token MLP preference.
    pub fn open_with_mlp(
        directory: &Path,
        config: EngineConfig,
        mlp: crate::DecodeMlp,
    ) -> Result<Self, EngineError> {
        Self::open_with_options(directory, config, mlp, crate::EngineOpenOptions::default())
    }

    /// Open a serving resident with explicit [`DecodeMlp`](crate::DecodeMlp) and
    /// [`EngineOpenOptions`](crate::EngineOpenOptions).
    pub fn open_with_options(
        directory: &Path,
        config: EngineConfig,
        mlp: crate::DecodeMlp,
        options: crate::EngineOpenOptions,
    ) -> Result<Self, EngineError> {
        Self::spawn(directory.to_path_buf(), config, move |directory, config| {
            if crate::deepseek_v4_flash_resident::is_deepseek_v4_flash_path(directory) {
                return crate::deepseek_v4_flash_resident::load_deepseek_v4_flash_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    options,
                );
            }
            if crate::hy4_flash_resident::is_hy4_flash_directory(directory) {
                return crate::hy4_flash_resident::load_hy4_flash_with_pressure_and_options(
                    directory,
                    config,
                    Arc::new(MacOsMemoryPressure::default()),
                    options,
                );
            }
            if crate::minicpm5_resident::is_minicpm5_directory(directory) {
                return crate::minicpm5_resident::load_minicpm5_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    options,
                );
            }
            if crate::clover_resident::is_clover_directory(directory) {
                return crate::clover_resident::load_clover_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    options,
                );
            }
            if crate::qwen4_resident::is_qwen4_path_with_auxiliary(
                directory,
                &config.extra_gguf_shards,
            ) {
                return crate::qwen4_resident::load_qwen4_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    options,
                );
            }
            if crate::muse_glimmer_resident::is_muse_glimmer_directory(directory) {
                return crate::muse_glimmer_resident::load_muse_glimmer_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    options,
                );
            }
            if crate::mistral_large5_resident::is_mistral_large5_directory(directory) {
                return crate::mistral_large5_resident::load_mistral_large5_with_pressure_and_options(
                    directory,
                    config,
                    None,
                    Arc::new(MacOsMemoryPressure::default()),
                    options,
                );
            }
            crate::qwen3_5_resident::load_with_full_options(directory, config, None, mlp, options)
        })
    }

    /// Open the device with a cold tier behind the prefix cache.
    ///
    /// The cold tier is the disk tier the cache's prefixes outlive in. It is
    /// off unless a caller names one, and naming one does not change the
    /// engine's own configuration: the tier's settings travel beside it.
    pub fn open_with_cold(
        directory: &Path,
        config: EngineConfig,
        cold: Option<crate::prefix_cache::ColdCacheConfig>,
    ) -> Result<Self, EngineError> {
        Self::spawn(directory.to_path_buf(), config, move |directory, config| {
            if crate::deepseek_v4_flash_resident::is_deepseek_v4_flash_path(directory) {
                return crate::deepseek_v4_flash_resident::load_deepseek_v4_flash_with_pressure_and_options(
                    directory,
                    config,
                    cold,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::hy4_flash_resident::is_hy4_flash_directory(directory) {
                return crate::hy4_flash_resident::load_hy4_flash_with_pressure_and_options(
                    directory,
                    config,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::minicpm5_resident::is_minicpm5_directory(directory) {
                return crate::minicpm5_resident::load_minicpm5_with_pressure_and_options(
                    directory,
                    config,
                    cold,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::clover_resident::is_clover_directory(directory) {
                return crate::clover_resident::load_clover_with_pressure_and_options(
                    directory,
                    config,
                    cold,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::qwen4_resident::is_qwen4_path_with_auxiliary(
                directory,
                &config.extra_gguf_shards,
            ) {
                return crate::qwen4_resident::load_qwen4_with_pressure_and_options(
                    directory,
                    config,
                    cold,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::muse_glimmer_resident::is_muse_glimmer_directory(directory) {
                return crate::muse_glimmer_resident::load_muse_glimmer_with_pressure_and_options(
                    directory,
                    config,
                    cold,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            if crate::mistral_large5_resident::is_mistral_large5_directory(directory) {
                return crate::mistral_large5_resident::load_mistral_large5_with_pressure_and_options(
                    directory,
                    config,
                    cold,
                    Arc::new(MacOsMemoryPressure::default()),
                    crate::EngineOpenOptions::default(),
                );
            }
            crate::qwen3_5_resident::load_with_options(
                directory,
                config,
                cold,
                crate::DecodeMlp::default(),
            )
        })
    }

    /// Open the device with an explicit [`MemoryPressureSource`] (for testing
    /// `Warn`/`Critical` shedding and `Overloaded` admission rejection).
    pub fn open_with_pressure_source(
        directory: &Path,
        config: EngineConfig,
        pressure: Arc<dyn MemoryPressureSource>,
    ) -> Result<Self, EngineError> {
        let pressure_for_resident = Arc::clone(&pressure);
        Self::spawn_with_pressure(
            directory.to_path_buf(),
            config,
            pressure,
            move |directory, config| {
                if crate::deepseek_v4_flash_resident::is_deepseek_v4_flash_path(directory) {
                    return crate::deepseek_v4_flash_resident::load_deepseek_v4_flash_with_pressure_and_options(
                        directory,
                        config,
                        None,
                        pressure_for_resident,
                        crate::EngineOpenOptions::default(),
                    );
                }
                if crate::hy4_flash_resident::is_hy4_flash_directory(directory) {
                    return crate::hy4_flash_resident::load_hy4_flash_with_pressure_and_options(
                        directory,
                        config,
                        pressure_for_resident,
                        crate::EngineOpenOptions::default(),
                    );
                }
                if crate::minicpm5_resident::is_minicpm5_directory(directory) {
                    return crate::minicpm5_resident::load_minicpm5_with_pressure_and_options(
                        directory,
                        config,
                        None,
                        pressure_for_resident,
                        crate::EngineOpenOptions::default(),
                    );
                }
                if crate::clover_resident::is_clover_directory(directory) {
                    return crate::clover_resident::load_clover_with_pressure_and_options(
                        directory,
                        config,
                        None,
                        pressure_for_resident,
                        crate::EngineOpenOptions::default(),
                    );
                }
                if crate::qwen4_resident::is_qwen4_path_with_auxiliary(
                    directory,
                    &config.extra_gguf_shards,
                ) {
                    return crate::qwen4_resident::load_qwen4_with_pressure_and_options(
                        directory,
                        config,
                        None,
                        pressure_for_resident,
                        crate::EngineOpenOptions::default(),
                    );
                }
                if crate::muse_glimmer_resident::is_muse_glimmer_directory(directory) {
                    return crate::muse_glimmer_resident::load_muse_glimmer_with_pressure_and_options(
                        directory,
                        config,
                        None,
                        pressure_for_resident,
                        crate::EngineOpenOptions::default(),
                    );
                }
                if crate::mistral_large5_resident::is_mistral_large5_directory(directory) {
                    return crate::mistral_large5_resident::load_mistral_large5_with_pressure_and_options(
                        directory,
                        config,
                        None,
                        pressure_for_resident,
                        crate::EngineOpenOptions::default(),
                    );
                }
                crate::qwen3_5_resident::load_with_pressure(
                    directory,
                    config,
                    None,
                    crate::DecodeMlp::default(),
                    pressure_for_resident,
                )
            },
        )
    }

    /// Describe the resident model. Carries no device resource.
    pub fn info(&self) -> EngineInfo {
        self.inner.info.clone()
    }

    /// Actual post-open planned GPU UMA footprint in bytes (weights + active
    /// MoE expert slot pool + workspace + drafter + KV/prefix budgets,
    /// excluding offloaded mmap/NVMe tables), or `None` for scripted test
    /// residents.
    pub fn planned_uma_bytes(&self) -> Option<u64> {
        self.inner.planned_uma_bytes
    }

    /// Hand a request to the execution thread. Never blocks.
    ///
    /// Field validation happens on the execution thread, so a bad field
    /// arrives as `StreamEvent::Failed` rather than as a refusal here. The
    /// failures this reports are about the engine itself: a full queue, or an
    /// execution thread that has stopped.
    pub fn submit(&self, request: GenerationRequest) -> Result<Stream, EngineError> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(EngineError::WorkerGone);
        }
        if self.inner.pressure.level() == MemoryPressureLevel::Critical {
            let (_lock, cvar) = &*self.inner.intake;
            cvar.notify_one();
            return Err(EngineError::Overloaded(
                "macOS memory pressure is critical".to_string(),
            ));
        }

        let cancel = Cancel::new();
        let events = Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY, cancel.clone()));
        // Kept so a refused submission can take the record back off.
        let events_for_forget = Arc::clone(&events);
        let job = Job {
            request,
            events: Arc::clone(&events),
            cancel: cancel.clone(),
        };

        let (lock, cvar) = &*self.inner.intake;
        let mut queue = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if queue.closed {
            return Err(EngineError::WorkerGone);
        }
        // Recorded before enqueueing, never after it. The worker drops a
        // request off this registry as soon as it owes nothing, so a request
        // that finishes quickly can be dropped before the thread that
        // submitted it records it. That drop would find nothing and the
        // record would outlive the request.
        self.inner
            .outstanding
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(Arc::clone(&events));
        let accepted = if queue.entries.len() >= queue.capacity {
            Err(EngineError::QueueFull {
                capacity: self.inner.info.queue_capacity,
            })
        } else {
            queue.entries.push_back(QueuedJob {
                job,
                skipped_rounds: 0,
            });
            cvar.notify_one();
            Ok(Stream::new(events, cancel))
        };
        drop(queue);
        if accepted.is_err() {
            forget(&self.inner.outstanding, &events_for_forget);
            return accepted;
        }
        // The execution thread can stop between the send above and the record
        // that went with it, and it drains the registry once it has. Reading
        // the flag after the record closes that window: the drain happens
        // after the flag is raised, so a record this read does not see is one
        // the drain still reaches.
        if self.inner.closed.load(Ordering::Acquire) {
            forget(&self.inner.outstanding, &events_for_forget);
            return Err(EngineError::WorkerGone);
        }
        accepted
    }

    /// Stop the execution thread and wait for it. Later calls to `submit`
    /// report `WorkerGone`. Safe to call more than once, and safe to call
    /// through any clone of the handle.
    ///
    /// Dropping every `Engine` clone also ends the thread, but that path does
    /// not wait for it; call this when the shutdown must be observed.
    pub fn shutdown(&self) {
        // Its own flag, not `closed`. The execution thread raises `closed`
        // when it stops, and a thread that stopped on its own still has to
        // be joined here. Sharing the flag would let a lost worker talk this
        // method out of the one call that observes it.
        if self.inner.shutting_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.inner.closed.store(true, Ordering::Release);
        // Closing the intake queue wakes the worker loop and ends it after the
        // request in flight.
        {
            let (lock, cvar) = &*self.inner.intake;
            let mut queue = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            queue.closed = true;
            cvar.notify_all();
        }
        // A worker parked on a full output queue would keep this join from
        // ever returning, so every request is cancelled first.
        //
        // Only the requests the worker never took are answered here. One it
        // is running still belongs to it: it reports the real usage, or, if
        // it never comes back, the guard on its way out fails it. Asking and
        // answering are one step on the queue, so a request the worker takes
        // while shutdown is walking the registry is still left on it rather
        // than left off it with nobody to answer.
        {
            let mut pending = self
                .inner
                .outstanding
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let every = std::mem::take(&mut *pending);
            for events in &every {
                // Wakes a blocked reader and a blocked producer together.
                events.cancel();
                if !events.claim_for_shutdown() {
                    pending.push(Arc::clone(events));
                }
            }
        }
        let mut slot = self
            .inner
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(worker) = slot.take() {
            let _ = worker.join();
        }
    }

    /// How many requests still owe an outcome. Test-only: it is what shows
    /// that a finished request left the registry.
    #[cfg(test)]
    pub(crate) fn outstanding_len(&self) -> usize {
        self.inner
            .outstanding
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    /// Whether the execution thread's handle has been taken, which only a
    /// `shutdown` that reached its join does. Test-only.
    #[cfg(test)]
    pub(crate) fn worker_is_joined(&self) -> bool {
        self.inner
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_none()
    }

    /// Start the execution thread and complete the load handshake.
    ///
    /// `load` runs on the execution thread, which is the only thread that
    /// ever holds a device.
    pub(crate) fn spawn(
        directory: PathBuf,
        config: EngineConfig,
        load: impl FnOnce(&Path, &EngineConfig) -> Result<Box<dyn Resident>, EngineError>
            + Send
            + 'static,
    ) -> Result<Self, EngineError> {
        Self::spawn_with_pressure(
            directory,
            config,
            Arc::new(MacOsMemoryPressure::default()),
            load,
        )
    }

    pub(crate) fn spawn_with_pressure(
        directory: PathBuf,
        config: EngineConfig,
        pressure: Arc<dyn MemoryPressureSource>,
        load: impl FnOnce(&Path, &EngineConfig) -> Result<Box<dyn Resident>, EngineError>
            + Send
            + 'static,
    ) -> Result<Self, EngineError> {
        config.validate()?;

        let max_concurrency = config.max_concurrency;
        let (ready_tx, ready_rx) =
            sync_channel::<Result<(EngineInfo, Option<u64>), EngineError>>(1);
        let intake = Arc::new((
            Mutex::new(IntakeQueue {
                entries: VecDeque::with_capacity(config.queue_capacity),
                capacity: config.queue_capacity,
                closed: false,
            }),
            Condvar::new(),
        ));
        let intake_for_worker = Arc::clone(&intake);
        let outstanding: Outstanding = Arc::new(Mutex::new(Vec::new()));
        let outstanding_for_worker = Arc::clone(&outstanding);
        let closed: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let closed_for_worker = Arc::clone(&closed);

        // The device is opened and the weights are uploaded here, never on
        // the caller's thread, so no device object crosses this boundary.
        let worker = std::thread::Builder::new()
            .name("genie-engine".to_string())
            .spawn(move || {
                metal::os::set_current_thread_user_interactive_qos();
                let resident = match load(&directory, &config) {
                    Ok(resident) => resident,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                if ready_tx
                    .send(Ok((resident.info(), resident.planned_uma_bytes())))
                    .is_err()
                {
                    return;
                }
                serve(
                    resident,
                    intake_for_worker,
                    &outstanding_for_worker,
                    &closed_for_worker,
                    max_concurrency,
                );
            })
            .map_err(|error| {
                EngineError::Device(format!("cannot start the execution thread: {error}"))
            })?;

        let (info, planned_uma_bytes) = match ready_rx.recv() {
            Ok(Ok(payload)) => payload,
            Ok(Err(error)) => {
                let _ = worker.join();
                return Err(error);
            }
            Err(_) => {
                let _ = worker.join();
                return Err(EngineError::WorkerGone);
            }
        };

        Ok(Self {
            inner: Arc::new(EngineInner {
                info,
                planned_uma_bytes,
                intake,
                outstanding,
                worker: Mutex::new(Some(worker)),
                closed,
                shutting_down: AtomicBool::new(false),
                pressure,
            }),
        })
    }
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.intake;
        let mut queue = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        queue.closed = true;
        cvar.notify_all();
    }
}

/// Serve requests in submission order until the channel disconnects.
///
/// A burst of requests becomes one group, and the group is served together.
/// The device reads the model's weights once for the whole group rather than
/// once per request, which is the whole point of the grouping: the
/// aggregate token rate rises with the concurrency instead of staying flat.
///
/// The grouping is a queue, not a scheduler. The first job is taken with
/// `recv`, which blocks exactly as the loop it replaced did, and the rest of
/// the group is taken with a bounded wait, so a request that arrives after
/// the group was formed waits for the next one rather than holding this one
/// up.
///
/// The wait is what makes a burst one group. A burst does not arrive in one
/// instant: the requests are submitted one at a time by their own threads,
/// so the queue holds the first request a moment before it holds the rest.
/// Without the wait the worker serves the first request alone and the burst
/// is served one request at a time, which is the serialisation this rework
/// exists to remove.
/// Select up to `max_slots` jobs from `pending` using Longest Prefix Match
/// (LPM) with starvation prevention.
///
/// 1. Any waiting request whose `skipped_rounds >= LPM_STARVATION_ROUNDS` is
///    admitted unconditionally first (in FIFO order) so unrelated requests are
///    never starved by a steady stream of cached-prefix bursts.
/// 2. Remaining slots prioritize longer hot radix cache matches, then larger
///    shared-prefix cohorts among waiting requests, breaking ties in FIFO order.
/// 3. Chosen jobs are ordered so cached hits run first and jobs sharing a
///    leading prefix hash run back-to-back, maximizing cache hits inside the
///    group before eviction can run.
/// 4. Every job left in `pending` has its `skipped_rounds` incremented by 1.
fn select_lpm_group(
    resident: &dyn Resident,
    pending: &mut VecDeque<QueuedJob>,
    max_slots: usize,
) -> Vec<Job> {
    if max_slots == 0 || pending.is_empty() {
        return Vec::new();
    }
    let n = pending.len();
    if n == 1 {
        return pending.pop_front().into_iter().map(|q| q.job).collect();
    }

    let affinities: Vec<PrefixAffinity> = pending
        .iter()
        .map(|entry| resident.prefix_affinity(&entry.job.request))
        .collect();

    let mut hash_counts: HashMap<u64, usize> = HashMap::new();
    for aff in &affinities {
        if aff.prefix_hash != 0 {
            *hash_counts.entry(aff.prefix_hash).or_insert(0) += 1;
        }
    }

    let mut chosen_flags = vec![false; n];
    let mut chosen_indices: Vec<usize> = Vec::with_capacity(max_slots.min(n));

    // Phase 1: Starvation guard — promote any job bypassed >= LPM_STARVATION_ROUNDS.
    for (idx, entry) in pending.iter().enumerate() {
        if chosen_indices.len() >= max_slots {
            break;
        }
        if entry.skipped_rounds >= LPM_STARVATION_ROUNDS {
            chosen_flags[idx] = true;
            chosen_indices.push(idx);
        }
    }

    // Phase 2: Fill remaining slots by (matched_tokens DESC, cohort_size DESC, FIFO).
    if chosen_indices.len() < max_slots {
        let mut candidates: Vec<usize> = (0..n).filter(|&i| !chosen_flags[i]).collect();
        candidates.sort_by(|&a, &b| {
            let aff_a = affinities[a];
            let aff_b = affinities[b];
            let cohort_a = if aff_a.prefix_hash != 0 {
                hash_counts.get(&aff_a.prefix_hash).copied().unwrap_or(0)
            } else {
                0
            };
            let cohort_b = if aff_b.prefix_hash != 0 {
                hash_counts.get(&aff_b.prefix_hash).copied().unwrap_or(0)
            } else {
                0
            };
            aff_b
                .matched_tokens
                .cmp(&aff_a.matched_tokens)
                .then_with(|| cohort_b.cmp(&cohort_a))
                .then_with(|| a.cmp(&b))
        });
        for idx in candidates {
            if chosen_indices.len() >= max_slots {
                break;
            }
            chosen_flags[idx] = true;
            chosen_indices.push(idx);
        }
    }

    // Order the chosen group so highest-affinity prefix cohorts run adjacently,
    // while keeping starved promotions at the front.
    let mut group_order: Vec<(usize, bool, usize, usize, u64)> = chosen_indices
        .into_iter()
        .map(|idx| {
            let starved = pending[idx].skipped_rounds >= LPM_STARVATION_ROUNDS;
            let aff = affinities[idx];
            let cohort = if aff.prefix_hash != 0 {
                hash_counts.get(&aff.prefix_hash).copied().unwrap_or(0)
            } else {
                0
            };
            (idx, starved, aff.matched_tokens, cohort, aff.prefix_hash)
        })
        .collect();
    // Precompute best matched_tokens per prefix_hash inside this chosen group
    // so all members of a shared-prefix cohort stay contiguous.
    let mut best_for_hash: HashMap<u64, usize> = HashMap::new();
    for &(_, _, matched, _, hash) in &group_order {
        if hash != 0 {
            let entry = best_for_hash.entry(hash).or_insert(0);
            *entry = (*entry).max(matched);
        }
    }
    group_order.sort_by(|a, b| {
        // Starved promotions always stay at the front in strict FIFO order.
        if a.1 || b.1 {
            return b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        }
        let best_a = if a.4 != 0 {
            best_for_hash.get(&a.4).copied().unwrap_or(a.2)
        } else {
            a.2
        };
        let best_b = if b.4 != 0 {
            best_for_hash.get(&b.4).copied().unwrap_or(b.2)
        } else {
            b.2
        };
        best_b
            .cmp(&best_a)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.4.cmp(&b.4))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    // Extract chosen entries and increment `skipped_rounds` for remaining entries.
    let mut all: Vec<Option<QueuedJob>> = pending.drain(..).map(Some).collect();
    let mut selected = Vec::with_capacity(group_order.len());
    for (idx, ..) in group_order {
        if let Some(entry) = all[idx].take() {
            selected.push(entry.job);
        }
    }
    for mut entry in all.into_iter().flatten() {
        entry.skipped_rounds = entry.skipped_rounds.saturating_add(1);
        pending.push_back(entry);
    }
    selected
}

fn serve(
    mut resident: Box<dyn Resident>,
    intake: Arc<(Mutex<IntakeQueue>, Condvar)>,
    outstanding: &Outstanding,
    closed: &AtomicBool,
    max_concurrency: usize,
) {
    let max_concurrency = max_concurrency.max(1);
    let _guard = StoppedGuard {
        outstanding,
        closed,
    };
    // Read once, because the trace is a measurement aid and the environment
    // is not cheap to read on every group.
    let trace = std::env::var("GENIE_TRACE_PROBE").is_ok();
    let (lock, cvar) = &*intake;
    loop {
        resident.on_memory_pressure();
        let (formed_at, group) = {
            let mut queue = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            while queue.entries.is_empty() && !queue.closed {
                let (next_queue, timeout) = cvar
                    .wait_timeout(queue, Duration::from_millis(250))
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                queue = next_queue;
                if timeout.timed_out() && queue.entries.is_empty() && !queue.closed {
                    drop(queue);
                    resident.on_memory_pressure();
                    queue = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            }
            if queue.entries.is_empty() && queue.closed {
                break;
            }
            let formed_at = Instant::now();
            // The rest of the burst arrives over the next few milliseconds. The
            // deadline is one instant for the whole group, so the group's wait
            // is the window whatever the burst's shape.
            let deadline = formed_at + GROUP_WINDOW;
            while queue.entries.len() < max_concurrency && !queue.closed {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (next_queue, timeout) = cvar
                    .wait_timeout(queue, deadline - now)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                queue = next_queue;
                if timeout.timed_out() {
                    break;
                }
            }

            // Finish cancelled requests immediately before forming the group so
            // cancelled jobs never occupy LPM slots or delay live work.
            let mut live_entries = VecDeque::with_capacity(queue.entries.len());
            while let Some(entry) = queue.entries.pop_front() {
                if entry.job.is_cancelled() {
                    let events = Arc::clone(&entry.job.events);
                    entry.job.finish(crate::stream::Outcome::new(
                        FinishReason::Cancelled,
                        0,
                        0,
                        None,
                    ));
                    forget(outstanding, &events);
                } else {
                    live_entries.push_back(entry);
                }
            }
            queue.entries = live_entries;
            if queue.entries.is_empty() {
                continue;
            }

            let selected = if resident.is_lpm_enabled() {
                select_lpm_group(resident.as_ref(), &mut queue.entries, max_concurrency)
            } else {
                let take = queue.entries.len().min(max_concurrency);
                (0..take)
                    .filter_map(|_| queue.entries.pop_front().map(|q| q.job))
                    .collect()
            };
            (formed_at, selected)
        };

        if trace {
            metal::log_debug!(
                metal::log::LogDomain::Scheduler,
                "group of {} formed in {:.1} ms",
                group.len(),
                formed_at.elapsed().as_secs_f64() * 1000.0
            );
        }

        // The cancelled requests are answered here too in case a cancellation
        // raced after unlocking the queue.
        let mut live: Vec<Job> = Vec::with_capacity(group.len());
        for job in group {
            if job.is_cancelled() {
                let events = Arc::clone(&job.events);
                job.finish(crate::stream::Outcome::new(
                    FinishReason::Cancelled,
                    0,
                    0,
                    None,
                ));
                forget(outstanding, &events);
                continue;
            }
            live.push(job);
        }
        if live.is_empty() {
            continue;
        }

        let mut continuous = ContinuousIntake::new(intake.as_ref(), outstanding, closed);
        resident.run_continuous(live, &mut continuous);
    }
}

/// Fails every request the execution thread can no longer answer.
///
/// Built before `serve` takes its first job, so it runs both when the channel
/// disconnects and when a resident unwinds out of `run`. A thread that stops
/// for either reason owns requests that nothing else will ever complete: the
/// one in flight, and any still sitting in the channel behind it. Their
/// readers would otherwise wait forever for an outcome nobody can produce.
///
/// The request in flight is not cancelled. It has to arrive as a failure, and
/// a cancelled request is one a caller reads as "stopped on purpose".
struct StoppedGuard<'a> {
    outstanding: &'a Outstanding,
    closed: &'a AtomicBool,
}

impl Drop for StoppedGuard<'_> {
    fn drop(&mut self) {
        // Raised before the drain, so a submission that lands on the registry
        // after the drain can see it and take itself back off. See `submit`.
        self.closed.store(true, Ordering::Release);
        let pending = std::mem::take(
            &mut *self
                .outstanding
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        for events in pending {
            events.send_terminal(StreamEvent::Failed(GenerationError::Device(
                "the engine execution thread stopped".to_string(),
            )));
        }
    }
}

/// Remove this request's queue from the shutdown registry.
fn forget(outstanding: &Outstanding, events: &Arc<EventQueue>) {
    let mut pending = outstanding
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(index) = pending.iter().position(|queue| Arc::ptr_eq(queue, events)) {
        pending.remove(index);
    }
}
