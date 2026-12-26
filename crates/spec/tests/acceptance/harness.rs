//! What every acceptance test needs before it can touch a device.
//!
//! # Paths come from the caller, never from this file
//!
//! There is no model directory baked in anywhere in this harness. A machine's
//! checkout path is not a fact about the build, and hard-coding one would make
//! the tests pass on the author's machine and fail confusingly everywhere else.
//! The caller supplies the target and drafter directories through the
//! environment, and this module refuses rather than guessing.
//!
//! # A missing path is a failure, not a skip
//!
//! `require_paths` **panics** when the environment does not name both
//! directories. It does not return early and it does not report a pass. A test
//! that silently returns `Ok` when it could not run is a test that will be
//! counted as evidence it never produced, which is the specific failure mode
//! this harness exists to make impossible.
//!
//! # Residents: one per test, plus the one the process shares
//!
//! A real target is tens of gigabytes and a real drafter is gigabytes more, so
//! a test holds exactly one resident and gives it back before it ends.
//! [`Resident::open`] takes ownership of the engine and [`Resident::shutdown`]
//! gives the memory back; the isolation-sensitive contracts open, run and
//! drop. The exception is [`shared_enabled`]: one enabled resident the whole
//! process opens once and reuses, for the contracts whose assertions read
//! their own runs' records and so cannot see a previous contract's request.
//! The run commands pin `--test-threads=1`, so neither arrangement can be
//! raced from the test runner.
//!
//! # The two modes share everything but the switch
//!
//! [`Mode::Disabled`] and [`Mode::Enabled`] name the same target directory, the
//! same drafter directory, the same prompt and the same sampling settings. Only
//! the speculative configuration differs, which is the whole point of the
//! temperature-zero equality check: two runs that differ in anything but the
//! switch cannot be compared.

use std::path::PathBuf;
use std::sync::OnceLock;

use engine::{
    Enablement, Engine, EngineConfig, GenerationRequest, LookupWindow, Outcome, PrefixCacheConfig,
    SamplingOverrides, SpeculativeConfig,
};

/// The environment variable naming the converted target directory.
pub const TARGET_VAR: &str = "GENIE_ACCEPTANCE_TARGET";
/// The environment variable naming the drafter directory.
pub const DRAFTER_VAR: &str = "GENIE_ACCEPTANCE_DRAFTER";

/// Which path the two modes take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Speculation off: the ordinary single-row decode.
    Disabled,
    /// Speculation on, with the same target, drafter, prompt and settings.
    Enabled,
    /// The enablement policy decides, rather than the caller.
    ///
    /// A third mode because "the policy said no" is its own outcome. Folding it
    /// into [`Mode::Disabled`] would make a run that never loaded the drafter
    /// indistinguishable from one that was never asked, and those two are what
    /// the automatic-policy contract is about.
    Automatic,
}

impl Mode {
    /// The enablement this mode configures, or `None` for the off path.
    ///
    /// `None` means no speculative configuration at all rather than one with
    /// speculation disabled: that is what makes the off path load no drafter,
    /// allocate no drafter memory and dispatch no drafter kernel.
    fn enablement(self) -> Option<Enablement> {
        match self {
            Self::Disabled => None,
            Self::Enabled => Some(Enablement::Forced),
            Self::Automatic => Some(Enablement::Automatic),
        }
    }

    /// The name used in a report and in a failure message.
    pub fn name(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Enabled => "enabled",
            Self::Automatic => "automatic",
        }
    }
}

/// The directories a run needs, as the caller supplied them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Paths {
    /// The converted affine 4-bit target.
    pub target: PathBuf,
    /// The drafter checkpoint.
    pub drafter: PathBuf,
}

impl Paths {
    /// Read both directories from the environment, or fail.
    ///
    /// # Panics
    ///
    /// Panics naming the variable that is unset. This is deliberate: a harness
    /// that skips when it cannot run produces a green run that proves nothing,
    /// and the panic is the only outcome that cannot be mistaken for evidence.
    pub fn from_env() -> Self {
        let target = std::env::var(TARGET_VAR).unwrap_or_else(|_| {
            panic!(
                "{TARGET_VAR} is not set. Acceptance needs a converted target \
                 directory, and this harness will not guess one: export \
                 {TARGET_VAR}=/path/to/target before running."
            )
        });
        let drafter = std::env::var(DRAFTER_VAR).unwrap_or_else(|_| {
            panic!(
                "{DRAFTER_VAR} is not set. Acceptance needs a drafter directory, \
                 and this harness will not guess one: export {DRAFTER_VAR} \
                 =/path/to/drafter before running."
            )
        });
        let paths = Self {
            target: PathBuf::from(target),
            drafter: PathBuf::from(drafter),
        };
        paths.require_present();
        paths
    }

    /// Fail unless both directories exist.
    ///
    /// # Panics
    ///
    /// Panics naming the path that is missing. A typo in an exported variable
    /// otherwise shows up much later as an open failure with no connection to
    /// the environment.
    pub fn require_present(&self) {
        for path in [&self.target, &self.drafter] {
            assert!(
                path.is_dir(),
                "acceptance path {} does not exist or is not a directory",
                path.display()
            );
        }
    }
}

/// One opened engine, closed when it is dropped.
#[derive(Debug)]
pub struct Resident {
    engine: Engine,
    mode: Mode,
}

impl Resident {
    /// Open the resident for one mode, or say why it could not open.
    ///
    /// The fallible form exists because a contract that *expects* a refusal —
    /// a budget too small to hold the drafter — cannot be checked through a
    /// helper that panics. An expected panic and a genuine open failure look
    /// identical at the call site, so an assertion written against `open`
    /// would pass for the wrong reason.
    ///
    /// # Errors
    ///
    /// Returns the engine's own message. It is returned rather than logged so a
    /// test can print it: a refusal that cannot say what it refused on is not
    /// evidence that the budget was the reason.
    pub fn try_open(
        mode: Mode,
        paths: &Paths,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, String> {
        Self::try_open_with(
            mode,
            paths,
            &Options {
                memory_budget_bytes,
                ..Options::plain()
            },
        )
    }

    /// Open the resident with explicit options.
    ///
    /// # Errors
    ///
    /// Returns the engine's own message.
    pub fn try_open_with(mode: Mode, paths: &Paths, options: &Options) -> Result<Self, String> {
        // Every field is stated rather than defaulted, because the engine has no
        // `Default` on purpose: a run that quietly inherited a context length
        // could not say which context it covered.
        let mut config = EngineConfig {
            context: options.context_tokens,
            // One queued request: the harness drives one run at a time, and a
            // deeper queue would only let a second request wait behind the first.
            queue_capacity: 1,
            max_concurrency: engine::GROUP_LIMIT,
            ignore_model_generation_config: false,
            overrides: SamplingOverrides::default(),
            prefix_cache: options.prefix_cache.clone(),
            speculative: None,
            disable_ane_accelerate: false,
            kv_format: engine::KvFormat::Bf16,
            activation_format: Default::default(),
            kv_pool_bytes: None,
            gpu_keepalive: false,
            max_images: engine::DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        };
        if let Some(enablement) = mode.enablement() {
            let mut speculative = SpeculativeConfig::new(paths.drafter.clone());
            speculative.enablement = enablement;
            speculative.memory_budget_bytes = options.memory_budget_bytes;
            if let Some(lookup) = options.lookup {
                speculative.lookup = lookup;
            }
            config.speculative = Some(speculative);
        }
        let engine = Engine::open(&paths.target, config).map_err(|error| {
            format!(
                "the {} resident at {} did not open: {error}",
                mode.name(),
                paths.target.display()
            )
        })?;
        Ok(Self { engine, mode })
    }

    /// Open the resident for one mode.
    ///
    /// # Panics
    ///
    /// Panics when the engine will not open. An open failure is the run's
    /// failure and is reported as one; there is no degraded mode here, because a
    /// harness that fell back to something else would be measuring that instead.
    /// Use [`Resident::try_open`] when a refusal is the expected outcome.
    pub fn open(mode: Mode, paths: &Paths, memory_budget_bytes: Option<usize>) -> Self {
        Self::try_open(mode, paths, memory_budget_bytes).unwrap_or_else(|reason| panic!("{reason}"))
    }

    /// Run one request and return its outcome.
    ///
    /// Through the engine's own `submit` and `Stream` rather than a private
    /// blocking call, so what acceptance measures is the path a real caller
    /// takes — the same admission, the same execution thread and the same
    /// bounded output queue.
    ///
    /// The stream is drained to its terminal event. A failure terminal is a
    /// panic: this harness reports a run it could not complete as a failure, and
    /// never as a pass.
    pub fn run(&self, prompt: &str, max_tokens: u32, temperature: f32) -> Run {
        // Built from the engine's own constructor rather than a struct literal:
        // the request type has no `Default`, and a literal here would have to
        // restate every field the engine may later add.
        let mut request = GenerationRequest::from_user(prompt.to_string());
        request.max_tokens = Some(max_tokens);
        request.sampling.temperature = Some(temperature);
        request.seed = Some(SEED);
        let stream = self
            .engine
            .submit(request)
            .unwrap_or_else(|error| panic!("the {} run was refused: {error}", self.mode.name()));
        while let Some(event) = stream.next_event() {
            if let Some(error) = event.failure() {
                panic!("the {} run failed: {error}", self.mode.name());
            }
            if let Some(outcome) = event.outcome() {
                return Run {
                    mode_name: self.mode.name(),
                    outcome: outcome.clone(),
                };
            }
        }
        panic!(
            "the {} stream ended without an outcome, which is not a run",
            self.mode.name()
        );
    }

    /// Close the resident and give its memory back.
    ///
    /// Explicit rather than left to `Drop`, because the next test opens a second
    /// one and a drafter that has not been released would make the second open
    /// fail for the wrong reason.
    pub fn shutdown(self) {
        self.engine.shutdown();
    }
}

/// The warm-up prompt the shared resident starts on.
///
/// Short on purpose: the warm-up exists to pay the cold device work — the
/// shader-library compile and the caches' first growth — once per process
/// rather than inside the first contract's run, not to generate text.
const SHARED_WARMUP_PROMPT: &str = "Two sentences about the sea.";

/// How many tokens each shared-resident warm-up may produce.
const SHARED_WARMUP_BUDGET: u32 = 16;

/// The enabled resident the whole test process shares.
///
/// Opened once, on the first contract that asks for it, and kept for the
/// process's life: the battery is one process and the device's memory goes
/// back when the process exits, so a resident that is never shut down holds
/// nothing a per-test one would not have held anyway.
///
/// Two short generations run before the resident is handed out. They carry the
/// cold device work the first run of a fresh open always pays, so no
/// contract's measured run carries it. They run when the resident is
/// **obtained**, and every caller obtains the resident before it arms its
/// trace, so the warm-ups never land in an armed window — an unarmed round
/// records nothing, which is what keeps every trace exactly this test's.
///
/// Who shares it: a contract whose assertions read its **own runs** — the
/// traces, the injected verifications, the policy streams, the override
/// echoes. Every record comes from a window that opened after the previous
/// contract's request ended, so residual state cannot reach an assertion.
/// Who keeps its own open: the contracts whose semantic **is** clean-state
/// behaviour — the boundary, both prefix-cache contracts, the fixed-seed
/// reproducibility, the restores-and-replays rollback, the budget refusal,
/// the lookup's fresh second resident, the cross-mode id comparisons — and
/// everything that opens with other options or another mode. Sharing changes
/// setup only; no assertion reads it.
pub fn shared_enabled(paths: &Paths) -> &Resident {
    static SHARED: OnceLock<Resident> = OnceLock::new();
    SHARED.get_or_init(|| {
        let resident = Resident::open(Mode::Enabled, paths, None);
        let _ = resident.run(SHARED_WARMUP_PROMPT, SHARED_WARMUP_BUDGET, 0.0);
        let _ = resident.run(SHARED_WARMUP_PROMPT, SHARED_WARMUP_BUDGET, 0.0);
        resident
    })
}

/// What a resident is opened with, beyond the two directories.
///
/// Separate from [`Mode`] because the things it holds are independent of which
/// mode is being compared: the context sweep changes it with the mode held
/// fixed, and the prefix-cache contract changes it with speculation off.
#[derive(Debug, Clone)]
pub struct Options {
    /// How many tokens the key-value and gated-delta caches hold.
    pub context_tokens: usize,
    /// The drafter's memory budget, or `None` for no bound.
    pub memory_budget_bytes: Option<usize>,
    /// The prompt-lookup window, or `None` for the model's own default.
    pub lookup: Option<LookupWindow>,
    /// The hot prefix cache's settings, or `None` to run without one.
    pub prefix_cache: Option<PrefixCacheConfig>,
}

impl Options {
    /// The 8k context, no budget, no lookup override and no prefix cache.
    pub fn plain() -> Self {
        Self {
            context_tokens: CONTEXT_TOKENS,
            memory_budget_bytes: None,
            lookup: None,
            prefix_cache: None,
        }
    }

    /// The same options at a different context length.
    pub fn at_context(mut self, context_tokens: usize) -> Self {
        self.context_tokens = context_tokens;
        self
    }

    /// The same options with a prompt-lookup window.
    pub fn with_lookup(mut self, window: usize, max_tokens: usize) -> Self {
        self.lookup = Some(LookupWindow { window, max_tokens });
        self
    }

    /// The same options with a hot prefix cache.
    pub fn with_prefix_cache(mut self, prefix: PrefixCacheConfig) -> Self {
        self.prefix_cache = Some(prefix);
        self
    }
}

/// The second prompt, for the causality check.
///
/// A different question rather than a typo in the first: a prompt that differs
/// only in whitespace can tokenize to the same ids, which would make the check
/// pass for the wrong reason.
pub const PROMPT_ALT: &str = "Write two sentences about the water cycle.";

/// Build a prompt that repeats `document` `copies` times and closes with `tail`.
///
/// # Why the shape is repeated and the tail is inside the document
///
/// The steady-state proposals come from the drafter carrying a walk forward;
/// the **first** round of a request has no walk yet, so it is the one round that
/// asks the prompt lookup. The lookup is asked about the last few tokens of the
/// context, and it hits when that suffix occurs earlier with real text after
/// it. A prompt whose tail occurs nowhere else misses, and a miss is the
/// bootstrap round: the drafter drafts from the anchor alone, and the record
/// closes degraded. Three of the contracts here need a first round that is a
/// real block rather than a bootstrap, and this is the shape that gives them
/// one.
///
/// So the **tail is also part of the document**: the prompt ends in `tail`, the
/// same text that ends every copy, and the tokens that followed an earlier
/// copy's tail are the start of a copy — real text, already in the context.
///
/// A constructor rather than one shared constant. The sweep grows towards a
/// token target, the penalty contract needs a short answer at the end, and the
/// lookup contract needs only enough copies to fill its window. A constant all
/// three read would move all of them when any one of them moved, and each of
/// those three would then fail for a reason that has nothing to do with itself.
/// Each caller supplies its own document, its own count and its own tail; only
/// the construction is shared.
pub fn repeating_prompt(document: &str, copies: usize, tail: &str) -> String {
    let mut prompt = String::new();
    for _ in 0..copies {
        prompt.push_str(document);
        prompt.push_str("\n\n");
    }
    prompt.push_str(tail);
    prompt
}

/// The tokenizer file a converted target carries.
const TOKENIZER_FILE: &str = "tokenizer.json";

/// The chat template file a converted target carries.
const TEMPLATE_FILE: &str = "chat_template.jinja";

/// Renders a request exactly as [`Resident::run`] sends it, and tokenizes the
/// result with the tokenizer on disk.
///
/// The sweep needs a length it can state *before* the run, and it needs to state
/// it about the text the model will actually read — which is the **rendered**
/// prompt, not the raw one. Reading that count back through the engine would
/// compare the engine's own `input_tokens` with itself, so it is produced here
/// instead: the same `chat_template.jinja` the resident loaded, the same public
/// [`qwen3_5::Template`] renderer, the same turns and options `Resident::run`
/// sends, and the same `tokenizer.json`.
///
/// The request fields are copied from `Resident::run` deliberately and the copy
/// is the whole contract: one user turn, no tools, and the generation prompt
/// opened. If `Resident::run` ever grows a field the template reads, this helper
/// has to be updated in the same commit, because that is the only thing that
/// keeps the two counts independent rather than merely similar.
pub struct RenderedRequest {
    template: qwen3_5::Template,
    tokenizer: OfflineTokenizer,
}

impl RenderedRequest {
    /// Read the target directory's template and tokenizer.
    ///
    /// # Panics
    ///
    /// Panics naming the file when either is missing or unusable. A sweep that
    /// counted with a template the model does not use would state a length
    /// nothing is measured against.
    pub fn from_target(target: &std::path::Path) -> Self {
        let path = target.join(TEMPLATE_FILE);
        let document = std::fs::read_to_string(&path).unwrap_or_else(|error| {
            panic!(
                "the target's chat template at {} could not be read: {error}",
                path.display()
            )
        });
        let template = qwen3_5::Template::read(&document).unwrap_or_else(|error| {
            panic!(
                "the target's chat template at {} is not usable: {error}",
                path.display()
            )
        });
        Self {
            template,
            tokenizer: OfflineTokenizer::from_target(target),
        }
    }

    /// The text the engine renders for `prompt`, byte for byte.
    ///
    /// # Panics
    ///
    /// Panics when the template will not render the request.
    pub fn render(&self, prompt: &str) -> String {
        let turns = [qwen3_5::Turn::text(qwen3_5::Role::User, prompt)];
        let options = qwen3_5::RenderOptions {
            add_generation_prompt: true,
            ..Default::default()
        };
        self.template
            .render(&turns, &options)
            .unwrap_or_else(|error| panic!("the request could not be rendered: {error}"))
    }

    /// How many tokens the engine's rendered prompt encodes to.
    ///
    /// # Panics
    ///
    /// Panics when the rendered text cannot be tokenized.
    pub fn count(&self, prompt: &str) -> usize {
        self.tokenizer.count(&self.render(prompt))
    }
}

/// How many tokens `text` encodes to, read from the tokenizer on disk.
///
/// **Independent of the engine on purpose.** The sweep needs a tokenized length
/// it can state, and reading it back through the engine would compare the
/// engine's own `prompt_tokens` with itself. This reads the same
/// `tokenizer.json` the engine loaded and encodes the same text, so the two
/// counts are two reads of the same rule rather than one field compared with
/// its own copy.
pub struct OfflineTokenizer {
    inner: qwen3_5::tokenizer::Tokenizer,
}

impl OfflineTokenizer {
    /// Read the target directory's tokenizer.
    ///
    /// # Panics
    ///
    /// Panics naming the path when it is missing or unreadable. A sweep that
    /// silently measured with a different tokenizer than the model runs on would
    /// report a length nobody asked for.
    pub fn from_target(target: &std::path::Path) -> Self {
        let path = target.join(TOKENIZER_FILE);
        let document = std::fs::read_to_string(&path).unwrap_or_else(|error| {
            panic!(
                "the target's tokenizer at {} could not be read: {error}",
                path.display()
            )
        });
        let inner = qwen3_5::tokenizer::Tokenizer::from_json(&document).unwrap_or_else(|error| {
            panic!(
                "the target's tokenizer at {} is not usable: {error}",
                path.display()
            )
        });
        Self { inner }
    }

    /// How many tokens `text` encodes to.
    ///
    /// # Panics
    ///
    /// Panics when the text cannot be encoded.
    pub fn count(&self, text: &str) -> usize {
        self.inner
            .encode(text)
            .unwrap_or_else(|error| panic!("the sweep's input could not be tokenized: {error}"))
            .len()
    }
}

/// The context lengths the sweep covers, in tokens.
///
/// These are input lengths. The output budget is separate and is stated per run,
/// because folding a generated count into a context figure is the mistake the
/// sweep exists to avoid.
pub const CONTEXTS: [usize; 3] = [8_192, 32_768, 131_072];

/// The fixed seed every acceptance run uses.
pub const SEED: u64 = 20_260_101;

/// The context every acceptance resident is opened with.
///
/// The 8k end of the 8k/32k/128k sweep. Stated rather than defaulted because
/// the engine has no default context on purpose, and a run that did not name
/// one could not report which context it covered. A sweep varies this; the
/// entry points below all use it, so moving the sweep here moves all of them.
pub const CONTEXT_TOKENS: usize = 8_192;

/// One request's result.
#[derive(Debug, Clone)]
pub struct Run {
    /// Which mode's resident produced it, by name.
    mode_name: &'static str,
    /// The engine's own outcome.
    pub outcome: Outcome,
}

impl Run {
    /// The mode's name, for a failure message.
    ///
    /// The mode itself is not carried on `Run`: a run that reported its own mode
    /// would let a caller mix up which of two runs a number came from, and the
    /// harness always knows which resident produced it.
    pub fn mode_name(&self) -> &'static str {
        self.mode_name
    }

    /// The tokenized input length: the quantity 8k, 32k and 128k name.
    ///
    /// Read from the engine's own count of the rendered prompt, never from the
    /// generated ids. The generated sequence's length is a different number: it
    /// is bounded by the output budget, so a report that filled this from it
    /// would describe how much the model produced, not the context it ran in.
    pub fn input_tokens(&self) -> usize {
        self.outcome.prompt_tokens
    }

    /// The generated token ids.
    ///
    /// The ids are taken from the engine's outcome when it carries them and are
    /// otherwise unavailable, which the caller must treat as a failed contract
    /// rather than an empty sequence.
    pub fn token_ids(&self) -> Option<Vec<u32>> {
        self.outcome.token_ids.clone()
    }
}

/// Report what a run needs recorded for the acceptance write-up.
///
/// Every field is something the acceptance has to state and none can be derived
/// from the code, so the type exists to make an omission a compile error at the
/// call site rather than a missing paragraph in a report.
#[derive(Debug, Clone, Default)]
pub struct RunReport {
    /// Which mode produced it.
    pub mode: &'static str,
    /// The tokenized input length, which is what 8k, 32k and 128k name.
    pub input_tokens: usize,
    /// The output budget asked for, kept apart from the input length.
    pub output_budget: usize,
    /// How many tokens the run actually produced.
    ///
    /// A separate number from the budget: a run that stops early is a fact about
    /// the run, and a report that only carried the budget would hide it.
    pub generated_tokens: usize,
    /// The seed.
    pub seed: u64,
    /// How many warm-up rounds preceded the measured one.
    pub warmup_rounds: u32,
    /// The commit the run was made at.
    pub head: String,
    /// The command that produced it.
    pub command: String,
    /// The machine.
    pub machine: String,
    /// The operating system.
    pub os: String,
    /// End-to-end seconds, drafting, verification and rollback included.
    pub end_to_end_seconds: Option<f64>,
    /// Mean accepted length per block, from the acceptance trace.
    pub mean_accepted_per_block: Option<f64>,
    /// How many rounds fell back to the ordinary decode.
    pub degraded_rounds: usize,
    /// How many blocks the confidence gate shortened.
    pub gate_truncations: usize,
    /// The longest proposal list the gate kept.
    pub longest_kept: usize,
    /// The drafter's ledger figure for what its own allocations should cost.
    pub ledger_bytes: Option<u64>,
    /// The ledger's total, including the two allocations that sit in the
    /// target's memory rather than the drafter's.
    ///
    /// A separate field from [`Self::ledger_bytes`] because a drafter-only figure
    /// reads as the whole cost and is not: the gated-delta snapshot and the
    /// capture buffer are on the target's side.
    pub ledger_resident_bytes: Option<u64>,
    /// What the device actually allocated.
    pub device_allocated_bytes: Option<u64>,
    /// The process's peak resident set.
    pub process_peak_bytes: Option<u64>,
    /// Why a figure could not be filled, one line each.
    ///
    /// An empty figure with no reason is indistinguishable from a forgotten one,
    /// and the contract asks for a stated gap rather than a blank.
    pub gaps: Vec<String>,
}

impl RunReport {
    /// Record why a figure is empty.
    pub fn note(&mut self, reason: &str) {
        self.gaps.push(reason.to_string());
    }
}

impl RunReport {
    /// A report with the fields that do not depend on a run already filled in.
    ///
    /// `mode` is `&'static str` rather than `String` because the only callers
    /// are [`Mode::name`] and a literal: the field names a small closed set, and
    /// owning a copy of it would let a caller invent a fourth mode.
    pub fn new(mode: &'static str, seed: u64, head: &str, command: &str) -> Self {
        Self {
            mode,
            seed,
            head: head.to_string(),
            command: command.to_string(),
            machine: host_machine(),
            os: host_os(),
            ..Self::default()
        }
    }

    /// Print the report as one block per field.
    pub fn render(&self) -> String {
        format!(
            "mode={mode}\n\
             input_tokens={input}\n\
             output_budget={budget}\n\
             generated_tokens={generated}\n\
             seed={seed}\n\
             warmup_rounds={warmup}\n\
             head={head}\n\
             command={command}\n\
             machine={machine}\n\
             os={os}\n\
             end_to_end_seconds={e2e}\n\
             mean_accepted_per_block={accepted}\n\
             degraded_rounds={degraded}\n\
             gate_truncations={gates}\n\
             longest_kept={kept}\n\
             ledger_bytes={ledger}\n\
             ledger_resident_bytes={resident}\n\
             device_allocated_bytes={device} (current sample, not a peak)\n\
             process_peak_bytes={peak}\n\
             gaps={gaps}",
            mode = self.mode,
            input = self.input_tokens,
            budget = self.output_budget,
            generated = self.generated_tokens,
            seed = self.seed,
            warmup = self.warmup_rounds,
            head = self.head,
            command = self.command,
            machine = self.machine,
            os = self.os,
            e2e = optional(self.end_to_end_seconds),
            accepted = optional(self.mean_accepted_per_block),
            degraded = self.degraded_rounds,
            gates = self.gate_truncations,
            kept = self.longest_kept,
            ledger = optional_u64(self.ledger_bytes),
            resident = optional_u64(self.ledger_resident_bytes),
            device = optional_u64(self.device_allocated_bytes),
            peak = optional_u64(self.process_peak_bytes),
            gaps = if self.gaps.is_empty() {
                "none".to_string()
            } else {
                self.gaps.join("; ")
            },
        )
    }
}

fn optional(value: Option<f64>) -> String {
    value.map_or_else(|| "unmeasured".to_string(), |value| format!("{value:.6}"))
}

fn optional_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "unmeasured".to_string(), |value| value.to_string())
}

/// The machine, from the kernel.
///
/// Read at run time rather than written into the source: a report has to name
/// the hardware it actually ran on, and a checkout that names the author's chip
/// would report it on every machine.
///
/// `uname` gives the architecture but not the chip, so the brand string is
/// preferred and the architecture is the fallback.
pub fn host_machine() -> String {
    sysctl("machdep.cpu.brand_string")
        .unwrap_or_else(|| format!("{} {}", std::env::consts::ARCH, std::env::consts::OS))
}

/// The operating system and its version.
///
/// The version comes from the same source the rest of the system reports, so a
/// report does not have to be interpreted. An unknown version is printed as one
/// rather than filled in with a guess.
pub fn host_os() -> String {
    let version = sysctl("kern.osproductversion").unwrap_or_else(|| "unknown version".to_string());
    format!("{} {version}", std::env::consts::OS)
}

/// One `sysctl` key, or `None` when the key is absent or unreadable.
///
/// # Errors
///
/// Returns `None` rather than a message: a provenance field that cannot be read
/// reports itself as unavailable, and the caller decides whether that matters.
fn sysctl(key: &str) -> Option<String> {
    let output = std::process::Command::new("sysctl")
        .args(["-n", key])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (!value.is_empty()).then_some(value)
}

/// The commit the working tree is at, for a report's provenance.
pub fn head() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unavailable".to_string())
}
