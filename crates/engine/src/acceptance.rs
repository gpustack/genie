//! Acceptance-only observation and injection.
//!
//! # Why this is a feature and not a module
//!
//! Every item here is a **control or an output that exists only for acceptance**:
//! a trace of what each block did, a way to force a rejection at a chosen
//! position, a way to cancel at a chosen row, and reads of state the production
//! path never looks at.
//!
//! None of that is allowed in the default build. The contract this module is
//! written to is that a default compile has **no new control, no new allocation,
//! no new output field and no protocol change** — so everything here is behind
//! `#[cfg(feature = "acceptance")]`, and the call sites in the decode loop are
//! `#[cfg(feature = "acceptance")]` too. With the feature off, this file does not
//! exist and the call sites are not compiled. There is nothing to pay for and
//! nothing to switch off.
//!
//! # Why the injection is a counter rather than a hook
//!
//! Acceptance needs to reject at a *chosen* proposal position, deterministically,
//! and to cancel at a chosen row. Both are answered by "when the counter reaches
//! this value", which needs no closure, no callback registration and no lifetime
//! crossing the decode loop's borrow of the resident. A closure would have to live
//! as long as the request and would put a dynamic dispatch on the row loop; a
//! counter is a compare against a field.
//!
//! # What this deliberately does not do
//!
//! It does not reimplement any part of decoding. A forced rejection flips the
//! outcome the loop's own comparison would have produced; it does not decide the
//! block's contents, rewrite the verifier, or stand in for the acceptance rule.
//! The same is true of the trace: it records what the loop decided, it does not
//! decide anything.
//!
//! # Single-runner
//!
//! The state is process-global because the decode loop runs on one execution
//! thread and the acceptance tests drive one `Engine` at a time. It is **not**
//! `Sync`-safe for concurrent tests: the harness requires
//! `--test-threads=1`, and [`Arm::take`] refuses a second arm rather than letting
//! two runs share the counters.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use sampling::verify_match::{RowDraw, Terminator, Verification};

/// What one block did, as the loop itself recorded it.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockRecord {
    /// The block's first row: the anchor the request already holds.
    pub anchor: u32,
    /// How many proposals the drafter offered for this block.
    pub offered: usize,
    /// How many the target accepted.
    pub accepted: usize,
    /// How many tokens the round emitted: the accepted proposals plus the bonus.
    pub emitted: usize,
    /// The ids the round emitted, in order.
    ///
    /// The real ones, recorded so a test can check the penalty history and the
    /// replay input row by row rather than by count. Acceptance-only: with the
    /// feature off this field does not exist, so the default path copies nothing
    /// per block.
    #[cfg(feature = "acceptance")]
    pub emitted_ids: Vec<u32>,
    /// How many tokens the request had already produced when this round started.
    ///
    /// **The position that makes attribution exact.** [`emitted_ids`] says what
    /// a block emitted; it does not say *where* in the response those tokens
    /// were, and a response interleaves blocks with named ordinary rounds. Without
    /// an offset, "the blocks' tokens are the response's tokens" can only be
    /// checked as a subsequence, and a subsequence passes for a trace that got
    /// the order wrong.
    ///
    /// One `usize`, ungated: a `BlockRecord` is only ever built while a run is
    /// armed, so an un-armed build allocates none of these and pays nothing for
    /// the field being there.
    pub generated_start: usize,
    /// Whether the round fell back to the ordinary single-row decode.
    pub degraded: bool,
    /// Whether the confidence gate shortened the drafter's proposal list.
    pub gate_truncated: bool,
    /// How many proposals the gate kept before it stopped.
    pub gate_kept: usize,
    /// Whether the round was cut short by a cancel.
    pub cancelled: bool,
    /// The round's wall-clock time, drafting and verification included.
    pub elapsed_seconds: f64,
    /// Every row the verifier walked, with its proposal and its draw.
    ///
    /// Empty for a degraded round, which has no block to walk.
    pub rows: Vec<RowRecord>,
    /// How many rows this block's forward covered.
    pub block_rows: usize,
    /// This block's logits, row-major, when acceptance read them back.
    pub block_logits: Vec<f32>,
    /// This block's input tokens, in order, as they were given to the forward.
    ///
    /// The alignment key for the row comparison: two blocks are comparable only
    /// when they were fed the same sequence, and the sequence is recorded rather
    /// than assumed from the count.
    pub input_tokens: Vec<u32>,
    /// The row a stop token ended the walk at, when one did.
    pub stop_at: Option<usize>,
    /// The penalty window as it stood before this block's draws.
    ///
    /// The window rather than the counts, because the window is what makes the
    /// expected count computable: with a window of `n`, the count of a token
    /// after the block is how many times it appears in the last `n` entries of
    /// this window followed by the block's emitted tokens. Recording the
    /// vocabulary-wide counts per block would be exact and enormous.
    pub history_before: Vec<u32>,
    /// The penalty window after the block's tokens were counted.
    pub history_after: Vec<u32>,
    /// The configured window length, so a test can compute the expected tail.
    pub history_window: usize,
    /// The tokens the rollback replays: the anchor plus the accepted proposals.
    ///
    /// Recorded because a row count is not the claim. A replay that fed the
    /// rejected proposal's token instead of the accepted one has the same length
    /// and a different sequence.
    pub replay_input: Vec<u32>,
}

impl BlockRecord {
    fn new(anchor: u32, generated_start: usize) -> Self {
        Self {
            anchor,
            offered: 0,
            accepted: 0,
            emitted: 0,
            emitted_ids: Vec::new(),
            generated_start,
            degraded: false,
            gate_truncated: false,
            gate_kept: 0,
            cancelled: false,
            elapsed_seconds: 0.0,
            rows: Vec::new(),
            block_rows: 0,
            block_logits: Vec::new(),
            input_tokens: Vec::new(),
            stop_at: None,
            history_before: Vec::new(),
            history_after: Vec::new(),
            history_window: 0,
            replay_input: Vec::new(),
        }
    }
}

/// One proposal position, as the verifier saw it.
///
/// The proposal and the draw are recorded separately because the whole rule is
/// about the relationship between them: a row emits its proposal when the draw
/// agreed with it and its draw when it did not, so a record that kept only one
/// of the two could not be checked against the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowRecord {
    /// The position in the block.
    pub position: usize,
    /// What the drafter or the lookup proposed, or `None` past the proposals.
    pub proposed: Option<u32>,
    /// What the target actually drew at this row, or `None` when no draw ran.
    ///
    /// `None` after a stop: the walk stops there, so no later row has a draw.
    pub drawn: Option<u32>,
    /// Whether the verifier compared this row's draw against its proposal.
    ///
    /// The bonus row is `false`: it was drawn and emitted, but never compared.
    pub compared: bool,
}

/// The target's recurrent state, read whole and compared byte for byte.
///
/// Both blobs, not a hash of them. The contract is byte equality against the
/// snapshot taken before the block, and a digest would only prove equality of a
/// digest — which is a weaker claim that happens to be enough in practice and
/// tells you nothing about which byte moved when it fails.
///
/// The bytes are compared at the moment and then dropped: what survives is
/// [`MomentCheck`], which is small. The state is read, not copied — the weights
/// stay where they are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateBytes {
    /// Every gated-delta layer's convolution state.
    pub convolution: Vec<u8>,
    /// Every gated-delta layer's recurrent state.
    pub recurrent: Vec<u8>,
}

impl StateBytes {
    /// Whether the two states are equal in every byte.
    ///
    /// Reports **which** blob differs, because a convolution/recurrent split is
    /// the difference between a rewind that missed a layer and one that
    /// restored a stale value inside a layer.
    pub fn equals(&self, other: &Self) -> Result<(), String> {
        if self.convolution != other.convolution {
            return Err(format!(
                "the convolution state differs in {} of {} bytes",
                differing(&self.convolution, &other.convolution),
                self.convolution.len().max(other.convolution.len())
            ));
        }
        if self.recurrent != other.recurrent {
            return Err(format!(
                "the recurrent state differs in {} of {} bytes",
                differing(&self.recurrent, &other.recurrent),
                self.recurrent.len().max(other.recurrent.len())
            ));
        }
        Ok(())
    }
}

/// How many byte positions differ between two slices, reporting the first offset
/// that does so a failure names a location rather than only a count.
fn differing(left: &[u8], right: &[u8]) -> usize {
    let shared = left.len().min(right.len());
    let count = left[..shared]
        .iter()
        .zip(&right[..shared])
        .filter(|(a, b)| a != b)
        .count();
    count + left.len().saturating_sub(shared) + right.len().saturating_sub(shared)
}

/// What one state comparison found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MomentCheck {
    /// Which moment this was.
    pub moment: &'static str,
    /// The model's position when the state was read.
    pub position: usize,
    /// How many rows the replay ran, when this is the replay moment.
    pub replay_rows: Option<usize>,
    /// Whether the bytes matched.
    pub equal: bool,
    /// Why they did not, when they did not.
    pub reason: Option<String>,
}

impl MomentCheck {
    fn equal(moment: &'static str, position: usize, replay_rows: Option<usize>) -> Self {
        Self {
            moment,
            position,
            replay_rows,
            equal: true,
            reason: None,
        }
    }

    fn failed(
        moment: &'static str,
        position: usize,
        replay_rows: Option<usize>,
        reason: String,
    ) -> Self {
        Self {
            moment,
            position,
            replay_rows,
            equal: false,
            reason: Some(reason),
        }
    }
}

/// Where a round's proposals came from.
///
/// A named state rather than a boolean, because "the block had proposals" and
/// "the lookup supplied them" are different claims: a trace with non-empty blocks
/// cannot tell a drafter walk from a prompt-lookup hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProposalSource {
    /// The drafter's carried block.
    Drafter,
    /// The prompt lookup, with how many tokens it offered.
    ///
    /// Carrying the count rather than a bare label is what stops an empty loop
    /// over lookup sources from passing: a hit that offered nothing is not a
    /// hit, and the number is where that shows.
    Lookup {
        /// How many tokens the lookup returned.
        tokens: usize,
        /// The window the lookup was asked to search.
        window: usize,
    },
}

/// What the prefix cache actually reused for this request.
///
/// The engine already computes all three numbers for its own restore path; this
/// copies them so a test can read them rather than infer reuse from two equal
/// outputs, which a cache that never ran would also produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReuseObservation {
    /// Tokens the cache already held for this prompt's prefix.
    pub matched: usize,
    /// The depth the gated-delta track was restored to.
    pub restored: usize,
    /// Tokens run to close the gap between the two tracks.
    pub replayed: usize,
    /// Whether anything was reused at all.
    pub hit: bool,
    /// Tokens stored by this request.
    pub stored: usize,
}

/// What an attempted speculative round actually produced.
///
/// An attempt is not the same as a verification. A round the policy and the
/// drafter allowed can still fall back — no proposals, a block that would pass
/// the context, no output room — and the fallback cost is part of what the probe
/// cost. Collapsing the two would let a probe that always degraded look cheap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptOutcome {
    /// No speculative round was dispatched: the round was not eligible.
    NotAttempted,
    /// A block ran and verified.
    Verified,
    /// A block was dispatched and did not verify, so the ordinary decode ran.
    Fallback,
    /// The round was cancelled before dispatching anything.
    Cancelled,
}

/// Why a round ran as an ordinary decode and opened no block record.
///
/// **A closed set, on purpose.** A round that dispatches no block is either
/// something the consumer decided before doing any work or something the
/// budget decided for it, and there is no third case: every other decline still
/// ran a block forward, so it still has a record. Because the reasons are an
/// enum rather than a free string, "every response token belongs to a block
/// record or to a **named** ordinary round" is a statement about a closed
/// vocabulary — an unnamed round cannot be recorded at all.
///
/// This is not the same claim as [`BlockRecord::degraded`]. A degraded record is
/// a round that **was dispatched and then produced nothing**: the drafter's
/// forward ran, the target's block ran, and the verifier came back empty. The
/// rounds here did none of that work, so charging them a record would put a row
/// in the trace that offered nothing, emitted one token and degraded — which is
/// exactly the shape a disabled run was once reported to have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    /// Nothing was dispatched: the policy, the drafter or the state layout said
    /// no before any work began.
    NotEligible,
    /// The request's remaining budget cannot carry a proposal.
    ///
    /// The anchor spends one token of the room, so a round left with **one**
    /// token has no room for a proposal and a round left with none has none
    /// either. Both are ordinary decodes, decided from the budget alone, before
    /// the drafter is asked and before any record is opened.
    NoProposalRoom,
}

impl fmt::Display for FallbackReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotEligible => write!(
                formatter,
                "no speculative round was dispatched: the policy, the drafter or the \
                 state layout said no"
            ),
            Self::NoProposalRoom => write!(
                formatter,
                "the request's remaining budget cannot carry a proposal, because the \
                 anchor spends the room a proposal would need"
            ),
        }
    }
}

/// One round's passage through the enablement policy, as the consumer saw it.
///
/// A **stream** of these, not a final snapshot, and that is the whole point.
/// [`spec::Enabler::observe`] increments `rounds` and pushes a sample *before*
/// `decide` notices that the policy has already settled, so once a policy has
/// settled every later round keeps counting. The final `rounds` is therefore the
/// probe's rounds **plus** every ordinary round that followed it.
///
/// Four separate things are recorded because they come apart in practice, and
/// reading any one of them for another is what the previous version did wrong:
///
/// - `attempted` — whether a speculative round was dispatched at all. This is
///   what a sample is attributed to.
/// - `weights_loaded` — whether the drafter's weights were **resident**. The
///   weights deliberately survive requests and are never released, so after a
///   policy settles off every later round still finds them resident. Residency
///   is therefore not evidence that a round speculated, and a round that merely
///   found weights loaded is an ordinary round.
/// - `outcome` — what the attempt produced.
/// - the `observation` — the policy's own numbers after the round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyStep {
    /// The policy's own numbers as of the end of this round.
    pub observation: spec::PolicyObservation,
    /// Whether a speculative round was dispatched for this round.
    pub attempted: bool,
    /// Whether the drafter's weights were resident.
    pub weights_loaded: bool,
    /// What the attempt produced.
    pub outcome: AttemptOutcome,
}

/// Everything a run can only report at its end.
///
/// One struct rather than four globals, because these are all answers to "what
/// did the request actually do", and a test that reads them wants them together.
#[derive(Debug, Clone, Default)]
pub struct RequestObservations {
    /// The penalty history the request ended with.
    pub history: Option<sampling::HistorySnapshot>,
    /// What the prefix cache reused, **per request**.
    ///
    /// A list rather than a single figure because the reuse contract is about
    /// the second request hitting what the first stored. Keeping only the last
    /// one would make that unobservable: the run's telemetry would always be
    /// the request that had nothing to reuse.
    pub reuse: Vec<ReuseObservation>,
    /// Where speculation's proposals came from, most recent first.
    pub sources: Vec<ProposalSource>,
    /// The enablement decision the policy settled on, when one existed.
    pub decision: Option<spec::Decision>,
    /// The bounded-probe cycle's own numbers, when a policy existed.
    pub policy: Option<spec::PolicyObservation>,
    /// Every round that passed through the policy, in order.
    ///
    /// The per-round stream, because the final [`Self::policy`] cannot separate
    /// the probe from the ordinary work that followed it — see [`PolicyStep`].
    pub policy_steps: Vec<PolicyStep>,
    /// The baseline the probes are compared against, as a rate.
    pub baseline_rate: Option<f64>,
    /// How many ordinary rounds the baseline took to measure.
    pub baseline_rounds: u32,
    /// How many times the consumer actually tried to load the drafter.
    ///
    /// Attempts, not residency: the weights stay loaded for the session, so a
    /// count of loaded rounds says nothing about whether a load was tried.
    pub load_attempts: u32,
    /// How many policy observations the low-yield control replaced.
    ///
    /// Zero means the control was armed but the consumer never applied it, which
    /// is the failure this exists to make visible.
    pub low_yield_applied: u32,
    /// The drafter's ledger, when one was loaded.
    pub ledger: Option<crate::speculative::LedgerBreakdown>,
    /// The lookup window this run was configured with, and its token cap.
    pub lookup_window: Option<(usize, usize)>,
    /// How many times the lookup was asked and found nothing.
    pub lookup_misses: u32,
    /// Every round that ran as an ordinary decode, with the reason it was one.
    ///
    /// **The other half of the token ledger.** A block record accounts for the
    /// tokens a round produced by dispatching a block; this accounts for the
    /// rounds that produced tokens by not dispatching one. Neither list alone
    /// is complete, and a round in neither would be the shape of bug this
    /// exists to catch: a request whose tokens the trace cannot place.
    ///
    /// Appended in round order, so a fixture can require that every ordinary
    /// round is accounted for rather than merely that some were.
    pub fallback_rounds: Vec<FallbackReason>,
    /// Whether a drafter was loaded at all.
    pub drafter_loaded: bool,
    /// What the device had allocated when the run ended.
    ///
    /// **A current sample, never a peak.** `currentAllocatedSize` reports what
    /// is live at the moment it is read; anything already released is gone from
    /// it. A report that labels this a peak has claimed more than was measured.
    pub device_allocated_bytes: Option<u64>,
}

/// One forced-rejection request and what this block made of it.
///
/// One entry per **block**, reached or not. A block that never drew on the
/// position's behalf used to leave no entry at all, which made a run that never
/// reached the position indistinguishable from a run that never asked about it.
///
/// # Two sources, one type
///
/// An entry comes from one of two places, and which one changes what the
/// fields mean.
///
/// - **The verifier ran.** The block reached [`note_terminator`], and the
///   fields carry the verifier's own products: the position it ended the block
///   at, the proposals it accepted, the rows the rollback replays, and its
///   wording for what ended it.
/// - **The verifier did not run.** The block left early — a cancellation, or a
///   row that could not be drawn — and was recorded by
///   [`note_unreached_forced`]. The verifier's products do not exist, so the
///   fields carry the block's instead: the row it was working on when it
///   ended, and the exit's own wording.
///
/// An early exit is recognisable from the record alone. `replay_input` is
/// **empty**, and no verifier-run record is: the verifier's own rollback input
/// always begins with the anchor. `reached` is false and `accepted` and
/// `replay_rows` are zero as well, because no verifier ran and no rollback had
/// a prefix to replay — but the empty input is the one that cannot be
/// confused with a verifier that ran and accepted nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForcedCheck {
    /// The position the test asked to reject.
    pub position: usize,
    /// Whether a row in this block actually drew a replacement on that position.
    ///
    /// False means the position was never exercised by this block at all — the
    /// draw was refused, or the block ran out of proposals before reaching it.
    /// This is recorded beside `reached` rather than folded into it because the
    /// two answer different questions: `injected` says whether anyone drew here,
    /// `reached` says what the verifier did afterwards. A block that never
    /// injected cannot be `reached`, but the reason is worth keeping.
    pub injected: bool,
    /// Whether the verifier ended the block there with the forced terminator.
    ///
    /// False when an earlier natural mismatch or a stop ended the block first,
    /// which means the requested position was never exercised. That is a failure
    /// of this position, not a pass with a caveat.
    ///
    /// False also when the block left **early** — a cancellation, or a row that
    /// could not be drawn — because the verifier never ran at all and so ended
    /// the block nowhere. The position is still named, and `replay_input` is
    /// empty, which is how this kind of miss is told apart from one the
    /// verifier reported.
    pub reached: bool,
    /// Where the block ended, and by which rule.
    ///
    /// When the verifier ran, this is where **the verifier** ended the block:
    /// the position it named as the forced one, or the position it stopped at
    /// for another reason.
    ///
    /// When the block left early, the verifier chose no position at all,
    /// because it did not run, and this holds the **block's** position
    /// instead: the row it was working on when it ended. See the type's
    /// documentation for how the two are told apart.
    pub verifier_position: usize,
    /// How many proposals the verifier accepted.
    ///
    /// Zero when the block left early, because the verifier never ran and
    /// accepted nothing. A verifier that ran and accepted nothing reports zero
    /// too, so this field alone does not say which happened — the empty
    /// `replay_input` does.
    pub accepted: usize,
    /// How many rows the rollback will replay: the anchor plus the accepted
    /// proposals.
    ///
    /// Zero when the block left early, because no rollback ran. A
    /// verifier-run record can report zero too, so this field alone does not
    /// say which happened — the empty `replay_input` does.
    pub replay_rows: usize,
    /// The tokens the rollback replays, as they were handed to it.
    ///
    /// Empty only when the block left early. A verifier-run record's replay
    /// input always begins with the anchor, so an empty one means the verifier
    /// never ran and no rollback had a prefix to replay.
    pub replay_input: Vec<u32>,
    /// The wording for what ended the block.
    ///
    /// When the verifier ran, this is the **verifier's own** wording for what
    /// ended the block, as its terminator produced it.
    ///
    /// When the block left early, the verifier produced no wording at all, and
    /// this is the **exit's own**: the cancellation or the draw failure that
    /// ended the block, named by the caller that recorded it.
    pub actual: String,
}

/// Every forced position this run asked about and what the verifier did.
///
/// One entry per request, reached or not, so a test can assert the verifier's
/// own position, accepted count and replay row count rather than inferring them
/// from a hit counter.
pub fn forced_checks() -> Vec<ForcedCheck> {
    FORCED
        .lock()
        .expect("the trace mutex is not poisoned")
        .clone()
}

/// The forced rejections this run asked for and did not reach.
///
/// One entry per failure rather than a count, so a failure names the position
/// that was skipped.
pub fn unreached_forced() -> Vec<ForcedCheck> {
    FORCED
        .lock()
        .expect("the trace mutex is not poisoned")
        .iter()
        .filter(|check| !check.reached)
        .cloned()
        .collect()
}

/// The two moments the rollback contract reads, kept apart on purpose.
///
/// Byte equality against the pre-block snapshot is one claim; equality with an
/// ordinary forward from the same start is another. Collapsing them into one
/// assertion is how a replay that merely re-ran the block would pass, so each is
/// recorded with the position and the replay row count it was taken at.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RollbackMoments {
    /// After the restore, against the snapshot taken before the block.
    pub after_restore: Option<MomentCheck>,
    /// After the replay, against an ordinary forward over the same inputs.
    pub after_replay: Option<MomentCheck>,
}

/// The rates the low-yield control substitutes for the measured ones.
///
/// Positive and finite, and `speculative` below `baseline`, because that is what
/// makes the yield low **independently of what the device happened to do**: a
/// measured rate on a real run is whatever the hardware did, and a contract that
/// depends on that is not deterministic. The substitution happens inside the real
/// consumer, on the values it hands to the real
/// [`spec::Enabler::observe`]; it does not add a second decision anywhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowYieldControl {
    /// The baseline rate the consumer reports, in tokens per second.
    pub baseline: f64,
    /// The speculative rate the consumer reports, in tokens per second.
    ///
    /// Below `baseline`, so the median of the samples sits under the baseline and
    /// any margin above one settles the policy off.
    pub speculative: f64,
}

impl LowYieldControl {
    /// # Panics
    ///
    /// Panics unless both rates are finite and positive and the speculative rate
    /// is below the baseline. A control built from a non-finite or inverted pair
    /// would report a yield the policy never had.
    pub fn new(baseline: f64, speculative: f64) -> Self {
        assert!(
            baseline.is_finite() && baseline > 0.0,
            "the low-yield baseline must be finite and positive, got {baseline}"
        );
        assert!(
            speculative.is_finite() && speculative > 0.0,
            "the low-yield speculative rate must be finite and positive, got {speculative}"
        );
        assert!(
            speculative < baseline,
            "a low-yield control needs the speculative rate below the baseline, \
             got {speculative} against {baseline}"
        );
        Self {
            baseline,
            speculative,
        }
    }
}

static ARMED: AtomicBool = AtomicBool::new(false);
static LOW_YIELD: std::sync::Mutex<Option<LowYieldControl>> = std::sync::Mutex::new(None);
static BLOCKS: std::sync::Mutex<Vec<BlockRecord>> = std::sync::Mutex::new(Vec::new());

/// Reject at this proposal index, or `u32::MAX` for no rejection.
///
/// Set before a request and consumed as the loop reaches each proposal, so the
/// rejection lands at a position the test chose rather than at one it hopes for.
static REJECT_AT: AtomicU32 = AtomicU32::new(u32::MAX);
static REJECT_HITS: AtomicU32 = AtomicU32::new(0);
/// Cancel at this draw row, or `u32::MAX` for no cancellation.
static CANCEL_AT: AtomicU32 = AtomicU32::new(u32::MAX);
static CANCEL_HITS: AtomicU32 = AtomicU32::new(0);
static FORCED: std::sync::Mutex<Vec<ForcedCheck>> = std::sync::Mutex::new(Vec::new());
/// Serializes every test that arms a run, in this module and in `resident`.
///
/// [`Arm`] is process-wide and the suite runs in parallel: a second armed run
/// panics rather than share the counters. Without this lock two of them collide,
/// and the failure reads as a bug in whichever was scheduled second rather than
/// as the collision it is. It lives out here rather than inside one test module
/// because `resident`'s tests drive this module's wiring too.
#[cfg(test)]
pub(crate) static ARMED_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
static END: std::sync::Mutex<RequestObservations> = std::sync::Mutex::new(RequestObservations {
    history: None,
    reuse: Vec::new(),
    lookup_window: None,
    lookup_misses: 0,
    sources: Vec::new(),
    decision: None,
    policy: None,
    policy_steps: Vec::new(),
    baseline_rate: None,
    baseline_rounds: 0,
    load_attempts: 0,
    low_yield_applied: 0,
    ledger: None,
    drafter_loaded: false,
    device_allocated_bytes: None,
    fallback_rounds: Vec::new(),
});
static MOMENTS: std::sync::Mutex<RollbackMoments> = std::sync::Mutex::new(RollbackMoments {
    after_restore: None,
    after_replay: None,
});

/// Arm the trace and the injectors for one run.
///
/// # Panics
///
/// Panics when a run is already armed. Two armed runs would share counters and
/// every record would be attributable to neither, so this is refused loudly
/// rather than silently interleaved.
#[derive(Debug)]
pub struct Arm {
    reject_at: Option<usize>,
    cancel_at: Option<usize>,
}

impl Arm {
    /// Arm with no injection: observe only.
    pub fn trace() -> Self {
        Self::armed(None, None)
    }

    /// Arm, and substitute explicit low-yield rates for the measured ones.
    ///
    /// This is the deterministic low-yield control. The rates replace what the
    /// consumer would otherwise measure, at the point it hands them to
    /// [`spec::Enabler::observe`], so the probe's yield is a property of the
    /// control rather than of the device. It arms a trace as well, so a run
    /// without it is not an armed run at all.
    pub fn low_yield(control: LowYieldControl) -> Self {
        let arm = Self::armed(None, None);
        *LOW_YIELD.lock().expect("the trace mutex is not poisoned") = Some(control);
        arm
    }

    /// Arm, forcing a rejection at proposal index `at`.
    ///
    /// Index zero is the first proposal the block offered, so a test that wants
    /// "reject at the first disagreement" passes zero and gets it on the first
    /// comparison the loop makes.
    pub fn reject_at(at: usize) -> Self {
        Self::armed(Some(at), None)
    }

    /// Arm, cancelling at draw row `at`.
    pub fn cancel_at(at: usize) -> Self {
        Self::armed(None, Some(at))
    }

    /// Arm with both injectors, for the case that needs them in one block.
    pub fn reject_and_cancel_at(reject: usize, cancel: usize) -> Self {
        Self::armed(Some(reject), Some(cancel))
    }

    fn armed(reject_at: Option<usize>, cancel_at: Option<usize>) -> Self {
        assert!(
            !ARMED.swap(true, Ordering::SeqCst),
            "acceptance is already armed; a second run would share its counters"
        );
        BLOCKS
            .lock()
            .expect("the trace mutex is not poisoned")
            .clear();
        REJECT_AT.store(reject_at.map_or(u32::MAX, |at| at as u32), Ordering::SeqCst);
        CANCEL_AT.store(cancel_at.map_or(u32::MAX, |at| at as u32), Ordering::SeqCst);
        REJECT_HITS.store(0, Ordering::SeqCst);
        CANCEL_HITS.store(0, Ordering::SeqCst);
        *LOW_YIELD.lock().expect("the trace mutex is not poisoned") = None;
        *MOMENTS.lock().expect("the trace mutex is not poisoned") = RollbackMoments::default();
        FORCED
            .lock()
            .expect("the trace mutex is not poisoned")
            .clear();
        *END.lock().expect("the trace mutex is not poisoned") = RequestObservations {
            history: None,
            lookup_window: None,
            lookup_misses: 0,
            reuse: Vec::new(),
            sources: Vec::new(),
            decision: None,
            policy: None,
            policy_steps: Vec::new(),
            baseline_rate: None,
            baseline_rounds: 0,
            load_attempts: 0,
            low_yield_applied: 0,
            ledger: None,
            drafter_loaded: false,
            device_allocated_bytes: None,
            fallback_rounds: Vec::new(),
        };
        Self {
            reject_at,
            cancel_at,
        }
    }

    /// Take the trace, disarming.
    ///
    /// # Panics
    ///
    /// Panics when a block was still open, which means the run ended inside a
    /// block. That is worth failing on: an unclosed block is a round whose record
    /// would be missing from every accepted-length total.
    pub fn take(self) -> Run {
        let blocks = BLOCKS
            .lock()
            .expect("the trace mutex is not poisoned")
            .clone();
        assert!(
            blocks
                .iter()
                .all(|block| block.emitted > 0 || block.cancelled || block.degraded),
            "a block was still open when the run ended"
        );
        disarm();
        Run {
            blocks,
            reject_hits: REJECT_HITS.load(Ordering::SeqCst),
            cancel_hits: CANCEL_HITS.load(Ordering::SeqCst),
            observations: {
                let end = END.lock().expect("the trace mutex is not poisoned").clone();
                end
            },
            forced: forced_checks(),
            unreached: unreached_forced(),
            moments: MOMENTS
                .lock()
                .expect("the trace mutex is not poisoned")
                .clone(),
        }
    }
}

impl Drop for Arm {
    fn drop(&mut self) {
        disarm();
    }
}

fn disarm() {
    ARMED.store(false, Ordering::SeqCst);
    REJECT_AT.store(u32::MAX, Ordering::SeqCst);
    CANCEL_AT.store(u32::MAX, Ordering::SeqCst);
}

/// One armed run's evidence.
#[derive(Debug, Clone)]
pub struct Run {
    /// Every block the loop recorded, in order.
    pub blocks: Vec<BlockRecord>,
    /// How many times the injected rejection actually fired.
    pub reject_hits: u32,
    /// How many times the injected cancellation actually fired.
    pub cancel_hits: u32,
    /// What only the request's end could report.
    pub observations: RequestObservations,
    /// Every forced rejection the verifier was asked about, reached or not.
    pub forced: Vec<ForcedCheck>,
    /// Forced rejections the verifier never reached, one entry per position.
    pub unreached: Vec<ForcedCheck>,
    /// The two rollback moments, as they were read.
    pub moments: RollbackMoments,
}

impl Run {
    /// The mean accepted length per block, or `None` with no block to average.
    ///
    /// Degraded rounds are excluded: a round that produced no block says nothing
    /// about how many proposals a block accepts, and including it would drag the
    /// number toward zero for a reason that has nothing to do with acceptance.
    pub fn mean_accepted(&self) -> Option<f64> {
        let blocks: Vec<&BlockRecord> = self
            .blocks
            .iter()
            .filter(|block| !block.degraded && block.offered > 0)
            .collect();
        if blocks.is_empty() {
            return None;
        }
        let total: usize = blocks.iter().map(|block| block.accepted).sum();
        Some(total as f64 / blocks.len() as f64)
    }

    /// How many rounds fell back to the ordinary decode.
    ///
    /// A round that dispatched a block and came back empty. **Not** the count of
    /// ordinary rounds: see [`Self::fallback_rounds`], which is that.
    pub fn degraded_rounds(&self) -> usize {
        self.blocks.iter().filter(|block| block.degraded).count()
    }

    /// How many rounds ran as an ordinary decode without dispatching a block.
    ///
    /// **A reading, not an inference.** Before this existed the only trace of a
    /// round that dispatched nothing was its absence, so the difference between
    /// the blocks a run reported and the tokens it produced had to be argued
    /// from the shape of the request. It can be counted instead.
    ///
    /// The reasons are a closed enum, so a fixture can require that every one of
    /// these rounds is *named*, and that the names are only
    /// [`FallbackReason::NotEligible`] and [`FallbackReason::NoProposalRoom`].
    pub fn fallback_rounds(&self) -> usize {
        self.observations.fallback_rounds.len()
    }

    /// How many of the ordinary rounds were declined for one reason.
    pub fn fallback_rounds_by(&self, reason: FallbackReason) -> usize {
        self.observations
            .fallback_rounds
            .iter()
            .filter(|recorded| **recorded == reason)
            .count()
    }

    /// How many blocks the confidence gate shortened.
    pub fn gate_truncations(&self) -> usize {
        self.blocks
            .iter()
            .filter(|block| block.gate_truncated)
            .count()
    }

    /// The longest proposal list the gate kept.
    pub fn longest_kept(&self) -> usize {
        self.blocks
            .iter()
            .map(|block| block.gate_kept)
            .max()
            .unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Call sites. Every one of these is behind the feature, so a default build
// contains none of it.
// ---------------------------------------------------------------------------

/// Whether a trace is armed. A relaxed load, because it is read per row.
pub fn armed() -> bool {
    ARMED.load(Ordering::Relaxed)
}

/// A handle to one block's record.
///
/// An index rather than a returned record, because the record is written from
/// several places in one round -- the block path knows what the drafter walked,
/// and `round` knows whether the round degraded and how long it took -- and a
/// resident field to carry a record between them would be an acceptance-only
/// field in the struct. The index is stable because records are only appended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockHandle(usize);

impl BlockHandle {
    /// Whether this handle refers to a real record.
    pub fn is_armed(self) -> bool {
        self.0 != usize::MAX
    }

    fn with<R>(&self, edit: impl FnOnce(&mut BlockRecord) -> R) -> Option<R> {
        if !self.is_armed() {
            return None;
        }
        BLOCKS
            .lock()
            .expect("the trace mutex is not poisoned")
            .get_mut(self.0)
            .map(edit)
    }
}

/// A handle to a run with nothing recorded, for a build with no trace armed.
pub const UNARMED: BlockHandle = BlockHandle(usize::MAX);

/// Open a block's record and return its handle.
///
/// `generated_start` is how many tokens the response already held, so the record
/// says where in the response this round's [`BlockRecord::emitted_ids`] belong.
pub fn begin_block(anchor: u32, generated_start: usize) -> BlockHandle {
    if !armed() {
        return UNARMED;
    }
    let mut blocks = BLOCKS.lock().expect("the trace mutex is not poisoned");
    blocks.push(BlockRecord::new(anchor, generated_start));
    BlockHandle(blocks.len() - 1)
}

/// Record a drafter round's proposals and whether the gate shortened them.
pub fn note_proposals(handle: BlockHandle, offered: usize, gate_kept: usize) {
    handle.with(|record| {
        record.offered = offered;
        record.gate_kept = gate_kept;
        record.gate_truncated = gate_kept < offered;
    });
}

/// Record what a verified block emitted.
///
/// `emitted_ids` is copied rather than counted because the contracts that read
/// it are about identity, not totals: a penalty history that saw the right
/// number of tokens drawn from the wrong ones looks identical by count.
/// Record the penalty window either side of a block's draws.
///
/// Taken around the block rather than per row, and named "before" and "after",
/// because the claim is about what the block's tokens did to the history and a
/// single snapshot could not say which.
pub fn note_history(handle: BlockHandle, before: &[u32], after: &[u32], window: usize) {
    handle.with(|record| {
        record.history_before.clear();
        record.history_before.extend_from_slice(before);
        record.history_after.clear();
        record.history_after.extend_from_slice(after);
        record.history_window = window;
    });
}

/// Record what a verified block emitted, and the tokens its rollback will replay.
///
/// Both sequences are copied rather than counted because the contracts are about
/// identity: a history that saw the right number of tokens drawn from the wrong
/// ones looks identical by count.
pub fn note_verified(
    handle: BlockHandle,
    accepted: usize,
    emitted_ids: &[u32],
    replay_input: &[u32],
) {
    handle.with(|record| {
        record.accepted = accepted;
        record.emitted = emitted_ids.len();
        record.emitted_ids.clear();
        record.emitted_ids.extend_from_slice(emitted_ids);
        record.replay_input.clear();
        record.replay_input.extend_from_slice(replay_input);
    });
}

/// Record where this round's proposals came from.
///
/// Only the first source of each round is kept, because the fallback order is a
/// chain and a round takes exactly one of them.
pub fn note_proposal_source(source: ProposalSource) {
    if !armed() {
        return;
    }
    END.lock()
        .expect("the trace mutex is not poisoned")
        .sources
        .push(source);
}

/// Record the lookup window this run was configured with.
///
/// Taken where the lookup is configured rather than inferred from what it
/// returned, because a window that found nothing and a window that was never
/// set look identical in the trace otherwise.
pub fn note_lookup_window(window: usize, max_tokens: usize) {
    if !armed() {
        return;
    }
    END.lock()
        .expect("the trace mutex is not poisoned")
        .lookup_window = Some((window, max_tokens));
}

/// Record that the lookup was asked and found nothing.
///
/// A miss is the normal outcome for a context with no repeat, so it is counted
/// rather than treated as an error. It matters as a control: a run whose only
/// lookup outcome was a miss has not exercised the window.
pub fn note_lookup_miss() {
    if !armed() {
        return;
    }
    END.lock()
        .expect("the trace mutex is not poisoned")
        .lookup_misses += 1;
}

/// The low-yield control currently armed, if any.
///
/// Read by the consumer on every round it offers to the policy, so a control
/// that was armed and then never applied is visible rather than silent.
pub fn low_yield_control() -> Option<LowYieldControl> {
    *LOW_YIELD.lock().expect("the trace mutex is not poisoned")
}

/// Record that the consumer substituted the control's rates for this round.
///
/// Counted per round rather than once, so a fixture can require that it reached
/// **every** policy observation instead of merely firing somewhere.
pub fn note_low_yield_applied() {
    if !armed() {
        return;
    }
    END.lock()
        .expect("the trace mutex is not poisoned")
        .low_yield_applied += 1;
}

/// Record that the consumer tried to load the drafter.
///
/// An attempt, not a residency: the weights are deliberately never released, so
/// "loaded" is true for most of a session and carries no information about
/// whether a load was asked for.
pub fn note_load_attempt() {
    if !armed() {
        return;
    }
    END.lock()
        .expect("the trace mutex is not poisoned")
        .load_attempts += 1;
}

/// Record one round's passage through the policy, at the consumer that made it.
///
/// Taken in `QwenResident::observe_policy` immediately after `observe` returns, so
/// the state is the one the consumer acted on rather than a reconstruction.
/// Reading it later, at the end of the request, would already have counted the
/// ordinary rounds that followed a settlement.
pub fn note_policy_step(step: PolicyStep) {
    if !armed() {
        return;
    }
    END.lock()
        .expect("the trace mutex is not poisoned")
        .policy_steps
        .push(step);
}

/// Record everything the request can only report once it is over.
#[allow(clippy::too_many_arguments)]
pub fn note_request_end(
    history: sampling::HistorySnapshot,
    reuse: crate::prefix_cache::ReuseTelemetry,
    decision: Option<spec::Decision>,
    policy: Option<spec::PolicyObservation>,
    baseline_rate: Option<f64>,
    baseline_rounds: u32,
    ledger: Option<crate::speculative::LedgerBreakdown>,
    drafter_loaded: bool,
    device_allocated_bytes: Option<u64>,
) {
    if !armed() {
        return;
    }
    let mut end = END.lock().expect("the trace mutex is not poisoned");
    end.history = Some(history);
    end.reuse.push(ReuseObservation {
        matched: reuse.matched,
        restored: reuse.restored,
        replayed: reuse.replayed,
        hit: reuse.hit,
        stored: reuse.stored,
    });
    end.decision = decision;
    end.policy = policy;
    end.baseline_rate = baseline_rate;
    end.baseline_rounds = baseline_rounds;
    end.ledger = ledger;
    end.drafter_loaded = drafter_loaded;
    end.device_allocated_bytes = device_allocated_bytes;
}

/// Record one block's logits, row by row.
///
/// **Acceptance only.** The production path never copies a block's logits to
/// the host: it draws one row at a time out of the device buffer, because a
/// block-sized copy would cost more than the block saved. The copy exists so a
/// test can compare a multi-row forward against an ordinary single-token
/// forward row by row, which is the only way to tell "the block produced the
/// same tokens" from "the block produced the same numbers".
pub fn note_block_logits(handle: BlockHandle, rows: usize, logits: &[f32]) {
    handle.with(|record| {
        record.block_rows = rows;
        record.block_logits.clear();
        record.block_logits.extend_from_slice(logits);
    });
}

/// Record the tokens this block's forward was given, in order.
///
/// The alignment key for any row-level comparison: two blocks are comparable
/// only when they were fed the same sequence, and that sequence is recorded
/// rather than inferred from a row count.
pub fn note_input_tokens(handle: BlockHandle, tokens: &[u32]) {
    handle.with(|record| {
        record.input_tokens.clear();
        record.input_tokens.extend_from_slice(tokens);
    });
}

/// Record every row the verifier walked.
///
/// Recorded from the verifier's own arguments and result rather than
/// reconstructed by the caller, because a reconstruction would be the thing
/// under test. The two inputs are both already in hand at the one call site, so
/// nothing is recomputed here that the verifier did not have.
pub fn note_rows(
    handle: BlockHandle,
    verification: &Verification,
    proposals: &[u32],
    draws: &[RowDraw],
) {
    let compared = compared_rows(verification, proposals.len());
    handle.with(|record| {
        record.rows.clear();
        // One entry per proposal, plus the bonus row: a block of `n` proposals
        // verifies `n` rows and draws one more for the bonus.
        for position in 0..proposals.len() {
            record.rows.push(RowRecord {
                position,
                proposed: proposals.get(position).copied(),
                drawn: draws.get(position).map(|draw| draw.token),
                compared: position < compared,
            });
        }
        if let Some(bonus) = draws.get(proposals.len()) {
            record.rows.push(RowRecord {
                position: proposals.len(),
                proposed: None,
                drawn: Some(bonus.token),
                // The bonus draw is read and emitted, never compared against a
                // proposal: there is no proposal at that position.
                compared: false,
            });
        }
        record.stop_at = match verification.terminator {
            Terminator::Stop { position, .. } => Some(position),
            _ => None,
        };
    });
}

/// How many rows the verifier actually compared a draw against a proposal.
///
/// A row that ends the block was compared and is the reason it ended, so a
/// mismatch, a forced rejection and a stop all count one more than the number
/// they accepted. A bonus compares every proposal and nothing more. An
/// incomplete walk stopped because it ran out of draws, so the row it could not
/// check was not compared.
fn compared_rows(verification: &Verification, proposals: usize) -> usize {
    match verification.terminator {
        Terminator::Bonus => proposals,
        Terminator::Empty => 0,
        Terminator::Incomplete { position, .. } => position,
        Terminator::Mismatch { .. } | Terminator::Forced { .. } | Terminator::Stop { .. } => {
            verification.accepted + 1
        }
    }
}

/// Record that a round fell back to the ordinary decode.
/// Record that a round fell back to the ordinary decode.
///
/// The round counts as having emitted one token, because that is what it is for.
/// **The token's id arrives separately**, through [`note_degraded_token`]: at this
/// point the round has not drawn it yet, and the draw happens in the caller after
/// this function has returned.
///
/// The earlier comment here said the id "belongs to the ordinary path rather than
/// to this block", and that is where this went wrong. The id does belong to the
/// ordinary path — but it is still a token in the response, and the record is
/// what counts it there. A record that claimed the token in the totals and
/// carried no id for it could not be compared token by token against the
/// response, which is exactly the half-truth a degraded-inclusive attribution
/// must not be.
pub fn note_degraded(handle: BlockHandle) {
    handle.with(|record| {
        record.degraded = true;
        record.emitted = 1;
        record.emitted_ids.clear();
    });
}

/// Record the token a degraded round's ordinary decode produced.
///
/// Written after the draw, because before it there is nothing to write. The
/// record's `emitted` is already one, so this is what makes that count
/// checkable: `emitted_ids` ends up holding exactly the ids the response carries
/// at this round's position, like any other record's.
pub fn note_degraded_token(handle: BlockHandle, token: u32) {
    handle.with(|record| {
        record.emitted_ids.clear();
        record.emitted_ids.push(token);
    });
}

/// Record that a round ran as an ordinary decode without dispatching a block.
///
/// **Not [`note_degraded`].** That call closes a record the round already
/// opened: work was dispatched and came back empty. This one records a round
/// that opened nothing, which is why it takes no [`BlockHandle`] — a handle
/// would mean a record, and the whole point is that there is none.
///
/// The two are deliberately distinguishable in the trace. A run that reports
/// one of these as degraded is claiming a block forward it never made.
pub fn note_fallback_round(reason: FallbackReason) {
    if !armed() {
        return;
    }
    END.lock()
        .expect("the trace mutex is not poisoned")
        .fallback_rounds
        .push(reason);
}

/// Record that a round was cancelled.
pub fn note_cancelled(handle: BlockHandle) {
    handle.with(|record| record.cancelled = true);
}

/// Record a round's wall-clock time, drafting and verification included.
pub fn note_elapsed(handle: BlockHandle, elapsed: f64) {
    handle.with(|record| record.elapsed_seconds = elapsed);
}

/// Record moment one: the state after the restore, against the pre-block
/// snapshot.
///
/// The bytes are compared here, at the moment, and only the outcome is kept.
pub fn note_after_restore(restored: &StateBytes, snapshot: &StateBytes, position: usize) {
    if !armed() {
        return;
    }
    let check = match restored.equals(snapshot) {
        Ok(()) => MomentCheck::equal("after_restore", position, None),
        Err(reason) => MomentCheck::failed("after_restore", position, None, reason),
    };
    MOMENTS
        .lock()
        .expect("the trace mutex is not poisoned")
        .after_restore = Some(check);
}

/// Record moment two: the state after the replay, against an ordinary forward
/// from the same start over the same anchor and accepted inputs.
pub fn note_after_replay(
    replayed: &StateBytes,
    ordinary: &StateBytes,
    position: usize,
    replay_rows: usize,
) {
    if !armed() {
        return;
    }
    let check = match replayed.equals(ordinary) {
        Ok(()) => MomentCheck::equal("after_replay", position, Some(replay_rows)),
        Err(reason) => MomentCheck::failed("after_replay", position, Some(replay_rows), reason),
    };
    MOMENTS
        .lock()
        .expect("the trace mutex is not poisoned")
        .after_replay = Some(check);
}

/// The proposal position this run asked the verifier to reject.
///
/// Handed to the **verifier**, not to the draw loop. Breaking the loop only stops
/// the draws; when a draw agreed with its proposal the verifier still counted the
/// row as accepted, so the rejection never reached the rule that decides what to
/// emit and the rollback ran against a prefix nobody rejected.
pub fn forced_mismatch() -> Option<usize> {
    if !armed() {
        return None;
    }
    match REJECT_AT.load(Ordering::SeqCst) {
        u32::MAX => None,
        position => Some(position as usize),
    }
}

/// A token guaranteed to differ from `token` **and** to be outside `eos`, or
/// `None` when no such token exists.
///
/// Two guarantees, and the second is the one this was wrong about. Taking
/// `wrapping_add(1)` alone gives a disagreement the verifier can see, but it can
/// land on an end-of-sequence token — and an end token ends the block for the
/// wrong reason, before the verifier has decided anything.
///
/// That is why this walks forward past every end token rather than checking one.
///
/// `None` comes back only when there is **no id that both differs from the
/// proposal and is not an end token**. "Every id is an end token" is a special
/// case of that, not the condition itself — an end-token set holding every id
/// outside the proposal returns `None` just the same. No real vocabulary has
/// that shape, and the walk is bounded so the case is decided rather than hung
/// on. In that shape the honest outcome is that the position was not exercised,
/// and [`crate::qwen3_5_resident`] turns it into a natural result rather than a forged
/// one.
///
/// Deterministic throughout. A random draw would make the injected row disagree
/// only *usually*, and a test that failed one run in four would be a coin rather
/// than a control.
pub fn different_from(token: u32, eos: &BTreeSet<u32>) -> Option<u32> {
    let mut candidate = token;
    // Bounded, and bounded *soundly*: if the walk passes `eos.len() + 2` tokens
    // without a usable one it has seen `eos.len() + 1` distinct ids that all
    // belong to a set of `eos.len()`, which cannot happen. So the loop decides
    // both answers instead of only the lucky one — the alternative, walking to
    // `u32::MAX`, is four billion iterations for a case that is unreachable in
    // practice and would hang rather than answer if it ever were reached.
    for _ in 0..=eos.len() as u64 + 1 {
        candidate = candidate.wrapping_add(1);
        if candidate != token && !eos.contains(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// One row's forced-draw decision, carrying the position it was taken against.
///
/// The position travels with the token because the draw loop decided on it at
/// this moment, and every consumer after the loop has to act on *that* value.
/// Re-reading the shared position later is a second reading nobody asked for:
/// today it happens to agree only because nothing clears the position until
/// after the verifier has run, which is an accident of the order of statements
/// rather than a property of the design.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForcedDraw {
    /// The position this request names.
    pub position: usize,
    /// The token this row must draw.
    pub token: u32,
    /// Whether this row drew on the position's own behalf.
    ///
    /// False for the rows *before* the position: those draw their proposal so
    /// the block can reach it, which is a forced agreement and not the
    /// injection. Only the position's own replacement counts.
    pub injected: bool,
}

/// The token a row must draw instead of the target's own, while a forced
/// position is armed.
///
/// **The draw, not the verification result.** What this returns is what the row
/// drew; the real [`sampling::verify_match`] then sees a real disagreement and
/// decides for itself whether that ends the block and what to emit. Handing the
/// verifier an answer instead would test the verifier against itself.
///
/// `requested` is the position the run asked for, read once by the caller
/// before this block's draws began. It is a parameter rather than a second read
/// of the shared state so the draw loop and every consumer after it are provably
/// talking about the same position.
///
/// Three positions, three rules:
///
/// - **before** the forced position: the row draws its proposal, so the earlier
///   rows genuinely agree and the block actually *reaches* the position under
///   test. This is the half that was missing: without it a run whose first row
///   disagreed naturally stopped before the position it was asked about;
/// - **at** it: a token guaranteed different, so the disagreement is real, and
///   this is the only row marked [`ForcedDraw::injected`];
/// - **after** it, or on a row with no proposal: `None`. The draw loop has
///   already stopped, and a draw that outlived its request would be residue.
///
/// The injection is one-shot like the rest of the control: once
/// [`note_terminator`] has seen a real forced terminator it clears the
/// position, and the caller's next block reads `None`.
pub fn forced_draw(
    requested: Option<usize>,
    row: usize,
    proposal: Option<u32>,
    eos: &BTreeSet<u32>,
) -> Option<ForcedDraw> {
    if !armed() {
        return None;
    }
    let position = requested?;
    match proposal {
        Some(proposal) if row < position => Some(ForcedDraw {
            position,
            token: proposal,
            injected: false,
        }),
        Some(proposal) if row == position => {
            different_from(proposal, eos).map(|token| ForcedDraw {
                position,
                token,
                injected: true,
            })
        }
        _ => None,
    }
}

/// The forced position to hand the verifier, or `None` when this block must not
/// claim one.
///
/// The verifier returns `Forced` for **any** non-stop draw that merely reaches
/// the position, without requiring the draw to disagree. So handing it a
/// position that this block never drew on its behalf would let a row whose
/// *natural* draw happened to equal its proposal be recorded as a hit — which
/// reports the position as reached, disarms the control and clears the shared
/// request. That is a forged result, and it is the reason this gate exists
/// rather than the verifier simply being trusted.
///
/// `injected` is true only for the row that actually drew a replacement, taken
/// from [`ForcedDraw::injected`] rather than recomputed from a second read of
/// the shared position.
///
/// **This gate is for the verifier only.** [`note_terminator`] takes the
/// *requested* position whether or not this returned `Some`, so a block that
/// never injected still leaves a record instead of vanishing.
pub fn forced_for_verifier(forced: Option<usize>, injected: bool) -> Option<usize> {
    forced.filter(|_| injected)
}

/// What the verifier actually decided about the forced position.
///
/// A hit counter is not the claim. What has to be checked is that the verifier
/// **ended the block at the requested position with the forced terminator**, and
/// that an earlier natural mismatch or stop did not swallow the request — in
/// which case the position is failed explicitly rather than counted as reached.
///
/// `requested` and `injected` are deliberately two arguments rather than one
/// filtered value. Filtering once and passing the result to both consumers is
/// what made an un-injected block leave **no record at all**: `None` arrived,
/// the early return fired, and the block disappeared instead of reporting
/// `reached: false`. The verifier still must not be handed a position nobody
/// drew on, so that gate stays in [`forced_for_verifier`] — but the observation
/// is owed to the run whatever the block managed to do.
///
/// So every block dispatched while the control is armed and the position is
/// still set records one [`ForcedCheck`], reached or not.
pub fn note_terminator(
    verification: &sampling::verify_match::Verification,
    requested: Option<usize>,
    injected: bool,
    anchor: u32,
    proposals: &[u32],
    draws: &[sampling::verify_match::RowDraw],
) {
    let Some(position) = requested else {
        return;
    };
    // Counted on the injection, not on the record. While `REJECT_AT` stayed set
    // the request was live for every block this run dispatched, so counting
    // records would report how many blocks ran rather than whether the control
    // worked — which is the count this atomic is for.
    if injected {
        REJECT_HITS.fetch_add(1, Ordering::SeqCst);
    }
    // The injection is one-shot. Once the verifier has actually ended a block at
    // the requested position with the forced terminator, the request is honoured
    // and later blocks must be left alone: while `REJECT_AT` stayed set it fired
    // once per block, so a hit count reported how many blocks a run happened to
    // dispatch rather than whether the control worked at all. Only an injected
    // block can be handed the position, so only an injected block can return
    // `Forced` here.
    if let sampling::verify_match::Terminator::Forced { position: at, .. } = verification.terminator
    {
        if at == position {
            REJECT_AT.store(u32::MAX, Ordering::SeqCst);
        }
    }
    let check = match verification.terminator {
        sampling::verify_match::Terminator::Forced { position: at, .. } => ForcedCheck {
            position,
            injected,
            reached: at == position,
            verifier_position: at,
            accepted: verification.accepted,
            replay_rows: proposals.get(at).map_or(0, |_| at + 1),
            replay_input: replay_input(at, anchor, proposals),
            actual: verification.terminator.to_string(),
        },
        other => ForcedCheck {
            position,
            injected,
            reached: false,
            verifier_position: proposals.len().min(draws.len()),
            accepted: verification.accepted,
            replay_rows: 0,
            replay_input: replay_input(verification.accepted, anchor, proposals),
            actual: other.to_string(),
        },
    };
    // Kept whether or not it was reached. A reached record is the only place the
    // verifier's own position, accepted count and replay rows exist, and a test
    // that has to take them on trust from a counter is not asserting them. An
    // unreached record is the only place a block that could not exercise the
    // position says so, and a run whose blocks vanish is a run that cannot tell
    // "skipped" from "never asked".
    FORCED
        .lock()
        .expect("the trace mutex is not poisoned")
        .push(check);
}

/// Record a forced position this block left behind without reaching the
/// verifier.
///
/// A block that reads the requested position owes the run exactly one
/// observation, whatever ends it. [`note_terminator`] is that observation for a
/// block that reached the verifier; this is the observation for a block that
/// did not — a cancellation, or a device error that ended the draw loop.
///
/// The verifier is **not** run and **not** imitated here. An extraction that
/// never happened makes no verifier claim, so the fix14 F4 anti-forgery gate
/// stays exactly where it is: only a block that really drew on the position may
/// hand it to the verifier. What is recorded is narrower and still owed — the
/// position was asked about, and this block did not reach it.
///
/// `injected` is the carrier's own value and not a constant. A block cancelled
/// **after** the forced row had already drawn its replacement really did inject,
/// and the record has to say so, because it is the same value the normal path
/// would have reported. A block cancelled before it says the opposite, and
/// saying so is the whole point of the field.
///
/// `stopped_at` is where the block actually got to: the row it was working on
/// when it ended. The verifier's own position is unknown, because the verifier
/// did not run, and reporting a position it never chose would be a claim about
/// a rule that never applied. It is stored in
/// [`ForcedCheck::verifier_position`], and `actual` in
/// [`ForcedCheck::actual`]; see [`ForcedCheck`] for how the two kinds of
/// observation are told apart.
pub fn note_unreached_forced(
    requested: Option<usize>,
    injected: bool,
    stopped_at: usize,
    actual: &str,
) {
    let Some(position) = requested else {
        return;
    };
    // The same rule the normal path uses: the counter counts injections, not
    // records. A block that drew on the position and then ended early still
    // made the injection, and the count has to mean the same thing on every
    // exit — otherwise the number reports how many blocks happened to end
    // early rather than how many injections the run made.
    if injected {
        REJECT_HITS.fetch_add(1, Ordering::SeqCst);
    }
    FORCED
        .lock()
        .expect("the trace mutex is not poisoned")
        .push(ForcedCheck {
            position,
            injected,
            reached: false,
            verifier_position: stopped_at,
            // The verifier never ran, so it accepted nothing and the rollback
            // never had a prefix to replay. An accepted count here would be a
            // claim about a rule that did not apply.
            accepted: 0,
            replay_rows: 0,
            replay_input: Vec::new(),
            actual: actual.to_string(),
        });
}

/// The tokens a rollback to `accepted` would replay.
///
/// The same sequence the resident builds: the anchor, then the proposals that
/// held. Recorded here from the same rule rather than copied from the caller, so
/// a change to the rollback's input would have to be made in both places to stay
/// consistent.
fn replay_input(accepted: usize, anchor: u32, proposals: &[u32]) -> Vec<u32> {
    let mut input = Vec::with_capacity(accepted + 1);
    input.push(anchor);
    input.extend(proposals.iter().take(accepted).copied());
    input
}

/// Whether this draw row is the one the test asked to cancel at.
pub fn should_cancel(row: usize) -> bool {
    if !armed() {
        return false;
    }
    if CANCEL_AT.load(Ordering::SeqCst) as usize != row {
        return false;
    }
    CANCEL_HITS.fetch_add(1, Ordering::SeqCst);
    true
}

/// The index this arm will reject at, for a test that wants to assert it landed.
pub fn reject_index(arm: &Arm) -> Option<usize> {
    arm.reject_at
}

/// The row this arm will cancel at, for a test that wants to assert it landed.
pub fn cancel_index(arm: &Arm) -> Option<usize> {
    arm.cancel_at
}

// ---------------------------------------------------------------------------
// Validators.
//
// These are pure functions over a recorded block. They exist because the
// contracts are relationships between what the verifier drew and what the run
// emitted, and a relationship cannot be checked by a count. Each one returns the
// first thing that does not hold, naming it, so a failure says which claim broke
// rather than only that something did.
//
// Every validator has a negative control in the module's tests: a valid record
// with one field corrupted, asserted to be rejected. A predicate that has never
// rejected a wrong record is not evidence of anything.
// ---------------------------------------------------------------------------

/// A block's own claims, checked against its own rows.
///
/// The claims, in the order they are checked:
///
/// 1. Every accepted row's draw agreed with its proposal, and the emitted
///    sequence holds that proposal — so an emitted token is a real proposal.
/// 2. The token at `accepted` is the row's **draw**, not its proposal: this is
///    the substitution, and it is what makes a mismatch emit the target's token.
/// 3. A fully accepted block carries exactly one token beyond its proposals,
///    and it is the bonus row's draw.
/// 4. A block that ended at a stop has no draw after that row.
/// 5. The replay input is the anchor followed by the accepted proposals.
///
/// # Errors
///
/// Returns the first claim that does not hold, naming the position.
pub fn validate_block(block: &BlockRecord) -> Result<(), String> {
    if block.rows.is_empty() {
        if block.degraded {
            // A degraded round has no block to walk, so empty `rows` is what it
            // looks like rather than a fault. What it does have is the **one**
            // token its ordinary decode produced, and it must carry exactly that
            // one.
            //
            // This rule used to be the opposite — no ids at all — on the reading
            // that the token "belongs to the ordinary path". It does belong
            // there, but the round is still counted for it in the attribution
            // totals, so a record that counts a token and names none cannot be
            // compared with the response. Carrying one id is what lets the
            // per-token check cover degraded rounds instead of skipping them.
            return match block.emitted_ids.len() {
                1 => Ok(()),
                carried => Err(format!(
                    "a degraded round emitted exactly one token and carried \
                     {carried} ids"
                )),
            };
        }
        return Err("a verified block recorded no rows".to_string());
    }

    if block.emitted_ids.len() != block.emitted {
        return Err(format!(
            "the block says it emitted {} tokens and carries {} ids",
            block.emitted,
            block.emitted_ids.len()
        ));
    }
    if block.emitted_ids.len() > block.rows.len() {
        return Err(format!(
            "the block emitted {} tokens from {} rows",
            block.emitted_ids.len(),
            block.rows.len()
        ));
    }

    // 1. The accepted prefix emitted its proposals, and each one agreed.
    for row in &block.rows[..block.accepted.min(block.rows.len())] {
        let (Some(proposed), Some(drawn)) = (row.proposed, row.drawn) else {
            return Err(format!(
                "row {} was accepted without both a proposal and a draw",
                row.position
            ));
        };
        if proposed != drawn {
            return Err(format!(
                "row {} was accepted but its draw {} is not its proposal {proposed}",
                row.position, drawn
            ));
        }
        let Some(emitted) = block.emitted_ids.get(row.position) else {
            return Err(format!(
                "row {} was accepted but emitted nothing",
                row.position
            ));
        };
        if *emitted != proposed {
            return Err(format!(
                "row {} emitted {emitted} where it was proposed {proposed}",
                row.position
            ));
        }
    }

    // 2. The token past the accepted prefix is the draw, not the proposal.
    if let Some(emitted) = block.emitted_ids.get(block.accepted) {
        let Some(row) = block.rows.get(block.accepted) else {
            return Err(format!(
                "the block emitted a token at {} with no row there",
                block.accepted
            ));
        };
        let Some(drawn) = row.drawn else {
            return Err(format!(
                "row {} ended the block but recorded no draw",
                block.accepted
            ));
        };
        if *emitted != drawn {
            return Err(format!(
                "the token ending the block is {emitted} where row {} drew {drawn}",
                row.position
            ));
        }
    }

    // 3. The emitted sequence is the accepted prefix plus exactly one more
    //    token: the draw that ended the block, the stop token, or the bonus.
    //    Stated as the general shape rather than only for a fully accepted
    //    block, so it also catches a block that lost its final token.
    let owed = block.accepted + 1;
    if block.emitted_ids.len() != owed {
        return Err(format!(
            "the block accepted {} and emitted {} tokens, where it owes {owed}",
            block.accepted,
            block.emitted_ids.len()
        ));
    }

    // 4. A fully accepted block's extra token is the bonus: the draw of a row
    //    that offered no proposal, and the one row that was never compared.
    if block.accepted == block.offered {
        let Some(row) = block.rows.get(block.offered) else {
            return Err(format!(
                "every proposal was accepted but row {} is missing",
                block.offered
            ));
        };
        if row.proposed.is_some() {
            return Err(format!(
                "row {} is the bonus row but carries a proposal",
                row.position
            ));
        }
        let bonus = block.emitted_ids[block.accepted];
        match row.drawn {
            Some(drawn) if drawn == bonus => {}
            Some(drawn) => {
                return Err(format!(
                    "the bonus is {bonus} where the final row drew {drawn}"
                ))
            }
            None => return Err("a fully accepted block has no final draw".to_string()),
        }
    }

    // 5. A stop ends the walk, so nothing after it has a draw.
    if let Some(stop) = block.stop_at {
        for row in &block.rows {
            if row.position > stop && row.drawn.is_some() {
                return Err(format!(
                    "row {} has a draw after the stop at {stop}",
                    row.position
                ));
            }
        }
    }

    // 6. The replay input is the anchor and the accepted proposals, in order.
    let mut expected = Vec::with_capacity(block.accepted + 1);
    expected.push(block.anchor);
    for row in &block.rows[..block.accepted.min(block.rows.len())] {
        match row.proposed {
            Some(proposed) => expected.push(proposed),
            None => break,
        }
    }
    if !block.replay_input.is_empty() && block.replay_input != expected {
        return Err(format!(
            "the replay input is {:?} where the anchor and accepted proposals are {:?}",
            block.replay_input, expected
        ));
    }

    Ok(())
}

#[cfg(test)]
mod validator_controls {
    //! A predicate that has never rejected a wrong record is not evidence.
    //!
    //! Each control starts from a record that [`validate_block`] accepts and
    //! corrupts exactly one field, then asserts the corruption is caught. They
    //! are pure CPU: no device, no weights, no allocation beyond a few vectors.

    use super::*;

    /// A block that accepted two of three proposals and then mismatched.
    ///
    /// Row 0 and row 1 agree with their proposals, so the emitted sequence
    /// holds those proposals; row 2 draws something else, and that draw is what
    /// the block emits in its place.
    fn a_valid_block() -> BlockRecord {
        BlockRecord {
            anchor: 100,
            offered: 3,
            accepted: 2,
            emitted: 3,
            emitted_ids: vec![10, 11, 92],
            generated_start: 0,
            degraded: false,
            gate_truncated: false,
            gate_kept: 3,
            cancelled: false,
            elapsed_seconds: 0.0,
            // The window either side of the block: the anchor alone before, and
            // the anchor plus the three emitted tokens after, under a window of
            // eight so nothing has dropped out yet.
            history_before: vec![100],
            history_after: vec![100, 10, 11, 92],
            history_window: 8,
            input_tokens: vec![100, 10, 11, 12],
            rows: vec![
                RowRecord {
                    position: 0,
                    proposed: Some(10),
                    drawn: Some(10),
                    compared: true,
                },
                RowRecord {
                    position: 1,
                    proposed: Some(11),
                    drawn: Some(11),
                    compared: true,
                },
                RowRecord {
                    position: 2,
                    proposed: Some(12),
                    drawn: Some(92),
                    compared: true,
                },
            ],
            block_rows: 3,
            block_logits: Vec::new(),
            stop_at: None,
            replay_input: vec![100, 10, 11],
        }
    }

    /// A block where every proposal held and the bonus followed.
    fn a_valid_full_block() -> BlockRecord {
        BlockRecord {
            anchor: 100,
            offered: 2,
            accepted: 2,
            emitted: 3,
            emitted_ids: vec![10, 11, 13],
            gate_kept: 2,
            rows: vec![
                RowRecord {
                    position: 0,
                    proposed: Some(10),
                    drawn: Some(10),
                    compared: true,
                },
                RowRecord {
                    position: 1,
                    proposed: Some(11),
                    drawn: Some(11),
                    compared: true,
                },
                RowRecord {
                    position: 2,
                    proposed: None,
                    drawn: Some(13),
                    compared: false,
                },
            ],
            block_rows: 3,
            stop_at: None,
            history_before: Vec::new(),
            history_after: Vec::new(),
            history_window: 0,
            replay_input: Vec::new(),
            ..a_valid_block()
        }
    }

    #[test]
    fn a_record_this_module_builds_is_accepted() {
        validate_block(&a_valid_block()).expect("the fixture is valid");
        validate_block(&a_valid_full_block()).expect("the full fixture is valid");
    }

    #[test]
    fn a_rejected_proposal_that_reached_the_emitted_sequence_is_caught() {
        let mut block = a_valid_block();
        // The classic failure: the proposal, not the draw, got emitted.
        block.emitted_ids[2] = 12;
        let reason = validate_block(&block).expect_err("the substituted proposal was accepted");
        assert!(reason.contains("92"), "the reason names the draw: {reason}");
    }

    #[test]
    fn a_row_accepted_without_its_draw_agreeing_is_caught() {
        let mut block = a_valid_block();
        block.rows[1].drawn = Some(77);
        validate_block(&block).expect_err("an accepted row whose draw disagrees was accepted");
    }

    #[test]
    fn an_accepted_row_emitting_something_other_than_its_proposal_is_caught() {
        let mut block = a_valid_block();
        block.emitted_ids[1] = 99;
        validate_block(&block).expect_err("a wrong accepted token was accepted");
    }

    #[test]
    fn an_emitted_count_that_disagrees_with_the_ids_is_caught() {
        let mut block = a_valid_block();
        block.emitted = 7;
        validate_block(&block).expect_err("a wrong emitted count was accepted");
    }

    #[test]
    fn a_full_block_with_no_bonus_is_caught() {
        let mut block = a_valid_full_block();
        block.emitted_ids.pop();
        block.emitted = block.emitted_ids.len();
        let reason = validate_block(&block).expect_err("a full block with no bonus was accepted");
        assert!(!reason.is_empty());
    }

    #[test]
    fn a_bonus_that_is_not_the_final_draw_is_caught() {
        let mut block = a_valid_full_block();
        block.emitted_ids[2] = 55;
        let reason =
            validate_block(&block).expect_err("a bonus that is not the final draw was accepted");
        assert!(
            reason.contains("55"),
            "the reason names the bonus: {reason}"
        );
    }

    #[test]
    fn a_bonus_row_that_carries_a_proposal_is_caught() {
        let mut block = a_valid_full_block();
        block.rows[2].proposed = Some(14);
        validate_block(&block).expect_err("a bonus row with a proposal was accepted");
    }

    #[test]
    fn a_draw_after_a_stop_is_caught() {
        let mut block = a_valid_block();
        block.stop_at = Some(0);
        validate_block(&block).expect_err("draws after a stop were accepted");
    }

    #[test]
    fn a_replay_input_that_is_not_the_anchor_and_the_accepted_is_caught() {
        let mut block = a_valid_block();
        // The rejected proposal's token, replayed in place of the accepted one.
        block.replay_input = vec![100, 10, 12];
        let reason = validate_block(&block).expect_err("a wrong replay input was accepted");
        assert!(
            reason.contains("replay input"),
            "the reason names the replay: {reason}"
        );
    }

    #[test]
    fn a_replay_input_of_the_right_length_and_the_wrong_tokens_is_caught() {
        let mut block = a_valid_block();
        block.replay_input = vec![100, 12, 11];
        validate_block(&block).expect_err("a reordered replay input was accepted");
    }

    #[test]
    fn a_verified_block_with_no_rows_is_caught() {
        let mut block = a_valid_block();
        block.rows.clear();
        validate_block(&block).expect_err("a verified block with no rows was accepted");
    }

    #[test]
    fn a_degraded_round_that_carries_no_ids_is_caught() {
        // It emits one token and is counted for it, so a record naming none is
        // the half-truth the attribution check cannot see through.
        let mut block = a_valid_block();
        block.degraded = true;
        block.rows.clear();
        block.emitted_ids.clear();
        validate_block(&block).expect_err("a degraded round naming no token was accepted");
    }

    #[test]
    fn a_degraded_round_that_carries_more_than_one_id_is_caught() {
        let mut block = a_valid_block();
        block.degraded = true;
        block.rows.clear();
        block.emitted_ids.push(999);
        validate_block(&block).expect_err("a degraded round naming two tokens was accepted");
    }

    #[test]
    fn a_degraded_round_that_carries_exactly_its_one_token_is_accepted() {
        let mut block = a_valid_block();
        block.degraded = true;
        block.rows.clear();
        block.emitted = 1;
        block.emitted_ids = vec![block.emitted_ids[0]];
        validate_block(&block).expect("a degraded round carrying its one token is valid");
    }
}

/// The penalty window a block produced, checked against the one it was given.
///
/// The claim is exact rather than approximate: with a configured window of `n`,
/// the window after a block is the last `n` entries of the window before it
/// followed by the tokens the block emitted, in order. That holds because a push
/// appends and a full window drops from the front, and nothing else writes here.
///
/// An empty `before` window and an empty `after` window mean no history was
/// observed, and are not checked — a degraded round has no block to walk.
pub fn validate_history_window(block: &BlockRecord) -> Result<(), String> {
    if block.history_before.is_empty() && block.history_after.is_empty() {
        return Ok(());
    }
    if block.emitted_ids.is_empty() {
        return Err("a block with a recorded history emitted nothing".to_string());
    }
    let mut expected: Vec<u32> =
        Vec::with_capacity(block.history_before.len() + block.emitted_ids.len());
    expected.extend_from_slice(&block.history_before);
    expected.extend_from_slice(&block.emitted_ids);
    if block.history_window != usize::MAX && expected.len() > block.history_window {
        let drop = expected.len() - block.history_window;
        expected.drain(..drop);
    }
    if expected != block.history_after {
        return Err(format!(
            "the penalty window is {:?} where the previous window plus the \
             block's {} emitted tokens under a window of {} gives {:?}",
            block.history_after,
            block.emitted_ids.len(),
            block.history_window,
            expected
        ));
    }
    Ok(())
}

/// A run's forced rejections, checked for coverage and identity.
///
/// Three claims:
///
/// 1. Every requested position was **reached**. A position the walk never got
///    to means the requested rollback never ran, which is a failure naming that
///    position rather than a run with one fewer entry.
/// 2. The forced position names a block that actually exists, by **identity**:
///    the same anchor and the same offered count. An accepted count is not an
///    identity — two blocks can accept the same number and be different blocks.
/// 3. The replay input begins with that block's **anchor**, read from the block
///    rather than compared against itself.
///
/// More than one record per position is normal: the request stays live until a
/// block honours it, so every block dispatched in between records its own
/// attempt. Claim 1 asks whether any block ended at the position; the attempts
/// that did not are still in `run.unreached` for a test that wants them.
pub fn validate_forced(run: &Run, requested: &[usize]) -> Result<(), String> {
    if requested.is_empty() {
        return Err("no position was requested, so nothing was checked".to_string());
    }
    for position in requested {
        let attempts: Vec<&ForcedCheck> = run
            .forced
            .iter()
            .filter(|check| check.position == *position)
            .collect();
        if attempts.is_empty() {
            return Err(format!(
                "position {position} was requested but the run recorded no forced \
                 rejection for it, so the requested rollback never ran"
            ));
        }
        let Some(check) = attempts.iter().find(|check| check.reached) else {
            let last = attempts[attempts.len() - 1];
            return Err(format!(
                "position {position} was not reached: {} block(s) were dispatched \
                 while it was live and none ended there, the last at {} ({})",
                attempts.len(),
                last.verifier_position,
                last.actual
            ));
        };
        let block = run
            .blocks
            .iter()
            .find(|block| !block.degraded && block.accepted == check.accepted && block.offered > 0)
            .ok_or_else(|| {
                format!(
                    "the forced rejection at {position} accepted {}, and no \
                     verified block accepted that many",
                    check.accepted
                )
            })?;
        if check.replay_input.first().copied() != Some(block.anchor) {
            return Err(format!(
                "the replay input begins with {:?} where block anchor {} is what \
                 it must replay",
                check.replay_input.first(),
                block.anchor
            ));
        }
        if check.replay_input.len() != check.replay_rows {
            return Err(format!(
                "the forced rejection at {position} replays {} tokens in a row \
                 count of {}",
                check.replay_input.len(),
                check.replay_rows
            ));
        }
    }
    Ok(())
}

/// A run's lookup evidence, checked for a real hit.
///
/// A loop over the lookup sources passes when there are none, which proves
/// nothing about the window. So this requires at least one hit, that it offered
/// a nonzero number of tokens, and that the window recorded with the hit is the
/// one the run was configured with. A run whose only lookup outcome was a miss
/// is allowed to say so through [`Run::lookup_misses`], but it cannot pass here.
pub fn validate_lookup(observations: &RequestObservations) -> Result<(), String> {
    let (configured_window, configured_max) = observations
        .lookup_window
        .ok_or_else(|| "no lookup window was recorded, so there is nothing to check".to_string())?;
    let hits: Vec<&ProposalSource> = observations
        .sources
        .iter()
        .filter(|source| matches!(source, ProposalSource::Lookup { .. }))
        .collect();
    if hits.is_empty() {
        return Err(format!(
            "no lookup hit was recorded; the run asked {} time(s) and missed \
             every one",
            observations.lookup_misses
        ));
    }
    for source in hits {
        let ProposalSource::Lookup { tokens, window } = source else {
            unreachable!("filtered above");
        };
        if *tokens == 0 {
            return Err("a lookup hit offered no tokens, which is a miss".to_string());
        }
        if *tokens > configured_max {
            return Err(format!(
                "a lookup hit offered {tokens} tokens against a configured \
                 maximum of {configured_max}"
            ));
        }
        if *window != configured_window {
            return Err(format!(
                "a hit recorded window {window} where the run was configured \
                 with {configured_window}"
            ));
        }
    }
    Ok(())
}

/// The prefix cache's own telemetry, read as a reuse claim.
///
/// `reuse` is one entry per request **in request order**, so index 1 is the
/// second request of a run — the one that can hit what the first stored. Three
/// claims, in the order a caller needs them:
///
/// 1. There were **two** requests. A single request has nothing to reuse, so a
///    run that made one cannot evidence reuse however it was configured, and a
///    run that made none never reached the cache at all.
/// 2. The **second** request hit. Not "some request": the cold first one is
///    supposed to miss, and a run whose only hit is its own cold request has
///    shown nothing. Naming the index is what makes this stronger than a search
///    over the whole list.
/// 3. The hit **restored bytes**. A hit that restored nothing is the shape of
///    bug this exists to catch: the prefix was matched, and the run then did the
///    prefill again. `matched` alone cannot tell that apart, so it is not
///    accepted here.
///
/// Deliberately **not** claimed: that the answer changed, or that the stored
/// state was correct. Both are separate claims with separate evidence.
pub fn validate_reuse_hit(reuse: &[ReuseObservation]) -> Result<(), String> {
    if reuse.len() < 2 {
        return Err(format!(
            "a reuse claim needs a second request to reuse anything, but the run \
             recorded {} request(s) of telemetry",
            reuse.len()
        ));
    }
    let hot = &reuse[1];
    if !hot.hit {
        return Err(format!(
            "the second request reported no cache hit, so the run shows a cache that \
             is never read; the first request hit {}, matched {} token(s) and stored \
             {} token(s)",
            reuse[0].hit, reuse[0].matched, reuse[0].stored
        ));
    }
    if hot.restored == 0 {
        return Err(format!(
            "the second request reported a hit that restored nothing, so the prefix \
             was matched and then prefilled again; it matched {} token(s) and replayed {}",
            hot.matched, hot.replayed
        ));
    }
    Ok(())
}

/// Every token the response carries is accounted for exactly once.
///
/// Two named sources, and the claim is an equality rather than a floor:
///
/// 1. the **named ordinary rounds**, each of which dispatched nothing and
///    emitted exactly one token;
/// 2. **every record's** `emitted`, blocks and degraded rounds alike — a degraded
///    round emitted one token too, which is why degraded records are included here
///    rather than filtered out.
///
/// Every response token is produced by a round of the decode loop, the first
/// one included, so these two sources account for all of it. Two directions
/// matter and a floor catches only one. Too few means a token nobody claimed;
/// too many means one counted twice. A `>=` between the blocks' contribution
/// and the response catches neither — it is satisfied by both.
///
/// Records are additionally checked not to overlap and to stay inside the
/// response, and each one's ids are compared against the response's tokens **at
/// that record's position**.
///
/// # What the equality adds, since the range checks are not free
///
/// The bounds already imply `Σ record.emitted <= response.len()`: the records
/// are non-overlapping ranges inside `[0, response.len())`, so their lengths sum
/// to at most the length of the interval. A validator built only on that bound
/// would therefore never see a double count, and the review's point that
/// `a_token_claimed_twice_is_caught` did not construct one is correct.
///
/// The equality's own domain is everything **outside** the records:
///
/// - the **cross-source sum**. A token claimed by both a record and a named
///   ordinary round leaves every range check satisfied — the records do not
///   overlap each other — and only the sum sees it. That is the double claim,
///   constructed by `a_token_claimed_by_a_block_and_a_named_round_is_caught`.
/// - **counts that lie about their own records**. A record claiming two emitted
///   tokens while carrying one id balances every total and fails only on ids.
#[cfg(feature = "acceptance")]
pub fn validate_attribution(run: &Run, response: &[u32]) -> Result<(), String> {
    let response_tokens = response.len();
    let ordinary = run.fallback_rounds();
    let from_records: usize = run.blocks.iter().map(|block| block.emitted).sum();
    let claimed = ordinary + from_records;
    if claimed != response_tokens {
        return Err(format!(
            "a response of {response_tokens} tokens was accounted for as {ordinary} \
             named ordinary + {from_records} from {} records, \
             which is {} too many",
            run.blocks.len(),
            response_tokens.abs_diff(claimed)
        ));
    }

    let mut previous_end = 0usize;
    for block in &run.blocks {
        let start = block.generated_start;
        let end = start + block.emitted;
        if end > response_tokens {
            return Err(format!(
                "a record claims tokens {start}..{end} of a {response_tokens}-token \
                 response"
            ));
        }
        if start < previous_end {
            return Err(format!(
                "a record starting at {start} overlaps the previous block, which \
                 ended at {previous_end}: one token is claimed twice"
            ));
        }
        previous_end = end;
        // The totals can be right and the trace still be wrong: a record that
        // claims two tokens but carries one id balances every count above and
        // fails only here. Comparing ids is what makes "not more, not less" a
        // statement about the tokens rather than about the arithmetic.
        #[cfg(feature = "acceptance")]
        if block.emitted_ids.len() != block.emitted {
            return Err(format!(
                "a record claims {} emitted token(s) but carries {} id(s): the \
                 totals balance and the ids do not",
                block.emitted,
                block.emitted_ids.len()
            ));
        }
        #[cfg(feature = "acceptance")]
        if block.emitted_ids != response[start..end] {
            return Err(format!(
                "a record at {start} carries ids that are not the response's tokens \
                 at {start}..{end}"
            ));
        }
    }
    Ok(())
}

/// The policy's probe segment, read at its settle boundary.
///
/// Returns the observation **at the moment of first settlement**, which is the
/// one whose `rounds` is a probe count. [`spec::Enabler::observe`] increments
/// `rounds` before `decide` notices an already-settled policy, so an
/// end-of-request count includes every ordinary round that followed.
///
/// Four claims, each about something a final snapshot cannot see:
///
/// 1. Something was actually **attempted**: at least one round dispatched a
///    speculative round. Weight residency is not a probe — the weights
///    deliberately survive requests, so most rounds find them resident.
/// 2. The policy really **settled**, so there is a boundary to count at.
/// 3. There is a **real segment after the boundary**, at least one later
///    ordinary round. Continuation is the claim; a stream that ends at the
///    settlement never showed the request doing anything afterwards.
/// 4. An **off** settlement is final: no later round may dispatch a speculative
///    round. Weights that stay **resident** after an off decision are valid —
///    nothing releases them and nothing should — so residency past the boundary
///    is explicitly not a failure.
///
/// What is deliberately *not* claimed: that the probe counter grows past the
/// boundary. After an off settlement no sample need be offered, so the final
/// probe count normally **equals** the boundary count, and a fixture that
/// required growth would fail on a correct run.
pub fn validate_settled_probe(steps: &[PolicyStep]) -> Result<spec::PolicyObservation, String> {
    if steps.is_empty() {
        return Err("the policy was never asked about anything".to_string());
    }
    if !steps.iter().any(|step| step.attempted) {
        return Err(
            "no round dispatched a speculative round, so nothing was ever probed".to_string(),
        );
    }
    let settle = steps
        .iter()
        .position(|step| step.observation.settled)
        .ok_or_else(|| {
            "the policy never settled, so there is no boundary to count probes at".to_string()
        })?;
    let boundary = steps[settle].observation;
    if boundary.decision != spec::Decision::Off {
        return Ok(boundary);
    }
    let after = &steps[settle + 1..];
    if after.is_empty() {
        return Err(format!(
            "the policy settled off at round {} and the request ended there, so \
             nothing showed it continuing afterwards",
            boundary.rounds
        ));
    }
    for (offset, step) in after.iter().enumerate() {
        if step.attempted {
            return Err(format!(
                "the policy settled off having spent {} probe rounds, but round {} \
                 dispatched a speculative round, so speculation resumed after it \
                 was settled off",
                boundary.rounds,
                settle + offset + 1
            ));
        }
    }
    Ok(boundary)
}

/// The low-yield control reached every policy observation it was armed for.
///
/// A control that was armed and then silently not applied produces a run whose
/// yield came from the device after all, which is the failure this catches. The
/// count is per round, so requiring it to equal the number of observations is a
/// claim about coverage rather than a flag that merely fired once.
pub fn validate_low_yield_applied(applied: u32, steps: &[PolicyStep]) -> Result<(), String> {
    if applied == 0 {
        return Err(
            "the low-yield control was armed but never reached the consumer, so the \
             probe's yield came from the device rather than from the control"
                .to_string(),
        );
    }
    if applied as usize != steps.len() {
        return Err(format!(
            "the low-yield control reached {applied} of the {} policy observations",
            steps.len()
        ));
    }
    Ok(())
}

/// The bounded-probe cycle, checked against the bound it was configured with.
///
/// Pass the observation from the **settle boundary**, not a snapshot from the end
/// of the request. [`spec::Enabler::observe`] increments `rounds` before `decide`
/// notices an already-settled policy, so an end-of-request `rounds` counts every
/// ordinary enabled round after the probe as well and is not a probe count at all.
/// At the settle boundary `rounds` is exactly the number of probes that led to
/// the decision, which is what the bound is about.
///
/// The rule for an **unsettled** policy is a schedule, not a sample count.
/// `spec::Policy::decide` may reach `minimum_samples` between two scheduled
/// rounds and legitimately stay `Probing` until the next one; only on a scheduled
/// round was it entitled to decide, so only there is remaining unsettled a
/// contradiction. Rejecting the unscheduled case rejects a state the production
/// policy produces on purpose.
pub fn validate_policy_probe(policy: &spec::PolicyObservation) -> Result<(), String> {
    if policy.configured_probe_rounds == 0 {
        return Err("the policy was configured with no probe bound".to_string());
    }
    // Checked before the modulo below, which would otherwise divide by zero.
    if policy.probe_interval == 0 {
        return Err(
            "the policy was configured with a zero probe interval, so no round is \
             ever scheduled and it can never decide"
                .to_string(),
        );
    }
    if policy.rounds > policy.configured_probe_rounds {
        return Err(format!(
            "the policy spent {} probe rounds against a bound of {}",
            policy.rounds, policy.configured_probe_rounds
        ));
    }
    if policy.settled {
        // Settling at or before the bound is the intended outcome, and settling
        // exactly at the bound is how a policy that never cleared the margin
        // finishes. The rounds after this point are ordinary enabled work and are
        // not counted here.
        return Ok(());
    }
    // Unsettled. Passing the minimum sample count only decides the question on a
    // **scheduled** round.
    let scheduled = policy.rounds.is_multiple_of(policy.probe_interval);
    if scheduled && (policy.samples as u32) >= policy.configured_min_samples {
        return Err(format!(
            "the policy reached {} samples on scheduled round {}, met its minimum \
             of {}, and has not settled: a scheduled round is where it decides",
            policy.samples, policy.rounds, policy.configured_min_samples
        ));
    }
    Ok(())
}

#[cfg(test)]
mod predicate_controls {
    //! One control per new predicate, each starting from a record it accepts and
    //! corrupting exactly one field. A predicate that has never rejected a wrong
    //! record is not evidence of anything.

    use super::*;

    fn a_run() -> Run {
        Run {
            blocks: vec![BlockRecord {
                anchor: 500,
                offered: 4,
                accepted: 1,
                emitted: 2,
                emitted_ids: vec![10, 20],
                degraded: false,
                gate_truncated: false,
                gate_kept: 4,
                cancelled: false,
                elapsed_seconds: 0.0,
                rows: vec![
                    RowRecord {
                        position: 0,
                        proposed: Some(10),
                        drawn: Some(10),
                        compared: true,
                    },
                    RowRecord {
                        position: 1,
                        proposed: Some(11),
                        drawn: Some(20),
                        compared: true,
                    },
                ],
                block_rows: 2,
                block_logits: Vec::new(),
                stop_at: None,
                input_tokens: vec![500, 10, 11],
                history_before: vec![500],
                history_after: vec![500, 10, 20],
                history_window: 8,
                replay_input: vec![500, 10],
                generated_start: 0,
            }],
            reject_hits: 1,
            cancel_hits: 0,
            forced: vec![ForcedCheck {
                position: 1,
                injected: true,
                reached: true,
                verifier_position: 1,
                accepted: 1,
                replay_rows: 2,
                replay_input: vec![500, 10],
                actual: "position 1 was forced to reject".to_string(),
            }],
            unreached: Vec::new(),
            moments: RollbackMoments::default(),
            observations: RequestObservations::default(),
        }
    }

    fn an_observation() -> RequestObservations {
        RequestObservations {
            lookup_window: Some((256, 8)),
            sources: vec![ProposalSource::Lookup {
                tokens: 5,
                window: 256,
            }],
            lookup_misses: 1,
            ..RequestObservations::default()
        }
    }

    fn a_policy() -> spec::PolicyObservation {
        spec::PolicyObservation {
            decision: spec::Decision::Off,
            settled: true,
            rounds: 8,
            configured_probe_rounds: 8,
            configured_min_samples: 4,
            samples: 8,
            probe_interval: 2,
        }
    }

    #[test]
    fn the_fixtures_these_controls_start_from_are_accepted() {
        validate_history_window(&a_run().blocks[0]).expect("the window fixture is valid");
        validate_forced(&a_run(), &[1]).expect("the forced fixture is valid");
        validate_lookup(&an_observation()).expect("the lookup fixture is valid");
        validate_policy_probe(&a_policy()).expect("the policy fixture is valid");
    }

    // --- history window ----------------------------------------------------

    #[test]
    fn a_window_that_dropped_a_token_it_should_have_kept_is_caught() {
        let mut run = a_run();
        // The block emitted two tokens and the window kept only one of them.
        run.blocks[0].history_after = vec![500, 20];
        validate_history_window(&run.blocks[0])
            .expect_err("a window that lost an emitted token was accepted");
    }

    #[test]
    fn a_window_that_kept_a_token_the_block_never_emitted_is_caught() {
        let mut run = a_run();
        run.blocks[0].history_after = vec![500, 10, 20, 99];
        validate_history_window(&run.blocks[0])
            .expect_err("a window holding an un-emitted token was accepted");
    }

    #[test]
    fn a_window_beyond_the_configured_length_is_caught() {
        let mut run = a_run();
        // A window of two would have dropped the anchor; four says it did not.
        run.blocks[0].history_window = 2;
        validate_history_window(&run.blocks[0])
            .expect_err("a window that ignored its own limit was accepted");
    }

    // --- forced coverage ---------------------------------------------------

    #[test]
    fn a_requested_position_with_no_record_is_caught() {
        validate_forced(&a_run(), &[1, 3])
            .expect_err("a requested position with no forced record was accepted");
    }

    #[test]
    fn a_forced_position_that_was_never_reached_is_caught() {
        let mut run = a_run();
        run.forced[0].reached = false;
        validate_forced(&run, &[1]).expect_err("an unreached position was accepted");
    }

    #[test]
    fn a_replay_input_that_does_not_start_at_the_blocks_anchor_is_caught() {
        let mut run = a_run();
        // The right length and the wrong first token: the shape a self
        // comparison would have passed.
        run.forced[0].replay_input = vec![999, 10];
        let reason = validate_forced(&run, &[1]).expect_err("a wrong anchor was accepted");
        assert!(
            reason.contains("anchor"),
            "the reason names the anchor: {reason}"
        );
    }

    #[test]
    fn a_replay_input_whose_length_disagrees_with_its_row_count_is_caught() {
        let mut run = a_run();
        run.forced[0].replay_input.pop();
        validate_forced(&run, &[1]).expect_err("a wrong replay length was accepted");
    }

    #[test]
    fn requesting_nothing_is_caught() {
        validate_forced(&a_run(), &[]).expect_err("an empty request was accepted");
    }

    // --- lookup ------------------------------------------------------------

    #[test]
    fn a_run_with_no_lookup_hit_is_caught() {
        let mut observations = an_observation();
        observations.sources.clear();
        observations.lookup_misses = 7;
        let reason = validate_lookup(&observations).expect_err("a run with no hit was accepted");
        assert!(
            reason.contains("7"),
            "the reason counts the misses: {reason}"
        );
    }

    #[test]
    fn a_lookup_hit_that_offered_nothing_is_caught() {
        let mut observations = an_observation();
        observations.sources = vec![ProposalSource::Lookup {
            tokens: 0,
            window: 256,
        }];
        validate_lookup(&observations).expect_err("an empty hit was accepted");
    }

    #[test]
    fn a_lookup_hit_over_the_configured_maximum_is_caught() {
        let mut observations = an_observation();
        observations.sources = vec![ProposalSource::Lookup {
            tokens: 9,
            window: 256,
        }];
        validate_lookup(&observations).expect_err("an over-long offer was accepted");
    }

    #[test]
    fn a_hit_recorded_against_a_different_window_is_caught() {
        let mut observations = an_observation();
        observations.sources = vec![ProposalSource::Lookup {
            tokens: 5,
            window: 64,
        }];
        validate_lookup(&observations).expect_err("a window mismatch was accepted");
    }

    #[test]
    fn a_run_with_no_recorded_window_is_caught() {
        let mut observations = an_observation();
        observations.lookup_window = None;
        validate_lookup(&observations).expect_err("an unconfigured lookup was accepted");
    }

    // --- forced draw -------------------------------------------------------

    #[test]
    fn a_forced_position_is_only_handed_over_when_a_row_drew_for_it() {
        assert_eq!(
            forced_for_verifier(Some(3), true),
            Some(3),
            "a block that drew for the position may claim it"
        );
        // The forgery: the block did not draw for the position, so whatever the
        // verifier returns about it is the honest natural answer.
        assert_eq!(
            forced_for_verifier(Some(3), false),
            None,
            "a block that never drew for the position must not claim it"
        );
        // And nothing to claim in the first place.
        assert_eq!(forced_for_verifier(None, true), None);
    }

    #[test]
    fn a_degraded_round_records_the_token_its_ordinary_decode_produced() {
        let _serialized = ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        let arm = Arm::trace();
        let handle = begin_block(5, 0);
        note_degraded(handle);
        note_degraded_token(handle, 77);
        let run = arm.take();
        {
            let block = &run.blocks[0];
            assert!(block.degraded, "the round is still a degraded one");
            assert_eq!(block.emitted, 1, "and it still counts one token");
            assert_eq!(
                block.emitted_ids,
                vec![77],
                "a record that counts a token in the totals owes that token's id \
                 too, or it cannot be compared with the response"
            );
        }
    }

    /// Run `body` with the armed-test mutex held, so two armed runs cannot share
    /// the process-global injectors, and disarm whatever the body leaves behind.
    ///
    /// The mutex is held across `body` on purpose, and a panic inside it poisons
    /// the mutex for every later armed test rather than only its own — which is
    /// the right failure mode: the second symptom is "the suite is unusable",
    /// not "one unrelated assertion flipped".
    /// Arm inside the lock, never before it.
    ///
    /// The lock is taken first and the `Arm` is built second. Passing an already
    /// built `Arm` in — which reads like the tidier signature — evaluates the
    /// argument before the body, so the trace is armed while another armed test
    /// still holds the mutex, and the second arm panics for a reason that has
    /// nothing to do with either test.
    fn while_armed<R>(reject_at: Option<usize>, body: impl FnOnce() -> R) -> R {
        let _serialized = ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        let arm = Arm::armed(reject_at, None);
        let result = body();
        drop(arm);
        result
    }

    /// Run `body` with a forced position armed at `at`.
    fn with_forced_draw<R>(at: usize, body: impl FnOnce() -> R) -> R {
        while_armed(Some(at), body)
    }

    /// An end-token set that does not exist, for the rows that must draw their
    /// proposal regardless.
    fn no_eos() -> BTreeSet<u32> {
        BTreeSet::new()
    }

    /// The forced draw for `row`, or `None`.
    ///
    /// The armed position is threaded in explicitly rather than read inside, so
    /// a control that pins a decision is pinning the same call the decode loop
    /// makes rather than a shape of it.
    fn draw_forced(row: usize, proposal: Option<u32>, eos: &BTreeSet<u32>) -> Option<ForcedDraw> {
        forced_draw(forced_mismatch(), row, proposal, eos)
    }

    #[test]
    fn nothing_is_injected_when_no_position_was_asked_for() {
        // An armed run that asked for no rejection: the shape of every ordinary
        // acceptance test, and the one that must pay nothing for this control.
        while_armed(None, || {
            for row in 0..4 {
                assert_eq!(
                    draw_forced(row, Some(100 + row as u32), &no_eos()),
                    None,
                    "row {row} drew a token nobody asked it to draw"
                );
            }
        });
    }

    #[test]
    fn the_rows_before_a_forced_position_draw_their_own_proposals() {
        // The half the control was missing. Without it a run whose first row
        // disagreed naturally stopped before the position it was asked about,
        // and the contract was reported unreached for a reason that had nothing
        // to do with it.
        //
        // The `injected` flag is asserted alongside the token: a row that only
        // drew its proposal to *reach* the position has not injected anything,
        // and a carrier that reported it as such would let the verifier be handed
        // a position it never drew a replacement on.
        with_forced_draw(2, || {
            assert_eq!(
                draw_forced(0, Some(11), &no_eos()),
                Some(ForcedDraw {
                    position: 2,
                    token: 11,
                    injected: false
                }),
                "row 0 draws its proposal, so the block can reach the forced row"
            );
            assert_eq!(
                draw_forced(1, Some(12), &no_eos()),
                Some(ForcedDraw {
                    position: 2,
                    token: 12,
                    injected: false
                })
            );
        });
    }

    #[test]
    fn no_draw_outlives_the_forced_position() {
        with_forced_draw(2, || {
            assert_eq!(
                draw_forced(3, Some(14), &no_eos()),
                None,
                "a row past the forced position draws naturally"
            );
            assert_eq!(
                draw_forced(2, None, &no_eos()),
                None,
                "a row with no proposal has nothing to inject"
            );
        });
    }

    /// The forced row must draw something the verifier can disagree with, and
    /// that something must never be an end token.
    ///
    /// The end-token half is the whole of F4. An injected end token ends the
    /// block before the verifier rules, and if the natural draw that follows then
    /// agrees with the proposal the verifier still reports a forced hit — which
    /// disarms the control on a position nobody ever exercised.
    #[test]
    fn the_forced_row_never_draws_an_end_token() {
        // A small vocabulary, walked to the ends, with the proposal placed so
        // that its immediate successor *is* an end token in one case and is not
        // in the other. Both must produce a usable disagreement.
        let eos: BTreeSet<u32> = [14u32, 15, 16].into_iter().collect();
        with_forced_draw(2, || {
            // 13's successor is 14, an end token: the walk must step over it.
            let forced = draw_forced(2, Some(13), &eos).expect("a disagreement exists");
            assert_ne!(forced.token, 13, "the forced row must disagree");
            assert!(
                !eos.contains(&forced.token),
                "the forced row drew end token {}, which ends the block for \
                 the wrong reason",
                forced.token
            );
            assert_eq!(
                forced.token, 17,
                "it steps over 14 and 15 to the first usable id"
            );
            assert!(
                forced.injected,
                "and this row is the one that drew on the position's behalf"
            );

            // A proposal with no end token after it at all.
            //
            // The whole carrier, as the other two rewritten controls compare
            // it. A token alone would not say which position the decision was
            // taken against, nor whether this row drew on it — so a carrier
            // that reported the right token with the wrong metadata would pass
            // an assertion that only looked at the token.
            assert_eq!(
                draw_forced(2, Some(17), &eos),
                Some(ForcedDraw {
                    position: 2,
                    token: 18,
                    injected: true
                }),
                "an ordinary proposal disagrees with its plain successor, and the \
                 decision carries the position it was taken against and the fact \
                 that this row drew on it"
            );
        });
    }

    #[test]
    fn a_different_from_never_returns_its_argument_or_an_end_token() {
        let eos: BTreeSet<u32> = [1u32, 2, u32::MAX].into_iter().collect();
        for token in [0u32, 1, 2, 3, 7, u32::MAX - 1, u32::MAX] {
            let forced = different_from(token, &eos)
                .unwrap_or_else(|| panic!("{token} must have a usable disagreement"));
            assert_ne!(forced, token, "{token} must not be its own disagreement");
            assert!(
                !eos.contains(&forced),
                "{forced} is an end token and must not be the disagreement for {token}"
            );
        }
    }

    /// A usable disagreement exists across the end-token sets and proposals a
    /// real target can have.
    ///
    /// The walk steps over end tokens until it reaches one that differs from the
    /// proposal, so it can only fail when **no** id is both. What this pins is a
    /// **sample**, not a sweep: end-token sets of size 0, 1, 2, 3, 17 and 64 —
    /// the empty set, a lone end token, and two runs long enough to force more
    /// than one step — against proposals at 0, 1, 13, the set's own size, and
    /// both ends of the `u32` range. Those last two are the shapes a naive
    /// `wrapping_add` gets wrong: the proposal at the top of the range, whose
    /// successor wraps to zero, and a proposal sitting inside a run of end
    /// tokens. It is six sizes, not every size up to 64.
    #[test]
    fn a_disagreement_exists_for_any_end_token_set_a_target_can_have() {
        for size in [0usize, 1, 2, 3, 17, 64] {
            let eos: BTreeSet<u32> = (0..size as u32).collect();
            for token in [0u32, 1, 13, size as u32, u32::MAX - 1, u32::MAX] {
                let forced = different_from(token, &eos).unwrap_or_else(|| {
                    panic!("{token} with {size} end token(s) must have a disagreement")
                });
                assert_ne!(forced, token, "{token} must not be its own disagreement");
                assert!(
                    !eos.contains(&forced),
                    "{forced} is an end token, and must not be the disagreement for \
                     {token} with {size} end token(s)"
                );
            }
        }
    }

    /// The end token the naive rule would have picked, which is the shape codex
    /// described: `wrapping_add(1)` landing exactly on an end id.
    #[test]
    fn the_naive_disagreement_is_the_one_that_forges_a_hit() {
        // This is not a property of the code; it is the defect, pinned so the
        // reason for the walk is legible from the test suite alone.
        let eos: BTreeSet<u32> = [14u32].into_iter().collect();
        assert_eq!(
            13u32.wrapping_add(1),
            14,
            "the naive rule lands on an end token"
        );
        assert_eq!(
            different_from(13, &eos),
            Some(15),
            "and the walk steps over it"
        );
    }

    // --- attribution -------------------------------------------------------

    /// A response of 4 ids: two block tokens first, then two named ordinary
    /// rounds, with the block laid down at the position the loop would give
    /// the run's first round.
    fn an_attributed_run() -> Run {
        let mut run = a_run();
        run.blocks[0].emitted = 2;
        run.blocks[0].emitted_ids = vec![10, 20];
        run.blocks[0].generated_start = 0;
        run.observations.fallback_rounds =
            vec![FallbackReason::NotEligible, FallbackReason::NoProposalRoom];
        run
    }

    /// The response those four tokens are, at the positions the records claim.
    fn an_attributed_response() -> Vec<u32> {
        vec![10, 20, 8, 9]
    }

    #[test]
    fn the_attribution_fixture_these_controls_start_from_is_accepted() {
        validate_attribution(&an_attributed_run(), &an_attributed_response())
            .expect("the attribution fixture is valid");
    }

    #[test]
    fn a_token_nobody_claimed_is_caught() {
        // One more response token than the trace accounts for: the miss.
        let mut response = an_attributed_response();
        response.push(99);
        let reason = validate_attribution(&an_attributed_run(), &response)
            .expect_err("an unclaimed token was accepted");
        assert!(
            reason.contains("too many"),
            "the reason says which direction it went wrong: {reason}"
        );
    }

    /// **The double claim.** One response token is claimed twice: once by a block
    /// record and once by a named ordinary round.
    ///
    /// Every range check still passes — the records do not overlap each other,
    /// and the one record here is inside the response — so a validator built on
    /// bounds alone would accept this. That is what makes it the control the old
    /// one was not: the previous version shortened the response by one, which is
    /// the same arithmetic as the miss above under a different name, and never
    /// had two owners of a single token.
    #[test]
    fn a_token_claimed_by_a_block_and_a_named_round_is_caught() {
        let mut run = an_attributed_run();
        // One record emitting one token at position 0, plus one named ordinary
        // round — and a response of one token. Both claim it.
        run.blocks[0].emitted = 1;
        run.blocks[0].emitted_ids = vec![42];
        run.blocks[0].generated_start = 0;
        run.observations.fallback_rounds = vec![FallbackReason::NotEligible];
        let response = vec![42u32];

        // The shape a bounds-only validator cannot see: the record is in range,
        // nothing overlaps, and two sources claim the one token.
        assert_eq!(run.blocks[0].generated_start + run.blocks[0].emitted, 1);
        assert_eq!(run.fallback_rounds(), 1);
        validate_attribution(&run, &response)
            .expect_err("one token claimed by a block and a named round was accepted");
    }

    #[test]
    fn a_record_claiming_more_tokens_than_it_carries_ids_is_caught() {
        // The totals balance: two emitted, two of response. The ids do not.
        let mut run = an_attributed_run();
        run.blocks[0].emitted = 2;
        run.blocks[0].emitted_ids = vec![10];
        let reason = validate_attribution(&run, &an_attributed_response())
            .expect_err("a record that lied about its own ids was accepted");
        assert!(
            reason.contains("id"),
            "the reason names the ids rather than the arithmetic: {reason}"
        );
    }

    #[test]
    fn a_record_carrying_another_records_tokens_is_caught() {
        // Right count, right position, wrong tokens: the ids are another round's.
        let mut run = an_attributed_run();
        run.blocks[0].emitted_ids = vec![10, 21];
        validate_attribution(&run, &an_attributed_response())
            .expect_err("a record carrying the wrong ids was accepted");
    }

    #[test]
    fn two_records_claiming_one_range_are_caught() {
        let mut run = an_attributed_run();
        let mut second = run.blocks[0].clone();
        // Overlapping, and the totals still add up: the two records claim tokens
        // 1..3 between them and leave 3..4 unclaimed, which is the same number of
        // tokens. Only the overlap check can see this, which is why it is not
        // redundant with the totals.
        second.generated_start = 0;
        run.blocks.push(second);
        assert_eq!(
            run.fallback_rounds() + run.blocks.iter().map(|block| block.emitted).sum::<usize>(),
            6,
            "the fixture must balance, or the totals fail first and the overlap is \
             never reached"
        );
        let mut response = an_attributed_response();
        response.push(10);
        response.push(20);
        validate_attribution(&run, &response)
            .expect_err("two records claiming one range were accepted");
    }

    #[test]
    fn a_record_reaching_past_the_response_is_caught() {
        let mut run = an_attributed_run();
        run.blocks[0].generated_start = 4;
        run.blocks[0].emitted = 3;
        let mut response = an_attributed_response();
        response.push(8);
        response.push(9);
        validate_attribution(&run, &response)
            .expect_err("a record reaching past the response was accepted");
    }

    // --- reuse hit ---------------------------------------------------------

    /// A cold first request and a hot second one that reused real state.
    fn a_reuse_pair() -> Vec<ReuseObservation> {
        vec![
            ReuseObservation {
                matched: 0,
                restored: 0,
                replayed: 0,
                // The cold request is expected to store what the hot one reads.
                hit: false,
                stored: 900,
            },
            ReuseObservation {
                matched: 900,
                restored: 900,
                replayed: 900,
                hit: true,
                stored: 4,
            },
        ]
    }

    #[test]
    fn the_reuse_fixture_these_controls_start_from_is_accepted() {
        validate_reuse_hit(&a_reuse_pair()).expect("the reuse fixture is valid");
    }

    #[test]
    fn a_run_that_made_one_request_cannot_evidence_reuse() {
        validate_reuse_hit(&a_reuse_pair()[..1])
            .expect_err("a single request was accepted as a reuse claim");
        validate_reuse_hit(&[]).expect_err("a run that never reached the cache was accepted");
    }

    #[test]
    fn a_second_request_that_never_hit_is_caught() {
        let mut reuse = a_reuse_pair();
        reuse[1].hit = false;
        reuse[1].matched = 0;
        reuse[1].restored = 0;
        let reason =
            validate_reuse_hit(&reuse).expect_err("a run whose second request missed was accepted");
        assert!(
            reason.contains("900"),
            "the reason names what the first request stored: {reason}"
        );
    }

    #[test]
    fn a_hit_that_restored_nothing_is_caught() {
        let mut reuse = a_reuse_pair();
        // Matched the prefix, replayed it, and restored nothing: the shape of
        // a run that prefilled anyway.
        reuse[1].restored = 0;
        reuse[1].matched = 900;
        reuse[1].replayed = 900;
        let reason =
            validate_reuse_hit(&reuse).expect_err("a hit that restored nothing was accepted");
        assert!(
            reason.contains("restored nothing"),
            "the reason names the empty restore: {reason}"
        );
    }

    #[test]
    fn only_the_cold_request_hitting_is_not_a_reuse_claim() {
        // The weakening this validator exists to prevent: a search over the whole
        // list would find this hit and call the run a reuse claim, because the
        // first request genuinely did read something — something it had stored
        // earlier in the same session, before the arm this run covers.
        let mut reuse = a_reuse_pair();
        reuse[0].hit = true;
        reuse[0].matched = 4;
        reuse[0].restored = 4;
        reuse[1].hit = false;
        reuse[1].matched = 0;
        reuse[1].restored = 0;
        reuse[1].replayed = 0;
        validate_reuse_hit(&reuse)
            .expect_err("a run that only hit on its own cold request was accepted");
    }

    #[test]
    fn a_hit_on_a_later_request_does_not_speak_for_the_second_one() {
        // Three requests: the second missed, the third hit. The second is the
        // one the contract is about.
        let mut reuse = a_reuse_pair();
        reuse[1].hit = false;
        reuse[1].restored = 0;
        reuse[1].matched = 0;
        reuse.push(ReuseObservation {
            matched: 12,
            restored: 12,
            replayed: 12,
            hit: true,
            stored: 0,
        });
        validate_reuse_hit(&reuse).expect_err("a miss on the second request was accepted");
    }

    // --- fallback rounds ---------------------------------------------------

    #[test]
    fn an_ordinary_round_is_counted_by_reason_and_is_not_a_degraded_record() {
        let mut run = a_run();
        run.observations.fallback_rounds = vec![
            FallbackReason::NotEligible,
            FallbackReason::NotEligible,
            FallbackReason::NoProposalRoom,
        ];
        assert_eq!(run.fallback_rounds(), 3);
        assert_eq!(run.fallback_rounds_by(FallbackReason::NotEligible), 2);
        assert_eq!(run.fallback_rounds_by(FallbackReason::NoProposalRoom), 1);
        // The claim these counts exist to support: the ordinary rounds are not
        // blocks that failed. A run that reported the budget-truncated round as
        // degraded would be claiming a block forward it never made.
        assert_eq!(
            run.degraded_rounds(),
            0,
            "a named ordinary round must not also appear as a degraded block"
        );
    }

    #[test]
    fn the_two_reasons_are_reported_in_words_and_tell_each_other_apart() {
        // A reason a fixture cannot read is not a name. Distinct wording matters
        // for the same reason the enum does: a trace that printed the same text
        // for both would be as unreadable as an unnamed round.
        assert_ne!(
            FallbackReason::NotEligible.to_string(),
            FallbackReason::NoProposalRoom.to_string()
        );
        assert!(
            FallbackReason::NoProposalRoom
                .to_string()
                .contains("budget"),
            "the budget reason says so: {}",
            FallbackReason::NoProposalRoom
        );
        assert!(
            FallbackReason::NotEligible
                .to_string()
                .contains("dispatched"),
            "the ineligible reason says nothing was dispatched: {}",
            FallbackReason::NotEligible
        );
    }

    #[test]
    fn a_run_with_no_ordinary_round_reports_none() {
        let run = a_run();
        assert_eq!(run.fallback_rounds(), 0);
        assert_eq!(run.fallback_rounds_by(FallbackReason::NotEligible), 0);
    }

    // --- policy probe ------------------------------------------------------

    #[test]
    fn a_probe_past_its_bound_is_caught() {
        let mut policy = a_policy();
        policy.rounds = 9;
        policy.settled = false;
        validate_policy_probe(&policy).expect_err("an over-long probe was accepted");
    }

    #[test]
    fn a_policy_with_no_bound_is_caught() {
        let mut policy = a_policy();
        policy.configured_probe_rounds = 0;
        validate_policy_probe(&policy).expect_err("an unbounded probe was accepted");
    }

    #[test]
    fn a_policy_with_no_scheduled_round_is_caught() {
        let mut policy = a_policy();
        policy.probe_interval = 0;
        validate_policy_probe(&policy)
            .expect_err("a policy that can never schedule a decision was accepted");
    }

    /// The control that the previous validator failed.
    ///
    /// `probe_interval` is 2 and the minimum is 4 samples. On round 3 the policy
    /// has passed its minimum sample count, but 3 is not a multiple of 2, so
    /// `Policy::decide` has no round on which to decide and `Probing` is the
    /// correct answer. The previous validator rejected this state on the sample
    /// count alone, so it rejected a state the production policy produces on
    /// purpose — and rejected every one of them, between each scheduled round.
    #[test]
    fn a_policy_probing_between_scheduled_rounds_is_accepted() {
        let mut policy = a_policy();
        policy.settled = false;
        policy.decision = spec::Decision::Probing;
        policy.rounds = 3;
        assert_eq!(3 % policy.probe_interval, 1, "round 3 is not scheduled");
        assert!(
            policy.samples as u32 >= policy.configured_min_samples,
            "this control is only about the sample count being met"
        );
        validate_policy_probe(&policy)
            .expect("reaching the minimum between scheduled rounds is legitimate");
    }

    #[test]
    fn a_policy_still_probing_on_a_scheduled_round_is_caught() {
        let mut policy = a_policy();
        policy.settled = false;
        policy.decision = spec::Decision::Probing;
        policy.rounds = 4;
        assert_eq!(4 % policy.probe_interval, 0, "round 4 is scheduled");
        validate_policy_probe(&policy)
            .expect_err("a policy passed its minimum on a scheduled round must decide");
    }

    /// A probe that never settles, still inside its bound.
    ///
    /// The bounded-probe contract is that it settles rather than that it stops
    /// early, so an unsettled observation at the bound has spent everything it
    /// was given and still has not decided.
    #[test]
    fn a_probe_that_spends_its_bound_without_settling_is_caught() {
        let mut policy = a_policy();
        policy.settled = false;
        policy.decision = spec::Decision::Probing;
        policy.rounds = policy.configured_probe_rounds;
        validate_policy_probe(&policy)
            .expect_err("a probe that spent its whole bound without settling was accepted");
    }

    /// Settling exactly at the bound, off, after verified probe blocks.
    ///
    /// The decision and the block count are read from one run rather than from two
    /// separate assertions: a policy may legitimately probe, verify blocks, find
    /// the yield did not clear the margin, and settle off at its bound.
    #[test]
    fn a_probe_that_settles_off_at_its_bound_is_accepted() {
        let mut policy = a_policy();
        policy.settled = true;
        policy.decision = spec::Decision::Off;
        policy.rounds = policy.configured_probe_rounds;
        validate_policy_probe(&policy).expect("settling off at the bound is the intended outcome");
    }

    // --- settle boundary ---------------------------------------------------

    /// A round's passage through the policy, for the settle-boundary controls.
    ///
    /// `attempted` and `weights_loaded` are separate parameters because the whole
    /// point of the repair is that they come apart.
    fn step(
        rounds: u32,
        samples: usize,
        attempted: bool,
        settled: bool,
        decision: spec::Decision,
    ) -> PolicyStep {
        PolicyStep {
            observation: spec::PolicyObservation {
                decision,
                settled,
                rounds,
                configured_probe_rounds: 8,
                configured_min_samples: 4,
                samples,
                probe_interval: 2,
            },
            attempted,
            // The weights are never released, so a loaded drafter persists past
            // the settlement in every stream here.
            weights_loaded: true,
            outcome: if !attempted {
                AttemptOutcome::NotAttempted
            } else {
                AttemptOutcome::Verified
            },
        }
    }

    /// The stream a low-yield run produces: baseline rounds, probe rounds, a
    /// settle off, then ordinary work with the weights still resident.
    ///
    /// The counter **stops** at the boundary. After settling off no round offers a
    /// sample, so `observe` does not increment `rounds`, and the final count equals
    /// the probe count. Only an **on** settlement keeps it growing.
    fn low_yield_stream() -> Vec<PolicyStep> {
        vec![
            step(0, 0, false, false, spec::Decision::Probing),
            step(1, 1, true, false, spec::Decision::Probing),
            step(2, 2, true, false, spec::Decision::Probing),
            step(3, 2, true, false, spec::Decision::Probing),
            step(4, 3, true, true, spec::Decision::Off),
            step(4, 4, false, true, spec::Decision::Off),
            step(4, 5, false, true, spec::Decision::Off),
        ]
    }

    /// The probe count is the settle boundary's.
    ///
    /// After an off settlement no sample need be offered, so the counter stops at
    /// the boundary. Reading the final count would work here only by accident, and
    /// would be wrong for an **on** settlement, where the drafter stays loaded and
    /// every later round keeps counting.
    #[test]
    fn the_probe_count_is_read_at_the_settle_boundary_not_at_the_end() {
        let steps = low_yield_stream();
        let boundary = validate_settled_probe(&steps).expect("the stream settles off");
        assert_eq!(boundary.rounds, 4, "the probe ended at round four");
        assert_eq!(
            steps
                .last()
                .expect("the stream is nonempty")
                .observation
                .rounds,
            4,
            "after settling off no sample is offered, so the count stops"
        );
        validate_policy_probe(&boundary).expect("the boundary is inside the bound");
    }

    #[test]
    fn a_policy_that_never_settled_is_caught() {
        let steps = vec![
            step(0, 0, false, false, spec::Decision::Probing),
            step(1, 1, true, false, spec::Decision::Probing),
        ];
        validate_settled_probe(&steps).expect_err("a stream with no settle boundary was accepted");
    }

    #[test]
    fn a_policy_that_never_probed_is_caught() {
        let steps = vec![
            step(0, 0, false, false, spec::Decision::Probing),
            step(1, 1, false, false, spec::Decision::Probing),
            step(2, 2, false, true, spec::Decision::Off),
        ];
        validate_settled_probe(&steps).expect_err("a stream with no attempted round was accepted");
    }

    #[test]
    fn an_empty_stream_is_caught() {
        validate_settled_probe(&[]).expect_err("an empty stream was accepted");
    }

    #[test]
    fn speculation_resuming_after_settling_off_is_caught() {
        let mut steps = low_yield_stream();
        steps.push(step(5, 4, true, true, spec::Decision::Off));
        validate_settled_probe(&steps)
            .expect_err("a dispatched speculative round after settling off was accepted");
    }

    #[test]
    fn a_request_that_ended_at_the_settlement_is_caught() {
        // Truncated just after the boundary: no continuation at all.
        let steps = low_yield_stream()[..5].to_vec();
        validate_settled_probe(&steps)
            .expect_err("a stream with nothing after the settlement was accepted");
    }

    /// The control for the residency bug itself.
    ///
    /// The old validator read `probed`, and the old consumer set it from
    /// `self.speculator.is_some()`. This stream is what that produced: **every**
    /// round after the off settlement reports a probe, purely because the weights
    /// were still resident. A validator that reads residency accepts it; one that
    /// reads the dispatch boundary rejects it.
    #[test]
    fn residency_alone_after_settling_off_is_not_a_probe() {
        let steps: Vec<PolicyStep> = vec![
            step(0, 0, false, false, spec::Decision::Probing),
            step(1, 1, true, false, spec::Decision::Probing),
            step(2, 2, true, true, spec::Decision::Off),
            // Weights resident, nothing dispatched — an ordinary round.
            PolicyStep {
                attempted: false,
                weights_loaded: true,
                outcome: AttemptOutcome::NotAttempted,
                ..step(3, 3, false, true, spec::Decision::Off)
            },
            PolicyStep {
                attempted: false,
                weights_loaded: true,
                outcome: AttemptOutcome::NotAttempted,
                ..step(4, 4, false, true, spec::Decision::Off)
            },
        ];
        validate_settled_probe(&steps)
            .expect("resident weights after settling off are ordinary work, not a probe");

        // The same stream as the old consumer would have reported it: residency
        // standing in for a dispatch. That is what must be rejected.
        let by_residency: Vec<PolicyStep> = steps
            .iter()
            .map(|step| PolicyStep {
                attempted: step.weights_loaded,
                ..*step
            })
            .collect();
        validate_settled_probe(&by_residency)
            .expect_err("reading residency as a probe was accepted after settling off");
    }

    /// An enabled policy keeps dispatching speculative rounds.
    ///
    /// The control for the asymmetry: the same stream shape settled **on**, with
    /// dispatched rounds afterwards. Rejecting this would forbid ordinary enabled
    /// work, which is exactly what speculation-on means.
    #[test]
    fn an_enabled_policy_may_keep_dispatching_after_settling_on() {
        let steps = vec![
            step(0, 0, false, false, spec::Decision::Probing),
            step(1, 1, true, false, spec::Decision::Probing),
            step(2, 2, true, true, spec::Decision::On),
            step(3, 3, true, true, spec::Decision::On),
            step(4, 4, true, true, spec::Decision::On),
        ];
        let boundary = validate_settled_probe(&steps)
            .expect("ordinary enabled work after settling on is fine");
        assert_eq!(boundary.decision, spec::Decision::On);
        assert_eq!(boundary.rounds, 2, "the probe ended when it settled on");
    }

    // --- the low-yield control --------------------------------------------

    #[test]
    fn a_control_that_never_reached_the_consumer_is_caught() {
        let steps = low_yield_stream();
        validate_low_yield_applied(0, &steps)
            .expect_err("a control that was armed but never applied was accepted");
    }

    #[test]
    fn a_control_that_missed_rounds_is_caught() {
        let steps = low_yield_stream();
        let partial = steps.len() as u32 - 1;
        validate_low_yield_applied(partial, &steps)
            .expect_err("a control that missed a round was accepted");
    }

    #[test]
    fn a_control_that_reached_every_observation_is_accepted() {
        let steps = low_yield_stream();
        validate_low_yield_applied(steps.len() as u32, &steps)
            .expect("a control that reached every observation is valid");
    }

    #[test]
    #[should_panic(expected = "speculative rate below the baseline")]
    fn an_inverted_low_yield_control_is_refused() {
        let _ = LowYieldControl::new(10.0, 20.0);
    }

    #[test]
    #[should_panic(expected = "finite and positive")]
    fn a_non_positive_low_yield_control_is_refused() {
        let _ = LowYieldControl::new(0.0, 0.0);
    }

    // What closes a block's record.
    //
    // The block path opens a record before it decides anything about the round,
    // so every way out of that round has to close it — otherwise the run ends
    // holding a record that describes a block which neither emitted a token nor
    // said why it did not, and `take` refuses the run for it. These pin which
    // accounts are accepted, because the alternative is a check that accepts
    // records nobody wrote on purpose.

    /// The rule `take` enforces: a record counts as closed.
    fn closed(record: &BlockRecord) -> bool {
        record.emitted > 0 || record.cancelled || record.degraded
    }

    /// Which accounts close a block's record, and which do not.
    ///
    /// The block path opens a record before it decides anything about the round,
    /// so every way out has to close it — otherwise the run ends holding a record
    /// describing a block that neither emitted a token nor said why it did not,
    /// and `take` refuses the run for it.
    ///
    /// One test rather than four because `Arm` is process-wide and the suite runs
    /// in parallel: a second armed run panics rather than sharing the counters.
    #[test]
    fn a_block_record_is_closed_by_which_account_the_round_made() {
        let _serialized = ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        let _arm = Arm::trace();

        let untouched = begin_block(7, 0);
        let degraded = begin_block(7, 1);
        let cancelled = begin_block(7, 2);
        let verified = begin_block(7, 3);
        let verified_nothing = begin_block(7, 4);

        note_degraded(degraded);
        note_cancelled(cancelled);
        note_verified(verified, 2, &[3, 4, 5], &[7, 3, 4]);
        // The round that reaches the verifier with no proposals at all: the
        // anchor's row is drawn, `verify_match` has nothing to match it against
        // and hands back an empty sequence. Recording that as verified leaves the
        // record describing a round that emitted nothing, which is why the block
        // path has to notice the empty list before it dispatches.
        note_verified(verified_nothing, 0, &[], &[]);

        let blocks = BLOCKS.lock().expect("unpoisoned").clone();
        let at = |handle: BlockHandle| blocks[handle.0].clone();

        let untouched = at(untouched);
        assert!(
            !closed(&untouched),
            "an untouched record is exactly what the run-end check refuses"
        );

        let degraded = at(degraded);
        assert!(closed(&degraded), "a degraded round is closed by saying so");
        assert!(degraded.degraded);
        assert_eq!(
            degraded.emitted, 1,
            "a degraded round still put the anchor's one row through"
        );

        let cancelled = at(cancelled);
        assert!(
            closed(&cancelled),
            "a cancelled round is closed by saying so"
        );
        assert!(cancelled.cancelled);

        let verified = at(verified);
        assert!(closed(&verified));
        assert_eq!(verified.emitted, 3);

        let empty = at(verified_nothing);
        assert!(
            !closed(&empty),
            "verification with an empty sequence closes nothing; the round has \
             to be recorded as degraded instead"
        );
    }

    /// The injection is one-shot: a run asks for one forced rejection.
    ///
    /// While `REJECT_AT` stays set the injector fires once per block for as
    /// long as it is armed, so a hit count says how many blocks a run happened
    /// to dispatch rather than whether the control worked. Once the verifier has
    /// genuinely ended a block at the requested position, later blocks must be
    /// left alone.
    ///
    /// One test rather than several because `Arm` is process-wide and the suite
    /// runs in parallel.
    #[test]
    fn a_forced_rejection_is_injected_once_and_then_stands_down() {
        let _serialized = ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        let _arm = Arm::reject_at(0);
        assert_eq!(
            forced_mismatch(),
            Some(0),
            "the injector is armed for the first block"
        );

        // A block whose verifier ended at the requested position, which is what
        // makes the injection a hit rather than a request a block swallowed.
        let honoured = sampling::verify_match::Verification {
            emitted: vec![999],
            accepted: 0,
            terminator: sampling::verify_match::Terminator::Forced {
                position: 0,
                proposed: 10,
                drawn: 999,
            },
        };
        note_terminator(&honoured, Some(0), true, 7, &[10], &[]);

        assert_eq!(
            forced_mismatch(),
            None,
            "the request was honoured, so the injector must not fire again"
        );

        // A second block in the same run asks for nothing: the position is gone,
        // so it records nothing rather than an empty observation.
        let later = sampling::verify_match::Verification {
            emitted: vec![11],
            accepted: 1,
            terminator: sampling::verify_match::Terminator::Bonus,
        };
        note_terminator(&later, forced_mismatch(), false, 7, &[10, 11], &[]);

        assert_eq!(
            REJECT_HITS.load(Ordering::SeqCst),
            1,
            "one request, one hit: a second block that never asked must not \
             count"
        );
        let checks = forced_checks();
        assert_eq!(checks.len(), 1, "and it is recorded exactly once");
        assert!(checks[0].reached, "and the verifier reached the position");
    }
}
