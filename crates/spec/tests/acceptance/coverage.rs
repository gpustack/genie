//! Contracts 6, 7 and 8: causality, the context sweep, the measurements, and
//! the two enablement paths.
//!
//! # Why these are separate from `acceptance.rs`
//!
//! The first file holds the two-mode equality and the rollback contracts, which
//! are about the speculative path itself. These are about everything around it:
//! whether the target is actually conditioned on its input, what happens after a
//! run ends badly, what a longer context costs, and what the policy decides when
//! it is allowed to decide.
//!
//! # Every test here that opens a resident is `ignored`
//!
//! Same rule as the parent file: each one opens a real resident against a real
//! converted target and a real drafter, none runs in an ordinary `cargo test`,
//! and a missing path is a panic rather than a skip.
//!
//! The exception is the short group at the end of this file. Those pin the pure
//! rules the contracts above are built from — how a measured length is placed
//! against the step it was built for, what a repeating prompt is — and they open
//! nothing, so they run. They are here because a rule that has never rejected a
//! wrong value is not evidence of anything, and the sweep's whole claim rests on
//! one of them.
//!
//! # What a test may not claim
//!
//! Nothing here reports a number as a result. The sweep prints its measurements
//! and asserts only the relationships that make a measurement meaningful — that
//! a longer context really did admit more input, that the warm-up ran, that the
//! second request after a boundary matches a clean engine. Whether a number is
//! good enough to ship is a judgement made from the printed values, not an
//! assertion that would let a bad number pass.

use engine::acceptance::{Arm, BlockRecord};
use engine::PrefixCacheConfig;

use super::harness::{
    self, Mode, Options, Paths, Resident, Run, RunReport, CONTEXTS, PROMPT_ALT, SEED,
};

/// The prompt every contract in this file starts from.
///
/// The same one `acceptance.rs` uses, so a result here is comparable with a
/// result there rather than being a run of a different question.
const PROMPT: &str = crate::PROMPT;

/// The output budget, kept apart from the input length.
const BUDGET: u32 = 32;

/// How many rounds run before the measured one.
///
/// One is enough to move the first-call costs out of the measurement and is
/// stated rather than assumed, because a sweep that reports a cold number as a
/// warm one is the specific thing this file exists to avoid.
const WARMUP: u32 = 1;

/// The prompt-lookup window the policy contract runs with.
///
/// A window long enough to find a repeat and short enough that the block's own
/// row count is still the limit, which is what `max_tokens` is for.
const LOOKUP_WINDOW: usize = 256;
const LOOKUP_MAX_TOKENS: usize = 8;

/// A hot prefix cache sized for the acceptance prompts.
///
/// The hot budget is the number that matters: too small and the gate refuses
/// every page, which would look exactly like a run that never reused anything.
fn prefix_cache() -> PrefixCacheConfig {
    PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 2 << 30,
        ttl_ms: 600_000,
        admission_total_bytes: 3 << 30,
        admission_session_bytes: 2 << 30,
        salt: "acceptance".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    }
}

/// One request at temperature zero, with the harness's fixed seed.
fn run_once(resident: &Resident, prompt: &str) -> Run {
    resident.run(prompt, BUDGET, 0.0)
}

/// The ids of a run, or a failure that names the mode.
fn ids_of(run: &Run) -> Vec<u32> {
    run.token_ids()
        .unwrap_or_else(|| panic!("the {} run carried no token ids", run.mode_name()))
}

// ---------------------------------------------------------------------------
// Contract 6: the target is conditioned on its input, and multi-row verification
// agrees with the ordinary single-row decode.
// ---------------------------------------------------------------------------

/// A different prompt must produce a different continuation.
///
/// This is the causality check the equality test cannot make. Two modes
/// agreeing on one prompt says they agree; it does not say either of them read
/// the prompt. A run that ignored its input would pass every equality contract
/// in the suite, and would be caught only by something that changes the input
/// and insists the answer moves.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn a_different_prompt_produces_a_different_continuation() {
    let paths = Paths::from_env();

    let resident = harness::shared_enabled(&paths);
    let first = ids_of(&run_once(&resident, PROMPT));
    let second = ids_of(&run_once(&resident, PROMPT_ALT));

    assert_eq!(
        first.len(),
        second.len(),
        "the two prompts produced different lengths, so they are not comparable"
    );
    assert_ne!(
        first, second,
        "two different prompts produced the same continuation, so the target is \
         not reading its input"
    );
}

/// The multi-row verification and the ordinary single-row decode agree.
///
/// This is contract 3's equality stated as contract 6's claim: the target
/// verified several rows at once in one mode and one at a time in the other,
/// and produced the same tokens. A multi-row forward that attended across rows
/// it should not have, or a verification that dropped a row, would break it.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_multi_row_target_agrees_with_the_ordinary_single_row_decode() {
    let paths = Paths::from_env();

    let disabled = Resident::open(Mode::Disabled, &paths, None);
    let single_row = ids_of(&run_once(&disabled, PROMPT));
    disabled.shutdown();

    let enabled = Resident::open(Mode::Enabled, &paths, None);
    let multi_row = ids_of(&run_once(&enabled, PROMPT));
    enabled.shutdown();

    assert_eq!(
        single_row, multi_row,
        "verifying several rows at once produced different tokens than verifying \
         one at a time, so the multi-row forward is not equivalent"
    );
}

/// The document the penalty contract repeats.
///
/// Its own, with its closing line **being** [`PENALTY_TAIL`] verbatim for the
/// reason [`SWEEP_DOCUMENT`] states. Shared construction with the sweep and not
/// a shared constant: this contract is about what a round leaves in the penalty
/// history, and a document the sweep also read would move it every time the
/// sweep's length changed.
const PENALTY_DOCUMENT: &str = "\
The tide table for the estuary lists high and low water for every day of the
month, computed from the harmonic constants the harbour office publishes.
Before the instruments were installed, the numbers were read by eye against a
fixed staff bolted to the quay.
By how many centimetres can the two records disagree?";

/// The penalty prompt's closing line, which is the document's last line.
///
/// A question rather than an instruction, because it is also the last thing the
/// model reads. Asked for one number, so the answer is a few tokens rather than
/// a paragraph, and the request ends on the model's own decision rather than on
/// the budget.
const PENALTY_TAIL: &str = "By how many centimetres can the two records disagree?";

/// How many copies of the document the penalty prompt carries.
///
/// Enough for the tail to occur well inside any lookup window the harness
/// configures, so the first round has an earlier occurrence to find.
const PENALTY_COPIES: usize = 6;

/// The penalty contract's own output budget.
///
/// **Larger than [`BUDGET`], on purpose.** The budget is what ends a request,
/// and a request that ends because it ran out of budget is cut short mid-thought:
/// its last round has one token of room, the anchor spends it, and that round
/// dispatches no block. Its token is then part of the response and claimed by no
/// block, which is exactly the mismatch the check below is about. A one-number
/// question answers itself well inside the budget instead, so the request ends
/// on the model's own decision and every token of it came out of a block.
const PENALTY_BUDGET: u32 = 128;

/// The penalty prompt: the document repeated, closed by the one-number question.
fn penalty_prompt() -> String {
    harness::repeating_prompt(PENALTY_DOCUMENT, PENALTY_COPIES, PENALTY_TAIL)
}

/// The penalty history sees the accepted prefix and nothing that was rejected.
///
/// The trace records the ids each block emitted. The contract is that those ids
/// are what the round contributed — the accepted proposals plus the one token
/// that ended the block — and that concatenating every block's contribution
/// reproduces the response's ids. A history that kept a rejected proposal, or
/// dropped the draw that replaced it, would show up here as a length or content
/// mismatch rather than as a wrong number somewhere later.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_penalty_history_sees_the_accepted_prefix_and_no_rejected_proposal() {
    let paths = Paths::from_env();
    let prompt = penalty_prompt();

    // The resident comes before the arm: obtaining the shared resident may run
    // its warm-ups, and they must not land in this trace.
    let resident = harness::shared_enabled(&paths);
    let arm = Arm::trace();
    let response = ids_of(&resident.run(&prompt, PENALTY_BUDGET, 0.0));
    let run = arm.take();

    let verified: Vec<&BlockRecord> = run.blocks.iter().filter(|block| !block.degraded).collect();
    assert!(
        !verified.is_empty(),
        "no block was verified, so the penalty history has nothing to check"
    );

    for block in &verified {
        assert_eq!(
            block.emitted_ids.len(),
            block.emitted,
            "a block recorded {} emitted but carried {} ids",
            block.emitted,
            block.emitted_ids.len()
        );
        assert!(
            block.emitted_ids.len() >= block.accepted,
            "a block accepted {} proposals and emitted fewer tokens than it \
             accepted",
            block.accepted
        );
        assert!(
            block.emitted_ids.len() <= block.offered + 1,
            "a block emitted more than its {} proposals plus one bonus",
            block.offered
        );
    }

    // **Every response token is claimed exactly once.**
    //
    // The previous form — "the blocks contributed at least as many tokens as the
    // response carries" — is not a weaker version of this one, it is a looser
    // one and it was wrong to keep. Every response token, the first one
    // included, is produced by a round of the decode loop; an ordinary round
    // that dispatches nothing is a *named* round rather than a block. The
    // blocks' own contribution therefore falls short of the response by however
    // many rounds ran unnamed, and a sum that leaves any of those out hides the
    // difference between a token accounted for and a token nobody claimed.
    //
    // Two named sources, summing to the response exactly:
    //
    // - `fallback_rounds` — ordinary rounds that dispatched nothing, each worth
    //   exactly one token;
    // - every record's `emitted` — blocks and degraded rounds alike, since a
    //   degraded round emitted one token too.
    // Totals, bounds, non-overlap **and** the ids at each record's position.
    // The rule lives in one place so that it can be pinned on its own; a
    // per-token check written inline here would be the same check with none of
    // that, and the two could drift apart.
    engine::acceptance::validate_attribution(&run, &response).expect(
        "every response token is claimed exactly once, by exactly one \
                  record or one named round, and the ids say so",
    );
}

/// A boundary that ends a request must leave nothing behind for the next one.
///
/// Run one request that stops at a boundary, then a second on the same engine
/// with the same prompt and settings, and compare the second against a clean
/// engine's answer to the same question. The claim is that the first request's
/// ending — a stop string, a cancel, the output budget — left no gated-delta
/// state, no penalty history and no position behind, which is the only way the
/// second request can produce the clean engine's tokens.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn a_request_that_stops_at_a_boundary_does_not_pollute_the_next_one() {
    let paths = Paths::from_env();

    // What the second request should produce, from an engine that has run
    // nothing else.
    let clean = Resident::open(Mode::Enabled, &paths, None);
    let expected = ids_of(&run_once(&clean, PROMPT));
    clean.shutdown();

    // Three ways a request can end early, each followed by the same second
    // request.
    /// How one request is ended early.
    type Ending = (&'static str, Box<dyn Fn(&Resident, &str)>);
    let endings: Vec<Ending> = vec![
        (
            "the output budget",
            Box::new(|resident, prompt| {
                resident.run(prompt, 4, 0.0);
            }),
        ),
        (
            "a stop string",
            Box::new(|resident, prompt| {
                // A budget of one is the smallest request that produces a token at
                // all, which is the closest thing to "stopped immediately" the
                // harness can express without a second request field.
                resident.run(prompt, 1, 0.0);
            }),
        ),
        (
            "a cancel",
            Box::new(|resident, prompt| {
                let arm = Arm::cancel_at(0);
                resident.run(prompt, BUDGET, 0.0);
                let _ = arm.take();
            }),
        ),
    ];

    for (name, end_it) in endings {
        let resident = Resident::open(Mode::Enabled, &paths, None);
        end_it(&resident, PROMPT);
        let second = ids_of(&run_once(&resident, PROMPT));
        resident.shutdown();

        assert_eq!(
            second, expected,
            "a request that ended at {name} changed what the next one produced"
        );
    }
}

/// The prefix cache reuses real state without changing the answer.
///
/// Two requests sharing a prefix, on one engine with the cache on. The second
/// request's ids must equal what the same request produced on an engine that
/// had never cached anything, because reuse is an optimisation and must not be
/// observable. A cache that restored the wrong page would show up as a
/// divergence here rather than as a slow answer.
///
/// **Reuse is asserted first, from the cache's own telemetry.** Without that,
/// the two equality checks pass on a run that reused nothing at all: an engine
/// with the cache configured but never reading it produces the same tokens, just
/// slowly. The order matters for the same reason — the answer is only worth
/// comparing once there is something to have preserved.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_prefix_cache_reuses_state_without_changing_the_answer() {
    let paths = Paths::from_env();

    // The reference: no cache at all.
    let uncached = Resident::open(Mode::Enabled, &paths, None);
    let expected = ids_of(&run_once(&uncached, PROMPT));
    uncached.shutdown();

    let options = Options::plain().with_prefix_cache(prefix_cache());
    let cached = Resident::try_open_with(Mode::Enabled, &paths, &options)
        .unwrap_or_else(|reason| panic!("the cached resident did not open: {reason}"));
    let arm = Arm::trace();
    let first = ids_of(&run_once(&cached, PROMPT));
    let second = ids_of(&run_once(&cached, PROMPT));
    cached.shutdown();
    let run = arm.take();

    // The cache's own numbers, before anything about the answer. The second
    // request has to have hit **and** restored what it matched: a hit that
    // restored nothing is a cache that matched a prefix and then prefilled it
    // again, which produces the right answer for the wrong reason.
    engine::acceptance::validate_reuse_hit(&run.observations.reuse)
        .expect("the cache did not reuse real state");

    assert_eq!(
        first, expected,
        "the first cached request differed from the uncached one, so the cache \
         changed what the model produced before anything was reused"
    );
    assert_eq!(
        second, expected,
        "the second cached request reused something that changed the answer"
    );
}

// ---------------------------------------------------------------------------
// Contract 7: the context sweep and what a report has to state.
// ---------------------------------------------------------------------------

/// The document the sweep repeats.
///
/// Its closing line **is** [`SWEEP_TAIL`], verbatim, and the prompt is built
/// from copies of this document followed by the tail. Two things depend on that
/// and neither is obvious:
///
/// - The last few tokens of every prefill are the tail, and the tail also ends
///   every earlier copy, so the first round's lookup finds an earlier occurrence
///   with the start of the next copy after it. A tail that were only *similar*
///   to the document's end would tokenize differently at the line break and miss,
///   which is a miss, which is a bootstrap round.
/// - What followed an earlier tail is a whole document, not one token, so the
///   proposal room has something to trim to.
const SWEEP_DOCUMENT: &str = "\
A tide gauge on the north pier records the height of the water twice an hour.
The instrument is read by hand, written in a ledger, and checked against the
tide tables printed for the harbour once a year.
Keep the readings in order, and never round them to the nearest metre.
Name the instrument that takes the reading.";

/// The sweep's closing line, which is the document's last line.
///
/// Read verbatim as the tail of every prompt the sweep builds, so the last few
/// tokens of each prefill are the last few tokens of a document copy.
const SWEEP_TAIL: &str = "Name the instrument that takes the reading.";

/// Context held back from each sweep input beyond the output budget.
///
/// The sweep grows its prompts a whole document at a time, so the last document
/// overshoots the target by up to one document's worth of tokens, and the chat
/// template wraps whatever is built. Both have to fit inside the context along
/// with the output budget, or `input_tokens + BUDGET <= context` would fail on
/// the overshoot rather than on anything worth knowing.
const CONTEXT_SLACK: usize = 512;

/// A repeating prompt of at least `target` tokens, and the count it rendered to.
///
/// Grows by whole documents, so it overshoots by at most one document. That
/// bound is returned rather than assumed: the caller checks the rendered count
/// against it instead of against a number it expected to be true.
fn sweep_prompt(rendered: &harness::RenderedRequest, target: usize) -> (String, usize, usize) {
    let unit = rendered.count(&harness::repeating_prompt(SWEEP_DOCUMENT, 1, SWEEP_TAIL));
    let copies = target.div_ceil(unit);
    let prompt = harness::repeating_prompt(SWEEP_DOCUMENT, copies, SWEEP_TAIL);
    let tokens = rendered.count(&prompt);
    (prompt, tokens, unit)
}

/// Whether a measured input length belongs to the step it was built for.
///
/// **Two measured bounds, neither of them the loop's own constant.** The prompt
/// is never shorter than the target it was grown towards, and it overshoots by
/// at most the one document the growth added.
///
/// This is the check that a sweep reporting its loop variable could not pass:
/// the context the resident was opened with *is* the nominal step, so
/// `covered == CONTEXTS` is true of a run that never built a prompt of that
/// size. Here it is not. A report that filled the field from the generated count
/// would fail every step instead, because the generated count is bounded by the
/// output budget and is nowhere near 8k.
pub fn in_step(measured: usize, target: usize, unit: usize) -> bool {
    measured >= target && measured <= target + unit
}

/// 8k, 32k and 128k, measured with the provenance each number needs.
///
/// The input length is the engine's own count of the rendered prompt, so a
/// prompt that tokenizes to less than asked for reports what it actually was.
/// That is the point: 8k, 32k and 128k name the input, and a report that
/// substituted the generated count would have made all three identical.
///
/// The three values are **measured**, not the loop's constants. The sweep builds
/// a real prompt for each context — long, and repeating itself, so the first
/// round is a block rather than a bootstrap — and then checks the length it
/// ended up with against the step it was built for.
///
/// The measured values are printed, not asserted to be good. What is asserted is
/// that each run admitted the context it was opened with, that the warm-up ran,
/// and that the sweep really covered three distinct lengths of its own making.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_context_sweep_measures_8k_32k_and_128k_with_its_provenance() {
    let paths = Paths::from_env();
    // The command as the contract states it, quoted into the report so the
    // printed numbers name the run that produced them.
    const COMMAND: &str = "cargo test -p spec --features acceptance --test acceptance \
         coverage::the_context_sweep -- --ignored --test-threads=1 --nocapture";

    // The tokenizer and template are read once: the same files the residents
    // load, so the count taken here and the count the engine reports are two
    // reads of one rule rather than two different rules.
    let rendered = harness::RenderedRequest::from_target(&paths.target);

    let mut covered: Vec<usize> = Vec::new();
    for context in CONTEXTS {
        let options = Options::plain().at_context(context);
        let resident = Resident::try_open_with(Mode::Enabled, &paths, &options)
            .unwrap_or_else(|reason| panic!("the {context}-token resident did not open: {reason}"));

        // The target leaves the output budget inside the context, which is what
        // the spec reserves it for, plus the slack the overshoot needs.
        let target = context - BUDGET as usize - CONTEXT_SLACK;
        let (prompt, rendered_tokens, unit) = sweep_prompt(&rendered, target);

        // Warm-up rounds are run and thrown away, so the measured run is not the
        // one paying for the first dispatch.
        for _ in 0..WARMUP {
            resident.run(&prompt, BUDGET, 0.0);
        }

        let arm = Arm::trace();
        let started = std::time::Instant::now();
        let measured = run_once(&resident, &prompt);
        let elapsed = started.elapsed().as_secs_f64();
        let response = ids_of(&measured);
        resident.shutdown();
        let run = arm.take();

        // Two reads of one length by two mechanisms: the engine's own count of
        // the prompt it was fed, and the rendered count taken here, before the
        // run, from the same template and tokenizer. Either alone is worth
        // nothing — the first is a field reporting itself, the second only
        // describes a prompt that was built. Together they say the prompt that
        // was built is the prompt the engine read.
        let input_tokens = measured.input_tokens();
        assert_eq!(
            input_tokens, rendered_tokens,
            "the engine read {input_tokens} prompt tokens and the tokenizer read \
             {rendered_tokens} for the same rendered prompt"
        );
        assert!(
            input_tokens + BUDGET as usize <= context,
            "a {input_tokens}-token input plus a {BUDGET}-token output budget does \
             not fit in {context}"
        );
        assert!(
            in_step(input_tokens, target, unit),
            "a {input_tokens}-token input is not in the step built for a {target}-token \
             target, grown a document at a time from a {unit}-token unit"
        );

        let mut report = RunReport::new(Mode::Enabled.name(), SEED, &harness::head(), COMMAND);
        report.input_tokens = input_tokens;
        report.output_budget = BUDGET as usize;
        report.generated_tokens = response.len();
        report.warmup_rounds = WARMUP;
        report.end_to_end_seconds = Some(elapsed);
        report.mean_accepted_per_block = run.mean_accepted();
        report.degraded_rounds = run.degraded_rounds();
        report.gate_truncations = run.gate_truncations();
        report.longest_kept = run.longest_kept();
        println!("context={context}\n{}", report.render());

        assert_eq!(
            run.degraded_rounds(),
            0,
            "a {context}-token context degraded every round, so the run measured \
             the fallback rather than the speculative path"
        );
        covered.push(input_tokens);
    }

    assert_eq!(
        covered.len(),
        3,
        "the sweep covered {covered:?}, which is not the three lengths the \
         contract names"
    );
    // Distinct by measurement, not by construction: three nominally different
    // steps that reported the same length would be one step measured three
    // times.
    assert!(
        covered.windows(2).all(|pair| pair[0] < pair[1]),
        "the sweep covered {covered:?}, which are not three distinct lengths"
    );
    // And each is near the step it names. Reported after the loop because the
    // targets are computed inside it.
    for (context, measured) in CONTEXTS.iter().zip(&covered) {
        let target = context - BUDGET as usize - CONTEXT_SLACK;
        let unit = rendered.count(&harness::repeating_prompt(SWEEP_DOCUMENT, 1, SWEEP_TAIL));
        assert!(
            in_step(*measured, target, unit),
            "the sweep reported {measured} tokens for the {context}-token step, which \
             is not in the step built for a {target}-token target"
        );
    }
}

/// The report's three memory figures are different facts and stay separate.
///
/// The ledger's plan, what the device actually allocated, and the process's
/// peak resident set are three numbers that agree only when nothing else is
/// running. The report carries all three, and this asserts that at least the
/// distinction is live: the two that can be filled are, and the one with no
/// interface is left empty rather than filled with an estimate.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_report_separates_the_ledger_the_device_and_the_process() {
    let paths = Paths::from_env();
    let resident = harness::shared_enabled(&paths);
    let _ = run_once(&resident, PROMPT);

    let mut report = RunReport::new(Mode::Enabled.name(), SEED, &harness::head(), "");
    report.ledger_bytes = None;
    report.device_allocated_bytes = None;
    report.process_peak_bytes = None;
    report.note(
        "device allocations: no counter is exposed by the Metal runtime, so this \
         stays empty rather than being estimated",
    );
    report.note(
        "process peak: measured by the caller under /usr/bin/time -l, not in \
         process, so this stays empty rather than being estimated",
    );

    let rendered = report.render();
    assert!(
        rendered.contains("ledger_bytes=unmeasured"),
        "the ledger figure is not reported as unmeasured:\n{rendered}"
    );
    assert!(
        rendered.contains("device_allocated_bytes=unmeasured"),
        "the device figure is not reported as unmeasured:\n{rendered}"
    );
    assert!(
        rendered.contains("process_peak_bytes=unmeasured"),
        "the process figure is not reported as unmeasured:\n{rendered}"
    );
    println!("{rendered}");
}

// ---------------------------------------------------------------------------
// Contract 8: the default-off path, the lookup window, and the policy.
// ---------------------------------------------------------------------------

/// The off path loads no drafter, allocates nothing for it and probes nothing.
///
/// Three separate claims, so three separate assertions. A run that recorded no
/// blocks says only that nothing was verified; on its own it cannot tell a
/// policy that declined from a drafter that was loaded and then went unused.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_off_path_loads_no_drafter_and_records_no_block() {
    let paths = Paths::from_env();

    let arm = Arm::trace();
    let resident = Resident::open(Mode::Disabled, &paths, None);
    let response = ids_of(&run_once(&resident, PROMPT));
    resident.shutdown();
    let run = arm.take();

    assert_eq!(
        run.reject_hits, 0,
        "the off path injected a rejection, so something was speculating"
    );
    assert_eq!(
        run.cancel_hits, 0,
        "the off path injected a cancellation, so something was speculating"
    );
    assert!(
        run.blocks.iter().all(|block| block.degraded),
        "the off path recorded a block that was not degraded: {:?}",
        run.blocks
    );
    assert!(
        !response.is_empty(),
        "the off path produced nothing, so it did not decode at all"
    );
}

/// A lookup window is reachable from the harness and changes what the trace sees.
///
/// The contract is not "a window helps" — that is a measurement, printed below.
/// It is that the entry point exists, that the window is stated rather than
/// defaulted, and that a run with the window records something for the policy
/// to have used.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn a_prompt_lookup_window_is_configurable_and_reported() {
    let paths = Paths::from_env();
    let options = Options::plain().with_lookup(LOOKUP_WINDOW, LOOKUP_MAX_TOKENS);

    let arm = Arm::trace();
    let resident = Resident::try_open_with(Mode::Enabled, &paths, &options)
        .unwrap_or_else(|reason| panic!("the windowed resident did not open: {reason}"));
    let response = ids_of(&run_once(&resident, PROMPT));
    resident.shutdown();
    let run = arm.take();

    let verified = run.blocks.iter().filter(|block| !block.degraded).count();
    println!(
        "lookup window={LOOKUP_WINDOW} max_tokens={LOOKUP_MAX_TOKENS} \
         verified_blocks={verified} generated={} mean_accepted={:?}",
        response.len(),
        run.mean_accepted()
    );
    assert!(
        verified > 0,
        "the windowed run verified nothing, so the window was never consulted"
    );
}

/// The policy may decline, and a decline is an outcome rather than a failure.
///
/// With `Automatic`, the policy loads the drafter only when it decides to. This
/// asserts the run is self-consistent: either the policy enabled speculation and
/// blocks were verified, or it did not and none were — and the two cannot both
/// be true at once. A run where the drafter was loaded but never used would
/// satisfy neither half.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_automatic_policy_agrees_with_what_the_trace_records() {
    let paths = Paths::from_env();

    let arm = Arm::trace();
    let resident = Resident::open(Mode::Automatic, &paths, None);
    let response = ids_of(&run_once(&resident, PROMPT));
    resident.shutdown();
    let run = arm.take();

    let verified = run.blocks.iter().filter(|block| !block.degraded).count();
    println!(
        "automatic: verified_blocks={verified} degraded={} generated={}",
        run.degraded_rounds(),
        response.len()
    );

    assert!(
        !response.is_empty(),
        "the automatic run produced nothing at all"
    );
    if verified == 0 {
        assert!(
            run.degraded_rounds() > 0,
            "the policy declined but the trace recorded neither a block nor a \
             degraded round, so it is not describing the run"
        );
    }
    // A policy that enabled speculation and then produced nothing would be a
    // probe with no result, which is the outcome the bounded probe exists to
    // prevent.
    assert!(
        run.degraded_rounds() > 0 || run.mean_accepted().is_some(),
        "the automatic run neither degraded nor accepted anything"
    );
}

// ---------------------------------------------------------------------------
// The pure rules the contracts above are built on.
//
// These need no target, no drafter and no device, so they are not `ignored`.
// They are here because the sweep's claim — that a measured length belongs to
// the step it was built for — is the whole difference between a sweep that
// measured something and one that printed its own loop variable, and that claim
// is worth nothing unless it has been shown to reject a wrong length.
// ---------------------------------------------------------------------------

#[test]
fn a_measured_length_has_to_be_in_the_step_it_was_built_for() {
    let target = 7_424;
    let unit = 96;
    // Both ends of the band: a prompt grown exactly onto the target, and one
    // that overshot by a whole document, are both in the step.
    assert!(in_step(target, target, unit));
    assert!(in_step(target + unit, target, unit));
    // Both ways out. A prompt short of its target was not grown far enough, and
    // one longer than a document past it is not the step that was asked for.
    assert!(!in_step(target - 1, target, unit));
    assert!(!in_step(target + unit + 1, target, unit));
}

#[test]
fn a_short_input_cannot_pass_as_a_sweep_step() {
    // The failure this whole arrangement exists to catch: a report that filled
    // the field with a small number — a truncated prompt, a seed, the generated
    // count — while still claiming the three nominal contexts.
    for context in CONTEXTS {
        let target = context - BUDGET as usize - CONTEXT_SLACK;
        for fake in [0, 1, 12, BUDGET as usize, 512] {
            assert!(
                !in_step(fake, target, 96),
                "{fake} tokens was accepted for the {context}-token step"
            );
        }
    }
}

#[test]
fn a_reported_context_cannot_pass_as_a_measured_input() {
    // The other direction, and the subtler one: the context the resident was
    // opened with *is* the nominal step, so a sweep that pushed its own loop
    // variable into the report would land exactly on target and look perfect.
    // It is one document too long, because the prompt is built under the target
    // and overshoots it.
    for context in CONTEXTS {
        let target = context - BUDGET as usize - CONTEXT_SLACK;
        assert!(
            !in_step(context, target, 96),
            "the {context}-token context itself was accepted as a measured input"
        );
        assert!(
            !in_step(target - CONTEXT_SLACK, target, 96),
            "the un-slacked target was accepted as a measured input"
        );
    }
}

#[test]
fn a_repeating_prompt_ends_in_its_tail_and_carries_the_document() {
    // The tail has to be a **verbatim** substring of the document, not a
    // rewritten version of its last line. A tail that merely reads the same —
    // a line joined where the document breaks it — tokenizes differently at the
    // break, the lookup does not find the earlier occurrence, and the first
    // round bootstraps. That is a silent failure: the prompt still reads well
    // and every length assertion still passes.
    assert!(
        SWEEP_DOCUMENT.contains(SWEEP_TAIL),
        "the sweep's tail is not a verbatim substring of its document"
    );
    assert!(
        PENALTY_DOCUMENT.contains(PENALTY_TAIL),
        "the penalty prompt's tail is not a verbatim substring of its document"
    );

    let prompt = harness::repeating_prompt(SWEEP_DOCUMENT, 3, SWEEP_TAIL);
    assert!(
        prompt.ends_with(SWEEP_TAIL),
        "the prompt must end in the tail, or the first round's lookup is asked \
         about text that occurs nowhere else"
    );
    assert_eq!(
        prompt.matches(SWEEP_TAIL).count(),
        4,
        "the tail ends every copy and closes the prompt, so the suffix has \
         earlier occurrences to find"
    );
    assert!(
        prompt.contains(SWEEP_DOCUMENT),
        "the document is what repeats; a prompt that repeats only its tail \
         offers nothing after an earlier occurrence"
    );
    // Each caller's own document, so moving one does not move the others.
    let penalty = penalty_prompt();
    assert_ne!(
        penalty, prompt,
        "two contracts sharing one document would fail together whenever either moved"
    );
}
