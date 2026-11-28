//! The prompt-lookup fallback: proposals from earlier in the same context.
//!
//! # Why this exists
//!
//! Progress must never depend on the drafter. The drafter can propose nothing
//! usable — its walk can fall under the configured floor, or a checkpoint whose
//! geometry the kernels are not compiled for can refuse to open at all — and a
//! round that produced no token has to become a single-row decode rather than a
//! stall.
//!
//! The fallback changes **where** a proposal comes from, not **how** it is
//! checked. An offered token goes through the same draw-and-match verification a
//! drafted token does, so a fallback proposal that the target would not have
//! drawn is rejected exactly like a draft proposal, and the emitted token is
//! the target's draw either way.
//!
//! # What it is not
//!
//! This is not a cache and it does not guarantee anything. A repeat of the
//! prompt is a suggestion with no model behind it, so on input that does not
//! repeat it finds nothing and the round degrades. No speedup is claimed for it.
//!
//! # The window
//!
//! The window is a parameter with a small fixed default, so behaviour is
//! deterministic without a measurement. The default is deliberately small: the
//! candidate values are measured on real input by the acceptance task, which is
//! what decides what this ships as, and until then the conservative value is the
//! honest one.

use std::fmt;

/// The window this crate ships with, in tokens.
///
/// Small on purpose. This is the value that is deterministic before anything has
/// been measured, not a tuned one.
pub const DEFAULT_WINDOW: usize = 8;

/// Minimum matched suffix length (including the current anchor) required for
/// variable-length suffix lookup proposals alongside a neural drafter.
pub const MIN_SUFFIX_MATCH_TOKENS: usize = 3;

/// Maximum matched suffix length tracked during variable-length suffix lookup.
pub const MAX_SUFFIX_MATCH_TOKENS: usize = 64;

/// Maximum trailing context tokens scanned for variable-length suffix matches.
const MAX_SUFFIX_SCAN_TOKENS: usize = 16_384;

/// Longest earlier occurrence of the request's current trailing suffix, along
/// with the continuation tokens that followed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixMatch {
    /// Length of the matched trailing suffix (`MIN_SUFFIX_MATCH_TOKENS..=MAX_SUFFIX_MATCH_TOKENS`).
    pub match_tokens: usize,
    /// Inclusive end index of the matched earlier occurrence in `(prompt || generated || [anchor])`.
    pub source_end: usize,
    /// Continuation tokens immediately following `source_end`, capped to `max_proposals`.
    pub proposals: Vec<u32>,
}

/// Find the longest suffix (`3..=64` tokens) of `(prompt || generated || [anchor])`
/// that appeared earlier in the same sequence, breaking ties toward the most
/// recent occurrence, and return up to `max_proposals` continuation tokens.
///
/// Indexes `(prompt, generated, anchor)` directly without allocating a combined
/// history buffer.
pub fn find_longest_suffix_match(
    prompt: &[u32],
    generated: &[u32],
    anchor: u32,
    max_proposals: usize,
) -> Option<SuffixMatch> {
    if max_proposals == 0 {
        return None;
    }
    let prompt_len = prompt.len();
    let gen_len = generated.len();
    let total = prompt_len.checked_add(gen_len)?.checked_add(1)?;
    if total < MIN_SUFFIX_MATCH_TOKENS + 1 {
        return None;
    }

    let token_at = |idx: usize| -> u32 {
        if idx < prompt_len {
            prompt[idx]
        } else if idx < prompt_len + gen_len {
            generated[idx - prompt_len]
        } else {
            anchor
        }
    };

    let last = total - 1;
    let p0 = anchor;
    let p1 = token_at(last - 1);
    let p2 = token_at(last - 2);
    let max_match = MAX_SUFFIX_MATCH_TOKENS.min(last);
    let scan_floor = last
        .saturating_sub(MAX_SUFFIX_SCAN_TOKENS)
        .max(MIN_SUFFIX_MATCH_TOKENS - 1);

    let mut best_len = 0usize;
    let mut best_end = 0usize;

    for end in (scan_floor..=last - 1).rev() {
        if token_at(end) != p0 || token_at(end - 1) != p1 || token_at(end - 2) != p2 {
            continue;
        }
        let limit = max_match.min(end + 1);
        let mut len = 3usize;
        while len < limit && token_at(end - len) == token_at(last - len) {
            len += 1;
        }
        if len > best_len {
            best_len = len;
            best_end = end;
            if best_len == max_match {
                break;
            }
        }
    }

    if best_len < MIN_SUFFIX_MATCH_TOKENS {
        return None;
    }
    let from = best_end + 1;
    let count = max_proposals.min(total.saturating_sub(from));
    if count == 0 {
        return None;
    }
    let mut proposals = Vec::with_capacity(count);
    for idx in from..from + count {
        proposals.push(token_at(idx));
    }
    Some(SuffixMatch {
        match_tokens: best_len,
        source_end: best_end,
        proposals,
    })
}

/// Why no fallback candidate was offered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupError {
    /// The window is empty, so there is nothing earlier in the context to repeat.
    EmptyWindow,
    /// The context has not reached the window's length yet.
    ContextTooShort {
        /// How many tokens are in the context.
        context: usize,
        /// How many the window asks for.
        window: usize,
    },
    /// The drafter already proposed something, so the fallback is not consulted.
    DrafterUsable,
}

impl fmt::Display for LookupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyWindow => write!(formatter, "the fallback window is empty"),
            Self::ContextTooShort { context, window } => write!(
                formatter,
                "the context holds {context} tokens, fewer than the window's {window}"
            ),
            Self::DrafterUsable => write!(formatter, "the drafter proposed something usable"),
        }
    }
}

/// The tokens one lookup offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lookup {
    /// The offered tokens, in order, to be verified like any other proposal.
    pub tokens: Vec<u32>,
    /// Where in the context the run started, for telemetry and for a caller
    /// that wants to report the hit.
    pub source: usize,
}

impl Lookup {
    /// How many tokens this offers.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether this offers nothing.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// How to look for a repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupWindow {
    /// How many tokens back to search.
    pub window: usize,
    /// How many tokens a successful lookup offers at most.
    ///
    /// A lookup offers no more than the block can verify, because a longer run
    /// would be cut by the block's own row count anyway and reading it would only
    /// make the rejection later rather than earlier.
    pub max_tokens: usize,
}

impl Default for LookupWindow {
    fn default() -> Self {
        Self {
            window: DEFAULT_WINDOW,
            max_tokens: DEFAULT_WINDOW,
        }
    }
}

impl LookupWindow {
    /// A window over `window` tokens offering at most `max_tokens`.
    pub fn new(window: usize, max_tokens: usize) -> Self {
        Self { window, max_tokens }
    }

    /// Look for a run to repeat in `context`.
    ///
    /// `context` is the token history in order and `cursor` is where the next
    /// token would go, so `context[..cursor]` is known and nothing at or after it
    /// is. The lookup therefore matches a **suffix** of what is known against an
    /// earlier occurrence and offers what followed that occurrence: the context
    /// is its own prediction.
    ///
    /// The suffix length is the window, so a wider window both finds more repeats
    /// and asks for a longer match. The search walks backwards from the cursor so
    /// the most recent occurrence is offered, which is the one most likely to be
    /// the one the target produces.
    ///
    /// A run of one is refused. A single repeated token is far more likely to be
    /// a real continuation than a pattern, and offering it would trade a sure
    /// target draw for a coin flip.
    pub fn find(&self, context: &[u32], cursor: usize) -> Result<Lookup, LookupError> {
        if self.max_tokens == 0 || self.window == 0 {
            return Err(LookupError::EmptyWindow);
        }
        let limit = cursor.min(context.len());
        if limit < self.window + 2 {
            return Err(LookupError::ContextTooShort {
                context: limit,
                window: self.window,
            });
        }

        let suffix = &context[limit - self.window..limit];
        // The earliest occurrence has to leave room for the suffix itself plus
        // at least one token to repeat after it.
        for start in (0..=limit - self.window - 2).rev() {
            if &context[start..start + self.window] != suffix {
                continue;
            }
            let from = start + self.window;
            // The offered run ends where the suffix being matched begins, not
            // at the cursor: the tokens between the earlier occurrence and this
            // suffix are what the context says comes next, and offering past
            // them would offer the suffix itself.
            //
            // An occurrence that reaches into the suffix has no tokens between
            // it and the suffix to offer, so the count below saturates at zero
            // and the skip below rejects it.
            let available = limit.saturating_sub(self.window).saturating_sub(from);
            let run = self.max_tokens.min(available);
            if run < 1 {
                continue;
            }
            return Ok(Lookup {
                tokens: context[from..from + run].to_vec(),
                source: start,
            });
        }

        Err(LookupError::ContextTooShort {
            context: limit,
            window: self.window,
        })
    }
}

/// What the round should do when the drafter proposed nothing usable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Degraded {
    /// Verify these fallback proposals instead.
    Verify(Lookup),
    /// Decode one row. This is the floor: progress never depends on the
    /// drafter or on the context happening to repeat.
    SingleRow,
}

/// Choose what a round does when the drafter produced no usable candidate.
///
/// The order is fixed: the drafter first, then the fallback, then the single
/// row. A caller that consulted the fallback before the drafter would pay for a
/// lookup on every round to discover it had nothing to say.
pub fn degrade(
    window: &LookupWindow,
    context: &[u32],
    cursor: usize,
    drafter_proposed: bool,
) -> Degraded {
    if drafter_proposed {
        return Degraded::Verify(Lookup {
            tokens: Vec::new(),
            source: cursor,
        });
    }
    match window.find(context, cursor) {
        Ok(lookup) if !lookup.is_empty() => Degraded::Verify(lookup),
        _ => Degraded::SingleRow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A context that genuinely repeats: the block `[0, 1, 2]` appears twice,
    /// and the tail after the first occurrence is `[8, 9]`.
    fn repeated() -> Vec<u32> {
        vec![4, 0, 1, 2, 8, 9, 4, 0, 1, 2]
    }

    #[test]
    fn a_repeated_suffix_offers_what_followed_it() {
        let context = repeated();
        // The window is 4, so the suffix is `[4, 0, 1, 2]`, which also occurs at
        // 0. What followed that occurrence was `[8, 9]`.
        let window = LookupWindow::new(4, 3);
        let lookup = window
            .find(&context, context.len())
            .expect("the four-token suffix repeats");
        assert_eq!(lookup.source, 0);
        assert_eq!(lookup.tokens, vec![8, 9]);
    }

    #[test]
    fn the_most_recent_occurrence_is_offered_first() {
        let context = vec![0, 0, 0, 9, 0, 0, 0, 8, 0, 0, 0];
        let window = LookupWindow::new(3, 1);
        // The suffix `[0, 0, 0]` occurs at 4 and at 0 and at 1; the one at 4 is
        // the most recent and is followed by `[8]`.
        let lookup = window
            .find(&context, context.len())
            .expect("0, 0, 0 repeats");
        assert_eq!(lookup.source, 4);
        assert_eq!(lookup.tokens, vec![8]);
    }

    #[test]
    fn a_single_repeated_token_is_not_offered() {
        // The suffix matches a run of one token before it, but the window's
        // suffix length keeps the match from ever being one long.
        let context = vec![7, 0, 0, 7];
        let window = LookupWindow::new(2, 2);
        assert!(
            window.find(&context, context.len()).is_err(),
            "no two-token suffix repeats here"
        );
    }

    #[test]
    fn an_occurrence_that_overlaps_the_suffix_offers_nothing() {
        // One run of a repeated token, so every occurrence of the suffix
        // reaches into it: the suffix is the last four tokens and the
        // occurrences are at 2, 1 and 0, each of them ending inside the
        // suffix. There are no tokens between any of them and the suffix to
        // offer, so the scan has to skip all three and report a miss.
        let context = vec![7; 8];
        let window = LookupWindow::new(4, 2);
        assert_eq!(
            window.find(&context, context.len()),
            Err(LookupError::ContextTooShort {
                context: 8,
                window: 4
            }),
            "a context whose occurrences all overlap the suffix offers nothing"
        );
    }

    #[test]
    fn an_overlapping_occurrence_is_skipped_and_a_genuine_one_is_offered() {
        // A period of three, so the suffix occurs every three tokens and the
        // occurrences nearest the cursor reach into the suffix itself. The
        // window is ten, so the occurrences are at 11, 8, 5 and 2: the first
        // three reach into the suffix and are skipped, and the fourth leaves
        // two tokens between it and the suffix, which is what the lookup
        // offers.
        let context = [1u32, 2, 3].repeat(8);
        let window = LookupWindow::new(10, 2);
        let lookup = window
            .find(&context, context.len())
            .expect("the ten-token suffix repeats before the cursor");
        assert_eq!(lookup.source, 2);
        assert_eq!(lookup.tokens, vec![1, 2]);
    }

    #[test]
    fn an_empty_window_offers_nothing() {
        let context = repeated();
        assert_eq!(
            LookupWindow::new(0, 4).find(&context, context.len()),
            Err(LookupError::EmptyWindow)
        );
        assert_eq!(
            LookupWindow::new(4, 0).find(&context, context.len()),
            Err(LookupError::EmptyWindow)
        );
    }

    #[test]
    fn a_context_too_short_for_the_window_offers_nothing() {
        let context = vec![1, 2];
        assert_eq!(
            LookupWindow::new(8, 3).find(&context, context.len()),
            Err(LookupError::ContextTooShort {
                context: 2,
                window: 8
            })
        );
    }

    #[test]
    fn a_context_that_never_repeats_offers_nothing() {
        let context = vec![9, 8, 7, 6, 5, 4, 3, 2, 1];
        assert!(
            LookupWindow::new(4, 2)
                .find(&context, context.len())
                .is_err(),
            "input that does not repeat has nothing to offer"
        );
    }

    #[test]
    fn nothing_at_or_after_the_cursor_is_consulted() {
        // The context is longer than the cursor. The tokens past the cursor are
        // the ones being predicted, so reading them would be reading the answer.
        let mut context = repeated();
        context.extend([99, 99, 99, 99]);
        let cursor = 10;
        let window = LookupWindow::new(4, 3);
        if let Ok(lookup) = window.find(&context, cursor) {
            assert!(
                lookup.tokens.iter().all(|t| *t != 99),
                "nothing at or after the cursor is offered"
            );
        }
    }

    #[test]
    fn a_usable_drafter_blocks_the_fallback() {
        let context = repeated();
        let window = LookupWindow::new(4, 3);
        match degrade(&window, &context, context.len(), true) {
            Degraded::Verify(lookup) => assert!(
                lookup.is_empty(),
                "the fallback is not consulted when the drafter proposed"
            ),
            other => panic!("a usable drafter must not degrade, got {other:?}"),
        }
    }

    #[test]
    fn a_round_with_nothing_to_repeat_falls_back_to_one_row() {
        let context = vec![9, 8, 7, 6, 5, 4, 3, 2, 1];
        assert_eq!(
            degrade(&LookupWindow::new(4, 2), &context, context.len(), false),
            Degraded::SingleRow,
            "progress must never depend on the drafter or on a repeat"
        );
    }

    #[test]
    fn a_round_with_a_repeat_verifies_the_lookup() {
        let context = repeated();
        match degrade(&LookupWindow::new(4, 3), &context, context.len(), false) {
            Degraded::Verify(lookup) => assert_eq!(lookup.tokens, vec![8, 9]),
            other => panic!("a repeat is verified like any proposal, got {other:?}"),
        }
    }

    #[test]
    fn the_offered_run_never_exceeds_the_maximum() {
        let context = vec![0, 0, 0, 8, 9, 9, 0, 0, 0];
        let lookup = LookupWindow::new(3, 1)
            .find(&context, context.len())
            .expect("0, 0, 0 repeats");
        assert_eq!(lookup.len(), 1, "the window caps the offered run");
    }

    #[test]
    fn the_default_window_is_small_and_deterministic() {
        assert_eq!(LookupWindow::default().window, DEFAULT_WINDOW);
        assert_eq!(DEFAULT_WINDOW, 8);
        assert_eq!(
            LookupWindow::default(),
            LookupWindow::new(DEFAULT_WINDOW, DEFAULT_WINDOW),
            "the default is a value, not a second rule"
        );
    }

    #[test]
    fn the_window_is_a_parameter_not_a_constant() {
        // The last four tokens are `[0, 0, 0, 1]`, which also occur at 0 and
        // are followed there by `8`. A five-token suffix reaches back into `8`
        // and matches nothing, so the window genuinely selects the match rather
        // than the lookup finding something at any width.
        let context = vec![0, 0, 0, 1, 8, 0, 0, 0, 1];
        assert!(
            LookupWindow::new(5, 1)
                .find(&context, context.len())
                .is_err(),
            "a five-token suffix matches no earlier occurrence"
        );
        let lookup = LookupWindow::new(4, 1)
            .find(&context, context.len())
            .expect("a four-token window sees the repeat");
        assert_eq!(lookup.source, 0);
        assert_eq!(lookup.tokens, vec![8]);
    }

    #[test]
    fn suffix_match_spans_prompt_generated_and_anchor_without_copying() {
        let prompt = [10u32, 20, 30, 40, 50, 60, 70, 80, 90];
        let generated = [99u32, 20, 30];
        let m = find_longest_suffix_match(&prompt, &generated, 40, 8)
            .expect("3-token suffix [20, 30, 40] matches prompt[1..=3]");
        assert_eq!(m.match_tokens, 3);
        assert_eq!(m.source_end, 3);
        assert_eq!(m.proposals, vec![50, 60, 70, 80, 90, 99, 20, 30]);
    }

    #[test]
    fn suffix_match_prefers_longer_match_and_most_recent_tie() {
        // Longer earlier match [1, 2, 3, 4] -> [100, 101] beats recent shorter [2, 3, 4] -> [200].
        let prompt = [1u32, 2, 3, 4, 100, 101, 9, 2, 3, 4, 200];
        let generated = [1u32, 2, 3];
        let m_long =
            find_longest_suffix_match(&prompt, &generated, 4, 2).expect("4-token match wins");
        assert_eq!(m_long.match_tokens, 4);
        assert_eq!(m_long.proposals, vec![100, 101]);

        // Equal-length tie resolves to the most recent occurrence.
        let tie_prompt = [5u32, 6, 7, 111, 8, 5, 6, 7, 222];
        let m_tie =
            find_longest_suffix_match(&tie_prompt, &[5, 6], 7, 1).expect("recent 3-token match");
        assert_eq!(m_tie.match_tokens, 3);
        assert_eq!(m_tie.proposals, vec![222]);
    }

    #[test]
    fn suffix_match_caps_at_max_length_and_rejects_two_token_repeats() {
        // Negative controls: 2-token repeat (< MIN_SUFFIX_MATCH_TOKENS) and zero proposal cap.
        assert_eq!(find_longest_suffix_match(&[1, 2, 99, 1], &[], 2, 4), None);
        assert_eq!(
            find_longest_suffix_match(&[1, 2, 3, 99, 1, 2], &[], 3, 0),
            None
        );

        // Adversarial repeated-token run exits early once `MAX_SUFFIX_MATCH_TOKENS` is hit
        // (`source_end == last - 1`, leaving `[anchor]` as the single non-future continuation).
        let repeated_run = vec![7u32; 20_000];
        let m = find_longest_suffix_match(&repeated_run, &[], 7, 6)
            .expect("repeated run matches capped suffix");
        assert_eq!(m.match_tokens, MAX_SUFFIX_MATCH_TOKENS);
        assert_eq!(m.proposals, vec![7]);

        // Long 100-token verbatim block repeat caps `match_tokens` at 64 and offers 6 tokens.
        let mut block_repeat: Vec<u32> = (1..=100).collect();
        block_repeat.extend(201..=210);
        let generated: Vec<u32> = (1..=99).collect();
        let m_block = find_longest_suffix_match(&block_repeat, &generated, 100, 6)
            .expect("100-token verbatim repeat");
        assert_eq!(m_block.match_tokens, MAX_SUFFIX_MATCH_TOKENS);
        assert_eq!(m_block.proposals, vec![201, 202, 203, 204, 205, 206]);
    }
}
