//! Model-agnostic thinking boundary resolution and zero-overhead budget state machine.
//!
//! [`ThinkingBoundary`] declaratively describes a model's thinking open/close
//! delimiters and forced closure token sequence (resolved once at model load from
//! the tokenizer/framing). [`ThinkingBudgetState`] enforces `thinking_budget` on
//! the CPU with zero steady-state GPU or speculative decoding overhead:
//! - While `thinking_tokens_emitted < budget`, only an O(1) integer counter and
//!   token boundary check run per emitted token — no logit masking and no
//!   disruption to GPU-only sampling or DFlash2 speculative decoding.
//! - Only on the single step where `thinking_tokens_emitted >= budget` while still
//!   inside thinking, accepted speculative tails past the budget are truncated via
//!   [`ThinkingBudgetState::preview_keep_len`] before KV/GDN/drafter commits, and
//!   `close_inject_tokens` are force-fed into the model state & output stream.

/// Declarative token boundary specification for a model's thinking blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingBoundary {
    /// Token sequence that opens a thinking region (e.g. `[<think>]` or
    /// `[<|content_thinking|>]`). May be empty when the prompt itself opens
    /// thinking and no explicit open token exists.
    pub open_tokens: Vec<u32>,
    /// Token sequence that naturally closes a thinking region (e.g.
    /// `[</think>]` or `[<|end_message|>]`).
    pub close_tokens: Vec<u32>,
    /// Token sequence force-fed into model state and output stream when the
    /// thinking budget expires while inside thinking (e.g. `\n</think>\n\n`
    /// or `[<|end_message|>, <|message_model|>, <|content_text|>]`).
    pub close_inject_tokens: Vec<u32>,
    /// Whether an enabled chat generation prompt already begins inside a
    /// thinking region before token 0 is generated.
    pub starts_in_thinking_by_default: bool,
}

impl ThinkingBoundary {
    /// Construct a validated [`ThinkingBoundary`].
    ///
    /// Returns `None` if `close_tokens` or `close_inject_tokens` is empty, since
    /// a thinking block cannot be closed without boundary tokens.
    pub fn new(
        open_tokens: Vec<u32>,
        close_tokens: Vec<u32>,
        close_inject_tokens: Vec<u32>,
        starts_in_thinking_by_default: bool,
    ) -> Option<Self> {
        if close_tokens.is_empty() || close_inject_tokens.is_empty() {
            return None;
        }
        Some(Self {
            open_tokens,
            close_tokens,
            close_inject_tokens,
            starts_in_thinking_by_default,
        })
    }

    /// Resolve a `ThinkingBoundary` for Qwen3.5 / ChatML thinking models.
    pub fn from_qwen3_5(
        open_id: Option<u32>,
        close_id: u32,
        close_inject_tokens: Vec<u32>,
    ) -> Self {
        let inject = if close_inject_tokens.is_empty() {
            vec![close_id]
        } else {
            close_inject_tokens
        };
        Self {
            open_tokens: open_id.into_iter().collect(),
            close_tokens: vec![close_id],
            close_inject_tokens: inject,
            starts_in_thinking_by_default: true,
        }
    }

    /// Resolve a `ThinkingBoundary` for Inkling2 structural chat framing.
    ///
    /// Returns `None` when the tokenizer does not define `<|content_thinking|>`
    /// or `<|end_message|>`.
    pub fn from_inkling2(
        content_thinking: Option<u32>,
        end_message: Option<u32>,
        message_model: Option<u32>,
        content_text: Option<u32>,
    ) -> Option<Self> {
        let open_id = content_thinking?;
        let close_id = end_message?;
        let close_inject_tokens = match (message_model, content_text) {
            (Some(model_id), Some(text_id)) => vec![close_id, model_id, text_id],
            _ => vec![close_id],
        };
        Some(Self {
            open_tokens: vec![open_id],
            close_tokens: vec![close_id],
            close_inject_tokens,
            starts_in_thinking_by_default: false,
        })
    }

    /// Resolve a `ThinkingBoundary` for `Hy4-flash` (`<think:opensource>` / `</think:opensource>`).
    ///
    /// Returns `None` when `close_id` (`</think:opensource>`) is absent from the tokenizer.
    pub fn from_hy4_flash(
        open_id: Option<u32>,
        close_id: Option<u32>,
        close_inject_tokens: Vec<u32>,
    ) -> Option<Self> {
        let close = close_id?;
        let inject = if close_inject_tokens.is_empty() {
            vec![close]
        } else {
            close_inject_tokens
        };
        Some(Self {
            open_tokens: open_id.into_iter().collect(),
            close_tokens: vec![close],
            close_inject_tokens: inject,
            starts_in_thinking_by_default: true,
        })
    }

    /// Resolve a `ThinkingBoundary` for `MiniCPM5` (`<think>` / `</think>`).
    ///
    /// Returns `None` when `close_id` (`</think>`) is absent from the tokenizer.
    pub fn from_minicpm5(
        open_id: Option<u32>,
        close_id: Option<u32>,
        close_inject_tokens: Vec<u32>,
    ) -> Option<Self> {
        let close = close_id?;
        let inject = if close_inject_tokens.is_empty() {
            vec![close]
        } else {
            close_inject_tokens
        };
        Some(Self {
            open_tokens: open_id.into_iter().collect(),
            close_tokens: vec![close],
            close_inject_tokens: inject,
            starts_in_thinking_by_default: true,
        })
    }

    /// Resolve a `ThinkingBoundary` for `Qwen4` (`<think>` / `</think>`).
    ///
    /// Returns `None` when `close_id` (`</think>`) is absent from the tokenizer.
    pub fn from_qwen4(
        open_id: Option<u32>,
        close_id: Option<u32>,
        close_inject_tokens: Vec<u32>,
    ) -> Option<Self> {
        let close = close_id?;
        let inject = if close_inject_tokens.is_empty() {
            vec![close]
        } else {
            close_inject_tokens
        };
        Some(Self {
            open_tokens: open_id.into_iter().collect(),
            close_tokens: vec![close],
            close_inject_tokens: inject,
            starts_in_thinking_by_default: true,
        })
    }

    /// Resolve a `ThinkingBoundary` for `DeepSeek-V4.1-Flash` (`<think>` / `</think>`).
    ///
    /// Returns `None` when `close_id` (`</think>`) is absent from the tokenizer.
    pub fn from_deepseek_v4_flash(
        open_id: Option<u32>,
        close_id: Option<u32>,
        close_inject_tokens: Vec<u32>,
    ) -> Option<Self> {
        let close = close_id?;
        let inject = if close_inject_tokens.is_empty() {
            vec![close]
        } else {
            close_inject_tokens
        };
        Some(Self {
            open_tokens: open_id.into_iter().collect(),
            close_tokens: vec![close],
            close_inject_tokens: inject,
            starts_in_thinking_by_default: true,
        })
    }

    /// Resolve a `ThinkingBoundary` for `MuseGlimmer` recipient-channel thinking
    /// (`to=self<|message|>...<|eom|>`).
    ///
    /// Generation prompts end at `<|start|>assistant`, so generation starts
    /// outside thinking (`starts_in_thinking_by_default = false`) and enters
    /// thinking once `open_tokens` (`to=self<|message|>`) is emitted. When the
    /// thinking budget expires while inside `to=self`, `close_inject_tokens`
    /// (`<|eom|><|start|>assistant to=user<|message|>`) closes the reasoning
    /// channel cleanly and transitions directly into the user-facing channel.
    pub fn from_muse_glimmer(
        open_tokens: Vec<u32>,
        eom_id: u32,
        close_inject_tokens: Vec<u32>,
    ) -> Option<Self> {
        if open_tokens.is_empty() {
            return None;
        }
        let inject = if close_inject_tokens.is_empty() {
            vec![eom_id]
        } else {
            close_inject_tokens
        };
        Some(Self {
            open_tokens,
            close_tokens: vec![eom_id],
            close_inject_tokens: inject,
            starts_in_thinking_by_default: false,
        })
    }

    /// Resolve a `ThinkingBoundary` for Mistral 5 (`mistral_large5`, `[THINK]` / `[/THINK]`).
    ///
    /// Under `reasoning_effort = "high"` or `"max"` (the default), the chat
    /// template ends the prompt with `[THINK]`, so [`Self::starts_in_thinking_for_prompt`]
    /// sees an unclosed `[THINK]` and begins in [`ThinkingPhase::InThinking`].
    /// Under `reasoning_effort = "low"` (`none`/`minimal`), the chat template
    /// ends at `[/INST]` without an unclosed `[THINK]`, so generation begins in
    /// [`ThinkingPhase::Outside`] and transitions into [`ThinkingPhase::InThinking`]
    /// only if the model explicitly emits `[THINK]`.
    ///
    /// Returns `None` when `close_id` (`[/THINK]`) is absent from the tokenizer.
    pub fn from_mistral_large5(
        open_id: Option<u32>,
        close_id: Option<u32>,
        close_inject_tokens: Vec<u32>,
    ) -> Option<Self> {
        let close = close_id?;
        let inject = if close_inject_tokens.is_empty() {
            vec![close]
        } else {
            close_inject_tokens
        };
        Some(Self {
            open_tokens: open_id.into_iter().collect(),
            close_tokens: vec![close],
            close_inject_tokens: inject,
            starts_in_thinking_by_default: true,
        })
    }

    /// Determine whether Mistral 5 generation begins inside `[THINK]` given the
    /// normalized `reasoning_effort` (`"low"` vs `"high"`/`"max"`), optional
    /// `enable_thinking`, and tokenized `prompt_tokens`.
    ///
    /// Matches `normalize_reasoning_effort` in `crates/models/mistral_large5/src/chat.rs`:
    /// - `enable_thinking == Some(false)` or `reasoning_effort == "low"` (normalized from
    ///   `"none"`/`"minimal"`) on chat requests never starts inside `[THINK]`,
    /// - `"high"` / `"max"` / default on chat requests starts inside `[THINK]`
    ///   when the prompt ends with an unclosed `[THINK]` (or when `open_tokens`
    ///   is empty).
    pub fn starts_in_thinking_for_mistral_effort(
        &self,
        is_chat: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
        prompt_tokens: &[u32],
    ) -> bool {
        if enable_thinking == Some(false) {
            return false;
        }
        if is_chat
            && reasoning_effort.is_some_and(|e| {
                let trimmed = e.trim();
                trimmed.eq_ignore_ascii_case("low")
                    || trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("minimal")
            })
        {
            return false;
        }
        self.starts_in_thinking_for_prompt(is_chat, enable_thinking, prompt_tokens)
    }

    /// Build a [`ThinkingBudgetState`] for Mistral 5 respecting `reasoning_effort`
    /// (`"low"` starts outside `[THINK]`, `"high"`/`"max"` starts inside `[THINK]`).
    ///
    /// Mirrors [`Self::build_budget_state`]: chat requests with
    /// `enable_thinking == Some(false)` synthesize a `0`-token thinking budget;
    /// non-chat requests only activate budget enforcement when an explicit
    /// `thinking_budget` is provided.
    pub fn build_mistral_budget_state(
        &self,
        is_chat: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
        thinking_budget: Option<usize>,
        prompt_tokens: &[u32],
    ) -> Option<ThinkingBudgetState> {
        let budget = if is_chat && enable_thinking == Some(false) {
            Some(0)
        } else {
            thinking_budget
        }?;
        let starts_in_thinking = self.starts_in_thinking_for_mistral_effort(
            is_chat,
            enable_thinking,
            reasoning_effort,
            prompt_tokens,
        );
        Some(ThinkingBudgetState::new(
            self.clone(),
            budget,
            starts_in_thinking,
        ))
    }

    /// Determine whether generation starts inside thinking for `prompt_tokens`.
    ///
    /// Handles:
    /// - Explicit `enable_thinking: Some(false)` -> `false`
    /// - Qwen3.5 chat with thinking enabled (`<think>\n` at prompt tail) -> `true`
    /// - Qwen3.5 chat with thinking disabled (`<think>\n\n</think>\n\n`) -> `false`
    /// - Non-thinking / fallback templates without unclosed `open_tokens` -> `false`
    /// - Inkling2 (`starts_in_thinking_by_default == false`) -> `false`
    /// - Raw `prompt` ending inside an unclosed `open_tokens` block -> `true`
    pub fn starts_in_thinking_for_prompt(
        &self,
        is_chat: bool,
        enable_thinking: Option<bool>,
        prompt_tokens: &[u32],
    ) -> bool {
        if enable_thinking == Some(false) {
            return false;
        }
        if is_chat && !self.starts_in_thinking_by_default {
            return false;
        }
        if self.open_tokens.is_empty() {
            return is_chat && self.starts_in_thinking_by_default;
        }
        has_unclosed_sequence(prompt_tokens, &self.open_tokens, &self.close_tokens)
    }

    /// Build a [`ThinkingBudgetState`] for a request when either `thinking_budget`
    /// is specified or `enable_thinking == Some(false)` on a chat request.
    ///
    /// Enforcing budget `0` on `enable_thinking == Some(false)` guarantees that
    /// models whose chat template treats disabled thinking as a soft hint still
    /// close immediately if they emit an open-thinking marker, while adding
    /// zero GPU overhead when they do not.
    pub fn build_budget_state(
        &self,
        is_chat: bool,
        enable_thinking: Option<bool>,
        thinking_budget: Option<usize>,
        prompt_tokens: &[u32],
    ) -> Option<ThinkingBudgetState> {
        let budget = if is_chat && enable_thinking == Some(false) {
            Some(0)
        } else {
            thinking_budget
        }?;
        let starts_in_thinking =
            self.starts_in_thinking_for_prompt(is_chat, enable_thinking, prompt_tokens);
        Some(ThinkingBudgetState::new(
            self.clone(),
            budget,
            starts_in_thinking,
        ))
    }

    /// Token slice to inject when closing thinking.
    ///
    /// When `thinking_tokens_emitted == 0` (immediate closure on `budget == 0`),
    /// trims any leading tokens before `close_tokens[0]` (such as a leading `\n`
    /// before `</think>`) so empty reasoning does not receive stray newlines.
    fn injection_tokens(&self, thinking_tokens_emitted: usize) -> &[u32] {
        if thinking_tokens_emitted == 0 {
            if let Some(first_close) = self.close_tokens.first() {
                if let Some(pos) = self
                    .close_inject_tokens
                    .iter()
                    .position(|tok| tok == first_close)
                {
                    if pos > 0 {
                        return &self.close_inject_tokens[pos..];
                    }
                }
            }
        }
        &self.close_inject_tokens
    }
}

/// Phase of [`ThinkingBudgetState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingPhase {
    /// Generation is currently outside any thinking block.
    Outside,
    /// Generation is currently inside a thinking block.
    InThinking,
    /// Thinking has ended (either naturally via `close_tokens` or by budget).
    Closed,
}

/// Action returned by [`ThinkingBudgetState::observe_token`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingStepOutcome {
    /// Continue normal sampling and speculative decoding.
    Continue,
    /// Thinking budget was reached on this token; the caller must inject the
    /// boundary's `close_inject_tokens` before sampling the next model token.
    TriggerClose,
}

/// Lightweight per-request CPU state machine enforcing `thinking_budget`.
#[derive(Debug, Clone)]
pub struct ThinkingBudgetState {
    boundary: ThinkingBoundary,
    budget: usize,
    phase: ThinkingPhase,
    thinking_tokens_emitted: usize,
    pending_close: bool,
    tail: Vec<u32>,
    max_marker_len: usize,
}

impl ThinkingBudgetState {
    /// Create a budget state machine for a request.
    pub fn new(boundary: ThinkingBoundary, budget: usize, starts_in_thinking: bool) -> Self {
        let max_marker_len = boundary
            .open_tokens
            .len()
            .max(boundary.close_tokens.len())
            .max(1);
        let phase = if starts_in_thinking {
            ThinkingPhase::InThinking
        } else {
            ThinkingPhase::Outside
        };
        let pending_close = phase == ThinkingPhase::InThinking && budget == 0;
        Self {
            boundary,
            budget,
            phase,
            thinking_tokens_emitted: 0,
            pending_close,
            tail: if max_marker_len > 1 {
                Vec::with_capacity(max_marker_len)
            } else {
                Vec::new()
            },
            max_marker_len,
        }
    }

    /// Construct using `boundary.starts_in_thinking_by_default`.
    pub fn from_boundary(boundary: ThinkingBoundary, budget: usize) -> Self {
        let starts = boundary.starts_in_thinking_by_default;
        Self::new(boundary, budget, starts)
    }

    /// Configured thinking token budget.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Number of thinking tokens emitted so far (excluding boundary delimiters).
    pub fn thinking_tokens_emitted(&self) -> usize {
        self.thinking_tokens_emitted
    }

    /// Current thinking phase.
    pub fn phase(&self) -> ThinkingPhase {
        self.phase
    }

    /// True while generation is actively inside a thinking block.
    pub fn is_in_thinking(&self) -> bool {
        self.phase == ThinkingPhase::InThinking
    }

    /// True once thinking has closed (naturally or due to budget).
    pub fn is_closed(&self) -> bool {
        self.phase == ThinkingPhase::Closed
    }

    /// True before token 0 when the prompt starts inside thinking and `budget == 0`.
    pub fn needs_immediate_close(&self) -> bool {
        self.phase == ThinkingPhase::InThinking && self.budget == 0 && self.pending_close
    }

    /// True when a forced closure injection is queued to run before the next forward.
    pub fn has_pending_close(&self) -> bool {
        self.pending_close
    }

    /// Consume the queued forced closure and return the tokens to inject into the
    /// model state and output stream.
    pub fn take_pending_close(&mut self) -> Vec<u32> {
        self.pending_close = false;
        self.phase = ThinkingPhase::Closed;
        self.tail.clear();
        self.boundary
            .injection_tokens(self.thinking_tokens_emitted)
            .to_vec()
    }

    /// Advance the state machine with one newly emitted token.
    ///
    /// Runs in O(1) CPU time (single integer comparison in the common 1-token
    /// marker case) with zero allocation.
    pub fn observe_token(&mut self, token: u32) -> ThinkingStepOutcome {
        match self.phase {
            ThinkingPhase::Closed => ThinkingStepOutcome::Continue,
            ThinkingPhase::Outside => {
                if matches_marker(
                    &mut self.tail,
                    self.max_marker_len,
                    token,
                    &self.boundary.open_tokens,
                ) {
                    self.phase = ThinkingPhase::InThinking;
                    self.tail.clear();
                    if self.thinking_tokens_emitted >= self.budget {
                        self.pending_close = true;
                        return ThinkingStepOutcome::TriggerClose;
                    }
                }
                ThinkingStepOutcome::Continue
            }
            ThinkingPhase::InThinking => {
                if matches_marker(
                    &mut self.tail,
                    self.max_marker_len,
                    token,
                    &self.boundary.close_tokens,
                ) {
                    self.phase = ThinkingPhase::Closed;
                    self.pending_close = false;
                    self.tail.clear();
                    return ThinkingStepOutcome::Continue;
                }
                self.thinking_tokens_emitted += 1;
                if self.thinking_tokens_emitted >= self.budget {
                    self.pending_close = true;
                    ThinkingStepOutcome::TriggerClose
                } else {
                    ThinkingStepOutcome::Continue
                }
            }
        }
    }

    /// Purely preview how many tokens of a speculative block `emitted` may be
    /// kept without exceeding `budget`.
    ///
    /// If the block exits thinking naturally before hitting `budget`, or never
    /// reaches `budget`, returns `emitted.len()`. If token `i` hits the budget
    /// while still inside thinking, returns `i + 1` so any accepted speculative
    /// tail past `i` is truncated before committing KV/GDN/drafter state.
    pub fn preview_keep_len(&self, emitted: &[u32]) -> usize {
        if self.phase == ThinkingPhase::Closed || emitted.is_empty() {
            return emitted.len();
        }
        let mut sim = self.clone();
        for (idx, &tok) in emitted.iter().enumerate() {
            if sim.observe_token(tok) == ThinkingStepOutcome::TriggerClose {
                return idx + 1;
            }
        }
        emitted.len()
    }
}

fn matches_marker(tail: &mut Vec<u32>, max_marker_len: usize, token: u32, marker: &[u32]) -> bool {
    if marker.is_empty() {
        return false;
    }
    if max_marker_len == 1 {
        return marker.len() == 1 && marker[0] == token;
    }
    if tail.len() == max_marker_len {
        tail.remove(0);
    }
    tail.push(token);
    tail.ends_with(marker)
}

fn rfind_subslice(haystack: &[u32], needle: &[u32]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

fn has_unclosed_sequence(tokens: &[u32], open: &[u32], close: &[u32]) -> bool {
    let Some(last_open) = rfind_subslice(tokens, open) else {
        return false;
    };
    match rfind_subslice(tokens, close) {
        Some(last_close) => last_open > last_close,
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const THINK_OPEN: u32 = 248_068;
    const THINK_CLOSE: u32 = 248_069;
    const NL: u32 = 198;
    const NL2: u32 = 271;

    const INK_MODEL: u32 = 200_001;
    const INK_TEXT: u32 = 200_004;
    const INK_THINK: u32 = 200_008;
    const INK_END_MSG: u32 = 200_010;

    fn qwen_boundary() -> ThinkingBoundary {
        ThinkingBoundary::from_qwen3_5(Some(THINK_OPEN), THINK_CLOSE, vec![NL, THINK_CLOSE, NL2])
    }

    fn inkling_boundary() -> ThinkingBoundary {
        ThinkingBoundary::from_inkling2(
            Some(INK_THINK),
            Some(INK_END_MSG),
            Some(INK_MODEL),
            Some(INK_TEXT),
        )
        .expect("inkling boundary")
    }

    #[test]
    fn exact_token_counting_and_budget_triggered_closure_qwen() {
        let mut state = ThinkingBudgetState::from_boundary(qwen_boundary(), 4);
        assert!(state.is_in_thinking());
        assert!(!state.needs_immediate_close());

        assert_eq!(state.observe_token(10), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(11), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(12), ThinkingStepOutcome::Continue);
        assert_eq!(state.thinking_tokens_emitted(), 3);
        assert!(!state.has_pending_close());

        assert_eq!(state.observe_token(13), ThinkingStepOutcome::TriggerClose);
        assert_eq!(state.thinking_tokens_emitted(), 4);
        assert!(state.has_pending_close());

        let injected = state.take_pending_close();
        assert_eq!(injected, vec![NL, THINK_CLOSE, NL2]);
        assert!(state.is_closed());
        assert!(!state.has_pending_close());

        // Subsequent answer tokens stay outside thinking and never re-trigger.
        assert_eq!(state.observe_token(20), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(21), ThinkingStepOutcome::Continue);
        assert_eq!(state.thinking_tokens_emitted(), 4);
    }

    #[test]
    fn natural_close_exits_thinking_without_injection() {
        let mut state = ThinkingBudgetState::from_boundary(qwen_boundary(), 10);
        assert_eq!(state.observe_token(10), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(11), ThinkingStepOutcome::Continue);
        assert_eq!(
            state.observe_token(THINK_CLOSE),
            ThinkingStepOutcome::Continue
        );
        assert!(state.is_closed());
        assert!(!state.has_pending_close());
        assert_eq!(state.thinking_tokens_emitted(), 2);

        // Even many answer tokens afterwards never trigger close injection.
        for tok in 100..130 {
            assert_eq!(state.observe_token(tok), ThinkingStepOutcome::Continue);
        }
        assert!(!state.has_pending_close());
    }

    #[test]
    fn natural_close_on_final_budget_token_wins_without_duplicate_close() {
        let mut state = ThinkingBudgetState::from_boundary(qwen_boundary(), 3);
        assert_eq!(state.observe_token(10), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(11), ThinkingStepOutcome::Continue);
        assert_eq!(
            state.observe_token(THINK_CLOSE),
            ThinkingStepOutcome::Continue
        );
        assert!(state.is_closed());
        assert!(!state.has_pending_close());
    }

    #[test]
    fn speculative_block_truncation_keeps_at_most_budget_tokens() {
        let mut state = ThinkingBudgetState::from_boundary(qwen_boundary(), 5);
        assert_eq!(state.observe_token(1), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(2), ThinkingStepOutcome::Continue);
        assert_eq!(state.thinking_tokens_emitted(), 2);

        // Speculative round proposes & verifies 6 tokens; only 3 remain in budget.
        let spec_emitted = [3, 4, 5, 6, 7, 8];
        let keep_len = state.preview_keep_len(&spec_emitted);
        assert_eq!(keep_len, 3);

        for &tok in &spec_emitted[..keep_len] {
            let outcome = state.observe_token(tok);
            if tok == 5 {
                assert_eq!(outcome, ThinkingStepOutcome::TriggerClose);
            } else {
                assert_eq!(outcome, ThinkingStepOutcome::Continue);
            }
        }
        assert_eq!(state.thinking_tokens_emitted(), 5);
        assert_eq!(state.take_pending_close(), vec![NL, THINK_CLOSE, NL2]);
    }

    #[test]
    fn speculative_block_with_natural_close_keeps_entire_block() {
        let state = ThinkingBudgetState::from_boundary(qwen_boundary(), 5);
        let spec_emitted = [1, 2, THINK_CLOSE, 30, 31, 32, 33, 34];
        assert_eq!(state.preview_keep_len(&spec_emitted), spec_emitted.len());
    }

    #[test]
    fn budget_zero_on_qwen_requests_immediate_close_without_leading_newline() {
        let mut state = ThinkingBudgetState::from_boundary(qwen_boundary(), 0);
        assert!(state.needs_immediate_close());
        assert!(state.has_pending_close());
        assert_eq!(state.take_pending_close(), vec![THINK_CLOSE, NL2]);
        assert!(state.is_closed());
        assert!(!state.needs_immediate_close());
    }

    #[test]
    fn inkling_boundary_enters_on_content_thinking_and_injects_full_transition() {
        let mut state = ThinkingBudgetState::from_boundary(inkling_boundary(), 2);
        assert!(!state.is_in_thinking());
        assert!(!state.needs_immediate_close());

        // `<|message_model|>` stays outside thinking.
        assert_eq!(
            state.observe_token(INK_MODEL),
            ThinkingStepOutcome::Continue
        );
        assert!(!state.is_in_thinking());

        // `<|content_thinking|>` opens thinking.
        assert_eq!(
            state.observe_token(INK_THINK),
            ThinkingStepOutcome::Continue
        );
        assert!(state.is_in_thinking());
        assert_eq!(state.thinking_tokens_emitted(), 0);

        // Two thinking tokens exhaust budget = 2.
        assert_eq!(state.observe_token(42), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(43), ThinkingStepOutcome::TriggerClose);
        assert_eq!(
            state.take_pending_close(),
            vec![INK_END_MSG, INK_MODEL, INK_TEXT]
        );
        assert!(state.is_closed());
    }

    #[test]
    fn inkling_direct_text_response_never_triggers_thinking_budget() {
        let mut state = ThinkingBudgetState::from_boundary(inkling_boundary(), 2);
        let tokens = [INK_MODEL, INK_TEXT, 100, 101, 102, 103, INK_END_MSG];
        assert_eq!(state.preview_keep_len(&tokens), tokens.len());
        for &tok in &tokens {
            assert_eq!(state.observe_token(tok), ThinkingStepOutcome::Continue);
        }
        assert!(!state.has_pending_close());
        assert_eq!(state.thinking_tokens_emitted(), 0);
    }

    #[test]
    fn inkling_budget_zero_closes_immediately_if_model_opens_thinking() {
        let mut state = ThinkingBudgetState::from_boundary(inkling_boundary(), 0);
        let emitted = [INK_MODEL, INK_THINK, 50, 51, 52];
        assert_eq!(state.preview_keep_len(&emitted), 2);
        assert_eq!(
            state.observe_token(INK_MODEL),
            ThinkingStepOutcome::Continue
        );
        assert_eq!(
            state.observe_token(INK_THINK),
            ThinkingStepOutcome::TriggerClose
        );
        assert_eq!(
            state.take_pending_close(),
            vec![INK_END_MSG, INK_MODEL, INK_TEXT]
        );
    }

    #[test]
    fn model_without_thinking_boundary_returns_none() {
        assert!(ThinkingBoundary::new(vec![], vec![], vec![], false).is_none());
        assert!(ThinkingBoundary::from_inkling2(None, Some(1), Some(2), Some(3)).is_none());
        assert!(ThinkingBoundary::from_inkling2(Some(1), None, Some(2), Some(3)).is_none());
    }

    #[test]
    fn multi_token_open_and_close_markers_match_across_tokens() {
        let boundary = ThinkingBoundary::new(vec![10, 11], vec![20, 21], vec![20, 21, 99], false)
            .expect("valid boundary");
        let mut state = ThinkingBudgetState::from_boundary(boundary, 5);
        assert_eq!(state.observe_token(10), ThinkingStepOutcome::Continue);
        assert!(!state.is_in_thinking());
        assert_eq!(state.observe_token(11), ThinkingStepOutcome::Continue);
        assert!(state.is_in_thinking());

        assert_eq!(state.observe_token(50), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(20), ThinkingStepOutcome::Continue);
        assert!(state.is_in_thinking());
        assert_eq!(state.observe_token(21), ThinkingStepOutcome::Continue);
        assert!(state.is_closed());
    }

    #[test]
    fn prompt_tail_detection_distinguishes_enabled_vs_disabled_qwen() {
        let b = qwen_boundary();
        let enabled_prompt = vec![1, 2, THINK_OPEN, NL];
        let disabled_prompt = vec![1, 2, THINK_OPEN, NL2, THINK_CLOSE, NL2];
        let plain_prompt = vec![1, 2, 3, 4];

        assert!(b.starts_in_thinking_for_prompt(true, None, &enabled_prompt));
        assert!(b.starts_in_thinking_for_prompt(true, Some(true), &enabled_prompt));
        assert!(!b.starts_in_thinking_for_prompt(true, Some(false), &enabled_prompt));
        assert!(!b.starts_in_thinking_for_prompt(true, None, &disabled_prompt));
        assert!(!b.starts_in_thinking_for_prompt(true, None, &plain_prompt));
        assert!(b.starts_in_thinking_for_prompt(false, None, &enabled_prompt));
        assert!(!b.starts_in_thinking_for_prompt(false, None, &plain_prompt));
    }

    #[test]
    fn build_budget_state_enforces_zero_budget_when_chat_disables_thinking() {
        let b = ThinkingBoundary::from_inkling2(
            Some(200_008),
            Some(200_010),
            Some(200_001),
            Some(200_004),
        )
        .expect("inkling boundary");
        assert!(b.build_budget_state(true, None, None, &[1, 2]).is_none());

        let mut state = b
            .build_budget_state(true, Some(false), None, &[1, 2])
            .expect("enable_thinking=false should install zero-budget guard");
        assert_eq!(
            state.observe_token(200_008),
            ThinkingStepOutcome::TriggerClose
        );
        assert_eq!(state.take_pending_close(), vec![200_010, 200_001, 200_004]);
    }

    #[test]
    fn hy4_flash_boundary_handles_think_and_no_think_prompts() {
        let b =
            ThinkingBoundary::from_hy4_flash(Some(120_029), Some(120_030), vec![198, 120_030, 198])
                .expect("hy4 boundary");
        let think_prompt = vec![120_000, 10, 120_001, 120_029];
        let no_think_prompt = vec![120_000, 10, 120_001, 120_029, 120_030];

        assert!(b.starts_in_thinking_for_prompt(true, None, &think_prompt));
        assert!(!b.starts_in_thinking_for_prompt(true, None, &no_think_prompt));
        assert!(!b.starts_in_thinking_for_prompt(true, Some(false), &think_prompt));

        let mut state = b
            .build_budget_state(true, None, Some(2), &think_prompt)
            .expect("budget=2 active");
        assert!(state.is_in_thinking());
        assert_eq!(state.observe_token(42), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(43), ThinkingStepOutcome::TriggerClose);
        assert_eq!(state.take_pending_close(), vec![198, 120_030, 198]);
    }

    #[test]
    fn deepseek_v4_flash_boundary_handles_enabled_and_disabled_prompts() {
        let b = ThinkingBoundary::from_deepseek_v4_flash(Some(10), Some(11), vec![12, 11, 12])
            .expect("deepseek_v4_flash boundary");
        let enabled_prompt = vec![0, 5, 6, 10]; // ends in <think>
        let disabled_prompt = vec![0, 5, 6, 11]; // ends in </think>

        assert!(b.starts_in_thinking_for_prompt(true, None, &enabled_prompt));
        assert!(!b.starts_in_thinking_for_prompt(true, None, &disabled_prompt));
        assert!(!b.starts_in_thinking_for_prompt(true, Some(false), &enabled_prompt));

        let mut state = b
            .build_budget_state(true, None, Some(2), &enabled_prompt)
            .expect("budget=2 active");
        assert!(state.is_in_thinking());
        assert_eq!(state.observe_token(42), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(43), ThinkingStepOutcome::TriggerClose);
        assert_eq!(state.take_pending_close(), vec![12, 11, 12]);
        assert!(state.is_closed());
    }

    #[test]
    fn mistral_large5_boundary_handles_low_high_max_efforts() {
        const M_THINK_OPEN: u32 = 34;
        const M_THINK_CLOSE: u32 = 35;
        const M_INST_CLOSE: u32 = 4;

        let b = ThinkingBoundary::from_mistral_large5(
            Some(M_THINK_OPEN),
            Some(M_THINK_CLOSE),
            vec![M_THINK_CLOSE],
        )
        .expect("mistral boundary");

        // `high` / `max` chat prompt ends with `[THINK]`.
        let high_prompt = vec![1, 3, 100, M_INST_CLOSE, M_THINK_OPEN];
        // Multi-turn `low` chat prompt has a closed earlier `[THINK]...[/THINK]` and ends with `[/INST]`.
        let low_prompt = vec![
            1,
            3,
            100,
            M_INST_CLOSE,
            M_THINK_OPEN,
            50,
            M_THINK_CLOSE,
            2,
            3,
            101,
            M_INST_CLOSE,
        ];

        assert!(b.starts_in_thinking_for_mistral_effort(true, None, None, &high_prompt));
        assert!(b.starts_in_thinking_for_mistral_effort(true, None, Some("high"), &high_prompt));
        assert!(b.starts_in_thinking_for_mistral_effort(true, None, Some("max"), &high_prompt));
        assert!(!b.starts_in_thinking_for_mistral_effort(true, None, Some("low"), &low_prompt));
        assert!(!b.starts_in_thinking_for_mistral_effort(true, None, Some("none"), &high_prompt));
        assert!(!b.starts_in_thinking_for_mistral_effort(
            true,
            None,
            Some("minimal"),
            &high_prompt
        ));
        assert!(!b.starts_in_thinking_for_mistral_effort(
            true,
            Some(false),
            Some("high"),
            &high_prompt
        ));

        // Under `high` with budget=2, starts in thinking and injects `[/THINK]` on token 2.
        let mut high_state = b
            .build_mistral_budget_state(true, None, Some("high"), Some(2), &high_prompt)
            .expect("high budget active");
        assert!(high_state.is_in_thinking());
        assert_eq!(high_state.observe_token(40), ThinkingStepOutcome::Continue);
        assert_eq!(
            high_state.observe_token(41),
            ThinkingStepOutcome::TriggerClose
        );
        assert_eq!(high_state.take_pending_close(), vec![M_THINK_CLOSE]);
        assert!(high_state.is_closed());

        // Under `low` with budget=2, starts outside thinking; direct answer never triggers close.
        let mut low_state = b
            .build_mistral_budget_state(true, None, Some("low"), Some(2), &low_prompt)
            .expect("low budget active");
        assert!(!low_state.is_in_thinking());
        assert_eq!(low_state.observe_token(60), ThinkingStepOutcome::Continue);
        assert_eq!(low_state.observe_token(61), ThinkingStepOutcome::Continue);
        assert!(!low_state.has_pending_close());

        // If the model explicitly emits `[THINK]` under `low`, budget=2 still enforces closure.
        assert_eq!(
            low_state.observe_token(M_THINK_OPEN),
            ThinkingStepOutcome::Continue
        );
        assert!(low_state.is_in_thinking());
        assert_eq!(low_state.observe_token(70), ThinkingStepOutcome::Continue);
        assert_eq!(
            low_state.observe_token(71),
            ThinkingStepOutcome::TriggerClose
        );
        assert_eq!(low_state.take_pending_close(), vec![M_THINK_CLOSE]);

        // Missing close token returns None.
        assert!(ThinkingBoundary::from_mistral_large5(Some(M_THINK_OPEN), None, vec![]).is_none());
    }
}
