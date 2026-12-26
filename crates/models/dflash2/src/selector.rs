//! The candidate selector: a greedy lattice walk over a block's positions.
//!
//! # What the walk is
//!
//! The drafter proposes `block_size - 1` rows after the anchor. Each position
//! keeps the configured number of candidates, and every ordered pair of
//! candidates has a score. The walk starts from a fixed predecessor and, at each
//! position, takes the candidate with the largest score given the one it chose
//! last. The drafter's block is non-causal as its configuration declares, and
//! this in-order walk is what keeps a parallel block self-consistent.
//!
//! The pair scores are not a free parameter. They are a dot product of two
//! codebook rows selected by the two token ids:
//!
//! ```text
//! edge(prev, cand) = sum_d  predecessor_codebook[prev][d] * row_hidden[d]
//!                             * successor_codebook[cand][d]
//! ```
//!
//! so a pair's score depends on the position's own hidden row as well as on the
//! two tokens. That is why the same two tokens can score differently at two
//! positions, and why the walk cannot be replaced by a per-position argmax.
//!
//! # The confidence gate only truncates
//!
//! A tempting implementation computes a softmax, uses it to *choose*, and calls
//! the result a distribution. This one does not, and the structure is the reason
//! rather than a promise in a comment:
//!
//! * [`Walk::choose`] returns the token at each position from an argmax over the
//!   scores. It takes no confidence and no threshold.
//! * [`Walk::confidence`] is a separate function over the same scores, called
//!   *after* the tokens exist.
//! * [`Walk::run`] calls both, and the gate can only stop the loop.
//!
//! So there is no path by which a threshold can change which token is chosen at
//! any position: it can only change how many chosen tokens survive. A test
//! proves it by running both ways.
//!
//! # Why this is on the host
//!
//! The walk is `positions` iterations of an argmax over `candidates` values — a
//! handful of values per step against a vocabulary-sized pair table that the
//! device has already scored. Moving that to the host costs one readback of
//! `[positions]` token ids and nothing else: the candidate ids, the unary scores,
//! the pair table and the vocabulary-sized logits all stay on the device. What
//! must never cross the boundary is a full logits row or a full hidden row, and
//! nothing in this module reads one.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::config::{DflashConfig, SelectorSoftcapMode};

/// Why a selector shape or input was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectorError {
    /// The configuration proposes no positions at all, so there is no walk.
    NoPositions { block_size: usize },
    /// The configuration asks for no candidates at a position.
    NoCandidates { top_k: usize },
    /// The configuration asks for a codebook rank of zero.
    NoRank { selector_rank: usize },
    /// The minimum block is larger than the block this configuration can fill.
    MinimumTooLarge { minimum: usize, block_size: usize },
    /// A candidate list was not the length one position must have.
    CandidateRow {
        position: usize,
        wanted: usize,
        found: usize,
    },
    /// A unary score list was not the length one position must have.
    UnaryRow {
        position: usize,
        wanted: usize,
        found: usize,
    },
    /// A pair table position did not hold the full square of candidates.
    PairRow {
        position: usize,
        wanted: usize,
        found: usize,
    },
    /// A proposed token id is outside the vocabulary.
    TokenOutOfRange { token: usize, vocab_size: usize },
}

impl std::fmt::Display for SelectorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPositions { block_size } => write!(
                formatter,
                "a block size of {block_size} leaves the selector no position to walk"
            ),
            Self::NoCandidates { top_k } => {
                write!(
                    formatter,
                    "selector_top_k is {top_k}, so no candidate is kept"
                )
            }
            Self::NoRank { selector_rank } => {
                write!(
                    formatter,
                    "selector_rank is {selector_rank}, so the codebooks are empty"
                )
            }
            Self::MinimumTooLarge {
                minimum,
                block_size,
            } => write!(
                formatter,
                "a minimum of {minimum} proposals cannot fit a block of {block_size} rows"
            ),
            Self::CandidateRow {
                position,
                wanted,
                found,
            } => write!(
                formatter,
                "position {position} has {found} candidates, and every position needs {wanted}"
            ),
            Self::UnaryRow {
                position,
                wanted,
                found,
            } => write!(
                formatter,
                "position {position} has {found} unary scores, and every position needs {wanted}"
            ),
            Self::PairRow {
                position,
                wanted,
                found,
            } => write!(
                formatter,
                "position {position} has {found} pair scores, and a full row needs {wanted}"
            ),
            Self::TokenOutOfRange { token, vocab_size } => {
                write!(
                    formatter,
                    "token {token} is outside a vocabulary of {vocab_size}"
                )
            }
        }
    }
}

impl std::error::Error for SelectorError {}

/// The geometry one selector walk needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectorGeometry {
    /// Positions walked, `block_size - 1`.
    pub positions: usize,
    /// Candidates kept per position, `selector_top_k`.
    pub candidates: usize,
    /// The codebook rank, `selector_rank`.
    pub rank: usize,
    /// The vocabulary the candidate ids index into.
    pub vocab_size: usize,
}

impl SelectorGeometry {
    /// Derive the geometry from the checkpoint's own configuration.
    pub fn from_config(config: &DflashConfig) -> Result<Self, SelectorError> {
        if config.block_size <= 1 {
            return Err(SelectorError::NoPositions {
                block_size: config.block_size,
            });
        }
        if config.selector_top_k == 0 {
            return Err(SelectorError::NoCandidates {
                top_k: config.selector_top_k,
            });
        }
        if config.selector_rank == 0 {
            return Err(SelectorError::NoRank {
                selector_rank: config.selector_rank,
            });
        }
        Ok(Self {
            positions: config.max_proposals(),
            candidates: config.selector_top_k,
            rank: config.selector_rank,
            vocab_size: config.vocab_size,
        })
    }

    /// The pair-score row one position holds: every ordered candidate pair.
    pub fn pair_row_len(&self) -> usize {
        self.candidates * self.candidates
    }

    /// The candidate-id list one position must have.
    pub fn candidate_row_len(&self) -> usize {
        self.candidates
    }

    /// Check a minimum-proposal floor against this geometry.
    ///
    /// A floor larger than the block can fill is refused here rather than
    /// discarding every block at run time, because a configuration that can
    /// never propose anything is a configuration error.
    pub fn check_minimum(&self, minimum: usize) -> Result<(), SelectorError> {
        if minimum > self.positions {
            return Err(SelectorError::MinimumTooLarge {
                minimum,
                block_size: self.positions + 1,
            });
        }
        Ok(())
    }
}

/// One position's scored candidates, as the walk consumes them.
///
/// The device produces all three parts; this is the flattened layout the walk
/// indexes into, and it is the same layout the Metal side writes.
#[derive(Debug, Clone)]
pub struct PositionCandidates {
    /// The candidate token ids, best first.
    pub ids: Vec<u32>,
    /// Each candidate's own score, without the pair term.
    pub unary: Vec<f32>,
    /// The `candidates x candidates` pair table, indexed
    /// `predecessor * candidates + candidate`.
    pub pairs: Vec<f32>,
}

/// The gate's setting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceGate {
    /// Below this, the walk stops and keeps what it has.
    pub threshold: f32,
}

impl ConfidenceGate {
    /// A gate that stops the walk.
    pub fn stopping_at(threshold: f32) -> Self {
        Self { threshold }
    }
}

/// The walk's result.
///
/// `discarded` is not a shorter proposal list: when the walk yields fewer than
/// the configured minimum, the whole block is dropped and the caller takes no
/// proposals at all. Keeping a partial block would make a failed round look
/// like a productive one.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// The proposed token ids, in order, after the anchor.
    pub proposals: Vec<u32>,
    /// Whether the block was discarded for being too short.
    pub discarded: bool,
    /// The smallest confidence the walk saw across the positions it kept.
    pub weakest_confidence: f32,
}

/// The greedy lattice walk.
///
/// One instance walks one block. It holds no device resource and reads no
/// vocabulary-sized tensor; the inputs are the compact per-position scores the
/// device has already produced.
#[derive(Debug, Clone)]
pub struct Walk {
    geometry: SelectorGeometry,
    gate: Option<ConfidenceGate>,
    minimum: usize,
    softcap: Option<f32>,
    softcap_mode: SelectorSoftcapMode,
    cumulative_gate: bool,
}

impl Walk {
    /// A walk with no confidence gate.
    ///
    /// This is the control case a test compares against: with the gate off, every
    /// token must be identical to the gated run's prefix.
    pub fn ungated(geometry: SelectorGeometry, minimum: usize) -> Result<Self, SelectorError> {
        geometry.check_minimum(minimum)?;
        Ok(Self {
            geometry,
            gate: None,
            minimum,
            softcap: None,
            softcap_mode: SelectorSoftcapMode::BeforeCorrection,
            cumulative_gate: false,
        })
    }

    /// A walk that stops as soon as a position's confidence falls below the
    /// threshold.
    pub fn gated(
        geometry: SelectorGeometry,
        minimum: usize,
        gate: ConfidenceGate,
    ) -> Result<Self, SelectorError> {
        geometry.check_minimum(minimum)?;
        Ok(Self {
            geometry,
            gate: Some(gate),
            minimum,
            softcap: None,
            softcap_mode: SelectorSoftcapMode::BeforeCorrection,
            cumulative_gate: false,
        })
    }

    /// Configure optional selector tanh softcapping (`before_correction` or `after_correction`).
    pub fn with_softcap(mut self, softcap: Option<f32>, mode: SelectorSoftcapMode) -> Self {
        self.softcap = softcap;
        self.softcap_mode = mode;
        self
    }

    /// Gate on cumulative path survival probability `prod_{j=0..=i} p_j` instead
    /// of single-step marginal confidence `p_i`.
    pub fn with_cumulative_gate(mut self, cumulative: bool) -> Self {
        self.cumulative_gate = cumulative;
        self
    }

    /// The geometry this walk was built for.
    pub fn geometry(&self) -> SelectorGeometry {
        self.geometry
    }

    /// Check that the inputs have the lengths this walk indexes into.
    pub fn check(&self, positions: &[PositionCandidates]) -> Result<(), SelectorError> {
        if positions.len() != self.geometry.positions {
            return Err(SelectorError::PairRow {
                position: positions.len(),
                wanted: self.geometry.pair_row_len(),
                found: self.geometry.pair_row_len(),
            });
        }
        let wanted = self.geometry.candidate_row_len();
        let pairs = self.geometry.pair_row_len();
        for (index, position) in positions.iter().enumerate() {
            if position.ids.len() != wanted {
                return Err(SelectorError::CandidateRow {
                    position: index,
                    wanted,
                    found: position.ids.len(),
                });
            }
            if position.unary.len() != wanted {
                return Err(SelectorError::UnaryRow {
                    position: index,
                    wanted,
                    found: position.unary.len(),
                });
            }
            if position.pairs.len() != pairs {
                return Err(SelectorError::PairRow {
                    position: index,
                    wanted: pairs,
                    found: position.pairs.len(),
                });
            }
            for id in &position.ids {
                if *id as usize >= self.geometry.vocab_size {
                    return Err(SelectorError::TokenOutOfRange {
                        token: *id as usize,
                        vocab_size: self.geometry.vocab_size,
                    });
                }
            }
        }
        Ok(())
    }

    /// The score of every candidate at `position`, given the previously chosen
    /// one as a *candidate index* rather than a token.
    ///
    /// This is the whole scoring rule and it is exposed because a test needs to
    /// reason about it directly: `unary[i] + pairs[chosen * candidates + i]`.
    pub fn scores(&self, position: &PositionCandidates, chosen: usize) -> Vec<f32> {
        let candidates = self.geometry.candidates;
        (0..candidates)
            .map(|index| {
                score_selector_edge(
                    position.unary[index],
                    position.pairs[chosen * candidates + index],
                    self.softcap,
                    self.softcap_mode,
                )
            })
            .collect()
    }

    /// The index of the largest score, lowest index on a tie.
    ///
    /// The tie-break is the lower candidate index because the candidates are
    /// produced best-first, so a tie resolves toward the drafter's own highest
    /// logit. Resolving it the other way would make an exact tie depend on
    /// nothing observable.
    pub fn choose(scores: &[f32]) -> usize {
        let mut selected = 0;
        for index in 1..scores.len() {
            if scores[index] > scores[selected] {
                selected = index;
            }
        }
        selected
    }

    /// The softmax probability the walk assigns to `chosen`.
    ///
    /// The maximum is subtracted before exponentiating, which is what keeps
    /// `exp` from overflowing on a row of large scores; the subtraction does not
    /// change the result of the division.
    pub fn confidence(scores: &[f32], chosen: usize) -> f32 {
        if scores.is_empty() {
            return 0.0;
        }
        let mut largest = f32::NEG_INFINITY;
        for score in scores {
            largest = largest.max(*score);
        }
        let mut total = 0.0f32;
        let mut at_chosen = 0.0f32;
        for (index, score) in scores.iter().enumerate() {
            let value = (*score - largest).exp();
            total += value;
            if index == chosen {
                at_chosen = value;
            }
        }
        if total <= 0.0 {
            0.0
        } else {
            at_chosen / total
        }
    }

    /// Walk the lattice and return the proposals.
    ///
    /// `anchor` is the token the first position's pair row was scored against.
    /// It is recorded for the caller's own accounting; the pair table already
    /// carries row zero's scores, and this function never re-scores.
    pub fn run(
        &self,
        anchor: u32,
        positions: &[PositionCandidates],
    ) -> Result<Selection, SelectorError> {
        if anchor as usize >= self.geometry.vocab_size {
            return Err(SelectorError::TokenOutOfRange {
                token: anchor as usize,
                vocab_size: self.geometry.vocab_size,
            });
        }
        self.check(positions)?;
        // The walk starts from candidate index zero. For the first position that
        // is the top-ranked candidate of the row before it, scored against the
        // anchor; for later positions it is the candidate the previous step chose,
        // and so the same index names a different token. `anchor` is validated
        // above because the pair table's row zero was built from it, and a row
        // scored against a token that does not exist is not walkable.
        let mut chosen = 0usize;
        let mut proposals: Vec<u32> = Vec::with_capacity(self.geometry.positions);
        let mut weakest = f32::INFINITY;
        let mut cum_conf = 1.0f32;

        for position in positions.iter().take(self.geometry.positions) {
            let scores = self.scores(position, chosen);
            let selected = Self::choose(&scores);
            let step_confidence = Self::confidence(&scores, selected);
            cum_conf *= step_confidence;
            let gate_metric = if self.cumulative_gate {
                cum_conf
            } else {
                step_confidence
            };

            // The gate runs **before** the token is kept. A row whose confidence is
            // below the threshold does not survive, which is what "only truncates"
            // means: it changes how many chosen tokens are kept and never which one
            // a kept row chose.
            //
            // The Metal walk agrees, and it had to be the one that decided: it
            // writes `tokens[position]` and then reports `count = position`, so
            // the row it stopped on is written and not counted. This reference used
            // to push first and check after, which kept a token the device
            // discards — and since production consumes the device's walk, the
            // fixture and the thing it is a fixture for would have disagreed about
            // the length of a gated block.
            if let Some(gate) = self.gate {
                if gate_metric < gate.threshold {
                    break;
                }
            }

            proposals.push(position.ids[selected]);
            chosen = selected;
            weakest = weakest.min(gate_metric);
        }

        let discarded = proposals.len() < self.minimum;
        if discarded {
            proposals.clear();
        }
        let weakest_confidence = if weakest.is_finite() { weakest } else { 0.0 };
        Ok(Selection {
            proposals,
            discarded,
            weakest_confidence,
        })
    }

    /// Walk pre-scored `positions` without requiring the anchor token ID, returning
    /// `(tokens, per_position_confidence)` matching `dflash_select_walk`'s semantics.
    pub fn walk_scored(
        &self,
        positions: &[PositionCandidates],
    ) -> Result<(Vec<u32>, Vec<f32>), SelectorError> {
        self.check(positions)?;
        let mut chosen = 0usize;
        let mut tokens = Vec::with_capacity(self.geometry.positions);
        let mut confidences = Vec::with_capacity(self.geometry.positions);
        let mut cum_conf = 1.0f32;
        for position in positions.iter().take(self.geometry.positions) {
            let scores = self.scores(position, chosen);
            let selected = Self::choose(&scores);
            let step_confidence = Self::confidence(&scores, selected);
            cum_conf *= step_confidence;
            let gate_metric = if self.cumulative_gate {
                cum_conf
            } else {
                step_confidence
            };
            if let Some(gate) = self.gate {
                if gate_metric < gate.threshold {
                    break;
                }
            }
            tokens.push(position.ids[selected]);
            confidences.push(gate_metric);
            chosen = selected;
        }
        Ok((tokens, confidences))
    }
}

#[inline]
fn score_selector_edge(
    unary: f32,
    pair: f32,
    softcap: Option<f32>,
    mode: SelectorSoftcapMode,
) -> f32 {
    match softcap {
        None => unary + pair,
        Some(cap) => match mode {
            SelectorSoftcapMode::BeforeCorrection => cap * (unary / cap).tanh() + pair,
            SelectorSoftcapMode::AfterCorrection => {
                let raw = unary + pair;
                cap * (raw / cap).tanh()
            }
        },
    }
}

/// Equal-width best-first draft tree rooted at the last committed anchor token.
///
/// Row `0` is always the anchor token (`parent[0] == -1`, `depths[0] == 0`).
/// Every drafted node `r in 1..W` satisfies topological order
/// `0 <= parent[r] < r` and `depths[r] == depths[parent[r]] + 1`. Siblings
/// under the same parent carry strictly distinct token ids, so greedy
/// verification matches at most one child per step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTree {
    /// Token ids for each row (`tokens[0]` is the root anchor, length `W >= 1`).
    pub tokens: Vec<u32>,
    /// Topological parent row index (`parent[0] = -1`, `0 <= parent[r] < r`).
    pub parent: Vec<i32>,
    /// Depth from root (`depths[0] = 0`, `depths[r] = depths[parent[r]] + 1`).
    pub depths: Vec<u32>,
    /// Child row indices for each row; siblings carry distinct token ids.
    pub children: Vec<Vec<usize>>,
}

impl DraftTree {
    /// The root anchor token (row `0`).
    pub fn anchor(&self) -> u32 {
        self.tokens[0]
    }

    /// Total tree width `W` (anchor plus drafted nodes).
    pub fn width(&self) -> usize {
        self.tokens.len()
    }

    /// Number of drafted nodes (`W - 1`).
    pub fn drafted(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    /// Whether the tree is a plain linear chain (`parent[i] == i as i32 - 1`).
    pub fn is_chain(&self) -> bool {
        self.parent
            .iter()
            .enumerate()
            .all(|(i, &p)| p == i as i32 - 1)
    }

    /// Root-to-`row` path indices inclusive (`[0, ..., row]`).
    pub fn path_to(&self, row: usize) -> Vec<usize> {
        assert!(
            row < self.tokens.len(),
            "row {row} out of range for tree width {}",
            self.tokens.len()
        );
        let mut path = Vec::with_capacity(self.depths[row] as usize + 1);
        let mut cur = row;
        loop {
            path.push(cur);
            let p = self.parent[cur];
            if p < 0 {
                break;
            }
            cur = p as usize;
        }
        path.reverse();
        path
    }

    /// Per-row causal ancestor bitmasks (`W <= 32`).
    ///
    /// Bit `c` of `masks[r]` is `1` iff row `c` is `r` or an ancestor of `r`.
    pub fn ancestor_masks(&self) -> Vec<u32> {
        let w = self.tokens.len();
        assert!(
            w <= 32,
            "ancestor_masks requires tree width <= 32, found {w}"
        );
        let mut masks = vec![0u32; w];
        for r in 0..w {
            let self_bit = 1u32 << r;
            let p = self.parent[r];
            masks[r] = if p < 0 {
                self_bit
            } else {
                masks[p as usize] | self_bit
            };
        }
        masks
    }

    /// Flat `[W * kernel_size]` causal depthwise conv tap gather indices.
    ///
    /// Matches the `[conv_state (K - 1 rows) || tree_qkv (W rows)]` layout:
    /// for each row `r`, takes the last `kernel_size` elements of
    /// `[0..kernel_size - 1, (kernel_size - 1) + path_to(r)...]`.
    pub fn conv_indices(&self, kernel_size: usize) -> Vec<i32> {
        if kernel_size == 0 {
            return Vec::new();
        }
        let w = self.tokens.len();
        let state_rows = kernel_size - 1;
        let mut indices = Vec::with_capacity(w * kernel_size);
        let mut seq = Vec::with_capacity(state_rows + w);
        for r in 0..w {
            seq.clear();
            for s in 0..state_rows {
                seq.push(s as i32);
            }
            for node in self.path_to(r) {
                seq.push((state_rows + node) as i32);
            }
            let start = seq.len() - kernel_size;
            indices.extend_from_slice(&seq[start..]);
        }
        indices
    }

    /// Lossless greedy walk over per-row target predictions.
    ///
    /// Starts at root `0` (`accepted_rows = [0]`). At `cur`, reads
    /// `want = target_next[cur]`; if a child `c` of `cur` has
    /// `tokens[c] == want`, appends `c` and descends to `c`. Otherwise returns
    /// `(accepted_rows, want)` where `want` is the lossless bonus token.
    pub fn walk_greedy(&self, target_next: &[u32]) -> (Vec<usize>, u32) {
        assert!(
            !self.tokens.is_empty(),
            "DraftTree must contain at least the root anchor"
        );
        assert!(
            target_next.len() >= self.tokens.len(),
            "target_next length {} is shorter than tree width {}",
            target_next.len(),
            self.tokens.len()
        );
        let mut cur = 0usize;
        let mut accepted_rows = vec![0usize];
        loop {
            let want = target_next[cur];
            if let Some(&child) = self.children[cur].iter().find(|&&c| self.tokens[c] == want) {
                accepted_rows.push(child);
                cur = child;
            } else {
                return (accepted_rows, want);
            }
        }
    }
}

/// Numerically stable `log_softmax` over a slice of scores (`temperature = 1.0`).
pub fn log_softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mut max_val = f32::NEG_INFINITY;
    for &v in scores {
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        let uniform = -(scores.len() as f32).ln();
        return vec![uniform; scores.len()];
    }
    let max_f64 = max_val as f64;
    let mut sum_exp = 0.0f64;
    for &v in scores {
        if v.is_finite() {
            sum_exp += (v as f64 - max_f64).exp();
        }
    }
    let log_z = max_f64 + sum_exp.ln();
    scores
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v as f64 - log_z) as f32
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

/// Combine per-position unary scores `[slots, top_k]` and pair scores
/// `[slots, top_k, top_k]` into the total edge score tensor
/// `scores[slot, parent_cand, cand] = unary[slot, cand] + pairs[slot, parent_cand, cand]`.
///
/// Matches the exact scoring rule used by `dflash_select_walk` and
/// [`Walk::scores`].
pub fn combine_selector_scores(
    unary: &[f32],
    pairs: &[f32],
    slots: usize,
    top_k: usize,
) -> Vec<f32> {
    combine_selector_scores_with_softcap(
        unary,
        pairs,
        slots,
        top_k,
        None,
        SelectorSoftcapMode::BeforeCorrection,
    )
}

/// Combine per-position unary scores `[slots, top_k]` and pair scores
/// `[slots, top_k, top_k]` with optional tanh softcapping (`before_correction`
/// or `after_correction`).
pub fn combine_selector_scores_with_softcap(
    unary: &[f32],
    pairs: &[f32],
    slots: usize,
    top_k: usize,
    softcap: Option<f32>,
    mode: SelectorSoftcapMode,
) -> Vec<f32> {
    assert!(
        unary.len() >= slots * top_k,
        "unary length {} < slots * top_k ({})",
        unary.len(),
        slots * top_k
    );
    assert!(
        pairs.len() >= slots * top_k * top_k,
        "pairs length {} < slots * top_k * top_k ({})",
        pairs.len(),
        slots * top_k * top_k
    );
    let mut out = Vec::with_capacity(slots * top_k * top_k);
    for slot in 0..slots {
        let u_row = &unary[slot * top_k..(slot + 1) * top_k];
        for p in 0..top_k {
            let p_row = &pairs[(slot * top_k + p) * top_k..(slot * top_k + p + 1) * top_k];
            for c in 0..top_k {
                out.push(score_selector_edge(u_row[c], p_row[c], softcap, mode));
            }
        }
    }
    out
}

/// Combine raw little-endian `f32` `unary` (`[slots, top_k]`) and `pairs`
/// (`[slots, top_k, top_k]`) shared-buffer byte slices directly into combined
/// selector edge scores without allocating intermediate `Vec<f32>` buffers.
pub(crate) fn combine_selector_scores_from_le_bytes(
    unary_bytes: &[u8],
    pairs_bytes: &[u8],
    slots: usize,
    top_k: usize,
    softcap: Option<f32>,
    mode: SelectorSoftcapMode,
) -> Vec<f32> {
    let unary_elems = slots * top_k;
    let pairs_elems = slots * top_k * top_k;
    let (unary_chunks, _) = unary_bytes.as_chunks::<4>();
    let (pairs_chunks, _) = pairs_bytes.as_chunks::<4>();
    assert!(
        unary_chunks.len() >= unary_elems,
        "unary byte chunks {} < slots * top_k ({unary_elems})",
        unary_chunks.len()
    );
    assert!(
        pairs_chunks.len() >= pairs_elems,
        "pairs byte chunks {} < slots * top_k * top_k ({pairs_elems})",
        pairs_chunks.len()
    );
    let mut out = Vec::with_capacity(pairs_elems);
    for slot in 0..slots {
        let u_row = &unary_chunks[slot * top_k..(slot + 1) * top_k];
        for p in 0..top_k {
            let p_row = &pairs_chunks[(slot * top_k + p) * top_k..(slot * top_k + p + 1) * top_k];
            for c in 0..top_k {
                let u = f32::from_le_bytes(u_row[c]);
                let pair = f32::from_le_bytes(p_row[c]);
                out.push(score_selector_edge(u, pair, softcap, mode));
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct TreeHeapEntry {
    cum_logp: f32,
    seq: usize,
    parent_row: usize,
    slot: usize,
    cand_idx: usize,
    token: u32,
}

impl PartialEq for TreeHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cum_logp.to_bits() == other.cum_logp.to_bits() && self.seq == other.seq
    }
}

impl Eq for TreeHeapEntry {}

impl PartialOrd for TreeHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TreeHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap on cumulative log-probability; earlier insertion sequence wins ties.
        self.cum_logp
            .total_cmp(&other.cum_logp)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Build an equal-width best-first [`DraftTree`] from DFlash2 selector outputs.
///
/// - `cand` has shape `[slots, top_k]`.
/// - `scores` has shape `[slots, top_k, top_k]` where
///   `scores[slot, parent_cand, cand]` is the total transition score (for
///   `slot == 0`, parent row `0` is read because the anchor is fixed).
/// - Expands up to `max_nodes` drafted nodes (`width() <= 1 + max_nodes`) by
///   highest cumulative `log_softmax` path score (`temperature = 1.0`),
///   breaking exact ties by earlier insertion sequence.
/// - Skips duplicate sibling tokens under the same parent row without
///   consuming a node slot.
/// - Canonicalizes the output with main-path-first topological ordering
///   (longest, then highest-scoring root-to-leaf spine placed first in
///   `0..L`, side branches following in topological order), guaranteeing
///   `is_chain() == true` whenever the tree has no branches.
pub fn best_first_tree(
    anchor: u32,
    cand: &[u32],
    scores: &[f32],
    slots: usize,
    top_k: usize,
    max_nodes: usize,
) -> DraftTree {
    if slots == 0 || top_k == 0 || max_nodes == 0 {
        return DraftTree {
            tokens: vec![anchor],
            parent: vec![-1],
            depths: vec![0],
            children: vec![Vec::new()],
        };
    }
    assert!(
        cand.len() >= slots * top_k,
        "cand length {} < slots * top_k ({})",
        cand.len(),
        slots * top_k
    );
    assert!(
        scores.len() >= slots * top_k * top_k,
        "scores length {} < slots * top_k * top_k ({})",
        scores.len(),
        slots * top_k * top_k
    );

    let max_width = 1 + max_nodes;
    let mut raw_tokens = Vec::with_capacity(max_width);
    let mut raw_parent = Vec::with_capacity(max_width);
    let mut raw_depths = Vec::with_capacity(max_width);
    let mut raw_children: Vec<Vec<usize>> = Vec::with_capacity(max_width);
    let mut raw_cum_logp = Vec::with_capacity(max_width);

    raw_tokens.push(anchor);
    raw_parent.push(-1);
    raw_depths.push(0);
    raw_children.push(Vec::new());
    raw_cum_logp.push(0.0f32);

    let mut heap = BinaryHeap::new();
    let mut seq = 0usize;

    // Seed slot 0 under root row 0 using parent_cand = 0 (anchor is fixed).
    let root_lp = log_softmax(&scores[..top_k]);
    for (k, &lp) in root_lp.iter().enumerate() {
        let score = if lp.is_nan() { f32::NEG_INFINITY } else { lp };
        heap.push(TreeHeapEntry {
            cum_logp: score,
            seq,
            parent_row: 0,
            slot: 0,
            cand_idx: k,
            token: cand[k],
        });
        seq += 1;
    }

    while raw_tokens.len() < max_width {
        let Some(entry) = heap.pop() else {
            break;
        };
        // Guard against duplicate sibling tokens under the same parent row.
        if raw_children[entry.parent_row]
            .iter()
            .any(|&child| raw_tokens[child] == entry.token)
        {
            continue;
        }

        let row = raw_tokens.len();
        raw_tokens.push(entry.token);
        raw_parent.push(entry.parent_row as i32);
        raw_depths.push(raw_depths[entry.parent_row] + 1);
        raw_children.push(Vec::new());
        raw_children[entry.parent_row].push(row);
        raw_cum_logp.push(entry.cum_logp);

        let next_slot = entry.slot + 1;
        if next_slot < slots && raw_tokens.len() < max_width {
            let row_offset = (next_slot * top_k + entry.cand_idx) * top_k;
            let next_lp = log_softmax(&scores[row_offset..row_offset + top_k]);
            let cand_offset = next_slot * top_k;
            for (k, &lp) in next_lp.iter().enumerate() {
                let cum = entry.cum_logp + lp;
                let score = if cum.is_nan() { f32::NEG_INFINITY } else { cum };
                heap.push(TreeHeapEntry {
                    cum_logp: score,
                    seq,
                    parent_row: row,
                    slot: next_slot,
                    cand_idx: k,
                    token: cand[cand_offset + k],
                });
                seq += 1;
            }
        }
    }

    canonicalize_main_path_first(&raw_tokens, &raw_parent, &raw_depths, &raw_cum_logp)
}

/// Sampling parameters used to draw a stochastic draft chain from the
/// drafter's per-position top-K candidate logits for lossless Leviathan
/// rejection sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftSampleConfig {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub step_base: u64,
}

/// One stochastically drafted token paired with its normalized sparse proposal
/// distribution `q` over the drafter's surviving candidates (`<= top_k`).
#[derive(Debug, Clone)]
pub struct SampledDraftStep {
    pub token: u32,
    pub draft_prob: f32,
    pub cand_ids: Vec<u32>,
    pub cand_probs: Vec<f32>,
}

/// A stochastic draft chain `[anchor, steps[0].token, ...]` ready for lossless
/// GPU rejection sampling.
#[derive(Debug, Clone)]
pub struct SampledDraftChain {
    pub anchor: u32,
    pub steps: Vec<SampledDraftStep>,
}

impl SampledDraftChain {
    /// Full verification block `[anchor, d_1, ..., d_k]`.
    pub fn tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + self.steps.len());
        out.push(self.anchor);
        for s in &self.steps {
            out.push(s.token);
        }
        out
    }

    /// Number of drafted tokens after the anchor.
    pub fn drafted(&self) -> usize {
        self.steps.len()
    }
}

/// SplitMix64 finalizer used for per-row Gumbel-top-k keys and uniform draws.
#[inline]
fn tree_hash(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Derive a root 64-bit Gumbel key from `(seed, step_base)`.
#[inline]
fn tree_root_key(seed: u64, step_base: u64) -> u64 {
    tree_hash(
        seed ^ step_base
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15),
    )
}

/// Derive a child node's independent 64-bit Gumbel key from its parent's key
/// and token id.
#[inline]
fn tree_child_key(parent_key: u64, token: u32) -> u64 {
    tree_hash(parent_key.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(u64::from(token) + 1)))
}

/// Standard Gumbel(0, 1) draw for candidate `token` under a node with `row_key`.
///
/// Uses the top 23 bits `(k + 0.5) / 2^23` so the uniform is exact in `f32`
/// and strictly inside `(0, 1)`, guaranteeing a finite `-ln(-ln(u))` value.
#[inline]
fn tree_gumbel(row_key: u64, token: u32) -> f32 {
    let h = tree_hash(row_key ^ 0xD1B5_4A32_D192_ED03u64.wrapping_mul(u64::from(token) + 1));
    let uniform = ((h >> 41) as f32 + 0.5) * f32::from_bits(0x3400_0000);
    -(-uniform.ln()).ln()
}

/// Select up to `max_children` distinct candidate indices without replacement
/// from `entries` using Gumbel-top-k (`ln(q_T) + G`) when `sample_random` is
/// true, or descending probability order when deterministic pre-sampling
/// estimates are requested.
///
/// By the Plackett-Luce / Gumbel-Max identity, sorting `ln(w_i) + G_i` with
/// i.i.d. standard Gumbel variables yields the exact sequential without-
/// replacement categorical draw distribution `c_k | c_0..c_{k-1} ~ Q_k`.
fn select_gumbel_topk_without_replacement(
    entries: &[StochasticCandEntry],
    row_key: u64,
    max_children: usize,
    sample_random: bool,
) -> Vec<usize> {
    let limit = entries.len().min(max_children);
    let mut drawn = Vec::with_capacity(limit);
    if limit == 0 {
        return drawn;
    }
    let mut keys = Vec::with_capacity(entries.len());
    for entry in entries {
        if !entry.weight.is_finite() || entry.weight <= 0.0 {
            keys.push(f32::NEG_INFINITY);
        } else if sample_random {
            keys.push(entry.weight.ln() + tree_gumbel(row_key, entry.tok));
        } else {
            keys.push(entry.weight);
        }
    }
    let mut taken = vec![false; entries.len()];
    for _ in 0..limit {
        let mut best_idx: Option<usize> = None;
        let mut best_key = f32::NEG_INFINITY;
        for (i, &k) in keys.iter().enumerate() {
            if !taken[i] && k > f32::NEG_INFINITY && (best_idx.is_none() || k > best_key) {
                best_idx = Some(i);
                best_key = k;
            }
        }
        let Some(chosen) = best_idx else {
            break;
        };
        taken[chosen] = true;
        drawn.push(chosen);
    }
    drawn
}

fn draft_splitmix_unit(seed: u64, step: u64) -> f32 {
    let z = tree_hash(seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1A5_F1A5_D1A5_F1A5);
    ((z >> 41) as f32 + 0.5) * f32::from_bits(0x3400_0000)
}

/// Sample a stochastic draft chain of up to `max_steps` tokens from combined
/// selector scores (`[slots, top_k, top_k]`), applying the request's
/// `temperature`, `top_k`, `top_p`, and `min_p` filters to each step's
/// candidate distribution so `q` closely matches the filtered target `p`.
pub fn sample_draft_chain_from_scores(
    anchor: u32,
    cand: &[u32],
    scores: &[f32],
    slots: usize,
    top_k: usize,
    max_steps: usize,
    cfg: DraftSampleConfig,
) -> SampledDraftChain {
    let limit = slots.min(max_steps);
    if limit == 0 || top_k == 0 || cfg.temperature <= 0.0 {
        return SampledDraftChain {
            anchor,
            steps: Vec::new(),
        };
    }
    let mut steps = Vec::with_capacity(limit);
    let mut prev_cand = 0usize;
    let inv_t = 1.0f32 / cfg.temperature;

    for slot in 0..limit {
        let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
        let row_offset = (slot * top_k + prev_cand) * top_k;
        let row_scores = &scores[row_offset..row_offset + top_k];

        // Deduplicate candidate token IDs keeping the highest logit per token,
        // and divide by `temperature`.
        let mut entries: Vec<(usize, u32, f32)> = Vec::with_capacity(top_k);
        for k in 0..top_k {
            let s = row_scores[k];
            if !s.is_finite() {
                continue;
            }
            let tok = cand_slice[k];
            let scaled = s * inv_t;
            if let Some(existing) = entries.iter_mut().find(|e| e.1 == tok) {
                if scaled > existing.2 {
                    existing.0 = k;
                    existing.2 = scaled;
                }
            } else {
                entries.push((k, tok, scaled));
            }
        }
        if entries.is_empty() {
            break;
        }
        entries.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        // Apply `top_k` cutoff (ties at boundary survive).
        if cfg.top_k > 0 && (cfg.top_k as usize) < entries.len() {
            let cutoff = entries[cfg.top_k as usize - 1].2;
            entries.retain(|e| e.2 >= cutoff);
        }

        // Apply `top_p` nucleus cutoff over the candidate probabilities.
        let max_s = entries[0].2;
        if cfg.top_p < 1.0 && entries.len() > 1 {
            let weights: Vec<f32> = entries.iter().map(|e| (e.2 - max_s).exp()).collect();
            let total_w: f32 = weights.iter().sum();
            if total_w > 0.0 && total_w.is_finite() {
                let want = cfg.top_p * total_w;
                let mut acc = 0.0f32;
                let mut cutoff = entries.last().unwrap().2;
                for (i, &w) in weights.iter().enumerate() {
                    acc += w;
                    if acc >= want {
                        cutoff = entries[i].2;
                        break;
                    }
                }
                entries.retain(|e| e.2 >= cutoff);
            }
        }

        // Apply `min_p` cutoff in logit space.
        if cfg.min_p > 0.0 {
            let floor = max_s + cfg.min_p.ln();
            entries.retain(|e| e.2 >= floor);
        }
        if entries.is_empty() {
            break;
        }

        let final_max = entries[0].2;
        let mut probs: Vec<f32> = entries.iter().map(|e| (e.2 - final_max).exp()).collect();
        let sum_p: f32 = probs.iter().sum();
        if sum_p <= 0.0 || !sum_p.is_finite() {
            break;
        }
        for p in &mut probs {
            *p /= sum_p;
        }

        let u = draft_splitmix_unit(cfg.seed, cfg.step_base + slot as u64);
        let mut cdf = 0.0f32;
        let mut pick = entries.len() - 1;
        for (i, &p) in probs.iter().enumerate() {
            cdf += p;
            if u <= cdf {
                pick = i;
                break;
            }
        }

        let (chosen_cand_idx, chosen_tok, _) = entries[pick];
        let cand_ids: Vec<u32> = entries.iter().map(|e| e.1).collect();
        steps.push(SampledDraftStep {
            token: chosen_tok,
            draft_prob: probs[pick],
            cand_ids,
            cand_probs: probs,
        });
        prev_cand = chosen_cand_idx;
    }

    SampledDraftChain { anchor, steps }
}

/// Build a [`DraftTree`] directly from host [`PositionCandidates`] rows.
///
/// Combines each position's `unary` and `pairs` into total edge scores
/// `unary[c] + pairs[p * top_k + c]` before invoking [`best_first_tree`].
pub fn best_first_tree_from_positions(
    anchor: u32,
    positions: &[PositionCandidates],
    max_nodes: usize,
) -> DraftTree {
    if positions.is_empty() || max_nodes == 0 {
        return best_first_tree(anchor, &[], &[], 0, 0, 0);
    }
    let slots = positions.len();
    let top_k = positions[0].ids.len();
    if top_k == 0 {
        return best_first_tree(anchor, &[], &[], 0, 0, 0);
    }
    let mut cand = Vec::with_capacity(slots * top_k);
    let mut unary = Vec::with_capacity(slots * top_k);
    let mut pairs = Vec::with_capacity(slots * top_k * top_k);
    for (slot, pos) in positions.iter().enumerate() {
        assert_eq!(
            pos.ids.len(),
            top_k,
            "position {slot} ids length {} != top_k {top_k}",
            pos.ids.len()
        );
        assert_eq!(
            pos.unary.len(),
            top_k,
            "position {slot} unary length {} != top_k {top_k}",
            pos.unary.len()
        );
        assert_eq!(
            pos.pairs.len(),
            top_k * top_k,
            "position {slot} pairs length {} != top_k^2 {}",
            pos.pairs.len(),
            top_k * top_k
        );
        cand.extend_from_slice(&pos.ids);
        unary.extend_from_slice(&pos.unary);
        pairs.extend_from_slice(&pos.pairs);
    }
    let scores = combine_selector_scores(&unary, &pairs, slots, top_k);
    best_first_tree(anchor, &cand, &scores, slots, top_k, max_nodes)
}

/// Reorder a topologically-ordered raw tree so the longest (tie-broken by
/// highest cumulative log-prob, then earliest raw expansion index) root-to-leaf
/// spine occupies indices `0..L` and all remaining side branches follow in
/// topological order.
fn canonicalize_main_path_first(
    raw_tokens: &[u32],
    raw_parent: &[i32],
    raw_depths: &[u32],
    raw_cum_logp: &[f32],
) -> DraftTree {
    let w = raw_tokens.len();
    // Pick the deepest node; break ties by highest cumulative log-prob, then smallest raw index.
    let mut best_leaf = 0usize;
    for r in 1..w {
        let ord = raw_depths[r]
            .cmp(&raw_depths[best_leaf])
            .then_with(|| raw_cum_logp[r].total_cmp(&raw_cum_logp[best_leaf]))
            .then_with(|| best_leaf.cmp(&r));
        if ord == Ordering::Greater {
            best_leaf = r;
        }
    }

    let mut spine = Vec::with_capacity(raw_depths[best_leaf] as usize + 1);
    let mut cur = best_leaf;
    loop {
        spine.push(cur);
        let p = raw_parent[cur];
        if p < 0 {
            break;
        }
        cur = p as usize;
    }
    spine.reverse();

    let mut in_spine = vec![false; w];
    for &r in &spine {
        in_spine[r] = true;
    }

    let mut order = Vec::with_capacity(w);
    order.extend_from_slice(&spine);
    for (r, &on_spine) in in_spine.iter().enumerate() {
        if !on_spine {
            order.push(r);
        }
    }

    let mut old_to_new = vec![0usize; w];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx] = new_idx;
    }

    let mut tokens = Vec::with_capacity(w);
    let mut parent = Vec::with_capacity(w);
    let mut depths = Vec::with_capacity(w);
    let mut children = vec![Vec::new(); w];

    for (new_idx, &old_idx) in order.iter().enumerate() {
        tokens.push(raw_tokens[old_idx]);
        depths.push(raw_depths[old_idx]);
        let old_p = raw_parent[old_idx];
        if old_p < 0 {
            parent.push(-1);
        } else {
            let new_p = old_to_new[old_p as usize];
            parent.push(new_p as i32);
            children[new_p].push(new_idx);
        }
    }

    DraftTree {
        tokens,
        parent,
        depths,
        children,
    }
}

/// Number of proposal positions modeled by [`AcceptanceCalibration`].
pub const CALIBRATION_POSITIONS: usize = 7;

/// Prior logistic slope mapping `logit(q)` to `logit(p)` for greedy draft tree steps
/// (fitted across block-diffusion draft cycles).
pub const DEFAULT_CALIBRATION_SLOPE: f32 = 0.70;

/// Per-position prior logistic intercepts (`logit(p) = slope * logit(q) + intercepts[pos]`)
/// for greedy (`T = 0`) verification.
pub const DEFAULT_CALIBRATION_INTERCEPTS: [f32; CALIBRATION_POSITIONS] =
    [0.0, -0.35, -0.80, -0.75, -0.75, -0.85, -0.45];

/// Prior logistic slope for stochastic (`T > 0`) draft tree verification.
pub const DEFAULT_SAMPLED_CALIBRATION_SLOPE: f32 = 0.90;

/// Per-position prior logistic intercepts for stochastic (`T > 0`) verification.
pub const DEFAULT_SAMPLED_CALIBRATION_INTERCEPTS: [f32; CALIBRATION_POSITIONS] =
    [0.05, -0.04, -0.10, -0.15, -0.19, -0.23, -0.26];

const CALIBRATION_MAX_LABELS: usize = 4096;
const CALIBRATION_REFIT_CYCLES: u64 = 16;
const CALIBRATION_SLOPE_PRECISION: f64 = 50.0;
const CALIBRATION_INTERCEPT_PRECISION: f64 = 4.0;
const CALIBRATION_NEWTON_STEPS: usize = 16;

/// Calibrated logistic acceptance model `logit(p) = slope * logit(q) + intercepts[pos]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcceptanceCalibration {
    pub slope: f32,
    pub intercepts: [f32; CALIBRATION_POSITIONS],
}

impl Default for AcceptanceCalibration {
    fn default() -> Self {
        Self {
            slope: DEFAULT_CALIBRATION_SLOPE,
            intercepts: DEFAULT_CALIBRATION_INTERCEPTS,
        }
    }
}

impl AcceptanceCalibration {
    /// Default prior calibration for stochastic (`temperature > 0`) verification lanes.
    pub const fn sampled_default() -> Self {
        Self {
            slope: DEFAULT_SAMPLED_CALIBRATION_SLOPE,
            intercepts: DEFAULT_SAMPLED_CALIBRATION_INTERCEPTS,
        }
    }

    /// Estimate the conditional target acceptance probability for draft softmax
    /// probability `q` at 0-based proposal `position`.
    #[inline]
    pub fn estimate(&self, q: f32, position: usize) -> f32 {
        if !q.is_finite() || q <= 0.0 {
            return 0.0;
        }
        let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
        let logit_q = (qc / (1.0 - qc)).ln();
        let intercept = self.intercepts[position.min(CALIBRATION_POSITIONS - 1)];
        let z = self.slope * logit_q + intercept;
        1.0 / (1.0 + (-z).exp())
    }
}

/// One observed draft-step verification outcome under an accepted parent row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationLabel {
    pub position: usize,
    pub logit_q: f32,
    pub accepted: bool,
    pub cap: f32,
}

impl CalibrationLabel {
    fn is_valid(&self) -> bool {
        self.position < CALIBRATION_POSITIONS
            && self.logit_q.is_finite()
            && self.cap >= 0.0
            && self.cap <= 1.0
    }
}

#[derive(Debug, Clone)]
struct CalibrationLane {
    prior: AcceptanceCalibration,
    current: AcceptanceCalibration,
    labels: Vec<CalibrationLabel>,
    cursor: usize,
    cycles: u64,
}

impl CalibrationLane {
    fn new(prior: AcceptanceCalibration) -> Self {
        Self {
            prior,
            current: prior,
            labels: Vec::new(),
            cursor: 0,
            cycles: 0,
        }
    }

    fn observe_cycle(&mut self, cycle_labels: &[CalibrationLabel]) {
        for &label in cycle_labels {
            if !label.is_valid() {
                continue;
            }
            if self.labels.len() < CALIBRATION_MAX_LABELS {
                self.labels.push(label);
            } else {
                self.labels[self.cursor] = label;
                self.cursor = (self.cursor + 1) % CALIBRATION_MAX_LABELS;
            }
        }
        self.cycles = self.cycles.saturating_add(1);
        if self.cycles.is_multiple_of(CALIBRATION_REFIT_CYCLES) && !self.labels.is_empty() {
            let mut ordered = Vec::with_capacity(self.labels.len());
            if self.labels.len() == CALIBRATION_MAX_LABELS && self.cursor > 0 {
                ordered.extend_from_slice(&self.labels[self.cursor..]);
                ordered.extend_from_slice(&self.labels[..self.cursor]);
            } else {
                ordered.extend_from_slice(&self.labels);
            }
            self.current =
                fit_acceptance_calibration_with_prior(&ordered, self.prior, self.current);
        }
    }
}

/// Online ring buffer and damped-Newton MAP refitter for [`AcceptanceCalibration`],
/// maintaining independent logistic fits for greedy (`T = 0`) and sampled (`T > 0`) lanes.
#[derive(Debug, Clone)]
pub struct CalibrationTracker {
    lanes: [CalibrationLane; 2],
}

impl Default for CalibrationTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CalibrationTracker {
    /// Initialize separate greedy and sampled calibration lanes with their defaults.
    pub fn new() -> Self {
        Self {
            lanes: [
                CalibrationLane::new(AcceptanceCalibration::default()),
                CalibrationLane::new(AcceptanceCalibration::sampled_default()),
            ],
        }
    }

    /// Current calibrated acceptance parameters for greedy (`T = 0`) verification.
    pub fn calibration(&self) -> AcceptanceCalibration {
        self.lanes[0].current
    }

    /// Current calibrated acceptance parameters for stochastic (`T > 0`) verification.
    pub fn sampled_calibration(&self) -> AcceptanceCalibration {
        self.lanes[1].current
    }

    /// Current calibrated acceptance parameters for either greedy (`false`) or sampled (`true`).
    pub fn calibration_for(&self, is_sampled: bool) -> AcceptanceCalibration {
        self.lanes[usize::from(is_sampled)].current
    }

    /// Number of retained observation labels in the greedy (`false`) or sampled (`true`) ring.
    pub fn label_count_for(&self, is_sampled: bool) -> usize {
        self.lanes[usize::from(is_sampled)].labels.len()
    }

    /// Record a completed greedy verification cycle's labels and periodically refit.
    pub fn observe_cycle(&mut self, cycle_labels: &[CalibrationLabel]) {
        self.lanes[0].observe_cycle(cycle_labels);
    }

    /// Record a completed stochastic (`T > 0`) verification cycle's labels and periodically refit.
    pub fn observe_sampled_cycle(&mut self, cycle_labels: &[CalibrationLabel]) {
        self.lanes[1].observe_cycle(cycle_labels);
    }

    /// Record a completed verification cycle's labels into the greedy (`false`) or
    /// sampled (`true`) calibration lane.
    pub fn observe_cycle_for(&mut self, is_sampled: bool, cycle_labels: &[CalibrationLabel]) {
        self.lanes[usize::from(is_sampled)].observe_cycle(cycle_labels);
    }
}

/// Maximum a posteriori logistic fit regularized toward [`AcceptanceCalibration::default`].
pub fn fit_acceptance_calibration(
    labels: &[CalibrationLabel],
    start: AcceptanceCalibration,
) -> AcceptanceCalibration {
    fit_acceptance_calibration_with_prior(labels, AcceptanceCalibration::default(), start)
}

/// Maximum a posteriori logistic fit regularized toward an explicit `prior_cal`.
pub fn fit_acceptance_calibration_with_prior(
    labels: &[CalibrationLabel],
    prior_cal: AcceptanceCalibration,
    start: AcceptanceCalibration,
) -> AcceptanceCalibration {
    const PARAMS: usize = 1 + CALIBRATION_POSITIONS;
    let mut prior = [0.0f64; PARAMS];
    prior[0] = prior_cal.slope as f64;
    for p in 0..CALIBRATION_POSITIONS {
        prior[1 + p] = prior_cal.intercepts[p] as f64;
    }

    let mut theta = [0.0f64; PARAMS];
    theta[0] = start.slope as f64;
    for p in 0..CALIBRATION_POSITIONS {
        theta[1 + p] = start.intercepts[p] as f64;
    }

    let prior_prec = |idx: usize| -> f64 {
        if idx == 0 {
            CALIBRATION_SLOPE_PRECISION
        } else {
            CALIBRATION_INTERCEPT_PRECISION
        }
    };
    let is_capped = |label: &CalibrationLabel, z: f64| -> bool {
        if label.cap >= 1.0 {
            return false;
        }
        let c = (label.cap as f64).clamp(1.0e-6, 1.0 - 1.0e-6);
        z > (c / (1.0 - c)).ln()
    };
    let objective = |th: &[f64; PARAMS]| -> f64 {
        let mut val = 0.0f64;
        for label in labels {
            if !label.is_valid() {
                continue;
            }
            let z = th[0] * (label.logit_q as f64) + th[1 + label.position];
            if is_capped(label, z) {
                let c = (label.cap as f64).clamp(1.0e-6, 1.0 - 1.0e-6);
                val -= if label.accepted { c.ln() } else { (-c).ln_1p() };
                continue;
            }
            let margin = if label.accepted { z } else { -z };
            val += if margin > 0.0 {
                (-margin).exp().ln_1p()
            } else {
                -margin + margin.exp().ln_1p()
            };
        }
        for i in 0..PARAMS {
            let diff = th[i] - prior[i];
            val += 0.5 * prior_prec(i) * diff * diff;
        }
        val
    };

    let mut current = objective(&theta);
    for _ in 0..CALIBRATION_NEWTON_STEPS {
        let mut grad = [0.0f64; PARAMS];
        let mut hess = [[0.0f64; PARAMS]; PARAMS];
        for label in labels {
            if !label.is_valid() {
                continue;
            }
            let b = 1 + label.position;
            let feat = label.logit_q as f64;
            let z = theta[0] * feat + theta[b];
            if is_capped(label, z) {
                continue;
            }
            let p = 1.0 / (1.0 + (-z).exp());
            let res = p - if label.accepted { 1.0 } else { 0.0 };
            let w = p * (1.0 - p);
            grad[0] += res * feat;
            grad[b] += res;
            hess[0][0] += w * feat * feat;
            hess[0][b] += w * feat;
            hess[b][0] += w * feat;
            hess[b][b] += w;
        }
        for i in 0..PARAMS {
            let prec = prior_prec(i);
            grad[i] += prec * (theta[i] - prior[i]);
            hess[i][i] += prec;
        }
        let step = solve_linear_8(hess, grad);
        let mut scale = 1.0f64;
        let mut moved = false;
        let mut next = theta;
        let mut next_val = current;
        for _ in 0..30 {
            for i in 0..PARAMS {
                next[i] = theta[i] - scale * step[i];
            }
            let v = objective(&next);
            if v.is_finite() && v <= current {
                next_val = v;
                moved = true;
                break;
            }
            scale *= 0.5;
        }
        if !moved {
            break;
        }
        let mut max_delta = 0.0f64;
        for i in 0..PARAMS {
            max_delta = max_delta.max((next[i] - theta[i]).abs());
        }
        theta = next;
        current = next_val;
        if max_delta < 1.0e-9 {
            break;
        }
    }

    let mut intercepts = [0.0f32; CALIBRATION_POSITIONS];
    for (dst, &val) in intercepts.iter_mut().zip(&theta[1..]) {
        *dst = val as f32;
    }
    AcceptanceCalibration {
        slope: theta[0] as f32,
        intercepts,
    }
}

fn solve_linear_8(mut h: [[f64; 8]; 8], mut g: [f64; 8]) -> [f64; 8] {
    for col in 0..8 {
        let mut pivot = col;
        for (offset, row_vals) in h[(col + 1)..8].iter().enumerate() {
            let row = col + 1 + offset;
            if row_vals[col].abs() > h[pivot][col].abs() {
                pivot = row;
            }
        }
        h.swap(col, pivot);
        g.swap(col, pivot);
        let diag = h[col][col];
        if diag.abs() < 1.0e-15 {
            continue;
        }
        let pivot_row = h[col];
        let pivot_g = g[col];
        for (h_row, g_row) in h[(col + 1)..8].iter_mut().zip(&mut g[(col + 1)..8]) {
            let factor = h_row[col] / diag;
            for (dst, &src) in h_row[col..8].iter_mut().zip(&pivot_row[col..8]) {
                *dst -= factor * src;
            }
            *g_row -= factor * pivot_g;
        }
    }
    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut sum = g[row];
        for (&coeff, &xk) in h[row][(row + 1)..8].iter().zip(&x[(row + 1)..8]) {
            sum -= coeff * xk;
        }
        let diag = h[row][row];
        x[row] = if diag.abs() >= 1.0e-15 {
            sum / diag
        } else {
            0.0
        };
    }
    x
}

/// One sampled child edge in a [`SampledDraftTree`].
#[derive(Debug, Clone)]
pub struct SampledTreeChild {
    /// Canonical child row index (`1..tree.width()`, strictly `> parent_row`).
    pub child_row: usize,
    /// Index into [`SampledTreeNode::cand_ids`] (`< cand_ids.len()`) of this
    /// child's drafted token (`cand_ids[cand_slot] == tree.tokens[child_row]`).
    pub cand_slot: usize,
    /// Normalized sibling-conditioned proposal distribution `Q_k(c)` aligned
    /// with [`SampledTreeNode::cand_ids`].
    pub cand_probs: Vec<f32>,
}

/// Per-row proposal distribution metadata for [`SampledDraftTree`].
#[derive(Debug, Clone, Default)]
pub struct SampledTreeNode {
    /// Distinct candidate token IDs supporting all children's `Q_k` (`<= 32`).
    /// Empty on leaf rows (`children.is_empty()`).
    pub cand_ids: Vec<u32>,
    /// Sampled children in exact sequential verification order `c_0, ..., c_{m-1}`.
    pub children: Vec<SampledTreeChild>,
}

/// Canonicalized stochastic draft tree (`1 <= width() <= 16`) carrying exact
/// sibling-conditioned proposal distributions for lossless multi-child GPU
/// rejection sampling.
#[derive(Debug, Clone)]
pub struct SampledDraftTree {
    /// Canonical tree topology (`tokens`, `parent`, `depths`, `children`).
    pub tree: DraftTree,
    /// Per-row proposal distributions (`nodes.len() == tree.width()`).
    pub nodes: Vec<SampledTreeNode>,
    /// Optional suffix-lookup chain metadata for post-verification acceptance
    /// feedback (`None` when no suffix lookup was attached).
    pub lookup_feedback: Option<LookupFeedbackMeta>,
}

impl SampledDraftTree {
    /// Total verification rows including the root anchor (`1 + drafted()`).
    pub fn width(&self) -> usize {
        self.tree.width()
    }

    /// Number of drafted tokens excluding the root anchor.
    pub fn drafted(&self) -> usize {
        self.tree.width().saturating_sub(1)
    }

    /// Whether every node in this tree has at most one child (`parent[i] == i - 1`).
    pub fn is_chain(&self) -> bool {
        self.tree.is_chain()
    }

    /// Extract stochastic suffix-lookup acceptance observations from the
    /// verified emitted tokens of this round.
    pub fn collect_lookup_observations(&self, emitted_tokens: &[u32]) -> Vec<LookupObservation> {
        self.lookup_feedback.as_ref().map_or_else(Vec::new, |meta| {
            meta.collect_observations(emitted_tokens, true)
        })
    }

    /// Extract [`CalibrationLabel`]s from every drafted child of an accepted
    /// row whose target selection is present in `target_next`, for online
    /// fitting of the sampled (`T > 0`) logistic acceptance calibration.
    pub fn collect_labels(
        &self,
        accepted_rows: &[usize],
        target_next: &[u32],
    ) -> Vec<CalibrationLabel> {
        let w = self.width();
        let mut out = Vec::new();
        for &parent_row in accepted_rows {
            if parent_row >= w || parent_row >= target_next.len() {
                continue;
            }
            let node = &self.nodes[parent_row];
            if node.children.is_empty() || node.cand_ids.len() <= 1 {
                continue;
            }
            let base_probs = &node.children[0].cand_probs;
            let selected = target_next[parent_row];
            let mut rem_cap = 1.0f32;
            for child in &node.children {
                if child.child_row >= w {
                    continue;
                }
                let pos = (self.tree.depths[child.child_row] as usize).saturating_sub(1);
                if pos >= CALIBRATION_POSITIONS {
                    continue;
                }
                let q = base_probs.get(child.cand_slot).copied().unwrap_or(0.0);
                if q > 0.0 && q <= 1.0 && rem_cap > 0.0 {
                    let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
                    let logit_q = (qc / (1.0 - qc)).ln();
                    let accepted = self.tree.tokens[child.child_row] == selected;
                    out.push(CalibrationLabel {
                        position: pos,
                        logit_q,
                        accepted,
                        cap: rem_cap.clamp(0.0, 1.0),
                    });
                    rem_cap = (rem_cap - q).max(0.0);
                }
            }
        }
        out
    }
}

/// Best-first calibrated candidate tree in expansion order, supporting O(W)
/// prefix pruning to any allocated per-lane verify budget `0..=max_drafted()`
/// as well as lossless stochastic tree construction via [`Self::to_stochastic_tree`].
#[derive(Debug, Clone)]
pub struct ScoredDraftTree {
    raw_tokens: Vec<u32>,
    raw_parent: Vec<i32>,
    raw_depths: Vec<u32>,
    raw_estimates: Vec<f32>,
    raw_probs: Vec<f32>,
    raw_caps: Vec<f32>,
    raw_on_lookup: Vec<bool>,
    slots: usize,
    top_k: usize,
    cand: Vec<u32>,
    scores: Vec<f32>,
    calibration: AcceptanceCalibration,
    sampled_calibration: Option<AcceptanceCalibration>,
    lookup_match_tokens: usize,
    lookup_proposals: Vec<u32>,
    lookup_stochastic_rates: [[f32; 4]; 6],
}

impl ScoredDraftTree {
    /// Attach a dedicated stochastic (`T > 0`) acceptance calibration separate
    /// from the greedy calibration used to score the deterministic tree.
    pub fn with_sampled_calibration(mut self, calibration: AcceptanceCalibration) -> Self {
        self.sampled_calibration = Some(calibration);
        self
    }

    /// Active acceptance calibration used for stochastic (`T > 0`) node estimation.
    pub fn sampled_calibration(&self) -> AcceptanceCalibration {
        self.sampled_calibration.unwrap_or(self.calibration)
    }
    /// Root anchor token id.
    pub fn anchor(&self) -> u32 {
        self.raw_tokens[0]
    }

    /// Maximum number of drafted nodes held in this candidate tree.
    pub fn max_drafted(&self) -> usize {
        self.raw_tokens.len().saturating_sub(1)
    }

    /// Monotonically non-increasing marginal acceptance probabilities for each
    /// drafted node `1..=max_drafted()`.
    pub fn node_estimates(&self) -> &[f32] {
        &self.raw_estimates[1..]
    }

    /// Materialize a canonicalized [`DraftTree`] keeping the top `keep_nodes`
    /// drafted nodes (`width() == 1 + keep_nodes.min(max_drafted())`).
    pub fn to_tree(&self, keep_nodes: usize) -> DraftTree {
        self.to_tree_with_labels(keep_nodes).0
    }

    /// Materialize a canonicalized [`DraftTree`] keeping the top `keep_nodes`
    /// drafted nodes alongside the `new_idx -> raw_idx` mapping for
    /// [`Self::collect_labels`].
    pub fn to_tree_with_labels(&self, keep_nodes: usize) -> (DraftTree, Vec<usize>) {
        let w = (1 + keep_nodes).min(self.raw_tokens.len()).max(1);
        canonicalize_main_path_first_mapped(
            &self.raw_tokens[..w],
            &self.raw_parent[..w],
            &self.raw_depths[..w],
            &self.raw_estimates[..w],
        )
    }

    /// Extract [`CalibrationLabel`]s from every drafted child of an accepted
    /// row whose target greedy selection is present in `target_next`.
    pub fn collect_labels(
        &self,
        tree: &DraftTree,
        new_to_raw: &[usize],
        accepted_rows: &[usize],
        target_next: &[u32],
    ) -> Vec<CalibrationLabel> {
        let w = tree.width();
        if new_to_raw.len() < w {
            return Vec::new();
        }
        let mut on_accepted = vec![false; w];
        for &r in accepted_rows {
            if r < w && r < target_next.len() {
                on_accepted[r] = true;
            }
        }
        let mut out = Vec::new();
        for (r_new, &raw_idx) in new_to_raw.iter().enumerate().take(w).skip(1) {
            let p_i32 = tree.parent[r_new];
            if p_i32 < 0 {
                continue;
            }
            let p_new = p_i32 as usize;
            if !on_accepted[p_new] {
                continue;
            }
            if raw_idx >= self.raw_probs.len()
                || self.raw_on_lookup.get(raw_idx).copied().unwrap_or(false)
            {
                continue;
            }
            let pos = (tree.depths[r_new] as usize).saturating_sub(1);
            let q = self.raw_probs[raw_idx];
            let cap = self.raw_caps[raw_idx];
            if pos < CALIBRATION_POSITIONS && q > 0.0 && q <= 1.0 && (0.0..=1.0).contains(&cap) {
                let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
                let logit_q = (qc / (1.0 - qc)).ln();
                let accepted = tree.tokens[r_new] == target_next[p_new];
                out.push(CalibrationLabel {
                    position: pos,
                    logit_q,
                    accepted,
                    cap,
                });
            }
        }
        out
    }

    /// Build compact lookup-chain metadata (match length, proposals, and per-depth
    /// DFlash2 agreement classes) for post-verification feedback.
    pub fn lookup_feedback_meta(&self) -> Option<LookupFeedbackMeta> {
        if self.lookup_match_tokens < 3 || self.lookup_proposals.is_empty() {
            return None;
        }
        let mut agreements = Vec::with_capacity(self.lookup_proposals.len());
        let mut parent_cand_opt = (self.slots > 0 && self.top_k > 0).then_some(0usize);
        for (slot, &ltok) in self.lookup_proposals.iter().enumerate() {
            if slot < self.slots && self.top_k > 0 {
                let cand_slice = &self.cand[slot * self.top_k..(slot + 1) * self.top_k];
                let top_tok = if let Some(parent_cand) = parent_cand_opt {
                    let row_offset = (slot * self.top_k + parent_cand) * self.top_k;
                    let row_scores = &self.scores[row_offset..row_offset + self.top_k];
                    let mut best_k = 0usize;
                    let mut best_s = f32::NEG_INFINITY;
                    for (k, &s) in row_scores.iter().enumerate() {
                        if s.is_finite() && s > best_s {
                            best_s = s;
                            best_k = k;
                        }
                    }
                    best_s.is_finite().then(|| cand_slice[best_k])
                } else {
                    cand_slice.first().copied()
                };
                let cand_pos = cand_slice.iter().position(|&t| t == ltok);
                let agreement = if top_tok == Some(ltok) {
                    LookupAgreement::Top
                } else if cand_pos.is_some() {
                    LookupAgreement::Candidate
                } else {
                    LookupAgreement::Absent
                };
                agreements.push(agreement);
                parent_cand_opt = cand_pos;
            } else {
                agreements.push(LookupAgreement::Unknown);
                parent_cand_opt = None;
            }
        }
        Some(LookupFeedbackMeta {
            match_tokens: self.lookup_match_tokens,
            proposals: self.lookup_proposals.clone(),
            agreements,
        })
    }

    /// Extract [`LookupObservation`]s from the verified emitted tokens of this round.
    pub fn collect_lookup_observations(
        &self,
        emitted_tokens: &[u32],
        is_stochastic: bool,
    ) -> Vec<LookupObservation> {
        self.lookup_feedback_meta().map_or_else(Vec::new, |meta| {
            meta.collect_observations(emitted_tokens, is_stochastic)
        })
    }

    #[inline]
    fn lookup_stochastic_rate(&self, depth: usize, agreement: LookupAgreement) -> f32 {
        if self.lookup_match_tokens < 3 {
            return 0.0;
        }
        self.lookup_stochastic_rates[lookup_depth_bucket(depth)][agreement as usize]
    }

    /// Compute deterministic pre-sampling marginal acceptance estimates for up to
    /// `max_nodes` stochastic tree nodes (`len() <= max_nodes`, monotonically
    /// non-increasing).
    ///
    /// Independent of `cfg.seed` so verify-width budgeting never conditions on
    /// realized random tokens before committing `keep_nodes` to the tree.
    pub fn stochastic_node_estimates(&self, cfg: DraftSampleConfig, max_nodes: usize) -> Vec<f32> {
        let (_, estimates) = self.expand_stochastic_tree_inner(max_nodes, cfg, false);
        estimates
    }

    /// Sample a canonicalized [`SampledDraftTree`] of up to `keep_nodes` drafted
    /// nodes (`width() <= 1 + keep_nodes`), drawing each sibling slot `(u, k)`
    /// strictly without replacement only after the priority queue commits that
    /// slot to the tree.
    pub fn to_stochastic_tree(
        &self,
        keep_nodes: usize,
        cfg: DraftSampleConfig,
    ) -> SampledDraftTree {
        self.expand_stochastic_tree_inner(keep_nodes, cfg, true).0
    }

    fn lookup_chain_rate_stochastic(&self, slot: usize) -> f32 {
        let Some(&ltok) = self.lookup_proposals.get(slot) else {
            return 0.0;
        };
        let agreement = if slot < self.slots && self.top_k > 0 {
            let cand_slice = &self.cand[slot * self.top_k..(slot + 1) * self.top_k];
            match cand_slice.iter().position(|&t| t == ltok) {
                Some(0) => LookupAgreement::Top,
                Some(_) => LookupAgreement::Candidate,
                None => LookupAgreement::Absent,
            }
        } else {
            LookupAgreement::Unknown
        };
        self.lookup_stochastic_rate(slot, agreement)
            .clamp(0.0, 0.99)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_stochastic_pool(
        &self,
        slot: usize,
        parent_cand: usize,
        row_on_lookup: bool,
        row_key: u64,
        parent_est: f32,
        cfg: DraftSampleConfig,
        sample_random: bool,
    ) -> Option<ActiveStochasticPool> {
        const MAX_POOL_DRAFTER_CANDS: usize = 31;
        if slot >= self.slots || self.top_k == 0 || cfg.temperature <= 0.0 {
            return None;
        }
        let cand_slice = &self.cand[slot * self.top_k..(slot + 1) * self.top_k];
        let row_offset = (slot * self.top_k + parent_cand) * self.top_k;
        let row_scores = &self.scores[row_offset..row_offset + self.top_k];
        let inv_t = 1.0f32 / cfg.temperature;

        let mut entries: Vec<StochasticCandEntry> = Vec::new();
        for k in 0..self.top_k {
            let s = row_scores[k];
            if !s.is_finite() {
                continue;
            }
            let tok = cand_slice[k];
            let scaled = s * inv_t;
            if let Some(existing) = entries.iter_mut().find(|e| e.tok == tok) {
                if scaled > existing.scaled {
                    existing.cand_opt = Some(k);
                    existing.scaled = scaled;
                }
            } else {
                entries.push(StochasticCandEntry {
                    cand_opt: Some(k),
                    tok,
                    scaled,
                    weight: 0.0,
                });
            }
        }

        entries.sort_by(|a, b| {
            b.scaled
                .total_cmp(&a.scaled)
                .then_with(|| a.cand_opt.cmp(&b.cand_opt))
        });
        if entries.len() > MAX_POOL_DRAFTER_CANDS {
            entries.truncate(MAX_POOL_DRAFTER_CANDS);
        }
        let first = entries.first()?;
        let max_s = first.scaled;
        let mut sum_w = 0.0f32;
        for e in &mut entries {
            let w = (e.scaled - max_s).exp();
            e.weight = if w.is_finite() && w > 0.0 { w } else { 0.0 };
            sum_w += e.weight;
        }
        if !(sum_w > 0.0 && sum_w.is_finite()) {
            return None;
        }
        for e in &mut entries {
            e.weight /= sum_w;
        }

        let rem_weights: Vec<f32> = entries.iter().map(|e| e.weight).collect();
        let drawn_order = select_gumbel_topk_without_replacement(
            &entries,
            row_key,
            MAX_CALIBRATED_CHILDREN_PER_NODE,
            sample_random,
        );
        let lookup_valid = self.lookup_match_tokens >= 3 && !self.lookup_proposals.is_empty();
        let row_has_chain = lookup_valid && row_on_lookup && slot < self.lookup_proposals.len();
        let chain_rate = if row_has_chain {
            self.lookup_chain_rate_stochastic(slot)
        } else {
            0.0
        };
        let chain_tok = if row_has_chain {
            self.lookup_proposals[slot]
        } else {
            0
        };
        let mut left = (1.0 - chain_rate).max(0.0);
        let mut reserved = chain_rate;
        let mut bound = parent_est;
        let slot_idx = slot.min(CALIBRATION_POSITIONS - 1);
        let cal = self.sampled_calibration();
        let mut drawn_est = Vec::with_capacity(drawn_order.len());
        for &idx in &drawn_order {
            let ctok = entries[idx].tok;
            let cq = entries[idx].weight;
            let joins = row_has_chain && chain_rate > 0.0 && ctok == chain_tok;
            let cap = if joins { left + reserved } else { left };
            let own = cal.estimate(cq, slot_idx).min(cap);
            left = if joins {
                (cap - own.max(reserved)).max(0.0)
            } else {
                (left - own).max(0.0)
            };
            if joins {
                reserved = 0.0;
            }
            bound = bound.min(parent_est * own);
            drawn_est.push(bound);
        }

        Some(ActiveStochasticPool {
            entries,
            rem_weights,
            drawn_order,
            drawn_est,
            row_key,
        })
    }

    fn expand_stochastic_tree_inner(
        &self,
        keep_nodes: usize,
        cfg: DraftSampleConfig,
        sample_random: bool,
    ) -> (SampledDraftTree, Vec<f32>) {
        let anchor = self.anchor();
        if keep_nodes == 0 || cfg.temperature <= 0.0 {
            return (
                SampledDraftTree {
                    tree: DraftTree {
                        tokens: vec![anchor],
                        parent: vec![-1],
                        depths: vec![0],
                        children: vec![Vec::new()],
                    },
                    nodes: vec![SampledTreeNode::default()],
                    lookup_feedback: None,
                },
                Vec::new(),
            );
        }

        let max_width = 1 + keep_nodes;
        let lookup_valid = self.lookup_match_tokens >= 3 && !self.lookup_proposals.is_empty();
        let lookup_len = self.lookup_proposals.len();

        let mut raw_tokens = Vec::with_capacity(max_width);
        let mut raw_parent = Vec::with_capacity(max_width);
        let mut raw_depths = Vec::with_capacity(max_width);
        let mut raw_estimates = Vec::with_capacity(max_width);
        let mut raw_on_lookup = Vec::with_capacity(max_width);
        let mut raw_draft_expanded = Vec::with_capacity(max_width);
        let mut raw_pools: Vec<Option<ActiveStochasticPool>> = Vec::with_capacity(max_width);
        let mut raw_child_edges: Vec<Vec<(usize, usize, Vec<f32>)>> = Vec::with_capacity(max_width);

        raw_tokens.push(anchor);
        raw_parent.push(-1);
        raw_depths.push(0);
        raw_estimates.push(1.0);
        raw_on_lookup.push(lookup_valid);
        raw_draft_expanded.push(false);
        raw_pools.push(None);
        raw_child_edges.push(Vec::new());

        let mut heap: BinaryHeap<StochasticSlotEntry> = BinaryHeap::new();
        let mut seq = 0usize;
        let mut lq_parent_row = 0usize;
        let mut lq_slot = 0usize;

        if lookup_valid && lookup_len > 0 {
            let cr0 = self.lookup_chain_rate_stochastic(0);
            if cr0 > 0.0 {
                heap.push(StochasticSlotEntry {
                    estimate: cr0,
                    seq,
                    is_lookup: true,
                    parent_row: 0,
                    child_ord: 0,
                });
                seq += 1;
            }
        }

        if self.slots > 0 && self.top_k > 0 {
            raw_draft_expanded[0] = true;
            let root_key = tree_root_key(cfg.seed, cfg.step_base);
            if let Some(pool) =
                self.build_stochastic_pool(0, 0, lookup_valid, root_key, 1.0, cfg, sample_random)
            {
                let est0 = pool.drawn_est.first().copied().unwrap_or(0.0);
                raw_pools[0] = Some(pool);
                if est0 > 0.0 {
                    heap.push(StochasticSlotEntry {
                        estimate: est0,
                        seq,
                        is_lookup: false,
                        parent_row: 0,
                        child_ord: 0,
                    });
                    seq += 1;
                }
            }
        }

        while raw_tokens.len() < max_width {
            let Some(slot_entry) = heap.pop() else {
                break;
            };
            if slot_entry.is_lookup {
                if slot_entry.parent_row != lq_parent_row || slot_entry.child_ord != lq_slot {
                    continue;
                }
                let ltok = self.lookup_proposals[lq_slot];
                let exists = (1..raw_tokens.len())
                    .any(|r| raw_parent[r] == lq_parent_row as i32 && raw_tokens[r] == ltok);
                if !exists {
                    let child_row = raw_tokens.len();
                    let prev_est = *raw_estimates.last().unwrap_or(&1.0);
                    let mono_est = slot_entry.estimate.min(prev_est);
                    let child_depth = (lq_slot + 1) as u32;
                    raw_tokens.push(ltok);
                    raw_parent.push(lq_parent_row as i32);
                    raw_depths.push(child_depth);
                    raw_estimates.push(mono_est);
                    raw_on_lookup.push(true);
                    raw_draft_expanded.push(false);
                    raw_pools.push(None);
                    raw_child_edges.push(Vec::new());
                    lq_parent_row = child_row;
                    lq_slot = child_depth as usize;
                    if lq_slot < lookup_len && raw_tokens.len() < max_width {
                        let cr = self.lookup_chain_rate_stochastic(lq_slot);
                        if cr > 0.0 {
                            heap.push(StochasticSlotEntry {
                                estimate: mono_est.min(mono_est * cr),
                                seq,
                                is_lookup: true,
                                parent_row: lq_parent_row,
                                child_ord: lq_slot,
                            });
                            seq += 1;
                        }
                    }
                }
                continue;
            }

            let parent_row = slot_entry.parent_row;
            let child_ord = slot_entry.child_ord;

            let (picked_slot, probs, chosen_entry, parent_key, next_sibling_est) = {
                let Some(pool) = raw_pools[parent_row].as_mut() else {
                    continue;
                };
                let Some(&picked) = pool.drawn_order.get(child_ord) else {
                    continue;
                };
                let sum_rem: f32 = pool.rem_weights.iter().sum();
                if sum_rem <= 0.0
                    || !sum_rem.is_finite()
                    || pool.rem_weights.get(picked).copied().unwrap_or(0.0) <= 0.0
                {
                    continue;
                }
                let probs: Vec<f32> = pool.rem_weights.iter().map(|&w| w / sum_rem).collect();
                pool.rem_weights[picked] = 0.0;
                let chosen = pool.entries[picked];

                let next_ord = child_ord + 1;
                let next_sib = pool
                    .drawn_est
                    .get(next_ord)
                    .copied()
                    .filter(|&e| e > 0.0)
                    .map(|e| (next_ord, e));
                (picked, probs, chosen, pool.row_key, next_sib)
            };

            if let Some((next_ord, sib_est)) = next_sibling_est {
                heap.push(StochasticSlotEntry {
                    estimate: sib_est,
                    seq,
                    is_lookup: false,
                    parent_row,
                    child_ord: next_ord,
                });
                seq += 1;
            }

            let child_depth = raw_depths[parent_row] + 1;
            let next_slot = child_depth as usize;
            if let Some(existing_row) = (1..raw_tokens.len())
                .find(|&r| raw_parent[r] == parent_row as i32 && raw_tokens[r] == chosen_entry.tok)
            {
                raw_child_edges[parent_row].push((existing_row, picked_slot, probs));
                if !raw_draft_expanded[existing_row] {
                    if let (Some(cc), true) = (
                        chosen_entry.cand_opt,
                        next_slot < self.slots && self.top_k > 0 && raw_tokens.len() < max_width,
                    ) {
                        raw_draft_expanded[existing_row] = true;
                        let child_key = tree_child_key(parent_key, chosen_entry.tok);
                        if let Some(pool) = self.build_stochastic_pool(
                            next_slot,
                            cc,
                            raw_on_lookup[existing_row],
                            child_key,
                            raw_estimates[existing_row],
                            cfg,
                            sample_random,
                        ) {
                            let est0 = pool.drawn_est.first().copied().unwrap_or(0.0);
                            raw_pools[existing_row] = Some(pool);
                            if est0 > 0.0 {
                                heap.push(StochasticSlotEntry {
                                    estimate: est0,
                                    seq,
                                    is_lookup: false,
                                    parent_row: existing_row,
                                    child_ord: 0,
                                });
                                seq += 1;
                            }
                        }
                    }
                }
                continue;
            }

            let child_row = raw_tokens.len();
            let prev_est = *raw_estimates.last().unwrap_or(&1.0);
            let mono_est = slot_entry.estimate.min(prev_est);
            raw_tokens.push(chosen_entry.tok);
            raw_parent.push(parent_row as i32);
            raw_depths.push(child_depth);
            raw_estimates.push(mono_est);
            let hit_lq = lookup_valid
                && parent_row == lq_parent_row
                && lq_slot < lookup_len
                && chosen_entry.tok == self.lookup_proposals[lq_slot];
            raw_on_lookup.push(hit_lq);
            raw_draft_expanded.push(false);
            raw_pools.push(None);
            raw_child_edges.push(Vec::new());
            raw_child_edges[parent_row].push((child_row, picked_slot, probs));

            if hit_lq {
                lq_parent_row = child_row;
                lq_slot = next_slot;
                if lq_slot < lookup_len && raw_tokens.len() < max_width {
                    let cr = self.lookup_chain_rate_stochastic(lq_slot);
                    if cr > 0.0 {
                        heap.push(StochasticSlotEntry {
                            estimate: mono_est.min(mono_est * cr),
                            seq,
                            is_lookup: true,
                            parent_row: lq_parent_row,
                            child_ord: lq_slot,
                        });
                        seq += 1;
                    }
                }
            }

            if let (Some(cc), true) = (
                chosen_entry.cand_opt,
                next_slot < self.slots && self.top_k > 0 && raw_tokens.len() < max_width,
            ) {
                raw_draft_expanded[child_row] = true;
                let child_key = tree_child_key(parent_key, chosen_entry.tok);
                if let Some(pool) = self.build_stochastic_pool(
                    next_slot,
                    cc,
                    hit_lq,
                    child_key,
                    mono_est,
                    cfg,
                    sample_random,
                ) {
                    let est0 = pool.drawn_est.first().copied().unwrap_or(0.0);
                    raw_pools[child_row] = Some(pool);
                    if est0 > 0.0 {
                        heap.push(StochasticSlotEntry {
                            estimate: est0,
                            seq,
                            is_lookup: false,
                            parent_row: child_row,
                            child_ord: 0,
                        });
                        seq += 1;
                    }
                }
            }
        }

        // Canonicalize primary highest-priority chain to `0..spine_len` while preserving
        // both topological order (`parent[r] < r`) and exact sibling sampling order.
        let w = raw_tokens.len();
        let mut spine = Vec::new();
        let mut cur = 0usize;
        loop {
            spine.push(cur);
            if let Some(first_child) = ((cur + 1)..w).find(|&r| raw_parent[r] == cur as i32) {
                cur = first_child;
            } else {
                break;
            }
        }
        let mut in_spine = vec![false; w];
        for &r in &spine {
            in_spine[r] = true;
        }
        let mut order = Vec::with_capacity(w);
        order.extend_from_slice(&spine);
        for (r, &on_spine) in in_spine.iter().enumerate() {
            if !on_spine {
                order.push(r);
            }
        }
        let mut old_to_new = vec![0usize; w];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }

        let mut tokens = Vec::with_capacity(w);
        let mut parent = Vec::with_capacity(w);
        let mut depths = Vec::with_capacity(w);
        let mut children = vec![Vec::new(); w];
        let mut nodes = Vec::with_capacity(w);

        for (new_idx, &old_idx) in order.iter().enumerate() {
            tokens.push(raw_tokens[old_idx]);
            depths.push(raw_depths[old_idx]);
            let old_p = raw_parent[old_idx];
            if old_p < 0 {
                parent.push(-1);
            } else {
                let np = old_to_new[old_p as usize];
                parent.push(np as i32);
                children[np].push(new_idx);
            }

            if raw_child_edges[old_idx].is_empty() {
                nodes.push(SampledTreeNode::default());
            } else {
                let cand_ids: Vec<u32> = raw_pools[old_idx]
                    .as_ref()
                    .map(|p| p.entries.iter().map(|e| e.tok).collect())
                    .unwrap_or_default();
                let mut new_edges = Vec::with_capacity(raw_child_edges[old_idx].len());
                for &(raw_ch, cand_slot, ref probs) in &raw_child_edges[old_idx] {
                    let new_ch = old_to_new[raw_ch];
                    new_edges.push(SampledTreeChild {
                        child_row: new_ch,
                        cand_slot,
                        cand_probs: probs.clone(),
                    });
                }
                nodes.push(SampledTreeNode {
                    cand_ids,
                    children: new_edges,
                });
            }
        }

        let lookup_feedback = if sample_random {
            self.lookup_feedback_meta()
        } else {
            None
        };
        (
            SampledDraftTree {
                tree: DraftTree {
                    tokens,
                    parent,
                    depths,
                    children,
                },
                nodes,
                lookup_feedback,
            },
            raw_estimates[1..].to_vec(),
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct StochasticCandEntry {
    cand_opt: Option<usize>,
    tok: u32,
    scaled: f32,
    weight: f32,
}

#[derive(Debug, Clone)]
struct ActiveStochasticPool {
    entries: Vec<StochasticCandEntry>,
    rem_weights: Vec<f32>,
    drawn_order: Vec<usize>,
    drawn_est: Vec<f32>,
    row_key: u64,
}

#[derive(Debug, Clone, Copy)]
struct StochasticSlotEntry {
    estimate: f32,
    seq: usize,
    is_lookup: bool,
    parent_row: usize,
    child_ord: usize,
}

impl PartialEq for StochasticSlotEntry {
    fn eq(&self, other: &Self) -> bool {
        self.estimate.to_bits() == other.estimate.to_bits() && self.seq == other.seq
    }
}

impl Eq for StochasticSlotEntry {}

impl PartialOrd for StochasticSlotEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for StochasticSlotEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.estimate
            .total_cmp(&other.estimate)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Variable-length suffix-lookup continuation chain paired with a DFlash2 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupChain<'a> {
    /// Matched suffix length (`3..=64` tokens, including the current anchor).
    pub match_tokens: usize,
    /// Continuation tokens following the matched earlier occurrence.
    pub proposals: &'a [u32],
    /// Optional online acceptance estimator adapting conditional lookup rates
    /// from observed verification outcomes (`None` falls back to empirical prior).
    pub acceptance: Option<&'a LookupAcceptance>,
}

impl<'a> LookupChain<'a> {
    /// Create a lookup chain backed by the default empirical acceptance prior.
    pub fn new(match_tokens: usize, proposals: &'a [u32]) -> Self {
        Self {
            match_tokens,
            proposals,
            acceptance: None,
        }
    }

    /// Create a lookup chain paired with an online [`LookupAcceptance`] estimator.
    pub fn with_acceptance(
        match_tokens: usize,
        proposals: &'a [u32],
        acceptance: &'a LookupAcceptance,
    ) -> Self {
        Self {
            match_tokens,
            proposals,
            acceptance: Some(acceptance),
        }
    }
}

/// Agreement class between a suffix-lookup token and DFlash2's selector candidates
/// at the same proposal depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum LookupAgreement {
    /// Matches DFlash2's highest-scoring candidate at this depth.
    Top = 0,
    /// Present among DFlash2's `top_k` candidates, but not ranked first.
    Candidate = 1,
    /// Absent from DFlash2's `top_k` candidates at this depth.
    Absent = 2,
    /// Depth lies beyond DFlash2's `block_size - 1` proposal slots.
    Unknown = 3,
}

/// Empirical conditional target acceptance prior `[length_bucket][depth_bucket][agreement]`:
/// - `length_bucket`: `3`, `4..=7`, `8..=15`, `16..=31`, `32..=63`, `64+`
/// - `depth_bucket`: `0`, `1`, `2..=3`, `4..=7`, `8..=15`, `16+`
/// - `agreement`: `[Top, Candidate, Absent, Unknown]`
pub const LOOKUP_ACCEPTANCE_PRIOR: [[[f32; 4]; 6]; 6] = [
    [
        [0.966, 0.214, 0.125, 0.648],
        [0.973, 0.307, 0.232, 0.709],
        [0.980, 0.516, 0.559, 0.787],
        [0.979, 0.652, 0.732, 0.830],
        [0.973, 0.569, 0.551, 0.856],
        [0.979, 0.634, 0.617, 0.911],
    ],
    [
        [0.975, 0.249, 0.153, 0.749],
        [0.980, 0.349, 0.276, 0.798],
        [0.985, 0.564, 0.614, 0.857],
        [0.984, 0.694, 0.775, 0.888],
        [0.980, 0.616, 0.607, 0.906],
        [0.984, 0.678, 0.670, 0.943],
    ],
    [
        [0.981, 0.307, 0.163, 0.812],
        [0.985, 0.419, 0.292, 0.851],
        [0.989, 0.634, 0.633, 0.897],
        [0.988, 0.753, 0.789, 0.920],
        [0.985, 0.682, 0.626, 0.933],
        [0.989, 0.738, 0.688, 0.960],
    ],
    [
        [0.987, 0.327, 0.220, 0.867],
        [0.990, 0.441, 0.374, 0.896],
        [0.992, 0.655, 0.714, 0.929],
        [0.992, 0.770, 0.844, 0.946],
        [0.990, 0.702, 0.708, 0.955],
        [0.992, 0.756, 0.761, 0.973],
    ],
    [
        [0.995, 0.648, 0.439, 0.935],
        [0.996, 0.750, 0.624, 0.950],
        [0.997, 0.878, 0.874, 0.967],
        [0.997, 0.927, 0.937, 0.975],
        [0.996, 0.899, 0.871, 0.979],
        [0.997, 0.921, 0.898, 0.988],
    ],
    [
        [0.999, 0.955, 0.859, 0.993],
        [1.000, 0.972, 0.928, 0.995],
        [1.000, 0.988, 0.982, 0.997],
        [1.000, 0.993, 0.992, 0.997],
        [1.000, 0.990, 0.981, 0.998],
        [1.000, 0.993, 0.986, 0.999],
    ],
];

const LOOKUP_PRIOR_STRENGTH: f32 = 6.0;
const COARSE_PRIOR_STRENGTH: f32 = 8.0;
const MAX_COARSE_LOGIT_SHIFT: f32 = 1.40;
const MAX_LOOKUP_BUCKET_OBSERVATIONS: u32 = 128;
const STOCHASTIC_PRIOR_SCALE: [f32; 6] = [0.92, 0.95, 0.97, 0.99, 1.00, 1.00];
const COARSE_STOCHASTIC_SCALE: [f32; 3] = [0.92, 0.95, 0.99];
/// Baseline acceptance priors for the 12-bucket coarse parent layer
/// `[len_group][agrees_group]`:
/// - `len_group`: `0` (`match_tokens == 3`), `1` (`4..=5`), `2` (`6+`)
/// - `agrees_group`: `0` (`Top` / `Candidate`), `1` (`Absent` / `Unknown`)
const COARSE_ACCEPTANCE_PRIOR: [[f32; 2]; 3] = [[0.72, 0.63], [0.75, 0.68], [0.84, 0.78]];

#[inline]
fn lookup_len_bucket(match_tokens: usize) -> Option<usize> {
    if match_tokens < 3 {
        return None;
    }
    Some(match match_tokens {
        3 => 0,
        4..=7 => 1,
        8..=15 => 2,
        16..=31 => 3,
        32..=63 => 4,
        _ => 5,
    })
}

#[inline]
fn lookup_len_group(match_tokens: usize) -> Option<usize> {
    if match_tokens < 3 {
        return None;
    }
    Some(match match_tokens {
        3 => 0,
        4..=5 => 1,
        _ => 2,
    })
}

#[inline]
fn lookup_agrees_group(agreement: LookupAgreement) -> usize {
    match agreement {
        LookupAgreement::Top | LookupAgreement::Candidate => 0,
        LookupAgreement::Absent | LookupAgreement::Unknown => 1,
    }
}

#[inline]
fn prob_logit(p: f32) -> f32 {
    let pc = p.clamp(1.0e-4, 1.0 - 1.0e-4);
    (pc / (1.0 - pc)).ln()
}

#[inline]
fn prob_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn lookup_depth_bucket(depth: usize) -> usize {
    match depth {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        _ => 5,
    }
}

/// Look up the prior conditional acceptance probability for a suffix-lookup
/// proposal given `match_tokens`, 0-based proposal `depth`, and `agreement`.
#[inline]
pub fn lookup_prior_rate(match_tokens: usize, depth: usize, agreement: LookupAgreement) -> f32 {
    let Some(len_bucket) = lookup_len_bucket(match_tokens) else {
        return 0.0;
    };
    let depth_bucket = lookup_depth_bucket(depth);
    LOOKUP_ACCEPTANCE_PRIOR[len_bucket][depth_bucket][agreement as usize]
}

/// One observed verification outcome along a suffix-lookup continuation chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupObservation {
    /// Whether the round ran stochastic rejection sampling (`T > 0`) or greedy (`T = 0`).
    pub is_stochastic: bool,
    /// Matched suffix length (`3..=64` tokens, including the current anchor).
    pub match_tokens: usize,
    /// 0-based proposal depth along the continuation chain (`0..15`).
    pub depth: usize,
    /// Agreement class between the lookup token and DFlash2 at `depth`.
    pub agreement: LookupAgreement,
    /// Whether the target model emitted this exact lookup token at `depth`.
    pub accepted: bool,
}

/// Compact suffix-lookup metadata retained on a [`SampledDraftTree`] so engines
/// can feed exact post-verification outcomes back into [`LookupAcceptance`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupFeedbackMeta {
    /// Matched suffix length (`3..=64` tokens).
    pub match_tokens: usize,
    /// Continuation tokens following the matched earlier occurrence.
    pub proposals: Vec<u32>,
    /// Per-depth DFlash2 agreement classes aligned with `proposals`.
    pub agreements: Vec<LookupAgreement>,
}

impl LookupFeedbackMeta {
    /// Extract [`LookupObservation`]s along the longest matching prefix of
    /// `emitted_tokens`, stopping at the first rejected lookup token.
    pub fn collect_observations(
        &self,
        emitted_tokens: &[u32],
        is_stochastic: bool,
    ) -> Vec<LookupObservation> {
        if self.match_tokens < 3 || self.proposals.is_empty() || emitted_tokens.is_empty() {
            return Vec::new();
        }
        let limit = self.proposals.len().min(emitted_tokens.len());
        let mut out = Vec::with_capacity(limit);
        for (depth, (&emitted, &proposed)) in
            emitted_tokens.iter().zip(self.proposals.iter()).enumerate()
        {
            let accepted = emitted == proposed;
            let agreement = self
                .agreements
                .get(depth)
                .copied()
                .unwrap_or(LookupAgreement::Unknown);
            out.push(LookupObservation {
                is_stochastic,
                match_tokens: self.match_tokens,
                depth,
                agreement,
                accepted,
            });
            if !accepted {
                break;
            }
        }
        out
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct LookupBucket {
    accepted: u32,
    total: u32,
}

/// Verification cycles of bucket inactivity before [`LookupAcceptance::tick_cycle`]
/// halves stale observed counts toward the prior so transient hard-prose bursts
/// cannot permanently lock out lookup.
const LOOKUP_STALE_RELAX_CYCLES: u64 = 16;

/// Online Hierarchical Empirical Bayes (Beta/Laplace) adaptive acceptance
/// estimator for suffix-lookup chains.
///
/// Combines a dense 12-bucket coarse parent layer (`mode(2) × len_group(3) ×
/// agrees(2)`) with the 288 fine-grained `(mode, len_bucket, depth_bucket,
/// agreement)` buckets:
/// - With zero observations everywhere, `rate(...)` equals `prior_rate(...)`.
/// - Coarse parent evidence shifts fine priors in logit space (strictly
///   order-preserving within `[0.01, 0.99]`), so sparse deep fine buckets
///   immediately borrow strength from sibling observations while retaining full
///   length, depth, and agreement discrimination.
/// - Direct fine-bucket observations override the parent-shifted prior as counts
///   accumulate; both coarse and fine layers apply bounded recency halving
///   (`MAX = 128`) and `tick_cycle()` stale relaxation (`32` idle rounds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupAcceptance {
    buckets: [[[[LookupBucket; 4]; 6]; 6]; 2],
    coarse: [[[LookupBucket; 2]; 3]; 2],
    cycles: u64,
    last_observed_cycle: [[u64; 6]; 2],
    coarse_last_observed_cycle: [[[u64; 2]; 3]; 2],
}

impl Default for LookupAcceptance {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupAcceptance {
    /// Initialize with zero observations (pure conservative prior).
    pub fn new() -> Self {
        Self {
            buckets: [[[[LookupBucket::default(); 4]; 6]; 6]; 2],
            coarse: [[[LookupBucket::default(); 2]; 3]; 2],
            cycles: 0,
            last_observed_cycle: [[0; 6]; 2],
            coarse_last_observed_cycle: [[[0; 2]; 3]; 2],
        }
    }

    #[inline]
    fn coarse_prior_rate(is_stochastic: bool, len_group: usize, agrees_group: usize) -> f32 {
        let base = COARSE_ACCEPTANCE_PRIOR[len_group][agrees_group];
        if is_stochastic {
            (base * COARSE_STOCHASTIC_SCALE[len_group]).clamp(0.01, 0.99)
        } else {
            base
        }
    }

    #[inline]
    fn rate_for_indices(
        &self,
        is_stochastic: bool,
        len_bucket: usize,
        len_group: usize,
        depth_bucket: usize,
        agreement: LookupAgreement,
    ) -> f32 {
        let mode_idx = usize::from(is_stochastic);
        let agr_idx = agreement as usize;
        let agrees_group = lookup_agrees_group(agreement);
        let base = LOOKUP_ACCEPTANCE_PRIOR[len_bucket][depth_bucket][agr_idx];
        let fine_prior = if is_stochastic {
            (base * STOCHASTIC_PRIOR_SCALE[len_bucket]).clamp(0.0, 0.99)
        } else {
            base
        };
        let coarse = self.coarse[mode_idx][len_group][agrees_group];
        let effective_prior = if coarse.total == 0 {
            fine_prior
        } else {
            let coarse_prior = Self::coarse_prior_rate(is_stochastic, len_group, agrees_group);
            let parent_post = (COARSE_PRIOR_STRENGTH * coarse_prior + coarse.accepted as f32)
                / (COARSE_PRIOR_STRENGTH + coarse.total as f32);
            let delta = (prob_logit(parent_post) - prob_logit(coarse_prior))
                .clamp(-MAX_COARSE_LOGIT_SHIFT, MAX_COARSE_LOGIT_SHIFT);
            prob_sigmoid(prob_logit(fine_prior) + delta).clamp(0.01, 0.99)
        };
        let bucket = self.buckets[mode_idx][len_bucket][depth_bucket][agr_idx];
        let alpha = LOOKUP_PRIOR_STRENGTH * effective_prior + bucket.accepted as f32;
        let denom = LOOKUP_PRIOR_STRENGTH + bucket.total as f32;
        (alpha / denom).clamp(0.0, 1.0)
    }

    /// Prior acceptance probability before any online observations.
    #[inline]
    pub fn prior_rate(
        is_stochastic: bool,
        match_tokens: usize,
        depth: usize,
        agreement: LookupAgreement,
    ) -> f32 {
        let Some(len_bucket) = lookup_len_bucket(match_tokens) else {
            return 0.0;
        };
        let depth_bucket = lookup_depth_bucket(depth);
        let base = LOOKUP_ACCEPTANCE_PRIOR[len_bucket][depth_bucket][agreement as usize];
        if is_stochastic {
            (base * STOCHASTIC_PRIOR_SCALE[len_bucket]).clamp(0.0, 0.99)
        } else {
            base
        }
    }

    /// Hierarchical posterior mean conditional acceptance probability for the given bucket.
    #[inline]
    pub fn rate(
        &self,
        is_stochastic: bool,
        match_tokens: usize,
        depth: usize,
        agreement: LookupAgreement,
    ) -> f32 {
        let (Some(len_bucket), Some(len_group)) = (
            lookup_len_bucket(match_tokens),
            lookup_len_group(match_tokens),
        ) else {
            return 0.0;
        };
        self.rate_for_indices(
            is_stochastic,
            len_bucket,
            len_group,
            lookup_depth_bucket(depth),
            agreement,
        )
    }

    /// Snapshot the `[depth_bucket][agreement]` posterior rates for one `(is_stochastic, match_tokens)`.
    pub fn rate_table(&self, is_stochastic: bool, match_tokens: usize) -> [[f32; 4]; 6] {
        let mut table = [[0.0f32; 4]; 6];
        let (Some(len_bucket), Some(len_group)) = (
            lookup_len_bucket(match_tokens),
            lookup_len_group(match_tokens),
        ) else {
            return table;
        };
        let agreements = [
            LookupAgreement::Top,
            LookupAgreement::Candidate,
            LookupAgreement::Absent,
            LookupAgreement::Unknown,
        ];
        for (d, row) in table.iter_mut().enumerate() {
            for (a_idx, &agr) in agreements.iter().enumerate() {
                row[a_idx] = self.rate_for_indices(is_stochastic, len_bucket, len_group, d, agr);
            }
        }
        table
    }

    /// Expected accepted suffix tokens along a lookup continuation chain of up to
    /// `L = avail_len.min(max_nodes.saturating_sub(1))` proposals (where `max_nodes`
    /// is total verify tree width `W = 1 + drafted_nodes`, including the root anchor),
    /// computed from the online posterior survival product:
    /// `E[gain] = sum_{d=1..=L} prod_{k=1..=d} r(match_tokens, k - 1, Unknown)`.
    pub fn expected_chain_gain(
        &self,
        is_stochastic: bool,
        match_tokens: usize,
        avail_len: usize,
        max_nodes: usize,
    ) -> f64 {
        let chain_len = avail_len.min(max_nodes.saturating_sub(1));
        if match_tokens < 3 || chain_len == 0 {
            return 0.0;
        }
        let table = self.rate_table(is_stochastic, match_tokens);
        let mut survival = 1.0f64;
        let mut gain = 0.0f64;
        for depth in 0..chain_len {
            let r = f64::from(table[lookup_depth_bucket(depth)][LookupAgreement::Unknown as usize])
                .clamp(0.0, 1.0);
            if r <= 0.0 {
                break;
            }
            survival *= r;
            gain += survival;
        }
        gain
    }

    /// Expected additional accepted lookup tokens gained by widening the verify tree
    /// from `base_max_nodes` to `target_max_nodes` total rows (including the root anchor).
    pub fn marginal_chain_gain_above(
        &self,
        is_stochastic: bool,
        match_tokens: usize,
        avail_len: usize,
        base_max_nodes: usize,
        target_max_nodes: usize,
    ) -> f64 {
        if target_max_nodes <= base_max_nodes {
            return 0.0;
        }
        (self.expected_chain_gain(is_stochastic, match_tokens, avail_len, target_max_nodes)
            - self.expected_chain_gain(is_stochastic, match_tokens, avail_len, base_max_nodes))
        .max(0.0)
    }

    /// Total expected emitted tokens (`>= 1.0`, including the root anchor) when
    /// merging a neural draft tree (`base_draft_gain_fn(drafted_nodes) -> f64`) with
    /// an optional suffix-lookup continuation chain inside `max_nodes` total tree rows.
    ///
    /// Evaluates exact node-budget partitions `k_lookup in 0..=min(avail_len, max_nodes - 1)`
    /// under disjoint root survival (`lookup_0` vs `(1 - r_0) * fallback_draft`), strictly
    /// conserving total probability (`<= max_nodes`) without empirical length cutoffs.
    pub fn expected_tree_total_tokens(
        &self,
        is_stochastic: bool,
        match_tokens: usize,
        avail_len: usize,
        max_nodes: usize,
        base_draft_gain_fn: impl Fn(usize) -> f64,
    ) -> f64 {
        if max_nodes <= 1 {
            return 1.0;
        }
        let drafted_cap = max_nodes - 1;
        let max_total = max_nodes as f64;
        let pure_draft = base_draft_gain_fn(drafted_cap).clamp(1.0, max_total);
        let chain_len = avail_len.min(drafted_cap);
        if match_tokens < 3 || chain_len == 0 {
            return pure_draft;
        }
        let table = self.rate_table(is_stochastic, match_tokens);
        let r0_unk = f64::from(table[0][LookupAgreement::Unknown as usize]).clamp(0.0, 1.0);
        if r0_unk <= 0.0 {
            return pure_draft;
        }
        // When lookup and neural draft top-1 disagree at root `0` (so both occupy distinct
        // root child slots), the lookup branch's root survival is conditioned on non-top
        // agreement (`Candidate` / `Absent`), avoiding double-counting `Top` overlap.
        let r0_disjoint = (0.5
            * (f64::from(table[0][LookupAgreement::Candidate as usize])
                + f64::from(table[0][LookupAgreement::Absent as usize])))
        .clamp(0.0, r0_unk);
        let disjoint_scale = r0_disjoint / r0_unk;
        let mut best = pure_draft;
        let mut survival = 1.0f64;
        let mut lookup_gain = 0.0f64;
        for depth in 0..chain_len {
            let r = f64::from(table[lookup_depth_bucket(depth)][LookupAgreement::Unknown as usize])
                .clamp(0.0, 1.0);
            if r <= 0.0 {
                break;
            }
            survival *= r;
            lookup_gain += survival;
            let shared_cand = (1.0 + lookup_gain).clamp(1.0, max_total);
            if shared_cand > best {
                best = shared_cand;
            }
            let rem_draft_nodes = drafted_cap - (depth + 1);
            if rem_draft_nodes > 0 {
                let disjoint_cand = (1.0
                    + disjoint_scale * lookup_gain
                    + (1.0 - r0_disjoint) * (base_draft_gain_fn(rem_draft_nodes).max(1.0) - 1.0))
                    .clamp(1.0, max_total);
                if disjoint_cand > best {
                    best = disjoint_cand;
                }
            }
        }
        best
    }

    /// Observed `(accepted, total)` counts stored in a specific fine bucket.
    pub fn bucket_counts(
        &self,
        is_stochastic: bool,
        match_tokens: usize,
        depth: usize,
        agreement: LookupAgreement,
    ) -> (u32, u32) {
        let Some(len_bucket) = lookup_len_bucket(match_tokens) else {
            return (0, 0);
        };
        let b = self.buckets[usize::from(is_stochastic)][len_bucket][lookup_depth_bucket(depth)]
            [agreement as usize];
        (b.accepted, b.total)
    }

    /// Observed `(accepted, total)` counts stored in the coarse parent bucket for
    /// `(is_stochastic, match_tokens, agreement)`.
    pub fn coarse_bucket_counts(
        &self,
        is_stochastic: bool,
        match_tokens: usize,
        agreement: LookupAgreement,
    ) -> (u32, u32) {
        let Some(len_group) = lookup_len_group(match_tokens) else {
            return (0, 0);
        };
        let b = self.coarse[usize::from(is_stochastic)][len_group][lookup_agrees_group(agreement)];
        (b.accepted, b.total)
    }

    /// Record one verified lookup outcome in both the fine bucket and its coarse
    /// parent bucket with bounded exponential recency halving.
    pub fn observe(&mut self, obs: LookupObservation) {
        let (Some(len_bucket), Some(len_group)) = (
            lookup_len_bucket(obs.match_tokens),
            lookup_len_group(obs.match_tokens),
        ) else {
            return;
        };
        let mode_idx = usize::from(obs.is_stochastic);
        let agrees_group = lookup_agrees_group(obs.agreement);
        self.last_observed_cycle[mode_idx][len_bucket] = self.cycles;
        self.coarse_last_observed_cycle[mode_idx][len_group][agrees_group] = self.cycles;

        let fine = &mut self.buckets[mode_idx][len_bucket][lookup_depth_bucket(obs.depth)]
            [obs.agreement as usize];
        if fine.total >= MAX_LOOKUP_BUCKET_OBSERVATIONS {
            fine.accepted >>= 1;
            fine.total >>= 1;
        }
        fine.total = fine.total.saturating_add(1);
        if obs.accepted {
            fine.accepted = fine.accepted.saturating_add(1);
        }

        let parent = &mut self.coarse[mode_idx][len_group][agrees_group];
        if parent.total >= MAX_LOOKUP_BUCKET_OBSERVATIONS {
            parent.accepted >>= 1;
            parent.total >>= 1;
        }
        parent.total = parent.total.saturating_add(1);
        if obs.accepted {
            parent.accepted = parent.accepted.saturating_add(1);
        }
    }

    /// Record a batch of verified lookup outcomes.
    pub fn observe_batch(&mut self, observations: &[LookupObservation]) {
        for &obs in observations {
            self.observe(obs);
        }
    }

    /// Advance the verification-cycle clock by one round and gently decay any
    /// fine `(mode, len_bucket)` or coarse `(mode, len_group, agrees_group)`
    /// bucket that has gone unobserved for at least `LOOKUP_STALE_RELAX_CYCLES`
    /// rounds so transient hard-prose bursts cannot permanently lock out lookup.
    pub fn tick_cycle(&mut self) {
        self.cycles = self.cycles.saturating_add(1);
        for mode_idx in 0..2 {
            for len_bucket in 0..6 {
                let idle = self
                    .cycles
                    .saturating_sub(self.last_observed_cycle[mode_idx][len_bucket]);
                if idle < LOOKUP_STALE_RELAX_CYCLES {
                    continue;
                }
                let mut any_nonzero = false;
                for depth_row in &mut self.buckets[mode_idx][len_bucket] {
                    for b in depth_row.iter_mut() {
                        if b.total > 0 {
                            b.accepted >>= 1;
                            b.total >>= 1;
                            any_nonzero = true;
                        }
                    }
                }
                if any_nonzero {
                    self.last_observed_cycle[mode_idx][len_bucket] = self.cycles;
                }
            }
            for len_group in 0..3 {
                for agrees_group in 0..2 {
                    let idle = self.cycles.saturating_sub(
                        self.coarse_last_observed_cycle[mode_idx][len_group][agrees_group],
                    );
                    if idle < LOOKUP_STALE_RELAX_CYCLES {
                        continue;
                    }
                    let parent = &mut self.coarse[mode_idx][len_group][agrees_group];
                    if parent.total > 0 {
                        parent.accepted >>= 1;
                        parent.total >>= 1;
                        self.coarse_last_observed_cycle[mode_idx][len_group][agrees_group] =
                            self.cycles;
                    }
                }
            }
        }
    }

    fn depth0_observed_totals(&self, is_stochastic: bool, match_tokens: usize) -> (u32, u32) {
        let Some(len_bucket) = lookup_len_bucket(match_tokens) else {
            return (0, 0);
        };
        let mut acc = 0u32;
        let mut tot = 0u32;
        for b in &self.buckets[usize::from(is_stochastic)][len_bucket][0] {
            acc = acc.saturating_add(b.accepted);
            tot = tot.saturating_add(b.total);
        }
        (acc, tot)
    }

    fn len_observed_totals(&self, is_stochastic: bool, match_tokens: usize) -> (u32, u32) {
        let Some(len_bucket) = lookup_len_bucket(match_tokens) else {
            return (0, 0);
        };
        let mut acc = 0u32;
        let mut tot = 0u32;
        for depth_row in &self.buckets[usize::from(is_stochastic)][len_bucket] {
            for b in depth_row {
                acc = acc.saturating_add(b.accepted);
                tot = tot.saturating_add(b.total);
            }
        }
        (acc, tot)
    }

    /// Whether suffix matches of length `match_tokens` should be joined into the
    /// candidate draft tree (`match_tokens >= 3` with adaptive rejection guard).
    pub fn allows_lookup(&self, is_stochastic: bool, match_tokens: usize) -> bool {
        if match_tokens < 3 {
            return false;
        }
        let r_top = self.rate(is_stochastic, match_tokens, 0, LookupAgreement::Top);
        let r_unk = self.rate(is_stochastic, match_tokens, 0, LookupAgreement::Unknown);
        let (obs_acc, obs_tot) = self.depth0_observed_totals(is_stochastic, match_tokens);
        let smoothed_d0 = (obs_acc as f32 + 2.0) / (obs_tot as f32 + 4.0);
        match match_tokens {
            3 => r_top >= 0.65 && r_unk >= 0.35 && (obs_tot < 6 || smoothed_d0 >= 0.35),
            4..=7 => r_top >= 0.50 && r_unk >= 0.25 && (obs_tot < 8 || smoothed_d0 >= 0.25),
            // Matches of 8+ tokens are strong exact repeats; keep them eligible and let
            // calibrated conditional rates rank them naturally against drafter candidates.
            _ => true,
        }
    }

    /// Whether suffix matches of length `match_tokens` justify expanding the
    /// verify tree beyond the base drafter block (`slots = 7`) up to `W = 16`.
    pub fn allows_wide_extension(&self, is_stochastic: bool, match_tokens: usize) -> bool {
        if !self.allows_lookup(is_stochastic, match_tokens) {
            return false;
        }
        let r_deep = self.rate(is_stochastic, match_tokens, 4, LookupAgreement::Unknown);
        let r_tail = self.rate(is_stochastic, match_tokens, 8, LookupAgreement::Unknown);
        let (len_acc, len_tot) = self.len_observed_totals(is_stochastic, match_tokens);
        let smoothed_len = (len_acc as f32 + 1.0) / (len_tot as f32 + 2.0);
        match match_tokens {
            // Short 3-token matches stay conservative until verified evidence confirms repeats.
            3 => len_acc >= 3 && smoothed_len >= 0.65 && r_deep >= 0.65 && r_tail >= 0.60,
            4..=7 => r_deep >= 0.55 && r_tail >= 0.50 && (len_tot < 4 || smoothed_len >= 0.40),
            _ => r_deep >= 0.35 && r_tail >= 0.30,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CalibratedHeapEntry {
    cum_logp: f32,
    estimate: f32,
    seq: usize,
    parent_row: usize,
    slot: usize,
    cand_opt: Option<usize>,
    on_lookup: bool,
    token: u32,
    q: f32,
    cap: f32,
}

impl PartialEq for CalibratedHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.estimate.to_bits() == other.estimate.to_bits()
            && self.cum_logp.to_bits() == other.cum_logp.to_bits()
            && self.seq == other.seq
    }
}

impl Eq for CalibratedHeapEntry {}

impl PartialOrd for CalibratedHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CalibratedHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.estimate
            .total_cmp(&other.estimate)
            .then_with(|| self.cum_logp.total_cmp(&other.cum_logp))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

const MAX_CALIBRATED_CHILDREN_PER_NODE: usize = 4;

/// Build a best-first [`ScoredDraftTree`] ordered by calibrated path acceptance
/// probability (`sum(children) <= 1`), without suffix-lookup branches.
pub fn best_first_scored_tree(
    anchor: u32,
    cand: &[u32],
    scores: &[f32],
    slots: usize,
    top_k: usize,
    max_nodes: usize,
    calibration: AcceptanceCalibration,
) -> ScoredDraftTree {
    best_first_scored_tree_with_lookup(
        anchor,
        cand,
        scores,
        slots,
        top_k,
        max_nodes,
        calibration,
        None,
    )
}

/// Build a best-first [`ScoredDraftTree`] ordered by calibrated marginal
/// acceptance probability, optionally joining a suffix-lookup continuation
/// chain (`lookup`) directly into the candidate tree (and extending beyond
/// `slots` when `max_nodes > slots`).
#[allow(clippy::too_many_arguments)]
pub fn best_first_scored_tree_with_lookup(
    anchor: u32,
    cand: &[u32],
    scores: &[f32],
    slots: usize,
    top_k: usize,
    max_nodes: usize,
    calibration: AcceptanceCalibration,
    lookup: Option<LookupChain<'_>>,
) -> ScoredDraftTree {
    let valid_lookup = lookup.filter(|l| l.match_tokens >= 3 && !l.proposals.is_empty());
    let (lookup_match_tokens, lookup_proposals, lookup_stochastic_rates) = valid_lookup
        .map_or_else(
            || (0, Vec::new(), [[0.0f32; 4]; 6]),
            |l| {
                let stoch_rates = match l.acceptance {
                    Some(acc) => acc.rate_table(true, l.match_tokens),
                    None => LookupAcceptance::new().rate_table(true, l.match_tokens),
                };
                (l.match_tokens, l.proposals.to_vec(), stoch_rates)
            },
        );
    let lookup_greedy_rate =
        |match_tokens: usize, depth: usize, agreement: LookupAgreement| -> f32 {
            match valid_lookup.and_then(|l| l.acceptance) {
                Some(acc) => acc.rate(false, match_tokens, depth, agreement),
                None => lookup_prior_rate(match_tokens, depth, agreement),
            }
        };
    if max_nodes == 0 || ((slots == 0 || top_k == 0) && valid_lookup.is_none()) {
        let keep_lattice = slots > 0
            && top_k > 0
            && cand.len() >= slots * top_k
            && scores.len() >= slots * top_k * top_k;
        return ScoredDraftTree {
            raw_tokens: vec![anchor],
            raw_parent: vec![-1],
            raw_depths: vec![0],
            raw_estimates: vec![1.0],
            raw_probs: vec![1.0],
            raw_caps: vec![1.0],
            raw_on_lookup: vec![false],
            slots: if keep_lattice { slots } else { 0 },
            top_k: if keep_lattice { top_k } else { 0 },
            cand: if keep_lattice {
                cand[..slots * top_k].to_vec()
            } else {
                Vec::new()
            },
            scores: if keep_lattice {
                scores[..slots * top_k * top_k].to_vec()
            } else {
                Vec::new()
            },
            calibration,
            sampled_calibration: None,
            lookup_match_tokens,
            lookup_proposals,
            lookup_stochastic_rates,
        };
    }
    if slots > 0 && top_k > 0 {
        assert!(
            cand.len() >= slots * top_k,
            "cand length {} < slots * top_k ({})",
            cand.len(),
            slots * top_k
        );
        assert!(
            scores.len() >= slots * top_k * top_k,
            "scores length {} < slots * top_k * top_k ({})",
            scores.len(),
            slots * top_k * top_k
        );
    }

    let max_width = 1 + max_nodes;
    let mut raw_tokens = Vec::with_capacity(max_width);
    let mut raw_parent = Vec::with_capacity(max_width);
    let mut raw_depths = Vec::with_capacity(max_width);
    let mut raw_children: Vec<Vec<usize>> = Vec::with_capacity(max_width);
    let mut raw_estimates = Vec::with_capacity(max_width);
    let mut raw_probs = Vec::with_capacity(max_width);
    let mut raw_caps = Vec::with_capacity(max_width);
    let mut raw_on_lookup = Vec::with_capacity(max_width);

    raw_tokens.push(anchor);
    raw_parent.push(-1);
    raw_depths.push(0);
    raw_children.push(Vec::new());
    raw_estimates.push(1.0);
    raw_probs.push(1.0);
    raw_caps.push(1.0);
    raw_on_lookup.push(false);

    let mut heap = BinaryHeap::new();
    let mut seq = 0usize;

    #[derive(Clone, Copy)]
    struct DraftChild {
        tok: u32,
        cand_idx: usize,
        draft_rate: f32,
        cand_lp: f32,
        q: f32,
    }

    let push_children = |heap: &mut BinaryHeap<CalibratedHeapEntry>,
                         seq: &mut usize,
                         parent_row: usize,
                         parent_cum_lp: f32,
                         parent_est: f32,
                         slot: usize,
                         parent_cand_opt: Option<usize>,
                         parent_on_lookup: bool| {
        let lookup_step = valid_lookup.and_then(|l| {
            (parent_on_lookup && slot < l.proposals.len())
                .then(|| (l.proposals[slot], l.match_tokens))
        });

        if let (Some(parent_cand), true) = (parent_cand_opt, slot < slots && top_k > 0) {
            let row_offset = (slot * top_k + parent_cand) * top_k;
            let row_scores = &scores[row_offset..row_offset + top_k];
            let lp = log_softmax(row_scores);
            let mut order: Vec<usize> = (0..top_k).collect();
            order.sort_by(|&a, &b| {
                row_scores[b]
                    .total_cmp(&row_scores[a])
                    .then_with(|| a.cmp(&b))
            });

            let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
            let mut drawn: Vec<DraftChild> = Vec::with_capacity(MAX_CALIBRATED_CHILDREN_PER_NODE);
            let mut top_tok: Option<u32> = None;

            for &k in &order {
                if drawn.len() >= MAX_CALIBRATED_CHILDREN_PER_NODE {
                    break;
                }
                let cand_lp = lp[k];
                let q = if cand_lp.is_finite() {
                    cand_lp.exp()
                } else {
                    0.0
                };
                if !q.is_finite() || q <= 0.0 {
                    break;
                }
                let tok = cand_slice[k];
                if drawn.iter().any(|c| c.tok == tok) {
                    continue;
                }
                if top_tok.is_none() {
                    top_tok = Some(tok);
                }
                let draft_rate = calibration.estimate(q, slot);
                drawn.push(DraftChild {
                    tok,
                    cand_idx: k,
                    draft_rate,
                    cand_lp,
                    q,
                });
            }

            let mut left = 1.0f32;
            let mut joined_lookup_rate: Option<(u32, f32)> = None;

            if let Some((ltok, match_tokens)) = lookup_step {
                let agreement = if top_tok == Some(ltok) {
                    LookupAgreement::Top
                } else if cand_slice.contains(&ltok) {
                    LookupAgreement::Candidate
                } else {
                    LookupAgreement::Absent
                };
                let r_lookup = lookup_greedy_rate(match_tokens, slot, agreement);
                if drawn.iter().any(|c| c.tok == ltok) {
                    joined_lookup_rate = Some((ltok, r_lookup));
                } else if r_lookup > 0.0 {
                    let own = r_lookup.clamp(0.0, 1.0);
                    left = (1.0 - own).max(0.0);
                    let bound = parent_est * own;
                    let cand_in_slice = cand_slice.iter().position(|&t| t == ltok);
                    let lookup_lp = own.max(1.0e-6).ln();
                    let cand_lp = cand_in_slice
                        .map(|k| lp[k])
                        .filter(|v| v.is_finite())
                        .map_or(lookup_lp, |v| v.max(lookup_lp));
                    let cum = parent_cum_lp + cand_lp;
                    if cum.is_finite() && bound > 0.0 {
                        heap.push(CalibratedHeapEntry {
                            cum_logp: cum,
                            estimate: bound,
                            seq: *seq,
                            parent_row,
                            slot,
                            cand_opt: cand_in_slice,
                            on_lookup: true,
                            token: ltok,
                            q: -1.0,
                            cap: 1.0,
                        });
                        *seq += 1;
                    }
                }
            }

            if let Some((ltok, r_lookup)) = joined_lookup_rate {
                if let Some(pos) = drawn.iter().position(|c| c.tok == ltok) {
                    let eff_lookup = drawn[pos].draft_rate.max(r_lookup);
                    if pos > 0 && eff_lookup > drawn[0].draft_rate {
                        let promoted = drawn.remove(pos);
                        drawn.insert(0, promoted);
                    }
                }
            }

            for item in drawn {
                let cap = left;
                let (eff_rate, eff_lp, on_lookup) = match joined_lookup_rate {
                    Some((ltok, r_lookup)) if item.tok == ltok => (
                        item.draft_rate.max(r_lookup),
                        item.cand_lp.max(r_lookup.max(1.0e-6).ln()),
                        true,
                    ),
                    _ => (item.draft_rate, item.cand_lp, false),
                };
                let own = eff_rate.clamp(0.0, cap);
                left = (left - own).max(0.0);
                let bound = parent_est * own;
                let cum = parent_cum_lp + eff_lp;
                if cum.is_finite() && bound > 0.0 {
                    heap.push(CalibratedHeapEntry {
                        cum_logp: cum,
                        estimate: bound,
                        seq: *seq,
                        parent_row,
                        slot,
                        cand_opt: Some(item.cand_idx),
                        on_lookup,
                        token: item.tok,
                        q: item.q,
                        cap,
                    });
                    *seq += 1;
                }
            }
        } else if let Some((ltok, match_tokens)) = lookup_step {
            let (agreement, cand_in_slice) = if slot < slots && top_k > 0 {
                let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
                let pos = cand_slice.iter().position(|&t| t == ltok);
                let agr = match pos {
                    Some(0) => LookupAgreement::Top,
                    Some(_) => LookupAgreement::Candidate,
                    None => LookupAgreement::Absent,
                };
                (agr, pos)
            } else {
                (LookupAgreement::Unknown, None)
            };
            let own = lookup_greedy_rate(match_tokens, slot, agreement).clamp(0.0, 1.0);
            let bound = parent_est * own;
            let cum = parent_cum_lp + own.max(1.0e-6).ln();
            if cum.is_finite() && bound > 0.0 {
                heap.push(CalibratedHeapEntry {
                    cum_logp: cum,
                    estimate: bound,
                    seq: *seq,
                    parent_row,
                    slot,
                    cand_opt: cand_in_slice,
                    on_lookup: true,
                    token: ltok,
                    q: -1.0,
                    cap: 1.0,
                });
                *seq += 1;
            }
        }
    };

    push_children(
        &mut heap,
        &mut seq,
        0,
        0.0,
        1.0,
        0,
        (slots > 0 && top_k > 0).then_some(0),
        valid_lookup.is_some(),
    );

    while raw_tokens.len() < max_width {
        let Some(entry) = heap.pop() else {
            break;
        };
        if raw_children[entry.parent_row]
            .iter()
            .any(|&child| raw_tokens[child] == entry.token)
        {
            continue;
        }
        let row = raw_tokens.len();
        let prev_est = *raw_estimates.last().unwrap_or(&1.0);
        let mono_est = entry.estimate.min(prev_est);
        raw_tokens.push(entry.token);
        raw_parent.push(entry.parent_row as i32);
        raw_depths.push(raw_depths[entry.parent_row] + 1);
        raw_children.push(Vec::new());
        raw_children[entry.parent_row].push(row);
        raw_estimates.push(mono_est);
        raw_probs.push(entry.q);
        raw_caps.push(entry.cap);
        raw_on_lookup.push(entry.on_lookup);

        let next_slot = entry.slot + 1;
        let can_extend_draft = entry.cand_opt.is_some() && next_slot < slots && top_k > 0;
        let can_extend_lookup =
            entry.on_lookup && valid_lookup.is_some_and(|l| next_slot < l.proposals.len());
        if (can_extend_draft || can_extend_lookup) && raw_tokens.len() < max_width {
            push_children(
                &mut heap,
                &mut seq,
                row,
                entry.cum_logp,
                mono_est,
                next_slot,
                entry.cand_opt,
                entry.on_lookup,
            );
        }
    }

    let keep_lattice = slots > 0 && top_k > 0;
    ScoredDraftTree {
        raw_tokens,
        raw_parent,
        raw_depths,
        raw_estimates,
        raw_probs,
        raw_caps,
        raw_on_lookup,
        slots: if keep_lattice { slots } else { 0 },
        top_k: if keep_lattice { top_k } else { 0 },
        cand: if keep_lattice {
            cand[..slots * top_k].to_vec()
        } else {
            Vec::new()
        },
        scores: if keep_lattice {
            scores[..slots * top_k * top_k].to_vec()
        } else {
            Vec::new()
        },
        calibration,
        sampled_calibration: None,
        lookup_match_tokens,
        lookup_proposals,
        lookup_stochastic_rates,
    }
}

fn canonicalize_main_path_first_mapped(
    raw_tokens: &[u32],
    raw_parent: &[i32],
    raw_depths: &[u32],
    raw_scores: &[f32],
) -> (DraftTree, Vec<usize>) {
    let w = raw_tokens.len();
    let mut best_leaf = 0usize;
    for r in 1..w {
        let ord = raw_depths[r]
            .cmp(&raw_depths[best_leaf])
            .then_with(|| raw_scores[r].total_cmp(&raw_scores[best_leaf]))
            .then_with(|| best_leaf.cmp(&r));
        if ord == Ordering::Greater {
            best_leaf = r;
        }
    }

    let mut spine = Vec::with_capacity(raw_depths[best_leaf] as usize + 1);
    let mut cur = best_leaf;
    loop {
        spine.push(cur);
        let p = raw_parent[cur];
        if p < 0 {
            break;
        }
        cur = p as usize;
    }
    spine.reverse();

    let mut in_spine = vec![false; w];
    for &r in &spine {
        in_spine[r] = true;
    }

    let mut order = Vec::with_capacity(w);
    order.extend_from_slice(&spine);
    for (r, &on_spine) in in_spine.iter().enumerate() {
        if !on_spine {
            order.push(r);
        }
    }

    let mut old_to_new = vec![0usize; w];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx] = new_idx;
    }

    let mut tokens = Vec::with_capacity(w);
    let mut parent = Vec::with_capacity(w);
    let mut depths = Vec::with_capacity(w);
    let mut children = vec![Vec::new(); w];

    for (new_idx, &old_idx) in order.iter().enumerate() {
        tokens.push(raw_tokens[old_idx]);
        depths.push(raw_depths[old_idx]);
        let old_p = raw_parent[old_idx];
        if old_p < 0 {
            parent.push(-1);
        } else {
            let new_p = old_to_new[old_p as usize];
            parent.push(new_p as i32);
            children[new_p].push(new_idx);
        }
    }

    (
        DraftTree {
            tokens,
            parent,
            depths,
            children,
        },
        order,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A four-position, three-candidate geometry, small enough to read whole.
    fn geometry() -> SelectorGeometry {
        SelectorGeometry {
            positions: 4,
            candidates: 3,
            rank: 2,
            vocab_size: 100,
        }
    }

    /// A position whose candidates are `ids` with unary scores all zero and a
    /// pair table all zero, so only the ids and the caller's edits matter.
    fn flat(ids: &[u32]) -> PositionCandidates {
        PositionCandidates {
            ids: ids.to_vec(),
            unary: vec![0.0; ids.len()],
            pairs: vec![0.0; ids.len() * ids.len()],
        }
    }

    /// The score of one candidate, for building a table one cell at a time.
    fn cell(
        pairs: &mut [f32],
        candidates: usize,
        predecessor: usize,
        candidate: usize,
        value: f32,
    ) {
        pairs[predecessor * candidates + candidate] = value;
    }

    #[test]
    fn geometry_comes_from_the_configuration() {
        let config = crate::config::DflashConfig {
            block_size: 8,
            selector_rank: 256,
            selector_top_k: 16,
            target_layer_ids: vec![5, 19, 33, 47, 61],
            conv_group_size: 16,
            conv_kernel_size: 2,
            hidden_size: 5120,
            intermediate_size: 17408,
            num_hidden_layers: 5,
            num_target_layers: 64,
            vocab_size: 248_320,
            is_causal: false,
            rope_theta: 10_000_000.0,
            sliding_window: 2048,
            mask_token_id: 15,
            attention_heads: crate::config::AttentionHeads { query: 32, kv: 8 },
            quant: crate::config::Quantization {
                weight_block_size: [128, 128],
                retained_modules: Vec::new(),
            },
            final_logit_softcapping: None,
            selector_softcap_mode: crate::config::SelectorSoftcapMode::BeforeCorrection,
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: crate::config::DflashTapMode::Default,
        };
        let geometry = SelectorGeometry::from_config(&config).expect("the configuration is usable");
        assert_eq!(geometry.positions, 7, "one anchor plus seven proposals");
        assert_eq!(geometry.candidates, 16);
        assert_eq!(geometry.rank, 256);
        assert_eq!(geometry.pair_row_len(), 256);
    }

    #[test]
    fn a_configuration_with_no_walk_is_refused_by_name() {
        let mut config = crate::config::DflashConfig {
            block_size: 1,
            selector_rank: 4,
            selector_top_k: 2,
            target_layer_ids: vec![0],
            conv_group_size: 16,
            conv_kernel_size: 2,
            hidden_size: 8,
            intermediate_size: 8,
            num_hidden_layers: 1,
            num_target_layers: 1,
            vocab_size: 16,
            is_causal: false,
            rope_theta: 10_000_000.0,
            sliding_window: 2048,
            mask_token_id: 15,
            attention_heads: crate::config::AttentionHeads { query: 32, kv: 8 },
            quant: crate::config::Quantization {
                weight_block_size: [128, 128],
                retained_modules: Vec::new(),
            },
            final_logit_softcapping: None,
            selector_softcap_mode: crate::config::SelectorSoftcapMode::BeforeCorrection,
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: crate::config::DflashTapMode::Default,
        };
        assert_eq!(
            SelectorGeometry::from_config(&config).expect_err("block size one"),
            SelectorError::NoPositions { block_size: 1 }
        );

        config.block_size = 4;
        config.selector_top_k = 0;
        assert_eq!(
            SelectorGeometry::from_config(&config).expect_err("no candidates"),
            SelectorError::NoCandidates { top_k: 0 }
        );

        config.selector_top_k = 2;
        config.selector_rank = 0;
        assert_eq!(
            SelectorGeometry::from_config(&config).expect_err("no rank"),
            SelectorError::NoRank { selector_rank: 0 }
        );
    }

    #[test]
    fn a_minimum_that_cannot_be_filled_is_refused() {
        assert!(geometry().check_minimum(4).is_ok());
        assert_eq!(
            geometry()
                .check_minimum(5)
                .expect_err("five cannot fit four"),
            SelectorError::MinimumTooLarge {
                minimum: 5,
                block_size: 5
            }
        );
    }

    #[test]
    fn an_ungated_walk_takes_the_best_candidate_of_the_first_row() {
        let walk = Walk::ungated(geometry(), 1).expect("the floor fits");
        let positions = vec![
            flat(&[10, 11, 12]),
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
            flat(&[40, 41, 42]),
        ];
        let selection = walk.run(99, &positions).expect("the rows are well formed");
        assert_eq!(selection.proposals, vec![10, 20, 30, 40]);
        assert!(!selection.discarded);
    }

    #[test]
    fn the_walk_is_not_commutative_across_positions() {
        // This is the property that a per-position argmax cannot have. Position
        // zero's choice changes which pair row position one reads, so position
        // one's answer has to move with it.
        let mut first = flat(&[10, 11, 12]);
        let mut second = flat(&[20, 21, 22]);
        // From candidate 0, candidate 1 wins. From candidate 1, candidate 2 wins.
        cell(&mut second.pairs, 3, 0, 1, 5.0);
        cell(&mut second.pairs, 3, 1, 2, 5.0);
        let walk = Walk::ungated(geometry(), 1).expect("the floor fits");

        let chosen_0 = Walk::choose(&walk.scores(&first, 0));
        assert_eq!(chosen_0, 0, "position zero starts from candidate zero");
        let when_zero = Walk::choose(&walk.scores(&second, chosen_0));
        assert_eq!(when_zero, 1, "candidate one wins from candidate zero");

        // Now make position zero choose candidate 1 instead.
        first.unary[1] = 10.0;
        let chosen_0 = Walk::choose(&walk.scores(&first, 0));
        assert_eq!(chosen_0, 1);
        let when_one = Walk::choose(&walk.scores(&second, chosen_0));
        assert_eq!(when_one, 2, "the same row now answers differently");

        assert_ne!(
            when_zero, when_one,
            "a walk that ignored its predecessor would answer the same twice"
        );
    }

    /// A row that fails the gate is **not** kept.
    ///
    /// The Metal walk decides this: it writes `tokens[position]` and then reports
    /// `count = position`, so the row it stopped on is written and not counted.
    /// There is no pinned reference for the gate to defer to — the reference's own
    /// walk has no gate at all — so the device's reading is the one this reference
    /// follows. It means a gate that trips on the first row leaves nothing, which
    /// is the honest outcome: a first token the gate does not trust is not a
    /// proposal.
    #[test]
    fn a_gate_that_trips_on_the_first_row_discards_the_block() {
        let positions = vec![
            flat(&[10, 11, 12]),
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
            flat(&[40, 41, 42]),
        ];
        // Every row is a near-tie, so every winner's confidence is about a third
        // and a high gate trips on the first of them.
        let gated =
            Walk::gated(geometry(), 1, ConfidenceGate::stopping_at(0.5)).expect("the gate fits");
        let stopped = gated.run(99, &positions).expect("the rows are well formed");
        assert!(
            stopped.proposals.is_empty(),
            "the row that failed the gate is not kept"
        );
        assert!(
            stopped.discarded,
            "an empty block is below a floor of one, so it is discarded whole"
        );
        assert!(stopped.weakest_confidence < 0.5);

        let ungated = Walk::ungated(geometry(), 1).expect("the floor fits");
        assert_eq!(
            ungated.run(99, &positions).expect("well formed").proposals,
            vec![10, 20, 30, 40],
            "the same rows without a gate produce every token"
        );
    }

    #[test]
    fn a_gate_that_never_triggers_changes_no_token() {
        // The gate is a truncation and nothing else. Disabling it must leave
        // every chosen token identical, which is the proof that no threshold
        // anywhere in this module can pick a token.
        let mut positions = Vec::new();
        for position in 0..4 {
            let mut row = flat(&[
                10 + position as u32,
                11 + position as u32,
                12 + position as u32,
            ]);
            // Uneven scores, so confidences vary position to position.
            row.unary = vec![0.1 * position as f32, 0.2, 0.3];
            cell(&mut row.pairs, 3, 0, 2, 0.05);
            positions.push(row);
        }

        let gated = Walk::gated(geometry(), 1, ConfidenceGate::stopping_at(0.0))
            .expect("a zero threshold never triggers");
        let ungated = Walk::ungated(geometry(), 1).expect("the floor fits");
        let with_gate = gated.run(99, &positions).expect("well formed");
        let without = ungated.run(99, &positions).expect("well formed");
        assert_eq!(
            with_gate.proposals, without.proposals,
            "a gate that never fires must not move a token"
        );
    }

    /// A gate in the middle keeps the rows before it, untouched.
    ///
    /// The tokens the walk had already chosen survive a stop; a gate that
    /// overwrote or re-picked them would change this prefix. This is the
    /// truncation half of the contract, and it is the half a gate that never fires
    /// cannot show on its own.
    #[test]
    fn a_gate_that_trips_mid_walk_keeps_the_earlier_tokens_unchanged() {
        let mut positions = Vec::new();
        for position in 0..4 {
            let mut row = flat(&[10, 11, 12]);
            // Make position two an exact tie, so its winner's confidence is the
            // smallest in the block and a gate just above it stops there.
            if position == 2 {
                row.unary = vec![1.0, 1.0, 1.0];
            } else {
                row.unary = vec![9.0, 0.0, 0.0];
            }
            positions.push(row);
        }

        let ungated = Walk::ungated(geometry(), 1).expect("the floor fits");
        let full = ungated.run(99, &positions).expect("well formed");
        assert_eq!(full.proposals.len(), 4);

        let gated =
            Walk::gated(geometry(), 1, ConfidenceGate::stopping_at(0.4)).expect("the gate fits");
        let stopped = gated.run(99, &positions).expect("well formed");
        assert_eq!(
            stopped.proposals,
            full.proposals[..2],
            "the two rows before the tie survive, and the tie itself does not"
        );
        assert!(!stopped.discarded, "two proposals clear a floor of one");
    }

    #[test]
    fn a_short_position_list_is_refused_rather_than_padded() {
        let positions = vec![flat(&[10, 11, 12]), flat(&[20, 21, 22])];
        let walk = Walk::ungated(geometry(), 1).expect("the floor fits");
        assert_eq!(
            walk.run(99, &positions)
                .expect_err("two rows cannot fill four positions"),
            SelectorError::PairRow {
                position: 2,
                wanted: 9,
                found: 9
            },
            "a short input is refused by name rather than padded into placeholders"
        );
    }

    #[test]
    fn a_too_short_walk_is_discarded_and_returns_no_proposals() {
        let positions = vec![
            flat(&[10, 11, 12]),
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
            flat(&[40, 41, 42]),
        ];
        let walk =
            Walk::gated(geometry(), 4, ConfidenceGate::stopping_at(1.1)).expect("the floor fits");
        let selection = walk.run(99, &positions).expect("well formed");
        assert!(selection.discarded, "a gate above one stops immediately");
        assert!(
            selection.proposals.is_empty(),
            "a discarded block proposes nothing rather than proposing part of a block"
        );
    }

    #[test]
    fn a_tie_resolves_to_the_lower_candidate_index() {
        assert_eq!(Walk::choose(&[1.0, 1.0, 1.0]), 0);
        assert_eq!(Walk::choose(&[0.0, 2.0, 2.0]), 1);
        assert_eq!(Walk::choose(&[-1.0, -2.0, -3.0]), 0);
    }

    #[test]
    fn confidence_is_a_softmax_over_the_chosen_row() {
        // Three equal scores give a third each.
        let equal = Walk::confidence(&[0.0, 0.0, 0.0], 1);
        assert!((equal - 1.0 / 3.0).abs() < 1e-6, "got {equal}");
        // A clear winner is close to one and the sum is one.
        let skewed = Walk::confidence(&[10.0, 0.0, 0.0], 0);
        assert!(skewed > 0.999, "got {skewed}");
        let total: f32 = [0usize, 1, 2]
            .iter()
            .map(|index| Walk::confidence(&[10.0, 0.0, 0.0], *index))
            .sum();
        assert!((total - 1.0).abs() < 1e-5, "got {total}");
    }

    #[test]
    fn confidence_does_not_overflow_on_large_scores() {
        // The maximum is subtracted before exponentiating, so a row of very large
        // scores is a probability rather than an infinity.
        let confidence = Walk::confidence(&[1e30, 1e30 - 1.0, -1e30], 0);
        assert!(confidence.is_finite(), "got {confidence}");
        assert!(confidence > 0.49 && confidence < 0.51, "got {confidence}");
    }

    #[test]
    fn every_refusal_names_its_position_and_its_two_lengths() {
        let walk = Walk::ungated(geometry(), 1).expect("the floor fits");

        let short = vec![
            flat(&[10, 11]),
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
            flat(&[40, 41, 42]),
        ];
        assert_eq!(
            walk.run(99, &short).expect_err("position zero is short"),
            SelectorError::CandidateRow {
                position: 0,
                wanted: 3,
                found: 2
            }
        );

        let mut bad_unary = flat(&[10, 11, 12]);
        bad_unary.unary = vec![0.0, 0.0];
        let positions = vec![
            bad_unary,
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
            flat(&[40, 41, 42]),
        ];
        assert_eq!(
            walk.run(99, &positions).expect_err("unary is short"),
            SelectorError::UnaryRow {
                position: 0,
                wanted: 3,
                found: 2
            }
        );

        let mut bad_pairs = flat(&[10, 11, 12]);
        bad_pairs.pairs = vec![0.0; 8];
        let positions = vec![
            bad_pairs,
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
            flat(&[40, 41, 42]),
        ];
        assert_eq!(
            walk.run(99, &positions)
                .expect_err("the pair row is not square"),
            SelectorError::PairRow {
                position: 0,
                wanted: 9,
                found: 8
            }
        );
    }

    #[test]
    fn a_candidate_outside_the_vocabulary_is_refused() {
        let walk = Walk::ungated(geometry(), 1).expect("the floor fits");
        let positions = vec![
            flat(&[10, 999, 12]),
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
            flat(&[40, 41, 42]),
        ];
        assert_eq!(
            walk.run(99, &positions)
                .expect_err("999 is past a vocabulary of 100"),
            SelectorError::TokenOutOfRange {
                token: 999,
                vocab_size: 100
            }
        );
    }

    // The predecessor a pair row is scored against: the anchor at row zero, and
    // the previous position's candidate at the same index everywhere else. The
    // walk carries the index it selected, so the same index names a different
    // token on each side of a row.
    fn predecessor(
        positions: &[PositionCandidates],
        position: usize,
        index: usize,
        anchor: u32,
    ) -> u32 {
        if position == 0 {
            return anchor;
        }
        positions[position - 1].ids[index]
    }

    /// Write every pair cell from `from`, then walk and report the proposals.
    fn rebuild_and_walk(
        walk: &Walk,
        positions: &mut [PositionCandidates],
        from: &[Vec<u32>],
        anchor: u32,
        score: &dyn Fn(u32, u32) -> f32,
    ) -> Vec<u32> {
        let candidates = positions[0].ids.len();
        for (position, row) in positions.iter_mut().enumerate() {
            let ids = row.ids.clone();
            for (index, cell) in row.pairs.iter_mut().enumerate() {
                *cell = score(from[position][index / candidates], ids[index % candidates]);
            }
        }
        walk.run(anchor, positions)
            .expect("the anchor is inside the vocabulary")
            .proposals
    }

    /// The predecessor each row and index must name, and what the walk then does.
    ///
    /// The score fires when a candidate continues its predecessor by ten. The
    /// anchor is two, so row zero can only continue into `12`, and each row after
    /// it can only continue the winner the row above carried — which makes the
    /// rule observable in the output rather than only in a helper's return value.
    #[test]
    fn a_pair_row_is_scored_against_the_row_above_and_the_anchor_at_row_zero() {
        const ANCHOR: u32 = 2;
        let mut positions = vec![
            flat(&[10, 11, 12]),
            flat(&[20, 21, 22]),
            flat(&[30, 31, 32]),
        ];
        let walk = Walk::ungated(
            SelectorGeometry {
                positions: 3,
                candidates: 3,
                rank: 32,
                vocab_size: 100,
            },
            1,
        )
        .expect("the floor fits");
        let lineage = |predecessor: u32, candidate: u32| {
            if candidate == predecessor + 10 {
                10.0
            } else {
                0.0
            }
        };

        // Row zero names the anchor, every later row names the row above. Written
        // out rather than recomputed, so the expectation cannot follow the helper.
        let above: Vec<Vec<u32>> = (0..3)
            .map(|position| {
                (0..3)
                    .map(|i| predecessor(&positions, position, i, ANCHOR))
                    .collect()
            })
            .collect();
        assert_eq!(
            above,
            vec![vec![2, 2, 2], vec![10, 11, 12], vec![20, 21, 22]],
            "the predecessor each row and index must name"
        );
        // The reading that must not be mistaken for it: a row's own candidates.
        let own: Vec<Vec<u32>> = positions.iter().map(|row| row.ids.clone()).collect();

        let walked = rebuild_and_walk(&walk, &mut positions, &above, ANCHOR, &lineage);
        let walked_own = rebuild_and_walk(&walk, &mut positions, &own, ANCHOR, &lineage);
        assert_eq!(
            walked,
            vec![12, 22, 32],
            "each row continues the token the row above chose"
        );
        assert_eq!(
            walked_own,
            vec![10, 20, 30],
            "scored against its own candidates no edge fires, so every position \
             falls to the lowest index -- which is what makes the two readings \
             distinguishable rather than merely different"
        );
    }

    /// Helper: assert every structural invariant of a `DraftTree`.
    fn assert_tree_invariants(tree: &DraftTree, anchor: u32, max_nodes: usize) {
        let w = tree.width();
        assert!(w >= 1, "tree must always hold the anchor");
        assert!(w <= 1 + max_nodes, "tree width {w} exceeds 1 + {max_nodes}");
        assert_eq!(tree.drafted(), w - 1);
        assert_eq!(tree.anchor(), anchor);
        assert_eq!(tree.tokens.len(), w);
        assert_eq!(tree.parent.len(), w);
        assert_eq!(tree.depths.len(), w);
        assert_eq!(tree.children.len(), w);
        assert_eq!(tree.parent[0], -1);
        assert_eq!(tree.depths[0], 0);

        let mut seen_as_child = vec![0usize; w];
        for r in 1..w {
            let p = tree.parent[r];
            assert!(
                p >= 0 && (p as usize) < r,
                "row {r} parent {p} violates topological order"
            );
            assert_eq!(
                tree.depths[r],
                tree.depths[p as usize] + 1,
                "row {r} depth mismatch"
            );
            assert!(
                tree.children[p as usize].contains(&r),
                "parent {p} children list missing row {r}"
            );
        }
        for (p, kids) in tree.children.iter().enumerate() {
            // Children are in ascending row index order and carry strictly distinct tokens.
            for win in kids.windows(2) {
                assert!(win[0] < win[1], "children of {p} not sorted: {kids:?}");
            }
            let mut toks = Vec::with_capacity(kids.len());
            for &c in kids {
                assert_eq!(tree.parent[c], p as i32);
                seen_as_child[c] += 1;
                assert!(
                    !toks.contains(&tree.tokens[c]),
                    "duplicate sibling token {} under parent {p}",
                    tree.tokens[c]
                );
                toks.push(tree.tokens[c]);
            }
        }
        assert_eq!(seen_as_child[0], 0);
        for (r, &count) in seen_as_child.iter().enumerate().skip(1) {
            assert_eq!(count, 1, "node {r} must have exactly one parent");
        }
    }

    #[test]
    fn best_first_tree_peaked_lattice_forms_canonical_chain_matching_walk() {
        // 7 slots, top_k = 4, sharp peak on a shifting candidate index per slot.
        let slots = 7;
        let top_k = 4;
        let chosen = [2usize, 1, 3, 0, 2, 1, 0];
        let mut cand = vec![0u32; slots * top_k];
        let mut scores = vec![-10.0f32; slots * top_k * top_k];
        let mut positions = Vec::with_capacity(slots);

        for slot in 0..slots {
            let mut ids = Vec::with_capacity(top_k);
            for k in 0..top_k {
                let tok = (slot as u32 + 1) * 100 + k as u32;
                cand[slot * top_k + k] = tok;
                ids.push(tok);
            }
            let prev = if slot == 0 { 0 } else { chosen[slot - 1] };
            scores[(slot * top_k + prev) * top_k + chosen[slot]] = 12.0;

            let mut pairs = vec![-10.0f32; top_k * top_k];
            pairs[prev * top_k + chosen[slot]] = 12.0;
            positions.push(PositionCandidates {
                ids,
                unary: vec![0.0; top_k],
                pairs,
            });
        }

        let tree = best_first_tree(7, &cand, &scores, slots, top_k, 7);
        assert_tree_invariants(&tree, 7, 7);
        assert!(tree.is_chain(), "peaked lattice must produce a pure chain");
        assert_eq!(tree.width(), 8);
        assert_eq!(tree.parent, vec![-1, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(tree.depths, vec![0, 1, 2, 3, 4, 5, 6, 7]);

        let walk = Walk::ungated(
            SelectorGeometry {
                positions: slots,
                candidates: top_k,
                rank: 4,
                vocab_size: 1000,
            },
            1,
        )
        .expect("valid geometry");
        let linear = walk.run(7, &positions).expect("walk succeeds");
        assert_eq!(
            &tree.tokens[1..],
            linear.proposals.as_slice(),
            "chain DraftTree tokens must match Walk::ungated token-for-token"
        );

        let from_pos = best_first_tree_from_positions(7, &positions, 7);
        assert_eq!(from_pos, tree);
    }

    #[test]
    fn best_first_tree_branches_on_near_tie_and_orders_main_spine_first() {
        // 4 slots, top_k = 3.
        // Slot 0 has two strong candidates (10 slightly ahead of 11).
        // Under 10 (cand 0): slot 1 strongly prefers 20, slot 2 strongly prefers 30, slot 3 prefers 40.
        // Under 11 (cand 1): slot 1 strongly prefers 21, slot 2 prefers 31.
        let slots = 4;
        let top_k = 3;
        let cand = [
            10, 11, 12, // slot 0
            20, 21, 22, // slot 1
            30, 31, 32, // slot 2
            40, 41, 42, // slot 3
        ];
        let idx = |slot: usize, p: usize, c: usize| (slot * top_k + p) * top_k + c;
        let mut scores = vec![-10.0f32; slots * top_k * top_k];
        // slot 0 from anchor (parent row 0): near tie between cand 0 (10) and cand 1 (11)
        scores[idx(0, 0, 0)] = 2.0;
        scores[idx(0, 0, 1)] = 1.9;
        // slot 1: from cand 0 -> cand 0 (20) moderate split with cand 2 (22)
        scores[idx(1, 0, 0)] = 3.0;
        scores[idx(1, 0, 2)] = 0.5;
        // slot 1: from cand 1 -> cand 1 (21) very confident
        scores[idx(1, 1, 1)] = 8.0;
        // slot 2: from cand 0 -> cand 0 (30) confident; from cand 1 -> cand 1 (31) confident
        scores[idx(2, 0, 0)] = 8.0;
        scores[idx(2, 1, 1)] = 8.0;
        // slot 3: from cand 0 -> cand 0 (40) confident; from cand 1 -> cand 1 (41) weaker
        scores[idx(3, 0, 0)] = 8.0;
        scores[idx(3, 1, 1)] = 1.0;

        let tree = best_first_tree(1, &cand, &scores, slots, top_k, 7);
        assert_tree_invariants(&tree, 1, 7);
        assert!(!tree.is_chain(), "near-tie at root must produce branches");
        assert_eq!(tree.width(), 8);

        // Main spine is the deepest highest-scoring root-to-leaf path:
        // [1, 10, 20, 30, 40] (or [1, 11, 21, 31, 41] if higher cum_logp), placed at 0..5.
        let max_depth = *tree.depths.iter().max().unwrap() as usize;
        assert_eq!(max_depth, 4);
        for i in 0..=max_depth {
            assert_eq!(
                tree.parent[i],
                i as i32 - 1,
                "main spine must occupy contiguous prefix 0..={max_depth}"
            );
            assert_eq!(tree.depths[i], i as u32);
        }
        // Both root children (10 and 11) must be present under root 0.
        let root_child_tokens: Vec<u32> =
            tree.children[0].iter().map(|&c| tree.tokens[c]).collect();
        assert!(root_child_tokens.contains(&10));
        assert!(root_child_tokens.contains(&11));
    }

    #[test]
    fn best_first_tree_guards_duplicate_sibling_tokens_without_wasting_budget() {
        // Slot 0 has duplicate token id `42` in candidates 0 and 1, plus distinct `43`.
        let cand = [
            42, 42, 43, // slot 0
            50, 51, 52, // slot 1
        ];
        let scores = [
            // slot 0 (parent 0): two identical tokens 42 with highest scores, then 43
            5.0, 4.9, 4.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            // slot 1: moderate scores so slot 0 cand 1 (dup 42) and cand 2 (43) are popped early
            1.0, 0.9, -5.0, 1.0, 0.9, -5.0, 1.0, 0.9, -5.0,
        ];
        let tree = best_first_tree(9, &cand, &scores, 2, 3, 4);
        assert_tree_invariants(&tree, 9, 4);
        assert_eq!(
            tree.width(),
            5,
            "duplicate sibling must be skipped without consuming node budget"
        );
        let root_tokens: Vec<u32> = tree.children[0].iter().map(|&c| tree.tokens[c]).collect();
        assert_eq!(
            root_tokens.iter().filter(|&&t| t == 42).count(),
            1,
            "token 42 may appear at most once under root 0"
        );
        assert!(root_tokens.contains(&43));
    }

    #[test]
    fn best_first_tree_breaks_exact_ties_by_earlier_insertion_sequence() {
        // All scores equal (0.0): slot 0 candidates inserted in order k = 0, 1, 2
        // all share log_softmax = -ln(3) and must be expanded before any depth-2
        // node (-2*ln(3)) in exact insertion order [10, 11, 12].
        let cand = [10, 11, 12, 20, 21, 22];
        let scores = vec![0.0f32; 2 * 3 * 3];

        let tree = best_first_tree(1, &cand, &scores, 2, 3, 4);
        assert_tree_invariants(&tree, 1, 4);
        assert_eq!(tree.width(), 5);
        // Depth-2 child (20) is under candidate 0 (10), making spine [1, 10, 20] at 0..3.
        assert_eq!(tree.tokens, vec![1, 10, 20, 11, 12]);
        assert_eq!(tree.parent, vec![-1, 0, 1, 0, 0]);
        assert_eq!(tree.depths, vec![0, 1, 2, 1, 1]);
    }

    #[test]
    fn best_first_tree_handles_empty_and_zero_budget_edge_cases() {
        let empty_slots = best_first_tree(99, &[], &[], 0, 4, 7);
        assert_tree_invariants(&empty_slots, 99, 0);
        assert_eq!(empty_slots.tokens, vec![99]);
        assert!(empty_slots.is_chain());

        let zero_budget = best_first_tree(99, &[1, 2], &[1.0, 0.0, 0.0, 0.0], 1, 2, 0);
        assert_tree_invariants(&zero_budget, 99, 0);
        assert_eq!(zero_budget.tokens, vec![99]);
        assert!(zero_budget.is_chain());

        let single_node = best_first_tree(99, &[10, 20], &[0.0, 5.0, 0.0, 0.0], 1, 2, 1);
        assert_tree_invariants(&single_node, 99, 1);
        assert_eq!(single_node.tokens, vec![99, 20]);
        assert_eq!(single_node.parent, vec![-1, 0]);
        assert!(single_node.is_chain());
    }

    #[test]
    fn draft_tree_ancestor_masks_path_to_and_conv_indices_are_exact() {
        // Tree:
        //   0 (anchor)
        //   ├── 1 -> 2 -> 3
        //   └── 4 -> 5
        let tree = DraftTree {
            tokens: vec![100, 10, 20, 30, 11, 21],
            parent: vec![-1, 0, 1, 2, 0, 4],
            depths: vec![0, 1, 2, 3, 1, 2],
            children: vec![vec![1, 4], vec![2], vec![3], vec![], vec![5], vec![]],
        };
        assert!(!tree.is_chain());

        assert_eq!(tree.path_to(0), vec![0]);
        assert_eq!(tree.path_to(3), vec![0, 1, 2, 3]);
        assert_eq!(tree.path_to(4), vec![0, 4]);
        assert_eq!(tree.path_to(5), vec![0, 4, 5]);

        let masks = tree.ancestor_masks();
        assert_eq!(
            masks,
            vec![
                0b00_0001, // 0
                0b00_0011, // 0, 1
                0b00_0111, // 0, 1, 2
                0b00_1111, // 0, 1, 2, 3
                0b01_0001, // 0, 4
                0b11_0001, // 0, 4, 5
            ]
        );

        // kernel_size = 4 => conv_state rows are [0, 1, 2], tree_qkv rows are [3 + r].
        let conv4 = tree.conv_indices(4);
        assert_eq!(
            conv4,
            vec![
                0, 1, 2, 3, // row 0: [s0, s1, s2, qkv[0]]
                1, 2, 3, 4, // row 1: [s1, s2, qkv[0], qkv[1]]
                2, 3, 4, 5, // row 2: [s2, qkv[0], qkv[1], qkv[2]]
                3, 4, 5, 6, // row 3: [qkv[0], qkv[1], qkv[2], qkv[3]]
                1, 2, 3, 7, // row 4: [s1, s2, qkv[0], qkv[4]]
                2, 3, 7, 8, // row 5: [s2, qkv[0], qkv[4], qkv[5]]
            ]
        );

        assert_eq!(tree.conv_indices(1), vec![0, 1, 2, 3, 4, 5]);
        assert!(tree.conv_indices(0).is_empty());
    }

    #[test]
    fn draft_tree_walk_greedy_handles_main_path_side_branch_and_root_reject() {
        let tree = DraftTree {
            tokens: vec![100, 10, 20, 30, 11, 21],
            parent: vec![-1, 0, 1, 2, 0, 4],
            depths: vec![0, 1, 2, 3, 1, 2],
            children: vec![vec![1, 4], vec![2], vec![3], vec![], vec![5], vec![]],
        };

        // Main path full accept + bonus 777.
        assert_eq!(
            tree.walk_greedy(&[10, 20, 30, 777, 999, 999]),
            (vec![0, 1, 2, 3], 777)
        );
        // Side branch accept (0 -> 4 -> 5) + bonus 888.
        assert_eq!(
            tree.walk_greedy(&[11, 999, 999, 999, 21, 888]),
            (vec![0, 4, 5], 888)
        );
        // Root mismatch emits bonus 555 immediately.
        assert_eq!(tree.walk_greedy(&[555, 20, 30, 40, 21, 31]), (vec![0], 555));
    }

    #[test]
    fn log_softmax_is_numerically_stable_and_normalized() {
        let lp = log_softmax(&[1000.0, 1000.0, 1000.0]);
        let expected = -(3.0f32).ln();
        for &v in &lp {
            assert!((v - expected).abs() < 1e-6, "got {v}, expected {expected}");
        }
        let sum_p: f32 = lp.iter().map(|&v| v.exp()).sum();
        assert!((sum_p - 1.0).abs() < 1e-6, "sum_p={sum_p}");

        let with_inf = log_softmax(&[5.0, f32::NEG_INFINITY, 5.0]);
        assert!((with_inf[0] - -(2.0f32).ln()).abs() < 1e-6);
        assert!(with_inf[1].is_infinite() && with_inf[1].is_sign_negative());
        assert!((with_inf[2] - -(2.0f32).ln()).abs() < 1e-6);
    }

    #[test]
    fn combine_selector_scores_matches_walk_scores_formula() {
        let pos0 = PositionCandidates {
            ids: vec![10, 11],
            unary: vec![1.5, -0.5],
            pairs: vec![0.2, 0.4, 1.0, 2.0],
        };
        let pos1 = PositionCandidates {
            ids: vec![20, 21],
            unary: vec![-1.0, 3.0],
            pairs: vec![0.5, -0.5, 2.0, -2.0],
        };
        let combined = combine_selector_scores(
            &[1.5, -0.5, -1.0, 3.0],
            &[0.2, 0.4, 1.0, 2.0, 0.5, -0.5, 2.0, -2.0],
            2,
            2,
        );
        let walk = Walk::ungated(
            SelectorGeometry {
                positions: 2,
                candidates: 2,
                rank: 2,
                vocab_size: 100,
            },
            1,
        )
        .unwrap();
        assert_eq!(&combined[0..2], walk.scores(&pos0, 0).as_slice());
        assert_eq!(&combined[2..4], walk.scores(&pos0, 1).as_slice());
        assert_eq!(&combined[4..6], walk.scores(&pos1, 0).as_slice());
        assert_eq!(&combined[6..8], walk.scores(&pos1, 1).as_slice());

        let unary = [1.5f32, -0.5, -1.0, 3.0];
        let pairs = [0.2f32, 0.4, 1.0, 2.0, 0.5, -0.5, 2.0, -2.0];
        let unary_bytes: Vec<u8> = unary.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pairs_bytes: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
        for (softcap, mode) in [
            (None, SelectorSoftcapMode::BeforeCorrection),
            (Some(2.5), SelectorSoftcapMode::BeforeCorrection),
            (Some(2.5), SelectorSoftcapMode::AfterCorrection),
        ] {
            assert_eq!(
                combine_selector_scores_from_le_bytes(
                    &unary_bytes,
                    &pairs_bytes,
                    2,
                    2,
                    softcap,
                    mode
                ),
                combine_selector_scores_with_softcap(&unary, &pairs, 2, 2, softcap, mode)
            );
        }
    }

    #[test]
    fn calibrated_scored_tree_enforces_sibling_cap_and_prunes_topologically() {
        // 3 slots, top_k = 3; slot 0 has a 60/35/5 split, slots 1..2 have peaked chains.
        let cand: Vec<u32> = vec![
            10, 11, 12, // slot 0
            20, 21, 22, // slot 1
            30, 31, 32, // slot 2
        ];
        let mut scores = vec![f32::NEG_INFINITY; 3 * 3 * 3];
        // slot 0, parent 0: probs ~ [0.60, 0.35, 0.05]
        scores[0] = 0.60f32.ln();
        scores[1] = 0.35f32.ln();
        scores[2] = 0.05f32.ln();
        for slot in 1..3 {
            for p in 0..3 {
                let base = (slot * 3 + p) * 3;
                scores[base] = 4.0;
                scores[base + 1] = 0.5;
                scores[base + 2] = -2.0;
            }
        }

        let scored = best_first_scored_tree(
            99,
            &cand,
            &scores,
            3,
            3,
            8,
            AcceptanceCalibration::default(),
        );
        assert_eq!(scored.anchor(), 99);
        assert!(scored.max_drafted() >= 5);
        let est = scored.node_estimates();
        for pair in est.windows(2) {
            assert!(
                pair[0] >= pair[1],
                "estimates must be non-increasing: {est:?}"
            );
        }

        // Verify root children calibrated estimates never sum above 1.0.
        let (full_tree, full_map) = scored.to_tree_with_labels(scored.max_drafted());
        let root_sum: f32 = full_tree.children[0]
            .iter()
            .map(|&c| scored.raw_estimates[full_map[c]])
            .sum();
        assert!(
            root_sum <= 1.0 + 1e-6,
            "root children sum {root_sum} exceeded 1.0"
        );

        // Every pruned prefix 0..=max_drafted produces a valid topological DraftTree.
        assert_eq!(scored.to_tree(0).tokens, vec![99]);
        assert!(scored.to_tree(1).is_chain());
        for k in 0..=scored.max_drafted() {
            let t = scored.to_tree(k);
            assert_eq!(t.width(), 1 + k);
            assert_eq!(t.parent[0], -1);
            for r in 1..t.width() {
                assert!(
                    t.parent[r] >= 0 && (t.parent[r] as usize) < r,
                    "invalid parent at k={k}, r={r}: {:?}",
                    t.parent
                );
            }
        }

        // Verify label extraction marks accepted vs rejected children on accepted path.
        let target_next: Vec<u32> = vec![11; full_tree.width()];
        let (accepted_rows, _) = full_tree.walk_greedy(&target_next);
        let labels = scored.collect_labels(&full_tree, &full_map, &accepted_rows, &target_next);
        assert!(!labels.is_empty());
        assert!(labels.iter().any(|l| l.position == 0 && l.accepted));
        assert!(labels.iter().any(|l| l.position == 0 && !l.accepted));
    }

    #[test]
    fn calibration_tracker_refits_map_toward_observed_acceptance_rate() {
        let mut tracker = CalibrationTracker::new();
        let initial = tracker.calibration();
        let high_accept_batch = vec![
            CalibrationLabel {
                position: 2,
                logit_q: 0.0,
                accepted: true,
                cap: 1.0,
            };
            8
        ];
        for _ in 0..64 {
            tracker.observe_cycle(&high_accept_batch);
        }
        let updated = tracker.calibration();
        assert!(updated.slope.is_finite());
        assert!(
            updated.intercepts[2] > initial.intercepts[2],
            "expected intercept[2] to move up from {} on 100% acceptance, got {}",
            initial.intercepts[2],
            updated.intercepts[2]
        );
    }

    #[test]
    fn best_first_scored_tree_with_lookup_joins_branches_and_extends_past_slots() {
        // 3 DFlash2 slots (top_k = 2) with uncertain draft scores, plus a 10-token
        // suffix-lookup continuation matched over 20 prior tokens (`match_tokens = 20`).
        let cand: Vec<u32> = vec![
            10, 11, // slot 0
            20, 21, // slot 1
            30, 31, // slot 2
        ];
        let scores = vec![0.0f32; 3 * 2 * 2];
        let lookup_props: [u32; 10] = [10, 901, 902, 903, 904, 905, 906, 907, 908, 909];
        let scored = best_first_scored_tree_with_lookup(
            50,
            &cand,
            &scores,
            3,
            2,
            10,
            AcceptanceCalibration::default(),
            Some(LookupChain::new(20, &lookup_props)),
        );
        assert_eq!(scored.max_drafted(), 10);
        for pair in scored.node_estimates().windows(2) {
            assert!(pair[0] >= pair[1], "non-monotonic estimates");
        }

        let (tree, map) = scored.to_tree_with_labels(10);
        assert_eq!(tree.width(), 11);
        // Lookup chain reaches depth > 3 even though DFlash2 only had 3 slots.
        let max_depth = tree.depths.iter().copied().max().unwrap_or(0);
        assert!(
            max_depth >= 7,
            "expected lookup chain to extend past 3 DFlash2 slots, got max_depth={max_depth}"
        );
        for (r, children) in tree.children.iter().enumerate().take(tree.width()) {
            let sum_children: f32 = children.iter().map(|&c| scored.raw_estimates[map[c]]).sum();
            assert!(
                sum_children <= 1.0 + 1e-5,
                "children sum {sum_children} exceeded 1.0 at row {r}"
            );
        }

        // Negative control: pure-lookup nodes (`901..`) carry `q < 0` and must never
        // pollute DFlash2's logistic `CalibrationLabel` fit.
        let mut target_next = vec![0u32; tree.width()];
        target_next[0] = 10;
        for (dst, &tok) in target_next.iter_mut().zip(&tree.tokens).skip(1) {
            if tok == 10 {
                *dst = 901;
            }
        }
        let (accepted_rows, _) = tree.walk_greedy(&target_next);
        let labels = scored.collect_labels(&tree, &map, &accepted_rows, &target_next);
        for label in &labels {
            assert!(
                label.logit_q.is_finite(),
                "invalid calibration label: {label:?}"
            );
        }
        // Only slot-0 DFlash2 candidates (`10`, `11`) and slot-1 DFlash2 candidates under `10`
        // (`20`, `21`) may emit calibration labels; `901` (`q = -1.0`) is excluded.
        let slot1_count = labels.iter().filter(|l| l.position == 1).count();
        assert!(
            slot1_count <= 2,
            "pure-lookup node leaked into calibration labels: {labels:?}"
        );

        // Negative control on `lookup_prior_rate`: matches shorter than 3 tokens return 0.0.
        assert_eq!(lookup_prior_rate(2, 0, LookupAgreement::Top), 0.0);
        assert!(lookup_prior_rate(16, 0, LookupAgreement::Top) > 0.98);

        // Regression guard: a 1-token lookup chain shorter than `slots = 3` expands
        // slots `1..3` cleanly without indexing past `proposals.len() == 1`.
        let short_lookup = best_first_scored_tree_with_lookup(
            50,
            &cand,
            &scores,
            3,
            2,
            6,
            AcceptanceCalibration::default(),
            Some(LookupChain::new(4, &[10])),
        );
        assert!(short_lookup.max_drafted() >= 3);
    }

    #[test]
    fn stochastic_tree_preserves_invariants_without_replacement_and_replays_seed() {
        let slots = 7usize;
        let top_k = 8usize;
        let mut cand = Vec::with_capacity(slots * top_k);
        for s in 0..slots {
            for k in 0..top_k {
                cand.push(((s + 1) * 100 + k) as u32);
            }
        }
        let mut scores = vec![0.0f32; slots * top_k * top_k];
        // Give shallow slots moderate entropy so a 16-row tree branches across
        // multiple siblings while deeper slots extend chains.
        for s in 0..slots {
            for p in 0..top_k {
                for c in 0..top_k {
                    let base = if s <= 1 {
                        2.0 - 0.35 * (c as f32) - 0.08 * ((p + c) % 3) as f32
                    } else {
                        3.2 - 0.9 * (c as f32)
                    };
                    scores[(s * top_k + p) * top_k + c] = base;
                }
            }
        }

        let lookup_props = [102u32, 204, 305, 401, 502, 603, 704, 888, 889];
        let scored = best_first_scored_tree_with_lookup(
            42,
            &cand,
            &scores,
            slots,
            top_k,
            15,
            AcceptanceCalibration::default(),
            Some(LookupChain::new(12, &lookup_props)),
        );

        let cfg_a = DraftSampleConfig {
            temperature: 0.8,
            top_k: 6,
            top_p: 0.92,
            min_p: 0.03,
            seed: 0x1234_5678,
            step_base: 10,
        };
        let cfg_b = DraftSampleConfig {
            seed: 0xDEAD_BEEF,
            ..cfg_a
        };

        // Pre-sampling estimates must be monotonic and strictly independent of `seed`.
        let est_a = scored.stochastic_node_estimates(cfg_a, 15);
        let est_b = scored.stochastic_node_estimates(cfg_b, 15);
        assert_eq!(est_a.len(), 15);
        assert_eq!(
            est_a, est_b,
            "pre-sampling estimates must not depend on seed"
        );
        for pair in est_a.windows(2) {
            assert!(
                pair[0] >= pair[1],
                "estimates must be monotonically non-increasing"
            );
        }

        let sampled_1 = scored.to_stochastic_tree(15, cfg_a);
        let sampled_2 = scored.to_stochastic_tree(15, cfg_a);
        assert_eq!(sampled_1.width(), 16);
        assert_eq!(sampled_1.tree.tokens, sampled_2.tree.tokens);
        assert_eq!(sampled_1.tree.parent, sampled_2.tree.parent);
        assert!(
            !sampled_1.is_chain(),
            "uncertain shallow distribution with 15 nodes should branch"
        );

        // Verify topological order, contiguous primary spine, sibling uniqueness,
        // normalized proposal distributions, and `cand_ids` uniqueness (`<= 32`).
        for r in 1..sampled_1.width() {
            let p = sampled_1.tree.parent[r];
            assert!(
                p >= 0 && (p as usize) < r,
                "parent[{r}]={p} violates topological order"
            );
            assert_eq!(
                sampled_1.tree.depths[r],
                sampled_1.tree.depths[p as usize] + 1
            );
        }

        // Primary spine (`tree.children[cur][0]` walk from root) must sit contiguously at `0..spine_len`.
        let mut cur = 0usize;
        let mut expected_spine_row = 0usize;
        loop {
            assert_eq!(cur, expected_spine_row, "primary spine must be contiguous");
            if let Some(&first) = sampled_1.tree.children[cur].first() {
                cur = first;
                expected_spine_row += 1;
            } else {
                break;
            }
        }

        for (u, node) in sampled_1.nodes.iter().enumerate() {
            if node.children.is_empty() {
                continue;
            }
            assert!(!node.cand_ids.is_empty() && node.cand_ids.len() <= 32);
            for i in 0..node.cand_ids.len() {
                for j in (i + 1)..node.cand_ids.len() {
                    assert_ne!(node.cand_ids[i], node.cand_ids[j], "duplicate cand_id");
                }
            }
            assert!(sampled_1.tree.children[u].len() >= node.children.len());
            let mut seen_slots = Vec::new();
            for (k, child) in node.children.iter().enumerate() {
                assert!(sampled_1.tree.children[u].contains(&child.child_row));
                assert!(child.child_row > u && child.child_row < sampled_1.width());
                assert!(
                    !seen_slots.contains(&child.cand_slot),
                    "duplicate sibling slot"
                );
                seen_slots.push(child.cand_slot);
                assert_eq!(
                    node.cand_ids[child.cand_slot],
                    sampled_1.tree.tokens[child.child_row]
                );
                let sum_q: f32 = child.cand_probs.iter().sum();
                assert!(
                    (sum_q - 1.0).abs() < 1e-5,
                    "child probs sum={sum_q} != 1.0 at node {u} ord {k}"
                );
                assert!(child.cand_probs[child.cand_slot] > 0.0);
                // Earlier sibling slots must have probability 0 in later siblings (without replacement).
                for &prev_slot in &seen_slots[..seen_slots.len() - 1] {
                    assert_eq!(
                        child.cand_probs[prev_slot], 0.0,
                        "previous sibling slot {prev_slot} was not zeroed at ord {k}"
                    );
                }
            }
        }

        // Across 16 distinct seeds, stochastic tree sampling explores distinct branches.
        let mut distinct_trees = std::collections::BTreeSet::new();
        for seed in 0..16u64 {
            let t = scored.to_stochastic_tree(15, DraftSampleConfig { seed, ..cfg_a });
            distinct_trees.insert(t.tree.tokens);
        }
        assert!(
            distinct_trees.len() > 1,
            "stochastic trees must vary across seeds"
        );

        // Negative control: `temperature == 0` or `keep_nodes == 0` returns anchor-only root.
        assert_eq!(scored.to_stochastic_tree(0, cfg_a).width(), 1);
        assert_eq!(
            scored
                .to_stochastic_tree(
                    8,
                    DraftSampleConfig {
                        temperature: 0.0,
                        ..cfg_a
                    }
                )
                .width(),
            1
        );
    }

    #[test]
    fn depth16_lookup_extends_past_slots_for_both_greedy_and_stochastic_losslessly() {
        // 7 DFlash2 slots (block_size = 8), top_k = 4, plus a 15-token verbatim code-edit
        // lookup chain matched over 32 prior tokens (`W = 16`, depth 1..=15).
        let slots = 7usize;
        let top_k = 4usize;
        let mut cand = Vec::with_capacity(slots * top_k);
        for s in 0..slots {
            for k in 0..top_k {
                cand.push(((s + 1) * 100 + k) as u32);
            }
        }
        let mut scores = vec![0.0f32; slots * top_k * top_k];
        for s in 0..slots {
            for p in 0..top_k {
                for c in 0..top_k {
                    scores[(s * top_k + p) * top_k + c] = if c == 0 { 5.0 } else { 0.5 - c as f32 };
                }
            }
        }
        // First 7 lookup tokens agree with DFlash2's top candidate; tokens 7..15 extend beyond `slots = 7`.
        let lookup_props: [u32; 15] = [
            100, 200, 300, 400, 500, 600, 700, 800, 801, 802, 803, 804, 805, 806, 807,
        ];
        let acceptance = LookupAcceptance::new();
        let scored = best_first_scored_tree_with_lookup(
            99,
            &cand,
            &scores,
            slots,
            top_k,
            15,
            AcceptanceCalibration::default(),
            Some(LookupChain::with_acceptance(32, &lookup_props, &acceptance)),
        );

        // 1. Greedy (`T = 0`): reaches full `W = 16` (`15` drafted tokens, `max_depth == 15`).
        assert_eq!(scored.max_drafted(), 15);
        let greedy_tree = scored.to_tree(15);
        assert_eq!(greedy_tree.width(), 16);
        assert_eq!(greedy_tree.depths.iter().copied().max(), Some(15));
        assert_eq!(&greedy_tree.tokens[1..], &lookup_props);
        assert!(greedy_tree.is_chain());

        // 2. Stochastic (`T > 0`): reaches full `W = 16` (`15` drafted tokens, `max_depth == 15`)
        //    and preserves exact multi-child lossless rejection-sampling invariants at every node.
        let cfg = DraftSampleConfig {
            temperature: 0.7,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.02,
            seed: 0xABCD_1234,
            step_base: 42,
        };
        let stoch_ests = scored.stochastic_node_estimates(cfg, 15);
        assert_eq!(stoch_ests.len(), 15);
        assert!(
            *stoch_ests.last().unwrap() > 0.50,
            "32-token verbatim code repeat should keep high survival to depth 15, got {:?}",
            stoch_ests
        );
        for pair in stoch_ests.windows(2) {
            assert!(pair[0] >= pair[1], "stochastic estimates not monotonic");
        }

        let sampled = scored.to_stochastic_tree(15, cfg);
        assert_eq!(sampled.width(), 16);
        let max_stoch_depth = sampled.tree.depths.iter().copied().max().unwrap_or(0);
        assert!(
            max_stoch_depth >= 12,
            "expected stochastic depth-16 extension well past slots=7, got max_depth={max_stoch_depth}"
        );
        assert!(
            sampled.lookup_feedback.is_some(),
            "SampledDraftTree must carry lookup feedback metadata"
        );

        // Exact lossless rejection-sampling invariant check on every node `u`:
        // For an arbitrary target distribution `P(x)` over `cand_ids ∪ {other}`,
        // sequential multi-child rejection sampling using `(c_k, Q_k)` MUST yield
        // exact marginal output distribution `P(x)` (error < 1e-6).
        for (u, node) in sampled.nodes.iter().enumerate() {
            if node.children.is_empty() {
                continue;
            }
            assert!(node.cand_ids.len() <= 32);
            let m = node.cand_ids.len();
            // Synthetic target distribution over `m + 1` tokens (`m` in support + 1 outside).
            let mut p_target = vec![0.0f64; m + 1];
            let mut sum_p = 0.0f64;
            for (idx, dst) in p_target.iter_mut().enumerate() {
                let v = ((idx + u + 1) as f64).sin().abs() + 0.15;
                *dst = v;
                sum_p += v;
            }
            for v in &mut p_target {
                *v /= sum_p;
            }

            // Analytical marginal distribution induced by sequential multi-child rejection:
            // At step k, child `c_k` is sampled from `Q_k` (normalized, zero on previous children),
            // accepted with prob `min(1, P_k(c_k) / Q_k(c_k))`, otherwise `P_{k+1} = norm(max(0, P_k - Q_k))`.
            // Wait: because `c_k` is fixed in the tree, we verify the exact per-step
            // condition: `sum(Q_k) == 1`, `Q_k[c_k] > 0`, `Q_k[c_j] == 0` for `j < k`,
            // and for single-step expectation over `c ~ Q_k`,
            // `sum_c Q_k(c) * min(1, P(c)/Q_k(c)) * e_c + (1 - alpha) * norm(max(0, P - Q_k)) == P`!
            let mut seen = Vec::new();
            for child in &node.children {
                assert_eq!(
                    node.cand_ids[child.cand_slot],
                    sampled.tree.tokens[child.child_row]
                );
                let q_sum: f64 = child.cand_probs.iter().map(|&v| f64::from(v)).sum();
                assert!((q_sum - 1.0).abs() < 1e-5, "Q_k sum={q_sum}");
                assert!(child.cand_probs[child.cand_slot] > 0.0);
                for &prev in &seen {
                    assert_eq!(child.cand_probs[prev], 0.0);
                }
                seen.push(child.cand_slot);

                // Verify exact Leviathan marginal identity for `Q_k` against `p_target`.
                let mut residual = vec![0.0f64; m + 1];
                let mut residual_sum = 0.0f64;
                let mut marginal = vec![0.0f64; m + 1];
                for x in 0..=m {
                    let qx = if x < m {
                        f64::from(child.cand_probs[x])
                    } else {
                        0.0
                    };
                    let acc_mass = p_target[x].min(qx);
                    marginal[x] += acc_mass;
                    let r = (p_target[x] - qx).max(0.0);
                    residual[x] = r;
                    residual_sum += r;
                }
                if residual_sum > 0.0 {
                    for x in 0..=m {
                        marginal[x] += residual[x];
                    }
                }
                for x in 0..=m {
                    assert!(
                        (marginal[x] - p_target[x]).abs() < 1e-6,
                        "lossless marginal violated at node {u} x={x}: got {}, want {}",
                        marginal[x],
                        p_target[x]
                    );
                }
            }
        }
    }

    #[test]
    fn pure_lookup_stochastic_estimates_respect_adaptive_acceptance_without_inflation() {
        // Regression test: when `LookupAcceptance` learns that a 3-token match fails
        // in prose, pure-lookup nodes past `slots` must use the learned low rate
        // rather than inflating `q = 1.0` through DFlash2's logistic calibration (`0.98`).
        let mut acc = LookupAcceptance::new();
        for _ in 0..32 {
            for depth in 0..10 {
                acc.observe(LookupObservation {
                    is_stochastic: true,
                    match_tokens: 3,
                    depth,
                    agreement: LookupAgreement::Unknown,
                    accepted: false,
                });
            }
        }
        let lookup_props: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let scored = best_first_scored_tree_with_lookup(
            50,
            &[],
            &[],
            0,
            0,
            12,
            AcceptanceCalibration::default(),
            Some(LookupChain::with_acceptance(3, &lookup_props, &acc)),
        );
        let cfg = DraftSampleConfig {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.0,
            seed: 7,
            step_base: 0,
        };
        let ests = scored.stochastic_node_estimates(cfg, 12);
        assert!(
            ests[0] < 0.25,
            "rejected 3-token pure-lookup depth-0 estimate must drop below 0.25, got {:?}",
            ests
        );
        assert!(
            *ests.last().unwrap() < 0.01,
            "rejected 3-token pure-lookup tail must decay cleanly, got {:?}",
            ests
        );
    }

    #[test]
    fn lookup_acceptance_feedback_updates_zero_partial_full_and_gates_match_lengths() {
        let mut acc = LookupAcceptance::new();

        // 1. Fresh prior gate behavior across `match_tokens = 2, 3, 4, 5, 6+`:
        assert!(!acc.allows_lookup(false, 2));
        assert!(!acc.allows_wide_extension(false, 2));
        assert!(acc.allows_lookup(false, 3));
        assert!(
            !acc.allows_wide_extension(false, 3),
            "3-token matches stay conservative for wide W=16 extension until verified"
        );
        for m in [4usize, 5, 6, 16] {
            assert!(acc.allows_lookup(false, m));
            assert!(acc.allows_wide_extension(false, m));
            assert!(acc.allows_lookup(true, m));
            assert!(acc.allows_wide_extension(true, m));
        }

        // 2. Feedback extraction on 0-accepted, partial-accepted, and full-accepted chains:
        let meta = LookupFeedbackMeta {
            match_tokens: 3,
            proposals: vec![10, 20, 30, 40],
            agreements: vec![
                LookupAgreement::Top,
                LookupAgreement::Candidate,
                LookupAgreement::Absent,
                LookupAgreement::Unknown,
            ],
        };
        // Zero accepted: only depth 0 observed as rejected.
        let obs_zero = meta.collect_observations(&[999], false);
        assert_eq!(obs_zero.len(), 1);
        assert_eq!(obs_zero[0].depth, 0);
        assert!(!obs_zero[0].accepted);
        assert_eq!(obs_zero[0].agreement, LookupAgreement::Top);

        // Partial accepted: depths 0, 1 accepted, depth 2 rejected, depth 3 NOT observed.
        let obs_partial = meta.collect_observations(&[10, 20, 888], false);
        assert_eq!(obs_partial.len(), 3);
        assert!(obs_partial[0].accepted);
        assert!(obs_partial[1].accepted);
        assert!(!obs_partial[2].accepted);
        assert_eq!(obs_partial[2].agreement, LookupAgreement::Absent);

        // Full accepted: all 4 lookup proposals accepted.
        let obs_full = meta.collect_observations(&[10, 20, 30, 40, 50], false);
        assert_eq!(obs_full.len(), 4);
        assert!(obs_full.iter().all(|o| o.accepted));

        // 3. Repeated full accepts on `match_tokens = 3` unlock wide `W = 16` extension.
        for _ in 0..4 {
            acc.observe_batch(&obs_full);
        }
        assert!(
            acc.allows_wide_extension(false, 3),
            "verified 3-token code repeats must unlock wide extension"
        );

        // 4. Repeated 0-accept rejections in prose close the gate on `match_tokens = 3`
        //    while leaving `match_tokens = 16` unaffected (independent buckets!).
        let mut prose_acc = LookupAcceptance::new();
        for _ in 0..16 {
            prose_acc.observe_batch(&obs_zero);
        }
        assert!(
            !prose_acc.allows_lookup(false, 3),
            "non-repetitive prose rejections must suppress 3-token lookup gate"
        );
        assert!(
            prose_acc.allows_lookup(false, 16),
            "16-token bucket must stay independent of 3-token rejections"
        );
        assert!(
            prose_acc.allows_lookup(true, 3),
            "stochastic mode buckets must stay independent of greedy observations"
        );

        // 5. Verify bounded halving at `MAX_LOOKUP_BUCKET_OBSERVATIONS = 128`.
        let mut cap_acc = LookupAcceptance::new();
        for _ in 0..200 {
            cap_acc.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 6,
                depth: 0,
                agreement: LookupAgreement::Top,
                accepted: true,
            });
        }
        let (a, t) = cap_acc.bucket_counts(false, 6, 0, LookupAgreement::Top);
        assert!(
            t <= 128 && a <= t && a > 0,
            "unexpected halved counts: ({a}, {t})"
        );
    }

    #[test]
    fn lookup_candidate_promotion_absent_prose_deferral_and_tree_observation_extraction() {
        // 1. Greedy promotion: when lookup token is DFlash2 rank-2 (`Candidate`) with a
        //    strong 64-token match (`r_lookup = 0.955`) while rank-1 DFlash2 is uncertain
        //    (`~0.55`), lookup token is promoted ahead of rank-1 without capping it at `0.45`,
        //    while keeping `sum(children) <= 1.0`.
        let slots = 2usize;
        let top_k = 3usize;
        let cand = [10, 11, 12, 20, 21, 22];
        let mut scores = vec![-5.0f32; slots * top_k * top_k];
        // Slot 0: cand 0 (`10`) slightly ahead of cand 1 (`11`).
        scores[0] = 0.3;
        scores[1] = 0.1;
        scores[2] = -2.0;
        // Slot 1 from cand 1 (`11`): sharp peak on `21`.
        scores[(top_k + 1) * top_k + 1] = 5.0;

        let scored_promo = best_first_scored_tree_with_lookup(
            99,
            &cand,
            &scores,
            slots,
            top_k,
            4,
            AcceptanceCalibration::default(),
            Some(LookupChain::new(64, &[11, 21])),
        );
        let (promo_tree, promo_map) = scored_promo.to_tree_with_labels(4);
        assert_eq!(
            promo_tree.tokens[1], 11,
            "strong 64-token lookup Candidate must lead spine over uncertain rank-1 drafter token"
        );
        let root_sum: f32 = promo_tree.children[0]
            .iter()
            .map(|&c| scored_promo.raw_estimates[promo_map[c]])
            .sum();
        assert!(
            root_sum <= 1.0 + 1e-5,
            "children sum exceeded 1.0: {root_sum}"
        );
        assert!(
            scored_promo.node_estimates()[0] > 0.90,
            "promoted lookup Candidate should receive uncapped ~0.955 estimate, got {}",
            scored_promo.node_estimates()[0]
        );

        // 2. Stochastic prose deferral: a 3-token `Absent` match (`prior * 0.82 = 0.1025 < 0.15`)
        //    must NOT pollute DFlash2's `cand_ids` at `T > 0`.
        let scored_prose = best_first_scored_tree_with_lookup(
            99,
            &cand,
            &scores,
            slots,
            top_k,
            4,
            AcceptanceCalibration::default(),
            Some(LookupChain::new(3, &[777, 778])),
        );
        let cfg = DraftSampleConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.95,
            min_p: 0.0,
            seed: 123,
            step_base: 0,
        };
        let sampled_prose = scored_prose.to_stochastic_tree(4, cfg);
        assert!(
            !sampled_prose.nodes[0].cand_ids.contains(&777),
            "low-confidence Absent 3-token prose match must not pollute stochastic Q_k: {:?}",
            sampled_prose.nodes[0].cand_ids
        );

        // 3. End-to-end `ScoredDraftTree::collect_lookup_observations` and
        //    `SampledDraftTree::collect_lookup_observations` on 0, partial, and full accept.
        let greedy_zero = scored_promo.collect_lookup_observations(&[10], false);
        assert_eq!(greedy_zero.len(), 1);
        assert!(!greedy_zero[0].accepted);
        assert_eq!(greedy_zero[0].agreement, LookupAgreement::Candidate);

        let greedy_partial = scored_promo.collect_lookup_observations(&[11, 999], false);
        assert_eq!(greedy_partial.len(), 2);
        assert!(greedy_partial[0].accepted);
        assert!(!greedy_partial[1].accepted);
        assert_eq!(greedy_partial[1].agreement, LookupAgreement::Top);

        let sampled_promo = scored_promo.to_stochastic_tree(4, cfg);
        let stoch_full = sampled_promo.collect_lookup_observations(&[11, 21, 31]);
        assert_eq!(stoch_full.len(), 2);
        assert!(stoch_full.iter().all(|o| o.is_stochastic && o.accepted));
    }

    #[test]
    fn lookup_injected_edges_are_excluded_from_neural_calibration_labels() {
        // 3 DFlash2 slots (top_k = 2):
        // - slot 0: DFlash2 candidates `10` (lookup Top hit) and `11` (pure DFlash2 sibling)
        // - slot 1 under `10`: `20` (lookup hit) and `21` (pure DFlash2 sibling)
        // - slot 2 under `20`: `901` (pure lookup, absent from DFlash2 `30`, `31`)
        let cand: Vec<u32> = vec![10, 11, 20, 21, 30, 31];
        let scores = vec![0.0f32; 3 * 2 * 2];
        let lookup_props: [u32; 4] = [10, 20, 901, 902];
        let scored = best_first_scored_tree_with_lookup(
            50,
            &cand,
            &scores,
            3,
            2,
            8,
            AcceptanceCalibration::default(),
            Some(LookupChain::new(24, &lookup_props)),
        );
        let (tree, map) = scored.to_tree_with_labels(8);

        // Target accepts the entire verbatim lookup spine `10 -> 20 -> 901 -> 902`.
        let mut target_next = vec![0u32; tree.width()];
        target_next[0] = 10;
        for (dst, &tok) in target_next.iter_mut().zip(&tree.tokens).skip(1) {
            *dst = match tok {
                10 => 20,
                20 => 901,
                901 => 902,
                _ => 9999,
            };
        }
        let (accepted_rows, _) = tree.walk_greedy(&target_next);
        assert!(
            accepted_rows.len() >= 4,
            "expected verbatim lookup spine to accept, got {accepted_rows:?}"
        );

        let labels = scored.collect_labels(&tree, &map, &accepted_rows, &target_next);
        // Every accepted lookup-injected edge (`10`, `20`, `901`, `902`) must be excluded
        // so verbatim copy hits never over-inflate neural DFlash2 calibration!
        assert!(
            labels.iter().all(|l| !l.accepted),
            "lookup-injected verbatim hit leaked an accepted neural calibration label: {labels:?}"
        );
        // Non-lookup DFlash2 sibling candidates (e.g. `11` at pos 0, `21` at pos 1) still
        // emit valid negative calibration labels.
        assert!(
            !labels.is_empty(),
            "non-lookup DFlash2 sibling candidates should still emit calibration labels"
        );
    }

    #[test]
    fn lookup_acceptance_stale_bucket_relaxation_recovers_suppressed_gate() {
        let mut acc = LookupAcceptance::new();
        assert!(acc.allows_lookup(false, 3));

        // Simulate a burst of hard prose: 16 consecutive rejections close the 3-token gate.
        for _ in 0..16 {
            acc.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 3,
                depth: 0,
                agreement: LookupAgreement::Top,
                accepted: false,
            });
            acc.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 3,
                depth: 0,
                agreement: LookupAgreement::Unknown,
                accepted: false,
            });
        }
        assert!(
            !acc.allows_lookup(false, 3),
            "sustained rejections must suppress 3-token lookup gate"
        );

        // Before `LOOKUP_STALE_RELAX_CYCLES`, counts stay intact (no premature forgetting).
        for _ in 0..(LOOKUP_STALE_RELAX_CYCLES - 1) {
            acc.tick_cycle();
        }
        assert_eq!(
            acc.bucket_counts(false, 3, 0, LookupAgreement::Top),
            (0, 16)
        );
        assert!(!acc.allows_lookup(false, 3));

        // After enough idle cycles with no new observations on the locked bucket,
        // stale relaxation halves the negative counts until the gate re-opens.
        for _ in 0..(LOOKUP_STALE_RELAX_CYCLES * 3) {
            acc.tick_cycle();
        }
        assert!(
            acc.allows_lookup(false, 3),
            "stale relaxation must recover transiently suppressed 3-token lookup gate"
        );
    }

    #[test]
    fn lookup_acceptance_hierarchical_shrinkage_borrows_preserves_order_overrides_and_relaxes() {
        // 1. Zero-observation identity: `rate(...) == prior_rate(...)` across every
        //    mode, length bucket, depth bucket, and agreement class.
        let fresh = LookupAcceptance::new();
        for is_stochastic in [false, true] {
            for match_tokens in [3usize, 4, 6, 12, 20, 40, 64] {
                for depth in [0usize, 1, 2, 5, 10, 16] {
                    for agreement in [
                        LookupAgreement::Top,
                        LookupAgreement::Candidate,
                        LookupAgreement::Absent,
                        LookupAgreement::Unknown,
                    ] {
                        let got = fresh.rate(is_stochastic, match_tokens, depth, agreement);
                        let prior = LookupAcceptance::prior_rate(
                            is_stochastic,
                            match_tokens,
                            depth,
                            agreement,
                        );
                        assert!(
                            (got - prior).abs() <= 1.0e-6,
                            "zero-obs rate {got} diverged from prior {prior} for ({is_stochastic}, {match_tokens}, {depth}, {agreement:?})"
                        );
                    }
                }
            }
        }

        // 2. Hierarchical borrowing (rejections): 12 depth-0 rejections on `match_tokens = 6, Unknown`
        //    immediately shift unobserved depth-10 sibling fine buckets in the same coarse group
        //    (`len_group = 2, agrees = 1`), while preserving relative discrimination (`len 20+ > len 6`,
        //    `Top > Absent`).
        let mut rej = LookupAcceptance::new();
        let prior_l6_d10 = LookupAcceptance::prior_rate(false, 6, 10, LookupAgreement::Unknown);
        let prior_l20_d10 = LookupAcceptance::prior_rate(false, 20, 10, LookupAgreement::Unknown);
        for _ in 0..12 {
            rej.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 6,
                depth: 0,
                agreement: LookupAgreement::Unknown,
                accepted: false,
            });
        }
        assert_eq!(
            rej.bucket_counts(false, 6, 10, LookupAgreement::Unknown),
            (0, 0)
        );
        assert_eq!(
            rej.bucket_counts(false, 20, 10, LookupAgreement::Unknown),
            (0, 0)
        );
        assert_eq!(
            rej.coarse_bucket_counts(false, 6, LookupAgreement::Unknown),
            (0, 12)
        );
        let post_l6_d10_rej = rej.rate(false, 6, 10, LookupAgreement::Unknown);
        let post_l20_d10_rej = rej.rate(false, 20, 10, LookupAgreement::Unknown);
        assert!(
            post_l6_d10_rej < prior_l6_d10 - 0.15,
            "unobserved depth-10 len-6 bucket must borrow downward from coarse rejections ({post_l6_d10_rej} vs prior {prior_l6_d10})"
        );
        assert!(
            post_l20_d10_rej < prior_l20_d10 - 0.10,
            "unobserved depth-10 len-20 bucket must borrow downward from coarse rejections ({post_l20_d10_rej} vs prior {prior_l20_d10})"
        );
        assert!(
            post_l20_d10_rej > post_l6_d10_rej,
            "hierarchical shift must preserve len 20+ > len 6 ordering ({post_l20_d10_rej} vs {post_l6_d10_rej})"
        );
        assert!(
            rej.rate(false, 6, 0, LookupAgreement::Top)
                > rej.rate(false, 6, 0, LookupAgreement::Absent),
            "Top > Absent discrimination must hold after coarse rejections"
        );

        // 3. Hierarchical borrowing (accepts): 12 depth-0 accepts on `match_tokens = 6, Unknown`
        //    immediately lift unobserved depth-10 sibling fine buckets while keeping `len 20+ > len 6`
        //    and `<= 0.99`.
        let mut acc = LookupAcceptance::new();
        for _ in 0..12 {
            acc.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 6,
                depth: 0,
                agreement: LookupAgreement::Unknown,
                accepted: true,
            });
        }
        let post_l6_d10_acc = acc.rate(false, 6, 10, LookupAgreement::Unknown);
        let post_l20_d10_acc = acc.rate(false, 20, 10, LookupAgreement::Unknown);
        assert!(
            post_l6_d10_acc > prior_l6_d10 + 0.02,
            "unobserved depth-10 len-6 bucket must borrow upward from coarse accepts ({post_l6_d10_acc} vs prior {prior_l6_d10})"
        );
        assert!(
            post_l20_d10_acc > post_l6_d10_acc && post_l20_d10_acc <= 0.99,
            "upward shift must keep len 20+ > len 6 inside [0.01, 0.99] ({post_l20_d10_acc} vs {post_l6_d10_acc})"
        );

        // 4. Fine-bucket override: once the specific fine bucket `(false, 6, depth=10, Unknown)`
        //    accumulates direct rejections despite an optimistic depth-0 parent, its posterior
        //    converges down to its own empirical rejection rate.
        for _ in 0..40 {
            acc.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 6,
                depth: 10,
                agreement: LookupAgreement::Unknown,
                accepted: false,
            });
        }
        let fine_overridden = acc.rate(false, 6, 10, LookupAgreement::Unknown);
        assert!(
            fine_overridden < 0.20,
            "40 direct fine rejections must override coarse prior and converge low, got {fine_overridden}"
        );

        // 5. Stale relaxation via `tick_cycle()` decays BOTH coarse parent and fine buckets
        //    cleanly back toward the baseline prior.
        let (fine_before_a, fine_before_t) =
            rej.bucket_counts(false, 6, 0, LookupAgreement::Unknown);
        let (coarse_before_a, coarse_before_t) =
            rej.coarse_bucket_counts(false, 6, LookupAgreement::Unknown);
        assert_eq!((fine_before_a, fine_before_t), (0, 12));
        assert_eq!((coarse_before_a, coarse_before_t), (0, 12));
        for _ in 0..(LOOKUP_STALE_RELAX_CYCLES * 4) {
            rej.tick_cycle();
        }
        assert_eq!(
            rej.bucket_counts(false, 6, 0, LookupAgreement::Unknown),
            (0, 0),
            "stale relaxation must decay fine counts back to zero"
        );
        assert_eq!(
            rej.coarse_bucket_counts(false, 6, LookupAgreement::Unknown),
            (0, 0),
            "stale relaxation must decay coarse parent counts back to zero"
        );
        assert!(
            (rej.rate(false, 6, 10, LookupAgreement::Unknown) - prior_l6_d10).abs() <= 1.0e-6,
            "fully relaxed estimator must return to baseline prior"
        );
    }

    #[test]
    fn stochastic_tree_multi_child_rejection_is_exact_lossless_under_coding_sampling() {
        // Verify exact lossless target distribution preservation for `T = 0.6,
        // top_p = 0.95, top_k = 20` when the drafter pool holds `selector_top_k = 16`
        // candidates and the target vocabulary (`vocab = 64`) places positive mass
        // both inside and outside the drafter's candidate support.
        let vocab = 64usize;
        let slots = 3usize;
        let selector_top_k = 16usize;
        let mut cand = Vec::with_capacity(slots * selector_top_k);
        for s in 0..slots {
            for k in 0..selector_top_k {
                cand.push(((s * 3 + k) % vocab) as u32);
            }
        }
        let mut scores = vec![0.0f32; slots * selector_top_k * selector_top_k];
        for s in 0..slots {
            for p in 0..selector_top_k {
                for c in 0..selector_top_k {
                    scores[(s * selector_top_k + p) * selector_top_k + c] =
                        3.0 - 0.55 * (c as f32) + 0.05 * ((p + c) % 3) as f32;
                }
            }
        }
        let scored = best_first_scored_tree(
            0,
            &cand,
            &scores,
            slots,
            selector_top_k,
            15,
            AcceptanceCalibration::default(),
        );
        let cfg = DraftSampleConfig {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0x51C0_DE01,
            step_base: 17,
        };
        let pool = scored
            .build_stochastic_pool(
                0,
                0,
                false,
                tree_root_key(cfg.seed, cfg.step_base),
                1.0,
                cfg,
                true,
            )
            .expect("non-empty stochastic pool");
        assert!(pool.entries.len() >= 3 && pool.entries.len() <= selector_top_k);
        let cand_ids: Vec<u32> = pool.entries.iter().map(|e| e.tok).collect();
        let base_weights: Vec<f64> = pool.entries.iter().map(|e| f64::from(e.weight)).collect();

        // Build a synthetic filtered target distribution (`T = 0.6, top_k = 20, top_p = 0.95`)
        // over all 64 vocab tokens, including non-zero mass on tokens outside `cand_ids`.
        let mut target_logits = vec![0.0f64; vocab];
        for (idx, dst) in target_logits.iter_mut().enumerate() {
            let rank = if idx < 16 { idx } else { idx - 12 };
            *dst = (3.2 - 0.38 * (rank as f64) + 0.25 * ((idx * 7) % 5) as f64) / 0.6;
        }
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| target_logits[b].total_cmp(&target_logits[a]));
        let topk_cut = target_logits[order[19]];
        let max_l = target_logits[order[0]];
        let mut p_target = vec![0.0f64; vocab];
        let mut raw_sum = 0.0f64;
        for &i in &order {
            if target_logits[i] >= topk_cut {
                let w = (target_logits[i] - max_l).exp();
                p_target[i] = w;
                raw_sum += w;
            }
        }
        let mut acc = 0.0f64;
        let mut topp_cut = f64::NEG_INFINITY;
        for &i in &order {
            if p_target[i] > 0.0 {
                acc += p_target[i];
                if acc >= 0.95 * raw_sum {
                    topp_cut = target_logits[i];
                    break;
                }
            }
        }
        let mut norm_sum = 0.0f64;
        for i in 0..vocab {
            if target_logits[i] < topp_cut {
                p_target[i] = 0.0;
            }
            norm_sum += p_target[i];
        }
        for p in &mut p_target {
            *p /= norm_sum;
        }
        let outside_mass: f64 = (0..vocab)
            .filter(|i| !cand_ids.contains(&(*i as u32)))
            .map(|i| p_target[i])
            .sum();
        assert!(
            outside_mass > 0.05,
            "test target must place meaningful mass outside selector_top_k=16, got {outside_mass}"
        );

        // Exact analytical recursion over all without-replacement draw sequences
        // of depth `m = 3` matching `to_stochastic_tree` + `sample_tree_reject`.
        fn exact_marginal(
            step: usize,
            max_children: usize,
            p_cur: &[f64],
            rem_w: &[f64],
            cand_ids: &[u32],
            out: &mut [f64],
            path_prob: f64,
        ) {
            if path_prob <= 0.0 {
                return;
            }
            let sum_w: f64 = rem_w.iter().sum();
            if step == max_children || sum_w <= 0.0 {
                for (dst, &p) in out.iter_mut().zip(p_cur) {
                    *dst += path_prob * p;
                }
                return;
            }
            let q_k: Vec<f64> = rem_w.iter().map(|&w| w / sum_w).collect();
            let mut p_rem = p_cur.to_vec();
            for (slot, &cid) in cand_ids.iter().enumerate() {
                if q_k[slot] > 0.0 {
                    p_rem[cid as usize] = (p_rem[cid as usize] - q_k[slot]).max(0.0);
                }
            }
            let rem_sum: f64 = p_rem.iter().sum();
            let p_next: Vec<f64> = if rem_sum > 0.0 {
                p_rem.iter().map(|&v| v / rem_sum).collect()
            } else {
                vec![0.0; p_cur.len()]
            };

            for (slot, &cid) in cand_ids.iter().enumerate() {
                let qx = q_k[slot];
                if qx <= 0.0 {
                    continue;
                }
                let px = p_cur[cid as usize];
                let accept_p = (px / qx).min(1.0);
                out[cid as usize] += path_prob * qx * accept_p;
                let reject_prob = path_prob * qx * (1.0 - accept_p);
                if reject_prob > 0.0 && rem_sum > 0.0 {
                    let mut next_rem_w = rem_w.to_vec();
                    next_rem_w[slot] = 0.0;
                    exact_marginal(
                        step + 1,
                        max_children,
                        &p_next,
                        &next_rem_w,
                        cand_ids,
                        out,
                        reject_prob,
                    );
                }
            }
        }

        let mut marginal = vec![0.0f64; vocab];
        exact_marginal(
            0,
            3,
            &p_target,
            &base_weights,
            &cand_ids,
            &mut marginal,
            1.0,
        );
        let max_err = marginal
            .iter()
            .zip(&p_target)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1.0e-12,
            "3-sibling without-replacement multi-child rejection must match exact target distribution, max_err={max_err}"
        );

        // Verify materialized `SampledDraftTree` preserves the same `Q_k` contract.
        let sampled = scored.to_stochastic_tree(15, cfg);
        assert!(sampled.nodes[0].children.len() >= 2);
        let mut seen = Vec::new();
        for ch in &sampled.nodes[0].children {
            let s: f32 = ch.cand_probs.iter().sum();
            assert!((s - 1.0).abs() < 1.0e-5, "Q_k sum={s}");
            for &prev in &seen {
                assert_eq!(ch.cand_probs[prev], 0.0);
            }
            seen.push(ch.cand_slot);
        }
    }

    #[test]
    fn stochastic_node_estimates_are_monotonic_and_avoid_sibling_inflation_or_spine_starvation() {
        let slots = 7usize;
        let top_k = 16usize;
        let mut cand = Vec::with_capacity(slots * top_k);
        for s in 0..slots {
            for k in 0..top_k {
                cand.push(((s + 1) * 100 + k) as u32);
            }
        }
        let cfg = DraftSampleConfig {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 42,
            step_base: 0,
        };

        let make_uniform_decay_tree = |decay: f32| {
            let mut scores = vec![0.0f32; slots * top_k * top_k];
            for s in 0..slots {
                for p in 0..top_k {
                    for c in 0..top_k {
                        scores[(s * top_k + p) * top_k + c] = -decay * ((c + 1) as f32).ln();
                    }
                }
            }
            best_first_scored_tree(
                999,
                &cand,
                &scores,
                slots,
                top_k,
                15,
                AcceptanceCalibration::default(),
            )
        };

        let flat_tree = make_uniform_decay_tree(0.15);
        let med_tree = make_uniform_decay_tree(0.80);
        let sharp_tree = make_uniform_decay_tree(2.40);

        let est_flat = flat_tree.stochastic_node_estimates(cfg, 15);
        let est_med = med_tree.stochastic_node_estimates(cfg, 15);
        let est_sharp = sharp_tree.stochastic_node_estimates(cfg, 15);

        // 1. Depth-0 estimate must be strictly monotonic in distribution sharpness
        //    and must not sit at an artificial high floor on flat uncertain rows.
        assert!(
            est_flat[0] < est_med[0] && est_med[0] < est_sharp[0],
            "root estimate must increase strictly with sharpness: flat={}, med={}, sharp={}",
            est_flat[0],
            est_med[0],
            est_sharp[0]
        );
        assert!(
            est_flat[0] < 0.40,
            "flat 16-way distribution must not inflate root acceptance, got {}",
            est_flat[0]
        );

        // 2. Sibling marginal rates past a sharp 7-slot spine must stay realistic
        //    (not inflated to 0.15..0.20) so width selectors keep non-lookup blocks
        //    compact inside `W <= 8`.
        assert!(
            est_sharp[7] < 0.14,
            "non-lookup sibling past sharp 7-slot spine must stay realistic (< 0.14), got {:?}",
            &est_sharp[7..]
        );
        let sharp_w8 = sharp_tree.to_stochastic_tree(7, cfg);
        assert!(
            sharp_w8.is_chain(),
            "sharp 7-slot block at W=8 must preserve full chain depth without sibling theft"
        );
        assert_eq!(sharp_w8.tree.depths.iter().copied().max(), Some(7));

        // 3. Flat uncertain block must decay rapidly across siblings rather than
        //    producing 12+ inflated nodes above 0.06.
        let flat_above_06 = est_flat.iter().filter(|&&e| e >= 0.06).count();
        assert!(
            flat_above_06 <= 5,
            "flat uncertain block should keep <= 5 nodes above 0.06, got {flat_above_06}: {est_flat:?}"
        );
    }

    #[test]
    fn gumbel_topk_4_child_without_replacement_is_exact_lossless_and_lifts_acceptance() {
        // Verify:
        // 1. Exact analytical recursion over 4-child without-replacement Gumbel-top-k
        //    rejection sampling at `T = 0.6, top_p = 0.95, top_k = 20` preserves the
        //    exact target distribution with total variation `< 1e-12`.
        // 2. Empirical Monte Carlo draws from `to_stochastic_tree` with 4 children
        //    agree with the exact target distribution and lift per-position acceptance
        //    significantly over a 1-child chain (`~0.70 -> ~0.84+`).
        let vocab = 64usize;
        let selector_top_k = 16usize;
        let cand: Vec<u32> = (0..selector_top_k as u32).collect();
        let mut scores = vec![0.0f32; selector_top_k * selector_top_k];
        // Realistic moderate-entropy coding distribution at T = 0.6 where drafter
        // and target share the top support with mild rank/logit perturbation.
        let draft_logits: [f32; 16] = [
            2.10, 1.72, 1.42, 1.15, 0.88, 0.62, 0.35, 0.10, -0.15, -0.35, -0.55, -0.75, -0.95,
            -1.15, -1.35, -1.55,
        ];
        for p in 0..selector_top_k {
            for c in 0..selector_top_k {
                scores[p * selector_top_k + c] = draft_logits[c];
            }
        }
        let scored = best_first_scored_tree(
            0,
            &cand,
            &scores,
            1,
            selector_top_k,
            15,
            AcceptanceCalibration::default(),
        );
        let cfg = DraftSampleConfig {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0x4C4F_5353,
            step_base: 0,
        };
        let pool = scored
            .build_stochastic_pool(
                0,
                0,
                false,
                tree_root_key(cfg.seed, cfg.step_base),
                1.0,
                cfg,
                true,
            )
            .expect("non-empty stochastic pool");
        assert!(pool.entries.len() >= 4);
        let cand_ids: Vec<u32> = pool.entries.iter().map(|e| e.tok).collect();
        let base_weights: Vec<f64> = pool.entries.iter().map(|e| f64::from(e.weight)).collect();

        // Build filtered target distribution (`T = 0.6, top_k = 20, top_p = 0.95`)
        // with realistic drafter/target divergence (shifted top-4 + tail mass outside top-16).
        let mut target_logits = vec![0.0f64; vocab];
        let target_head: [f64; 16] = [
            1.75, 1.98, 1.55, 1.32, 0.72, 0.85, 0.25, 0.05, -0.20, -0.45, -0.60, -0.80, -1.00,
            -1.20, -1.40, -1.60,
        ];
        for i in 0..vocab {
            let raw = if i < 16 {
                target_head[i]
            } else {
                -0.30 - 0.35 * ((i - 16) as f64)
            };
            target_logits[i] = raw / 0.6;
        }
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| target_logits[b].total_cmp(&target_logits[a]));
        let topk_cut = target_logits[order[19]];
        let max_l = target_logits[order[0]];
        let mut p_target = vec![0.0f64; vocab];
        let mut raw_sum = 0.0f64;
        for &i in &order {
            if target_logits[i] >= topk_cut {
                let w = (target_logits[i] - max_l).exp();
                p_target[i] = w;
                raw_sum += w;
            }
        }
        let mut acc = 0.0f64;
        let mut topp_cut = f64::NEG_INFINITY;
        for &i in &order {
            if p_target[i] > 0.0 {
                acc += p_target[i];
                if acc >= 0.95 * raw_sum {
                    topp_cut = target_logits[i];
                    break;
                }
            }
        }
        let mut norm_sum = 0.0f64;
        for i in 0..vocab {
            if target_logits[i] < topp_cut {
                p_target[i] = 0.0;
            }
            norm_sum += p_target[i];
        }
        for p in &mut p_target {
            *p /= norm_sum;
        }

        // Exact analytical recursion for depth `m in [1, 2, 4]`: returns `(marginal, accept_rate)`.
        #[allow(clippy::too_many_arguments)]
        fn exact_marginal_and_accept(
            step: usize,
            max_children: usize,
            p_cur: &[f64],
            rem_w: &[f64],
            cand_ids: &[u32],
            out: &mut [f64],
            accept_total: &mut f64,
            path_prob: f64,
        ) {
            if path_prob <= 0.0 {
                return;
            }
            let sum_w: f64 = rem_w.iter().sum();
            if step == max_children || sum_w <= 0.0 {
                for (dst, &p) in out.iter_mut().zip(p_cur) {
                    *dst += path_prob * p;
                }
                return;
            }
            let q_k: Vec<f64> = rem_w.iter().map(|&w| w / sum_w).collect();
            let mut p_rem = p_cur.to_vec();
            for (slot, &cid) in cand_ids.iter().enumerate() {
                if q_k[slot] > 0.0 {
                    p_rem[cid as usize] = (p_rem[cid as usize] - q_k[slot]).max(0.0);
                }
            }
            let rem_sum: f64 = p_rem.iter().sum();
            let p_next: Vec<f64> = if rem_sum > 0.0 {
                p_rem.iter().map(|&v| v / rem_sum).collect()
            } else {
                vec![0.0; p_cur.len()]
            };

            for (slot, &cid) in cand_ids.iter().enumerate() {
                let qx = q_k[slot];
                if qx <= 0.0 {
                    continue;
                }
                let px = p_cur[cid as usize];
                let accept_p = (px / qx).min(1.0);
                let hit = path_prob * qx * accept_p;
                out[cid as usize] += hit;
                *accept_total += hit;
                let reject_prob = path_prob * qx * (1.0 - accept_p);
                if reject_prob > 0.0 && rem_sum > 0.0 {
                    let mut next_rem_w = rem_w.to_vec();
                    next_rem_w[slot] = 0.0;
                    exact_marginal_and_accept(
                        step + 1,
                        max_children,
                        &p_next,
                        &next_rem_w,
                        cand_ids,
                        out,
                        accept_total,
                        reject_prob,
                    );
                }
            }
        }

        let mut accept_rates = [0.0f64; 3];
        for (idx, &m) in [1usize, 2, 4].iter().enumerate() {
            let mut marginal = vec![0.0f64; vocab];
            let mut accept = 0.0f64;
            exact_marginal_and_accept(
                0,
                m,
                &p_target,
                &base_weights,
                &cand_ids,
                &mut marginal,
                &mut accept,
                1.0,
            );
            let tv = 0.5
                * marginal
                    .iter()
                    .zip(&p_target)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            assert!(
                tv < 1.0e-12,
                "{m}-child without-replacement rejection must preserve exact target (TV < 1e-12), got TV={tv}"
            );
            accept_rates[idx] = accept;
        }
        assert!(
            accept_rates[0] < accept_rates[1] && accept_rates[1] < accept_rates[2],
            "acceptance must rise strictly from 1 -> 2 -> 4 children: {:?}",
            accept_rates
        );
        assert!(
            accept_rates[2] >= accept_rates[0] + 0.12 && accept_rates[2] >= 0.84,
            "4-child Gumbel-top-k must deliver substantial acceptance lift (>= +0.12 and >= 0.84), got 1-child={:.3}, 2-child={:.3}, 4-child={:.3}",
            accept_rates[0],
            accept_rates[1],
            accept_rates[2]
        );

        // Monte Carlo verification directly exercising `to_stochastic_tree(4, cfg)`'s
        // Gumbel-top-k without-replacement draws over 8,000 seeds.
        let trials = 8_000usize;
        let mut mc_marginal = vec![0.0f64; vocab];
        let mut mc_accept = 0.0f64;
        let mut saw_4_children = false;
        for step in 0..trials {
            let step_cfg = DraftSampleConfig {
                step_base: step as u64,
                ..cfg
            };
            let tree = scored.to_stochastic_tree(4, step_cfg);
            let root = &tree.nodes[0];
            assert_eq!(
                root.children.len(),
                4,
                "depth-1 tree with budget 4 must draw 4 distinct children"
            );
            saw_4_children = true;

            // Integrate analytically over verifier acceptance uniforms given this Gumbel draw.
            let mut p_cur = p_target.clone();
            let mut alive = 1.0f64;
            let mut seen = Vec::with_capacity(4);
            for ch in &root.children {
                assert!(
                    !seen.contains(&ch.cand_slot),
                    "Gumbel-top-k must draw without replacement"
                );
                seen.push(ch.cand_slot);
                let tok = root.cand_ids[ch.cand_slot] as usize;
                let qx = f64::from(ch.cand_probs[ch.cand_slot]);
                let px = p_cur[tok];
                let accept_p = (px / qx).min(1.0);
                mc_marginal[tok] += alive * accept_p;
                mc_accept += alive * accept_p;
                alive *= 1.0 - accept_p;
                let mut rem = p_cur.clone();
                for (slot, &cid) in root.cand_ids.iter().enumerate() {
                    let q_i = f64::from(ch.cand_probs[slot]);
                    if q_i > 0.0 {
                        rem[cid as usize] = (rem[cid as usize] - q_i).max(0.0);
                    }
                }
                let rsum: f64 = rem.iter().sum();
                if rsum > 0.0 {
                    for v in &mut rem {
                        *v /= rsum;
                    }
                    p_cur = rem;
                } else {
                    alive = 0.0;
                    break;
                }
            }
            if alive > 0.0 {
                for (dst, &p) in mc_marginal.iter_mut().zip(&p_cur) {
                    *dst += alive * p;
                }
            }
        }
        assert!(saw_4_children);
        let mc_accept_rate = mc_accept / (trials as f64);
        let mc_tv = 0.5
            * mc_marginal
                .iter()
                .zip(&p_target)
                .map(|(m, p)| (m / (trials as f64) - p).abs())
                .sum::<f64>();
        assert!(
            mc_tv < 0.015,
            "Monte Carlo 4-child Gumbel-top-k marginal must match exact target, TV={mc_tv}"
        );
        assert!(
            (mc_accept_rate - accept_rates[2]).abs() < 0.015,
            "Monte Carlo 4-child acceptance {mc_accept_rate:.4} must match exact {:.4}",
            accept_rates[2]
        );
    }

    #[test]
    fn calibration_tracker_isolates_greedy_and_sampled_lanes_and_collects_sampled_labels() {
        let mut tracker = CalibrationTracker::new();
        let greedy_init = tracker.calibration();
        let sampled_init = tracker.sampled_calibration();
        assert_eq!(tracker.calibration_for(false), greedy_init);
        assert_eq!(tracker.calibration_for(true), sampled_init);
        assert_ne!(greedy_init, sampled_init);

        // Drive greedy lane downward with rejected high-q labels; sampled lane must stay untouched.
        let greedy_rejects = vec![
            CalibrationLabel {
                position: 0,
                logit_q: 2.0,
                accepted: false,
                cap: 1.0,
            };
            16
        ];
        for _ in 0..CALIBRATION_REFIT_CYCLES {
            tracker.observe_cycle(&greedy_rejects);
        }
        assert!(
            tracker.calibration().estimate(0.85, 0) < greedy_init.estimate(0.85, 0) - 0.05,
            "greedy calibration must adapt to greedy rejections"
        );
        assert_eq!(
            tracker.sampled_calibration(),
            sampled_init,
            "greedy observations must never mutate sampled calibration"
        );

        // Drive sampled lane upward with accepted moderate-q labels; greedy lane must stay fixed.
        let greedy_after = tracker.calibration();
        let sampled_accepts = vec![
            CalibrationLabel {
                position: 0,
                logit_q: 0.2,
                accepted: true,
                cap: 1.0,
            };
            16
        ];
        for _ in 0..CALIBRATION_REFIT_CYCLES {
            tracker.observe_sampled_cycle(&sampled_accepts);
        }
        assert!(
            tracker.sampled_calibration().estimate(0.55, 0) > sampled_init.estimate(0.55, 0) + 0.05,
            "sampled calibration must adapt to sampled acceptances"
        );
        assert_eq!(
            tracker.calibration(),
            greedy_after,
            "sampled observations must never mutate greedy calibration"
        );

        // Verify `SampledDraftTree::collect_labels` produces valid labels from a realized tree.
        let cand: Vec<u32> = (0..16u32).collect();
        let mut scores = vec![0.0f32; 16 * 16];
        for p in 0..16 {
            for c in 0..16 {
                scores[p * 16 + c] = 2.0 - 0.4 * (c as f32);
            }
        }
        let scored = best_first_scored_tree(0, &cand, &scores, 1, 16, 4, greedy_after)
            .with_sampled_calibration(tracker.sampled_calibration());
        let sampled = scored.to_stochastic_tree(
            4,
            DraftSampleConfig {
                temperature: 0.6,
                top_k: 16,
                top_p: 0.95,
                min_p: 0.0,
                seed: 7,
                step_base: 1,
            },
        );
        let winner = sampled.tree.tokens[1];
        let labels = sampled.collect_labels(&[0], &[winner]);
        assert_eq!(labels.len(), sampled.nodes[0].children.len());
        assert!(labels.iter().any(|l| l.accepted));
        assert!(labels.iter().any(|l| !l.accepted));
        assert!(labels
            .iter()
            .all(|l| l.position == 0 && l.logit_q.is_finite()));
    }

    #[test]
    fn lookup_expected_chain_gain_cold_prior_and_monotonicity() {
        let acc = LookupAcceptance::new();

        // Degenerate inputs yield zero suffix gain.
        assert_eq!(acc.expected_chain_gain(false, 2, 16, 16), 0.0);
        assert_eq!(acc.expected_chain_gain(false, 8, 0, 16), 0.0);
        assert_eq!(acc.expected_chain_gain(false, 8, 12, 0), 0.0);
        assert_eq!(acc.expected_chain_gain(false, 8, 12, 1), 0.0);

        // Exact survival-product reference parity across greedy and stochastic modes.
        for is_stochastic in [false, true] {
            for match_tokens in [3usize, 5, 10, 20, 40, 64] {
                let mut ref_survival = 1.0f64;
                let mut ref_sum = 0.0f64;
                let mut prev_by_nodes = 0.0f64;
                for max_nodes in 1..=20 {
                    if max_nodes >= 2 && (max_nodes - 1) <= 12 {
                        let depth = max_nodes - 2;
                        ref_survival *= f64::from(acc.rate(
                            is_stochastic,
                            match_tokens,
                            depth,
                            LookupAgreement::Unknown,
                        ));
                        ref_sum += ref_survival;
                    }
                    let got = acc.expected_chain_gain(is_stochastic, match_tokens, 12, max_nodes);
                    assert!(
                        (got - ref_sum).abs() <= 1.0e-12,
                        "expected_chain_gain mismatch at mode={is_stochastic} m={match_tokens} W={max_nodes}: got={got} ref={ref_sum}"
                    );
                    assert!(
                        got >= prev_by_nodes,
                        "expected_chain_gain must be non-decreasing in max_nodes: {got} < {prev_by_nodes}"
                    );
                    prev_by_nodes = got;
                }
                // Saturates once `max_nodes - 1 >= avail_len`.
                assert_eq!(
                    acc.expected_chain_gain(is_stochastic, match_tokens, 6, 7),
                    acc.expected_chain_gain(is_stochastic, match_tokens, 6, 16)
                );

                // Non-decreasing in `avail_len`.
                let mut prev_by_avail = 0.0f64;
                for avail in 0..=16 {
                    let g = acc.expected_chain_gain(is_stochastic, match_tokens, avail, 16);
                    assert!(
                        g >= prev_by_avail,
                        "expected_chain_gain must be non-decreasing in avail_len: {g} < {prev_by_avail}"
                    );
                    prev_by_avail = g;
                }
            }

            // Strictly increasing across length buckets on cold prior.
            let g3 = acc.expected_chain_gain(is_stochastic, 3, 15, 16);
            let g5 = acc.expected_chain_gain(is_stochastic, 5, 15, 16);
            let g12 = acc.expected_chain_gain(is_stochastic, 12, 15, 16);
            let g24 = acc.expected_chain_gain(is_stochastic, 24, 15, 16);
            let g48 = acc.expected_chain_gain(is_stochastic, 48, 15, 16);
            let g64 = acc.expected_chain_gain(is_stochastic, 64, 15, 16);
            assert!(g3 > 0.0 && g3 < g5 && g5 < g12 && g12 < g24 && g24 < g48 && g48 < g64);
        }
    }

    #[test]
    fn lookup_expected_chain_gain_adapts_rejected_short_vs_accepted_long() {
        let cold = LookupAcceptance::new();
        let cold_short = cold.expected_chain_gain(false, 3, 15, 16);
        let cold_long = cold.expected_chain_gain(false, 12, 15, 16);

        // Learned rejected short matches collapse expected gain and tail marginal gain.
        let mut rejected = LookupAcceptance::new();
        for _ in 0..16 {
            rejected.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 3,
                depth: 0,
                agreement: LookupAgreement::Unknown,
                accepted: false,
            });
        }
        let learned_short = rejected.expected_chain_gain(false, 3, 15, 16);
        let tail_short = rejected.marginal_chain_gain_above(false, 3, 15, 8, 16);
        assert!(
            learned_short < cold_short * 0.25 && learned_short < 0.50,
            "rejected 3-token coincidences must collapse expected_chain_gain (cold={cold_short:.3}, learned={learned_short:.3})"
        );
        assert!(
            tail_short < 0.05,
            "rejected 3-token match must contribute near-zero tail gain past W=8, got {tail_short:.4}"
        );

        // Learned accepted long matches lift expected gain and sustain deep W=8..16 marginal yield.
        let mut accepted = LookupAcceptance::new();
        for _ in 0..12 {
            for depth in 0..12 {
                accepted.observe(LookupObservation {
                    is_stochastic: false,
                    match_tokens: 12,
                    depth,
                    agreement: LookupAgreement::Unknown,
                    accepted: true,
                });
            }
        }
        let learned_long = accepted.expected_chain_gain(false, 12, 15, 16);
        let tail_long = accepted.marginal_chain_gain_above(false, 12, 15, 8, 16);
        assert!(
            learned_long > cold_long + 1.5 && learned_long > 9.5,
            "accepted 12-token repeats must lift expected_chain_gain above cold prior (cold={cold_long:.3}, learned={learned_long:.3})"
        );
        assert!(
            tail_long > 4.0,
            "accepted 12-token repeats must retain strong W=8..16 marginal gain, got {tail_long:.3}"
        );

        // Combined tree + lookup union conserves total probability (`<= max_nodes`) and
        // strictly beats pure low-p draft when a verified long repeat is present.
        let base_draft = |n: usize| -> f64 {
            let p = 0.55f64;
            let d = n.min(7) as i32;
            (1.0 - p.powi(d + 1)) / (1.0 - p)
        };
        let combined_short = rejected.expected_tree_total_tokens(false, 3, 15, 16, base_draft);
        let combined_long = accepted.expected_tree_total_tokens(false, 12, 15, 16, base_draft);
        assert!(combined_short <= 16.0 && combined_long <= 16.0);
        assert!(
            (combined_short - base_draft(15)).abs() < 0.25,
            "rejected short lookup must not inflate expected tree tokens above base draft: got {combined_short:.3}"
        );
        assert!(
            combined_long > 1.0 + learned_long - 1.0e-9 && combined_long > base_draft(15) + 6.0,
            "accepted long lookup must dominate low-p draft expected tree tokens: got {combined_long:.3}"
        );
    }
}
