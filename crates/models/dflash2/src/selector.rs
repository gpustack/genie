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

/// Prior logistic slope mapping `logit(q)` to `logit(p)` for DFlash2 tree steps.
pub const DEFAULT_CALIBRATION_SLOPE: f32 = 0.95;

/// Per-position prior logistic intercepts (`logit(p) = slope * logit(q) + intercepts[pos]`).
pub const DEFAULT_CALIBRATION_INTERCEPTS: [f32; CALIBRATION_POSITIONS] =
    [0.0, -0.08, -0.15, -0.20, -0.24, -0.28, -0.30];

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

/// Online ring buffer and damped-Newton MAP refitter for [`AcceptanceCalibration`].
#[derive(Debug, Clone)]
pub struct CalibrationTracker {
    current: AcceptanceCalibration,
    labels: Vec<CalibrationLabel>,
    cursor: usize,
    cycles: u64,
}

impl Default for CalibrationTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CalibrationTracker {
    /// Initialize with [`AcceptanceCalibration::default`].
    pub fn new() -> Self {
        Self {
            current: AcceptanceCalibration::default(),
            labels: Vec::new(),
            cursor: 0,
            cycles: 0,
        }
    }

    /// Current calibrated acceptance parameters.
    pub fn calibration(&self) -> AcceptanceCalibration {
        self.current
    }

    /// Record a completed verification cycle's labels and refit every 64 cycles.
    pub fn observe_cycle(&mut self, cycle_labels: &[CalibrationLabel]) {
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
            self.current = fit_acceptance_calibration(&ordered, self.current);
        }
    }
}

/// Maximum a posteriori logistic fit regularized toward [`AcceptanceCalibration::default`].
pub fn fit_acceptance_calibration(
    labels: &[CalibrationLabel],
    start: AcceptanceCalibration,
) -> AcceptanceCalibration {
    const PARAMS: usize = 1 + CALIBRATION_POSITIONS;
    let prior_cal = AcceptanceCalibration::default();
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

/// Best-first calibrated candidate tree in expansion order, supporting O(W)
/// prefix pruning to any allocated per-lane verify budget `0..=max_drafted()`.
#[derive(Debug, Clone)]
pub struct ScoredDraftTree {
    raw_tokens: Vec<u32>,
    raw_parent: Vec<i32>,
    raw_depths: Vec<u32>,
    raw_estimates: Vec<f32>,
    raw_probs: Vec<f32>,
    raw_caps: Vec<f32>,
}

impl ScoredDraftTree {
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
            if raw_idx >= self.raw_probs.len() {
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
}

/// Variable-length suffix-lookup continuation chain paired with a DFlash2 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupChain<'a> {
    /// Matched suffix length (`3..=64` tokens, including the current anchor).
    pub match_tokens: usize,
    /// Continuation tokens following the matched earlier occurrence.
    pub proposals: &'a [u32],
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

/// Look up the prior conditional acceptance probability for a suffix-lookup
/// proposal given `match_tokens`, 0-based proposal `depth`, and `agreement`.
#[inline]
pub fn lookup_prior_rate(match_tokens: usize, depth: usize, agreement: LookupAgreement) -> f32 {
    if match_tokens < 3 {
        return 0.0;
    }
    let len_bucket = match match_tokens {
        3 => 0,
        4..=7 => 1,
        8..=15 => 2,
        16..=31 => 3,
        32..=63 => 4,
        _ => 5,
    };
    let depth_bucket = match depth {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        _ => 5,
    };
    LOOKUP_ACCEPTANCE_PRIOR[len_bucket][depth_bucket][agreement as usize]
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
    if max_nodes == 0 || ((slots == 0 || top_k == 0) && valid_lookup.is_none()) {
        return ScoredDraftTree {
            raw_tokens: vec![anchor],
            raw_parent: vec![-1],
            raw_depths: vec![0],
            raw_estimates: vec![1.0],
            raw_probs: vec![1.0],
            raw_caps: vec![1.0],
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

    raw_tokens.push(anchor);
    raw_parent.push(-1);
    raw_depths.push(0);
    raw_children.push(Vec::new());
    raw_estimates.push(1.0);
    raw_probs.push(1.0);
    raw_caps.push(1.0);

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
                let raw_p = calibration.estimate(q, slot);
                let draft_rate = if q < 0.10 { raw_p.min(q * 1.2) } else { raw_p };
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
                let r_lookup = lookup_prior_rate(match_tokens, slot, agreement);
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
            let own = lookup_prior_rate(match_tokens, slot, agreement).clamp(0.0, 1.0);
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

    ScoredDraftTree {
        raw_tokens,
        raw_parent,
        raw_depths,
        raw_estimates,
        raw_probs,
        raw_caps,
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
            Some(LookupChain {
                match_tokens: 20,
                proposals: &lookup_props,
            }),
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
        for r in 0..tree.width() {
            let sum_children: f32 = tree.children[r]
                .iter()
                .map(|&c| scored.raw_estimates[map[c]])
                .sum();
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
            Some(LookupChain {
                match_tokens: 4,
                proposals: &[10],
            }),
        );
        assert!(short_lookup.max_drafted() >= 3);
    }
}
