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

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::mem::size_of;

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

/// Default trailing token window indexed by [`LookupIndex`] (`128K` tokens).
///
/// Covers full `128K` agentic coding sessions (including early read-in source
/// files) while keeping per-request SAM heap strictly bounded (`~10–20 MiB`
/// typical, accounted in UMA planning) on `256K`–`1M`+ prompts.
pub const DEFAULT_LOOKUP_WINDOW_TOKENS: usize = 131_072;

const MIN_COMPACTION_SLACK_TOKENS: usize = 1024;
const SAM_NO_STATE: u32 = u32::MAX;
const SAM_NO_POS: u32 = u32::MAX;
const SMALL_TRANSITION_LIMIT: usize = 16;

#[derive(Debug, Default, Clone, Copy)]
struct BuildU32Hasher;

struct U32Hasher(u64);

impl BuildHasher for BuildU32Hasher {
    type Hasher = U32Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        U32Hasher(0)
    }
}

impl Hasher for U32Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                .wrapping_add(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// Compact out-edge storage for Suffix Automaton states.
///
/// Over 90% of SAM states have out-degree `<= 2`, which stays inline with zero
/// heap allocations; moderate fanout (`3..=16`) uses a sorted `Vec`; only high
/// out-degree hubs (e.g. root or common punctuation) allocate a `HashMap`.
// Box `Small`/`Large` so `size_of::<Transitions>()` stays 24 bytes instead of
// inflating all ~200K–262K inline `SamState` entries to `HashMap`'s 48-byte layout.
#[allow(clippy::box_collection)]
#[derive(Debug, Clone)]
enum Transitions {
    Empty,
    One(u32, u32),
    Two([(u32, u32); 2]),
    Small(Box<Vec<(u32, u32)>>),
    Large(Box<HashMap<u32, u32, BuildU32Hasher>>),
}

impl Transitions {
    #[inline]
    fn get(&self, key: u32) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::One(k, v) => (*k == key).then_some(*v),
            Self::Two([(k0, v0), (k1, v1)]) => {
                if *k0 == key {
                    Some(*v0)
                } else if *k1 == key {
                    Some(*v1)
                } else {
                    None
                }
            }
            Self::Small(vec) => vec
                .binary_search_by_key(&key, |&(k, _)| k)
                .ok()
                .map(|idx| vec[idx].1),
            Self::Large(map) => map.get(&key).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, key: u32, val: u32) {
        match self {
            Self::Empty => *self = Self::One(key, val),
            Self::One(k0, v0) => {
                if *k0 == key {
                    *v0 = val;
                } else if key < *k0 {
                    *self = Self::Two([(key, val), (*k0, *v0)]);
                } else {
                    *self = Self::Two([(*k0, *v0), (key, val)]);
                }
            }
            Self::Two([(k0, v0), (k1, v1)]) => {
                if *k0 == key {
                    *v0 = val;
                } else if *k1 == key {
                    *v1 = val;
                } else {
                    let mut v = Vec::with_capacity(4);
                    if key < *k0 {
                        v.push((key, val));
                        v.push((*k0, *v0));
                        v.push((*k1, *v1));
                    } else if key < *k1 {
                        v.push((*k0, *v0));
                        v.push((key, val));
                        v.push((*k1, *v1));
                    } else {
                        v.push((*k0, *v0));
                        v.push((*k1, *v1));
                        v.push((key, val));
                    }
                    *self = Self::Small(Box::new(v));
                }
            }
            Self::Small(vec) => match vec.binary_search_by_key(&key, |&(k, _)| k) {
                Ok(idx) => vec[idx].1 = val,
                Err(idx) => {
                    if vec.len() < SMALL_TRANSITION_LIMIT {
                        vec.insert(idx, (key, val));
                    } else {
                        let mut map =
                            HashMap::with_capacity_and_hasher(vec.len() * 2, BuildU32Hasher);
                        for &(k, v) in vec.iter() {
                            map.insert(k, v);
                        }
                        map.insert(key, val);
                        *self = Self::Large(Box::new(map));
                    }
                }
            },
            Self::Large(map) => {
                map.insert(key, val);
            }
        }
    }

    fn extra_heap_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::One(_, _) | Self::Two(_) => 0,
            Self::Small(vec) => {
                size_of::<Vec<(u32, u32)>>() + vec.capacity() * size_of::<(u32, u32)>()
            }
            Self::Large(map) => {
                size_of::<HashMap<u32, u32, BuildU32Hasher>>()
                    + map.capacity() * (size_of::<(u32, u32)>() + 1)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct SamState {
    len: u32,
    link: u32,
    /// Most recent occurrence end index (`0..tokens.len()`) for states with
    /// `minlen <= MAX_SUFFIX_MATCH_TOKENS` and `len >= MIN_SUFFIX_MATCH_TOKENS`.
    last_end: u32,
    /// Second most recent occurrence end index (`< last_end`) so queries
    /// immediately after pushing `pos = tokens.len() - 1` return the most
    /// recent strictly earlier occurrence.
    prev_end: u32,
    transitions: Transitions,
}

impl SamState {
    fn root() -> Self {
        Self {
            len: 0,
            link: SAM_NO_STATE,
            last_end: SAM_NO_POS,
            prev_end: SAM_NO_POS,
            transitions: Transitions::Empty,
        }
    }
}

/// Online `O(1)`-amortized-per-token Suffix Automaton covering a configurable
/// trailing token window (default [`DEFAULT_LOOKUP_WINDOW_TOKENS`] = `64K`) for
/// variable-length (`3..=64` token) suffix matching.
///
/// Tracks an auxiliary pointer `(state_64, len_64)` to the state containing the
/// current `min(len, 64)`-token suffix so `last_end` / `prev_end` updates and
/// suffix queries touch at most `MAX_SUFFIX_MATCH_TOKENS` suffix-link ancestors
/// even on adversarial repeated-token runs (`aaaa...`).
///
/// Setting `max_window_tokens == 0` disables indexing with zero heap allocation.
/// During incremental pushes, the index compacts back to the trailing
/// `max_window_tokens` whenever `len() >= max_window_tokens + slack`
/// (`slack = (max_window_tokens / 4).max(1024)`), keeping memory strictly
/// bounded (`<= 1.25 * max_window_tokens` for `max_window_tokens >= 4096`) at
/// `O(1)` amortized cost.
#[derive(Debug, Clone)]
pub struct LookupIndex {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    last: u32,
    state_64: u32,
    len_64: u32,
    max_window_tokens: usize,
}

impl Default for LookupIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupIndex {
    #[inline]
    fn compaction_slack(max_window_tokens: usize) -> usize {
        (max_window_tokens / 4).max(MIN_COMPACTION_SLACK_TOKENS)
    }

    /// Create an empty suffix index with the default trailing window
    /// ([`DEFAULT_LOOKUP_WINDOW_TOKENS`] = `64K` tokens).
    pub fn new() -> Self {
        Self::with_window(DEFAULT_LOOKUP_WINDOW_TOKENS)
    }

    /// Create an empty suffix index capped to a trailing window of
    /// `max_window_tokens` tokens.
    ///
    /// When `max_window_tokens == 0`, returns a zero-allocation disabled index
    /// whose pushes are no-ops and whose queries always return `None`.
    pub fn with_window(max_window_tokens: usize) -> Self {
        if max_window_tokens == 0 {
            return Self {
                tokens: Vec::new(),
                states: Vec::new(),
                last: 0,
                state_64: 0,
                len_64: 0,
                max_window_tokens: 0,
            };
        }
        Self {
            tokens: Vec::new(),
            states: vec![SamState::root()],
            last: 0,
            state_64: 0,
            len_64: 0,
            max_window_tokens,
        }
    }

    /// Create an empty suffix index pre-sized for `token_capacity` tokens using
    /// the default trailing window ([`DEFAULT_LOOKUP_WINDOW_TOKENS`]).
    pub fn with_capacity(token_capacity: usize) -> Self {
        Self::with_window_and_capacity(DEFAULT_LOOKUP_WINDOW_TOKENS, token_capacity)
    }

    fn with_window_and_capacity(max_window_tokens: usize, token_capacity: usize) -> Self {
        if max_window_tokens == 0 {
            return Self::with_window(0);
        }
        let capped = token_capacity.min(max_window_tokens);
        let state_cap = capped.saturating_add(capped / 2).saturating_add(1);
        let mut states = Vec::with_capacity(state_cap);
        states.push(SamState::root());
        Self {
            tokens: Vec::with_capacity(capped),
            states,
            last: 0,
            state_64: 0,
            len_64: 0,
            max_window_tokens,
        }
    }

    /// Build a suffix index from an initial token slice (e.g., prompt tokens at
    /// admission) using the default trailing window ([`DEFAULT_LOOKUP_WINDOW_TOKENS`]).
    pub fn from_tokens(tokens: &[u32]) -> Self {
        Self::from_tokens_with_window(tokens, DEFAULT_LOOKUP_WINDOW_TOKENS)
    }

    /// Build a suffix index over at most the trailing `max_window_tokens` of
    /// `tokens`.
    ///
    /// When `max_window_tokens == 0`, performs zero allocations and returns a
    /// disabled index. When `tokens.len() > max_window_tokens`, only
    /// `&tokens[tokens.len() - max_window_tokens..]` is indexed.
    pub fn from_tokens_with_window(tokens: &[u32], max_window_tokens: usize) -> Self {
        if max_window_tokens == 0 {
            return Self::with_window(0);
        }
        let tail = if tokens.len() > max_window_tokens {
            &tokens[tokens.len() - max_window_tokens..]
        } else {
            tokens
        };
        let mut index = Self::with_window_and_capacity(max_window_tokens, tail.len());
        for &tok in tail {
            index.push_token_raw(tok);
        }
        index
    }

    /// Configured trailing token window (`0` means disabled).
    #[inline]
    pub fn max_window_tokens(&self) -> usize {
        self.max_window_tokens
    }

    /// Whether suffix indexing is disabled (`max_window_tokens == 0`).
    #[inline]
    pub fn is_disabled(&self) -> bool {
        self.max_window_tokens == 0
    }

    /// Number of indexed tokens.
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no tokens have been indexed yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Slice of all indexed tokens in insertion order.
    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Reset the index to empty while retaining allocated outer buffers.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.states.clear();
        if self.max_window_tokens > 0 {
            self.states.push(SamState::root());
        }
        self.last = 0;
        self.state_64 = 0;
        self.len_64 = 0;
    }

    fn compact_to_window(&mut self) {
        if self.max_window_tokens == 0 || self.tokens.len() <= self.max_window_tokens {
            return;
        }
        let start = self.tokens.len() - self.max_window_tokens;
        let rebuilt = Self::from_tokens_with_window(&self.tokens[start..], self.max_window_tokens);
        *self = rebuilt;
    }

    /// Append one token in `O(1)` amortized time, compacting to the trailing
    /// `max_window_tokens` once `len() >= max_window_tokens + slack`.
    pub fn push_token(&mut self, token: u32) {
        if self.max_window_tokens == 0 {
            return;
        }
        self.push_token_raw(token);
        let limit = self
            .max_window_tokens
            .saturating_add(Self::compaction_slack(self.max_window_tokens));
        if self.tokens.len() >= limit {
            self.compact_to_window();
        }
    }

    fn push_token_raw(&mut self, token: u32) {
        let pos = self.tokens.len();
        debug_assert!(pos < u32::MAX as usize, "LookupIndex exceeds u32 capacity");
        self.tokens.push(token);

        // 1. Standard online Suffix Automaton extension.
        let cur = self.states.len() as u32;
        let cur_len = self.states[self.last as usize].len + 1;
        self.states.push(SamState {
            len: cur_len,
            link: 0,
            last_end: SAM_NO_POS,
            prev_end: SAM_NO_POS,
            transitions: Transitions::Empty,
        });

        let mut p = self.last;
        while p != SAM_NO_STATE {
            if self.states[p as usize].transitions.get(token).is_none() {
                self.states[p as usize].transitions.insert(token, cur);
                p = self.states[p as usize].link;
            } else {
                break;
            }
        }

        if p == SAM_NO_STATE {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.states[p as usize]
                .transitions
                .get(token)
                .expect("loop exited on existing transition");
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as u32;
                let cloned = SamState {
                    len: self.states[p as usize].len + 1,
                    link: self.states[q as usize].link,
                    last_end: self.states[q as usize].last_end,
                    prev_end: self.states[q as usize].prev_end,
                    transitions: self.states[q as usize].transitions.clone(),
                };
                self.states.push(cloned);
                while p != SAM_NO_STATE && self.states[p as usize].transitions.get(token) == Some(q)
                {
                    self.states[p as usize].transitions.insert(token, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }
        self.last = cur;

        // 2. Advance the bounded-length (`<= MAX_SUFFIX_MATCH_TOKENS`) suffix state.
        if self.len_64 == MAX_SUFFIX_MATCH_TOKENS as u32 {
            self.len_64 -= 1;
        }
        while self.state_64 != 0 {
            let link = self.states[self.state_64 as usize].link;
            if link == SAM_NO_STATE || self.states[link as usize].len < self.len_64 {
                break;
            }
            self.state_64 = link;
        }
        let next_state = self.states[self.state_64 as usize]
            .transitions
            .get(token)
            .expect("SAM invariant: suffix_63 + token transition exists after extend");
        self.state_64 = next_state;
        self.len_64 += 1;

        // 3. Record `pos` as the latest end position along all bounded-length suffix ancestors
        //    (`<= MAX_SUFFIX_MATCH_TOKENS` hops because `len[link[state_64]] < 64`).
        let pos_u32 = pos as u32;
        let mut u = self.state_64;
        while u != 0 && u != SAM_NO_STATE {
            let st = &mut self.states[u as usize];
            if (st.len as usize) < MIN_SUFFIX_MATCH_TOKENS {
                break;
            }
            if st.last_end != pos_u32 {
                st.prev_end = st.last_end;
                st.last_end = pos_u32;
            }
            u = st.link;
        }
    }

    /// Incrementally append a slice of tokens, keeping the indexed window
    /// bounded by `max_window_tokens + slack`.
    pub fn extend(&mut self, tokens: &[u32]) {
        if self.max_window_tokens == 0 || tokens.is_empty() {
            return;
        }
        if tokens.len() >= self.max_window_tokens {
            *self = Self::from_tokens_with_window(tokens, self.max_window_tokens);
            return;
        }
        let limit = self
            .max_window_tokens
            .saturating_add(Self::compaction_slack(self.max_window_tokens));
        let new_total = self.tokens.len().saturating_add(tokens.len());
        if new_total >= limit {
            let keep_old = self.max_window_tokens - tokens.len();
            let old_start = self.tokens.len().saturating_sub(keep_old);
            let mut combined = Vec::with_capacity(self.max_window_tokens);
            combined.extend_from_slice(&self.tokens[old_start..]);
            combined.extend_from_slice(tokens);
            *self = Self::from_tokens_with_window(&combined, self.max_window_tokens);
            return;
        }
        self.tokens.reserve(tokens.len());
        for &tok in tokens {
            self.push_token_raw(tok);
        }
    }

    /// Find the longest suffix (`3..=64` tokens) of the indexed sequence that
    /// appeared strictly earlier in the same sequence, breaking ties toward the
    /// most recent occurrence, and return up to `max_proposals` continuation tokens.
    pub fn longest_suffix_match(&self, max_proposals: usize) -> Option<SuffixMatch> {
        let total = self.tokens.len();
        if self.max_window_tokens == 0
            || self.states.is_empty()
            || max_proposals == 0
            || total < MIN_SUFFIX_MATCH_TOKENS + 1
        {
            return None;
        }
        let last_pos = (total - 1) as u32;
        let mut u = self.state_64;
        while u != 0 && u != SAM_NO_STATE {
            let st = &self.states[u as usize];
            if (st.len as usize) < MIN_SUFFIX_MATCH_TOKENS {
                break;
            }
            let earlier = if st.last_end != last_pos {
                st.last_end
            } else {
                st.prev_end
            };
            if earlier != SAM_NO_POS {
                let match_tokens = (st.len as usize)
                    .min(MAX_SUFFIX_MATCH_TOKENS)
                    .min(total - 1);
                let source_end = earlier as usize;
                debug_assert!(source_end < total - 1);
                debug_assert!(source_end + 1 >= match_tokens);
                let from = source_end + 1;
                let count = max_proposals.min(total.saturating_sub(from));
                if count == 0 {
                    return None;
                }
                return Some(SuffixMatch {
                    match_tokens,
                    source_end,
                    proposals: self.tokens[from..from + count].to_vec(),
                });
            }
            u = st.link;
        }
        None
    }

    /// Non-mutating query for the longest suffix (`3..=64` tokens) of
    /// `(self.tokens() || [anchor])` that occurred earlier in `self.tokens()`,
    /// breaking ties toward the most recent occurrence.
    pub fn longest_suffix_match_with_anchor(
        &self,
        anchor: u32,
        max_proposals: usize,
    ) -> Option<SuffixMatch> {
        let indexed_len = self.tokens.len();
        if self.max_window_tokens == 0
            || self.states.is_empty()
            || max_proposals == 0
            || indexed_len < MIN_SUFFIX_MATCH_TOKENS
        {
            return None;
        }
        let mut avail = self.len_64.min((MAX_SUFFIX_MATCH_TOKENS - 1) as u32);
        let mut u = self.state_64;
        while u != 0 {
            let link = self.states[u as usize].link;
            if link == SAM_NO_STATE || self.states[link as usize].len < avail {
                break;
            }
            u = link;
        }

        loop {
            let st = &self.states[u as usize];
            let max_here = (st.len.min(avail) as usize) + 1;
            if max_here < MIN_SUFFIX_MATCH_TOKENS {
                return None;
            }
            if let Some(q) = st.transitions.get(anchor) {
                let q_st = &self.states[q as usize];
                if q_st.last_end != SAM_NO_POS {
                    let match_tokens = max_here.min(MAX_SUFFIX_MATCH_TOKENS);
                    let source_end = q_st.last_end as usize;
                    let total = indexed_len + 1;
                    let from = source_end + 1;
                    let count = max_proposals.min(total.saturating_sub(from));
                    if count == 0 {
                        return None;
                    }
                    let mut proposals = Vec::with_capacity(count);
                    let from_indexed = count.min(indexed_len.saturating_sub(from));
                    proposals.extend_from_slice(&self.tokens[from..from + from_indexed]);
                    if proposals.len() < count {
                        proposals.push(anchor);
                    }
                    return Some(SuffixMatch {
                        match_tokens,
                        source_end,
                        proposals,
                    });
                }
            }
            if u == 0 || st.link == SAM_NO_STATE {
                return None;
            }
            u = st.link;
            avail = avail.min(self.states[u as usize].len);
        }
    }

    /// Deterministic worst-case heap byte estimate for a [`LookupIndex`] configured
    /// with `window_tokens`, covering the `window_tokens + slack` pre-compaction peak
    /// (`0` bytes when `window_tokens == 0`).
    ///
    /// Used by UMA auto-context sizing to reserve per-concurrency-slot RAM budget.
    pub fn max_estimated_bytes_for_window(window_tokens: usize) -> usize {
        if window_tokens == 0 {
            return 0;
        }
        let peak_tokens = window_tokens.saturating_add(Self::compaction_slack(window_tokens));
        // Tokens Vec (`<= 2 * peak_tokens` capacity after doubling).
        let tokens_bytes = peak_tokens
            .saturating_mul(2)
            .saturating_mul(size_of::<u32>());
        // SAM has at most `2 * N - 1` states (`<= 4 * peak_tokens` capacity after doubling).
        let states_bytes = peak_tokens
            .saturating_mul(4)
            .saturating_mul(size_of::<SamState>());
        // SAM has at most `3 * N - 4` transitions; bound extra heap boxes/maps at 24 B/edge.
        let transition_bytes = peak_tokens.saturating_mul(3).saturating_mul(24);
        tokens_bytes
            .saturating_add(states_bytes)
            .saturating_add(transition_bytes)
    }

    /// Approximate heap memory currently owned by this index, in bytes.
    pub fn estimated_heap_bytes(&self) -> usize {
        let base = self.tokens.capacity() * size_of::<u32>()
            + self.states.capacity() * size_of::<SamState>();
        let extra: usize = self
            .states
            .iter()
            .map(|st| st.transitions.extra_heap_bytes())
            .sum();
        base + extra
    }
}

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
    let scan_floor = MIN_SUFFIX_MATCH_TOKENS - 1;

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

    #[test]
    fn lookup_index_covers_boundary_lengths_and_eliminates_16k_blind_spot() {
        // Short boundary lengths: 0, 1, 2, 3 cannot produce an earlier >=3-token match.
        for prompt_len in [0usize, 1, 2, 3] {
            let tokens: Vec<u32> = (1..=prompt_len as u32).collect();
            let idx = LookupIndex::from_tokens(&tokens);
            assert_eq!(idx.len(), prompt_len);
            assert_eq!(idx.is_empty(), prompt_len == 0);
            assert_eq!(idx.longest_suffix_match(15), None);
        }

        // Exact 16_384, 70_000, and 131_072 prompt lengths with a match sitting at
        // offset 0..100 (proving the old 16K blind spot is eliminated up to 128K).
        for prompt_len in [16_384usize, 70_000, 100_000, 131_072] {
            let mut prompt = Vec::with_capacity(prompt_len);
            // Offset 0..100: unique code block followed by distinctive continuation 900_000..900_020.
            for i in 0..80u32 {
                prompt.push(10_000 + i);
            }
            for i in 0..20u32 {
                prompt.push(900_000 + i);
            }
            // Unique filler across the middle (all distinct values so no accidental match).
            let suffix_len = 24usize;
            let filler_len = prompt_len - 100 - suffix_len;
            for i in 0..filler_len {
                prompt.push(1_000_000 + i as u32);
            }
            // Trailing suffix matches prompt[56..80] (24 tokens ending at index 79).
            for i in 56..80u32 {
                prompt.push(10_000 + i);
            }
            assert_eq!(prompt.len(), prompt_len);

            let idx = LookupIndex::from_tokens_with_window(&prompt, prompt_len);
            assert_eq!(idx.len(), prompt_len);
            let m = idx.longest_suffix_match(15).unwrap_or_else(|| {
                panic!("expected early-offset match at prompt_len={prompt_len}")
            });
            assert_eq!(m.match_tokens, suffix_len);
            assert_eq!(m.source_end, 79);
            assert_eq!(m.proposals, (900_000u32..900_015).collect::<Vec<_>>());

            // Also verify `find_longest_suffix_match` agrees bit-for-bit.
            let ref_m = find_longest_suffix_match(
                &prompt[..prompt.len() - 1],
                &[],
                *prompt.last().unwrap(),
                15,
            )
            .expect("reference scan matches");
            assert_eq!(m, ref_m);

            // And non-mutating `longest_suffix_match_with_anchor` agrees bit-for-bit.
            let prefix_idx =
                LookupIndex::from_tokens_with_window(&prompt[..prompt.len() - 1], prompt_len);
            let anchor_m = prefix_idx
                .longest_suffix_match_with_anchor(*prompt.last().unwrap(), 15)
                .expect("anchor query matches");
            assert_eq!(anchor_m, m);
        }
    }

    #[test]
    fn lookup_index_handles_overlapping_patterns_and_most_recent_ties() {
        // Periodic alternating pattern: `ababab...`
        let ab: Vec<u32> = (0..120).map(|i| if i % 2 == 0 { 11 } else { 22 }).collect();
        let idx_ab = LookupIndex::from_tokens(&ab);
        let m_ab = idx_ab.longest_suffix_match(15).expect("ab repeats");
        let ref_ab = find_longest_suffix_match(&ab[..ab.len() - 1], &[], *ab.last().unwrap(), 15)
            .expect("ref ab");
        assert_eq!(m_ab, ref_ab);
        assert_eq!(m_ab.match_tokens, MAX_SUFFIX_MATCH_TOKENS);
        assert_eq!(m_ab.source_end, ab.len() - 3);
        assert_eq!(m_ab.proposals, vec![11, 22]);

        // Constant run: `aaaaaa...`
        let aaa = vec![7u32; 20_000];
        let idx_aaa = LookupIndex::from_tokens(&aaa);
        let m_aaa = idx_aaa.longest_suffix_match(15).expect("aaa repeats");
        let ref_aaa =
            find_longest_suffix_match(&aaa[..aaa.len() - 1], &[], *aaa.last().unwrap(), 15)
                .expect("ref aaa");
        assert_eq!(m_aaa, ref_aaa);
        assert_eq!(m_aaa.match_tokens, MAX_SUFFIX_MATCH_TOKENS);
        assert_eq!(m_aaa.source_end, aaa.len() - 2);
        assert_eq!(m_aaa.proposals, vec![7]);

        // Most-recent tie-breaking when two earlier matches BOTH exceed `MAX_SUFFIX_MATCH_TOKENS`:
        // Block X (30) || Y (70) at start, then Y (70) again later, then X || Y at end.
        // Because match length caps at 64, the MORE RECENT occurrence of Y must win!
        let mut seq = Vec::new();
        for i in 0..30u32 {
            seq.push(100 + i); // X
        }
        for i in 0..70u32 {
            seq.push(200 + i); // Y (first occurrence ends at 99)
        }
        seq.extend([5001, 5002, 5003]);
        for i in 0..70u32 {
            seq.push(200 + i); // Y (second occurrence ends at 172)
        }
        seq.extend([6001, 6002, 6003]);
        for i in 0..30u32 {
            seq.push(100 + i); // X
        }
        for i in 0..70u32 {
            seq.push(200 + i); // Y
        }
        let idx_cap = LookupIndex::from_tokens(&seq);
        let m_cap = idx_cap.longest_suffix_match(3).expect("capped tie match");
        let ref_cap =
            find_longest_suffix_match(&seq[..seq.len() - 1], &[], *seq.last().unwrap(), 3)
                .expect("ref capped tie");
        assert_eq!(m_cap, ref_cap);
        assert_eq!(m_cap.match_tokens, MAX_SUFFIX_MATCH_TOKENS);
        assert_eq!(m_cap.proposals, vec![6001, 6002, 6003]);

        // Longer earlier match beats shorter more-recent match; equal length picks most recent.
        let mut mixed = vec![1, 2, 3, 4, 100, 101, 9, 2, 3, 4, 200, 201, 1, 2, 3, 4];
        let idx_mixed = LookupIndex::from_tokens(&mixed);
        let m_long = idx_mixed
            .longest_suffix_match(2)
            .expect("4-token match wins");
        assert_eq!(m_long.match_tokens, 4);
        assert_eq!(m_long.source_end, 3);
        assert_eq!(m_long.proposals, vec![100, 101]);

        mixed.clear();
        mixed.extend([5, 6, 7, 111, 8, 5, 6, 7, 222, 9, 5, 6, 7]);
        let idx_tie = LookupIndex::from_tokens(&mixed);
        let m_tie = idx_tie
            .longest_suffix_match(1)
            .expect("most recent tie wins");
        assert_eq!(m_tie.match_tokens, 3);
        assert_eq!(m_tie.source_end, 7);
        assert_eq!(m_tie.proposals, vec![222]);
    }

    #[test]
    fn lookup_index_incremental_extend_and_push_match_oneshot_and_brute_force() {
        // Deterministic pseudo-random token stream with frequent repeats and alphabet shifts.
        let mut state: u64 = 0x5EED_CAFE_BABE_1234;
        let mut next_u32 = || -> u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as u32) % 9
        };

        let mut tokens = Vec::with_capacity(512);
        let mut inc = LookupIndex::new();
        for step in 0..512usize {
            // Mix single pushes and small `extend` chunks.
            if step % 17 == 0 && step >= 20 {
                // Inject a repeat of an earlier 12-token slice.
                let start = (next_u32() as usize) % (tokens.len() - 12);
                let chunk: Vec<u32> = tokens[start..start + 12].to_vec();
                tokens.extend_from_slice(&chunk);
                inc.extend(&chunk);
            } else {
                let tok = next_u32();
                tokens.push(tok);
                inc.push_token(tok);
            }

            let m_inc = inc.longest_suffix_match(15);
            let m_ref = find_longest_suffix_match(
                &tokens[..tokens.len() - 1],
                &[],
                *tokens.last().unwrap(),
                15,
            );
            assert_eq!(
                m_inc,
                m_ref,
                "mismatch vs brute force at len={}",
                tokens.len()
            );

            if step % 23 == 0 {
                let oneshot = LookupIndex::from_tokens(&tokens);
                assert_eq!(
                    inc.longest_suffix_match(15),
                    oneshot.longest_suffix_match(15),
                    "incremental diverged from one-shot at len={}",
                    tokens.len()
                );
                let probe_tok = next_u32();
                assert_eq!(
                    inc.longest_suffix_match_with_anchor(probe_tok, 15),
                    find_longest_suffix_match(&tokens, &[], probe_tok, 15),
                    "anchor query mismatch at len={}",
                    tokens.len()
                );
            }
        }

        // Verify `clear()` resets cleanly and allows reuse without stale matches.
        inc.clear();
        assert!(inc.is_empty());
        assert_eq!(inc.len(), 0);
        assert_eq!(inc.longest_suffix_match(15), None);
        inc.extend(&[40, 41, 42, 99, 40, 41, 42]);
        let m_after = inc.longest_suffix_match(4).expect("match after clear");
        assert_eq!(m_after.match_tokens, 3);
        assert_eq!(m_after.source_end, 2);
        assert_eq!(m_after.proposals, vec![99, 40, 41, 42]);
    }

    #[test]
    fn lookup_index_128k_memory_footprint_and_latency_are_bounded() {
        // Simulate a 131_072-token code-editing prompt with realistic token diversity
        // (vocab ~4096 with repeated code blocks + unique identifiers).
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut tokens = Vec::with_capacity(131_072);
        for i in 0..131_072usize {
            if i >= 256 && (i % 1024) < 64 {
                // Repeat an early block from offset 0..64.
                tokens.push(tokens[i % 1024]);
            } else {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                tokens.push(((state >> 24) as u32) % 4096);
            }
        }

        let t_build_64k = std::time::Instant::now();
        let idx_64k = LookupIndex::from_tokens(&tokens);
        let build_64k_ms = t_build_64k.elapsed().as_secs_f64() * 1e3;
        let heap_64k = idx_64k.estimated_heap_bytes();
        assert!(
            heap_64k <= LookupIndex::max_estimated_bytes_for_window(DEFAULT_LOOKUP_WINDOW_TOKENS),
            "64K realistic heap {heap_64k} exceeded max_estimated_bytes_for_window"
        );
        println!(
            "64K SAM (realistic code-editing): build={build_64k_ms:.2}ms, heap={:.2} MiB ({heap_64k} B)",
            heap_64k as f64 / (1024.0 * 1024.0),
        );

        let t_build = std::time::Instant::now();
        let mut idx = LookupIndex::from_tokens_with_window(&tokens, 131_072);
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

        let heap_bytes = idx.estimated_heap_bytes();
        // Compact inline transitions keep 128K SAM far below 64 MiB (typically ~10-20 MiB).
        assert!(
            heap_bytes < 64 * 1024 * 1024,
            "128K LookupIndex heap footprint {heap_bytes} bytes exceeded 64 MiB budget"
        );

        // 1,000 incremental push + query steps at 128K context must stay fast.
        let t_inc = std::time::Instant::now();
        let mut hits = 0usize;
        for step in 0..1_000usize {
            let tok = tokens[step % 64];
            idx.push_token(tok);
            if let Some(m) = idx.longest_suffix_match(15) {
                if m.match_tokens >= 3 {
                    hits += 1;
                }
            }
        }
        let inc_ms = t_inc.elapsed().as_secs_f64() * 1e3;
        assert!(
            hits >= 990,
            "expected steady suffix hits at 128K, got {hits}"
        );
        assert!(
            build_ms < 5_000.0 && inc_ms < 1_000.0,
            "128K SAM latency unexpectedly high: build={build_ms:.1}ms, 1000 inc+query={inc_ms:.1}ms"
        );
    }

    #[test]
    fn lookup_index_exercises_large_transition_clones_and_anchor_tail_edge_cases() {
        // High-out-degree hub (>16 distinct successors) followed by repeated clones
        // that redirect existing edges inside `Transitions::Small` and `Transitions::Large`.
        let mut tokens = Vec::new();
        for branch in 0..24u32 {
            // Common 4-token prefix [1, 2, 3, 4] followed by 24 distinct tokens -> state for
            // [1, 2, 3, 4] promotes to `Transitions::Large`, then shorter suffix [2, 3, 4]
            // triggers cloning and edge redirection across `Large` transitions.
            tokens.extend([1, 2, 3, 4, 100 + branch, 200 + branch, 300 + branch]);
        }
        tokens.extend([999, 2, 3, 4, 105, 205]);
        tokens.extend([888, 1, 2, 3, 4, 123]);

        let mut inc = LookupIndex::new();
        for (i, &tok) in tokens.iter().enumerate() {
            inc.push_token(tok);
            let m_inc = inc.longest_suffix_match(8);
            let m_ref = find_longest_suffix_match(&tokens[..i], &[], tok, 8);
            assert_eq!(m_inc, m_ref, "Large-transition mismatch at step {i}");
        }

        // Edge cases on `longest_suffix_match_with_anchor`:
        // 1. Short index (< 3 tokens) and zero max_proposals return None.
        let short = LookupIndex::from_tokens(&[1, 2]);
        assert_eq!(short.longest_suffix_match_with_anchor(3, 4), None);
        assert_eq!(inc.longest_suffix_match_with_anchor(123, 0), None);

        // 2. Constant run where `source_end == indexed_len - 1`, so `proposals` ends with `anchor`.
        let ones = LookupIndex::from_tokens(&vec![7u32; 100]);
        let m_anchor = ones
            .longest_suffix_match_with_anchor(7, 6)
            .expect("constant run matches with anchor");
        assert_eq!(m_anchor.match_tokens, MAX_SUFFIX_MATCH_TOKENS);
        assert_eq!(m_anchor.source_end, 99);
        assert_eq!(m_anchor.proposals, vec![7]);
    }

    #[test]
    fn lookup_index_window_zero_is_zero_allocation_and_noop() {
        let mut empty = LookupIndex::with_window(0);
        assert!(empty.is_disabled());
        assert_eq!(empty.max_window_tokens(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.estimated_heap_bytes(), 0);
        assert_eq!(LookupIndex::max_estimated_bytes_for_window(0), 0);

        empty.push_token(1);
        empty.extend(&[2, 3, 4, 1, 2, 3, 4]);
        assert!(empty.is_empty());
        assert_eq!(empty.estimated_heap_bytes(), 0);
        assert_eq!(LookupIndex::max_estimated_bytes_for_window(0), 0);
        assert_eq!(empty.longest_suffix_match(15), None);
        assert_eq!(empty.longest_suffix_match_with_anchor(4, 15), None);

        empty.clear();
        assert_eq!(empty.estimated_heap_bytes(), 0);
        assert_eq!(LookupIndex::max_estimated_bytes_for_window(0), 0);

        let from_toks = LookupIndex::from_tokens_with_window(&[10, 20, 30, 40, 10, 20, 30], 0);
        assert!(from_toks.is_disabled());
        assert!(from_toks.is_empty());
        assert_eq!(from_toks.estimated_heap_bytes(), 0);
        assert_eq!(from_toks.longest_suffix_match(15), None);
        assert_eq!(from_toks.longest_suffix_match_with_anchor(40, 15), None);
    }

    #[test]
    fn lookup_index_trailing_window_32k_and_64k_on_131k_prompt() {
        const PROMPT_LEN: usize = 131_072;
        const BLOCK_LEN: usize = 24;

        // Build a 131_072-token prompt with unique filler tokens and two distinct
        // 24-token blocks:
        // - `early_block` at offset 100 (outside both 32K and 64K trailing windows)
        // - `recent_block` at offset `PROMPT_LEN - 20_000` (inside both 32K and 64K windows)
        let mut base = Vec::with_capacity(PROMPT_LEN);
        for i in 0..PROMPT_LEN {
            base.push(10_000_000 + i as u32);
        }

        let early_offset = 100usize;
        let recent_offset = PROMPT_LEN - 20_000;
        let early_block: Vec<u32> = (0..BLOCK_LEN as u32).map(|i| 1_000 + i).collect();
        let early_cont: Vec<u32> = (0..15u32).map(|i| 2_000 + i).collect();
        let recent_block: Vec<u32> = (0..BLOCK_LEN as u32).map(|i| 3_000 + i).collect();
        let recent_cont: Vec<u32> = (0..15u32).map(|i| 4_000 + i).collect();

        base[early_offset..early_offset + BLOCK_LEN].copy_from_slice(&early_block);
        base[early_offset + BLOCK_LEN..early_offset + BLOCK_LEN + 15].copy_from_slice(&early_cont);
        base[recent_offset..recent_offset + BLOCK_LEN].copy_from_slice(&recent_block);
        base[recent_offset + BLOCK_LEN..recent_offset + BLOCK_LEN + 15]
            .copy_from_slice(&recent_cont);

        // Prompt A ends with `recent_block` (inside trailing 32K and 64K windows).
        let mut prompt_recent = base.clone();
        prompt_recent[PROMPT_LEN - BLOCK_LEN..].copy_from_slice(&recent_block);

        // Prompt B ends with `early_block` (older than both 32K and 64K trailing windows).
        let mut prompt_early = base;
        prompt_early[PROMPT_LEN - BLOCK_LEN..].copy_from_slice(&early_block);

        for window in [32_768usize, 65_536usize] {
            let t0 = std::time::Instant::now();
            let idx_recent = LookupIndex::from_tokens_with_window(&prompt_recent, window);
            let build_ms = t0.elapsed().as_secs_f64() * 1e3;

            assert_eq!(idx_recent.max_window_tokens(), window);
            assert_eq!(idx_recent.len(), window);
            let m = idx_recent
                .longest_suffix_match(15)
                .unwrap_or_else(|| panic!("expected HIT inside {window}-token trailing window"));
            assert_eq!(m.match_tokens, BLOCK_LEN);
            assert_eq!(m.proposals, recent_cont);

            let idx_early = LookupIndex::from_tokens_with_window(&prompt_early, window);
            assert_eq!(idx_early.len(), window);
            assert_eq!(
                idx_early.longest_suffix_match(15),
                None,
                "match older than {window}-token trailing window must MISS"
            );

            if window == 65_536usize {
                let heap_bytes = idx_recent.estimated_heap_bytes();
                let max_est = LookupIndex::max_estimated_bytes_for_window(window);
                println!(
                    "64K SAM (unique-filler 131K prompt): build={build_ms:.2}ms, heap={:.2} MiB ({heap_bytes} B), worst_case_est={:.2} MiB ({max_est} B)",
                    heap_bytes as f64 / (1024.0 * 1024.0),
                    max_est as f64 / (1024.0 * 1024.0),
                );
                assert!(
                    heap_bytes <= max_est,
                    "64K actual heap {heap_bytes} exceeded max_estimated_bytes_for_window {max_est}"
                );
                assert!(
                    heap_bytes <= 35 * 1024 * 1024,
                    "64K LookupIndex heap {heap_bytes} bytes exceeded 35 MiB cap (build={build_ms:.1}ms)"
                );
            }
        }
        // Default `from_tokens` uses `DEFAULT_LOOKUP_WINDOW_TOKENS` (128K),
        // covering the full 131K prompt including early files.
        let idx_default = LookupIndex::from_tokens(&prompt_early);
        assert_eq!(
            idx_default.max_window_tokens(),
            DEFAULT_LOOKUP_WINDOW_TOKENS
        );
        assert_eq!(idx_default.len(), DEFAULT_LOOKUP_WINDOW_TOKENS);
        assert_eq!(
            idx_default.longest_suffix_match(15).map(|m| m.match_tokens),
            Some(BLOCK_LEN)
        );
    }

    #[test]
    fn lookup_index_incremental_compaction_matches_fresh_trailing_window() {
        let window = 4_096usize;
        let slack = LookupIndex::compaction_slack(window);
        assert_eq!(slack, 1_024);

        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_tok = || -> u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) as u32) % 32
        };

        let mut history = Vec::with_capacity(window + slack + 800);
        let mut idx = LookupIndex::with_window(window);
        let mut compacted = false;
        let mut prev_len = 0usize;

        for step in 0..(window + slack + 800) {
            // Periodically inject an 8-token repeat from inside the recent window.
            let tok = if step > 64 && step % 31 < 8 {
                history[step - 48]
            } else {
                next_tok()
            };
            history.push(tok);
            idx.push_token(tok);

            assert!(
                idx.len() < window + slack,
                "index len {} must stay strictly below window+slack ({})",
                idx.len(),
                window + slack
            );
            if idx.len() < prev_len {
                compacted = true;
                assert_eq!(
                    idx.len(),
                    window,
                    "compaction must trim back to exact max_window_tokens"
                );
            }
            prev_len = idx.len();

            // Check bit-for-bit equality with a fresh index over the currently retained tail
            // right before, right at, and after compaction.
            if step == window + slack - 2
                || step == window + slack - 1
                || step == window + slack
                || step == window + slack + 17
                || step == window + slack + 799
            {
                if step == window + slack - 1 {
                    assert_eq!(
                        idx.len(),
                        window,
                        "compaction must fire on the (window + slack)-th push"
                    );
                }
                let tail = &history[history.len() - idx.len()..];
                let fresh = LookupIndex::from_tokens_with_window(tail, idx.len());
                assert_eq!(idx.tokens(), fresh.tokens());
                assert_eq!(
                    idx.longest_suffix_match(15),
                    fresh.longest_suffix_match(15),
                    "match diverged from fresh trailing window at step {step}"
                );
                assert_eq!(
                    idx.longest_suffix_match_with_anchor(tok, 15),
                    fresh.longest_suffix_match_with_anchor(tok, 15),
                    "anchor query diverged at step {step}"
                );
            }
        }
        assert!(
            compacted,
            "expected incremental pushes to trigger compaction"
        );

        // Also test `extend` crossing `window + slack` and `extend` larger than `window`.
        let extra: Vec<u32> = (0..(slack + 200)).map(|_| next_tok()).collect();
        history.extend_from_slice(&extra);
        idx.extend(&extra);
        assert_eq!(idx.len(), window);
        let tail = &history[history.len() - window..];
        let fresh = LookupIndex::from_tokens_with_window(tail, window);
        assert_eq!(idx.tokens(), fresh.tokens());
        assert_eq!(idx.longest_suffix_match(15), fresh.longest_suffix_match(15));

        let huge: Vec<u32> = (0..(window + 500)).map(|_| next_tok()).collect();
        idx.extend(&huge);
        assert_eq!(idx.len(), window);
        let fresh_huge = LookupIndex::from_tokens_with_window(&huge, window);
        assert_eq!(idx.tokens(), fresh_huge.tokens());
        assert_eq!(
            idx.longest_suffix_match(15),
            fresh_huge.longest_suffix_match(15)
        );
    }
}
