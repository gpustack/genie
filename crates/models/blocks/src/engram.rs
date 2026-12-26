//! Model-agnostic deterministic N-gram Engram hashing, bounded host-RAM Clock
//! LRU row caching, and FP64-accumulated CPU `engram_apply` reference.
//!
//! Covers the pure-Rust host side of external N-gram lookup tables:
//! - [`derive_engram_multipliers`] — bit-exact NumPy `SeedSequence` + `PCG64`
//!   (`seed + 10007 * layer_id_1based`) odd multiplier generator.
//! - [`EngramHasher`] — compressed token-map rolling XOR bigram/trigram hashing
//!   for contiguous sequences ([`EngramHasher::hash_tokens`]), tree-structured
//!   speculative verification ([`EngramHasher::hash_tree`]), and image-token
//!   validity masking ([`mask_engram_valid`], [`mask_engram_valid_token_id`]).
//! - [`EngramClockCache`] — bounded host-RAM Clock LRU cache mapping
//!   `(module, row_id)` to `[u16; ENGRAM_ROW_DIM]` (`96`-element BF16 rows).
//! - [`engram_norm_rows`], [`engram_gate_apply`], and [`engram_apply`] — CPU
//!   reference for per-head `RMSNorm(96, 1.1920929e-7)`, key/value projection,
//!   and sqrt-sign residual gating across `hc_mult` iHC streams.

use std::collections::HashMap;
use std::fmt;
use std::mem::size_of;

use crate::{rms_norm_f64, NormError};

/// Exact `FLT_EPSILON` (`2^-23`) used by Engram per-head and gate RMSNorms.
pub const ENGRAM_EPS: f32 = 1.192_092_9e-7;

/// Minimum absolute dot-product magnitude floor before square-root gating.
pub const ENGRAM_GATE_FLOOR: f32 = 1e-6;

/// Per-layer seed stride (`seed + ENGRAM_SEED_STRIDE * layer_id_1based`).
pub const ENGRAM_SEED_STRIDE: u64 = 10_007;

/// Fixed embedding width per N-gram head row (`96` BF16 elements).
pub const ENGRAM_ROW_DIM: usize = 96;

/// Default maximum N-gram order (`3` => bigram + trigram).
pub const DEFAULT_ENGRAM_NGRAM_SIZE: usize = 3;

/// Maximum supported N-gram order (`4` => bigram + trigram + 4-gram).
pub const MAX_ENGRAM_NGRAM_SIZE: usize = 4;

/// Default head count per N-gram order (`8` bigram + `8` trigram = `16` heads).
pub const DEFAULT_ENGRAM_HEADS_PER_NGRAM: usize = 8;

/// Default total Engram heads per module (`16`).
pub const DEFAULT_ENGRAM_HEADS: usize =
    (DEFAULT_ENGRAM_NGRAM_SIZE - 1) * DEFAULT_ENGRAM_HEADS_PER_NGRAM;

/// Elements per GGML `IQ4_NL` quantization block (`QK4_NL`).
pub const IQ4_NL_BLOCK_VALUES: usize = 32;

/// Encoded byte size per GGML `IQ4_NL` block (`2 B` FP16 scale + `16 B` packed 4-bit nibbles).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// MIT-derived GGML non-linear 4-bit lookup table (`kvalues_iq4nl`).
pub const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Errors produced by Engram hashing, caching, and CPU apply helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngramError {
    /// A required dimension or count is zero.
    ZeroDimension(&'static str),
    /// Derived buffer or index calculation overflowed `usize`.
    SizeOverflow,
    /// Input or output slice length disagreed with declared shape.
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Invalid configuration or hyperparameter.
    InvalidParameter(&'static str),
    /// Module, token, or range index out of bounds.
    IndexOutOfBounds {
        field: &'static str,
        index: usize,
        len: usize,
    },
    /// Requested table row exceeded table height.
    RowOutOfBounds {
        table_index: usize,
        row: u64,
        num_rows: u64,
    },
    /// Backing raw-row source I/O failure.
    Io { reason: String },
    /// Tree parent index was not `< 0` or strictly `< node`.
    InvalidTreeParent { node: usize, parent: i32 },
    /// Underlying RMSNorm error.
    Norm(NormError),
}

impl fmt::Display for EngramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(field) => write!(formatter, "Engram {field} must be non-zero"),
            Self::SizeOverflow => formatter.write_str("Engram size calculation overflows usize"),
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "Engram {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidParameter(reason) => {
                write!(formatter, "invalid Engram parameter: {reason}")
            }
            Self::IndexOutOfBounds { field, index, len } => {
                write!(
                    formatter,
                    "Engram {field} index {index} out of bounds 0..{len}"
                )
            }
            Self::RowOutOfBounds {
                table_index,
                row,
                num_rows,
            } => write!(
                formatter,
                "Engram row {row} out of bounds 0..{num_rows} for table {table_index}"
            ),
            Self::Io { reason } => write!(formatter, "Engram raw source I/O error: {reason}"),
            Self::InvalidTreeParent { node, parent } => write!(
                formatter,
                "Engram tree node {node} has invalid parent index {parent} (expected < 0 or < {node})"
            ),
            Self::Norm(err) => write!(formatter, "{err}"),
        }
    }
}

impl std::error::Error for EngramError {}

impl From<NormError> for EngramError {
    fn from(value: NormError) -> Self {
        Self::Norm(value)
    }
}

// ---------------------------------------------------------------------------
// 1. Bit-Exact NumPy SeedSequence + PCG64 + Lemire Bounded Uint64 PRNG
// ---------------------------------------------------------------------------

const SEED_SEQ_INIT_A: u32 = 0x43b0_d7e5;
const SEED_SEQ_MULT_A: u32 = 0x931e_8875;
const SEED_SEQ_INIT_B: u32 = 0x8b51_f9dd;
const SEED_SEQ_MULT_B: u32 = 0x58f3_8ded;
const SEED_SEQ_MIX_MULT_L: u32 = 0xca01_f9dd;
const SEED_SEQ_MIX_MULT_R: u32 = 0x4973_f715;
const PCG64_MULTIPLIER: u128 =
    (2_549_297_995_355_413_924u128 << 64) | 4_865_540_595_714_422_341u128;

fn seed_seq_hashmix(mut v: u32, hash_const: &mut u32) -> u32 {
    v ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(SEED_SEQ_MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> 16)
}

fn seed_seq_mix(x: u32, y: u32) -> u32 {
    let r = SEED_SEQ_MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(SEED_SEQ_MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> 16)
}

fn numpy_seed_sequence_u64x4(seed: u64) -> [u64; 4] {
    let mut ent = [0u32; 2];
    let ent_len = if seed <= u32::MAX as u64 {
        ent[0] = seed as u32;
        1usize
    } else {
        ent[0] = seed as u32;
        ent[1] = (seed >> 32) as u32;
        2usize
    };

    let mut pool = [0u32; 4];
    let mut hc = SEED_SEQ_INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        let v = if i < ent_len { ent[i] } else { 0 };
        *slot = seed_seq_hashmix(v, &mut hc);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                let v = seed_seq_hashmix(pool[i_src], &mut hc);
                pool[i_dst] = seed_seq_mix(pool[i_dst], v);
            }
        }
    }

    let mut words = [0u32; 8];
    let mut hc_b = SEED_SEQ_INIT_B;
    for (i, dst) in words.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hc_b;
        hc_b = hc_b.wrapping_mul(SEED_SEQ_MULT_B);
        v = v.wrapping_mul(hc_b);
        *dst = v ^ (v >> 16);
    }

    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32);
    }
    out
}

struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    fn from_numpy_seed(seed: u64) -> Self {
        let w = numpy_seed_sequence_u64x4(seed);
        let initstate = (u128::from(w[0]) << 64) | u128::from(w[1]);
        let initseq = (u128::from(w[2]) << 64) | u128::from(w[3]);
        let inc = (initseq << 1) | 1;
        let mut rng = Self { state: 0, inc };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG64_MULTIPLIER)
            .wrapping_add(self.inc);
    }

    fn next_u64(&mut self) -> u64 {
        self.step();
        let xorshifted = ((self.state >> 64) ^ self.state) as u64;
        let rot = (self.state >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Exact match to NumPy's `bounded_lemire_uint64` over `[0, bound)`.
    fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        let rng = bound - 1;
        if rng == 0 {
            return 0;
        }
        let n = u128::from(bound);
        let n64 = bound;
        loop {
            let r = u128::from(self.next_u64());
            let m = r * n;
            let low = m as u64;
            if low < n64 {
                let mut t = n64.wrapping_neg();
                if t >= n64 {
                    t -= n64;
                    if t >= n64 {
                        t %= n64;
                    }
                }
                if low < t {
                    continue;
                }
            }
            return (m >> 64) as u64;
        }
    }
}

/// Derive deterministic odd N-gram hash multipliers for one Engram module.
///
/// Matches `np.random.default_rng(engram_seed + 10007 * layer_id_1based).integers(0, bound, size=ngram_size) * 2 + 1`
/// where `bound = max(1, (i64::MAX / compressed_vocab_size) / 2)`.
pub fn derive_engram_multipliers(
    engram_seed: u64,
    layer_id_1based: u64,
    compressed_vocab_size: usize,
    ngram_size: usize,
) -> Result<Vec<u64>, EngramError> {
    if compressed_vocab_size == 0 {
        return Err(EngramError::ZeroDimension("compressed_vocab_size"));
    }
    if ngram_size == 0 {
        return Err(EngramError::ZeroDimension("ngram_size"));
    }
    let layer_offset = ENGRAM_SEED_STRIDE
        .checked_mul(layer_id_1based)
        .ok_or(EngramError::SizeOverflow)?;
    let seed = engram_seed
        .checked_add(layer_offset)
        .ok_or(EngramError::SizeOverflow)?;
    let bound = (((i64::MAX as u64) / (compressed_vocab_size as u64)) / 2).max(1);
    let mut rng = Pcg64::from_numpy_seed(seed);
    let mut mults = Vec::with_capacity(ngram_size);
    for _ in 0..ngram_size {
        let v = rng.next_bounded_u64(bound);
        mults.push(v.wrapping_mul(2).wrapping_add(1));
    }
    Ok(mults)
}

// ---------------------------------------------------------------------------
// 2. Deterministic Rolling-XOR N-Gram & Tree-Aware Engram Hasher
// ---------------------------------------------------------------------------

/// Per-module Engram hash parameters (multipliers, per-head primes, per-head row offsets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramModuleSpec {
    /// Rolling-XOR multipliers `[m0, m1, m2]` (`r1 = (t0*m0)^(t1*m1)`, `r2 = r1^(t2*m2)`).
    pub multipliers: [u64; DEFAULT_ENGRAM_NGRAM_SIZE],
    /// Modulo primes for each head (`[heads_per_ngram]` bigram + `[heads_per_ngram]` trigram).
    pub head_primes: Vec<u64>,
    /// Row offsets added after `% head_primes[h]` (module-local from `0` or global across modules).
    pub head_offsets: Vec<u64>,
}

impl EngramModuleSpec {
    /// Construct a module spec by deriving its deterministic PRNG multipliers and
    /// accumulating `head_offsets` sequentially starting at `base_offset`.
    pub fn from_head_primes(
        engram_seed: u64,
        layer_id_1based: u64,
        compressed_vocab_size: usize,
        head_primes: Vec<u64>,
        base_offset: u64,
    ) -> Result<Self, EngramError> {
        if head_primes.is_empty() || !head_primes.len().is_multiple_of(2) {
            return Err(EngramError::InvalidParameter(
                "head_primes must be non-empty with an even number of heads (bigram + trigram)",
            ));
        }
        let mut head_offsets = Vec::with_capacity(head_primes.len());
        let mut cursor = base_offset;
        for &p in &head_primes {
            if p == 0 {
                return Err(EngramError::InvalidParameter("head prime must be non-zero"));
            }
            head_offsets.push(cursor);
            cursor = cursor.checked_add(p).ok_or(EngramError::SizeOverflow)?;
        }
        let mults = derive_engram_multipliers(
            engram_seed,
            layer_id_1based,
            compressed_vocab_size,
            DEFAULT_ENGRAM_NGRAM_SIZE,
        )?;
        Ok(Self {
            multipliers: [mults[0], mults[1], mults[2]],
            head_primes,
            head_offsets,
        })
    }

    /// Total rows spanned by this module (`sum(head_primes)`).
    pub fn total_rows(&self) -> Result<u64, EngramError> {
        self.head_primes
            .iter()
            .try_fold(0u64, |acc, &p| acc.checked_add(p))
            .ok_or(EngramError::SizeOverflow)
    }

    /// Validate primes and offset alignment.
    pub fn validate(&self, expected_heads: usize) -> Result<(), EngramError> {
        if self.head_primes.len() != expected_heads {
            return Err(EngramError::ShapeMismatch {
                field: "head_primes",
                expected: expected_heads,
                actual: self.head_primes.len(),
            });
        }
        if self.head_offsets.len() != expected_heads {
            return Err(EngramError::ShapeMismatch {
                field: "head_offsets",
                expected: expected_heads,
                actual: self.head_offsets.len(),
            });
        }
        for (&p, &off) in self.head_primes.iter().zip(self.head_offsets.iter()) {
            if p == 0 {
                return Err(EngramError::InvalidParameter("head prime must be non-zero"));
            }
            off.checked_add(p).ok_or(EngramError::SizeOverflow)?;
        }
        Ok(())
    }
}

/// Deterministic N-gram Engram hasher supporting contiguous sequences,
/// speculative verification trees, and image-token masking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramHasher {
    token_map: Vec<i32>,
    pad_token_id: i32,
    pad_cid: u64,
    heads_per_ngram: usize,
    modules: Vec<EngramModuleSpec>,
}

impl EngramHasher {
    /// Construct a validated Engram hasher from `token_map` (`engram_lookup_table`),
    /// `pad_token_id`, `heads_per_ngram` (typically `8` => `16` total heads), and per-module specs.
    pub fn new(
        token_map: Vec<i32>,
        pad_token_id: i32,
        heads_per_ngram: usize,
        modules: Vec<EngramModuleSpec>,
    ) -> Result<Self, EngramError> {
        if token_map.is_empty() {
            return Err(EngramError::ZeroDimension("token_map"));
        }
        if heads_per_ngram == 0 {
            return Err(EngramError::ZeroDimension("heads_per_ngram"));
        }
        if modules.is_empty() {
            return Err(EngramError::ZeroDimension("modules"));
        }
        let pad_idx = usize::try_from(pad_token_id).map_err(|_| {
            EngramError::InvalidParameter("pad_token_id must be non-negative and within token_map")
        })?;
        let pad_raw = *token_map
            .get(pad_idx)
            .ok_or(EngramError::IndexOutOfBounds {
                field: "pad_token_id",
                index: pad_idx,
                len: token_map.len(),
            })?;
        if pad_raw < 0 {
            return Err(EngramError::InvalidParameter(
                "token_map[pad_token_id] must be non-negative",
            ));
        }
        let num_heads = heads_per_ngram
            .checked_mul(2)
            .ok_or(EngramError::SizeOverflow)?;
        for spec in &modules {
            spec.validate(num_heads)?;
        }
        Ok(Self {
            token_map,
            pad_token_id,
            pad_cid: pad_raw as u64,
            heads_per_ngram,
            modules,
        })
    }

    /// Compressed pad token ID (`token_map[pad_token_id]`).
    pub const fn pad_cid(&self) -> u64 {
        self.pad_cid
    }

    /// Raw `pad_token_id`.
    pub const fn pad_token_id(&self) -> i32 {
        self.pad_token_id
    }

    /// Heads per N-gram order (default `8`).
    pub const fn heads_per_ngram(&self) -> usize {
        self.heads_per_ngram
    }

    /// Total heads per module (`2 * heads_per_ngram`, default `16`).
    pub const fn num_heads(&self) -> usize {
        self.heads_per_ngram * 2
    }

    /// Number of Engram modules.
    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    /// Borrow a module's hash specification.
    pub fn module_spec(&self, module_idx: usize) -> Option<&EngramModuleSpec> {
        self.modules.get(module_idx)
    }

    /// Map a raw token ID through `token_map`, returning `None` for out-of-range
    /// or negative (dead) entries.
    #[inline]
    pub fn map_token(&self, token_id: i32) -> Option<u64> {
        let idx = usize::try_from(token_id).ok()?;
        let cid = *self.token_map.get(idx)?;
        (cid >= 0).then_some(cid as u64)
    }

    #[inline]
    fn write_token_heads(
        &self,
        spec: &EngramModuleSpec,
        trigram: [Option<u64>; 3],
        row_ids: &mut [u64],
        valid: &mut [u8],
    ) {
        let [c0, c1, c2] = trigram;
        let dead = c0.is_none();
        let t0 = c0.unwrap_or(self.pad_cid);
        let t1 = c1.unwrap_or(self.pad_cid);
        let t2 = c2.unwrap_or(self.pad_cid);
        let [m0, m1, m2] = spec.multipliers;
        let r1 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let r2 = r1 ^ t2.wrapping_mul(m2);
        let heads_per_ngram = self.heads_per_ngram;
        for h in 0..heads_per_ngram {
            row_ids[h] = (r1 % spec.head_primes[h]).wrapping_add(spec.head_offsets[h]);
            let th = heads_per_ngram + h;
            row_ids[th] = (r2 % spec.head_primes[th]).wrapping_add(spec.head_offsets[th]);
        }
        valid.fill(u8::from(!dead));
    }

    /// Hash tokens `tokens[start..end]` for `module_idx`, reading history from
    /// `tokens[i - 1]` and `tokens[i - 2]` (substituting `pad_cid` for positions `< 0`
    /// or dead tokens).
    ///
    /// Writes `[(end - start) * num_heads]` into `row_ids_out` and `valid_out`
    /// (`0` for dead tokens, `1` for valid tokens).
    pub fn hash_tokens(
        &self,
        module_idx: usize,
        tokens: &[i32],
        start: usize,
        end: usize,
        row_ids_out: &mut [u64],
        valid_out: &mut [u8],
    ) -> Result<(), EngramError> {
        let spec = self
            .modules
            .get(module_idx)
            .ok_or(EngramError::IndexOutOfBounds {
                field: "module_idx",
                index: module_idx,
                len: self.modules.len(),
            })?;
        if start > end || end > tokens.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "token_range",
                index: end,
                len: tokens.len(),
            });
        }
        let count = end - start;
        let num_heads = self.num_heads();
        let expected = count
            .checked_mul(num_heads)
            .ok_or(EngramError::SizeOverflow)?;
        if row_ids_out.len() != expected {
            return Err(EngramError::ShapeMismatch {
                field: "row_ids_out",
                expected,
                actual: row_ids_out.len(),
            });
        }
        if valid_out.len() != expected {
            return Err(EngramError::ShapeMismatch {
                field: "valid_out",
                expected,
                actual: valid_out.len(),
            });
        }

        for (local_idx, pos) in (start..end).enumerate() {
            let c0 = self.map_token(tokens[pos]);
            let c1 = pos.checked_sub(1).and_then(|j| self.map_token(tokens[j]));
            let c2 = pos.checked_sub(2).and_then(|j| self.map_token(tokens[j]));
            let base = local_idx * num_heads;
            self.write_token_heads(
                spec,
                [c0, c1, c2],
                &mut row_ids_out[base..base + num_heads],
                &mut valid_out[base..base + num_heads],
            );
        }
        Ok(())
    }

    /// Tree-aware N-gram hashing for speculative tree verification rooted at
    /// `prefix_len` inside `prefix_tokens`.
    ///
    /// Node `i` (`0..tree_tokens.len()`) has parent `tree_parents[i]`:
    /// - `< 0`: root attached after `prefix_tokens[..prefix_len]` (ancestors are
    ///   `prefix_tokens[prefix_len - 1]` and `prefix_tokens[prefix_len - 2]`).
    /// - `0 <= p1 < i`: parent is `tree_tokens[p1]`; grandparent is
    ///   `tree_tokens[tree_parents[p1]]` if `tree_parents[p1] >= 0`, else
    ///   `prefix_tokens[prefix_len - 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hash_tree(
        &self,
        module_idx: usize,
        prefix_tokens: &[i32],
        prefix_len: usize,
        tree_tokens: &[i32],
        tree_parents: &[i32],
        row_ids_out: &mut [u64],
        valid_out: &mut [u8],
    ) -> Result<(), EngramError> {
        let spec = self
            .modules
            .get(module_idx)
            .ok_or(EngramError::IndexOutOfBounds {
                field: "module_idx",
                index: module_idx,
                len: self.modules.len(),
            })?;
        if prefix_len > prefix_tokens.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "prefix_len",
                index: prefix_len,
                len: prefix_tokens.len(),
            });
        }
        let count = tree_tokens.len();
        if tree_parents.len() != count {
            return Err(EngramError::ShapeMismatch {
                field: "tree_parents",
                expected: count,
                actual: tree_parents.len(),
            });
        }
        let num_heads = self.num_heads();
        let expected = count
            .checked_mul(num_heads)
            .ok_or(EngramError::SizeOverflow)?;
        if row_ids_out.len() != expected {
            return Err(EngramError::ShapeMismatch {
                field: "row_ids_out",
                expected,
                actual: row_ids_out.len(),
            });
        }
        if valid_out.len() != expected {
            return Err(EngramError::ShapeMismatch {
                field: "valid_out",
                expected,
                actual: valid_out.len(),
            });
        }

        for (node, &parent) in tree_parents.iter().enumerate() {
            if parent >= 0 && (parent as usize) >= node {
                return Err(EngramError::InvalidTreeParent { node, parent });
            }
        }

        let prefix_cid = |offset_back: usize| -> Option<u64> {
            prefix_len
                .checked_sub(offset_back)
                .and_then(|pos| self.map_token(prefix_tokens[pos]))
        };

        for i in 0..count {
            let c0 = self.map_token(tree_tokens[i]);
            let p1 = tree_parents[i];
            let (c1, c2) = if p1 >= 0 {
                let p1_idx = p1 as usize;
                let c1_val = self.map_token(tree_tokens[p1_idx]);
                let p2 = tree_parents[p1_idx];
                let c2_val = if p2 >= 0 {
                    self.map_token(tree_tokens[p2 as usize])
                } else {
                    prefix_cid(1)
                };
                (c1_val, c2_val)
            } else {
                (prefix_cid(1), prefix_cid(2))
            };
            let base = i * num_heads;
            self.write_token_heads(
                spec,
                [c0, c1, c2],
                &mut row_ids_out[base..base + num_heads],
                &mut valid_out[base..base + num_heads],
            );
        }
        Ok(())
    }
}

/// Zero all `num_heads` validity entries for every token where `is_masked[t]` is `true`
/// (e.g., multimodal image placeholder tokens).
pub fn mask_engram_valid(
    valid: &mut [u8],
    num_heads: usize,
    is_masked: &[bool],
) -> Result<(), EngramError> {
    if num_heads == 0 {
        return Err(EngramError::ZeroDimension("num_heads"));
    }
    let expected = is_masked
        .len()
        .checked_mul(num_heads)
        .ok_or(EngramError::SizeOverflow)?;
    if valid.len() != expected {
        return Err(EngramError::ShapeMismatch {
            field: "valid",
            expected,
            actual: valid.len(),
        });
    }
    for (tok, &masked) in is_masked.iter().enumerate() {
        if masked {
            let base = tok * num_heads;
            valid[base..base + num_heads].fill(0);
        }
    }
    Ok(())
}

/// Zero all `num_heads` validity entries for every token equal to `masked_token_id`
/// (e.g., `image_token_id`).
pub fn mask_engram_valid_token_id(
    valid: &mut [u8],
    num_heads: usize,
    tokens: &[i32],
    masked_token_id: i32,
) -> Result<(), EngramError> {
    if num_heads == 0 {
        return Err(EngramError::ZeroDimension("num_heads"));
    }
    let expected = tokens
        .len()
        .checked_mul(num_heads)
        .ok_or(EngramError::SizeOverflow)?;
    if valid.len() != expected {
        return Err(EngramError::ShapeMismatch {
            field: "valid",
            expected,
            actual: valid.len(),
        });
    }
    for (tok, &tok_id) in tokens.iter().enumerate() {
        if tok_id == masked_token_id {
            let base = tok * num_heads;
            valid[base..base + num_heads].fill(0);
        }
    }
    Ok(())
}

/// Controls how dead or out-of-range history positions affect longer N-gram shifts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngramHistoryPolicy {
    /// Each shift `s` independently substitutes `pad_cid` when dead (legacy `hy4_flash` 3-gram behavior).
    Independent,
    /// Once shift `s` is dead/missing, every longer shift `> s` is also blocked to `pad_cid`
    /// (matches `deepseek41.cpp` `engram_hash`).
    #[default]
    CascadeBlocked,
}

fn validate_ngram_size(ngram_size: usize) -> Result<(), EngramError> {
    if !(2..=MAX_ENGRAM_NGRAM_SIZE).contains(&ngram_size) {
        return Err(EngramError::InvalidParameter("ngram_size must be in 2..=4"));
    }
    Ok(())
}

fn validate_head_primes_and_offsets(
    head_primes: &[u64],
    head_offsets: &[u64],
    expected_heads: usize,
) -> Result<(), EngramError> {
    if head_primes.len() != expected_heads {
        return Err(EngramError::ShapeMismatch {
            field: "head_primes",
            expected: expected_heads,
            actual: head_primes.len(),
        });
    }
    if head_offsets.len() != expected_heads {
        return Err(EngramError::ShapeMismatch {
            field: "head_offsets",
            expected: expected_heads,
            actual: head_offsets.len(),
        });
    }
    for (&p, &off) in head_primes.iter().zip(head_offsets.iter()) {
        if p == 0 {
            return Err(EngramError::InvalidParameter("head prime must be non-zero"));
        }
        off.checked_add(p).ok_or(EngramError::SizeOverflow)?;
    }
    Ok(())
}

fn build_sequential_head_offsets(
    head_primes: &[u64],
    base_offset: u64,
) -> Result<Vec<u64>, EngramError> {
    let mut head_offsets = Vec::with_capacity(head_primes.len());
    let mut cursor = base_offset;
    for &p in head_primes {
        if p == 0 {
            return Err(EngramError::InvalidParameter("head prime must be non-zero"));
        }
        head_offsets.push(cursor);
        cursor = cursor.checked_add(p).ok_or(EngramError::SizeOverflow)?;
    }
    Ok(head_offsets)
}

/// Generalized per-module Engram hash parameters supporting `2..=4`-gram orders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramNgramModuleSpec {
    /// Maximum N-gram order for this module (`2`, `3`, or `4`).
    pub ngram_size: usize,
    /// Rolling-XOR multipliers (`multipliers[..ngram_size]` are active).
    pub multipliers: [u64; MAX_ENGRAM_NGRAM_SIZE],
    /// Modulo primes for each head (`(ngram_size - 1) * heads_per_ngram`).
    pub head_primes: Vec<u64>,
    /// Row offsets added after `% head_primes[h]`.
    pub head_offsets: Vec<u64>,
}

impl EngramNgramModuleSpec {
    /// Construct a generalized module spec from explicit `multipliers`, `head_primes`, and `head_offsets`.
    pub fn new(
        ngram_size: usize,
        multipliers: &[u64],
        head_primes: Vec<u64>,
        head_offsets: Vec<u64>,
    ) -> Result<Self, EngramError> {
        validate_ngram_size(ngram_size)?;
        if multipliers.len() != ngram_size {
            return Err(EngramError::ShapeMismatch {
                field: "multipliers",
                expected: ngram_size,
                actual: multipliers.len(),
            });
        }
        let orders = ngram_size - 1;
        if head_primes.is_empty() || !head_primes.len().is_multiple_of(orders) {
            return Err(EngramError::InvalidParameter(
                "head_primes must be non-empty and divisible by (ngram_size - 1)",
            ));
        }
        validate_head_primes_and_offsets(&head_primes, &head_offsets, head_primes.len())?;
        let mut packed = [0u64; MAX_ENGRAM_NGRAM_SIZE];
        packed[..ngram_size].copy_from_slice(multipliers);
        Ok(Self {
            ngram_size,
            multipliers: packed,
            head_primes,
            head_offsets,
        })
    }

    /// Construct a generalized module spec by deriving its deterministic PRNG multipliers
    /// and accumulating `head_offsets` sequentially starting at `base_offset`.
    pub fn from_head_primes(
        engram_seed: u64,
        layer_id_1based: u64,
        compressed_vocab_size: usize,
        ngram_size: usize,
        head_primes: Vec<u64>,
        base_offset: u64,
    ) -> Result<Self, EngramError> {
        validate_ngram_size(ngram_size)?;
        let orders = ngram_size - 1;
        if head_primes.is_empty() || !head_primes.len().is_multiple_of(orders) {
            return Err(EngramError::InvalidParameter(
                "head_primes must be non-empty and divisible by (ngram_size - 1)",
            ));
        }
        let head_offsets = build_sequential_head_offsets(&head_primes, base_offset)?;
        let mults = derive_engram_multipliers(
            engram_seed,
            layer_id_1based,
            compressed_vocab_size,
            ngram_size,
        )?;
        Self::new(ngram_size, &mults, head_primes, head_offsets)
    }

    /// Promote a legacy 3-gram [`EngramModuleSpec`] into a generalized module spec.
    pub fn from_module_spec(spec: &EngramModuleSpec) -> Self {
        let mut multipliers = [0u64; MAX_ENGRAM_NGRAM_SIZE];
        multipliers[..DEFAULT_ENGRAM_NGRAM_SIZE].copy_from_slice(&spec.multipliers);
        Self {
            ngram_size: DEFAULT_ENGRAM_NGRAM_SIZE,
            multipliers,
            head_primes: spec.head_primes.clone(),
            head_offsets: spec.head_offsets.clone(),
        }
    }

    /// Active rolling-XOR multipliers (`len == self.ngram_size`).
    pub fn active_multipliers(&self) -> &[u64] {
        &self.multipliers[..self.ngram_size]
    }

    /// Total rows spanned by this module (`sum(head_primes)`).
    pub fn total_rows(&self) -> Result<u64, EngramError> {
        self.head_primes
            .iter()
            .try_fold(0u64, |acc, &p| acc.checked_add(p))
            .ok_or(EngramError::SizeOverflow)
    }

    /// Validate N-gram order, prime counts, and offset bounds.
    pub fn validate(
        &self,
        expected_ngram_size: usize,
        expected_heads: usize,
    ) -> Result<(), EngramError> {
        validate_ngram_size(self.ngram_size)?;
        if self.ngram_size != expected_ngram_size {
            return Err(EngramError::InvalidParameter(
                "module ngram_size disagrees with hasher ngram_size",
            ));
        }
        validate_head_primes_and_offsets(&self.head_primes, &self.head_offsets, expected_heads)
    }
}

/// Generalized deterministic N-gram Engram hasher supporting `2..=4`-gram orders
/// (3-token history and up to 4 rolling-XOR multipliers), configurable token-compression
/// mapping, per-head prime moduli, and speculative tree verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramNgramHasher {
    token_map: Vec<i32>,
    pad_token_id: i32,
    pad_cid: u64,
    ngram_size: usize,
    heads_per_ngram: usize,
    history_policy: EngramHistoryPolicy,
    modules: Vec<EngramNgramModuleSpec>,
}

impl EngramNgramHasher {
    /// Construct a validated generalized Engram hasher with [`EngramHistoryPolicy::CascadeBlocked`].
    pub fn new(
        token_map: Vec<i32>,
        pad_token_id: i32,
        ngram_size: usize,
        heads_per_ngram: usize,
        modules: Vec<EngramNgramModuleSpec>,
    ) -> Result<Self, EngramError> {
        validate_ngram_size(ngram_size)?;
        if token_map.is_empty() {
            return Err(EngramError::ZeroDimension("token_map"));
        }
        if heads_per_ngram == 0 {
            return Err(EngramError::ZeroDimension("heads_per_ngram"));
        }
        if modules.is_empty() {
            return Err(EngramError::ZeroDimension("modules"));
        }
        let pad_idx = usize::try_from(pad_token_id).map_err(|_| {
            EngramError::InvalidParameter("pad_token_id must be non-negative and within token_map")
        })?;
        let pad_raw = *token_map
            .get(pad_idx)
            .ok_or(EngramError::IndexOutOfBounds {
                field: "pad_token_id",
                index: pad_idx,
                len: token_map.len(),
            })?;
        if pad_raw < 0 {
            return Err(EngramError::InvalidParameter(
                "token_map[pad_token_id] must be non-negative",
            ));
        }
        let num_heads = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .ok_or(EngramError::SizeOverflow)?;
        for spec in &modules {
            spec.validate(ngram_size, num_heads)?;
        }
        Ok(Self {
            token_map,
            pad_token_id,
            pad_cid: pad_raw as u64,
            ngram_size,
            heads_per_ngram,
            history_policy: EngramHistoryPolicy::CascadeBlocked,
            modules,
        })
    }

    /// Select how dead or out-of-range historical tokens propagate across longer shifts.
    pub const fn with_history_policy(mut self, policy: EngramHistoryPolicy) -> Self {
        self.history_policy = policy;
        self
    }

    /// Compressed pad token ID (`token_map[pad_token_id]`).
    pub const fn pad_cid(&self) -> u64 {
        self.pad_cid
    }

    /// Raw `pad_token_id`.
    pub const fn pad_token_id(&self) -> i32 {
        self.pad_token_id
    }

    /// Maximum N-gram order (`2`, `3`, or `4`).
    pub const fn ngram_size(&self) -> usize {
        self.ngram_size
    }

    /// Number of prior history tokens required (`ngram_size - 1`, up to `3`).
    pub const fn history_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// Heads per N-gram order.
    pub const fn heads_per_ngram(&self) -> usize {
        self.heads_per_ngram
    }

    /// Total heads per module (`(ngram_size - 1) * heads_per_ngram`).
    pub const fn num_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// History dead-token propagation policy.
    pub const fn history_policy(&self) -> EngramHistoryPolicy {
        self.history_policy
    }

    /// Number of Engram modules.
    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    /// Borrow a module's hash specification.
    pub fn module_spec(&self, module_idx: usize) -> Option<&EngramNgramModuleSpec> {
        self.modules.get(module_idx)
    }

    /// Map a raw token ID through `token_map`, returning `None` for out-of-range
    /// or negative (dead) entries.
    #[inline]
    pub fn map_token(&self, token_id: i32) -> Option<u64> {
        let idx = usize::try_from(token_id).ok()?;
        let cid = *self.token_map.get(idx)?;
        (cid >= 0).then_some(cid as u64)
    }

    #[inline]
    fn write_ngram_heads(
        &self,
        spec: &EngramNgramModuleSpec,
        cids: &[Option<u64>; MAX_ENGRAM_NGRAM_SIZE],
        row_ids: &mut [u64],
        valid: &mut [u8],
    ) {
        let dead = cids[0].is_none();
        let mut blocked = dead;
        let mut toks = [self.pad_cid; MAX_ENGRAM_NGRAM_SIZE];
        toks[0] = if dead {
            self.pad_cid
        } else {
            cids[0].unwrap_or(self.pad_cid)
        };
        for (tok_slot, &c) in toks[..self.ngram_size]
            .iter_mut()
            .zip(cids[..self.ngram_size].iter())
            .skip(1)
        {
            match self.history_policy {
                EngramHistoryPolicy::CascadeBlocked => {
                    blocked = blocked || c.is_none();
                    *tok_slot = if blocked {
                        self.pad_cid
                    } else {
                        c.unwrap_or(self.pad_cid)
                    };
                }
                EngramHistoryPolicy::Independent => {
                    *tok_slot = c.unwrap_or(self.pad_cid);
                }
            }
        }

        let mut rolling = toks[0].wrapping_mul(spec.multipliers[0]);
        for (o_idx, (&tok, &mult)) in toks[1..self.ngram_size]
            .iter()
            .zip(spec.multipliers[1..self.ngram_size].iter())
            .enumerate()
        {
            rolling ^= tok.wrapping_mul(mult);
            let base_col = o_idx * self.heads_per_ngram;
            for (dst, (&prime, &offset)) in row_ids[base_col..base_col + self.heads_per_ngram]
                .iter_mut()
                .zip(
                    spec.head_primes[base_col..base_col + self.heads_per_ngram]
                        .iter()
                        .zip(spec.head_offsets[base_col..base_col + self.heads_per_ngram].iter()),
                )
            {
                *dst = (rolling % prime).wrapping_add(offset);
            }
        }
        valid.fill(u8::from(!dead));
    }

    /// Hash `tokens[start..end]` for `module_idx`, reading up to `ngram_size - 1` prior tokens.
    pub fn hash_tokens(
        &self,
        module_idx: usize,
        tokens: &[i32],
        start: usize,
        end: usize,
        row_ids_out: &mut [u64],
        valid_out: &mut [u8],
    ) -> Result<(), EngramError> {
        let spec = self
            .modules
            .get(module_idx)
            .ok_or(EngramError::IndexOutOfBounds {
                field: "module_idx",
                index: module_idx,
                len: self.modules.len(),
            })?;
        if start > end || end > tokens.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "token_range",
                index: end,
                len: tokens.len(),
            });
        }
        let count = end - start;
        let num_heads = self.num_heads();
        let expected = count
            .checked_mul(num_heads)
            .ok_or(EngramError::SizeOverflow)?;
        check_len("row_ids_out", expected, row_ids_out.len())?;
        check_len("valid_out", expected, valid_out.len())?;

        for (local_idx, pos) in (start..end).enumerate() {
            let mut cids = [None; MAX_ENGRAM_NGRAM_SIZE];
            cids[0] = self.map_token(tokens[pos]);
            for (s, slot) in cids.iter_mut().enumerate().take(self.ngram_size).skip(1) {
                *slot = pos.checked_sub(s).and_then(|j| self.map_token(tokens[j]));
            }
            let base = local_idx * num_heads;
            self.write_ngram_heads(
                spec,
                &cids,
                &mut row_ids_out[base..base + num_heads],
                &mut valid_out[base..base + num_heads],
            );
        }
        Ok(())
    }

    /// Tree-aware N-gram hashing up to `max_ngram <= 4` rooted at `prefix_len` inside `prefix_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn hash_tree(
        &self,
        module_idx: usize,
        prefix_tokens: &[i32],
        prefix_len: usize,
        tree_tokens: &[i32],
        tree_parents: &[i32],
        row_ids_out: &mut [u64],
        valid_out: &mut [u8],
    ) -> Result<(), EngramError> {
        let spec = self
            .modules
            .get(module_idx)
            .ok_or(EngramError::IndexOutOfBounds {
                field: "module_idx",
                index: module_idx,
                len: self.modules.len(),
            })?;
        if prefix_len > prefix_tokens.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "prefix_len",
                index: prefix_len,
                len: prefix_tokens.len(),
            });
        }
        let count = tree_tokens.len();
        check_len("tree_parents", count, tree_parents.len())?;
        let num_heads = self.num_heads();
        let expected = count
            .checked_mul(num_heads)
            .ok_or(EngramError::SizeOverflow)?;
        check_len("row_ids_out", expected, row_ids_out.len())?;
        check_len("valid_out", expected, valid_out.len())?;

        for (node, &parent) in tree_parents.iter().enumerate() {
            if parent >= 0 && (parent as usize) >= node {
                return Err(EngramError::InvalidTreeParent { node, parent });
            }
        }

        let prefix_cid = |offset_back: usize| -> Option<u64> {
            prefix_len
                .checked_sub(offset_back)
                .and_then(|pos| self.map_token(prefix_tokens[pos]))
        };

        for i in 0..count {
            let mut cids = [None; MAX_ENGRAM_NGRAM_SIZE];
            cids[0] = self.map_token(tree_tokens[i]);
            let mut cur_node = i as i32;
            let mut prefix_back = 0usize;
            for cid_slot in cids.iter_mut().take(self.ngram_size).skip(1) {
                if cur_node >= 0 {
                    let parent = tree_parents[cur_node as usize];
                    if parent >= 0 {
                        *cid_slot = self.map_token(tree_tokens[parent as usize]);
                        cur_node = parent;
                    } else {
                        cur_node = -1;
                        prefix_back = 1;
                        *cid_slot = prefix_cid(1);
                    }
                } else {
                    prefix_back += 1;
                    *cid_slot = prefix_cid(prefix_back);
                }
            }
            let base = i * num_heads;
            self.write_ngram_heads(
                spec,
                &cids,
                &mut row_ids_out[base..base + num_heads],
                &mut valid_out[base..base + num_heads],
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 3. Bounded Host-RAM Clock LRU Cache for `(module, row_id) -> [u16; 96]`
// ---------------------------------------------------------------------------

/// Cache key identifying one row inside one Engram module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngramRowKey {
    /// Zero-based Engram module index (`0..num_modules`).
    pub module: u16,
    /// Row index within the module (or global table).
    pub row_id: u64,
}

impl EngramRowKey {
    /// Create a new `(module, row_id)` cache key.
    pub const fn new(module: u16, row_id: u64) -> Self {
        Self { module, row_id }
    }
}

/// Snapshot of [`EngramClockCache`] hit/miss/eviction counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub len: usize,
    pub capacity: usize,
}

impl EngramCacheStats {
    /// Fraction of lookups satisfied from the cache (`0.0` if no lookups).
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

/// Conservative per-slot host-RAM footprint (BF16 row + key + clock bit + map entry).
pub const ENGRAM_CACHE_SLOT_BYTES: usize =
    ENGRAM_ROW_DIM * size_of::<u16>() + size_of::<Option<EngramRowKey>>() + size_of::<bool>() + 32;

/// Bounded host-RAM Clock (second-chance) LRU cache mapping
/// `(module, row_id)` to `[u16; ENGRAM_ROW_DIM]` (`96`-element BF16 rows).
#[derive(Debug, Clone)]
pub struct EngramClockCache {
    capacity: usize,
    keys: Vec<Option<EngramRowKey>>,
    referenced: Vec<bool>,
    rows: Vec<[u16; ENGRAM_ROW_DIM]>,
    index: HashMap<EngramRowKey, usize>,
    hand: usize,
    len: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl EngramClockCache {
    /// Allocate a Clock LRU cache holding at most `capacity` BF16 rows.
    ///
    /// `capacity == 0` disables caching cleanly (every lookup misses; inserts are no-ops).
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            keys: vec![None; capacity],
            referenced: vec![false; capacity],
            rows: vec![[0u16; ENGRAM_ROW_DIM]; capacity],
            index: HashMap::with_capacity(capacity),
            hand: 0,
            len: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Allocate a Clock LRU cache sized to stay within `max_bytes` of host RAM.
    pub fn with_byte_budget(max_bytes: usize) -> Self {
        Self::new(max_bytes / ENGRAM_CACHE_SLOT_BYTES)
    }

    /// Maximum cached rows.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Currently resident cached rows (`<= capacity`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no rows are cached.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Estimated host-RAM budget in bytes for the configured capacity.
    pub const fn estimated_bytes(&self) -> usize {
        self.capacity.saturating_mul(ENGRAM_CACHE_SLOT_BYTES)
    }

    /// Look up `key`, marking its Clock reference bit and updating hit/miss stats.
    pub fn get(&mut self, key: EngramRowKey) -> Option<&[u16; ENGRAM_ROW_DIM]> {
        if let Some(&slot) = self.index.get(&key) {
            self.referenced[slot] = true;
            self.hits = self.hits.saturating_add(1);
            Some(&self.rows[slot])
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Inspect `key` without modifying reference bits or hit/miss statistics.
    pub fn peek(&self, key: EngramRowKey) -> Option<&[u16; ENGRAM_ROW_DIM]> {
        let &slot = self.index.get(&key)?;
        Some(&self.rows[slot])
    }

    /// Insert or refresh `(key, row)` under bounded Clock eviction.
    ///
    /// Returns the evicted key if an existing entry was replaced.
    pub fn insert(
        &mut self,
        key: EngramRowKey,
        row: &[u16; ENGRAM_ROW_DIM],
    ) -> Option<EngramRowKey> {
        if self.capacity == 0 {
            return None;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.rows[slot] = *row;
            self.referenced[slot] = true;
            return None;
        }
        if self.len < self.capacity {
            let slot = self.len;
            self.len += 1;
            self.keys[slot] = Some(key);
            self.rows[slot] = *row;
            self.referenced[slot] = true;
            self.index.insert(key, slot);
            return None;
        }

        // Clock second-chance sweep: clear referenced bits until finding an unreferenced victim.
        loop {
            let slot = self.hand;
            self.hand += 1;
            if self.hand == self.capacity {
                self.hand = 0;
            }
            if self.referenced[slot] {
                self.referenced[slot] = false;
                continue;
            }
            let evicted = self.keys[slot].take();
            if let Some(old_key) = evicted {
                self.index.remove(&old_key);
            }
            self.keys[slot] = Some(key);
            self.rows[slot] = *row;
            self.referenced[slot] = true;
            self.index.insert(key, slot);
            self.evictions = self.evictions.saturating_add(1);
            return evicted;
        }
    }

    /// Evict all resident entries while retaining allocated storage.
    pub fn clear(&mut self) {
        self.keys.fill(None);
        self.referenced.fill(false);
        self.index.clear();
        self.hand = 0;
        self.len = 0;
    }

    /// Snapshot current hit/miss/eviction counters.
    pub const fn stats(&self) -> EngramCacheStats {
        EngramCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            len: self.len,
            capacity: self.capacity,
        }
    }

    /// Reset hit/miss/eviction counters without modifying cached rows.
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }
}

/// Abstract row-level reader for external Engram embedding tables storing
/// arbitrary fixed-width raw byte rows (such as `144 B` `IQ4_NL` `dim = 256`
/// alongside `192 B` BF16 `dim = 96`).
pub trait RawEngramRowSource: Send + Sync {
    /// Number of declared Engram tables.
    fn table_count(&self) -> usize;

    /// Transformer layer ID bound to `table_index`.
    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Embedding vector width (`dim`, e.g. `96` or `256`) for `table_index`.
    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Total row count in `table_index`.
    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError>;

    /// Encoded byte width per row (`144` bytes for `IQ4_NL` `dim = 256`,
    /// `192` bytes for BF16 `dim = 96`).
    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Read one row into `dst` (which must have length `row_bytes(table_index)`).
    fn read_row_raw(&self, table_index: usize, row: u64, dst: &mut [u8])
        -> Result<(), EngramError>;
}

/// Conservative per-slot host-RAM footprint for a fixed-width raw-byte row cache.
pub const fn raw_engram_cache_slot_bytes(row_bytes: usize) -> usize {
    row_bytes + size_of::<Option<EngramRowKey>>() + size_of::<bool>() + 32
}

/// Bounded host-RAM Clock (second-chance) LRU cache storing arbitrary fixed-width
/// raw byte rows (`row_bytes`, e.g. `144 B` `IQ4_NL` rows) with `O(1)` lookup
/// and dynamic memory-pressure trimming.
#[derive(Debug, Clone)]
pub struct RawEngramClockCache {
    capacity: usize,
    row_bytes: usize,
    keys: Vec<Option<EngramRowKey>>,
    referenced: Vec<bool>,
    data: Vec<u8>,
    index: HashMap<EngramRowKey, usize>,
    free_slots: Vec<usize>,
    next_fresh_slot: usize,
    hand: usize,
    len: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl RawEngramClockCache {
    /// Allocate a Clock LRU cache holding at most `capacity` rows of `row_bytes` each.
    ///
    /// `capacity == 0` disables caching cleanly (`row_bytes` must still be non-zero).
    pub fn new(capacity: usize, row_bytes: usize) -> Result<Self, EngramError> {
        if row_bytes == 0 {
            return Err(EngramError::ZeroDimension("row_bytes"));
        }
        let data_len = capacity
            .checked_mul(row_bytes)
            .ok_or(EngramError::SizeOverflow)?;
        Ok(Self {
            capacity,
            row_bytes,
            keys: vec![None; capacity],
            referenced: vec![false; capacity],
            data: vec![0u8; data_len],
            index: HashMap::with_capacity(capacity),
            free_slots: Vec::new(),
            next_fresh_slot: 0,
            hand: 0,
            len: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    /// Allocate a Clock LRU cache sized to stay within `max_bytes` of host RAM.
    pub fn with_byte_budget(max_bytes: usize, row_bytes: usize) -> Result<Self, EngramError> {
        if row_bytes == 0 {
            return Err(EngramError::ZeroDimension("row_bytes"));
        }
        let slot_b = raw_engram_cache_slot_bytes(row_bytes);
        Self::new(max_bytes / slot_b, row_bytes)
    }

    /// Maximum cached rows.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Encoded byte width of each cached row.
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Conservative per-slot host-RAM footprint in bytes.
    pub const fn slot_bytes(&self) -> usize {
        raw_engram_cache_slot_bytes(self.row_bytes)
    }

    /// Currently resident cached rows (`<= capacity`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no rows are cached.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Estimated host-RAM budget in bytes for the configured capacity.
    pub const fn estimated_bytes(&self) -> usize {
        self.capacity.saturating_mul(self.slot_bytes())
    }

    /// Total raw payload bytes currently resident (`len * row_bytes`).
    pub const fn resident_payload_bytes(&self) -> usize {
        self.len.saturating_mul(self.row_bytes)
    }

    #[inline]
    fn slot_range(&self, slot: usize) -> std::ops::Range<usize> {
        let start = slot * self.row_bytes;
        start..start + self.row_bytes
    }

    /// Look up `key`, marking its Clock reference bit and updating hit/miss stats.
    pub fn get(&mut self, key: EngramRowKey) -> Option<&[u8]> {
        if let Some(&slot) = self.index.get(&key) {
            self.referenced[slot] = true;
            self.hits = self.hits.saturating_add(1);
            let range = self.slot_range(slot);
            Some(&self.data[range])
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Look up `key`, copying its raw row into `dst` on a cache hit.
    pub fn get_into(&mut self, key: EngramRowKey, dst: &mut [u8]) -> Result<bool, EngramError> {
        check_len("dst", self.row_bytes, dst.len())?;
        if let Some(row) = self.get(key) {
            dst.copy_from_slice(row);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Inspect `key` without modifying reference bits or hit/miss statistics.
    pub fn peek(&self, key: EngramRowKey) -> Option<&[u8]> {
        let &slot = self.index.get(&key)?;
        Some(&self.data[self.slot_range(slot)])
    }

    fn evict_one_clock(&mut self) -> Option<(usize, EngramRowKey)> {
        if self.len == 0 || self.capacity == 0 {
            return None;
        }
        loop {
            let slot = self.hand;
            self.hand += 1;
            if self.hand == self.capacity {
                self.hand = 0;
            }
            if self.keys[slot].is_none() {
                continue;
            }
            if self.referenced[slot] {
                self.referenced[slot] = false;
                continue;
            }
            let old_key = self.keys[slot].take()?;
            self.index.remove(&old_key);
            self.len -= 1;
            self.evictions = self.evictions.saturating_add(1);
            return Some((slot, old_key));
        }
    }

    /// Insert or refresh `(key, row)` under bounded Clock eviction.
    ///
    /// Returns the evicted key if an existing entry was replaced.
    pub fn insert(
        &mut self,
        key: EngramRowKey,
        row: &[u8],
    ) -> Result<Option<EngramRowKey>, EngramError> {
        check_len("row", self.row_bytes, row.len())?;
        if self.capacity == 0 {
            return Ok(None);
        }
        if let Some(&slot) = self.index.get(&key) {
            let range = self.slot_range(slot);
            self.data[range].copy_from_slice(row);
            self.referenced[slot] = true;
            return Ok(None);
        }
        if let Some(slot) = self.free_slots.pop() {
            let range = self.slot_range(slot);
            self.data[range].copy_from_slice(row);
            self.keys[slot] = Some(key);
            self.referenced[slot] = true;
            self.index.insert(key, slot);
            self.len += 1;
            return Ok(None);
        }
        if self.next_fresh_slot < self.capacity {
            let slot = self.next_fresh_slot;
            self.next_fresh_slot += 1;
            let range = self.slot_range(slot);
            self.data[range].copy_from_slice(row);
            self.keys[slot] = Some(key);
            self.referenced[slot] = true;
            self.index.insert(key, slot);
            self.len += 1;
            return Ok(None);
        }

        let Some((slot, evicted)) = self.evict_one_clock() else {
            return Ok(None);
        };
        let range = self.slot_range(slot);
        self.data[range].copy_from_slice(row);
        self.keys[slot] = Some(key);
        self.referenced[slot] = true;
        self.index.insert(key, slot);
        self.len += 1;
        Ok(Some(evicted))
    }

    /// Evict enough resident rows (in Clock second-chance order) to free at least
    /// `bytes_to_free` of raw payload bytes, returning the payload bytes evicted.
    pub fn evict_bytes(&mut self, bytes_to_free: usize) -> usize {
        if bytes_to_free == 0 || self.len == 0 {
            return 0;
        }
        let target_rows = bytes_to_free.div_ceil(self.row_bytes).min(self.len);
        let mut evicted_rows = 0usize;
        while evicted_rows < target_rows {
            let Some((slot, _)) = self.evict_one_clock() else {
                break;
            };
            self.free_slots.push(slot);
            evicted_rows += 1;
        }
        evicted_rows * self.row_bytes
    }

    /// Shrink cache capacity to fit within `max_bytes` of estimated host RAM,
    /// evicting excess rows in Clock order and releasing backing storage.
    ///
    /// Returns the reduction in [`Self::estimated_bytes`].
    pub fn shrink_to_bytes(&mut self, max_bytes: usize) -> usize {
        let slot_b = self.slot_bytes();
        let target_capacity = max_bytes / slot_b;
        if target_capacity >= self.capacity {
            return 0;
        }
        let old_estimated = self.estimated_bytes();
        while self.len > target_capacity {
            if self.evict_one_clock().is_none() {
                break;
            }
        }
        // Compact surviving entries into 0..self.len so backing buffers can shrink.
        let mut write_slot = 0usize;
        for read_slot in 0..self.capacity {
            if let Some(key) = self.keys[read_slot].take() {
                let ref_bit = self.referenced[read_slot];
                if write_slot != read_slot {
                    let src_start = read_slot * self.row_bytes;
                    let dst_start = write_slot * self.row_bytes;
                    self.data
                        .copy_within(src_start..src_start + self.row_bytes, dst_start);
                }
                self.keys[write_slot] = Some(key);
                self.referenced[write_slot] = ref_bit;
                self.index.insert(key, write_slot);
                write_slot += 1;
            }
        }
        debug_assert_eq!(write_slot, self.len);
        self.capacity = target_capacity;
        self.next_fresh_slot = self.len;
        self.free_slots.clear();
        self.hand = 0;

        self.keys.truncate(target_capacity);
        self.keys.shrink_to_fit();
        self.referenced.truncate(target_capacity);
        self.referenced.shrink_to_fit();
        self.data.truncate(target_capacity * self.row_bytes);
        self.data.shrink_to_fit();
        self.index.shrink_to_fit();

        old_estimated - self.estimated_bytes()
    }

    /// Evict all resident entries while retaining allocated storage.
    pub fn clear(&mut self) {
        self.keys.fill(None);
        self.referenced.fill(false);
        self.index.clear();
        self.free_slots.clear();
        self.next_fresh_slot = 0;
        self.hand = 0;
        self.len = 0;
    }

    /// Snapshot current hit/miss/eviction counters.
    pub const fn stats(&self) -> EngramCacheStats {
        EngramCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            len: self.len,
            capacity: self.capacity,
        }
    }

    /// Reset hit/miss/eviction counters without modifying cached rows.
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }
}

/// Convert one IEEE 754 `f16` bit pattern (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Dequantize one GGML `IQ4_NL` row (`18 B / 32` values, e.g. `144 B / 256` values)
/// into `out` (`f32`) using the MIT-derived [`KVALUES_IQ4_NL`] lookup table.
pub fn dequant_iq4_nl_row(raw: &[u8], out: &mut [f32]) -> Result<(), EngramError> {
    if out.is_empty() {
        return Err(EngramError::ZeroDimension("out"));
    }
    if !out.len().is_multiple_of(IQ4_NL_BLOCK_VALUES) {
        return Err(EngramError::InvalidParameter(
            "IQ4_NL output length must be a multiple of 32",
        ));
    }
    let num_blocks = out.len() / IQ4_NL_BLOCK_VALUES;
    let expected_bytes = num_blocks
        .checked_mul(IQ4_NL_BLOCK_BYTES)
        .ok_or(EngramError::SizeOverflow)?;
    check_len("raw", expected_bytes, raw.len())?;

    for (block_idx, dst) in out
        .as_chunks_mut::<IQ4_NL_BLOCK_VALUES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let off = block_idx * IQ4_NL_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
        let qs = &raw[off + 2..off + IQ4_NL_BLOCK_BYTES];
        for j in 0..16 {
            let byte = qs[j];
            dst[j] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte & 0x0F)]);
            dst[j + 16] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte >> 4)]);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. CPU Reference for `engram_apply` (`ENGRAM_EPS = 1.1920929e-7`)
// ---------------------------------------------------------------------------

/// Convert one IEEE 754 `bf16` bit pattern (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round one `f32` to `bf16` (`u16`, round-to-nearest-even, preserving NaNs).
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        let mantissa_nz = u32::from((bits & 0x007F_FFFF) != 0);
        return ((bits >> 16) | mantissa_nz) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn check_len(field: &'static str, expected: usize, actual: usize) -> Result<(), EngramError> {
    if actual != expected {
        return Err(EngramError::ShapeMismatch {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

/// Per-head Engram row normalization and validity masking:
/// `out[t, h, i] = rms_norm(rows[t, h], None, ENGRAM_EPS)[i] * lookup_per_head_norms[h, i] * (valid[t, h] != 0)`.
#[allow(clippy::too_many_arguments)]
pub fn engram_norm_rows(
    rows: &[f32],
    lookup_per_head_norms: &[f32],
    valid: &[u8],
    num_tokens: usize,
    num_heads: usize,
    row_dim: usize,
    out: &mut [f32],
) -> Result<(), EngramError> {
    if num_tokens == 0 {
        return Err(EngramError::ZeroDimension("num_tokens"));
    }
    if num_heads == 0 {
        return Err(EngramError::ZeroDimension("num_heads"));
    }
    if row_dim == 0 {
        return Err(EngramError::ZeroDimension("row_dim"));
    }
    let norm_len = num_heads
        .checked_mul(row_dim)
        .ok_or(EngramError::SizeOverflow)?;
    let total_heads = num_tokens
        .checked_mul(num_heads)
        .ok_or(EngramError::SizeOverflow)?;
    let rows_len = total_heads
        .checked_mul(row_dim)
        .ok_or(EngramError::SizeOverflow)?;

    check_len("rows", rows_len, rows.len())?;
    check_len(
        "lookup_per_head_norms",
        norm_len,
        lookup_per_head_norms.len(),
    )?;
    check_len("valid", total_heads, valid.len())?;
    check_len("out", rows_len, out.len())?;

    let eps64 = f64::from(ENGRAM_EPS);
    let mut raw = vec![0.0f64; row_dim];
    let mut normed = vec![0.0f64; row_dim];

    for tok in 0..num_tokens {
        for head in 0..num_heads {
            let v_flag = valid[tok * num_heads + head];
            let base = (tok * num_heads + head) * row_dim;
            if v_flag == 0 {
                out[base..base + row_dim].fill(0.0);
                continue;
            }
            for (dst, &src) in raw.iter_mut().zip(rows[base..base + row_dim].iter()) {
                *dst = f64::from(src);
            }
            rms_norm_f64(&raw, None, eps64, &mut normed)?;
            let w_row = &lookup_per_head_norms[head * row_dim..(head + 1) * row_dim];
            for ((dst, &nv), &wv) in out[base..base + row_dim]
                .iter_mut()
                .zip(normed.iter())
                .zip(w_row.iter())
            {
                *dst = (nv * f64::from(wv)) as f32;
            }
        }
    }
    Ok(())
}

/// Sqrt-sign Engram residual gating across `hc_mult` iHC streams from pre-projected
/// `key [num_tokens, hc_mult, hidden_size]` and `value [num_tokens, hidden_size]`:
///
/// For each token `t` with at least one non-zero entry in `valid[t, 0..num_heads]`:
/// - `signal[d] = rms_norm(value[t], ENGRAM_EPS)[d] * unified_pre_gamma[d]`
/// - For each stream `s in 0..hc_mult`:
///   - `dot = sum_d (rms_norm(x[t, s], ENGRAM_EPS)[d] * rms_norm(key[t, s], ENGRAM_EPS)[d] * norm_key[s, d] * norm_query[s, d]) / sqrt(hidden_size)`
///   - `mag = sqrt(max(|dot|, 1e-6))`
///   - `gate = sigmoid(dot < 0 ? -mag : mag)`
///   - `out[t, s, d] = x[t, s, d] + signal[d] * (gate + unified_per_hc_scales[s, d])`
///
/// Tokens with all `valid[t, *] == 0` copy `x[t]` verbatim.
#[allow(clippy::too_many_arguments)]
pub fn engram_gate_apply(
    x: &[f32],
    key: &[f32],
    value: &[f32],
    norm_key_weights: &[f32],
    norm_query_weights: &[f32],
    unified_pre_gamma: &[f32],
    unified_per_hc_scales: &[f32],
    valid: &[u8],
    num_tokens: usize,
    hc_mult: usize,
    hidden_size: usize,
    num_heads: usize,
    out: &mut [f32],
) -> Result<(), EngramError> {
    if num_tokens == 0 {
        return Err(EngramError::ZeroDimension("num_tokens"));
    }
    if hc_mult == 0 {
        return Err(EngramError::ZeroDimension("hc_mult"));
    }
    if hidden_size == 0 {
        return Err(EngramError::ZeroDimension("hidden_size"));
    }
    if num_heads == 0 {
        return Err(EngramError::ZeroDimension("num_heads"));
    }

    let hc_d = hc_mult
        .checked_mul(hidden_size)
        .ok_or(EngramError::SizeOverflow)?;
    let x_len = num_tokens
        .checked_mul(hc_d)
        .ok_or(EngramError::SizeOverflow)?;
    let val_len = num_tokens
        .checked_mul(hidden_size)
        .ok_or(EngramError::SizeOverflow)?;
    let valid_len = num_tokens
        .checked_mul(num_heads)
        .ok_or(EngramError::SizeOverflow)?;

    check_len("x", x_len, x.len())?;
    check_len("key", x_len, key.len())?;
    check_len("value", val_len, value.len())?;
    check_len("norm_key_weights", hc_d, norm_key_weights.len())?;
    check_len("norm_query_weights", hc_d, norm_query_weights.len())?;
    check_len("unified_pre_gamma", hidden_size, unified_pre_gamma.len())?;
    check_len("unified_per_hc_scales", hc_d, unified_per_hc_scales.len())?;
    check_len("valid", valid_len, valid.len())?;
    check_len("out", x_len, out.len())?;

    let eps64 = f64::from(ENGRAM_EPS);
    let gate_floor64 = f64::from(ENGRAM_GATE_FLOOR);
    let inv_sqrt_d = 1.0 / (hidden_size as f64).sqrt();

    let mut buf_x = vec![0.0f64; hidden_size];
    let mut norm_x = vec![0.0f64; hidden_size];
    let mut buf_k = vec![0.0f64; hidden_size];
    let mut norm_k = vec![0.0f64; hidden_size];
    let mut buf_v = vec![0.0f64; hidden_size];
    let mut norm_v = vec![0.0f64; hidden_size];
    let mut signal = vec![0.0f64; hidden_size];

    for tok in 0..num_tokens {
        let tok_x_base = tok * hc_d;
        let any_valid = valid[tok * num_heads..(tok + 1) * num_heads]
            .iter()
            .any(|&v| v != 0);
        if !any_valid {
            out[tok_x_base..tok_x_base + hc_d].copy_from_slice(&x[tok_x_base..tok_x_base + hc_d]);
            continue;
        }

        let v_slice = &value[tok * hidden_size..(tok + 1) * hidden_size];
        for (dst, &src) in buf_v.iter_mut().zip(v_slice.iter()) {
            *dst = f64::from(src);
        }
        rms_norm_f64(&buf_v, None, eps64, &mut norm_v)?;
        for ((dst, &nv), &pg) in signal
            .iter_mut()
            .zip(norm_v.iter())
            .zip(unified_pre_gamma.iter())
        {
            *dst = nv * f64::from(pg);
        }

        for stream in 0..hc_mult {
            let s_off = stream * hidden_size;
            let xs = &x[tok_x_base + s_off..tok_x_base + s_off + hidden_size];
            let ks = &key[tok_x_base + s_off..tok_x_base + s_off + hidden_size];
            for (dst, &src) in buf_x.iter_mut().zip(xs.iter()) {
                *dst = f64::from(src);
            }
            for (dst, &src) in buf_k.iter_mut().zip(ks.iter()) {
                *dst = f64::from(src);
            }
            rms_norm_f64(&buf_x, None, eps64, &mut norm_x)?;
            rms_norm_f64(&buf_k, None, eps64, &mut norm_k)?;

            let nk = &norm_key_weights[s_off..s_off + hidden_size];
            let nq = &norm_query_weights[s_off..s_off + hidden_size];
            let mut dot = 0.0f64;
            for d in 0..hidden_size {
                dot += norm_x[d] * norm_k[d] * (f64::from(nk[d]) * f64::from(nq[d]));
            }
            dot *= inv_sqrt_d;
            let mag = dot.abs().max(gate_floor64).sqrt();
            let signed_mag = if dot < 0.0 { -mag } else { mag };
            let gate = sigmoid_f64(signed_mag);

            let hcs = &unified_per_hc_scales[s_off..s_off + hidden_size];
            let dst_slice = &mut out[tok_x_base + s_off..tok_x_base + s_off + hidden_size];
            for d in 0..hidden_size {
                dst_slice[d] = (buf_x[d] + signal[d] * (gate + f64::from(hcs[d]))) as f32;
            }
        }
    }
    Ok(())
}

/// Borrowed parameter tensors for full end-to-end [`engram_apply`].
#[derive(Clone, Copy)]
pub struct EngramApplyWeights<'a> {
    /// `[num_heads, row_dim]` per-head RMSNorm scaling weights (`lookup_per_head_norms`).
    pub lookup_per_head_norms: &'a [f32],
    /// `[hc_mult, hidden_size, num_heads * row_dim]` per-stream key projection matrices.
    pub key_proj_weights: &'a [f32],
    /// `[hc_mult, hidden_size]` per-stream key projection biases.
    pub key_proj_biases: &'a [f32],
    /// `[hidden_size, num_heads * row_dim]` shared value projection matrix.
    pub value_proj_weight: &'a [f32],
    /// `[hidden_size]` shared value projection bias.
    pub value_proj_bias: &'a [f32],
    /// `[hc_mult, hidden_size]` key gate normalization weights (`norm_key`).
    pub norm_key_weights: &'a [f32],
    /// `[hc_mult, hidden_size]` query gate normalization weights (`norm_query`).
    pub norm_query_weights: &'a [f32],
    /// `[hidden_size]` shared value scaling vector (`unified_pre_gamma`).
    pub unified_pre_gamma: &'a [f32],
    /// `[hc_mult, hidden_size]` per-stream additive gate offset (`unified_per_hc_scales`).
    pub unified_per_hc_scales: &'a [f32],
}

/// Full end-to-end CPU reference for one Engram module application:
/// 1. [`engram_norm_rows`] over gathered `rows [num_tokens, num_heads, row_dim]`.
/// 2. Key/value linear projections + biases (`[num_tokens, hc_mult, hidden_size]` and `[num_tokens, hidden_size]`).
/// 3. [`engram_gate_apply`] across all `hc_mult` iHC streams.
#[allow(clippy::too_many_arguments)]
pub fn engram_apply(
    x: &[f32],
    rows: &[f32],
    valid: &[u8],
    weights: &EngramApplyWeights<'_>,
    num_tokens: usize,
    hc_mult: usize,
    hidden_size: usize,
    num_heads: usize,
    row_dim: usize,
    out: &mut [f32],
) -> Result<(), EngramError> {
    if num_tokens == 0 {
        return Err(EngramError::ZeroDimension("num_tokens"));
    }
    if hc_mult == 0 {
        return Err(EngramError::ZeroDimension("hc_mult"));
    }
    if hidden_size == 0 {
        return Err(EngramError::ZeroDimension("hidden_size"));
    }
    if num_heads == 0 {
        return Err(EngramError::ZeroDimension("num_heads"));
    }
    if row_dim == 0 {
        return Err(EngramError::ZeroDimension("row_dim"));
    }

    let proj_in = num_heads
        .checked_mul(row_dim)
        .ok_or(EngramError::SizeOverflow)?;
    let hc_d = hc_mult
        .checked_mul(hidden_size)
        .ok_or(EngramError::SizeOverflow)?;
    let key_w_len = hc_d.checked_mul(proj_in).ok_or(EngramError::SizeOverflow)?;
    let val_w_len = hidden_size
        .checked_mul(proj_in)
        .ok_or(EngramError::SizeOverflow)?;

    check_len(
        "key_proj_weights",
        key_w_len,
        weights.key_proj_weights.len(),
    )?;
    check_len("key_proj_biases", hc_d, weights.key_proj_biases.len())?;
    check_len(
        "value_proj_weight",
        val_w_len,
        weights.value_proj_weight.len(),
    )?;
    check_len(
        "value_proj_bias",
        hidden_size,
        weights.value_proj_bias.len(),
    )?;

    let r_len = num_tokens
        .checked_mul(proj_in)
        .ok_or(EngramError::SizeOverflow)?;
    let mut r = vec![0.0f32; r_len];
    engram_norm_rows(
        rows,
        weights.lookup_per_head_norms,
        valid,
        num_tokens,
        num_heads,
        row_dim,
        &mut r,
    )?;

    let key_len = num_tokens
        .checked_mul(hc_d)
        .ok_or(EngramError::SizeOverflow)?;
    let val_len = num_tokens
        .checked_mul(hidden_size)
        .ok_or(EngramError::SizeOverflow)?;
    let mut key = vec![0.0f32; key_len];
    let mut value = vec![0.0f32; val_len];

    for tok in 0..num_tokens {
        let r_tok = &r[tok * proj_in..(tok + 1) * proj_in];
        for stream in 0..hc_mult {
            let s_w_base = stream * hidden_size * proj_in;
            let s_b_base = stream * hidden_size;
            let dst_k = &mut key[tok * hc_d + s_b_base..tok * hc_d + s_b_base + hidden_size];
            for (col, dst) in dst_k.iter_mut().enumerate() {
                let w_row = &weights.key_proj_weights
                    [s_w_base + col * proj_in..s_w_base + (col + 1) * proj_in];
                let dot: f64 = r_tok
                    .iter()
                    .zip(w_row.iter())
                    .map(|(&rv, &wv)| f64::from(rv) * f64::from(wv))
                    .sum();
                *dst = (dot + f64::from(weights.key_proj_biases[s_b_base + col])) as f32;
            }
        }

        let dst_v = &mut value[tok * hidden_size..(tok + 1) * hidden_size];
        for (col, dst) in dst_v.iter_mut().enumerate() {
            let w_row = &weights.value_proj_weight[col * proj_in..(col + 1) * proj_in];
            let dot: f64 = r_tok
                .iter()
                .zip(w_row.iter())
                .map(|(&rv, &wv)| f64::from(rv) * f64::from(wv))
                .sum();
            *dst = (dot + f64::from(weights.value_proj_bias[col])) as f32;
        }
    }

    engram_gate_apply(
        x,
        &key,
        &value,
        weights.norm_key_weights,
        weights.norm_query_weights,
        weights.unified_pre_gamma,
        weights.unified_per_hc_scales,
        valid,
        num_tokens,
        hc_mult,
        hidden_size,
        num_heads,
        out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = ((u >> 40) as f32) / ((1u32 << 24) as f32);
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn multipliers_match_numpy_pcg64_reference_bit_for_bit() {
        // Verified against `np.random.default_rng(0 + 10007 * lid1).integers(0, bound, size=3) * 2 + 1`
        // for `compressed_vocab_size = 120832` (`bound = 38_166_098_537_038`).
        let expected: [(u64, [u64; 3]); 4] = [
            (
                2,
                [62_742_304_940_187, 30_423_196_829_293, 18_572_685_455_693],
            ),
            (
                12,
                [14_914_883_044_181, 34_286_046_113_571, 64_984_968_118_255],
            ),
            (
                22,
                [55_936_119_470_901, 16_503_611_365_097, 42_923_563_806_405],
            ),
            (
                32,
                [22_327_550_282_255, 12_835_476_264_597, 17_227_194_522_967],
            ),
        ];
        for (lid1, want) in expected {
            let got = derive_engram_multipliers(0, lid1, 120_832, 3).unwrap();
            assert_eq!(got, want, "multiplier mismatch for layer_id_1based={lid1}");
            assert!(got.iter().all(|&m| (m & 1) == 1), "multipliers must be odd");
        }
    }

    #[test]
    fn rolling_xor_hash_pad_dead_and_image_mask() {
        // Small deterministic token map with one explicitly dead slot (-1) and pad at id=5 -> cid=4.
        let token_map = vec![10, 20, 30, -1, 40, 4, 50];
        let primes = vec![
            101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
        ];
        let spec = EngramModuleSpec::from_head_primes(0, 2, 60, primes.clone(), 1000).unwrap();
        let m = spec.multipliers;
        let offsets = spec.head_offsets.clone();
        let hasher = EngramHasher::new(token_map, 5, 8, vec![spec]).unwrap();
        assert_eq!(hasher.pad_cid(), 4);
        assert_eq!(hasher.num_heads(), 16);

        // Tokens: [0 (cid 10), 1 (cid 20), 3 (dead -> -1), 6 (cid 50), 99 (OOB -> dead), 2 (cid 30)]
        let tokens = [0i32, 1, 3, 6, 99, 2];
        let mut row_ids = vec![0u64; tokens.len() * 16];
        let mut valid = vec![0u8; tokens.len() * 16];
        hasher
            .hash_tokens(0, &tokens, 0, tokens.len(), &mut row_ids, &mut valid)
            .unwrap();

        let expected_cids = [Some(10u64), Some(20), None, Some(50), None, Some(30)];
        for i in 0..tokens.len() {
            let dead = expected_cids[i].is_none();
            let t0 = expected_cids[i].unwrap_or(4);
            let t1 = i.checked_sub(1).and_then(|j| expected_cids[j]).unwrap_or(4);
            let t2 = i.checked_sub(2).and_then(|j| expected_cids[j]).unwrap_or(4);
            let r1 = t0.wrapping_mul(m[0]) ^ t1.wrapping_mul(m[1]);
            let r2 = r1 ^ t2.wrapping_mul(m[2]);
            for h in 0..8 {
                assert_eq!(row_ids[i * 16 + h], r1 % primes[h] + offsets[h]);
                assert_eq!(row_ids[i * 16 + 8 + h], r2 % primes[8 + h] + offsets[8 + h]);
            }
            let want_v = u8::from(!dead);
            assert!(valid[i * 16..(i + 1) * 16].iter().all(|&v| v == want_v));
        }

        // Sub-range hashing [2..5] must match full-sequence slice bit-for-bit (preserving history at 0, 1).
        let mut sub_ids = vec![0u64; 3 * 16];
        let mut sub_valid = vec![0u8; 3 * 16];
        hasher
            .hash_tokens(0, &tokens, 2, 5, &mut sub_ids, &mut sub_valid)
            .unwrap();
        assert_eq!(&sub_ids, &row_ids[2 * 16..5 * 16]);
        assert_eq!(&sub_valid, &valid[2 * 16..5 * 16]);

        // Image-token masking zeroes valid entries cleanly.
        let mut masked_valid = valid.clone();
        mask_engram_valid_token_id(&mut masked_valid, 16, &tokens, 6).unwrap();
        assert!(masked_valid[3 * 16..4 * 16].iter().all(|&v| v == 0));
        assert!(masked_valid[0..16].iter().all(|&v| v == 1));

        let mut flag_valid = valid.clone();
        mask_engram_valid(
            &mut flag_valid,
            16,
            &[false, true, false, false, false, true],
        )
        .unwrap();
        assert!(flag_valid[16..32].iter().all(|&v| v == 0));
        assert!(flag_valid[5 * 16..6 * 16].iter().all(|&v| v == 0));
        assert!(flag_valid[0..16].iter().all(|&v| v == 1));
    }

    #[test]
    fn tree_hash_matches_linear_sequence_on_every_branch() {
        let token_map: Vec<i32> = (0..64).map(|i| (i * 3) % 59).collect();
        let primes = vec![
            53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127,
        ];
        let spec = EngramModuleSpec::from_head_primes(7, 12, 59, primes, 0).unwrap();
        let hasher = EngramHasher::new(token_map, 0, 8, vec![spec]).unwrap();

        // Prefix: [11, 22, 33] (prefix_len = 3).
        // Tree of 6 nodes:
        //   0 (tok=40, parent=-1) -> path [11, 22, 33, 40]
        //   1 (tok=41, parent=0)  -> path [11, 22, 33, 40, 41]
        //   2 (tok=42, parent=0)  -> path [11, 22, 33, 40, 42]
        //   3 (tok=43, parent=1)  -> path [11, 22, 33, 40, 41, 43]
        //   4 (tok=44, parent=2)  -> path [11, 22, 33, 40, 42, 44]
        //   5 (tok=-1, parent=1)  -> path [11, 22, 33, 40, 41, -1] (dead leaf)
        let prefix = [11i32, 22, 33, 999]; // trailing element beyond prefix_len must be ignored
        let tree_tokens = [40i32, 41, 42, 43, 44, -1];
        let tree_parents = [-1i32, 0, 0, 1, 2, 1];
        let mut tree_ids = vec![0u64; 6 * 16];
        let mut tree_valid = vec![0u8; 6 * 16];
        hasher
            .hash_tree(
                0,
                &prefix,
                3,
                &tree_tokens,
                &tree_parents,
                &mut tree_ids,
                &mut tree_valid,
            )
            .unwrap();

        let paths: [Vec<i32>; 6] = [
            vec![11, 22, 33, 40],
            vec![11, 22, 33, 40, 41],
            vec![11, 22, 33, 40, 42],
            vec![11, 22, 33, 40, 41, 43],
            vec![11, 22, 33, 40, 42, 44],
            vec![11, 22, 33, 40, 41, -1],
        ];
        for (node, path) in paths.iter().enumerate() {
            let mut lin_ids = vec![0u64; 16];
            let mut lin_valid = vec![0u8; 16];
            let last = path.len() - 1;
            hasher
                .hash_tokens(0, path, last, last + 1, &mut lin_ids, &mut lin_valid)
                .unwrap();
            assert_eq!(
                &tree_ids[node * 16..(node + 1) * 16],
                &lin_ids[..],
                "tree row_ids mismatch on node {node}"
            );
            assert_eq!(
                &tree_valid[node * 16..(node + 1) * 16],
                &lin_valid[..],
                "tree valid mismatch on node {node}"
            );
        }

        // Empty prefix (prefix_len = 0) uses pad_cid for root's ancestors.
        let mut root_ids = vec![0u64; 16];
        let mut root_valid = vec![0u8; 16];
        hasher
            .hash_tree(0, &[], 0, &[40], &[-1], &mut root_ids, &mut root_valid)
            .unwrap();
        let mut lin_ids = vec![0u64; 16];
        let mut lin_valid = vec![0u8; 16];
        hasher
            .hash_tokens(0, &[40], 0, 1, &mut lin_ids, &mut lin_valid)
            .unwrap();
        assert_eq!(root_ids, lin_ids);
        assert_eq!(root_valid, lin_valid);
    }

    #[test]
    fn clock_lru_respects_bounds_second_chance_and_zero_capacity() {
        let row_of = |tag: u16| -> [u16; ENGRAM_ROW_DIM] {
            let mut r = [0u16; ENGRAM_ROW_DIM];
            for (i, slot) in r.iter_mut().enumerate() {
                *slot = tag.wrapping_add(i as u16);
            }
            r
        };

        // Zero-capacity cache always misses cleanly.
        let mut disabled = EngramClockCache::new(0);
        assert_eq!(disabled.insert(EngramRowKey::new(0, 1), &row_of(1)), None);
        assert!(disabled.get(EngramRowKey::new(0, 1)).is_none());
        assert_eq!(disabled.stats().misses, 1);

        // Byte-budget constructor stays within budget.
        let budgeted = EngramClockCache::with_byte_budget(ENGRAM_CACHE_SLOT_BYTES * 10 + 17);
        assert_eq!(budgeted.capacity(), 10);
        assert!(budgeted.estimated_bytes() <= ENGRAM_CACHE_SLOT_BYTES * 10 + 17);

        // Second-chance Clock eviction: fill [k0, k1, k2], access k0 after hand wraps,
        // verify unreferenced victim is evicted before freshly referenced k0.
        let mut cache = EngramClockCache::new(3);
        let k0 = EngramRowKey::new(0, 10);
        let k1 = EngramRowKey::new(0, 20);
        let k2 = EngramRowKey::new(1, 30);
        let k3 = EngramRowKey::new(1, 40);
        let k4 = EngramRowKey::new(2, 50);

        assert_eq!(cache.insert(k0, &row_of(100)), None);
        assert_eq!(cache.insert(k1, &row_of(200)), None);
        assert_eq!(cache.insert(k2, &row_of(300)), None);
        assert_eq!(cache.len(), 3);

        // First eviction sweep clears ref bits on slots 0, 1, 2 and evicts slot 0 (k0).
        assert_eq!(cache.insert(k3, &row_of(400)), Some(k0));
        assert!(cache.peek(k0).is_none());
        assert_eq!(cache.peek(k3), Some(&row_of(400)));
        // Now slot 0 (k3) has ref=true, slots 1 (k1) & 2 (k2) have ref=false, hand=1.
        // Touch k1 so slot 1 gets second chance; next insert should skip k1 and evict k2!
        assert_eq!(cache.get(k1), Some(&row_of(200)));
        assert_eq!(cache.insert(k4, &row_of(500)), Some(k2));
        assert!(cache.peek(k2).is_none());
        assert!(cache.peek(k1).is_some());
        assert!(cache.peek(k3).is_some());
        assert!(cache.peek(k4).is_some());

        // Overwrite existing key in place without incrementing evictions.
        let ev_before = cache.stats().evictions;
        assert_eq!(cache.insert(k4, &row_of(555)), None);
        assert_eq!(cache.stats().evictions, ev_before);
        assert_eq!(cache.get(k4), Some(&row_of(555)));
        assert!(cache.stats().hit_rate() > 0.0);

        cache.clear();
        assert!(cache.is_empty());
        assert!(cache.get(k4).is_none());
    }

    #[test]
    fn engram_apply_matches_independent_f64_oracle_and_masks_invalid_tokens() {
        let t = 3;
        let hc_mult = 4;
        let d = 12;
        let num_heads = 16;
        let row_dim = ENGRAM_ROW_DIM;
        let proj_in = num_heads * row_dim;

        let x = det_vec(t * hc_mult * d, 101, 1.2);
        // Roundtrip through BF16 to exercise bf16 helpers too.
        let rows_f32: Vec<f32> = det_vec(t * num_heads * row_dim, 202, 0.9)
            .into_iter()
            .map(|v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        let lookup_norms = det_vec(num_heads * row_dim, 303, 0.5);
        let key_w = det_vec(hc_mult * d * proj_in, 404, 0.05);
        let key_b = det_vec(hc_mult * d, 505, 0.2);
        let val_w = det_vec(d * proj_in, 606, 0.05);
        let val_b = det_vec(d, 707, 0.2);
        let norm_key = det_vec(hc_mult * d, 808, 0.7);
        let norm_query = det_vec(hc_mult * d, 909, 0.7);
        let pre_gamma = det_vec(d, 1010, 0.6);
        let hc_scales = det_vec(hc_mult * d, 1111, 0.3);

        // Token 0: all 16 heads valid; Token 1: all 16 heads masked (image/dead);
        // Token 2: half heads valid.
        let mut valid = vec![1u8; t * num_heads];
        valid[num_heads..2 * num_heads].fill(0);
        valid[2 * num_heads + 8..3 * num_heads].fill(0);

        let weights = EngramApplyWeights {
            lookup_per_head_norms: &lookup_norms,
            key_proj_weights: &key_w,
            key_proj_biases: &key_b,
            value_proj_weight: &val_w,
            value_proj_bias: &val_b,
            norm_key_weights: &norm_key,
            norm_query_weights: &norm_query,
            unified_pre_gamma: &pre_gamma,
            unified_per_hc_scales: &hc_scales,
        };

        let mut out = vec![0.0f32; t * hc_mult * d];
        engram_apply(
            &x, &rows_f32, &valid, &weights, t, hc_mult, d, num_heads, row_dim, &mut out,
        )
        .unwrap();

        // Token 1 (all valid == 0) must be bit-identical to input x.
        assert_eq!(
            &out[hc_mult * d..2 * hc_mult * d],
            &x[hc_mult * d..2 * hc_mult * d]
        );

        // Token 0 & Token 2 verified against independent scalar f64 reference.
        let eps = f64::from(ENGRAM_EPS);
        for tok in [0usize, 2usize] {
            let mut r_tok = vec![0.0f64; proj_in];
            for h in 0..num_heads {
                if valid[tok * num_heads + h] == 0 {
                    continue;
                }
                let base = (tok * num_heads + h) * row_dim;
                let ss: f64 = rows_f32[base..base + row_dim]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum();
                let inv = 1.0 / (ss / (row_dim as f64) + eps).sqrt();
                for i in 0..row_dim {
                    r_tok[h * row_dim + i] = f64::from(
                        (f64::from(rows_f32[base + i])
                            * inv
                            * f64::from(lookup_norms[h * row_dim + i]))
                            as f32,
                    );
                }
            }
            let mut val_tok = vec![0.0f64; d];
            for col in 0..d {
                let mut dot = 0.0f64;
                for k in 0..proj_in {
                    dot += r_tok[k] * f64::from(val_w[col * proj_in + k]);
                }
                val_tok[col] = f64::from((dot + f64::from(val_b[col])) as f32);
            }
            let ss_v: f64 = val_tok.iter().map(|&v| v * v).sum();
            let inv_v = 1.0 / (ss_v / (d as f64) + eps).sqrt();

            for s in 0..hc_mult {
                let mut k_tok = vec![0.0f64; d];
                for col in 0..d {
                    let mut dot = 0.0f64;
                    let wb = (s * d + col) * proj_in;
                    for k in 0..proj_in {
                        dot += r_tok[k] * f64::from(key_w[wb + k]);
                    }
                    k_tok[col] = f64::from((dot + f64::from(key_b[s * d + col])) as f32);
                }
                let x_base = (tok * hc_mult + s) * d;
                let ss_x: f64 = x[x_base..x_base + d]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum();
                let ss_k: f64 = k_tok.iter().map(|&v| v * v).sum();
                let inv_x = 1.0 / (ss_x / (d as f64) + eps).sqrt();
                let inv_k = 1.0 / (ss_k / (d as f64) + eps).sqrt();
                let mut gdot = 0.0f64;
                for col in 0..d {
                    gdot += (f64::from(x[x_base + col]) * inv_x)
                        * (k_tok[col] * inv_k)
                        * f64::from(norm_key[s * d + col])
                        * f64::from(norm_query[s * d + col]);
                }
                gdot /= (d as f64).sqrt();
                let mag = gdot.abs().max(1e-6).sqrt();
                let gate = 1.0 / (1.0 + (-(if gdot < 0.0 { -mag } else { mag })).exp());
                for col in 0..d {
                    let sig = val_tok[col] * inv_v * f64::from(pre_gamma[col]);
                    let want = f64::from(x[x_base + col])
                        + sig * (gate + f64::from(hc_scales[s * d + col]));
                    assert!(
                        (f64::from(out[x_base + col]) - want).abs() < 1e-5,
                        "engram_apply mismatch tok={tok} s={s} col={col}"
                    );
                }
            }
        }
    }

    #[test]
    fn engram_rejects_invalid_inputs_and_tree_cycles() {
        assert_eq!(
            derive_engram_multipliers(0, 2, 0, 3),
            Err(EngramError::ZeroDimension("compressed_vocab_size"))
        );
        assert_eq!(
            derive_engram_multipliers(0, 2, 10, 0),
            Err(EngramError::ZeroDimension("ngram_size"))
        );
        assert!(matches!(
            EngramModuleSpec::from_head_primes(0, 2, 10, vec![7, 0], 0),
            Err(EngramError::InvalidParameter(_))
        ));
        assert!(matches!(
            EngramModuleSpec::from_head_primes(0, 2, 10, vec![7, 11, 13], 0),
            Err(EngramError::InvalidParameter(_))
        ));

        let spec = EngramModuleSpec::from_head_primes(0, 2, 10, vec![7, 11], 0).unwrap();
        // Negative pad_cid must be rejected.
        assert!(matches!(
            EngramHasher::new(vec![0, -1], 1, 1, vec![spec.clone()]),
            Err(EngramError::InvalidParameter(_))
        ));

        let hasher = EngramHasher::new(vec![0, 1, 2], 0, 1, vec![spec]).unwrap();
        let mut ids = [0u64; 4];
        let mut valid = [0u8; 4];
        // Self-parent (node 1 -> parent 1) must be rejected.
        assert_eq!(
            hasher.hash_tree(0, &[], 0, &[1, 2], &[-1, 1], &mut ids, &mut valid),
            Err(EngramError::InvalidTreeParent { node: 1, parent: 1 })
        );
        // Forward parent (node 0 -> parent 1) must be rejected.
        assert_eq!(
            hasher.hash_tree(0, &[], 0, &[1, 2], &[1, 0], &mut ids, &mut valid),
            Err(EngramError::InvalidTreeParent { node: 0, parent: 1 })
        );
        // Out-of-bounds module index must be rejected.
        assert!(matches!(
            hasher.hash_tokens(1, &[1, 2], 0, 2, &mut ids, &mut valid),
            Err(EngramError::IndexOutOfBounds {
                field: "module_idx",
                ..
            })
        ));
    }

    #[test]
    fn ngram4_hashing_determinism_history_padding_and_cascade_blocking() {
        // 4-gram DeepSeek-V4.1 style hashing: 3 orders (2, 3, 4) x 8 heads = 24 heads/module.
        let token_map = vec![10, 20, 30, -1, 40, 4, 50, 60];
        let primes = vec![
            101, 103, 107, 109, 113, 127, 131, 137, // 2-gram (8 heads)
            139, 149, 151, 157, 163, 167, 173, 179, // 3-gram (8 heads)
            181, 191, 193, 197, 199, 211, 223, 227, // 4-gram (8 heads)
        ];
        let spec4 =
            EngramNgramModuleSpec::from_head_primes(0, 2, 99_092, 4, primes.clone(), 500).unwrap();
        assert_eq!(spec4.ngram_size, 4);
        assert_eq!(spec4.active_multipliers().len(), 4);
        assert_eq!(
            spec4.active_multipliers(),
            derive_engram_multipliers(0, 2, 99_092, 4)
                .unwrap()
                .as_slice()
        );

        let hasher4 = EngramNgramHasher::new(token_map.clone(), 5, 4, 8, vec![spec4.clone()])
            .unwrap()
            .with_history_policy(EngramHistoryPolicy::CascadeBlocked);
        assert_eq!(hasher4.ngram_size(), 4);
        assert_eq!(hasher4.history_len(), 3);
        assert_eq!(hasher4.num_heads(), 24);
        assert_eq!(hasher4.pad_cid(), 4);

        // Sequence: [0 (10), 1 (20), 6 (50), 7 (60), 3 (DEAD), 2 (30), 4 (40), 99 (OOB->DEAD)]
        let tokens = [0i32, 1, 6, 7, 3, 2, 4, 99];
        let mut row_ids = vec![0u64; tokens.len() * 24];
        let mut valid = vec![0u8; tokens.len() * 24];
        hasher4
            .hash_tokens(0, &tokens, 0, tokens.len(), &mut row_ids, &mut valid)
            .unwrap();

        let cids = [
            Some(10u64),
            Some(20),
            Some(50),
            Some(60),
            None,
            Some(30),
            Some(40),
            None,
        ];
        let m = spec4.active_multipliers();
        for i in 0..tokens.len() {
            let dead = cids[i].is_none();
            let mut blocked = dead;
            let mut toks = [4u64; 4];
            toks[0] = if blocked { 4 } else { cids[i].unwrap() };
            for (s, slot) in toks.iter_mut().enumerate().skip(1) {
                let c = i.checked_sub(s).and_then(|j| cids[j]);
                blocked = blocked || c.is_none();
                *slot = if blocked { 4 } else { c.unwrap() };
            }
            let mut rolling = toks[0].wrapping_mul(m[0]);
            for o in 1..4 {
                rolling ^= toks[o].wrapping_mul(m[o]);
                for h in 0..8 {
                    let col = (o - 1) * 8 + h;
                    assert_eq!(
                        row_ids[i * 24 + col],
                        rolling % primes[col] + spec4.head_offsets[col],
                        "mismatch at pos={i} order={} head={h}",
                        o + 1
                    );
                }
            }
            let want_v = u8::from(!dead);
            assert!(valid[i * 24..(i + 1) * 24].iter().all(|&v| v == want_v));
        }

        // At pos=6 (token 4, cid 40): pos-1=5 (cid 30), pos-2=4 (DEAD), pos-3=3 (cid 60).
        // Under CascadeBlocked, shift 3 MUST also be padded to 4!
        let mut sub_ids = vec![0u64; 3 * 24];
        let mut sub_valid = vec![0u8; 3 * 24];
        hasher4
            .hash_tokens(0, &tokens, 4, 7, &mut sub_ids, &mut sub_valid)
            .unwrap();
        assert_eq!(&sub_ids, &row_ids[4 * 24..7 * 24]);
        assert_eq!(&sub_valid, &valid[4 * 24..7 * 24]);

        // Tree hashing with 3-token history matches linear sequence on every branch.
        let prefix = [0i32, 1, 6];
        let tree_tokens = [7i32, 2, 4, 3];
        let tree_parents = [-1i32, 0, 1, 0];
        let mut tree_ids = vec![0u64; 4 * 24];
        let mut tree_valid = vec![0u8; 4 * 24];
        hasher4
            .hash_tree(
                0,
                &prefix,
                3,
                &tree_tokens,
                &tree_parents,
                &mut tree_ids,
                &mut tree_valid,
            )
            .unwrap();
        let branches: [Vec<i32>; 4] = [
            vec![0, 1, 6, 7],
            vec![0, 1, 6, 7, 2],
            vec![0, 1, 6, 7, 2, 4],
            vec![0, 1, 6, 7, 3],
        ];
        for (node, path) in branches.iter().enumerate() {
            let mut lin_ids = vec![0u64; 24];
            let mut lin_valid = vec![0u8; 24];
            let last = path.len() - 1;
            hasher4
                .hash_tokens(0, path, last, last + 1, &mut lin_ids, &mut lin_valid)
                .unwrap();
            assert_eq!(&tree_ids[node * 24..(node + 1) * 24], &lin_ids[..]);
            assert_eq!(&tree_valid[node * 24..(node + 1) * 24], &lin_valid[..]);
        }

        // 2-gram support (1 order x 4 heads).
        let spec2 =
            EngramNgramModuleSpec::from_head_primes(3, 1, 64, 2, vec![17, 19, 23, 29], 0).unwrap();
        let hasher2 = EngramNgramHasher::new(token_map.clone(), 5, 2, 4, vec![spec2]).unwrap();
        assert_eq!(hasher2.num_heads(), 4);
        let mut ids2 = vec![0u64; 2 * 4];
        let mut valid2 = vec![0u8; 2 * 4];
        hasher2
            .hash_tokens(0, &[0, 1], 0, 2, &mut ids2, &mut valid2)
            .unwrap();
        assert!(valid2.iter().all(|&v| v == 1));

        // 3-gram with Independent policy matches existing EngramHasher bit-for-bit.
        let primes3 = primes[..16].to_vec();
        let legacy_spec =
            EngramModuleSpec::from_head_primes(9, 12, 64, primes3.clone(), 100).unwrap();
        let legacy_hasher = EngramHasher::new(token_map.clone(), 5, 8, vec![legacy_spec]).unwrap();
        let gen_spec3 =
            EngramNgramModuleSpec::from_head_primes(9, 12, 64, 3, primes3, 100).unwrap();
        let gen_hasher3 = EngramNgramHasher::new(token_map, 5, 3, 8, vec![gen_spec3])
            .unwrap()
            .with_history_policy(EngramHistoryPolicy::Independent);
        let mut leg_ids = vec![0u64; tokens.len() * 16];
        let mut leg_valid = vec![0u8; tokens.len() * 16];
        let mut gen_ids = vec![0u64; tokens.len() * 16];
        let mut gen_valid = vec![0u8; tokens.len() * 16];
        legacy_hasher
            .hash_tokens(0, &tokens, 0, tokens.len(), &mut leg_ids, &mut leg_valid)
            .unwrap();
        gen_hasher3
            .hash_tokens(0, &tokens, 0, tokens.len(), &mut gen_ids, &mut gen_valid)
            .unwrap();
        assert_eq!(leg_ids, gen_ids);
        assert_eq!(leg_valid, gen_valid);

        // Invalid ngram sizes (1, 5) must fail cleanly.
        assert!(matches!(
            EngramNgramModuleSpec::from_head_primes(0, 1, 64, 1, vec![17], 0),
            Err(EngramError::InvalidParameter(_))
        ));
        assert!(matches!(
            EngramNgramModuleSpec::from_head_primes(0, 1, 64, 5, vec![17; 16], 0),
            Err(EngramError::InvalidParameter(_))
        ));
    }

    struct MockRawSource {
        layers: [usize; 2],
        dims: [usize; 2],
        row_bytes: [usize; 2],
        rows: [u64; 2],
    }

    impl RawEngramRowSource for MockRawSource {
        fn table_count(&self) -> usize {
            2
        }

        fn table_layer(&self, table_index: usize) -> Result<usize, EngramError> {
            self.layers
                .get(table_index)
                .copied()
                .ok_or(EngramError::IndexOutOfBounds {
                    field: "table_index",
                    index: table_index,
                    len: 2,
                })
        }

        fn table_dim(&self, table_index: usize) -> Result<usize, EngramError> {
            self.dims
                .get(table_index)
                .copied()
                .ok_or(EngramError::IndexOutOfBounds {
                    field: "table_index",
                    index: table_index,
                    len: 2,
                })
        }

        fn table_rows(&self, table_index: usize) -> Result<u64, EngramError> {
            self.rows
                .get(table_index)
                .copied()
                .ok_or(EngramError::IndexOutOfBounds {
                    field: "table_index",
                    index: table_index,
                    len: 2,
                })
        }

        fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError> {
            self.row_bytes
                .get(table_index)
                .copied()
                .ok_or(EngramError::IndexOutOfBounds {
                    field: "table_index",
                    index: table_index,
                    len: 2,
                })
        }

        fn read_row_raw(
            &self,
            table_index: usize,
            row: u64,
            dst: &mut [u8],
        ) -> Result<(), EngramError> {
            let expected = self.row_bytes(table_index)?;
            let num_rows = self.table_rows(table_index)?;
            if dst.len() != expected {
                return Err(EngramError::ShapeMismatch {
                    field: "dst",
                    expected,
                    actual: dst.len(),
                });
            }
            if row >= num_rows {
                return Err(EngramError::RowOutOfBounds {
                    table_index,
                    row,
                    num_rows,
                });
            }
            for (i, b) in dst.iter_mut().enumerate() {
                *b = ((row as usize + table_index * 17 + i) & 0xFF) as u8;
            }
            Ok(())
        }
    }

    #[test]
    fn raw_engram_clock_cache_144b_hits_misses_eviction_and_pressure_shrink() {
        let src = MockRawSource {
            layers: [1, 14],
            dims: [256, 96],
            row_bytes: [144, 192],
            rows: [100, 100],
        };
        assert_eq!(src.table_count(), 2);
        assert_eq!(src.row_bytes(0).unwrap(), 144);
        assert_eq!(src.row_bytes(1).unwrap(), 192);
        let mut row144 = [0u8; 144];
        src.read_row_raw(0, 7, &mut row144).unwrap();
        assert_eq!(row144[0], 7);
        assert_eq!(row144[143], 150);
        assert!(matches!(
            src.read_row_raw(0, 100, &mut row144),
            Err(EngramError::RowOutOfBounds { .. })
        ));

        let make_row = |tag: u8| -> [u8; 144] {
            let mut buf = [0u8; 144];
            for (i, b) in buf.iter_mut().enumerate() {
                *b = tag.wrapping_add(i as u8);
            }
            buf
        };

        assert_eq!(
            RawEngramClockCache::new(4, 0).unwrap_err(),
            EngramError::ZeroDimension("row_bytes")
        );

        let mut cache = RawEngramClockCache::new(4, 144).unwrap();
        assert_eq!(cache.row_bytes(), 144);
        assert_eq!(cache.capacity(), 4);

        let k0 = EngramRowKey::new(0, 0);
        let k1 = EngramRowKey::new(0, 1);
        let k2 = EngramRowKey::new(1, 2);
        let k3 = EngramRowKey::new(1, 3);
        let k4 = EngramRowKey::new(0, 4);

        assert_eq!(cache.insert(k0, &make_row(10)).unwrap(), None);
        assert_eq!(cache.insert(k1, &make_row(20)).unwrap(), None);
        assert_eq!(cache.insert(k2, &make_row(30)).unwrap(), None);
        assert_eq!(cache.insert(k3, &make_row(40)).unwrap(), None);
        assert_eq!(cache.len(), 4);

        // Wrong row length must fail cleanly.
        assert!(matches!(
            cache.insert(k4, &[0u8; 143]),
            Err(EngramError::ShapeMismatch {
                field: "row",
                expected: 144,
                actual: 143
            })
        ));

        // Miss + Hit tracking.
        assert!(cache.get(k4).is_none());
        let mut out = [0u8; 144];
        assert!(cache.get_into(k1, &mut out).unwrap());
        assert_eq!(out, make_row(20));
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 1);

        // First Clock eviction sweep clears referenced bits and evicts k0 (slot 0).
        assert_eq!(cache.insert(k4, &make_row(50)).unwrap(), Some(k0));
        assert!(cache.peek(k0).is_none());
        assert_eq!(cache.peek(k4), Some(make_row(50).as_slice()));

        // Touch k2 so it gets a second chance when evict_bytes frees 2 rows (288 bytes).
        assert!(cache.get(k2).is_some());
        let freed = cache.evict_bytes(288);
        assert_eq!(freed, 288);
        assert_eq!(cache.len(), 2);
        assert!(cache.peek(k2).is_some());

        // Re-insert into freed slots without triggering extra eviction.
        let ev_before = cache.stats().evictions;
        assert_eq!(cache.insert(k0, &make_row(11)).unwrap(), None);
        assert_eq!(cache.stats().evictions, ev_before);
        assert_eq!(cache.len(), 3);

        // Dynamic UMA pressure shrink down to 2 slots worth of bytes.
        let slot_b = cache.slot_bytes();
        let shrunk = cache.shrink_to_bytes(slot_b * 2);
        assert_eq!(shrunk, slot_b * 2);
        assert_eq!(cache.capacity(), 2);
        assert_eq!(cache.len(), 2);
        assert!(cache.estimated_bytes() <= slot_b * 2);

        // Zero-byte shrink disables cache cleanly without panic.
        cache.shrink_to_bytes(0);
        assert_eq!(cache.capacity(), 0);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.insert(k0, &make_row(11)).unwrap(), None);
    }

    #[test]
    fn dequant_iq4_nl_row_matches_hand_computed_values_and_144b_layout() {
        // 1 block (18 bytes -> 32 f32 values) with d = 0.5 (FP16 0x3800) and known nibble indices.
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        for j in 0..16 {
            let lo = j as u8; // kvalues_iq4nl[j] goes to out[j]
            let hi = (15 - j) as u8; // kvalues_iq4nl[15 - j] goes to out[j + 16]
            block[2 + j] = lo | (hi << 4);
        }
        let mut out32 = [0.0f32; 32];
        dequant_iq4_nl_row(&block, &mut out32).unwrap();
        for j in 0..16 {
            assert_eq!(out32[j], 0.5 * f32::from(KVALUES_IQ4_NL[j]));
            assert_eq!(out32[j + 16], 0.5 * f32::from(KVALUES_IQ4_NL[15 - j]));
        }

        // Full 144 B / 256-value row with varied FP16 scales including negative (-2.0 = 0xC000)
        // and subnormal (0x0001 = 2^-24).
        let scales: [u16; 8] = [
            0x3C00, // 1.0
            0xC000, // -2.0
            0x3800, // 0.5
            0x0000, // +0.0
            0x3400, // 0.25
            0xBC00, // -1.0
            0x0001, // 2^-24 (subnormal)
            0x4000, // 2.0
        ];
        let mut raw144 = [0u8; 144];
        for (b, &sc) in scales.iter().enumerate() {
            let off = b * 18;
            raw144[off..off + 2].copy_from_slice(&sc.to_le_bytes());
            for j in 0..16 {
                let lo = ((b * 3 + j) & 0x0F) as u8;
                let hi = ((b * 5 + j + 1) & 0x0F) as u8;
                raw144[off + 2 + j] = lo | (hi << 4);
            }
        }
        let mut out256 = [0.0f32; 256];
        dequant_iq4_nl_row(&raw144, &mut out256).unwrap();
        let expected_scales = [
            1.0f32,
            -2.0,
            0.5,
            0.0,
            0.25,
            -1.0,
            f32::from_bits(0x3380_0000), // 2^-24
            2.0,
        ];
        for (b, &d) in expected_scales.iter().enumerate() {
            for j in 0..16 {
                let lo = (b * 3 + j) & 0x0F;
                let hi = (b * 5 + j + 1) & 0x0F;
                assert_eq!(out256[b * 32 + j], d * f32::from(KVALUES_IQ4_NL[lo]));
                assert_eq!(out256[b * 32 + j + 16], d * f32::from(KVALUES_IQ4_NL[hi]));
            }
        }

        // Reject invalid element counts and raw byte lengths.
        assert_eq!(
            dequant_iq4_nl_row(&[], &mut []),
            Err(EngramError::ZeroDimension("out"))
        );
        assert!(matches!(
            dequant_iq4_nl_row(&block, &mut [0.0; 31]),
            Err(EngramError::InvalidParameter(_))
        ));
        assert!(matches!(
            dequant_iq4_nl_row(&[0u8; 17], &mut out32),
            Err(EngramError::ShapeMismatch {
                field: "raw",
                expected: 18,
                actual: 17
            })
        ));
    }
}
