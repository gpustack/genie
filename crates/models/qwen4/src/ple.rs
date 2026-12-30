#![forbid(unsafe_code)]

//! Layer-1 Per-Layer N-gram Embedding (`PLE`) for `qwen4_moe`.
//!
//! Implements:
//! - Deterministic SplitMix64 n-gram multipliers and `k`-th prime per-head
//!   vocabulary sizing (overridable by checkpoint tensors when present).
//! - EOS-aware causal n-gram context shifting and per-head row index derivation.
//! - Zero-copy mmap table lookup through [`crate::weights::PleMmapTable`]
//!   (`ShardedFlat`, `PerHead`, and `SingleFlat`) with a bounded host LRU row
//!   cache.
//! - Stateful dilated depthwise `Conv1d` + signed-sqrt gated broadcast residual
//!   block with snapshot/restore and binary codec support for prefix caching.

use std::collections::{HashMap, VecDeque};
use std::env;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::mem::size_of;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use blocks::engram::{
    dequant_iq4_nl_row, EngramCacheStats, EngramRowKey, RawEngramClockCache, IQ4_NL_BLOCK_BYTES,
    IQ4_NL_BLOCK_VALUES, KVALUES_IQ4_NL,
};
use blocks::gguf::{GgmlType, GgufFile, GgufShardSet, PLE_TENSOR_NAME};
use sha2::{Digest, Sha256};

use metal::nn::gated_hc::{RowCacheAffineBits, RowCacheAffineG64Format};
use metal::nn::ihc_engram::{
    encode_iq4_nl_unpack_rows, Iq4NlOutDtype, IQ4_NL_UNPACK_ROWS_F16_KERNEL,
    IQ4_NL_UNPACK_ROWS_F32_KERNEL,
};
use metal::nn::quant_tensor::{
    bf16_planar_sibling_m16_schedule_and_kernel, encode_bf16_planar_sibling_gemv_r1_f32,
    encode_planar_siblings_bf16a_typed, encode_planar_siblings_f16a_m16_typed,
    encode_planar_siblings_f16a_typed, PlanarSiblingLeg, PlanarSiblingWeight,
    BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL, PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL, PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL,
};
use metal::nn::{
    encode_bf16_f16a_matmul_tensor_f16, encode_dilated_conv1d_silu_add,
    encode_dilated_conv1d_silu_add_tree, encode_f32_to_bf16_into, encode_f32_to_f16_into,
    encode_gated_broadcast_mul, encode_grouped_rmsnorm, q4_tensor_padded_rows, w4a8_scales_bytes,
    Buffer, Device, DilatedConvShape, Encoder, GatedBroadcastMulShape, GpuError,
    GroupedRmsNormShape, HostBufferMutView, HostBufferView, RowCacheScaleDtype,
    BF16_F16A_TENSOR_SK4_M16_KERNEL, BF16_F16A_TENSOR_SK4_R8_KERNEL, F32_TO_BF16_KERNEL,
    F32_TO_F16_KERNEL,
};

use crate::config::{Qwen4TextConfig, DEFAULT_IMAGE_TOKEN_ID};
use crate::hc::{
    encode_gpu_linear_pair, grouped_rmsnorm_zero_centered_cpu, matmul_nt_cpu, sigmoid_f64,
    silu_f64, HcError,
};
use crate::weights::{
    bf16_to_f32, f16_to_f32, GpuLinearWeight, PleMmapLayout, PleMmapTable, Qwen4WeightError,
};

/// SplitMix64 additive increment (`floor(2^64 / phi)`).
pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// SplitMix64 mixing constant 1.
pub const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
/// SplitMix64 mixing constant 2.
pub const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
/// Prime multiplier separating PLE layers in the hash seed.
pub const LAYER_SEED_PRIME: u64 = 10_007;
/// Default bounded host row capacity for PLE n-gram table lookups (`2_097_152`
/// rows = `512 MiB` max lazy BF16 slab for `ple_head_dim = 128`, `0 B` upfront;
/// holds all unique n-gram rows of concurrent 128K prompts hot in RAM).
pub const DEFAULT_PLE_CACHE_ROWS: usize = 2_097_152;
/// Persistent NVMe `pread` worker threads used for parallel PLE miss batching.
/// 32 workers saturate Apple Silicon NVMe random `F_NOCACHE` QD32 IOPS when
/// `(weight, scales, biases)` reads are fanned out independently across the pool.
const DEFAULT_PLE_PREAD_THREADS: usize = 32;
/// Default persistent per-worker-`fd` NVMe `pread` worker count (`QD = 16`) for
/// GGUF `IQ4_NL` single-`pread` PLE tables (`90 B/row` for `ple_head_dim = 160`).
pub const DEFAULT_GGUF_PLE_PREAD_THREADS: usize = 16;
/// Default host-RAM Clock-LRU byte budget (`256 MiB`) for compressed GGUF `IQ4_NL` PLE rows.
pub const DEFAULT_GGUF_PLE_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Minimum unique cache misses before fanning out across the `QD = 16` per-worker-`fd` pool.
const MIN_GGUF_PLE_PARALLEL_PREAD_MISSES: usize = 4;
/// Background coordinator threads for GGUF `IQ4_NL` cross-chunk async read-ahead.
const GGUF_PLE_PREFETCH_WORKERS: usize = 2;
/// Epsilon inside `sqrt(max(|raw_gate|, eps))` for signed-sqrt gating.
pub const PLE_GATE_EPS: f32 = 1e-6;

const PLE_STATE_MAGIC: [u8; 4] = *b"Q4PL";
const PLE_STATE_VERSION: u32 = 1;

/// Magic header for packed single-`pread` PLE row cache files (`ple-rows.bin`).
pub const PLE_PACKED_ROWS_MAGIC: [u8; 8] = *b"Q4PLEROW";
/// Binary format version for packed single-`pread` PLE row cache files.
pub const PLE_PACKED_ROWS_VERSION: u32 = 1;
/// Fixed header size in bytes for `ple-rows.bin`.
pub const PLE_PACKED_ROWS_HEADER_BYTES: usize = 128;
/// Maximum stored `weights_key` byte length inside the `ple-rows.bin` header.
const PLE_PACKED_ROWS_MAX_KEY_BYTES: usize = 64;
/// Environment variable overriding the root Genie cache directory.
pub const GENIE_CACHE_DIR_ENV: &str = "GENIE_CACHE_DIR";
/// Subdirectory under the Genie cache root storing repacked weight caches.
const WEIGHTS_CACHE_SUBDIR: &str = "weights-cache";
/// Default filename for the primary PLE layer's packed single-`pread` row file.
pub const PLE_PACKED_ROWS_FILENAME: &str = "ple-rows.bin";
/// Atomic counter for unique temporary filenames during `ple-rows.bin` writes.
static PACKED_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Virtual memory page stride used to pre-fault newly grown PLE LRU slab pages.
#[cfg(target_os = "macos")]
const PREFAULT_PAGE_STRIDE_BYTES: usize = 16_384;
#[cfg(not(target_os = "macos"))]
const PREFAULT_PAGE_STRIDE_BYTES: usize = 4_096;

/// Errors produced by PLE hashing, table lookup, state codec, or forward passes.
#[derive(Debug)]
pub enum PleError {
    /// Invalid PLE configuration, layer index, or tensor/buffer shape.
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    /// Malformed or incompatible serialized PLE state.
    InvalidState(String),
    /// Underlying weight/mmap table error.
    Weight(Qwen4WeightError),
    /// Underlying hyper-connection helper error.
    Hc(HcError),
    /// Underlying Metal GPU error.
    Gpu(GpuError),
}

impl fmt::Display for PleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { context, detail } => {
                write!(f, "PLE shape error in {context}: {detail}")
            }
            Self::InvalidState(detail) => write!(f, "PLE state error: {detail}"),
            Self::Weight(err) => write!(f, "PLE weight error: {err}"),
            Self::Hc(err) => write!(f, "PLE norm/HC error: {err}"),
            Self::Gpu(err) => write!(f, "PLE GPU error: {err}"),
        }
    }
}

impl std::error::Error for PleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidShape { .. } | Self::InvalidState(_) => None,
            Self::Weight(err) => Some(err),
            Self::Hc(err) => Some(err),
            Self::Gpu(err) => Some(err),
        }
    }
}

impl From<Qwen4WeightError> for PleError {
    fn from(err: Qwen4WeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<HcError> for PleError {
    fn from(err: HcError) -> Self {
        Self::Hc(err)
    }
}

impl From<GpuError> for PleError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Exact SplitMix64 mixing function used by Qwen4 PLE n-gram hashing.
#[inline]
pub const fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Deterministic primality test for PLE head vocabulary sizing.
pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let limit = (value as f64).sqrt() as u64 + 1;
    let mut divisor = 3u64;
    while divisor <= limit && divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Return the `count`-th prime strictly greater than `start` (`count >= 1`).
pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime = prime.saturating_add(1);
        while !is_prime(prime) {
            prime = prime.saturating_add(1);
        }
    }
    prime
}

/// Derive the `ngram_size` odd positive hash multipliers for a PLE layer.
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(LAYER_SEED_PRIME.wrapping_mul(ple_layer_index as u64));
    let mut multipliers = Vec::with_capacity(ngram_size);
    for index in 0..ngram_size {
        let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
        let odd = 2u64
            .wrapping_mul(splitmix64(value) % half_bound)
            .wrapping_add(1);
        multipliers.push(odd as i64);
    }
    multipliers
}

/// Deterministic n-gram hashing specification for one PLE decoder layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHashSpec {
    pub layer_idx: usize,
    pub ple_layer_index: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub ple_head_dim: usize,
    pub eos_token_id: i64,
    /// Optional image placeholder token ID substituted for vision embedding
    /// positions (`qwen4exp.ple.image_token_id`, e.g. `248056`); falls back to
    /// `eos_token_id` when `None` or `Some(0)` (matching `llama.cpp`).
    pub image_token_id: Option<u32>,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub total_vocab_size: usize,
    pub padded_vocab_size: usize,
}

impl PleHashSpec {
    /// Context window length (`ngram_size - 1`).
    pub const fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// Effective token ID hashed for vision embedding positions, matching
    /// `llama.cpp/src/models/qwen4exp.cpp:1694-1696` (`ple_image_token_id != 0 ?
    /// ple_image_token_id : ple_eos_token_id`).
    pub const fn effective_image_token_id(&self) -> u32 {
        match self.image_token_id {
            Some(id) if id != 0 => id,
            _ => self.eos_token_id as u32,
        }
    }

    /// Override the optional `image_token_id` substituted at vision positions.
    pub const fn with_image_token_id(mut self, image_token_id: Option<u32>) -> Self {
        self.image_token_id = image_token_id;
        self
    }

    /// Derive the PLE hash specification purely from [`Qwen4TextConfig`].
    pub fn from_config(config: &Qwen4TextConfig, layer_idx: usize) -> Result<Self, PleError> {
        let ple_layer_index =
            config
                .ple_layer_index(layer_idx)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "PleHashSpec::from_config",
                    detail: format!(
                        "layer {layer_idx} is not in ple_layer_ids {:?}",
                        config.ple_layer_ids
                    ),
                })?;
        let eos = config
            .primary_eos_token_id()
            .ok_or_else(|| PleError::InvalidShape {
                context: "PleHashSpec::from_config",
                detail: "PLE requires at least one eos_token_id".to_owned(),
            })?;
        if config.ngram_size < 2 || config.heads_per_ngram == 0 {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::from_config",
                detail: format!(
                    "ngram_size ({}) must be >= 2 and heads_per_ngram ({}) >= 1",
                    config.ngram_size, config.heads_per_ngram
                ),
            });
        }
        let ngram_heads = config.ngram_heads();
        let ple_head_dim = config.ple_head_dim();
        if ple_head_dim == 0 || ngram_heads * ple_head_dim != config.ple_embed_dim {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::from_config",
                detail: format!(
                    "ple_embed_dim ({}) is not evenly divisible by ngram_heads ({ngram_heads})",
                    config.ple_embed_dim
                ),
            });
        }

        if let Some(gguf_meta) = &config.ple_gguf_metadata {
            if gguf_meta.layer_multipliers.len() != config.ngram_size {
                return Err(PleError::InvalidShape {
                    context: "PleHashSpec::from_config",
                    detail: format!(
                        "GGUF ple.layer_multipliers length {} != ngram_size {}",
                        gguf_meta.layer_multipliers.len(),
                        config.ngram_size
                    ),
                });
            }
            if gguf_meta.head_vocab_sizes.len() != ngram_heads
                || gguf_meta.head_offsets.len() != ngram_heads
            {
                return Err(PleError::InvalidShape {
                    context: "PleHashSpec::from_config",
                    detail: format!(
                        "GGUF PLE head arrays (sizes={}, offsets={}) != ngram_heads ({ngram_heads})",
                        gguf_meta.head_vocab_sizes.len(),
                        gguf_meta.head_offsets.len()
                    ),
                });
            }
            let mut total_vocab_size = 0usize;
            let mut padded_vocab_size = 0usize;
            for (&off, &sz) in gguf_meta
                .head_offsets
                .iter()
                .zip(gguf_meta.head_vocab_sizes.iter())
            {
                if off < 0 || sz <= 0 {
                    return Err(PleError::InvalidShape {
                        context: "PleHashSpec::from_config",
                        detail: format!("invalid GGUF PLE head range offset={off}, size={sz}"),
                    });
                }
                let sz_u = sz as usize;
                let end_u =
                    (off as usize)
                        .checked_add(sz_u)
                        .ok_or_else(|| PleError::InvalidShape {
                            context: "PleHashSpec::from_config",
                            detail: "GGUF PLE head end overflow".to_owned(),
                        })?;
                total_vocab_size =
                    total_vocab_size
                        .checked_add(sz_u)
                        .ok_or_else(|| PleError::InvalidShape {
                            context: "PleHashSpec::from_config",
                            detail: "total PLE vocab size overflow".to_owned(),
                        })?;
                padded_vocab_size = padded_vocab_size.max(end_u);
            }
            return Ok(Self {
                layer_idx,
                ple_layer_index,
                ngram_size: config.ngram_size,
                heads_per_ngram: config.heads_per_ngram,
                ngram_heads,
                ple_head_dim,
                eos_token_id: i64::from(gguf_meta.eos_token_id),
                image_token_id: gguf_meta.image_token_id,
                layer_multipliers: gguf_meta.layer_multipliers.clone(),
                head_vocab_sizes: gguf_meta.head_vocab_sizes.clone(),
                head_offsets: gguf_meta.head_offsets.clone(),
                total_vocab_size,
                padded_vocab_size,
            });
        }

        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total_vocab_size = 0usize;
        let base = config.ngram_vocab_size_base.saturating_sub(1) as u64;
        for head_idx in 0..ngram_heads {
            let global_head_idx = ple_layer_index * ngram_heads + head_idx;
            let size = find_nth_prime_after(base, global_head_idx + 1) as usize;
            head_vocab_sizes.push(size as i64);
            head_offsets.push(total_vocab_size as i64);
            total_vocab_size =
                total_vocab_size
                    .checked_add(size)
                    .ok_or_else(|| PleError::InvalidShape {
                        context: "PleHashSpec::from_config",
                        detail: "total PLE vocab size overflow".to_owned(),
                    })?;
        }

        let divisor = config.make_ngram_vocab_size_divisible_by.max(1);
        let padded_vocab_size = total_vocab_size.div_ceil(divisor) * divisor;
        let layer_multipliers = build_layer_multipliers(
            config.vocab_size,
            config.ngram_size,
            ple_layer_index,
            config.seed,
        );

        Ok(Self {
            layer_idx,
            ple_layer_index,
            ngram_size: config.ngram_size,
            heads_per_ngram: config.heads_per_ngram,
            ngram_heads,
            ple_head_dim,
            eos_token_id: i64::from(eos),
            image_token_id: Some(DEFAULT_IMAGE_TOKEN_ID),
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            total_vocab_size,
            padded_vocab_size,
        })
    }

    /// Derive the PLE hash specification from `config`, overriding multipliers,
    /// head sizes, or head offsets with checkpoint tensors when present on
    /// `table`.
    pub fn from_config_and_table(
        config: &Qwen4TextConfig,
        table: &PleMmapTable,
    ) -> Result<Self, PleError> {
        let mut spec = Self::from_config(config, table.layer_idx())?;
        if table.row_width() != spec.ple_head_dim {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::from_config_and_table",
                detail: format!(
                    "table row_width ({}) != ple_head_dim ({})",
                    table.row_width(),
                    spec.ple_head_dim
                ),
            });
        }
        if let Some(mults) = &table.layer_multipliers {
            if mults.len() != spec.ngram_size {
                return Err(PleError::InvalidShape {
                    context: "layer_multipliers",
                    detail: format!("expected {}, got {}", spec.ngram_size, mults.len()),
                });
            }
            spec.layer_multipliers = mults.clone();
        }
        if let Some(sizes) = &table.ngram_heads_vocab_sizes {
            if sizes.len() != spec.ngram_heads {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_vocab_sizes",
                    detail: format!("expected {}, got {}", spec.ngram_heads, sizes.len()),
                });
            }
            if sizes.iter().any(|&s| s <= 0) {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_vocab_sizes",
                    detail: "all head vocab sizes must be positive".to_owned(),
                });
            }
            spec.head_vocab_sizes = sizes.clone();
        }
        if let Some(offsets) = &table.ngram_heads_offsets {
            if offsets.len() != spec.ngram_heads {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_offsets",
                    detail: format!("expected {}, got {}", spec.ngram_heads, offsets.len()),
                });
            }
            if offsets.iter().any(|&o| o < 0) {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_offsets",
                    detail: "all head offsets must be non-negative".to_owned(),
                });
            }
            spec.head_offsets = offsets.clone();
        }
        Ok(spec)
    }

    /// Compute per-head `(head_idx, local_row, global_row)` tuples for `input_ids`
    /// while advancing `token_context` in place.
    ///
    /// Output length is `input_ids.len() * self.ngram_heads`, ordered
    /// `[token_0_head_0, ..., token_0_head_{H-1}, token_1_head_0, ...]`.
    pub fn hash_tokens(
        &self,
        input_ids: &[u32],
        token_context: &mut [i64],
    ) -> Result<Vec<PleHeadLookup>, PleError> {
        let context_len = self.context_len();
        if token_context.len() != context_len {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::hash_tokens",
                detail: format!(
                    "expected token_context length {context_len}, got {}",
                    token_context.len()
                ),
            });
        }
        if input_ids.is_empty() {
            return Ok(Vec::new());
        }

        let total_len = context_len + input_ids.len();
        let mut history = Vec::with_capacity(total_len);
        history.extend_from_slice(token_context);
        for &tok in input_ids {
            history.push(i64::from(tok));
        }

        // Advance rolling token context to the trailing `context_len` tokens.
        token_context.copy_from_slice(&history[total_len - context_len..]);

        // For each position `p`, record the index of the latest EOS strictly
        // preceding `p` (`-1` if none). An EOS token does NOT mask itself.
        let mut prev_eos = vec![-1isize; total_len];
        let mut last_eos = -1isize;
        for (pos, &tok) in history.iter().enumerate() {
            prev_eos[pos] = last_eos;
            if tok == self.eos_token_id {
                last_eos = pos as isize;
            }
        }

        // Helper matching `_shift_right_ignore_eos` exactly.
        let shifted = |pos: usize, shift: usize| -> i64 {
            if shift == 0 {
                return history[pos];
            }
            let segment_start = prev_eos[pos] + 1;
            let pos_in_segment = (pos as isize) - segment_start;
            if pos >= shift && pos_in_segment >= (shift as isize) {
                history[pos - shift]
            } else {
                self.eos_token_id
            }
        };

        let mut out = Vec::with_capacity(input_ids.len() * self.ngram_heads);
        for tok_idx in 0..input_ids.len() {
            let pos = context_len + tok_idx;
            for ngram in 2..=self.ngram_size {
                let mut mixed = shifted(pos, 0).wrapping_mul(self.layer_multipliers[0]);
                for (shift, &multiplier) in self
                    .layer_multipliers
                    .iter()
                    .enumerate()
                    .take(ngram)
                    .skip(1)
                {
                    mixed ^= shifted(pos, shift).wrapping_mul(multiplier);
                }
                let head_base = (ngram - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let head_idx = head_base + g;
                    let vocab_size = self.head_vocab_sizes[head_idx];
                    let local_row = mixed.rem_euclid(vocab_size) as usize;
                    let global_row = (local_row as i64 + self.head_offsets[head_idx]) as usize;
                    out.push(PleHeadLookup {
                        head_idx,
                        local_row,
                        global_row,
                    });
                }
            }
        }
        Ok(out)
    }

    /// Substitute [`Self::effective_image_token_id`] (`ple.image_token_id`, e.g.
    /// `248056`, or `ple.eos_token_id` when absent) at every position marked
    /// `true` in `vision_positions`, matching `llama.cpp/src/models/qwen4exp.cpp:1694-1700`.
    pub fn substitute_vision_tokens(
        &self,
        input_ids: &[u32],
        vision_positions: &[bool],
    ) -> Result<Vec<u32>, PleError> {
        if input_ids.len() != vision_positions.len() {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::substitute_vision_tokens",
                detail: format!(
                    "input_ids len {} != vision_positions len {}",
                    input_ids.len(),
                    vision_positions.len()
                ),
            });
        }
        let img_tok = self.effective_image_token_id();
        Ok(input_ids
            .iter()
            .zip(vision_positions.iter())
            .map(|(&tok, &is_vis)| if is_vis { img_tok } else { tok })
            .collect())
    }

    /// Compute per-head lookups while substituting [`Self::effective_image_token_id`]
    /// at every vision embedding position (`vision_positions[i] == true`) instead of
    /// zero-masking, and advancing `token_context` with the substituted token stream.
    pub fn hash_tokens_with_vision_mask(
        &self,
        input_ids: &[u32],
        vision_positions: Option<&[bool]>,
        token_context: &mut [i64],
    ) -> Result<Vec<PleHeadLookup>, PleError> {
        match vision_positions {
            Some(mask) => {
                let effective = self.substitute_vision_tokens(input_ids, mask)?;
                self.hash_tokens(&effective, token_context)
            }
            None => self.hash_tokens(input_ids, token_context),
        }
    }

    /// Non-mutating tree n-gram hashing with [`Self::effective_image_token_id`]
    /// substitution at vision embedding positions (`vision_positions[i] == true`).
    pub fn hash_tokens_tree_with_vision_mask(
        &self,
        input_ids: &[u32],
        parents: &[i32],
        vision_positions: Option<&[bool]>,
        token_context: &[i64],
    ) -> Result<Vec<PleHeadLookup>, PleError> {
        match vision_positions {
            Some(mask) => {
                let effective = self.substitute_vision_tokens(input_ids, mask)?;
                self.hash_tokens_tree(&effective, parents, token_context)
            }
            None => self.hash_tokens_tree(input_ids, parents, token_context),
        }
    }

    /// Non-mutating tree n-gram hashing for speculative tree verification (`parents[t] < t`,
    /// root `parents[0] == -1`). Produces exact EOS-aware ancestor n-grams along each node's
    /// root-to-node path matching sequential `hash_tokens` bit-for-bit.
    pub fn hash_tokens_tree(
        &self,
        input_ids: &[u32],
        parents: &[i32],
        token_context: &[i64],
    ) -> Result<Vec<PleHeadLookup>, PleError> {
        let context_len = self.context_len();
        if token_context.len() != context_len {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::hash_tokens_tree",
                detail: format!(
                    "expected token_context length {context_len}, got {}",
                    token_context.len()
                ),
            });
        }
        if input_ids.len() != parents.len() {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::hash_tokens_tree",
                detail: format!(
                    "input_ids len {} != parents len {}",
                    input_ids.len(),
                    parents.len()
                ),
            });
        }
        if input_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut out = Vec::with_capacity(input_ids.len() * self.ngram_heads);
        let mut window = vec![self.eos_token_id; self.ngram_size];
        for tok_idx in 0..input_ids.len() {
            // Collect up to `ngram_size` causal tokens ending at `tok_idx` (`window[0] = self`,
            // `window[1] = parent`, ...) stopping after the first strictly preceding EOS.
            window.fill(self.eos_token_id);
            window[0] = i64::from(input_ids[tok_idx]);
            let mut cur = parents[tok_idx];
            let mut past_steps = 0usize;
            for slot in window.iter_mut().take(self.ngram_size).skip(1) {
                let tok = if cur >= 0 {
                    let u = cur as usize;
                    let t = i64::from(input_ids[u]);
                    cur = parents[u];
                    t
                } else {
                    past_steps += 1;
                    if past_steps <= context_len {
                        token_context[context_len - past_steps]
                    } else {
                        self.eos_token_id
                    }
                };
                if tok == self.eos_token_id {
                    // Strictly preceding EOS masks itself and all earlier tokens in this n-gram.
                    break;
                }
                *slot = tok;
            }

            for ngram in 2..=self.ngram_size {
                let mut mixed = window[0].wrapping_mul(self.layer_multipliers[0]);
                for (shift, &multiplier) in self
                    .layer_multipliers
                    .iter()
                    .enumerate()
                    .take(ngram)
                    .skip(1)
                {
                    mixed ^= window[shift].wrapping_mul(multiplier);
                }
                let head_base = (ngram - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let head_idx = head_base + g;
                    let vocab_size = self.head_vocab_sizes[head_idx];
                    let local_row = mixed.rem_euclid(vocab_size) as usize;
                    let global_row = (local_row as i64 + self.head_offsets[head_idx]) as usize;
                    out.push(PleHeadLookup {
                        head_idx,
                        local_row,
                        global_row,
                    });
                }
            }
        }
        Ok(out)
    }
}

/// One resolved per-head lookup address for a single token and n-gram head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleHeadLookup {
    pub head_idx: usize,
    pub local_row: usize,
    pub global_row: usize,
}

/// Rolling state for one PLE layer (token n-gram history + dilated conv1d history).
#[derive(Debug, Clone, PartialEq)]
pub struct PleState {
    pub token_context: Vec<i64>,
    pub conv_state: Vec<f32>,
    pub conv_state_len: usize,
    pub channels: usize,
}

/// Owned snapshot of [`PleState`] for prefix-cache save/restore.
#[derive(Debug, Clone, PartialEq)]
pub struct PleStateSnapshot {
    pub token_context: Vec<i64>,
    pub conv_state: Vec<f32>,
    pub conv_state_len: usize,
    pub channels: usize,
}

impl PleState {
    /// Allocate a fresh PLE state initialized to `eos_token_id` token context
    /// and zeroed dilated-conv1d history.
    pub fn new(
        ngram_size: usize,
        ple_conv_kernel_size: usize,
        hc_hidden_size: usize,
        eos_token_id: u32,
    ) -> Result<Self, PleError> {
        if ngram_size < 2 || ple_conv_kernel_size == 0 || hc_hidden_size == 0 {
            return Err(PleError::InvalidShape {
                context: "PleState::new",
                detail: format!(
                    "invalid dimensions ngram_size={ngram_size}, kernel={ple_conv_kernel_size}, channels={hc_hidden_size}"
                ),
            });
        }
        let context_len = ngram_size - 1;
        let conv_state_len = (ple_conv_kernel_size - 1) * ngram_size;
        Ok(Self {
            token_context: vec![i64::from(eos_token_id); context_len],
            conv_state: vec![0.0f32; conv_state_len * hc_hidden_size],
            conv_state_len,
            channels: hc_hidden_size,
        })
    }

    /// Reset to initial empty-sequence state.
    pub fn reset(&mut self, eos_token_id: u32) {
        self.token_context.fill(i64::from(eos_token_id));
        self.conv_state.fill(0.0);
    }

    /// Capture an immutable snapshot of this state.
    pub fn snapshot(&self) -> PleStateSnapshot {
        PleStateSnapshot {
            token_context: self.token_context.clone(),
            conv_state: self.conv_state.clone(),
            conv_state_len: self.conv_state_len,
            channels: self.channels,
        }
    }

    /// Restore from a previously captured snapshot.
    pub fn restore(&mut self, snap: &PleStateSnapshot) -> Result<(), PleError> {
        if snap.token_context.len() != self.token_context.len()
            || snap.conv_state_len != self.conv_state_len
            || snap.channels != self.channels
            || snap.conv_state.len() != self.conv_state.len()
        {
            return Err(PleError::InvalidState(
                "snapshot dimensions do not match PLE state".to_owned(),
            ));
        }
        self.token_context.copy_from_slice(&snap.token_context);
        self.conv_state.copy_from_slice(&snap.conv_state);
        Ok(())
    }

    /// Serialize to a deterministic, versioned byte buffer for prefix-cache storage.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(20 + self.token_context.len() * 8 + self.conv_state.len() * 4);
        out.extend_from_slice(&PLE_STATE_MAGIC);
        out.extend_from_slice(&PLE_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.token_context.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.conv_state_len as u32).to_le_bytes());
        out.extend_from_slice(&(self.channels as u32).to_le_bytes());
        for &tok in &self.token_context {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        for &val in &self.conv_state {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Deserialize from bytes produced by [`Self::to_bytes`], validating magic,
    /// version, and exact byte length.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PleError> {
        if bytes.len() < 20 {
            return Err(PleError::InvalidState(format!(
                "PLE state buffer too short: {} bytes",
                bytes.len()
            )));
        }
        if bytes[0..4] != PLE_STATE_MAGIC {
            return Err(PleError::InvalidState("invalid PLE state magic".to_owned()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != PLE_STATE_VERSION {
            return Err(PleError::InvalidState(format!(
                "unsupported PLE state version {version}"
            )));
        }
        let ctx_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let conv_state_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let channels = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;

        let conv_elems = conv_state_len
            .checked_mul(channels)
            .ok_or_else(|| PleError::InvalidState("PLE conv state size overflow".to_owned()))?;
        let expected_len = 20usize
            .checked_add(ctx_len.saturating_mul(8))
            .and_then(|v| v.checked_add(conv_elems.saturating_mul(4)))
            .ok_or_else(|| PleError::InvalidState("PLE byte size overflow".to_owned()))?;
        if bytes.len() != expected_len {
            return Err(PleError::InvalidState(format!(
                "PLE state byte count mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut offset = 20;
        let mut token_context = Vec::with_capacity(ctx_len);
        for _ in 0..ctx_len {
            token_context.push(i64::from_le_bytes(
                bytes[offset..offset + 8].try_into().unwrap(),
            ));
            offset += 8;
        }
        let mut conv_state = Vec::with_capacity(conv_elems);
        for _ in 0..conv_elems {
            conv_state.push(f32::from_le_bytes(
                bytes[offset..offset + 4].try_into().unwrap(),
            ));
            offset += 4;
        }

        Ok(Self {
            token_context,
            conv_state,
            conv_state_len,
            channels,
        })
    }
}

/// Abstract backing storage for PLE n-gram row reads (`PleMmapTable` or in-memory
/// test fixtures).
pub trait PleTableSource {
    fn row_width(&self) -> usize;

    /// Total flat row count backing this table when known (required to build
    /// or validate a contiguous single-`pread` packed row file).
    fn row_count(&self) -> Option<usize> {
        None
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError>;

    /// Return `Some(format)` when this source serves uniform affine `G64` rows
    /// (`Q4`, `Q5`, `Q6`, or `Q8` with `group_size == 64` and `BF16` or `F16`
    /// scales/biases) suitable for single-`pread` packing and GPU raw row-cache gather.
    fn uniform_affine_g64_format(&self) -> Option<RowCacheAffineG64Format> {
        self.uniform_q4g64_scale_dtype()
            .map(RowCacheAffineG64Format::q4)
    }

    /// Return `Some(scale_dtype)` when this source serves uniform `Q4G64` rows
    /// (`BF16` or `F16` scales/biases) suitable for GPU raw row-cache gather.
    fn uniform_q4g64_scale_dtype(&self) -> Option<RowCacheScaleDtype> {
        None
    }

    /// Read raw affine `G64` packed payload bytes and interleaved
    /// `(scale_u16, bias_u16)` metadata (`(row_width / 64) * 4` bytes) without
    /// CPU dequantization.
    fn read_lookup_raw_affine_g64(
        &self,
        lookup: PleHeadLookup,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        if self.uniform_q4g64_scale_dtype().is_some() {
            return self.read_lookup_raw_q4g64(lookup, dst_packed, dst_meta);
        }
        Err(PleError::InvalidState(
            "PLE source does not support raw affine G64 reads".to_owned(),
        ))
    }

    /// Read raw affine `G64` bytes by flat global row index `0..row_count()`.
    fn read_flat_row_raw_affine_g64(
        &self,
        flat_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        self.read_lookup_raw_affine_g64(
            PleHeadLookup {
                head_idx: 0,
                local_row: flat_row,
                global_row: flat_row,
            },
            dst_packed,
            dst_meta,
        )
    }

    /// Bulk-read `count` consecutive global flat affine `G64` rows starting at
    /// `row_start` into contiguous `[packed | interleaved_meta]` records.
    /// Defaults to row-by-row for synthetic test sources; `PleMmapTable`
    /// overrides with sequential bulk I/O.
    fn read_flat_rows_interleaved_affine_g64(
        &self,
        row_start: usize,
        count: usize,
        dst_interleaved: &mut [u8],
        _scratch_w: &mut Vec<u8>,
        _scratch_s: &mut Vec<u8>,
        _scratch_b: &mut Vec<u8>,
    ) -> Result<(), PleError> {
        let format = self.uniform_affine_g64_format().ok_or_else(|| {
            PleError::InvalidState("PLE source is not uniform affine G64".to_owned())
        })?;
        let packed_row_bytes = format.packed_bytes_per_row(self.row_width());
        let meta_row_bytes = format.meta_bytes_per_row(self.row_width());
        let row_stride = packed_row_bytes + meta_row_bytes;
        if let Some(total_rows) = self.row_count() {
            if row_start
                .checked_add(count)
                .is_none_or(|end| end > total_rows)
            {
                return Err(PleError::InvalidShape {
                    context: "PleTableSource::read_flat_rows_interleaved_affine_g64",
                    detail: format!(
                        "row range {row_start}..+{count} exceeds row_count {total_rows}"
                    ),
                });
            }
        }
        let needed_bytes = count
            .checked_mul(row_stride)
            .ok_or_else(|| PleError::InvalidShape {
                context: "PleTableSource::read_flat_rows_interleaved_affine_g64",
                detail: format!("byte span overflow for count={count}, row_stride={row_stride}"),
            })?;
        if dst_interleaved.len() < needed_bytes {
            return Err(PleError::InvalidShape {
                context: "PleTableSource::read_flat_rows_interleaved_affine_g64",
                detail: format!(
                    "dst_interleaved length {} < required {needed_bytes}",
                    dst_interleaved.len()
                ),
            });
        }
        for local in 0..count {
            let dst = &mut dst_interleaved[local * row_stride..(local + 1) * row_stride];
            let (dst_p, dst_m) = dst.split_at_mut(packed_row_bytes);
            self.read_flat_row_raw_affine_g64(row_start + local, dst_p, dst_m)?;
        }
        Ok(())
    }

    /// Whether this source supports issuing the 3 raw affine `G64` tensors
    /// (`weight`, `scales`, `biases`) as independent parallel `pread` work items.
    fn supports_split_raw_affine_g64_parts(&self) -> bool {
        self.supports_split_raw_q4g64_parts()
    }

    /// Read one raw affine `G64` component (`part`: `0` = packed weights,
    /// `1` = scales, `2` = biases) without CPU dequantization.
    fn read_lookup_raw_affine_g64_part(
        &self,
        lookup: PleHeadLookup,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), PleError> {
        if self.uniform_q4g64_scale_dtype().is_some() {
            return self.read_lookup_raw_q4g64_part(lookup, part, dst);
        }
        Err(PleError::InvalidState(
            "PLE source does not support split raw affine G64 part reads".to_owned(),
        ))
    }

    /// Read raw `Q4G64` packed nibbles (`row_width / 2` bytes) and interleaved
    /// `(scale_u16, bias_u16)` metadata (`(row_width / 64) * 4` bytes) without
    /// CPU dequantization.
    fn read_lookup_raw_q4g64(
        &self,
        _lookup: PleHeadLookup,
        _dst_packed: &mut [u8],
        _dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        Err(PleError::InvalidState(
            "PLE source does not support raw Q4G64 reads".to_owned(),
        ))
    }

    /// Read raw `Q4G64` bytes by flat global row index `0..row_count()`.
    fn read_flat_row_raw_q4g64(
        &self,
        flat_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        self.read_lookup_raw_q4g64(
            PleHeadLookup {
                head_idx: 0,
                local_row: flat_row,
                global_row: flat_row,
            },
            dst_packed,
            dst_meta,
        )
    }

    /// Bulk-read `count` consecutive global flat `Q4G64` rows starting at `row_start`
    /// into contiguous `[packed | interleaved_meta]` records. Defaults to row-by-row
    /// for synthetic test sources; `PleMmapTable` overrides with sequential bulk I/O.
    fn read_flat_rows_interleaved_q4g64(
        &self,
        row_start: usize,
        count: usize,
        dst_interleaved: &mut [u8],
        _scratch_w: &mut Vec<u8>,
        _scratch_s: &mut Vec<u8>,
        _scratch_b: &mut Vec<u8>,
    ) -> Result<(), PleError> {
        let packed_row_bytes = self.row_width() / 2;
        let meta_row_bytes = (self.row_width() / 64) * 4;
        let row_stride = packed_row_bytes + meta_row_bytes;
        for local in 0..count {
            let dst = &mut dst_interleaved[local * row_stride..(local + 1) * row_stride];
            let (dst_p, dst_m) = dst.split_at_mut(packed_row_bytes);
            self.read_flat_row_raw_q4g64(row_start + local, dst_p, dst_m)?;
        }
        Ok(())
    }

    /// Whether this source supports issuing the 3 raw `Q4G64` tensors (`weight`,
    /// `scales`, `biases`) as independent parallel `pread` work items.
    fn supports_split_raw_q4g64_parts(&self) -> bool {
        false
    }

    /// Read one raw `Q4G64` component (`part`: `0` = packed nibbles, `1` = scales,
    /// `2` = biases) without CPU dequantization.
    fn read_lookup_raw_q4g64_part(
        &self,
        _lookup: PleHeadLookup,
        _part: u8,
        _dst: &mut [u8],
    ) -> Result<(), PleError> {
        Err(PleError::InvalidState(
            "PLE source does not support split raw Q4G64 part reads".to_owned(),
        ))
    }
}

impl PleTableSource for PleMmapTable {
    fn row_width(&self) -> usize {
        PleMmapTable::row_width(self)
    }

    fn row_count(&self) -> Option<usize> {
        Some(PleMmapTable::row_count(self))
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        match self.layout() {
            PleMmapLayout::PerHead { .. } => {
                self.read_head_row_f32(lookup.head_idx, lookup.local_row, dst)?;
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                self.read_row_f32(lookup.global_row, dst)?;
            }
        }
        Ok(())
    }

    fn uniform_affine_g64_format(&self) -> Option<RowCacheAffineG64Format> {
        PleMmapTable::uniform_affine_g64_format(self)
    }

    fn uniform_q4g64_scale_dtype(&self) -> Option<RowCacheScaleDtype> {
        PleMmapTable::uniform_q4g64_scale_dtype(self)
    }

    fn read_lookup_raw_affine_g64(
        &self,
        lookup: PleHeadLookup,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        match self.layout() {
            PleMmapLayout::PerHead { .. } => {
                self.read_head_row_raw_affine_g64(
                    lookup.head_idx,
                    lookup.local_row,
                    dst_packed,
                    dst_meta,
                )?;
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                self.read_row_raw_affine_g64(lookup.global_row, dst_packed, dst_meta)?;
            }
        }
        Ok(())
    }

    fn read_flat_row_raw_affine_g64(
        &self,
        flat_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        self.read_row_raw_affine_g64(flat_row, dst_packed, dst_meta)?;
        Ok(())
    }

    fn read_flat_rows_interleaved_affine_g64(
        &self,
        row_start: usize,
        count: usize,
        dst_interleaved: &mut [u8],
        scratch_w: &mut Vec<u8>,
        scratch_s: &mut Vec<u8>,
        scratch_b: &mut Vec<u8>,
    ) -> Result<(), PleError> {
        self.read_rows_range_interleaved_affine_g64(
            row_start,
            count,
            dst_interleaved,
            scratch_w,
            scratch_s,
            scratch_b,
        )?;
        Ok(())
    }

    fn supports_split_raw_affine_g64_parts(&self) -> bool {
        PleMmapTable::is_uniform_affine_g64(self)
    }

    fn read_lookup_raw_affine_g64_part(
        &self,
        lookup: PleHeadLookup,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), PleError> {
        match self.layout() {
            PleMmapLayout::PerHead { .. } => {
                self.read_head_row_raw_affine_g64_part(
                    lookup.head_idx,
                    lookup.local_row,
                    part,
                    dst,
                )?;
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                self.read_row_raw_affine_g64_part(lookup.global_row, part, dst)?;
            }
        }
        Ok(())
    }

    fn read_lookup_raw_q4g64(
        &self,
        lookup: PleHeadLookup,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        match self.layout() {
            PleMmapLayout::PerHead { .. } => {
                self.read_head_row_raw_q4g64(
                    lookup.head_idx,
                    lookup.local_row,
                    dst_packed,
                    dst_meta,
                )?;
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                self.read_row_raw_q4g64(lookup.global_row, dst_packed, dst_meta)?;
            }
        }
        Ok(())
    }

    fn read_flat_row_raw_q4g64(
        &self,
        flat_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        self.read_row_raw_q4g64(flat_row, dst_packed, dst_meta)?;
        Ok(())
    }

    fn read_flat_rows_interleaved_q4g64(
        &self,
        row_start: usize,
        count: usize,
        dst_interleaved: &mut [u8],
        scratch_w: &mut Vec<u8>,
        scratch_s: &mut Vec<u8>,
        scratch_b: &mut Vec<u8>,
    ) -> Result<(), PleError> {
        self.read_rows_range_interleaved_q4g64(
            row_start,
            count,
            dst_interleaved,
            scratch_w,
            scratch_s,
            scratch_b,
        )?;
        Ok(())
    }

    fn supports_split_raw_q4g64_parts(&self) -> bool {
        PleMmapTable::is_uniform_q4g64(self)
    }

    fn read_lookup_raw_q4g64_part(
        &self,
        lookup: PleHeadLookup,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), PleError> {
        match self.layout() {
            PleMmapLayout::PerHead { .. } => {
                self.read_head_row_raw_q4g64_part(lookup.head_idx, lookup.local_row, part, dst)?;
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                self.read_row_raw_q4g64_part(lookup.global_row, part, dst)?;
            }
        }
        Ok(())
    }
}

#[inline]
fn interleave_affine_g64_meta(scales: &[u8], biases: &[u8], dst: &mut [u8]) {
    let groups = scales.len() / 2;
    for g in 0..groups {
        dst[g * 4..g * 4 + 2].copy_from_slice(&scales[g * 2..g * 2 + 2]);
        dst[g * 4 + 2..g * 4 + 4].copy_from_slice(&biases[g * 2..g * 2 + 2]);
    }
}

/// Resolve the weights-cache root directory from the process environment:
/// `$GENIE_CACHE_DIR/weights-cache` when `GENIE_CACHE_DIR` is non-empty, else
/// `$HOME/.cache/genie/weights-cache`.
pub fn resolve_ple_weights_cache_root() -> Option<PathBuf> {
    resolve_ple_weights_cache_root_with(|key| env::var(key).ok())
}

/// Testable resolver for the weights-cache root directory using an injected
/// environment lookup.
pub fn resolve_ple_weights_cache_root_with<F>(var: F) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    let usable = |key: &str| var(key).filter(|value| !value.is_empty());
    if let Some(explicit) = usable(GENIE_CACHE_DIR_ENV) {
        return Some(PathBuf::from(explicit).join(WEIGHTS_CACHE_SUBDIR));
    }
    if let Some(home) = usable("HOME") {
        return Some(
            PathBuf::from(home)
                .join(".cache")
                .join("genie")
                .join(WEIGHTS_CACHE_SUBDIR),
        );
    }
    None
}

/// Normalize a `weights_key` into a safe directory-name and header identity
/// (`<= 64` ASCII hex/safe bytes). Rejects empty keys.
fn normalize_weights_key(weights_key: &str) -> Option<String> {
    if weights_key.is_empty() {
        return None;
    }
    let is_safe_direct = weights_key.len() <= PLE_PACKED_ROWS_MAX_KEY_BYTES
        && weights_key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if is_safe_direct {
        return Some(weights_key.to_owned());
    }
    let digest = Sha256::digest(weights_key.as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Some(hex)
}

/// Build the target path for a packed single-`pread` PLE row file under
/// `weights_cache_root`:
/// `<weights_cache_root>/<weights_key>/ple-rows.bin` for the primary PLE layer
/// (`ple_layer_index == 0`), or `ple-rows-layer-<layer_idx>.bin` for additional
/// PLE layers.
pub fn ple_packed_rows_path(
    weights_cache_root: &Path,
    weights_key: &str,
    ple_layer_index: usize,
    layer_idx: usize,
) -> Option<PathBuf> {
    let key = normalize_weights_key(weights_key)?;
    let filename = if ple_layer_index == 0 {
        PLE_PACKED_ROWS_FILENAME.to_owned()
    } else {
        format!("ple-rows-layer-{layer_idx}.bin")
    };
    Some(weights_cache_root.join(key).join(filename))
}

#[cfg(unix)]
fn read_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    file.read_exact_at(dst, offset)
}

#[cfg(not(unix))]
fn read_exact_at(_file: &File, _offset: u64, _dst: &mut [u8]) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "positioned pread is only supported on Unix",
    ))
}

fn encode_scale_dtype(scale_dtype: RowCacheScaleDtype) -> u32 {
    match scale_dtype {
        RowCacheScaleDtype::Bf16 => 0,
        RowCacheScaleDtype::F16 => 1,
    }
}

fn decode_scale_dtype(raw: u32) -> Option<RowCacheScaleDtype> {
    match raw {
        0 => Some(RowCacheScaleDtype::Bf16),
        1 => Some(RowCacheScaleDtype::F16),
        _ => None,
    }
}

fn encode_affine_g64_format(format: RowCacheAffineG64Format) -> u32 {
    let scale_tag = encode_scale_dtype(format.scale_dtype);
    match format.bits {
        // Preserve v1 Q4G64 binary compatibility (`0` = Bf16, `1` = F16) so
        // existing on-disk Q4G64 `ple-rows.bin` caches remain valid without rebuild.
        RowCacheAffineBits::Q4 => scale_tag,
        RowCacheAffineBits::Q5 | RowCacheAffineBits::Q6 | RowCacheAffineBits::Q8 => {
            (u32::from(format.bits.bits()) << 8) | scale_tag
        }
    }
}

fn decode_affine_g64_format(raw: u32) -> Option<RowCacheAffineG64Format> {
    let scale_dtype = decode_scale_dtype(raw & 0xFF)?;
    let bits = match raw >> 8 {
        0 => RowCacheAffineBits::Q4,
        5 => RowCacheAffineBits::Q5,
        6 => RowCacheAffineBits::Q6,
        8 => RowCacheAffineBits::Q8,
        _ => return None,
    };
    Some(RowCacheAffineG64Format::new(bits, scale_dtype))
}

/// Validated on-disk single-`pread` packed PLE row cache (`ple-rows.bin`).
///
/// Binary layout:
/// - Bytes `0..128`: fixed little-endian header (`magic`, `version`, `layer_idx`,
///   `format_tag`, `row_width`, `packed_row_bytes`, `meta_row_bytes`,
///   `row_stride`, `weights_key_len`, `row_count`, `payload_bytes`, `reserved`,
///   `weights_key[64]`). For `Q4G64`, `format_tag` stays `0` (`Bf16`) or `1`
///   (`F16`) for full v1 cache compatibility; for `Q5/Q6/Q8`, `format_tag` is
///   `(bits << 8) | scale_tag`.
/// - Bytes `128..`: `row_count` contiguous rows of `row_stride = packed_row_bytes
///   + meta_row_bytes` bytes (`[packed_weights | interleaved_(scale, bias)]`),
///   collapsing 3 separate `F_NOCACHE` `pread` syscalls per cold miss into 1.
#[derive(Debug)]
pub struct PlePackedRowFile {
    file: File,
    path: PathBuf,
    layer_idx: usize,
    format: RowCacheAffineG64Format,
    row_count: usize,
    row_width: usize,
    packed_row_bytes: usize,
    meta_row_bytes: usize,
    row_stride: usize,
    pread_count: AtomicU64,
}

impl PlePackedRowFile {
    /// Open and strictly validate an existing packed `ple-rows.bin` file for a
    /// `Q4G64` table (`RowCacheAffineBits::Q4`).
    pub fn open_validated(
        path: &Path,
        expected_weights_key: &str,
        expected_layer_idx: usize,
        expected_scale_dtype: RowCacheScaleDtype,
        expected_row_count: usize,
        expected_row_width: usize,
    ) -> Result<Self, PleError> {
        Self::open_validated_affine(
            path,
            expected_weights_key,
            expected_layer_idx,
            RowCacheAffineG64Format::q4(expected_scale_dtype),
            expected_row_count,
            expected_row_width,
        )
    }

    /// Open and strictly validate an existing packed `ple-rows.bin` file for
    /// any uniform affine `G64` format (`Q4/Q5/Q6/Q8`, `Bf16/F16` scales).
    pub fn open_validated_affine(
        path: &Path,
        expected_weights_key: &str,
        expected_layer_idx: usize,
        expected_format: RowCacheAffineG64Format,
        expected_row_count: usize,
        expected_row_width: usize,
    ) -> Result<Self, PleError> {
        let norm_key = normalize_weights_key(expected_weights_key).ok_or_else(|| {
            PleError::InvalidState("empty weights_key for packed PLE rows".to_owned())
        })?;
        if expected_row_width == 0 || !expected_row_width.is_multiple_of(64) {
            return Err(PleError::InvalidShape {
                context: "PlePackedRowFile::open_validated_affine",
                detail: format!(
                    "row_width ({expected_row_width}) must be a positive multiple of 64"
                ),
            });
        }
        let file = match crate::mmap::open_nocache_readonly(path) {
            Ok(f) => f,
            Err(_) => File::open(path).map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to open packed PLE row file {}: {err}",
                    path.display()
                ))
            })?,
        };
        let file_len = file
            .metadata()
            .map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to stat packed PLE row file {}: {err}",
                    path.display()
                ))
            })?
            .len();
        if file_len < PLE_PACKED_ROWS_HEADER_BYTES as u64 {
            return Err(PleError::InvalidState(format!(
                "packed PLE row file {} too short ({file_len} bytes)",
                path.display()
            )));
        }

        let mut hdr = [0u8; PLE_PACKED_ROWS_HEADER_BYTES];
        read_exact_at(&file, 0, &mut hdr).map_err(|err| {
            PleError::InvalidState(format!(
                "failed to read packed PLE header {}: {err}",
                path.display()
            ))
        })?;

        if hdr[0..8] != PLE_PACKED_ROWS_MAGIC {
            return Err(PleError::InvalidState(
                "invalid packed PLE row file magic".to_owned(),
            ));
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != PLE_PACKED_ROWS_VERSION {
            return Err(PleError::InvalidState(format!(
                "unsupported packed PLE row file version {version}"
            )));
        }
        let layer_idx = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        if layer_idx != expected_layer_idx {
            return Err(PleError::InvalidState(format!(
                "packed PLE layer_idx mismatch: expected {expected_layer_idx}, got {layer_idx}"
            )));
        }
        let raw_format = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let format = decode_affine_g64_format(raw_format).ok_or_else(|| {
            PleError::InvalidState(format!("invalid packed PLE format tag {raw_format:#x}"))
        })?;
        if format != expected_format {
            return Err(PleError::InvalidState(format!(
                "packed PLE format mismatch: expected {expected_format:?}, got {format:?}"
            )));
        }
        let row_width = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
        let packed_row_bytes = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as usize;
        let meta_row_bytes = u32::from_le_bytes(hdr[28..32].try_into().unwrap()) as usize;
        let row_stride = u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize;
        let expected_packed = expected_format.packed_bytes_per_row(expected_row_width);
        let expected_meta = expected_format.meta_bytes_per_row(expected_row_width);
        let expected_stride = expected_packed + expected_meta;
        if row_width != expected_row_width
            || packed_row_bytes != expected_packed
            || meta_row_bytes != expected_meta
            || row_stride != expected_stride
        {
            return Err(PleError::InvalidState(format!(
                "packed PLE geometry mismatch: expected width={expected_row_width} stride={expected_stride}, got width={row_width} stride={row_stride}"
            )));
        }
        let key_len = u32::from_le_bytes(hdr[36..40].try_into().unwrap()) as usize;
        if key_len > PLE_PACKED_ROWS_MAX_KEY_BYTES {
            return Err(PleError::InvalidState(format!(
                "packed PLE weights_key_len {key_len} exceeds {PLE_PACKED_ROWS_MAX_KEY_BYTES}"
            )));
        }
        let key_bytes = &hdr[64..64 + key_len];
        let key_pad = &hdr[64 + key_len..128];
        if key_bytes != norm_key.as_bytes() || key_pad.iter().any(|&b| b != 0) {
            return Err(PleError::InvalidState(
                "packed PLE weights_key mismatch".to_owned(),
            ));
        }

        let row_count_u64 = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
        let row_count = usize::try_from(row_count_u64).map_err(|_| {
            PleError::InvalidState("packed PLE row_count overflows usize".to_owned())
        })?;
        if row_count != expected_row_count {
            return Err(PleError::InvalidState(format!(
                "packed PLE row_count mismatch: expected {expected_row_count}, got {row_count}"
            )));
        }
        let payload_bytes = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
        let reserved = u64::from_le_bytes(hdr[56..64].try_into().unwrap());
        if reserved != 0 {
            return Err(PleError::InvalidState(format!(
                "packed PLE header reserved field must be 0, got {reserved}"
            )));
        }
        let expected_payload = (row_count as u64)
            .checked_mul(row_stride as u64)
            .ok_or_else(|| {
                PleError::InvalidState("packed PLE payload byte size overflow".to_owned())
            })?;
        let expected_file_len = (PLE_PACKED_ROWS_HEADER_BYTES as u64)
            .checked_add(expected_payload)
            .ok_or_else(|| {
                PleError::InvalidState("packed PLE total file size overflow".to_owned())
            })?;
        if payload_bytes != expected_payload || file_len != expected_file_len {
            return Err(PleError::InvalidState(format!(
                "packed PLE byte length mismatch: expected file={expected_file_len} payload={expected_payload}, got file={file_len} payload={payload_bytes}"
            )));
        }

        Ok(Self {
            file,
            path: path.to_path_buf(),
            layer_idx,
            format,
            row_count,
            row_width,
            packed_row_bytes,
            meta_row_bytes,
            row_stride,
            pread_count: AtomicU64::new(0),
        })
    }

    /// Build `path` atomically (write unique sibling temp file + `fs::rename`)
    /// from any uniform affine `G64` (`Q4/Q5/Q6/Q8`, `Bf16/F16`) [`PleTableSource`]
    /// and return the validated `F_NOCACHE` reader handle.
    pub fn build_atomic_from_source<S: PleTableSource + Send + Sync>(
        path: &Path,
        source: &S,
        weights_key: &str,
        layer_idx: usize,
    ) -> Result<Self, PleError> {
        let norm_key = normalize_weights_key(weights_key).ok_or_else(|| {
            PleError::InvalidState("empty weights_key for packed PLE rows".to_owned())
        })?;
        let format = source.uniform_affine_g64_format().ok_or_else(|| {
            PleError::InvalidState(
                "source is not uniform affine G64 for packed PLE rows".to_owned(),
            )
        })?;
        let row_count = source.row_count().ok_or_else(|| {
            PleError::InvalidState(
                "source does not expose row_count for packed PLE rows".to_owned(),
            )
        })?;
        let row_width = source.row_width();
        let packed_row_bytes = format.packed_bytes_per_row(row_width);
        let meta_row_bytes = format.meta_bytes_per_row(row_width);
        let row_stride = packed_row_bytes + meta_row_bytes;
        let payload_bytes = (row_count as u64)
            .checked_mul(row_stride as u64)
            .ok_or_else(|| {
                PleError::InvalidState("packed PLE payload byte size overflow".to_owned())
            })?;

        let parent = path.parent().ok_or_else(|| {
            PleError::InvalidState(format!(
                "packed PLE path {} has no parent directory",
                path.display()
            ))
        })?;
        fs::create_dir_all(parent).map_err(|err| {
            PleError::InvalidState(format!(
                "failed to create packed PLE cache dir {}: {err}",
                parent.display()
            ))
        })?;

        let tmp_id = PACKED_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let base_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(PLE_PACKED_ROWS_FILENAME);
        let tmp_path = parent.join(format!(".{base_name}.tmp.{}.{tmp_id}", std::process::id()));

        let write_result = (|| -> Result<(), PleError> {
            let tmp_file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .map_err(|err| {
                    PleError::InvalidState(format!(
                        "failed to create packed PLE temp file {}: {err}",
                        tmp_path.display()
                    ))
                })?;
            let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, tmp_file);

            let mut hdr = [0u8; PLE_PACKED_ROWS_HEADER_BYTES];
            hdr[0..8].copy_from_slice(&PLE_PACKED_ROWS_MAGIC);
            hdr[8..12].copy_from_slice(&PLE_PACKED_ROWS_VERSION.to_le_bytes());
            hdr[12..16].copy_from_slice(&(layer_idx as u32).to_le_bytes());
            hdr[16..20].copy_from_slice(&encode_affine_g64_format(format).to_le_bytes());
            hdr[20..24].copy_from_slice(&(row_width as u32).to_le_bytes());
            hdr[24..28].copy_from_slice(&(packed_row_bytes as u32).to_le_bytes());
            hdr[28..32].copy_from_slice(&(meta_row_bytes as u32).to_le_bytes());
            hdr[32..36].copy_from_slice(&(row_stride as u32).to_le_bytes());
            hdr[36..40].copy_from_slice(&(norm_key.len() as u32).to_le_bytes());
            hdr[40..48].copy_from_slice(&(row_count as u64).to_le_bytes());
            hdr[48..56].copy_from_slice(&payload_bytes.to_le_bytes());
            hdr[56..64].copy_from_slice(&0u64.to_le_bytes());
            hdr[64..64 + norm_key.len()].copy_from_slice(norm_key.as_bytes());
            writer.write_all(&hdr).map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to write packed PLE header {}: {err}",
                    tmp_path.display()
                ))
            })?;

            const BATCH_ROWS: usize = 65_536;
            let mut batch_buf = vec![0u8; row_count.min(BATCH_ROWS) * row_stride];
            let mut scratch_w = Vec::new();
            let mut scratch_s = Vec::new();
            let mut scratch_b = Vec::new();
            let mut row_start = 0usize;
            while row_start < row_count {
                let batch_len = (row_count - row_start).min(BATCH_ROWS);
                let slice = &mut batch_buf[..batch_len * row_stride];
                source.read_flat_rows_interleaved_affine_g64(
                    row_start,
                    batch_len,
                    slice,
                    &mut scratch_w,
                    &mut scratch_s,
                    &mut scratch_b,
                )?;
                writer.write_all(slice).map_err(|err| {
                    PleError::InvalidState(format!(
                        "failed to write packed PLE rows {}: {err}",
                        tmp_path.display()
                    ))
                })?;
                row_start += batch_len;
            }

            writer.flush().map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to flush packed PLE temp file {}: {err}",
                    tmp_path.display()
                ))
            })?;
            let inner_file = writer.into_inner().map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to finalize packed PLE temp file {}: {}",
                    tmp_path.display(),
                    err.error()
                ))
            })?;
            inner_file.sync_data().map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to sync packed PLE temp file {}: {err}",
                    tmp_path.display()
                ))
            })?;
            drop(inner_file);

            fs::rename(&tmp_path, path).map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to rename packed PLE file {} -> {}: {err}",
                    tmp_path.display(),
                    path.display()
                ))
            })?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        Self::open_validated_affine(path, weights_key, layer_idx, format, row_count, row_width)
    }

    /// Read one contiguous `(packed, interleaved_meta)` row in a single `pread` syscall.
    pub fn read_row_raw_affine_g64(
        &self,
        global_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        if global_row >= self.row_count {
            return Err(PleError::InvalidShape {
                context: "PlePackedRowFile::read_row_raw_affine_g64",
                detail: format!(
                    "global_row {global_row} out of bounds (row_count = {})",
                    self.row_count
                ),
            });
        }
        if dst_packed.len() != self.packed_row_bytes || dst_meta.len() != self.meta_row_bytes {
            return Err(PleError::InvalidShape {
                context: "PlePackedRowFile::read_row_raw_affine_g64",
                detail: format!(
                    "expected packed={}B meta={}B, got packed={}B meta={}B",
                    self.packed_row_bytes,
                    self.meta_row_bytes,
                    dst_packed.len(),
                    dst_meta.len()
                ),
            });
        }
        let offset = (PLE_PACKED_ROWS_HEADER_BYTES as u64)
            .checked_add((global_row as u64).saturating_mul(self.row_stride as u64))
            .ok_or_else(|| PleError::InvalidShape {
                context: "PlePackedRowFile::read_row_raw_affine_g64",
                detail: "packed row file offset overflow".to_owned(),
            })?;
        let mut stack_buf = [0u8; 256];
        let mut heap_buf;
        let row_buf: &mut [u8] = if self.row_stride <= stack_buf.len() {
            &mut stack_buf[..self.row_stride]
        } else {
            heap_buf = vec![0u8; self.row_stride];
            &mut heap_buf
        };
        read_exact_at(&self.file, offset, row_buf).map_err(|err| {
            PleError::InvalidState(format!(
                "packed PLE single-pread failed at row {global_row} ({}): {err}",
                self.path.display()
            ))
        })?;
        self.pread_count.fetch_add(1, Ordering::Relaxed);
        dst_packed.copy_from_slice(&row_buf[..self.packed_row_bytes]);
        dst_meta.copy_from_slice(&row_buf[self.packed_row_bytes..self.row_stride]);
        Ok(())
    }

    /// Compatibility wrapper reading one contiguous raw `Q4G64` row in a single `pread`.
    pub fn read_row_raw_q4g64(
        &self,
        global_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        self.read_row_raw_affine_g64(global_row, dst_packed, dst_meta)
    }

    /// Affine `G64` format encoded in this packed row file.
    pub const fn format(&self) -> RowCacheAffineG64Format {
        self.format
    }

    /// Path of the backing packed row file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total single-`pread` row reads issued against this file.
    pub fn pread_count(&self) -> u64 {
        self.pread_count.load(Ordering::Relaxed)
    }

    /// Row stride in bytes (`packed_row_bytes + meta_row_bytes`).
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Number of packed rows stored in this file.
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Layer index encoded in the header.
    pub const fn layer_idx(&self) -> usize {
        self.layer_idx
    }
}

/// [`PleTableSource`] adapter that serves uniform affine `G64` (`Q4/Q5/Q6/Q8`,
/// `BF16`/`F16` scales) PLE rows via a single contiguous `F_NOCACHE` `pread`
/// from `ple-rows.bin` when available, falling back seamlessly to the underlying
/// 3-read source if the cache directory is read-only, unavailable, or the table
/// is not uniform affine `G64`.
#[derive(Debug)]
pub struct PackedPleTable<S: PleTableSource> {
    inner: S,
    packed: Option<PlePackedRowFile>,
}

impl<S: PleTableSource> PackedPleTable<S> {
    /// Wrap `inner` without a packed single-`pread` cache file (legacy 3-read path).
    pub const fn uncached(inner: S) -> Self {
        Self {
            inner,
            packed: None,
        }
    }

    /// Whether cold row reads are served by the single-`pread` packed file.
    pub const fn is_packed_active(&self) -> bool {
        self.packed.is_some()
    }

    /// Backing `ple-rows.bin` path when packed single-`pread` is active.
    pub fn packed_path(&self) -> Option<&Path> {
        self.packed.as_ref().map(PlePackedRowFile::path)
    }

    /// Total single-`pread` reads served by the packed file (`0` when uncached).
    pub fn packed_pread_count(&self) -> u64 {
        self.packed
            .as_ref()
            .map_or(0, PlePackedRowFile::pread_count)
    }

    /// Borrow the underlying PLE table source.
    pub const fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S: PleTableSource + Send + Sync> PackedPleTable<S> {
    /// Open and validate `path`, atomically rebuilding it from `inner` if missing,
    /// corrupted, or mismatched. Falls back cleanly to `inner` if the cache
    /// directory is read-only or unavailable, or if `inner` is not uniform affine `G64`.
    pub fn open_or_build(inner: S, path: &Path, weights_key: &str, layer_idx: usize) -> Self {
        let Some(format) = inner.uniform_affine_g64_format() else {
            return Self::uncached(inner);
        };
        let Some(row_count) = inner.row_count() else {
            return Self::uncached(inner);
        };
        let row_width = inner.row_width();
        if let Ok(validated) = PlePackedRowFile::open_validated_affine(
            path,
            weights_key,
            layer_idx,
            format,
            row_count,
            row_width,
        ) {
            return Self {
                inner,
                packed: Some(validated),
            };
        }
        match PlePackedRowFile::build_atomic_from_source(path, &inner, weights_key, layer_idx) {
            Ok(built) => Self {
                inner,
                packed: Some(built),
            },
            Err(_) => {
                // SLOW PATH (read-only or unavailable weights-cache dir): fall back
                // cleanly to the existing 3-read mmap/pread path on `inner`.
                Self::uncached(inner)
            }
        }
    }

    /// Like [`Self::open_or_build`], resolving the cache path under
    /// `$GENIE_CACHE_DIR/weights-cache/<weights_key>/ple-rows.bin` (default
    /// `~/.cache/genie/weights-cache/<weights_key>/ple-rows.bin`).
    pub fn open_or_build_default(
        inner: S,
        weights_key: &str,
        ple_layer_index: usize,
        layer_idx: usize,
    ) -> Self {
        let Some(root) = resolve_ple_weights_cache_root() else {
            return Self::uncached(inner);
        };
        let Some(path) = ple_packed_rows_path(&root, weights_key, ple_layer_index, layer_idx)
        else {
            return Self::uncached(inner);
        };
        Self::open_or_build(inner, &path, weights_key, layer_idx)
    }
}

impl<S: PleTableSource> PleTableSource for PackedPleTable<S> {
    fn row_width(&self) -> usize {
        self.inner.row_width()
    }

    fn row_count(&self) -> Option<usize> {
        self.inner.row_count()
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        if let Some(packed) = &self.packed {
            if dst.len() != packed.row_width {
                return Err(PleError::InvalidShape {
                    context: "PackedPleTable::read_lookup_f32",
                    detail: format!("expected width {}, got {}", packed.row_width, dst.len()),
                });
            }
            let mut p_stack = [0u8; 256];
            let mut m_stack = [0u8; 64];
            let (mut p_heap, mut m_heap);
            let p_dst: &mut [u8] = if packed.packed_row_bytes <= p_stack.len() {
                &mut p_stack[..packed.packed_row_bytes]
            } else {
                p_heap = vec![0u8; packed.packed_row_bytes];
                &mut p_heap
            };
            let m_dst: &mut [u8] = if packed.meta_row_bytes <= m_stack.len() {
                &mut m_stack[..packed.meta_row_bytes]
            } else {
                m_heap = vec![0u8; packed.meta_row_bytes];
                &mut m_heap
            };
            packed.read_row_raw_affine_g64(lookup.global_row, p_dst, m_dst)?;
            dequant_raw_affine_g64_to_f32(p_dst, m_dst, packed.format, dst);
            return Ok(());
        }
        self.inner.read_lookup_f32(lookup, dst)
    }

    fn uniform_affine_g64_format(&self) -> Option<RowCacheAffineG64Format> {
        self.inner.uniform_affine_g64_format()
    }

    fn uniform_q4g64_scale_dtype(&self) -> Option<RowCacheScaleDtype> {
        self.inner.uniform_q4g64_scale_dtype()
    }

    fn read_lookup_raw_affine_g64(
        &self,
        lookup: PleHeadLookup,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        if let Some(packed) = &self.packed {
            return packed.read_row_raw_affine_g64(lookup.global_row, dst_packed, dst_meta);
        }
        self.inner
            .read_lookup_raw_affine_g64(lookup, dst_packed, dst_meta)
    }

    fn read_flat_row_raw_affine_g64(
        &self,
        flat_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        if let Some(packed) = &self.packed {
            return packed.read_row_raw_affine_g64(flat_row, dst_packed, dst_meta);
        }
        self.inner
            .read_flat_row_raw_affine_g64(flat_row, dst_packed, dst_meta)
    }

    fn supports_split_raw_affine_g64_parts(&self) -> bool {
        if self.packed.is_some() {
            // Single-pread packed layout reads (weight, scales, biases) in one
            // contiguous syscall; disable legacy 3-part split dispatch.
            false
        } else {
            self.inner.supports_split_raw_affine_g64_parts()
        }
    }

    fn read_lookup_raw_affine_g64_part(
        &self,
        lookup: PleHeadLookup,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), PleError> {
        self.inner
            .read_lookup_raw_affine_g64_part(lookup, part, dst)
    }

    fn read_lookup_raw_q4g64(
        &self,
        lookup: PleHeadLookup,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        if let Some(packed) = &self.packed {
            return packed.read_row_raw_q4g64(lookup.global_row, dst_packed, dst_meta);
        }
        self.inner
            .read_lookup_raw_q4g64(lookup, dst_packed, dst_meta)
    }

    fn read_flat_row_raw_q4g64(
        &self,
        flat_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        if let Some(packed) = &self.packed {
            return packed.read_row_raw_q4g64(flat_row, dst_packed, dst_meta);
        }
        self.inner
            .read_flat_row_raw_q4g64(flat_row, dst_packed, dst_meta)
    }

    fn supports_split_raw_q4g64_parts(&self) -> bool {
        if self.packed.is_some() {
            false
        } else {
            self.inner.supports_split_raw_q4g64_parts()
        }
    }

    fn read_lookup_raw_q4g64_part(
        &self,
        lookup: PleHeadLookup,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), PleError> {
        self.inner.read_lookup_raw_q4g64_part(lookup, part, dst)
    }
}

/// Simple in-memory FP32 PLE embedding table for deterministic CPU reference and
/// synthetic unit tests.
#[derive(Debug, Clone)]
pub struct InMemoryPleTable {
    pub row_count: usize,
    pub row_width: usize,
    pub rows: Vec<f32>,
}

impl InMemoryPleTable {
    pub fn new(row_count: usize, row_width: usize, rows: Vec<f32>) -> Result<Self, PleError> {
        if rows.len() != row_count * row_width {
            return Err(PleError::InvalidShape {
                context: "InMemoryPleTable::new",
                detail: format!(
                    "expected {} elements for [{row_count}, {row_width}], got {}",
                    row_count * row_width,
                    rows.len()
                ),
            });
        }
        Ok(Self {
            row_count,
            row_width,
            rows,
        })
    }
}

impl PleTableSource for InMemoryPleTable {
    fn row_width(&self) -> usize {
        self.row_width
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        if dst.len() != self.row_width {
            return Err(PleError::InvalidShape {
                context: "InMemoryPleTable::read_lookup_f32",
                detail: format!("expected width {}, got {}", self.row_width, dst.len()),
            });
        }
        if lookup.global_row >= self.row_count {
            return Err(PleError::InvalidShape {
                context: "InMemoryPleTable::read_lookup_f32",
                detail: format!(
                    "global_row {} out of bounds (row_count = {})",
                    lookup.global_row, self.row_count
                ),
            });
        }
        let start = lookup.global_row * self.row_width;
        dst.copy_from_slice(&self.rows[start..start + self.row_width]);
        Ok(())
    }
}

trait ErasedPleSource: Send + Sync {
    fn read_erased_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError>;
    fn read_erased_raw_affine_g64(
        &self,
        lookup: PleHeadLookup,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError>;
    fn supports_split_raw_affine_g64_parts(&self) -> bool;
    fn read_erased_raw_affine_g64_part(
        &self,
        lookup: PleHeadLookup,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), PleError>;
}

impl<S: PleTableSource + Send + Sync> ErasedPleSource for S {
    fn read_erased_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        self.read_lookup_f32(lookup, dst)
    }

    fn read_erased_raw_affine_g64(
        &self,
        lookup: PleHeadLookup,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), PleError> {
        self.read_lookup_raw_affine_g64(lookup, dst_packed, dst_meta)
    }

    fn supports_split_raw_affine_g64_parts(&self) -> bool {
        PleTableSource::supports_split_raw_affine_g64_parts(self)
    }

    fn read_erased_raw_affine_g64_part(
        &self,
        lookup: PleHeadLookup,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), PleError> {
        self.read_lookup_raw_affine_g64_part(lookup, part, dst)
    }
}

enum PlePreadStaging {
    F32 {
        width: usize,
        buf: Vec<f32>,
    },
    RawAffineG64 {
        packed_row_bytes: usize,
        meta_row_bytes: usize,
        packed: Vec<u8>,
        meta: Vec<u8>,
    },
    RawAffineG64Split {
        packed_row_bytes: usize,
        sb_row_bytes: usize,
        packed: Vec<u8>,
        scales: Vec<u8>,
        biases: Vec<u8>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlePreadMode {
    F32,
    RawAffineG64Whole,
    RawAffineG64SplitParts,
}

const PLE_ROW_ALL_PARTS_DONE: u8 = 0b111;

struct PlePreadStagingState {
    data: PlePreadStaging,
    /// Per-miss completion bitmask (`0b111` once every required part of that row
    /// has been copied into `data` without error).
    row_parts_done: Vec<u8>,
}

struct PlePreadJob {
    source: Arc<dyn ErasedPleSource>,
    width: usize,
    packed_row_bytes: usize,
    meta_row_bytes: usize,
    mode: PlePreadMode,
    work_count: usize,
    misses: Vec<PleHeadLookup>,
    /// Flat pre-allocated staging storage (zero per-miss `Mutex<Vec<...>>` allocations).
    staging: Mutex<PlePreadStagingState>,
    first_err: Mutex<Option<PleError>>,
    canceled: AtomicBool,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

impl PlePreadJob {
    fn new_f32(
        source: Arc<dyn ErasedPleSource>,
        width: usize,
        misses: Vec<PleHeadLookup>,
    ) -> Arc<Self> {
        let count = misses.len();
        Arc::new(Self {
            source,
            width,
            packed_row_bytes: 0,
            meta_row_bytes: 0,
            mode: PlePreadMode::F32,
            work_count: count,
            misses,
            staging: Mutex::new(PlePreadStagingState {
                data: PlePreadStaging::F32 {
                    width,
                    buf: vec![0.0f32; count * width],
                },
                row_parts_done: vec![0u8; count],
            }),
            first_err: Mutex::new(None),
            canceled: AtomicBool::new(false),
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(count),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        })
    }

    fn new_raw_affine_g64(
        source: Arc<dyn ErasedPleSource>,
        width: usize,
        format: RowCacheAffineG64Format,
        misses: Vec<PleHeadLookup>,
    ) -> Arc<Self> {
        let count = misses.len();
        let packed_row_bytes = format.packed_bytes_per_row(width);
        let meta_row_bytes = format.meta_bytes_per_row(width);
        if source.supports_split_raw_affine_g64_parts() && count > 0 {
            let sb_row_bytes = meta_row_bytes / 2;
            let work_count = count * 3;
            Arc::new(Self {
                source,
                width,
                packed_row_bytes,
                meta_row_bytes,
                mode: PlePreadMode::RawAffineG64SplitParts,
                work_count,
                misses,
                staging: Mutex::new(PlePreadStagingState {
                    data: PlePreadStaging::RawAffineG64Split {
                        packed_row_bytes,
                        sb_row_bytes,
                        packed: vec![0u8; count * packed_row_bytes],
                        scales: vec![0u8; count * sb_row_bytes],
                        biases: vec![0u8; count * sb_row_bytes],
                    },
                    row_parts_done: vec![0u8; count],
                }),
                first_err: Mutex::new(None),
                canceled: AtomicBool::new(false),
                next_idx: AtomicUsize::new(0),
                remaining: AtomicUsize::new(work_count),
                done_lock: Mutex::new(()),
                done_cv: Condvar::new(),
            })
        } else {
            Arc::new(Self {
                source,
                width,
                packed_row_bytes,
                meta_row_bytes,
                mode: PlePreadMode::RawAffineG64Whole,
                work_count: count,
                misses,
                staging: Mutex::new(PlePreadStagingState {
                    data: PlePreadStaging::RawAffineG64 {
                        packed_row_bytes,
                        meta_row_bytes,
                        packed: vec![0u8; count * packed_row_bytes],
                        meta: vec![0u8; count * meta_row_bytes],
                    },
                    row_parts_done: vec![0u8; count],
                }),
                first_err: Mutex::new(None),
                canceled: AtomicBool::new(false),
                next_idx: AtomicUsize::new(0),
                remaining: AtomicUsize::new(count),
                done_lock: Mutex::new(()),
                done_cv: Condvar::new(),
            })
        }
    }

    fn cancel(&self) {
        self.canceled.store(true, Ordering::Release);
        let _done = self
            .done_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.done_cv.notify_all();
    }

    fn is_canceled(&self) -> bool {
        self.canceled.load(Ordering::Acquire)
    }

    fn execute_index(&self, work_id: usize) {
        let res = match self.mode {
            PlePreadMode::RawAffineG64SplitParts => {
                let idx = work_id / 3;
                let part = (work_id % 3) as u8;
                let part_len = if part == 0 {
                    self.packed_row_bytes
                } else {
                    self.meta_row_bytes / 2
                };
                let mut stack_buf = [0u8; 256];
                let mut heap_buf;
                let dst: &mut [u8] = if part_len <= stack_buf.len() {
                    &mut stack_buf[..part_len]
                } else {
                    heap_buf = vec![0u8; part_len];
                    &mut heap_buf
                };
                self.source
                    .read_erased_raw_affine_g64_part(self.misses[idx], part, dst)
                    .map(|()| {
                        let mut st = self
                            .staging
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        if let PlePreadStaging::RawAffineG64Split {
                            packed_row_bytes,
                            sb_row_bytes,
                            packed,
                            scales,
                            biases,
                        } = &mut st.data
                        {
                            match part {
                                0 => packed[idx * *packed_row_bytes..(idx + 1) * *packed_row_bytes]
                                    .copy_from_slice(dst),
                                1 => scales[idx * *sb_row_bytes..(idx + 1) * *sb_row_bytes]
                                    .copy_from_slice(dst),
                                _ => biases[idx * *sb_row_bytes..(idx + 1) * *sb_row_bytes]
                                    .copy_from_slice(dst),
                            }
                            st.row_parts_done[idx] |= 1u8 << part;
                        }
                    })
            }
            PlePreadMode::RawAffineG64Whole => {
                let idx = work_id;
                let packed_len = self.packed_row_bytes;
                let meta_len = self.meta_row_bytes;
                let mut p_stack = [0u8; 256];
                let mut m_stack = [0u8; 64];
                let (mut p_heap, mut m_heap);
                let p_dst: &mut [u8] = if packed_len <= p_stack.len() {
                    &mut p_stack[..packed_len]
                } else {
                    p_heap = vec![0u8; packed_len];
                    &mut p_heap
                };
                let m_dst: &mut [u8] = if meta_len <= m_stack.len() {
                    &mut m_stack[..meta_len]
                } else {
                    m_heap = vec![0u8; meta_len];
                    &mut m_heap
                };
                self.source
                    .read_erased_raw_affine_g64(self.misses[idx], p_dst, m_dst)
                    .map(|()| {
                        let mut st = self
                            .staging
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        if let PlePreadStaging::RawAffineG64 {
                            packed_row_bytes,
                            meta_row_bytes,
                            packed,
                            meta,
                        } = &mut st.data
                        {
                            packed[idx * *packed_row_bytes..(idx + 1) * *packed_row_bytes]
                                .copy_from_slice(p_dst);
                            meta[idx * *meta_row_bytes..(idx + 1) * *meta_row_bytes]
                                .copy_from_slice(m_dst);
                            st.row_parts_done[idx] = PLE_ROW_ALL_PARTS_DONE;
                        }
                    })
            }
            PlePreadMode::F32 => {
                let idx = work_id;
                let mut f_stack = [0.0f32; 256];
                let mut f_heap;
                let dst: &mut [f32] = if self.width <= f_stack.len() {
                    &mut f_stack[..self.width]
                } else {
                    f_heap = vec![0.0f32; self.width];
                    &mut f_heap
                };
                self.source
                    .read_erased_f32(self.misses[idx], dst)
                    .map(|()| {
                        let mut st = self
                            .staging
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        if let PlePreadStaging::F32 { width, buf } = &mut st.data {
                            buf[idx * *width..(idx + 1) * *width].copy_from_slice(dst);
                            st.row_parts_done[idx] = PLE_ROW_ALL_PARTS_DONE;
                        }
                    })
            }
        };

        if let Err(err) = res {
            let mut err_guard = self
                .first_err
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if err_guard.is_none() {
                *err_guard = Some(err);
            }
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _done = self
                .done_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.done_cv.notify_all();
        }
    }

    fn drain_available(&self) {
        let len = self.work_count;
        loop {
            if self.canceled.load(Ordering::Acquire) {
                break;
            }
            let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= len {
                break;
            }
            self.execute_index(idx);
        }
    }

    fn wait_completed(&self) {
        if self.remaining.load(Ordering::Acquire) == 0 || self.canceled.load(Ordering::Acquire) {
            return;
        }
        // Help workers drain any unclaimed miss indices before blocking.
        self.drain_available();
        if self.remaining.load(Ordering::Acquire) == 0 || self.canceled.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .done_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while self.remaining.load(Ordering::Acquire) != 0 && !self.canceled.load(Ordering::Acquire)
        {
            guard = self
                .done_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

struct PlePreadQueue {
    jobs: VecDeque<Arc<PlePreadJob>>,
    shutdown: bool,
}

struct PlePreadShared {
    queue: Mutex<PlePreadQueue>,
    work_cv: Condvar,
}

struct PlePreadPool {
    target_threads: usize,
    shared: Arc<PlePreadShared>,
    workers: Mutex<Option<Vec<JoinHandle<()>>>>,
}

impl fmt::Debug for PlePreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlePreadPool")
            .field("target_threads", &self.target_threads)
            .finish()
    }
}

impl PlePreadPool {
    fn new(target_threads: usize) -> Self {
        Self {
            target_threads: target_threads.max(1),
            shared: Arc::new(PlePreadShared {
                queue: Mutex::new(PlePreadQueue {
                    jobs: VecDeque::new(),
                    shutdown: false,
                }),
                work_cv: Condvar::new(),
            }),
            workers: Mutex::new(None),
        }
    }

    fn ensure_started(&self) -> usize {
        let mut guard = self
            .workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = guard.as_ref() {
            return existing.len();
        }
        let mut handles = Vec::with_capacity(self.target_threads);
        for idx in 0..self.target_threads {
            let shared = Arc::clone(&self.shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("qwen4-ple-pread-{idx}"))
                .spawn(move || Self::worker_loop(shared))
            {
                handles.push(handle);
            }
        }
        let count = handles.len();
        *guard = Some(handles);
        count
    }

    fn worker_loop(shared: Arc<PlePreadShared>) {
        loop {
            let claimed = {
                let mut guard = shared
                    .queue
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                loop {
                    if let Some(job) = guard.jobs.front() {
                        let len = job.work_count;
                        if !job.is_canceled() && job.next_idx.load(Ordering::Relaxed) < len {
                            break Some(Arc::clone(job));
                        }
                        guard.jobs.pop_front();
                    } else if guard.shutdown {
                        break None;
                    } else {
                        guard = shared
                            .work_cv
                            .wait(guard)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                    }
                }
            };
            let Some(job) = claimed else {
                break;
            };
            job.drain_available();
        }
    }

    fn submit_job(&self, job: Arc<PlePreadJob>) -> Arc<PlePreadJob> {
        let count = job.work_count;
        if count == 0 {
            return job;
        }
        let active_workers = self.ensure_started();
        if active_workers == 0 {
            for idx in 0..count {
                job.execute_index(idx);
            }
            return job;
        }
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.jobs.push_back(Arc::clone(&job));
        }
        // Wake only as many workers as there are distinct misses so small decode
        // miss batches (2..8 rows at 50-60 Hz) never trigger an all-core thundering herd.
        let wake = count.min(active_workers);
        if wake >= active_workers {
            self.shared.work_cv.notify_all();
        } else {
            for _ in 0..wake {
                self.shared.work_cv.notify_one();
            }
        }
        job
    }

    fn submit_f32(
        &self,
        source: Arc<dyn ErasedPleSource>,
        width: usize,
        misses: Vec<PleHeadLookup>,
    ) -> Arc<PlePreadJob> {
        self.submit_job(PlePreadJob::new_f32(source, width, misses))
    }

    fn submit_raw_affine_g64(
        &self,
        source: Arc<dyn ErasedPleSource>,
        width: usize,
        format: RowCacheAffineG64Format,
        misses: Vec<PleHeadLookup>,
    ) -> Arc<PlePreadJob> {
        self.submit_job(PlePreadJob::new_raw_affine_g64(
            source, width, format, misses,
        ))
    }
}

impl Drop for PlePreadPool {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.shutdown = true;
        }
        self.shared.work_cv.notify_all();
        let handles = self
            .workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handles) = handles {
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

#[inline]
fn pack_ple_key(head_idx: usize, local_row: usize) -> u64 {
    ((head_idx as u64) << 48) | ((local_row as u64) & 0x0000_FFFF_FFFF_FFFF)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[derive(Debug, Clone, Copy)]
enum PleTicketSlot {
    Hit(u64),
    Miss(usize),
}

/// In-flight parallel PLE row gather ticket created by [`PleRowCache::prefetch_embeddings`].
pub struct PlePrefetchTicket {
    width: usize,
    slots: Vec<PleTicketSlot>,
    miss_keys: Vec<u64>,
    job: Option<Arc<PlePreadJob>>,
}

impl PlePrefetchTicket {
    /// Returns `true` when background `pread` workers are fetching uncached rows.
    pub const fn has_pending_io(&self) -> bool {
        self.job.is_some()
    }

    /// Cancel any in-flight background `pread` work immediately.
    pub fn cancel(mut self) {
        if let Some(job) = self.job.take() {
            job.cancel();
        }
    }
}

impl Drop for PlePrefetchTicket {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            job.cancel();
        }
    }
}

fn fingerprint_chunk_readahead(token_context: &[i64], token_ids: &[u32]) -> u64 {
    let mut h = splitmix64(token_context.len() as u64 ^ ((token_ids.len() as u64) << 32));
    for &ctx in token_context {
        h = splitmix64(h ^ (ctx as u64));
    }
    for &tok in token_ids {
        h = splitmix64(h ^ u64::from(tok));
    }
    h
}

/// Cross-chunk async PLE read-ahead ticket launched while chunk `k` executes on
/// the GPU and consumed (or discarded on mismatch/cancel) when chunk `k + 1`
/// begins.
#[derive(Debug)]
pub struct PleReadaheadTicket {
    pre_token_context: Vec<i64>,
    post_token_context: Vec<i64>,
    token_ids: Vec<u32>,
    fingerprint: u64,
    eviction_generation: u64,
    hit_count: u64,
    miss_count: u64,
    ticket: PlePrefetchTicket,
}

impl PleReadaheadTicket {
    /// Returns `true` when `token_context` and `token_ids` match the exact
    /// chunk this read-ahead was launched for.
    pub fn matches(&self, token_context: &[i64], token_ids: &[u32]) -> bool {
        if self.token_ids.len() != token_ids.len()
            || self.pre_token_context.len() != token_context.len()
        {
            return false;
        }
        if self.fingerprint != fingerprint_chunk_readahead(token_context, token_ids) {
            return false;
        }
        self.pre_token_context == token_context && self.token_ids == token_ids
    }

    /// Returns `true` when background `pread` workers are fetching uncached rows.
    pub const fn has_pending_io(&self) -> bool {
        self.ticket.has_pending_io()
    }

    /// Cancel any in-flight background `pread` work immediately.
    pub fn cancel(self) {
        self.ticket.cancel();
    }
}

impl fmt::Debug for PlePrefetchTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlePrefetchTicket")
            .field("width", &self.width)
            .field("lookups", &self.slots.len())
            .field("unique_misses", &self.miss_keys.len())
            .finish()
    }
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    crate::weights::f16_to_f32(h)
}

#[inline]
fn read_u32_le(bytes: &[u8], byte_off: usize) -> u32 {
    u32::from_le_bytes([
        bytes[byte_off],
        bytes[byte_off + 1],
        bytes[byte_off + 2],
        bytes[byte_off + 3],
    ])
}

#[inline]
fn dequant_raw_affine_g64_to_f32(
    packed: &[u8],
    meta: &[u8],
    format: RowCacheAffineG64Format,
    dst: &mut [f32],
) {
    let groups = dst.len() / 64;
    for g in 0..groups {
        let s_bits = u16::from_le_bytes([meta[g * 4], meta[g * 4 + 1]]);
        let b_bits = u16::from_le_bytes([meta[g * 4 + 2], meta[g * 4 + 3]]);
        let (scale, bias) = match format.scale_dtype {
            RowCacheScaleDtype::Bf16 => (bf16_bits_to_f32(s_bits), bf16_bits_to_f32(b_bits)),
            RowCacheScaleDtype::F16 => (f16_bits_to_f32(s_bits), f16_bits_to_f32(b_bits)),
        };
        let base_col = g * 64;
        match format.bits {
            RowCacheAffineBits::Q4 => {
                let gp_off = g * 32;
                for w in 0..8 {
                    let word = read_u32_le(packed, gp_off + w * 4);
                    let col0 = base_col + w * 8;
                    for n in 0..8 {
                        let q = ((word >> (n * 4)) & 0xF) as f32;
                        dst[col0 + n] = q.mul_add(scale, bias);
                    }
                }
            }
            RowCacheAffineBits::Q5 => {
                let gp_off = g * 40;
                for c4 in 0..16 {
                    let bit0 = c4 * 20;
                    let w_idx = bit0 >> 5;
                    let sh = bit0 & 31;
                    let w0 = read_u32_le(packed, gp_off + w_idx * 4);
                    let w1 = if sh > 12 {
                        read_u32_le(packed, gp_off + (w_idx + 1) * 4)
                    } else {
                        0
                    };
                    let bits64 = (u64::from(w0) | (u64::from(w1) << 32)) >> sh;
                    let lo20 = bits64 as u32;
                    let col0 = base_col + c4 * 4;
                    dst[col0] = ((lo20 & 0x1F) as f32).mul_add(scale, bias);
                    dst[col0 + 1] = (((lo20 >> 5) & 0x1F) as f32).mul_add(scale, bias);
                    dst[col0 + 2] = (((lo20 >> 10) & 0x1F) as f32).mul_add(scale, bias);
                    dst[col0 + 3] = (((lo20 >> 15) & 0x1F) as f32).mul_add(scale, bias);
                }
            }
            RowCacheAffineBits::Q6 => {
                let gp_off = g * 48;
                for c4 in 0..16 {
                    let bit0 = c4 * 24;
                    let w_idx = bit0 >> 5;
                    let sh = bit0 & 31;
                    let w0 = read_u32_le(packed, gp_off + w_idx * 4);
                    let w1 = if sh > 8 {
                        read_u32_le(packed, gp_off + (w_idx + 1) * 4)
                    } else {
                        0
                    };
                    let bits64 = (u64::from(w0) | (u64::from(w1) << 32)) >> sh;
                    let lo24 = bits64 as u32;
                    let col0 = base_col + c4 * 4;
                    dst[col0] = ((lo24 & 0x3F) as f32).mul_add(scale, bias);
                    dst[col0 + 1] = (((lo24 >> 6) & 0x3F) as f32).mul_add(scale, bias);
                    dst[col0 + 2] = (((lo24 >> 12) & 0x3F) as f32).mul_add(scale, bias);
                    dst[col0 + 3] = (((lo24 >> 18) & 0x3F) as f32).mul_add(scale, bias);
                }
            }
            RowCacheAffineBits::Q8 => {
                let gp_off = g * 64;
                for i in 0..64 {
                    dst[base_col + i] = (packed[gp_off + i] as f32).mul_add(scale, bias);
                }
            }
        }
    }
}

#[inline]
fn dequant_raw_affine_g64_to_le_bytes(
    packed: &[u8],
    meta: &[u8],
    format: RowCacheAffineG64Format,
    row_width: usize,
    out_slice: &mut [u8],
) {
    let mut stack_f32 = [0.0f32; 256];
    let mut heap_f32;
    let buf: &mut [f32] = if row_width <= stack_f32.len() {
        &mut stack_f32[..row_width]
    } else {
        heap_f32 = vec![0.0f32; row_width];
        &mut heap_f32
    };
    dequant_raw_affine_g64_to_f32(packed, meta, format, buf);
    for (c, &v) in buf.iter().enumerate() {
        out_slice[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Main-thread holder for the 2-buffer SoA `StorageModeShared` raw affine `G64`
/// (`Q4/Q5/Q6/Q8`, `BF16/F16` scales) Metal slab backing a [`PleRowCache`].
///
/// Always grown strictly on the main thread via [`PleRowCache::ensure_headroom`]
/// before CB1 binds the buffers; starts with `0 B` upfront.
pub struct PleGpuSlab {
    row_width: usize,
    format: RowCacheAffineG64Format,
    allocated_slots: usize,
    packed: Option<Buffer>,
    meta: Option<Buffer>,
}

impl fmt::Debug for PleGpuSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleGpuSlab")
            .field("row_width", &self.row_width)
            .field("format", &self.format)
            .field("allocated_slots", &self.allocated_slots)
            .field("total_bytes", &self.total_bytes())
            .finish()
    }
}

impl PleGpuSlab {
    /// Create an empty (`0 B` upfront) 2-buffer SoA `Q4G64` GPU slab descriptor.
    pub const fn new(row_width: usize, scale_dtype: RowCacheScaleDtype) -> Self {
        Self::new_affine(row_width, RowCacheAffineG64Format::q4(scale_dtype))
    }

    /// Create an empty (`0 B` upfront) 2-buffer SoA affine `G64` (`Q4/Q5/Q6/Q8`)
    /// GPU slab descriptor.
    pub const fn new_affine(row_width: usize, format: RowCacheAffineG64Format) -> Self {
        Self {
            row_width,
            format,
            allocated_slots: 0,
            packed: None,
            meta: None,
        }
    }

    /// Number of allocated row slots (`0` until first `ensure_headroom`).
    pub const fn allocated_slots(&self) -> usize {
        self.allocated_slots
    }

    /// Affine `G64` format (`Q4/Q5/Q6/Q8`, `BF16` or `F16` scales) stored in this slab.
    pub const fn format(&self) -> RowCacheAffineG64Format {
        self.format
    }

    /// Scale/bias dtype (`BF16` or `F16`) stored in `meta`.
    pub const fn scale_dtype(&self) -> RowCacheScaleDtype {
        self.format.scale_dtype
    }

    /// Packed quantized payload buffer (`allocated_slots * format.packed_bytes_per_row(row_width)` bytes).
    pub fn packed(&self) -> Option<&Buffer> {
        self.packed.as_ref()
    }

    /// Interleaved `(scale_u16, bias_u16)` metadata buffer (`allocated_slots * (row_width / 64) * 4` bytes).
    pub fn meta(&self) -> Option<&Buffer> {
        self.meta.as_ref()
    }

    /// Total currently allocated GPU slab bytes (`0` before first growth).
    pub const fn total_bytes(&self) -> usize {
        self.allocated_slots * self.format.row_stride_bytes(self.row_width)
    }
}

fn next_geometric_slab_capacity(current: usize, needed: usize, max_cap: usize) -> usize {
    if needed <= current {
        return current;
    }
    let ceiling = max_cap.max(needed).max(1);
    let mut cap = if current == 0 {
        65_536usize.min(ceiling)
    } else {
        current.saturating_mul(4).min(ceiling)
    };
    while cap < needed {
        let grown = cap.saturating_mul(4);
        if grown <= cap || grown >= ceiling {
            cap = ceiling;
            break;
        }
        cap = grown;
    }
    cap.max(needed).min(ceiling)
}

fn prefault_byte_slice(slice: &mut [u8], start_byte: usize) {
    let len = slice.len();
    if start_byte >= len {
        return;
    }
    let mut off = start_byte;
    while off < len {
        slice[off] = 0;
        off = off.saturating_add(PREFAULT_PAGE_STRIDE_BYTES);
    }
    slice[len - 1] = 0;
}

fn prefault_f32_slice(slice: &mut [f32], start_elem: usize) {
    let len = slice.len();
    if start_elem >= len {
        return;
    }
    let stride = (PREFAULT_PAGE_STRIDE_BYTES / size_of::<f32>()).max(1);
    let mut off = start_elem;
    while off < len {
        slice[off] = 0.0;
        off = off.saturating_add(stride);
    }
    slice[len - 1] = 0.0;
}

fn prefault_u16_slice(slice: &mut [u16], start_elem: usize) {
    let len = slice.len();
    if start_elem >= len {
        return;
    }
    let stride = (PREFAULT_PAGE_STRIDE_BYTES / size_of::<u16>()).max(1);
    let mut off = start_elem;
    while off < len {
        slice[off] = 0;
        off = off.saturating_add(stride);
    }
    slice[len - 1] = 0;
}

#[derive(Debug)]
enum PleRowSlab {
    Fp32(Vec<f32>),
    Bf16(Vec<u16>),
    GpuAffineG64 {
        format: RowCacheAffineG64Format,
        packed_row_bytes: usize,
        meta_row_bytes: usize,
        allocated_slots: usize,
        packed: Option<HostBufferMutView>,
        meta: Option<HostBufferMutView>,
    },
}

impl PleRowSlab {
    fn is_gpu_affine_g64(&self) -> bool {
        matches!(self, Self::GpuAffineG64 { .. })
    }

    fn gpu_affine_g64_format(&self) -> Option<RowCacheAffineG64Format> {
        match self {
            Self::GpuAffineG64 { format, .. } => Some(*format),
            _ => None,
        }
    }

    fn prefaulted_slots(&self, row_width: usize) -> usize {
        if row_width == 0 {
            return 0;
        }
        match self {
            Self::Fp32(buf) => buf.len() / row_width,
            Self::Bf16(buf) => buf.len() / row_width,
            Self::GpuAffineG64 {
                allocated_slots, ..
            } => *allocated_slots,
        }
    }

    /// Grow and pre-fault host RAM LRU slab pages geometrically off the hot path.
    fn ensure_host_prefaulted_slots(
        &mut self,
        row_width: usize,
        needed_slots: usize,
        max_rows: usize,
    ) {
        if row_width == 0 || max_rows == 0 || needed_slots == 0 {
            return;
        }
        let target = needed_slots.min(max_rows);
        match self {
            Self::Fp32(buf) => {
                let current_slots = buf.len() / row_width;
                if target <= current_slots {
                    return;
                }
                let new_slots = next_geometric_slab_capacity(current_slots, target, max_rows);
                let old_elems = current_slots * row_width;
                let new_elems = new_slots * row_width;
                buf.resize(new_elems, 0.0);
                prefault_f32_slice(buf, old_elems);
            }
            Self::Bf16(buf) => {
                let current_slots = buf.len() / row_width;
                if target <= current_slots {
                    return;
                }
                let new_slots = next_geometric_slab_capacity(current_slots, target, max_rows);
                let old_elems = current_slots * row_width;
                let new_elems = new_slots * row_width;
                buf.resize(new_elems, 0);
                prefault_u16_slice(buf, old_elems);
            }
            Self::GpuAffineG64 { .. } => {}
        }
    }

    fn write_row_f32(&mut self, slot: usize, row_width: usize, row: &[f32]) {
        let start = slot * row_width;
        match self {
            Self::Fp32(buf) => buf[start..start + row_width].copy_from_slice(row),
            Self::Bf16(buf) => {
                for (dst, &v) in buf[start..start + row_width].iter_mut().zip(row.iter()) {
                    *dst = f32_to_bf16_bits(v);
                }
            }
            Self::GpuAffineG64 { .. } => {}
        }
    }

    fn write_raw_affine_g64_slot(
        &mut self,
        slot: usize,
        packed_row: &[u8],
        meta_row: &[u8],
    ) -> Result<(), PleError> {
        let Self::GpuAffineG64 {
            packed_row_bytes,
            meta_row_bytes,
            allocated_slots,
            packed,
            meta,
            ..
        } = self
        else {
            return Err(PleError::InvalidState(
                "write_raw_affine_g64_slot called on non-affine-G64 slab".to_owned(),
            ));
        };
        if slot >= *allocated_slots {
            return Err(PleError::InvalidState(format!(
                "PLE affine G64 slot {slot} exceeds allocated_slots {}",
                *allocated_slots
            )));
        }
        let p_view = packed.as_mut().ok_or_else(|| {
            PleError::InvalidState("PLE affine G64 slab packed view not allocated".to_owned())
        })?;
        let m_view = meta.as_mut().ok_or_else(|| {
            PleError::InvalidState("PLE affine G64 slab meta view not allocated".to_owned())
        })?;
        p_view.write_bytes_at(slot * *packed_row_bytes, packed_row)?;
        m_view.write_bytes_at(slot * *meta_row_bytes, meta_row)?;
        Ok(())
    }

    fn copy_row_to_f32(&self, slot: usize, row_width: usize, dst: &mut [f32]) {
        match self {
            Self::Fp32(buf) => {
                let start = slot * row_width;
                dst.copy_from_slice(&buf[start..start + row_width]);
            }
            Self::Bf16(buf) => {
                let start = slot * row_width;
                for (out, &b) in dst.iter_mut().zip(buf[start..start + row_width].iter()) {
                    *out = bf16_bits_to_f32(b);
                }
            }
            Self::GpuAffineG64 {
                format,
                packed_row_bytes,
                meta_row_bytes,
                packed,
                meta,
                ..
            } => {
                if let (Some(p_view), Some(m_view)) = (packed.as_ref(), meta.as_ref()) {
                    let p_off = slot * *packed_row_bytes;
                    let m_off = slot * *meta_row_bytes;
                    dequant_raw_affine_g64_to_f32(
                        &p_view.as_slice()[p_off..p_off + *packed_row_bytes],
                        &m_view.as_slice()[m_off..m_off + *meta_row_bytes],
                        *format,
                        dst,
                    );
                }
            }
        }
    }

    fn write_row_to_le_bytes(&self, slot: usize, row_width: usize, out_slice: &mut [u8]) {
        match self {
            Self::Fp32(buf) => {
                let start = slot * row_width;
                for (c, &val) in buf[start..start + row_width].iter().enumerate() {
                    out_slice[c * 4..(c + 1) * 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            Self::Bf16(buf) => {
                let start = slot * row_width;
                for (c, &b) in buf[start..start + row_width].iter().enumerate() {
                    let bits = (b as u32) << 16;
                    out_slice[c * 4..(c + 1) * 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
            Self::GpuAffineG64 {
                format,
                packed_row_bytes,
                meta_row_bytes,
                packed,
                meta,
                ..
            } => {
                if let (Some(p_view), Some(m_view)) = (packed.as_ref(), meta.as_ref()) {
                    let p_off = slot * *packed_row_bytes;
                    let m_off = slot * *meta_row_bytes;
                    dequant_raw_affine_g64_to_le_bytes(
                        &p_view.as_slice()[p_off..p_off + *packed_row_bytes],
                        &m_view.as_slice()[m_off..m_off + *meta_row_bytes],
                        *format,
                        row_width,
                        out_slice,
                    );
                }
            }
        }
    }
}

/// Bounded row cache over any [`PleTableSource`], backed either by a 2-buffer SoA
/// `StorageModeShared` raw affine `G64` (`Q4/Q5/Q6/Q8`) GPU slab (`0 B` upfront)
/// or a lazy flat `FP32`/`BF16` host slab with epoch-pinned 1-bit CLOCK replacement.
#[derive(Debug)]
pub struct PleRowCache<S: PleTableSource> {
    source: Arc<S>,
    max_rows: usize,
    row_width: usize,
    entries: HashMap<u64, u32>,
    slot_keys: Vec<u64>,
    referenced: Vec<u8>,
    slot_pin_epoch: Vec<u32>,
    round_epoch: u32,
    slab: PleRowSlab,
    evict_cursor: usize,
    eviction_generation: u64,
    hits: u64,
    misses: u64,
    pread_pool: PlePreadPool,
}

impl<S: PleTableSource> PleRowCache<S> {
    /// Wrap `source` with a bounded FP32 cache of `max_rows` rows (`0` disables caching).
    pub fn new(source: S, max_rows: usize) -> Self {
        Self::with_slab(source, max_rows, PleRowSlab::Fp32(Vec::new()))
    }

    /// Wrap `source` with a bounded compact BF16 cache of `max_rows` rows
    /// (`0` disables caching; half the RAM of FP32).
    pub fn new_bf16(source: S, max_rows: usize) -> Self {
        Self::with_slab(source, max_rows, PleRowSlab::Bf16(Vec::new()))
    }

    /// Wrap `source` with a 2-buffer SoA raw affine `G64` (`Q4/Q5/Q6/Q8`, `BF16`
    /// or `F16` scales) GPU-readable cache when `source.uniform_affine_g64_format()`
    /// is `Some(_)`, falling back cleanly to compact `BF16` host caching for float
    /// or non-`G64` tables.
    pub fn new_raw_affine_g64_or_bf16(source: S, max_rows: usize) -> Self {
        let row_width = source.row_width();
        let slab = match source.uniform_affine_g64_format() {
            Some(format) => PleRowSlab::GpuAffineG64 {
                format,
                packed_row_bytes: format.packed_bytes_per_row(row_width),
                meta_row_bytes: format.meta_bytes_per_row(row_width),
                allocated_slots: 0,
                packed: None,
                meta: None,
            },
            None => PleRowSlab::Bf16(Vec::new()),
        };
        Self::with_slab(source, max_rows, slab)
    }

    /// Wrap `source` with a 2-buffer SoA raw `Q4G64` GPU-readable cache when
    /// `source.uniform_q4g64_scale_dtype()` is `Some(_)`, falling back cleanly
    /// to compact `BF16` host caching for non-`Q4G64` tables.
    pub fn new_raw_q4g64_or_bf16(source: S, max_rows: usize) -> Self {
        let row_width = source.row_width();
        let slab = match source.uniform_q4g64_scale_dtype() {
            Some(scale_dtype) => {
                let format = RowCacheAffineG64Format::q4(scale_dtype);
                PleRowSlab::GpuAffineG64 {
                    format,
                    packed_row_bytes: format.packed_bytes_per_row(row_width),
                    meta_row_bytes: format.meta_bytes_per_row(row_width),
                    allocated_slots: 0,
                    packed: None,
                    meta: None,
                }
            }
            None => PleRowSlab::Bf16(Vec::new()),
        };
        Self::with_slab(source, max_rows, slab)
    }

    fn with_slab(source: S, max_rows: usize, slab: PleRowSlab) -> Self {
        let row_width = source.row_width();
        Self {
            source: Arc::new(source),
            max_rows,
            row_width,
            entries: HashMap::new(),
            slot_keys: Vec::new(),
            referenced: Vec::new(),
            slot_pin_epoch: Vec::new(),
            round_epoch: 0,
            slab,
            evict_cursor: 0,
            eviction_generation: 0,
            hits: 0,
            misses: 0,
            pread_pool: PlePreadPool::new(DEFAULT_PLE_PREAD_THREADS),
        }
    }

    /// Whether this cache is backed by the 2-buffer SoA raw affine `G64` GPU slab.
    pub fn is_gpu_affine_g64(&self) -> bool {
        self.slab.is_gpu_affine_g64()
    }

    /// Format of the 2-buffer SoA raw affine `G64` GPU slab when active.
    pub fn gpu_affine_g64_format(&self) -> Option<RowCacheAffineG64Format> {
        self.slab.gpu_affine_g64_format()
    }

    /// Whether this cache is backed by a `Q4G64` 2-buffer SoA GPU slab.
    pub fn is_gpu_q4g64(&self) -> bool {
        matches!(
            self.slab.gpu_affine_g64_format(),
            Some(fmt) if fmt.bits == RowCacheAffineBits::Q4
        )
    }

    /// Number of currently allocated GPU slab slots (`0` for non-GPU slabs or before first growth).
    pub fn allocated_gpu_slots(&self) -> usize {
        match &self.slab {
            PleRowSlab::GpuAffineG64 {
                allocated_slots, ..
            } => *allocated_slots,
            _ => 0,
        }
    }

    /// Number of pre-faulted slots currently backed in the active RAM/GPU LRU slab.
    pub fn prefaulted_slots(&self) -> usize {
        self.slab.prefaulted_slots(self.row_width)
    }

    /// Pre-fault bounded host RAM LRU slab pages off the hot path for `Fp32`/`Bf16`
    /// slabs so cold PLE misses avoid kernel page-fault storms during prefill.
    pub fn prefault_slab_headroom(&mut self, max_new_rows: usize) {
        if self.max_rows == 0 || max_new_rows == 0 || self.slab.is_gpu_affine_g64() {
            return;
        }
        let needed = self
            .slot_keys
            .len()
            .saturating_add(max_new_rows)
            .min(self.max_rows);
        self.slab
            .ensure_host_prefaulted_slots(self.row_width, needed, self.max_rows);
    }

    /// Borrow the underlying table source.
    pub fn source(&self) -> &S {
        self.source.as_ref()
    }

    /// Cache hit count since creation.
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Cache miss count since creation.
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Current cached row count.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache currently holds no rows.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current resident host-RAM byte footprint of cached PLE rows (`0` for GPU slabs).
    pub fn host_cache_resident_bytes(&self) -> usize {
        match &self.slab {
            PleRowSlab::Fp32(_) => self.entries.len() * self.row_width * size_of::<f32>(),
            PleRowSlab::Bf16(_) => self.entries.len() * self.row_width * size_of::<u16>(),
            PleRowSlab::GpuAffineG64 { .. } => 0,
        }
    }

    /// Configured host-RAM byte capacity of this PLE row cache (`0` for GPU slabs).
    pub fn host_cache_budget_bytes(&self) -> usize {
        match &self.slab {
            PleRowSlab::Fp32(_) => self
                .max_rows
                .saturating_mul(self.row_width)
                .saturating_mul(size_of::<f32>()),
            PleRowSlab::Bf16(_) => self
                .max_rows
                .saturating_mul(self.row_width)
                .saturating_mul(size_of::<u16>()),
            PleRowSlab::GpuAffineG64 { .. } => 0,
        }
    }

    /// Clear all cached entries while retaining backing storage.
    pub fn clear_host_cache(&mut self) {
        self.entries.clear();
        self.slot_keys.clear();
        self.referenced.clear();
        self.slot_pin_epoch.clear();
        self.evict_cursor = 0;
        self.eviction_generation = self.eviction_generation.wrapping_add(1);
    }

    fn bump_round_epoch(&mut self) -> u32 {
        self.round_epoch = self.round_epoch.wrapping_add(1);
        if self.round_epoch == 0 {
            self.slot_pin_epoch.fill(0);
            self.round_epoch = 1;
        }
        self.round_epoch
    }

    /// Geometrically grow the 2-buffer SoA `StorageModeShared` raw affine `G64`
    /// GPU slab strictly on the main thread **before** CB1 binds the buffers.
    ///
    /// Guarantees room for up to `max_new_rows` new cached insertions plus, whenever
    /// `max_rows < max_new_rows` (including `max_rows == 0`), a dedicated non-cached
    /// overflow region `[max_rows .. max_rows + max_new_rows)` so active-round
    /// epoch-pinned CLOCK eviction can never deadlock.
    pub fn ensure_headroom(
        &mut self,
        device: &Device,
        gpu_slab: &mut PleGpuSlab,
        max_new_rows: usize,
    ) -> Result<(), PleError> {
        let PleRowSlab::GpuAffineG64 {
            format,
            packed_row_bytes,
            meta_row_bytes,
            allocated_slots,
            packed,
            meta,
        } = &mut self.slab
        else {
            self.prefault_slab_headroom(max_new_rows);
            return Ok(());
        };
        if max_new_rows == 0 && *allocated_slots > 0 {
            return Ok(());
        }
        let overflow_needed = if self.max_rows < max_new_rows {
            max_new_rows
        } else {
            0
        };
        let cache_need = self
            .slot_keys
            .len()
            .saturating_add(max_new_rows)
            .min(self.max_rows);
        let max_cap = self.max_rows.saturating_add(overflow_needed).max(1);
        let needed_slots = if overflow_needed > 0 {
            self.max_rows.saturating_add(overflow_needed)
        } else {
            cache_need.max(1)
        };
        if needed_slots <= *allocated_slots && gpu_slab.packed.is_some() && gpu_slab.meta.is_some()
        {
            return Ok(());
        }

        let new_slots = next_geometric_slab_capacity(*allocated_slots, needed_slots, max_cap);
        let new_packed_bytes =
            new_slots
                .checked_mul(*packed_row_bytes)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "PleRowCache::ensure_headroom",
                    detail: "packed GPU slab byte size overflow".to_owned(),
                })?;
        let new_meta_bytes =
            new_slots
                .checked_mul(*meta_row_bytes)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "PleRowCache::ensure_headroom",
                    detail: "meta GPU slab byte size overflow".to_owned(),
                })?;
        let new_packed = device.buffer(new_packed_bytes)?;
        let new_meta = device.buffer(new_meta_bytes)?;
        let mut new_packed_view = HostBufferMutView::whole(&new_packed);
        let mut new_meta_view = HostBufferMutView::whole(&new_meta);

        let used_rows = self.slot_keys.len();
        let copy_p = used_rows * *packed_row_bytes;
        let copy_m = used_rows * *meta_row_bytes;
        if used_rows > 0 {
            if let (Some(old_p), Some(old_m)) = (packed.as_ref(), meta.as_ref()) {
                new_packed_view.write_bytes_at(0, &old_p.as_slice()[..copy_p])?;
                new_meta_view.write_bytes_at(0, &old_m.as_slice()[..copy_m])?;
            }
        }
        // Pre-fault newly grown `StorageModeShared` pages off the hot path so
        // cold PLE miss staging avoids kernel page-fault storms during prefill.
        prefault_byte_slice(new_packed_view.as_mut_slice(), copy_p);
        prefault_byte_slice(new_meta_view.as_mut_slice(), copy_m);

        gpu_slab.row_width = self.row_width;
        gpu_slab.format = *format;
        gpu_slab.allocated_slots = new_slots;
        gpu_slab.packed = Some(new_packed);
        gpu_slab.meta = Some(new_meta);

        *allocated_slots = new_slots;
        *packed = Some(new_packed_view);
        *meta = Some(new_meta_view);
        Ok(())
    }

    /// Allocate or evict a slot for `key` under epoch-pinned CLOCK.
    ///
    /// Returns `Some(slot)` if a cached slot in `0..max_rows` was assigned, or
    /// `None` if all `max_rows` slots are pinned in `epoch` (or `max_rows == 0`),
    /// signaling the caller to use a transient overflow slot.
    fn alloc_clock_slot(&mut self, key: u64, epoch: u32) -> Option<usize> {
        if self.max_rows == 0 {
            return None;
        }
        if let Some(&slot) = self.entries.get(&key) {
            let s = slot as usize;
            self.referenced[s] = 1;
            self.slot_pin_epoch[s] = epoch;
            return Some(s);
        }
        if self.slot_keys.len() < self.max_rows {
            let slot = self.slot_keys.len();
            self.slot_keys.push(key);
            self.referenced.push(1);
            self.slot_pin_epoch.push(epoch);
            self.entries.insert(key, slot as u32);
            return Some(slot);
        }
        // 1-bit CLOCK (second-chance) skipping every slot pinned by the active round.
        let mut slot = self.evict_cursor;
        let max_scan = self.max_rows.saturating_mul(2);
        for _ in 0..max_scan {
            if epoch == 0 || self.slot_pin_epoch[slot] != epoch {
                if self.referenced[slot] == 0 {
                    self.evict_cursor = if slot + 1 >= self.max_rows {
                        0
                    } else {
                        slot + 1
                    };
                    let old_key = self.slot_keys[slot];
                    self.entries.remove(&old_key);
                    self.eviction_generation = self.eviction_generation.wrapping_add(1);
                    self.slot_keys[slot] = key;
                    self.referenced[slot] = 1;
                    self.slot_pin_epoch[slot] = epoch;
                    self.entries.insert(key, slot as u32);
                    return Some(slot);
                }
                self.referenced[slot] = 0;
            }
            slot = if slot + 1 >= self.max_rows {
                0
            } else {
                slot + 1
            };
        }
        None
    }

    fn insert_cached_row_f32(&mut self, key: u64, row: &[f32]) {
        if self.max_rows == 0 || row.len() != self.row_width || self.slab.is_gpu_affine_g64() {
            return;
        }
        let existed = self.entries.contains_key(&key);
        let Some(slot) = self.alloc_clock_slot(key, 0) else {
            return;
        };
        if existed {
            return;
        }
        if slot >= self.slab.prefaulted_slots(self.row_width) {
            self.slab
                .ensure_host_prefaulted_slots(self.row_width, slot + 1, self.max_rows);
        }
        self.slab.write_row_f32(slot, self.row_width, row);
    }

    fn insert_cached_row_raw_affine_g64(
        &mut self,
        key: u64,
        packed_row: &[u8],
        meta_row: &[u8],
        epoch: u32,
        overflow_cursor: &mut usize,
    ) -> Result<usize, PleError> {
        let allocated_slots = self.allocated_gpu_slots();
        if allocated_slots == 0 {
            return Err(PleError::InvalidState(
                "PleRowCache::ensure_headroom must be called before staging raw affine G64 rows"
                    .to_owned(),
            ));
        }
        let slot = match self.alloc_clock_slot(key, epoch) {
            Some(s) if s < allocated_slots => s,
            _ => {
                let s = self.max_rows + *overflow_cursor;
                *overflow_cursor += 1;
                s
            }
        };
        self.slab
            .write_raw_affine_g64_slot(slot, packed_row, meta_row)?;
        Ok(slot)
    }

    /// Gather concatenated per-head embeddings `[tokens, ngram_heads * ple_head_dim]`
    /// for `lookups`.
    pub fn gather_embeddings(
        &mut self,
        tokens: usize,
        ngram_heads: usize,
        lookups: &[PleHeadLookup],
    ) -> Result<Vec<f32>, PleError> {
        if lookups.len() != tokens * ngram_heads {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::gather_embeddings",
                detail: format!(
                    "expected {} lookups, got {}",
                    tokens * ngram_heads,
                    lookups.len()
                ),
            });
        }
        let width = self.row_width;
        let mut out = vec![0.0f32; lookups.len() * width];
        let affine_ready = self
            .slab
            .gpu_affine_g64_format()
            .filter(|_| self.allocated_gpu_slots() > 0);
        let epoch = self.bump_round_epoch();
        let mut overflow_cursor = 0usize;
        for (idx, &lookup) in lookups.iter().enumerate() {
            let dst = &mut out[idx * width..(idx + 1) * width];
            let key = pack_ple_key(lookup.head_idx, lookup.local_row);
            if self.max_rows > 0 {
                if let Some(&slot) = self.entries.get(&key) {
                    let s = slot as usize;
                    self.referenced[s] = 1;
                    self.slot_pin_epoch[s] = epoch;
                    self.slab.copy_row_to_f32(s, width, dst);
                    self.hits += 1;
                    continue;
                }
            }
            if let Some(format) = affine_ready {
                let p_len = format.packed_bytes_per_row(width);
                let m_len = format.meta_bytes_per_row(width);
                let mut p_row = vec![0u8; p_len];
                let mut m_row = vec![0u8; m_len];
                self.source
                    .read_lookup_raw_affine_g64(lookup, &mut p_row, &mut m_row)?;
                self.misses += 1;
                dequant_raw_affine_g64_to_f32(&p_row, &m_row, format, dst);
                if self.max_rows > 0 && self.slot_keys.len() < self.allocated_gpu_slots() {
                    let _ = self.insert_cached_row_raw_affine_g64(
                        key,
                        &p_row,
                        &m_row,
                        epoch,
                        &mut overflow_cursor,
                    );
                }
            } else {
                self.source.read_lookup_f32(lookup, dst)?;
                self.misses += 1;
                if self.max_rows > 0 {
                    self.insert_cached_row_f32(key, dst);
                }
            }
        }
        Ok(out)
    }
}

impl<S: PleTableSource + Send + Sync + 'static> PleRowCache<S> {
    /// Resolve GPU-hashed `(local_row, global_row)` pairs read from `hashed_rows`
    /// (`num_lookups * 8` bytes, ordered `[tok0_head0, ..., tok0_head{H-1}, ...]`)
    /// into GPU slab `slot_ids_out` (`num_lookups * 4` bytes), fetching cold misses
    /// in parallel via the flat-staged `pread` pool and writing raw affine `G64`
    /// bytes into the pre-allocated 2-buffer SoA GPU slab.
    ///
    /// Safe to invoke inside a [`metal::nn::HostStepRunner`] closure (`#![forbid(unsafe_code)]`).
    pub fn stage_hashed_rows_into_gpu_slots(
        &mut self,
        hashed_rows: &HostBufferView,
        num_lookups: usize,
        ngram_heads: usize,
        slot_ids_out: &mut HostBufferMutView,
    ) -> Result<(), PleError> {
        if ngram_heads == 0 {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::stage_hashed_rows_into_gpu_slots",
                detail: "ngram_heads must be non-zero".to_owned(),
            });
        }
        let need_bytes = num_lookups
            .checked_mul(8)
            .ok_or_else(|| PleError::InvalidShape {
                context: "PleRowCache::stage_hashed_rows_into_gpu_slots",
                detail: "hashed_rows byte length overflow".to_owned(),
            })?;
        if hashed_rows.len() < need_bytes {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::stage_hashed_rows_into_gpu_slots",
                detail: format!(
                    "hashed_rows view holds {} bytes, need {need_bytes}",
                    hashed_rows.len()
                ),
            });
        }
        let raw = hashed_rows.as_slice();
        let mut lookups = Vec::with_capacity(num_lookups);
        for i in 0..num_lookups {
            let off = i * 8;
            let local_row =
                u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize;
            let global_row =
                u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]])
                    as usize;
            lookups.push(PleHeadLookup {
                head_idx: i % ngram_heads,
                local_row,
                global_row,
            });
        }
        self.stage_lookups_into_gpu_slots(&lookups, slot_ids_out)
    }

    /// Resolve `lookups` into GPU slab `slot_ids_out` (`lookups.len() * 4` bytes)
    /// using epoch-pinned CLOCK + deadlock-free overflow slots on raw affine `G64` slabs.
    pub fn stage_lookups_into_gpu_slots(
        &mut self,
        lookups: &[PleHeadLookup],
        slot_ids_out: &mut HostBufferMutView,
    ) -> Result<(), PleError> {
        let Some(format) = self.slab.gpu_affine_g64_format() else {
            return Err(PleError::InvalidState(
                "stage_lookups_into_gpu_slots requires a raw affine G64 PleRowCache".to_owned(),
            ));
        };
        let need_slot_bytes = lookups.len() * size_of::<u32>();
        if slot_ids_out.len() < need_slot_bytes {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::stage_lookups_into_gpu_slots",
                detail: format!(
                    "slot_ids_out holds {} bytes, need {need_slot_bytes}",
                    slot_ids_out.len()
                ),
            });
        }
        if lookups.is_empty() {
            return Ok(());
        }

        let epoch = self.bump_round_epoch();
        // Pass 1: pin all active-round cache hits BEFORE any eviction can run.
        let mut lookup_plan: Vec<Result<u32, usize>> = Vec::with_capacity(lookups.len());
        let mut miss_index_by_key: HashMap<u64, usize> = HashMap::new();
        let mut unique_misses: Vec<PleHeadLookup> = Vec::new();
        let mut miss_keys: Vec<u64> = Vec::new();

        for &lookup in lookups {
            let key = pack_ple_key(lookup.head_idx, lookup.local_row);
            if self.max_rows > 0 {
                if let Some(&slot) = self.entries.get(&key) {
                    let s = slot as usize;
                    self.referenced[s] = 1;
                    self.slot_pin_epoch[s] = epoch;
                    self.hits += 1;
                    lookup_plan.push(Ok(slot));
                    continue;
                }
            }
            self.misses += 1;
            let miss_idx = if let Some(&existing) = miss_index_by_key.get(&key) {
                existing
            } else {
                let idx = unique_misses.len();
                miss_index_by_key.insert(key, idx);
                unique_misses.push(lookup);
                miss_keys.push(key);
                idx
            };
            lookup_plan.push(Err(miss_idx));
        }

        // Pass 2: fetch unique misses in parallel into flat pre-allocated raw affine G64 staging.
        let mut miss_slots: Vec<u32> = Vec::with_capacity(unique_misses.len());
        if !unique_misses.is_empty() {
            let erased: Arc<dyn ErasedPleSource> =
                Arc::clone(&self.source) as Arc<dyn ErasedPleSource>;
            let job = self.pread_pool.submit_raw_affine_g64(
                erased,
                self.row_width,
                format,
                unique_misses,
            );
            job.wait_completed();
            if let Some(err) = job
                .first_err
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
            {
                return Err(err);
            }

            let staging = job
                .staging
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut overflow_cursor = 0usize;
            match &staging.data {
                PlePreadStaging::RawAffineG64 {
                    packed_row_bytes,
                    meta_row_bytes,
                    packed,
                    meta,
                } => {
                    for (m_idx, &key) in miss_keys.iter().enumerate() {
                        let p_slice =
                            &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                        let m_slice = &meta[m_idx * *meta_row_bytes..(m_idx + 1) * *meta_row_bytes];
                        let slot = self.insert_cached_row_raw_affine_g64(
                            key,
                            p_slice,
                            m_slice,
                            epoch,
                            &mut overflow_cursor,
                        )?;
                        miss_slots.push(slot as u32);
                    }
                }
                PlePreadStaging::RawAffineG64Split {
                    packed_row_bytes,
                    sb_row_bytes,
                    packed,
                    scales,
                    biases,
                } => {
                    let meta_row_bytes = *sb_row_bytes * 2;
                    let mut m_stack = [0u8; 64];
                    let mut m_heap;
                    let m_buf: &mut [u8] = if meta_row_bytes <= m_stack.len() {
                        &mut m_stack[..meta_row_bytes]
                    } else {
                        m_heap = vec![0u8; meta_row_bytes];
                        &mut m_heap
                    };
                    for (m_idx, &key) in miss_keys.iter().enumerate() {
                        let p_slice =
                            &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                        let s_slice = &scales[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                        let b_slice = &biases[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                        interleave_affine_g64_meta(s_slice, b_slice, m_buf);
                        let slot = self.insert_cached_row_raw_affine_g64(
                            key,
                            p_slice,
                            m_buf,
                            epoch,
                            &mut overflow_cursor,
                        )?;
                        miss_slots.push(slot as u32);
                    }
                }
                PlePreadStaging::F32 { .. } => {
                    return Err(PleError::InvalidState(
                        "unexpected non-affine-G64 pread staging".to_owned(),
                    ));
                }
            }
        }

        // Pass 3: write resolved GPU slab slot IDs into `slot_ids_out`.
        for (i, plan) in lookup_plan.iter().enumerate() {
            let slot_id = match *plan {
                Ok(s) => s,
                Err(m_idx) => miss_slots[m_idx],
            };
            slot_ids_out.write_u32_at(i, slot_id)?;
        }
        Ok(())
    }

    /// Dispatch all unique cache misses in `lookups` asynchronously onto the
    /// persistent `pread` pool so NVMe reads overlap with early GPU layer encoding
    /// and execution.
    pub fn prefetch_embeddings(
        &mut self,
        tokens: usize,
        ngram_heads: usize,
        lookups: &[PleHeadLookup],
    ) -> Result<PlePrefetchTicket, PleError> {
        let (ticket, hits, misses) =
            self.prefetch_embeddings_inner(tokens, ngram_heads, lookups)?;
        self.hits += hits;
        self.misses += misses;
        Ok(ticket)
    }

    fn prefetch_embeddings_inner(
        &mut self,
        tokens: usize,
        ngram_heads: usize,
        lookups: &[PleHeadLookup],
    ) -> Result<(PlePrefetchTicket, u64, u64), PleError> {
        if lookups.len() != tokens * ngram_heads {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::prefetch_embeddings",
                detail: format!(
                    "expected {} lookups, got {}",
                    tokens * ngram_heads,
                    lookups.len()
                ),
            });
        }
        let width = self.source.row_width();
        let mut slots = Vec::with_capacity(lookups.len());
        let mut miss_index_by_key: HashMap<u64, usize> = HashMap::new();
        let mut unique_misses: Vec<PleHeadLookup> = Vec::new();
        let mut miss_keys: Vec<u64> = Vec::new();
        let mut hit_count = 0u64;
        let mut miss_count = 0u64;

        for &lookup in lookups {
            let key = pack_ple_key(lookup.head_idx, lookup.local_row);
            if self.max_rows > 0 {
                if let Some(&slot) = self.entries.get(&key) {
                    self.referenced[slot as usize] = 1;
                    hit_count += 1;
                    slots.push(PleTicketSlot::Hit(key));
                    continue;
                }
            }
            miss_count += 1;
            let miss_idx = if let Some(&existing) = miss_index_by_key.get(&key) {
                existing
            } else {
                let idx = unique_misses.len();
                miss_index_by_key.insert(key, idx);
                unique_misses.push(lookup);
                miss_keys.push(key);
                idx
            };
            slots.push(PleTicketSlot::Miss(miss_idx));
        }

        let job = if unique_misses.is_empty() {
            None
        } else {
            let erased: Arc<dyn ErasedPleSource> =
                Arc::clone(&self.source) as Arc<dyn ErasedPleSource>;
            if let Some(format) = self.slab.gpu_affine_g64_format() {
                Some(
                    self.pread_pool
                        .submit_raw_affine_g64(erased, width, format, unique_misses),
                )
            } else {
                Some(self.pread_pool.submit_f32(erased, width, unique_misses))
            }
        };

        Ok((
            PlePrefetchTicket {
                width,
                slots,
                miss_keys,
                job,
            },
            hit_count,
            miss_count,
        ))
    }

    /// Launch cross-chunk async PLE read-ahead for `input_ids` given the
    /// pre-chunk `token_context` (non-mutating on `token_context`).
    ///
    /// Background `pread` threads begin fetching chunk `k + 1` immediately while
    /// chunk `k` executes on the GPU. Consume via [`Self::consume_chunk_readahead`]
    /// or discard cleanly via [`PleReadaheadTicket::cancel`] / `Drop`.
    pub fn prefetch_chunk_readahead(
        &mut self,
        hash_spec: &PleHashSpec,
        token_context: &[i64],
        input_ids: &[u32],
    ) -> Result<PleReadaheadTicket, PleError> {
        self.prefetch_chunk_readahead_with_vision_mask(hash_spec, token_context, input_ids, None)
    }

    /// Like [`Self::prefetch_chunk_readahead`], substituting
    /// [`PleHashSpec::effective_image_token_id`] at vision embedding positions
    /// marked `true` in `vision_positions`.
    pub fn prefetch_chunk_readahead_with_vision_mask(
        &mut self,
        hash_spec: &PleHashSpec,
        token_context: &[i64],
        input_ids: &[u32],
        vision_positions: Option<&[bool]>,
    ) -> Result<PleReadaheadTicket, PleError> {
        let effective_ids: std::borrow::Cow<'_, [u32]> = match vision_positions {
            Some(mask) => {
                std::borrow::Cow::Owned(hash_spec.substitute_vision_tokens(input_ids, mask)?)
            }
            None => std::borrow::Cow::Borrowed(input_ids),
        };
        let mut post_token_context = token_context.to_vec();
        let lookups = hash_spec.hash_tokens(&effective_ids, &mut post_token_context)?;
        let (ticket, hit_count, miss_count) =
            self.prefetch_embeddings_inner(effective_ids.len(), hash_spec.ngram_heads, &lookups)?;
        let fingerprint = fingerprint_chunk_readahead(token_context, &effective_ids);
        Ok(PleReadaheadTicket {
            pre_token_context: token_context.to_vec(),
            post_token_context,
            token_ids: effective_ids.into_owned(),
            fingerprint,
            eviction_generation: self.eviction_generation,
            hit_count,
            miss_count,
            ticket,
        })
    }

    /// Consume `readahead` if and only if `(token_context, input_ids)` match
    /// and no cache eviction invalidated any pre-resolved hit slot.
    ///
    /// On match, advances `token_context` in place, accounts for hit/miss stats,
    /// and returns `Ok(Some(ticket))`. On mismatch or invalidation, cancels the
    /// background read-ahead job, harvests any already-completed rows into this
    /// cache so completed NVMe work is never wasted, and returns `Ok(None)`.
    pub fn consume_chunk_readahead(
        &mut self,
        readahead: PleReadaheadTicket,
        token_context: &mut [i64],
        input_ids: &[u32],
    ) -> Result<Option<PlePrefetchTicket>, PleError> {
        if !readahead.matches(token_context, input_ids)
            || readahead.eviction_generation != self.eviction_generation
        {
            let _ = self.harvest_chunk_readahead(readahead);
            return Ok(None);
        }
        token_context.copy_from_slice(&readahead.post_token_context);
        self.hits += readahead.hit_count;
        self.misses += readahead.miss_count;
        Ok(Some(readahead.ticket))
    }

    /// Cancel an in-flight read-ahead ticket without blocking and commit every
    /// already-completed NVMe row into this [`PleRowCache`] so context switches
    /// never discard completed read-ahead work.
    pub fn harvest_chunk_readahead(&mut self, mut readahead: PleReadaheadTicket) -> usize {
        let Some(job) = readahead.ticket.job.take() else {
            return 0;
        };
        // Stop background workers from claiming additional unread indices.
        job.cancel();
        let miss_keys = std::mem::take(&mut readahead.ticket.miss_keys);
        if self.max_rows == 0 || miss_keys.is_empty() {
            return 0;
        }
        let staging = job
            .staging
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let done = &staging.row_parts_done;
        let mut harvested = 0usize;
        match &staging.data {
            PlePreadStaging::F32 { width, buf } => {
                for (m_idx, key) in miss_keys.into_iter().enumerate() {
                    if done.get(m_idx).copied() != Some(PLE_ROW_ALL_PARTS_DONE)
                        || self.entries.contains_key(&key)
                    {
                        continue;
                    }
                    let src = &buf[m_idx * *width..(m_idx + 1) * *width];
                    self.insert_cached_row_f32(key, src);
                    harvested += 1;
                }
            }
            PlePreadStaging::RawAffineG64 {
                packed_row_bytes,
                meta_row_bytes,
                packed,
                meta,
            } => {
                if self.allocated_gpu_slots() == 0 {
                    return 0;
                }
                let epoch = self.bump_round_epoch();
                let mut overflow_cursor = 0usize;
                for (m_idx, key) in miss_keys.into_iter().enumerate() {
                    if done.get(m_idx).copied() != Some(PLE_ROW_ALL_PARTS_DONE)
                        || self.entries.contains_key(&key)
                    {
                        continue;
                    }
                    if self.slot_keys.len() >= self.allocated_gpu_slots()
                        && self.slot_keys.len() < self.max_rows
                    {
                        break;
                    }
                    let p_slice =
                        &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                    let m_slice = &meta[m_idx * *meta_row_bytes..(m_idx + 1) * *meta_row_bytes];
                    let _ = self.insert_cached_row_raw_affine_g64(
                        key,
                        p_slice,
                        m_slice,
                        epoch,
                        &mut overflow_cursor,
                    );
                    harvested += 1;
                }
            }
            PlePreadStaging::RawAffineG64Split {
                packed_row_bytes,
                sb_row_bytes,
                packed,
                scales,
                biases,
            } => {
                if self.allocated_gpu_slots() == 0 {
                    return 0;
                }
                let meta_row_bytes = *sb_row_bytes * 2;
                let mut m_stack = [0u8; 64];
                let mut m_heap;
                let m_buf: &mut [u8] = if meta_row_bytes <= m_stack.len() {
                    &mut m_stack[..meta_row_bytes]
                } else {
                    m_heap = vec![0u8; meta_row_bytes];
                    &mut m_heap
                };
                let epoch = self.bump_round_epoch();
                let mut overflow_cursor = 0usize;
                for (m_idx, key) in miss_keys.into_iter().enumerate() {
                    if done.get(m_idx).copied() != Some(PLE_ROW_ALL_PARTS_DONE)
                        || self.entries.contains_key(&key)
                    {
                        continue;
                    }
                    if self.slot_keys.len() >= self.allocated_gpu_slots()
                        && self.slot_keys.len() < self.max_rows
                    {
                        break;
                    }
                    let p_slice =
                        &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                    let s_slice = &scales[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                    let b_slice = &biases[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                    interleave_affine_g64_meta(s_slice, b_slice, m_buf);
                    let _ = self.insert_cached_row_raw_affine_g64(
                        key,
                        p_slice,
                        m_buf,
                        epoch,
                        &mut overflow_cursor,
                    );
                    harvested += 1;
                }
            }
        }
        harvested
    }

    /// Wait for `ticket` to finish, scatter little-endian FP32 bytes directly into
    /// `dst_bytes` (`tokens * ngram_heads * width * 4` bytes), and populate the cache.
    pub fn finish_prefetch_into_le_bytes(
        &mut self,
        mut ticket: PlePrefetchTicket,
        dst_bytes: &mut [u8],
    ) -> Result<(), PleError> {
        let expected_bytes = ticket.slots.len() * ticket.width * size_of::<f32>();
        if dst_bytes.len() != expected_bytes {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::finish_prefetch_into_le_bytes",
                detail: format!(
                    "expected {expected_bytes} destination bytes, got {}",
                    dst_bytes.len()
                ),
            });
        }

        let job_opt = ticket.job.take();
        let miss_keys = std::mem::take(&mut ticket.miss_keys);
        if let Some(job) = &job_opt {
            job.wait_completed();
            if let Some(err) = job
                .first_err
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
            {
                return Err(err);
            }
        }

        let row_bytes = ticket.width * size_of::<f32>();
        if let Some(job) = job_opt {
            let staging = job
                .staging
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match &staging.data {
                PlePreadStaging::F32 { width, buf } => {
                    for (slot_idx, slot) in ticket.slots.iter().copied().enumerate() {
                        let out_slice =
                            &mut dst_bytes[slot_idx * row_bytes..(slot_idx + 1) * row_bytes];
                        match slot {
                            PleTicketSlot::Hit(key) => {
                                let &cache_slot = self.entries.get(&key).ok_or_else(|| {
                                    PleError::InvalidState(
                                        "cached PLE row disappeared before scatter".to_owned(),
                                    )
                                })?;
                                self.slab.write_row_to_le_bytes(
                                    cache_slot as usize,
                                    ticket.width,
                                    out_slice,
                                );
                            }
                            PleTicketSlot::Miss(miss_idx) => {
                                let src = &buf[miss_idx * *width..(miss_idx + 1) * *width];
                                for (c, &val) in src.iter().enumerate() {
                                    out_slice[c * 4..(c + 1) * 4]
                                        .copy_from_slice(&val.to_le_bytes());
                                }
                            }
                        }
                    }
                    if self.max_rows > 0 && !miss_keys.is_empty() {
                        let total = miss_keys.len();
                        let keep = total.min(self.max_rows);
                        let skip = total - keep;
                        for (m_idx, key) in miss_keys.into_iter().enumerate().skip(skip) {
                            let src = &buf[m_idx * *width..(m_idx + 1) * *width];
                            self.insert_cached_row_f32(key, src);
                        }
                    }
                }
                PlePreadStaging::RawAffineG64 {
                    packed_row_bytes,
                    meta_row_bytes,
                    packed,
                    meta,
                } => {
                    let format = self
                        .slab
                        .gpu_affine_g64_format()
                        .unwrap_or_else(|| RowCacheAffineG64Format::q4(RowCacheScaleDtype::Bf16));
                    for (slot_idx, slot) in ticket.slots.iter().copied().enumerate() {
                        let out_slice =
                            &mut dst_bytes[slot_idx * row_bytes..(slot_idx + 1) * row_bytes];
                        match slot {
                            PleTicketSlot::Hit(key) => {
                                let &cache_slot = self.entries.get(&key).ok_or_else(|| {
                                    PleError::InvalidState(
                                        "cached PLE row disappeared before scatter".to_owned(),
                                    )
                                })?;
                                self.slab.write_row_to_le_bytes(
                                    cache_slot as usize,
                                    ticket.width,
                                    out_slice,
                                );
                            }
                            PleTicketSlot::Miss(miss_idx) => {
                                let p_slice = &packed[miss_idx * *packed_row_bytes
                                    ..(miss_idx + 1) * *packed_row_bytes];
                                let m_slice = &meta
                                    [miss_idx * *meta_row_bytes..(miss_idx + 1) * *meta_row_bytes];
                                dequant_raw_affine_g64_to_le_bytes(
                                    p_slice,
                                    m_slice,
                                    format,
                                    ticket.width,
                                    out_slice,
                                );
                            }
                        }
                    }
                    if self.max_rows > 0 && self.allocated_gpu_slots() > 0 && !miss_keys.is_empty()
                    {
                        let epoch = self.bump_round_epoch();
                        let total = miss_keys.len();
                        let keep = total.min(self.max_rows).min(self.allocated_gpu_slots());
                        let skip = total - keep;
                        let mut overflow_cursor = 0usize;
                        for (m_idx, key) in miss_keys.into_iter().enumerate().skip(skip) {
                            if self.slot_keys.len() >= self.allocated_gpu_slots()
                                && self.slot_keys.len() < self.max_rows
                            {
                                break;
                            }
                            let p_slice =
                                &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                            let m_slice =
                                &meta[m_idx * *meta_row_bytes..(m_idx + 1) * *meta_row_bytes];
                            let _ = self.insert_cached_row_raw_affine_g64(
                                key,
                                p_slice,
                                m_slice,
                                epoch,
                                &mut overflow_cursor,
                            );
                        }
                    }
                }
                PlePreadStaging::RawAffineG64Split {
                    packed_row_bytes,
                    sb_row_bytes,
                    packed,
                    scales,
                    biases,
                } => {
                    let format = self
                        .slab
                        .gpu_affine_g64_format()
                        .unwrap_or_else(|| RowCacheAffineG64Format::q4(RowCacheScaleDtype::Bf16));
                    let meta_row_bytes = *sb_row_bytes * 2;
                    let mut m_stack = [0u8; 64];
                    let mut m_heap;
                    let m_buf: &mut [u8] = if meta_row_bytes <= m_stack.len() {
                        &mut m_stack[..meta_row_bytes]
                    } else {
                        m_heap = vec![0u8; meta_row_bytes];
                        &mut m_heap
                    };
                    for (slot_idx, slot) in ticket.slots.iter().copied().enumerate() {
                        let out_slice =
                            &mut dst_bytes[slot_idx * row_bytes..(slot_idx + 1) * row_bytes];
                        match slot {
                            PleTicketSlot::Hit(key) => {
                                let &cache_slot = self.entries.get(&key).ok_or_else(|| {
                                    PleError::InvalidState(
                                        "cached PLE row disappeared before scatter".to_owned(),
                                    )
                                })?;
                                self.slab.write_row_to_le_bytes(
                                    cache_slot as usize,
                                    ticket.width,
                                    out_slice,
                                );
                            }
                            PleTicketSlot::Miss(miss_idx) => {
                                let p_slice = &packed[miss_idx * *packed_row_bytes
                                    ..(miss_idx + 1) * *packed_row_bytes];
                                let s_slice = &scales
                                    [miss_idx * *sb_row_bytes..(miss_idx + 1) * *sb_row_bytes];
                                let b_slice = &biases
                                    [miss_idx * *sb_row_bytes..(miss_idx + 1) * *sb_row_bytes];
                                interleave_affine_g64_meta(s_slice, b_slice, m_buf);
                                dequant_raw_affine_g64_to_le_bytes(
                                    p_slice,
                                    m_buf,
                                    format,
                                    ticket.width,
                                    out_slice,
                                );
                            }
                        }
                    }
                    if self.max_rows > 0 && self.allocated_gpu_slots() > 0 && !miss_keys.is_empty()
                    {
                        let epoch = self.bump_round_epoch();
                        let total = miss_keys.len();
                        let keep = total.min(self.max_rows).min(self.allocated_gpu_slots());
                        let skip = total - keep;
                        let mut overflow_cursor = 0usize;
                        for (m_idx, key) in miss_keys.into_iter().enumerate().skip(skip) {
                            if self.slot_keys.len() >= self.allocated_gpu_slots()
                                && self.slot_keys.len() < self.max_rows
                            {
                                break;
                            }
                            let p_slice =
                                &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                            let s_slice =
                                &scales[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                            let b_slice =
                                &biases[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                            interleave_affine_g64_meta(s_slice, b_slice, m_buf);
                            let _ = self.insert_cached_row_raw_affine_g64(
                                key,
                                p_slice,
                                m_buf,
                                epoch,
                                &mut overflow_cursor,
                            );
                        }
                    }
                }
            }
        } else {
            for (slot_idx, slot) in ticket.slots.iter().copied().enumerate() {
                let out_slice = &mut dst_bytes[slot_idx * row_bytes..(slot_idx + 1) * row_bytes];
                if let PleTicketSlot::Hit(key) = slot {
                    let &cache_slot = self.entries.get(&key).ok_or_else(|| {
                        PleError::InvalidState(
                            "cached PLE row disappeared before scatter".to_owned(),
                        )
                    })?;
                    self.slab
                        .write_row_to_le_bytes(cache_slot as usize, ticket.width, out_slice);
                }
            }
        }
        Ok(())
    }

    /// Wait for `ticket` to finish and insert all fetched rows into the cache
    /// without scattering into a destination byte buffer (used to overlap anchor
    /// PLE lookups with speculative drafting).
    pub fn finish_prefetch_warmup(
        &mut self,
        mut ticket: PlePrefetchTicket,
    ) -> Result<(), PleError> {
        let Some(job) = ticket.job.take() else {
            return Ok(());
        };
        let miss_keys = std::mem::take(&mut ticket.miss_keys);
        job.wait_completed();
        if let Some(err) = job
            .first_err
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            return Err(err);
        }
        if self.max_rows == 0 || miss_keys.is_empty() {
            return Ok(());
        }
        let staging = job
            .staging
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match &staging.data {
            PlePreadStaging::F32 { width, buf } => {
                let total = miss_keys.len();
                let keep = total.min(self.max_rows);
                let skip = total - keep;
                for (m_idx, key) in miss_keys.into_iter().enumerate().skip(skip) {
                    let src = &buf[m_idx * *width..(m_idx + 1) * *width];
                    self.insert_cached_row_f32(key, src);
                }
            }
            PlePreadStaging::RawAffineG64 {
                packed_row_bytes,
                meta_row_bytes,
                packed,
                meta,
            } => {
                if self.allocated_gpu_slots() == 0 {
                    return Ok(());
                }
                let epoch = self.bump_round_epoch();
                let total = miss_keys.len();
                let keep = total.min(self.max_rows).min(self.allocated_gpu_slots());
                let skip = total - keep;
                let mut overflow_cursor = 0usize;
                for (m_idx, key) in miss_keys.into_iter().enumerate().skip(skip) {
                    if self.slot_keys.len() >= self.allocated_gpu_slots()
                        && self.slot_keys.len() < self.max_rows
                    {
                        break;
                    }
                    let p_slice =
                        &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                    let m_slice = &meta[m_idx * *meta_row_bytes..(m_idx + 1) * *meta_row_bytes];
                    let _ = self.insert_cached_row_raw_affine_g64(
                        key,
                        p_slice,
                        m_slice,
                        epoch,
                        &mut overflow_cursor,
                    );
                }
            }
            PlePreadStaging::RawAffineG64Split {
                packed_row_bytes,
                sb_row_bytes,
                packed,
                scales,
                biases,
            } => {
                if self.allocated_gpu_slots() == 0 {
                    return Ok(());
                }
                let meta_row_bytes = *sb_row_bytes * 2;
                let mut m_stack = [0u8; 64];
                let mut m_heap;
                let m_buf: &mut [u8] = if meta_row_bytes <= m_stack.len() {
                    &mut m_stack[..meta_row_bytes]
                } else {
                    m_heap = vec![0u8; meta_row_bytes];
                    &mut m_heap
                };
                let epoch = self.bump_round_epoch();
                let total = miss_keys.len();
                let keep = total.min(self.max_rows).min(self.allocated_gpu_slots());
                let skip = total - keep;
                let mut overflow_cursor = 0usize;
                for (m_idx, key) in miss_keys.into_iter().enumerate().skip(skip) {
                    if self.slot_keys.len() >= self.allocated_gpu_slots()
                        && self.slot_keys.len() < self.max_rows
                    {
                        break;
                    }
                    let p_slice =
                        &packed[m_idx * *packed_row_bytes..(m_idx + 1) * *packed_row_bytes];
                    let s_slice = &scales[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                    let b_slice = &biases[m_idx * *sb_row_bytes..(m_idx + 1) * *sb_row_bytes];
                    interleave_affine_g64_meta(s_slice, b_slice, m_buf);
                    let _ = self.insert_cached_row_raw_affine_g64(
                        key,
                        p_slice,
                        m_buf,
                        epoch,
                        &mut overflow_cursor,
                    );
                }
            }
        }
        Ok(())
    }
}

/// CPU FP32 weights for one PLE residual block (norms are raw zero-centered
/// checkpoint weights; `conv1d_weight` has shape `[hc_hidden_size, kernel_size]`).
#[derive(Debug, Clone)]
pub struct PleCpuWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub rms_norm_eps: f32,
    pub key_proj: Vec<f32>,
    pub value_proj: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d_weight: Vec<f32>,
}

impl PleCpuWeights {
    /// Flattened multi-stream width (`hc_count * hidden_size`).
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Validate all PLE projection, norm, and depthwise conv1d dimensions.
    pub fn validate(&self) -> Result<(), PleError> {
        let hc_hidden = self.hc_hidden_size();
        if self.hc_count == 0
            || self.hidden_size == 0
            || self.ple_embed_dim == 0
            || self.ple_conv_kernel_size == 0
            || self.ngram_size < 2
        {
            return Err(PleError::InvalidShape {
                context: "PleCpuWeights::validate",
                detail: "PLE dimensions must be positive with ngram_size >= 2".to_owned(),
            });
        }
        if self.key_proj.len() != hc_hidden * self.ple_embed_dim {
            return Err(PleError::InvalidShape {
                context: "ple.key_proj",
                detail: format!(
                    "expected {}, got {}",
                    hc_hidden * self.ple_embed_dim,
                    self.key_proj.len()
                ),
            });
        }
        if self.value_proj.len() != self.hidden_size * self.ple_embed_dim {
            return Err(PleError::InvalidShape {
                context: "ple.value_proj",
                detail: format!(
                    "expected {}, got {}",
                    self.hidden_size * self.ple_embed_dim,
                    self.value_proj.len()
                ),
            });
        }
        for (name, v) in [
            ("norm_key", &self.norm_key),
            ("norm_query", &self.norm_query),
            ("norm_conv", &self.norm_conv),
        ] {
            if v.len() != hc_hidden {
                return Err(PleError::InvalidShape {
                    context: name,
                    detail: format!("expected {hc_hidden}, got {}", v.len()),
                });
            }
        }
        if self.conv1d_weight.len() != hc_hidden * self.ple_conv_kernel_size {
            return Err(PleError::InvalidShape {
                context: "ple.conv1d_weight",
                detail: format!(
                    "expected {}, got {}",
                    hc_hidden * self.ple_conv_kernel_size,
                    self.conv1d_weight.len()
                ),
            });
        }
        Ok(())
    }
}

/// CPU FP64/FP32 reference for the PLE residual block:
/// `hyper_out = hyper_in + gated + silu(dilated_causal_conv1d(norm_conv(gated), conv1d_weight, state))`.
///
/// Updates `state.conv_state` in place to hold the trailing `(K - 1) * dilation`
/// normalized rows.
pub fn ple_residual_forward_cpu(
    weights: &PleCpuWeights,
    hyper_in: &[f32],
    ple_embeddings: &[f32],
    tokens: usize,
    state: &mut PleState,
) -> Result<Vec<f32>, PleError> {
    weights.validate()?;
    let hc_hidden = weights.hc_hidden_size();
    let expected_state_len = (weights.ple_conv_kernel_size - 1) * weights.ngram_size;
    if hyper_in.len() != tokens * hc_hidden {
        return Err(PleError::InvalidShape {
            context: "ple_residual_forward_cpu.hyper_in",
            detail: format!("expected {}, got {}", tokens * hc_hidden, hyper_in.len()),
        });
    }
    if ple_embeddings.len() != tokens * weights.ple_embed_dim {
        return Err(PleError::InvalidShape {
            context: "ple_residual_forward_cpu.ple_embeddings",
            detail: format!(
                "expected {}, got {}",
                tokens * weights.ple_embed_dim,
                ple_embeddings.len()
            ),
        });
    }
    if state.conv_state_len != expected_state_len
        || state.channels != hc_hidden
        || state.conv_state.len() != expected_state_len * hc_hidden
    {
        return Err(PleError::InvalidShape {
            context: "ple_residual_forward_cpu.state",
            detail: format!(
                "expected conv_state [{expected_state_len}, {hc_hidden}], got [{}, {}] ({})",
                state.conv_state_len,
                state.channels,
                state.conv_state.len()
            ),
        });
    }

    let keys_raw = matmul_nt_cpu(
        ple_embeddings,
        &weights.key_proj,
        tokens,
        hc_hidden,
        weights.ple_embed_dim,
    );
    let values = matmul_nt_cpu(
        ple_embeddings,
        &weights.value_proj,
        tokens,
        weights.hidden_size,
        weights.ple_embed_dim,
    );
    let keys = grouped_rmsnorm_zero_centered_cpu(
        &keys_raw,
        &weights.norm_key,
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;
    let queries = grouped_rmsnorm_zero_centered_cpu(
        hyper_in,
        &weights.norm_query,
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;

    // Signed-sqrt per-stream gate broadcast across hidden_size.
    let inv_sqrt_dim = 1.0f64 / (weights.hidden_size as f64).sqrt();
    let gate_eps = f64::from(PLE_GATE_EPS);
    let mut gated = vec![0.0f32; tokens * hc_hidden];
    for t in 0..tokens {
        let v_row = &values[t * weights.hidden_size..(t + 1) * weights.hidden_size];
        for s in 0..weights.hc_count {
            let row_off = (t * weights.hc_count + s) * weights.hidden_size;
            let mut dot = 0.0f64;
            for d in 0..weights.hidden_size {
                dot += f64::from(keys[row_off + d]) * f64::from(queries[row_off + d]);
            }
            let scaled = dot * inv_sqrt_dim;
            let sgn = if scaled > 0.0 {
                1.0
            } else if scaled < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sigmoid_f64(sgn * scaled.abs().max(gate_eps).sqrt());
            for d in 0..weights.hidden_size {
                gated[row_off + d] = (gate * f64::from(v_row[d])) as f32;
            }
        }
    }

    let normed_conv = grouped_rmsnorm_zero_centered_cpu(
        &gated,
        &weights.norm_conv,
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;

    // Causal dilated depthwise Conv1d + SiLU + residual add.
    let state_len = state.conv_state_len;
    let dilation = weights.ngram_size;
    let kernel_size = weights.ple_conv_kernel_size;
    let k_minus_1 = (kernel_size - 1) as isize;
    let mut hyper_out = vec![0.0f32; tokens * hc_hidden];

    for t in 0..tokens {
        let t_i = t as isize;
        for c in 0..hc_hidden {
            let w_off = c * kernel_size;
            let mut acc = 0.0f64;
            for k in 0..kernel_size {
                let src_pos = t_i - (k_minus_1 - k as isize) * (dilation as isize);
                let xv = if src_pos < 0 {
                    let h_idx = (state_len as isize) + src_pos;
                    if h_idx >= 0 && (h_idx as usize) < state_len {
                        state.conv_state[(h_idx as usize) * hc_hidden + c]
                    } else {
                        0.0
                    }
                } else {
                    normed_conv[(src_pos as usize) * hc_hidden + c]
                };
                acc += f64::from(weights.conv1d_weight[w_off + k]) * f64::from(xv);
            }
            let idx = t * hc_hidden + c;
            hyper_out[idx] =
                (f64::from(hyper_in[idx]) + f64::from(gated[idx]) + silu_f64(acc)) as f32;
        }
    }

    // Update rolling dilated conv1d state to the trailing `state_len` rows of `[old_state, normed_conv]`.
    if state_len > 0 {
        let total_rows = state_len + tokens;
        let mut next_state = vec![0.0f32; state_len * hc_hidden];
        for s in 0..state_len {
            let src_row = total_rows - state_len + s;
            let dst = &mut next_state[s * hc_hidden..(s + 1) * hc_hidden];
            if src_row < state_len {
                dst.copy_from_slice(
                    &state.conv_state[src_row * hc_hidden..(src_row + 1) * hc_hidden],
                );
            } else {
                let x_row = src_row - state_len;
                dst.copy_from_slice(&normed_conv[x_row * hc_hidden..(x_row + 1) * hc_hidden]);
            }
        }
        state.conv_state = next_state;
    }

    Ok(hyper_out)
}

/// End-to-end CPU PLE forward: hash `input_ids`, gather embeddings via `cache`,
/// and apply [`ple_residual_forward_cpu`].
pub fn ple_forward_cpu<S: PleTableSource>(
    hash_spec: &PleHashSpec,
    weights: &PleCpuWeights,
    cache: &mut PleRowCache<S>,
    hyper_in: &[f32],
    input_ids: &[u32],
    state: &mut PleState,
) -> Result<Vec<f32>, PleError> {
    ple_forward_cpu_with_vision_mask(hash_spec, weights, cache, hyper_in, input_ids, None, state)
}

/// End-to-end CPU PLE forward with [`PleHashSpec::effective_image_token_id`]
/// substitution at vision embedding positions (`vision_positions[i] == true`).
pub fn ple_forward_cpu_with_vision_mask<S: PleTableSource>(
    hash_spec: &PleHashSpec,
    weights: &PleCpuWeights,
    cache: &mut PleRowCache<S>,
    hyper_in: &[f32],
    input_ids: &[u32],
    vision_positions: Option<&[bool]>,
    state: &mut PleState,
) -> Result<Vec<f32>, PleError> {
    let lookups = hash_spec.hash_tokens_with_vision_mask(
        input_ids,
        vision_positions,
        &mut state.token_context,
    )?;
    let ple_embeddings =
        cache.gather_embeddings(input_ids.len(), hash_spec.ngram_heads, &lookups)?;
    ple_residual_forward_cpu(weights, hyper_in, &ple_embeddings, input_ids.len(), state)
}

// ---------------------------------------------------------------------------
// GGUF NVMe PLE backend (`BF16`, `Q8_0`, and `IQ4_NL`), `QD = 16`
// per-worker-`fd` `F_NOCACHE` `pread`, byte-budgeted host
// `RawEngramClockCache`, async read-ahead & GPU unpack
// ---------------------------------------------------------------------------

/// Elements per GGML `Q8_0` quantization block (`32`).
pub const Q8_0_BLOCK_VALUES: usize = 32;
/// Encoded byte size per GGML `Q8_0` quantization block (`2 B` f16 scale + `32 B` i8 quants).
pub const Q8_0_BLOCK_BYTES: usize = size_of::<u16>() + Q8_0_BLOCK_VALUES;

/// Encoded GGML `IQ4_NL` byte width per PLE row (`(head_dim / 32) * 18`, e.g.
/// `90 B` for `ple_head_dim = 160`, `144 B` for `head_dim = 256`).
pub const fn iq4_nl_row_bytes(head_dim: usize) -> Option<usize> {
    if head_dim == 0 || !head_dim.is_multiple_of(IQ4_NL_BLOCK_VALUES) {
        return None;
    }
    (head_dim / IQ4_NL_BLOCK_VALUES).checked_mul(IQ4_NL_BLOCK_BYTES)
}

/// Encoded GGML `Q8_0` byte width per PLE row (`(head_dim / 32) * 34`, e.g.
/// `136 B` for `ple_head_dim = 128`).
pub const fn q8_0_row_bytes(head_dim: usize) -> Option<usize> {
    if head_dim == 0 || !head_dim.is_multiple_of(Q8_0_BLOCK_VALUES) {
        return None;
    }
    (head_dim / Q8_0_BLOCK_VALUES).checked_mul(Q8_0_BLOCK_BYTES)
}

/// Encoded `BF16` byte width per PLE row (`head_dim * 2`, e.g. `256 B` for
/// `ple_head_dim = 128`).
pub const fn bf16_row_bytes(head_dim: usize) -> Option<usize> {
    if head_dim == 0 {
        return None;
    }
    head_dim.checked_mul(size_of::<u16>())
}

/// Supported external GGUF `per_layer_token_embd.weight` storage formats
/// streamed over `F_NOCACHE` `pread` with a byte-budgeted host Clock-LRU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufPleFormat {
    /// Block-32 `IQ4_NL` (`(head_dim / 32) * 18` bytes/row; unpacked on GPU).
    Iq4Nl,
    /// Block-32 `Q8_0` (`(head_dim / 32) * 34` bytes/row; host-dequantized per batch).
    Q8_0,
    /// Uncompressed `BF16` (`head_dim * 2` bytes/row; uploaded raw and decoded on GPU).
    Bf16,
}

impl GgufPleFormat {
    /// Convert a [`GgmlType`] into a supported [`GgufPleFormat`].
    pub const fn from_ggml_type(ggml_type: GgmlType) -> Option<Self> {
        match ggml_type {
            GgmlType::Iq4Nl => Some(Self::Iq4Nl),
            GgmlType::Q8_0 => Some(Self::Q8_0),
            GgmlType::Bf16 => Some(Self::Bf16),
            _ => None,
        }
    }

    /// Underlying [`GgmlType`] tag.
    pub const fn ggml_type(self) -> GgmlType {
        match self {
            Self::Iq4Nl => GgmlType::Iq4Nl,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Bf16 => GgmlType::Bf16,
        }
    }

    /// Canonical lowercase format name used in logs and Cold Tier identity digests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Iq4Nl => "iq4_nl",
            Self::Q8_0 => "q8_0",
            Self::Bf16 => "bf16",
        }
    }

    /// Encoded on-disk byte width per PLE row for `head_dim`.
    pub const fn row_bytes(self, head_dim: usize) -> Option<usize> {
        match self {
            Self::Iq4Nl => iq4_nl_row_bytes(head_dim),
            Self::Q8_0 => q8_0_row_bytes(head_dim),
            Self::Bf16 => bf16_row_bytes(head_dim),
        }
    }

    /// Dequantize one raw row of this format into FP32.
    pub fn dequant_row_f32(self, raw_row: &[u8], dst: &mut [f32]) -> Result<(), PleError> {
        match self {
            Self::Iq4Nl => dequant_iq4_nl_row_f32(raw_row, dst),
            Self::Q8_0 => dequant_q8_0_row_f32(raw_row, dst),
            Self::Bf16 => dequant_bf16_row_f32(raw_row, dst),
        }
    }

    /// Dequantize one raw row of this format into exact FP64 reference values.
    pub fn dequant_row_f64(self, raw_row: &[u8], dst: &mut [f64]) -> Result<(), PleError> {
        match self {
            Self::Iq4Nl => dequant_iq4_nl_row_f64(raw_row, dst),
            Self::Q8_0 => dequant_q8_0_row_f64(raw_row, dst),
            Self::Bf16 => dequant_bf16_row_f64(raw_row, dst),
        }
    }
}

impl fmt::Display for GgufPleFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shipped Metal kernel name used by [`encode_ple_iq4_nl_unpack_gpu`].
pub const fn ple_iq4_nl_unpack_kernel(out_dtype: Iq4NlOutDtype) -> &'static str {
    match out_dtype {
        Iq4NlOutDtype::F32 => IQ4_NL_UNPACK_ROWS_F32_KERNEL,
        Iq4NlOutDtype::F16 => IQ4_NL_UNPACK_ROWS_F16_KERNEL,
    }
}

/// Dequantize one raw `BF16` row (`head_dim * 2` bytes) into FP32.
pub fn dequant_bf16_row_f32(raw_row: &[u8], dst: &mut [f32]) -> Result<(), PleError> {
    let expected_bytes = bf16_row_bytes(dst.len()).ok_or_else(|| PleError::InvalidShape {
        context: "dequant_bf16_row_f32",
        detail: "dst len must be non-zero".to_owned(),
    })?;
    if raw_row.len() != expected_bytes {
        return Err(PleError::InvalidShape {
            context: "dequant_bf16_row_f32",
            detail: format!(
                "expected {expected_bytes} raw BF16 bytes for width {}, got {}",
                dst.len(),
                raw_row.len()
            ),
        });
    }
    let (chunks, _) = raw_row.as_chunks::<{ size_of::<u16>() }>();
    for (out, &chunk) in dst.iter_mut().zip(chunks.iter()) {
        *out = bf16_to_f32(u16::from_le_bytes(chunk));
    }
    Ok(())
}

/// FP64 reference decode of one raw `BF16` row (`head_dim * 2` bytes).
pub fn dequant_bf16_row_f64(raw_row: &[u8], dst: &mut [f64]) -> Result<(), PleError> {
    let expected_bytes = bf16_row_bytes(dst.len()).ok_or_else(|| PleError::InvalidShape {
        context: "dequant_bf16_row_f64",
        detail: "dst len must be non-zero".to_owned(),
    })?;
    if raw_row.len() != expected_bytes {
        return Err(PleError::InvalidShape {
            context: "dequant_bf16_row_f64",
            detail: format!(
                "expected {expected_bytes} raw BF16 bytes for width {}, got {}",
                dst.len(),
                raw_row.len()
            ),
        });
    }
    let (chunks, _) = raw_row.as_chunks::<{ size_of::<u16>() }>();
    for (out, &chunk) in dst.iter_mut().zip(chunks.iter()) {
        *out = f64::from(bf16_to_f32(u16::from_le_bytes(chunk)));
    }
    Ok(())
}

/// Dequantize one raw GGML `Q8_0` row (`(head_dim / 32) * 34` bytes) into FP32,
/// matching `llama.cpp` `dequantize_row_q8_0`.
pub fn dequant_q8_0_row_f32(raw_row: &[u8], dst: &mut [f32]) -> Result<(), PleError> {
    let expected_bytes = q8_0_row_bytes(dst.len()).ok_or_else(|| PleError::InvalidShape {
        context: "dequant_q8_0_row_f32",
        detail: format!(
            "dst len ({}) must be a positive multiple of {Q8_0_BLOCK_VALUES}",
            dst.len()
        ),
    })?;
    if raw_row.len() != expected_bytes {
        return Err(PleError::InvalidShape {
            context: "dequant_q8_0_row_f32",
            detail: format!(
                "expected {expected_bytes} raw Q8_0 bytes for width {}, got {}",
                dst.len(),
                raw_row.len()
            ),
        });
    }
    let blocks = dst.len() / Q8_0_BLOCK_VALUES;
    for b in 0..blocks {
        let blk = &raw_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out_base = b * Q8_0_BLOCK_VALUES;
        for j in 0..Q8_0_BLOCK_VALUES {
            dst[out_base + j] = d * f32::from(blk[2 + j] as i8);
        }
    }
    Ok(())
}

/// FP64 reference dequantization of one raw GGML `Q8_0` row (`(head_dim / 32) * 34` bytes).
pub fn dequant_q8_0_row_f64(raw_row: &[u8], dst: &mut [f64]) -> Result<(), PleError> {
    let expected_bytes = q8_0_row_bytes(dst.len()).ok_or_else(|| PleError::InvalidShape {
        context: "dequant_q8_0_row_f64",
        detail: format!(
            "dst len ({}) must be a positive multiple of {Q8_0_BLOCK_VALUES}",
            dst.len()
        ),
    })?;
    if raw_row.len() != expected_bytes {
        return Err(PleError::InvalidShape {
            context: "dequant_q8_0_row_f64",
            detail: format!(
                "expected {expected_bytes} raw Q8_0 bytes for width {}, got {}",
                dst.len(),
                raw_row.len()
            ),
        });
    }
    let blocks = dst.len() / Q8_0_BLOCK_VALUES;
    for b in 0..blocks {
        let blk = &raw_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
        let out_base = b * Q8_0_BLOCK_VALUES;
        for j in 0..Q8_0_BLOCK_VALUES {
            dst[out_base + j] = d * f64::from(blk[2 + j] as i8);
        }
    }
    Ok(())
}

/// Batch-dequantize `num_rows` raw `Q8_0` rows directly into little-endian FP32 bytes
/// (`num_rows * head_dim * size_of::<f32>()`), avoiding intermediate `Vec<f32>` allocations.
pub fn dequant_q8_0_rows_to_f32_le_bytes(
    raw_rows: &[u8],
    head_dim: usize,
    dst_le_bytes: &mut [u8],
) -> Result<(), PleError> {
    let row_bytes = q8_0_row_bytes(head_dim).ok_or_else(|| PleError::InvalidShape {
        context: "dequant_q8_0_rows_to_f32_le_bytes",
        detail: format!("head_dim ({head_dim}) must be a positive multiple of {Q8_0_BLOCK_VALUES}"),
    })?;
    if !raw_rows.len().is_multiple_of(row_bytes) {
        return Err(PleError::InvalidShape {
            context: "dequant_q8_0_rows_to_f32_le_bytes",
            detail: format!(
                "raw_rows length ({}) is not a multiple of row_bytes ({row_bytes})",
                raw_rows.len()
            ),
        });
    }
    let num_rows = raw_rows.len() / row_bytes;
    let out_row_bytes =
        head_dim
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| PleError::InvalidShape {
                context: "dequant_q8_0_rows_to_f32_le_bytes",
                detail: "FP32 row byte length overflow".to_owned(),
            })?;
    let expected_out =
        num_rows
            .checked_mul(out_row_bytes)
            .ok_or_else(|| PleError::InvalidShape {
                context: "dequant_q8_0_rows_to_f32_le_bytes",
                detail: "FP32 batch byte length overflow".to_owned(),
            })?;
    if dst_le_bytes.len() != expected_out {
        return Err(PleError::InvalidShape {
            context: "dequant_q8_0_rows_to_f32_le_bytes",
            detail: format!(
                "expected {expected_out} FP32 output bytes for {num_rows} rows, got {}",
                dst_le_bytes.len()
            ),
        });
    }
    let blocks_per_row = head_dim / Q8_0_BLOCK_VALUES;
    for r in 0..num_rows {
        let src_row = &raw_rows[r * row_bytes..(r + 1) * row_bytes];
        let dst_row = &mut dst_le_bytes[r * out_row_bytes..(r + 1) * out_row_bytes];
        for b in 0..blocks_per_row {
            let blk = &src_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let elem_base = b * Q8_0_BLOCK_VALUES;
            for j in 0..Q8_0_BLOCK_VALUES {
                let val = d * f32::from(blk[2 + j] as i8);
                let byte_off = (elem_base + j) * size_of::<f32>();
                dst_row[byte_off..byte_off + size_of::<f32>()].copy_from_slice(&val.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Dequantize one raw GGML `IQ4_NL` row (`(head_dim / 32) * 18` bytes) into FP32,
/// matching `llama.cpp` `dequantize_row_iq4_nl` and `nn_ihc_engram.metal`.
pub fn dequant_iq4_nl_row_f32(raw_row: &[u8], dst: &mut [f32]) -> Result<(), PleError> {
    dequant_iq4_nl_row(raw_row, dst).map_err(|err| PleError::InvalidShape {
        context: "dequant_iq4_nl_row_f32",
        detail: err.to_string(),
    })
}

/// FP64 reference dequantization of one raw GGML `IQ4_NL` row.
pub fn dequant_iq4_nl_row_f64(raw_row: &[u8], dst: &mut [f64]) -> Result<(), PleError> {
    let expected_bytes = iq4_nl_row_bytes(dst.len()).ok_or_else(|| PleError::InvalidShape {
        context: "dequant_iq4_nl_row_f64",
        detail: format!(
            "dst len ({}) must be a positive multiple of {IQ4_NL_BLOCK_VALUES}",
            dst.len()
        ),
    })?;
    if raw_row.len() != expected_bytes {
        return Err(PleError::InvalidShape {
            context: "dequant_iq4_nl_row_f64",
            detail: format!(
                "expected {expected_bytes} raw IQ4_NL bytes for width {}, got {}",
                dst.len(),
                raw_row.len()
            ),
        });
    }
    let blocks = dst.len() / IQ4_NL_BLOCK_VALUES;
    for b in 0..blocks {
        let blk = &raw_row[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
        let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
        let out_base = b * IQ4_NL_BLOCK_VALUES;
        for j in 0..16 {
            let q = blk[2 + j];
            dst[out_base + j] = d * f64::from(KVALUES_IQ4_NL[(q & 0x0F) as usize]);
            dst[out_base + j + 16] = d * f64::from(KVALUES_IQ4_NL[(q >> 4) as usize]);
        }
    }
    Ok(())
}

/// Unpack gathered raw GGML `IQ4_NL` PLE rows (`[tokens, ngram_heads, row_bytes]`)
/// directly on Metal GPU via [`encode_iq4_nl_unpack_rows`] into contiguous
/// `[tokens, ngram_heads * ple_head_dim]` FP32 or FP16 activations.
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_iq4_nl_unpack_gpu(
    encoder: &Encoder<'_>,
    tokens: usize,
    ngram_heads: usize,
    ple_head_dim: usize,
    out_dtype: Iq4NlOutDtype,
    raw_iq4_nl_bytes: &Buffer,
    raw_offset_bytes: usize,
    out_ple_embeddings: &Buffer,
) -> Result<(), PleError> {
    if tokens == 0 || ngram_heads == 0 || iq4_nl_row_bytes(ple_head_dim).is_none() {
        return Err(PleError::InvalidShape {
            context: "encode_ple_iq4_nl_unpack_gpu",
            detail: format!(
                "invalid shape tokens={tokens}, ngram_heads={ngram_heads}, ple_head_dim={ple_head_dim}"
            ),
        });
    }
    let blocks_per_row = ple_head_dim / IQ4_NL_BLOCK_VALUES;
    let total_blocks = tokens
        .checked_mul(ngram_heads)
        .and_then(|v| v.checked_mul(blocks_per_row))
        .ok_or_else(|| PleError::InvalidShape {
            context: "encode_ple_iq4_nl_unpack_gpu",
            detail: "total_blocks overflow".to_owned(),
        })?;
    encode_iq4_nl_unpack_rows(
        encoder,
        total_blocks,
        out_dtype,
        raw_iq4_nl_bytes,
        raw_offset_bytes,
        out_ple_embeddings,
    )?;
    Ok(())
}

/// Descriptor for an external NVMe GGUF PLE table (`per_layer_token_embd.weight`)
/// stored in `BF16`, `Q8_0`, or `IQ4_NL`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufPleTensor {
    /// Backing GGUF shard path (Shard 2 or explicit `--ple` file).
    pub path: PathBuf,
    /// Storage encoding (`Bf16`, `Q8_0`, or `Iq4Nl`).
    pub format: GgufPleFormat,
    /// Absolute byte offset of row `0` inside `path`.
    pub file_offset: u64,
    /// Total rows in `per_layer_token_embd.weight` (`ne[1]`).
    pub total_rows: u64,
    /// Per-head element width (`ne[0]`, e.g. `128` for Qwen4-35B, `160` for Qwen3.8-Flash-Next).
    pub head_dim: usize,
    /// Encoded byte width per row derived from `(format, head_dim)`.
    pub row_bytes: usize,
}

/// Backwards-compatible alias for [`GgufPleTensor`].
pub type GgufIq4NlPleTensor = GgufPleTensor;

impl GgufPleTensor {
    /// Resolve `per_layer_token_embd.weight` from a [`GgufShardSet`] (checks both
    /// auxiliary/partitioned PLE shards and backbone shards).
    pub fn from_gguf_shard_set(shards: &GgufShardSet) -> Result<Self, PleError> {
        let entry = shards.tensor(PLE_TENSOR_NAME).ok_or_else(|| {
            PleError::InvalidState(format!("missing GGUF tensor '{PLE_TENSOR_NAME}'"))
        })?;
        let shard = shards
            .shards()
            .get(entry.shard_index)
            .ok_or_else(|| PleError::InvalidState("PLE shard index out of bounds".to_owned()))?;
        let path = shard.path.clone().ok_or_else(|| {
            PleError::InvalidState("PLE GGUF shard has no filesystem path".to_owned())
        })?;
        Self::from_tensor_info(path, &entry.info, shard.file_len)
    }

    /// Resolve `per_layer_token_embd.weight` from an individual [`GgufFile`] on disk.
    pub fn from_gguf_file(file: &GgufFile, path: impl AsRef<Path>) -> Result<Self, PleError> {
        let info = file.tensor(PLE_TENSOR_NAME).ok_or_else(|| {
            PleError::InvalidState(format!("missing GGUF tensor '{PLE_TENSOR_NAME}'"))
        })?;
        Self::from_tensor_info(path.as_ref().to_path_buf(), info, file.file_len)
    }

    fn from_tensor_info(
        path: PathBuf,
        info: &blocks::gguf::GgufTensorInfo,
        file_len: u64,
    ) -> Result<Self, PleError> {
        let format = GgufPleFormat::from_ggml_type(info.ggml_type).ok_or_else(|| {
            PleError::InvalidShape {
                context: "GgufPleTensor",
                detail: format!(
                    "unsupported GGUF '{PLE_TENSOR_NAME}' type {} (expected bf16, q8_0, or iq4_nl)",
                    info.ggml_type
                ),
            }
        })?;
        if info.dims.len() != 2 {
            return Err(PleError::InvalidShape {
                context: "GgufPleTensor",
                detail: format!("expected 2D tensor, got dims {:?}", info.dims),
            });
        }
        let head_dim = usize::try_from(info.dims[0]).map_err(|_| PleError::InvalidShape {
            context: "GgufPleTensor",
            detail: "head_dim overflows usize".to_owned(),
        })?;
        let row_bytes = format
            .row_bytes(head_dim)
            .ok_or_else(|| PleError::InvalidShape {
                context: "GgufPleTensor",
                detail: format!(
                "invalid {format} PLE head_dim ({head_dim}): must satisfy format block geometry"
            ),
            })?;
        let total_rows = info.dims[1];
        if total_rows == 0 {
            return Err(PleError::InvalidShape {
                context: "GgufPleTensor",
                detail: "total_rows must be non-zero".to_owned(),
            });
        }
        let expected_payload_bytes =
            total_rows
                .checked_mul(row_bytes as u64)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "GgufPleTensor",
                    detail: "PLE payload byte size overflow".to_owned(),
                })?;
        if info.byte_len < expected_payload_bytes {
            return Err(PleError::InvalidShape {
                context: "GgufPleTensor",
                detail: format!(
                    "GGUF '{PLE_TENSOR_NAME}' byte_len ({}) < required {expected_payload_bytes}",
                    info.byte_len
                ),
            });
        }
        let expected_end = info
            .data_offset
            .checked_add(expected_payload_bytes)
            .ok_or_else(|| PleError::InvalidShape {
                context: "GgufPleTensor",
                detail: "PLE file end offset overflow".to_owned(),
            })?;
        if file_len < expected_end {
            return Err(PleError::InvalidShape {
                context: "GgufPleTensor",
                detail: format!(
                    "truncated GGUF PLE shard '{}': file length {file_len} < required end offset {expected_end}",
                    path.display()
                ),
            });
        }
        Ok(Self {
            path,
            format,
            file_offset: info.data_offset,
            total_rows,
            head_dim,
            row_bytes,
        })
    }

    /// Validate that this GGUF PLE tensor matches `spec`'s per-head embedding
    /// width and covers at least `spec.padded_vocab_size` rows.
    pub fn validate_against_hash_spec(&self, spec: &PleHashSpec) -> Result<(), PleError> {
        if self.head_dim != spec.ple_head_dim {
            return Err(PleError::InvalidShape {
                context: "GgufPleTensor::validate_against_hash_spec",
                detail: format!(
                    "GGUF PLE head_dim ({}) != spec.ple_head_dim ({})",
                    self.head_dim, spec.ple_head_dim
                ),
            });
        }
        let required_rows = spec.padded_vocab_size as u64;
        if self.total_rows < required_rows {
            return Err(PleError::InvalidShape {
                context: "GgufPleTensor::validate_against_hash_spec",
                detail: format!(
                    "GGUF PLE total_rows ({}) < spec.padded_vocab_size ({required_rows})",
                    self.total_rows
                ),
            });
        }
        Ok(())
    }
}

/// Per-batch cache and NVMe I/O statistics returned by [`GgufNvmePleStore::gather_raw_rows_into`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GgufPleBatchStats {
    pub lookups: usize,
    pub hits: usize,
    pub misses: usize,
    pub unique_disk_reads: usize,
}

/// Backwards-compatible alias for [`GgufPleBatchStats`].
pub type PleIq4NlBatchStats = GgufPleBatchStats;

struct GgufPreadBatchJob {
    row_ids: Vec<u64>,
    file_offset: u64,
    row_bytes: usize,
    total_rows: u64,
    next_index: AtomicUsize,
    remaining: Mutex<usize>,
    done_cv: Condvar,
    results: Mutex<Vec<u8>>,
    first_error: Mutex<Option<String>>,
}

struct GgufPreadQueueState {
    queue: VecDeque<Arc<GgufPreadBatchJob>>,
    closed: bool,
}

struct GgufPreadPoolShared {
    state: Mutex<GgufPreadQueueState>,
    cv: Condvar,
}

struct GgufPerWorkerFdPreadPool {
    path: PathBuf,
    shared: Arc<GgufPreadPoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for GgufPerWorkerFdPreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufPerWorkerFdPreadPool")
            .field("path", &self.path)
            .field("workers", &self.workers.len())
            .finish()
    }
}

impl GgufPerWorkerFdPreadPool {
    fn open(path: &Path, num_workers: usize) -> Result<Self, PleError> {
        let count = num_workers.max(1);
        let mut fds = Vec::with_capacity(count);
        for _ in 0..count {
            let file = crate::mmap::open_nocache_readonly(path).map_err(|err| {
                PleError::InvalidState(format!(
                    "failed to open F_NOCACHE fd for PLE '{}': {err}",
                    path.display()
                ))
            })?;
            fds.push(file);
        }

        let shared = Arc::new(GgufPreadPoolShared {
            state: Mutex::new(GgufPreadQueueState {
                queue: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(count);
        for (worker_idx, file) in fds.into_iter().enumerate() {
            let shared_ref = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("qwen4-gguf-ple-io-{worker_idx}"))
                .spawn(move || gguf_pread_worker_loop(file, shared_ref))
                .map_err(|err| {
                    PleError::InvalidState(format!("failed to spawn GGUF PLE pread worker: {err}"))
                })?;
            workers.push(handle);
        }

        Ok(Self {
            path: path.to_path_buf(),
            shared,
            workers,
        })
    }

    fn read_rows_batch(
        &self,
        row_ids: &[u64],
        file_offset: u64,
        row_bytes: usize,
        total_rows: u64,
    ) -> Result<Vec<u8>, PleError> {
        if row_ids.is_empty() {
            return Ok(Vec::new());
        }
        for &row in row_ids {
            if row >= total_rows {
                return Err(PleError::InvalidShape {
                    context: "GgufPerWorkerFdPreadPool::read_rows_batch",
                    detail: format!("PLE row {row} out of bounds 0..{total_rows}"),
                });
            }
        }
        let total_bytes =
            row_ids
                .len()
                .checked_mul(row_bytes)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "GgufPerWorkerFdPreadPool::read_rows_batch",
                    detail: "pread batch byte overflow".to_owned(),
                })?;
        let job = Arc::new(GgufPreadBatchJob {
            row_ids: row_ids.to_vec(),
            file_offset,
            row_bytes,
            total_rows,
            next_index: AtomicUsize::new(0),
            remaining: Mutex::new(row_ids.len()),
            done_cv: Condvar::new(),
            results: Mutex::new(vec![0u8; total_bytes]),
            first_error: Mutex::new(None),
        });

        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let wake_count = row_ids.len().min(self.workers.len());
            for _ in 0..wake_count {
                state.queue.push_back(Arc::clone(&job));
            }
        }
        self.shared.cv.notify_all();

        let mut rem = job.remaining.lock().unwrap_or_else(|e| e.into_inner());
        while *rem > 0 {
            rem = job.done_cv.wait(rem).unwrap_or_else(|e| e.into_inner());
        }

        if let Some(msg) = job
            .first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(PleError::InvalidState(format!(
                "GGUF PLE pread failed on '{}': {msg}",
                self.path.display()
            )));
        }

        let mut data = job.results.lock().unwrap_or_else(|e| e.into_inner());
        Ok(std::mem::take(&mut *data))
    }

    fn worker_count(&self) -> usize {
        self.workers.len()
    }
}

impl Drop for GgufPerWorkerFdPreadPool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closed = true;
        }
        self.shared.cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn gguf_pread_worker_loop(file: File, shared: Arc<GgufPreadPoolShared>) {
    let mut local_buf = Vec::new();
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if state.closed {
                    return;
                }
                state = shared.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };

        if local_buf.len() < job.row_bytes {
            local_buf.resize(job.row_bytes, 0);
        }
        let scratch = &mut local_buf[..job.row_bytes];

        loop {
            let idx = job.next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= job.row_ids.len() {
                break;
            }
            let row = job.row_ids[idx];
            let byte_off = job
                .file_offset
                .saturating_add(row.saturating_mul(job.row_bytes as u64));
            let res = if row >= job.total_rows {
                Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("row {row} out of bounds 0..{}", job.total_rows),
                ))
            } else {
                read_exact_at(&file, byte_off, scratch)
            };

            match res {
                Ok(()) => {
                    let mut out = job.results.lock().unwrap_or_else(|e| e.into_inner());
                    let start = idx * job.row_bytes;
                    out[start..start + job.row_bytes].copy_from_slice(scratch);
                }
                Err(err) => {
                    let mut e = job.first_error.lock().unwrap_or_else(|e| e.into_inner());
                    if e.is_none() {
                        *e = Some(err.to_string());
                    }
                }
            }

            let mut rem = job.remaining.lock().unwrap_or_else(|e| e.into_inner());
            *rem -= 1;
            if *rem == 0 {
                job.done_cv.notify_all();
            }
        }
    }
}

struct GgufPrefetchState {
    done: Mutex<bool>,
    cv: Condvar,
    canceled: AtomicBool,
    result: Mutex<Option<Result<PleIq4NlBatchStats, String>>>,
}

/// Cross-chunk async read-ahead handle for [`GgufNvmeIq4NlPleStore`].
pub struct GgufPleReadaheadTicket {
    pre_token_context: Vec<i64>,
    post_token_context: Vec<i64>,
    effective_token_ids: Vec<u32>,
    fingerprint: u64,
    state: Arc<GgufPrefetchState>,
}

impl fmt::Debug for GgufPleReadaheadTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufPleReadaheadTicket")
            .field("tokens", &self.effective_token_ids.len())
            .field("done", &self.is_done())
            .finish()
    }
}

impl GgufPleReadaheadTicket {
    /// Returns `true` when `(token_context, effective_token_ids)` match the
    /// exact chunk this read-ahead was launched for.
    pub fn matches(&self, token_context: &[i64], effective_token_ids: &[u32]) -> bool {
        if self.effective_token_ids.len() != effective_token_ids.len()
            || self.pre_token_context.len() != token_context.len()
        {
            return false;
        }
        if self.fingerprint != fingerprint_chunk_readahead(token_context, effective_token_ids) {
            return false;
        }
        self.pre_token_context == token_context && self.effective_token_ids == effective_token_ids
    }

    /// Post-chunk `token_context` computed when launching this read-ahead.
    pub fn post_token_context(&self) -> &[i64] {
        &self.post_token_context
    }

    /// Non-blocking check for whether the background read-ahead has completed.
    pub fn is_done(&self) -> bool {
        *self.state.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Mark the read-ahead ticket canceled (workers skip unstarted work cleanly).
    pub fn cancel(self) {
        self.state.canceled.store(true, Ordering::Release);
    }

    /// Block until background prefetch finishes and return batch statistics.
    pub fn wait(self) -> Result<PleIq4NlBatchStats, PleError> {
        let mut done = self.state.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.state.cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        let res = self
            .state
            .result
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        match res {
            Some(Ok(stats)) => Ok(stats),
            Some(Err(msg)) => Err(PleError::InvalidState(msg)),
            None => Ok(PleIq4NlBatchStats::default()),
        }
    }
}

impl Drop for GgufPleReadaheadTicket {
    fn drop(&mut self) {
        self.state.canceled.store(true, Ordering::Release);
    }
}

struct GgufPrefetchTask {
    unique_rows: Vec<u64>,
    state: Arc<GgufPrefetchState>,
}

struct GgufPrefetchQueueState {
    tasks: VecDeque<GgufPrefetchTask>,
    closed: bool,
}

struct GgufPrefetchQueue {
    state: Mutex<GgufPrefetchQueueState>,
    cv: Condvar,
}

struct GgufPleStoreInner {
    tensor: GgufPleTensor,
    direct_fd: File,
    pool: GgufPerWorkerFdPreadPool,
    cache: Mutex<RawEngramClockCache>,
}

impl fmt::Debug for GgufPleStoreInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufPleStoreInner")
            .field("tensor", &self.tensor)
            .field("workers", &self.pool.worker_count())
            .finish()
    }
}

impl GgufPleStoreInner {
    fn read_single_row_raw(&self, row: u64, dst: &mut [u8]) -> Result<(), PleError> {
        if dst.len() != self.tensor.row_bytes {
            return Err(PleError::InvalidShape {
                context: "GgufPleStoreInner::read_single_row_raw",
                detail: format!(
                    "expected {} bytes, got {}",
                    self.tensor.row_bytes,
                    dst.len()
                ),
            });
        }
        if row >= self.tensor.total_rows {
            return Err(PleError::InvalidShape {
                context: "GgufPleStoreInner::read_single_row_raw",
                detail: format!("PLE row {row} out of bounds 0..{}", self.tensor.total_rows),
            });
        }
        let byte_off = self
            .tensor
            .file_offset
            .checked_add(row.saturating_mul(self.tensor.row_bytes as u64))
            .ok_or_else(|| PleError::InvalidShape {
                context: "GgufPleStoreInner::read_single_row_raw",
                detail: "row byte offset overflow".to_owned(),
            })?;
        read_exact_at(&self.direct_fd, byte_off, dst).map_err(|err| {
            PleError::InvalidState(format!(
                "GGUF PLE pread failed on '{}' at row {row}: {err}",
                self.tensor.path.display()
            ))
        })
    }

    fn warm_rows(&self, unique_rows: &[u64]) -> Result<PleIq4NlBatchStats, PleError> {
        if unique_rows.is_empty() {
            return Ok(PleIq4NlBatchStats::default());
        }
        let mut misses = Vec::new();
        let mut hits = 0usize;
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for &row in unique_rows {
                let key = EngramRowKey {
                    module: 0,
                    row_id: row,
                };
                if cache.get(key).is_some() {
                    hits += 1;
                } else {
                    misses.push(row);
                }
            }
        }
        if misses.is_empty() {
            return Ok(PleIq4NlBatchStats {
                lookups: unique_rows.len(),
                hits,
                misses: 0,
                unique_disk_reads: 0,
            });
        }
        let fetched = if misses.len() >= MIN_GGUF_PLE_PARALLEL_PREAD_MISSES {
            self.pool.read_rows_batch(
                &misses,
                self.tensor.file_offset,
                self.tensor.row_bytes,
                self.tensor.total_rows,
            )?
        } else {
            let mut buf = vec![0u8; misses.len() * self.tensor.row_bytes];
            for (i, &row) in misses.iter().enumerate() {
                let off = i * self.tensor.row_bytes;
                self.read_single_row_raw(row, &mut buf[off..off + self.tensor.row_bytes])?;
            }
            buf
        };
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, &row) in misses.iter().enumerate() {
                let off = i * self.tensor.row_bytes;
                let key = EngramRowKey {
                    module: 0,
                    row_id: row,
                };
                cache
                    .insert(key, &fetched[off..off + self.tensor.row_bytes])
                    .map_err(|err| PleError::InvalidState(err.to_string()))?;
            }
        }
        Ok(PleIq4NlBatchStats {
            lookups: unique_rows.len(),
            hits,
            misses: misses.len(),
            unique_disk_reads: misses.len(),
        })
    }

    fn gather_raw_rows_into(
        &self,
        lookups: &[PleHeadLookup],
        dst_raw_bytes: &mut [u8],
    ) -> Result<GgufPleBatchStats, PleError> {
        let row_bytes = self.tensor.row_bytes;
        let expected_bytes =
            lookups
                .len()
                .checked_mul(row_bytes)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "GgufNvmePleStore::gather_raw_rows_into",
                    detail: "output raw byte length overflow".to_owned(),
                })?;
        if dst_raw_bytes.len() != expected_bytes {
            return Err(PleError::InvalidShape {
                context: "GgufNvmePleStore::gather_raw_rows_into",
                detail: format!(
                    "expected {expected_bytes} bytes for {} lookups * {row_bytes}B, got {}",
                    lookups.len(),
                    dst_raw_bytes.len()
                ),
            });
        }
        if lookups.is_empty() {
            return Ok(GgufPleBatchStats::default());
        }

        let mut miss_positions: Vec<(usize, u64)> = Vec::new();
        let mut unique_miss_idx: HashMap<u64, usize> = HashMap::new();
        let mut unique_misses: Vec<u64> = Vec::new();
        let mut hits = 0usize;

        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (pos, &lk) in lookups.iter().enumerate() {
                let row = lk.global_row as u64;
                if row >= self.tensor.total_rows {
                    return Err(PleError::InvalidShape {
                        context: "GgufNvmePleStore::gather_raw_rows_into",
                        detail: format!(
                            "global_row {row} out of bounds 0..{}",
                            self.tensor.total_rows
                        ),
                    });
                }
                let key = EngramRowKey {
                    module: 0,
                    row_id: row,
                };
                let dst = &mut dst_raw_bytes[pos * row_bytes..(pos + 1) * row_bytes];
                if cache
                    .get_into(key, dst)
                    .map_err(|err| PleError::InvalidState(err.to_string()))?
                {
                    hits += 1;
                } else {
                    miss_positions.push((pos, row));
                    if let std::collections::hash_map::Entry::Vacant(e) = unique_miss_idx.entry(row)
                    {
                        e.insert(unique_misses.len());
                        unique_misses.push(row);
                    }
                }
            }
        }

        if !unique_misses.is_empty() {
            let fetched = if unique_misses.len() >= MIN_GGUF_PLE_PARALLEL_PREAD_MISSES {
                self.pool.read_rows_batch(
                    &unique_misses,
                    self.tensor.file_offset,
                    row_bytes,
                    self.tensor.total_rows,
                )?
            } else {
                let mut buf = vec![0u8; unique_misses.len() * row_bytes];
                for (i, &row) in unique_misses.iter().enumerate() {
                    let off = i * row_bytes;
                    self.read_single_row_raw(row, &mut buf[off..off + row_bytes])?;
                }
                buf
            };

            {
                let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                for (i, &row) in unique_misses.iter().enumerate() {
                    let off = i * row_bytes;
                    let key = EngramRowKey {
                        module: 0,
                        row_id: row,
                    };
                    cache
                        .insert(key, &fetched[off..off + row_bytes])
                        .map_err(|err| PleError::InvalidState(err.to_string()))?;
                }
            }

            for &(pos, row) in &miss_positions {
                let idx = unique_miss_idx[&row];
                let src = &fetched[idx * row_bytes..(idx + 1) * row_bytes];
                let dst = &mut dst_raw_bytes[pos * row_bytes..(pos + 1) * row_bytes];
                dst.copy_from_slice(src);
            }
        }

        Ok(GgufPleBatchStats {
            lookups: lookups.len(),
            hits,
            misses: miss_positions.len(),
            unique_disk_reads: unique_misses.len(),
        })
    }
}

fn gguf_prefetch_worker_loop(inner: Arc<GgufPleStoreInner>, queue: Arc<GgufPrefetchQueue>) {
    loop {
        let task = {
            let mut st = queue.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(t) = st.tasks.pop_front() {
                    break t;
                }
                if st.closed {
                    return;
                }
                st = queue.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };

        let outcome = if task.state.canceled.load(Ordering::Acquire) {
            Ok(PleIq4NlBatchStats::default())
        } else {
            inner
                .warm_rows(&task.unique_rows)
                .map_err(|err| err.to_string())
        };
        {
            let mut r = task.state.result.lock().unwrap_or_else(|e| e.into_inner());
            *r = Some(outcome);
        }
        {
            let mut done = task.state.done.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
        }
        task.state.cv.notify_all();
    }
}

/// NVMe-backed GGUF PLE store (`BF16`, `Q8_0`, or `IQ4_NL`) with `QD = 16`
/// independent `O_RDONLY + F_NOCACHE + F_RDAHEAD = 0` file descriptors,
/// byte-budgeted host `RawEngramClockCache`, memory-pressure shedding, and
/// cross-chunk async read-ahead. Never maps the PLE shard into GPU UMA.
pub struct GgufNvmePleStore {
    inner: Arc<GgufPleStoreInner>,
    prefetch_queue: Arc<GgufPrefetchQueue>,
    prefetch_workers: Vec<JoinHandle<()>>,
}

/// Backwards-compatible alias for [`GgufNvmePleStore`].
pub type GgufNvmeIq4NlPleStore = GgufNvmePleStore;

impl fmt::Debug for GgufNvmePleStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufNvmePleStore")
            .field("inner", &self.inner)
            .field("prefetch_workers", &self.prefetch_workers.len())
            .finish()
    }
}

impl GgufNvmePleStore {
    /// Open `per_layer_token_embd.weight` with `pread_threads` (`0` -> `QD = 16`)
    /// independent `F_NOCACHE` file descriptors and a bounded host Clock-LRU
    /// cache sized strictly in bytes to `host_cache_bytes`.
    pub fn open(
        tensor: GgufPleTensor,
        host_cache_bytes: usize,
        pread_threads: usize,
    ) -> Result<Self, PleError> {
        let expected_row_bytes =
            tensor
                .format
                .row_bytes(tensor.head_dim)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "GgufNvmePleStore::open",
                    detail: format!(
                        "invalid {} PLE head_dim ({})",
                        tensor.format, tensor.head_dim
                    ),
                })?;
        if tensor.row_bytes != expected_row_bytes {
            return Err(PleError::InvalidShape {
                context: "GgufNvmePleStore::open",
                detail: format!(
                    "row_bytes ({}) != expected {expected_row_bytes} for {} head_dim {}",
                    tensor.row_bytes, tensor.format, tensor.head_dim
                ),
            });
        }
        if tensor.total_rows == 0 {
            return Err(PleError::InvalidShape {
                context: "GgufNvmePleStore::open",
                detail: "total_rows must be non-zero".to_owned(),
            });
        }
        let meta = fs::metadata(&tensor.path).map_err(|err| {
            PleError::InvalidState(format!(
                "failed to stat GGUF PLE file '{}': {err}",
                tensor.path.display()
            ))
        })?;
        let payload_bytes = tensor
            .total_rows
            .checked_mul(tensor.row_bytes as u64)
            .ok_or_else(|| PleError::InvalidShape {
                context: "GgufNvmePleStore::open",
                detail: "PLE payload byte size overflow".to_owned(),
            })?;
        let expected_end = tensor
            .file_offset
            .checked_add(payload_bytes)
            .ok_or_else(|| PleError::InvalidShape {
                context: "GgufNvmePleStore::open",
                detail: "PLE file end offset overflow".to_owned(),
            })?;
        if meta.len() < expected_end {
            return Err(PleError::InvalidShape {
                context: "GgufNvmePleStore::open",
                detail: format!(
                    "truncated GGUF PLE file '{}' length {} < required end offset {expected_end}",
                    tensor.path.display(),
                    meta.len()
                ),
            });
        }

        let direct_fd = crate::mmap::open_nocache_readonly(&tensor.path).map_err(|err| {
            PleError::InvalidState(format!(
                "failed to open F_NOCACHE fd for PLE '{}': {err}",
                tensor.path.display()
            ))
        })?;
        let pool = GgufPerWorkerFdPreadPool::open(
            &tensor.path,
            if pread_threads == 0 {
                DEFAULT_GGUF_PLE_PREAD_THREADS
            } else {
                pread_threads
            },
        )?;
        let cache = RawEngramClockCache::with_byte_budget(host_cache_bytes, tensor.row_bytes)
            .map_err(|err| PleError::InvalidState(err.to_string()))?;

        let inner = Arc::new(GgufPleStoreInner {
            tensor,
            direct_fd,
            pool,
            cache: Mutex::new(cache),
        });
        let prefetch_queue = Arc::new(GgufPrefetchQueue {
            state: Mutex::new(GgufPrefetchQueueState {
                tasks: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        });

        let mut prefetch_workers = Vec::with_capacity(GGUF_PLE_PREFETCH_WORKERS);
        for idx in 0..GGUF_PLE_PREFETCH_WORKERS {
            let inner_ref = Arc::clone(&inner);
            let queue_ref = Arc::clone(&prefetch_queue);
            let handle = std::thread::Builder::new()
                .name(format!("qwen4-gguf-ple-prefetch-{idx}"))
                .spawn(move || gguf_prefetch_worker_loop(inner_ref, queue_ref))
                .map_err(|err| {
                    PleError::InvalidState(format!(
                        "failed to spawn GGUF PLE prefetch worker: {err}"
                    ))
                })?;
            prefetch_workers.push(handle);
        }

        Ok(Self {
            inner,
            prefetch_queue,
            prefetch_workers,
        })
    }

    /// Backing external GGUF PLE tensor descriptor.
    pub fn tensor(&self) -> &GgufPleTensor {
        &self.inner.tensor
    }

    /// Storage format (`Bf16`, `Q8_0`, or `Iq4Nl`).
    pub fn format(&self) -> GgufPleFormat {
        self.inner.tensor.format
    }

    /// Per-head element width (`ne[0]`, e.g. `128` or `160`).
    pub fn row_width(&self) -> usize {
        self.inner.tensor.head_dim
    }

    /// Encoded byte width per row derived from `(format, head_dim)`.
    pub fn row_bytes(&self) -> usize {
        self.inner.tensor.row_bytes
    }

    /// Number of independent per-worker `F_NOCACHE` file descriptors in the `pread` pool.
    pub fn pread_worker_count(&self) -> usize {
        self.inner.pool.worker_count()
    }

    /// Gather raw encoded PLE rows into `dst_raw_bytes` (`lookups.len() * row_bytes`).
    pub fn gather_raw_rows_into(
        &self,
        lookups: &[PleHeadLookup],
        dst_raw_bytes: &mut [u8],
    ) -> Result<GgufPleBatchStats, PleError> {
        self.inner.gather_raw_rows_into(lookups, dst_raw_bytes)
    }

    /// Gather compressed `IQ4_NL` rows into `dst_raw_bytes` (`lookups.len() * row_bytes`).
    pub fn gather_raw_iq4_nl_into(
        &self,
        lookups: &[PleHeadLookup],
        dst_raw_bytes: &mut [u8],
    ) -> Result<GgufPleBatchStats, PleError> {
        if self.format() != GgufPleFormat::Iq4Nl {
            return Err(PleError::InvalidShape {
                context: "GgufNvmePleStore::gather_raw_iq4_nl_into",
                detail: format!("expected iq4_nl GGUF PLE store, found {}", self.format()),
            });
        }
        self.inner.gather_raw_rows_into(lookups, dst_raw_bytes)
    }

    /// Gather and dequantize per-head embeddings into contiguous FP32
    /// (`[tokens, ngram_heads * ple_head_dim]`).
    pub fn gather_embeddings_f32(
        &self,
        tokens: usize,
        ngram_heads: usize,
        lookups: &[PleHeadLookup],
    ) -> Result<Vec<f32>, PleError> {
        if lookups.len() != tokens * ngram_heads {
            return Err(PleError::InvalidShape {
                context: "GgufNvmePleStore::gather_embeddings_f32",
                detail: format!(
                    "expected {} lookups, got {}",
                    tokens * ngram_heads,
                    lookups.len()
                ),
            });
        }
        let row_bytes = self.row_bytes();
        let width = self.row_width();
        let format = self.format();
        let mut raw = vec![0u8; lookups.len() * row_bytes];
        let _ = self.gather_raw_rows_into(lookups, &mut raw)?;
        let mut out = vec![0.0f32; lookups.len() * width];
        for i in 0..lookups.len() {
            format.dequant_row_f32(
                &raw[i * row_bytes..(i + 1) * row_bytes],
                &mut out[i * width..(i + 1) * width],
            )?;
        }
        Ok(out)
    }

    /// Gather raw rows using reusable `scratch_raw` and host-dequantize into
    /// little-endian FP32 bytes (`lookups.len() * head_dim * size_of::<f32>()`).
    pub fn gather_embeddings_f32_le_bytes_into(
        &self,
        lookups: &[PleHeadLookup],
        scratch_raw: &mut Vec<u8>,
        dst_le_bytes: &mut [u8],
    ) -> Result<GgufPleBatchStats, PleError> {
        let row_bytes = self.row_bytes();
        let width = self.row_width();
        let need_raw =
            lookups
                .len()
                .checked_mul(row_bytes)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "GgufNvmePleStore::gather_embeddings_f32_le_bytes_into",
                    detail: "raw scratch byte length overflow".to_owned(),
                })?;
        let need_out = lookups
            .len()
            .checked_mul(width)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| PleError::InvalidShape {
                context: "GgufNvmePleStore::gather_embeddings_f32_le_bytes_into",
                detail: "FP32 output byte length overflow".to_owned(),
            })?;
        if dst_le_bytes.len() != need_out {
            return Err(PleError::InvalidShape {
                context: "GgufNvmePleStore::gather_embeddings_f32_le_bytes_into",
                detail: format!(
                    "expected {need_out} output bytes for {} lookups * {width} f32s, got {}",
                    lookups.len(),
                    dst_le_bytes.len()
                ),
            });
        }
        if scratch_raw.len() < need_raw {
            scratch_raw.resize(need_raw, 0);
        }
        let stats = self.gather_raw_rows_into(lookups, &mut scratch_raw[..need_raw])?;
        match self.format() {
            GgufPleFormat::Q8_0 => {
                dequant_q8_0_rows_to_f32_le_bytes(&scratch_raw[..need_raw], width, dst_le_bytes)?;
            }
            GgufPleFormat::Bf16 | GgufPleFormat::Iq4Nl => {
                let mut row_f32 = vec![0.0f32; width];
                let out_row_bytes = width * size_of::<f32>();
                for i in 0..lookups.len() {
                    self.format().dequant_row_f32(
                        &scratch_raw[i * row_bytes..(i + 1) * row_bytes],
                        &mut row_f32,
                    )?;
                    let dst_row = &mut dst_le_bytes[i * out_row_bytes..(i + 1) * out_row_bytes];
                    for (c, &val) in row_f32.iter().enumerate() {
                        dst_row[c * size_of::<f32>()..(c + 1) * size_of::<f32>()]
                            .copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }
        Ok(stats)
    }

    /// Launch non-blocking cross-chunk async read-ahead for chunk `k + 1` while
    /// chunk `k` runs on GPU, substituting [`PleHashSpec::effective_image_token_id`]
    /// at any vision embedding positions.
    pub fn prefetch_chunk_readahead(
        &self,
        hash_spec: &PleHashSpec,
        token_context: &[i64],
        input_ids: &[u32],
        vision_positions: Option<&[bool]>,
    ) -> Result<GgufPleReadaheadTicket, PleError> {
        let effective_token_ids = match vision_positions {
            Some(mask) => hash_spec.substitute_vision_tokens(input_ids, mask)?,
            None => input_ids.to_vec(),
        };
        let mut post_token_context = token_context.to_vec();
        let lookups = hash_spec.hash_tokens(&effective_token_ids, &mut post_token_context)?;

        let mut seen = HashMap::with_capacity(lookups.len());
        let mut unique_rows = Vec::with_capacity(lookups.len());
        for lk in lookups {
            let row = lk.global_row as u64;
            if row >= self.inner.tensor.total_rows {
                return Err(PleError::InvalidShape {
                    context: "GgufNvmePleStore::prefetch_chunk_readahead",
                    detail: format!(
                        "global_row {row} out of bounds 0..{}",
                        self.inner.tensor.total_rows
                    ),
                });
            }
            if seen.insert(row, ()).is_none() {
                unique_rows.push(row);
            }
        }

        let state = Arc::new(GgufPrefetchState {
            done: Mutex::new(false),
            cv: Condvar::new(),
            canceled: AtomicBool::new(false),
            result: Mutex::new(None),
        });
        let task = GgufPrefetchTask {
            unique_rows,
            state: Arc::clone(&state),
        };
        {
            let mut st = self
                .prefetch_queue
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.tasks.push_back(task);
        }
        self.prefetch_queue.cv.notify_one();

        let fingerprint = fingerprint_chunk_readahead(token_context, &effective_token_ids);
        Ok(GgufPleReadaheadTicket {
            pre_token_context: token_context.to_vec(),
            post_token_context,
            effective_token_ids,
            fingerprint,
            state,
        })
    }

    /// Raw payload bytes currently resident in the host Clock-LRU cache.
    pub fn host_cache_resident_bytes(&self) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident_payload_bytes()
    }

    /// Estimated host-RAM byte budget currently allocated for the Clock-LRU cache.
    pub fn host_cache_budget_bytes(&self) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .estimated_bytes()
    }

    /// Maximum cached rows derived from `host_cache_bytes` and `row_bytes`.
    pub fn host_cache_capacity(&self) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capacity()
    }

    /// Number of currently cached raw rows.
    pub fn host_cache_len(&self) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Snapshot current host Clock-LRU hit/miss/eviction counters.
    pub fn host_cache_stats(&self) -> EngramCacheStats {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    /// Non-destructively evict resident rows in Clock second-chance order to free
    /// at least `bytes_to_free` raw payload bytes (for `MacOsMemoryPressure::Warn`).
    pub fn shed_host_cache_bytes(&self, bytes_to_free: usize) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evict_bytes(bytes_to_free)
    }

    /// Dynamically shrink the host Clock-LRU capacity to fit within `max_bytes`,
    /// releasing backing storage (for `MacOsMemoryPressure::Critical`).
    pub fn shrink_host_cache_to_bytes(&self, max_bytes: usize) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shrink_to_bytes(max_bytes)
    }

    /// Evict all resident entries while retaining allocated storage.
    pub fn clear_host_cache(&self) {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

impl Drop for GgufNvmePleStore {
    fn drop(&mut self) {
        {
            let mut st = self
                .prefetch_queue
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.closed = true;
        }
        self.prefetch_queue.cv.notify_all();
        for handle in self.prefetch_workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl PleTableSource for GgufNvmePleStore {
    fn row_width(&self) -> usize {
        self.row_width()
    }

    fn row_count(&self) -> Option<usize> {
        usize::try_from(self.inner.tensor.total_rows).ok()
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        let row_bytes = self.row_bytes();
        let mut stack_buf = [0u8; 256];
        let mut heap_buf;
        let raw: &mut [u8] = if row_bytes <= stack_buf.len() {
            &mut stack_buf[..row_bytes]
        } else {
            heap_buf = vec![0u8; row_bytes];
            &mut heap_buf
        };
        let _ = self.gather_raw_rows_into(&[lookup], raw)?;
        self.format().dequant_row_f32(raw, dst)
    }
}

impl PleTableSource for Arc<GgufNvmePleStore> {
    fn row_width(&self) -> usize {
        (**self).row_width()
    }

    fn row_count(&self) -> Option<usize> {
        (**self).row_count()
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        (**self).read_lookup_f32(lookup, dst)
    }
}

/// Unified cross-chunk read-ahead handle across [`PleTableBackend`] implementations.
#[derive(Debug)]
pub enum PleBackendReadaheadTicket {
    Safetensors(PleReadaheadTicket),
    Gguf(GgufPleReadaheadTicket),
}

impl PleBackendReadaheadTicket {
    /// Cancel any in-flight background NVMe read-ahead.
    pub fn cancel(self) {
        match self {
            Self::Safetensors(t) => t.cancel(),
            Self::Gguf(t) => t.cancel(),
        }
    }
}

/// Unified PLE table storage backend separating SafeTensors mmap/packed tables
/// from GGUF NVMe-streamed tables (`per_layer_token_embd.weight` in `BF16`,
/// `Q8_0`, or `IQ4_NL`).
#[derive(Debug)]
pub enum PleTableBackend {
    /// Existing SafeTensors `PleMmapTable` + optional single-`pread` packed cache
    /// + `PleRowCache` (preserves `Qwen4-35B-A3B` SafeTensors behavior bit-for-bit).
    SafetensorsMmap {
        row_cache: Arc<Mutex<PleRowCache<PackedPleTable<PleMmapTable>>>>,
    },
    /// External NVMe GGUF PLE shard (`BF16`, `Q8_0`, or `IQ4_NL`) read via
    /// `QD = 16` per-worker-`fd` `F_NOCACHE` `pread` + byte-budgeted host
    /// `RawEngramClockCache`. Never maps the PLE shard into GPU UMA.
    GgufNvme(Arc<GgufNvmePleStore>),
}

impl PleTableBackend {
    /// Wrap an existing SafeTensors [`PleRowCache`] without altering behavior.
    pub fn from_safetensors(
        row_cache: Arc<Mutex<PleRowCache<PackedPleTable<PleMmapTable>>>>,
    ) -> Self {
        Self::SafetensorsMmap { row_cache }
    }

    /// Open a GGUF NVMe-streamed PLE backend (`BF16`, `Q8_0`, or `IQ4_NL`).
    pub fn open_gguf(
        tensor: GgufPleTensor,
        host_cache_bytes: usize,
        pread_threads: usize,
    ) -> Result<Self, PleError> {
        Ok(Self::GgufNvme(Arc::new(GgufNvmePleStore::open(
            tensor,
            host_cache_bytes,
            pread_threads,
        )?)))
    }

    /// Open a GGUF NVMe-streamed `IQ4_NL` PLE backend.
    pub fn open_gguf_iq4_nl(
        tensor: GgufPleTensor,
        host_cache_bytes: usize,
        pread_threads: usize,
    ) -> Result<Self, PleError> {
        if tensor.format != GgufPleFormat::Iq4Nl {
            return Err(PleError::InvalidShape {
                context: "PleTableBackend::open_gguf_iq4_nl",
                detail: format!("expected iq4_nl PLE tensor, found {}", tensor.format),
            });
        }
        Self::open_gguf(tensor, host_cache_bytes, pread_threads)
    }

    /// Whether this backend streams rows from an external GGUF PLE shard.
    pub const fn is_gguf(&self) -> bool {
        matches!(self, Self::GgufNvme(_))
    }

    /// Whether this backend streams compressed `IQ4_NL` rows from a GGUF shard.
    pub fn is_gguf_iq4_nl(&self) -> bool {
        self.gguf_format() == Some(GgufPleFormat::Iq4Nl)
    }

    /// Active GGUF PLE format (`Some(...)` for `GgufNvme`, `None` for `SafetensorsMmap`).
    pub fn gguf_format(&self) -> Option<GgufPleFormat> {
        match self {
            Self::GgufNvme(store) => Some(store.format()),
            Self::SafetensorsMmap { .. } => None,
        }
    }

    /// Borrow the underlying GGUF NVMe PLE store when active.
    pub fn as_gguf(&self) -> Option<&Arc<GgufNvmePleStore>> {
        match self {
            Self::GgufNvme(store) => Some(store),
            Self::SafetensorsMmap { .. } => None,
        }
    }

    /// Borrow the underlying GGUF store when backed specifically by `IQ4_NL`.
    pub fn as_gguf_iq4_nl(&self) -> Option<&Arc<GgufNvmePleStore>> {
        match self {
            Self::GgufNvme(store) if store.format() == GgufPleFormat::Iq4Nl => Some(store),
            _ => None,
        }
    }

    /// Per-head embedding width (`ple_head_dim`).
    pub fn row_width(&self) -> usize {
        match self {
            Self::SafetensorsMmap { row_cache } => row_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .source()
                .row_width(),
            Self::GgufNvme(store) => store.row_width(),
        }
    }

    /// Encoded on-disk byte width per row (`Some(row_bytes)` for `GgufNvme`,
    /// `None` for `SafetensorsMmap`).
    pub fn raw_row_bytes(&self) -> Option<usize> {
        match self {
            Self::GgufNvme(store) => Some(store.row_bytes()),
            Self::SafetensorsMmap { .. } => None,
        }
    }

    /// Compressed `IQ4_NL` byte width per row (`Some(...)` when `GgufNvme` with
    /// `IQ4_NL`, `None` otherwise).
    pub fn raw_iq4_nl_row_bytes(&self) -> Option<usize> {
        self.as_gguf_iq4_nl().map(|store| store.row_bytes())
    }

    /// Gather raw encoded PLE rows (`lookups.len() * row_bytes`) when backed by
    /// `GgufNvme`.
    pub fn gather_raw_rows_into(
        &self,
        lookups: &[PleHeadLookup],
        dst_raw_bytes: &mut [u8],
    ) -> Result<GgufPleBatchStats, PleError> {
        match self {
            Self::GgufNvme(store) => store.gather_raw_rows_into(lookups, dst_raw_bytes),
            Self::SafetensorsMmap { .. } => Err(PleError::InvalidState(
                "gather_raw_rows_into requires PleTableBackend::GgufNvme".to_owned(),
            )),
        }
    }

    /// Gather compressed `IQ4_NL` rows (`lookups.len() * row_bytes`) when backed
    /// by an `IQ4_NL` GGUF PLE store.
    pub fn gather_raw_iq4_nl_into(
        &self,
        lookups: &[PleHeadLookup],
        dst_raw_bytes: &mut [u8],
    ) -> Result<GgufPleBatchStats, PleError> {
        match self {
            Self::GgufNvme(store) => store.gather_raw_iq4_nl_into(lookups, dst_raw_bytes),
            Self::SafetensorsMmap { .. } => Err(PleError::InvalidState(
                "gather_raw_iq4_nl_into requires PleTableBackend::GgufNvme(Iq4Nl)".to_owned(),
            )),
        }
    }

    /// Gather FP32 embeddings `[tokens, ngram_heads * ple_head_dim]` across either backend.
    pub fn gather_embeddings_f32(
        &self,
        tokens: usize,
        ngram_heads: usize,
        lookups: &[PleHeadLookup],
    ) -> Result<Vec<f32>, PleError> {
        match self {
            Self::SafetensorsMmap { row_cache } => row_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .gather_embeddings(tokens, ngram_heads, lookups),
            Self::GgufNvme(store) => store.gather_embeddings_f32(tokens, ngram_heads, lookups),
        }
    }

    /// Launch cross-chunk async read-ahead across either backend with
    /// [`PleHashSpec::effective_image_token_id`] vision-position substitution.
    pub fn prefetch_chunk_readahead(
        &self,
        hash_spec: &PleHashSpec,
        token_context: &[i64],
        input_ids: &[u32],
        vision_positions: Option<&[bool]>,
    ) -> Result<PleBackendReadaheadTicket, PleError> {
        match self {
            Self::SafetensorsMmap { row_cache } => {
                let ticket = row_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .prefetch_chunk_readahead_with_vision_mask(
                        hash_spec,
                        token_context,
                        input_ids,
                        vision_positions,
                    )?;
                Ok(PleBackendReadaheadTicket::Safetensors(ticket))
            }
            Self::GgufNvme(store) => Ok(PleBackendReadaheadTicket::Gguf(
                store.prefetch_chunk_readahead(
                    hash_spec,
                    token_context,
                    input_ids,
                    vision_positions,
                )?,
            )),
        }
    }

    /// Resident host-RAM cache bytes (reported into `HotCacheStats`).
    pub fn host_cache_resident_bytes(&self) -> usize {
        match self {
            Self::SafetensorsMmap { row_cache } => row_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .host_cache_resident_bytes(),
            Self::GgufNvme(store) => store.host_cache_resident_bytes(),
        }
    }

    /// Configured host-RAM Clock-LRU byte budget.
    pub fn host_cache_budget_bytes(&self) -> usize {
        match self {
            Self::SafetensorsMmap { row_cache } => row_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .host_cache_budget_bytes(),
            Self::GgufNvme(store) => store.host_cache_budget_bytes(),
        }
    }

    /// Evict at least `bytes_to_free` host-cache payload bytes under memory pressure.
    pub fn shed_host_cache_bytes(&self, bytes_to_free: usize) -> usize {
        match self {
            Self::SafetensorsMmap { row_cache } => {
                let mut guard = row_cache.lock().unwrap_or_else(|e| e.into_inner());
                let before = guard.host_cache_resident_bytes();
                if bytes_to_free > 0 && before > 0 {
                    guard.clear_host_cache();
                    before
                } else {
                    0
                }
            }
            Self::GgufNvme(store) => store.shed_host_cache_bytes(bytes_to_free),
        }
    }

    /// Shrink host Clock-LRU capacity to `max_bytes` under critical memory pressure.
    pub fn shrink_host_cache_to_bytes(&self, max_bytes: usize) -> usize {
        match self {
            Self::SafetensorsMmap { row_cache } => {
                let mut guard = row_cache.lock().unwrap_or_else(|e| e.into_inner());
                let before = guard.host_cache_resident_bytes();
                if before > max_bytes {
                    guard.clear_host_cache();
                    before
                } else {
                    0
                }
            }
            Self::GgufNvme(store) => store.shrink_host_cache_to_bytes(max_bytes),
        }
    }

    /// Evict all host-cached PLE rows.
    pub fn clear_host_cache(&self) {
        match self {
            Self::SafetensorsMmap { row_cache } => {
                row_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear_host_cache();
            }
            Self::GgufNvme(store) => store.clear_host_cache(),
        }
    }
}

// ---------------------------------------------------------------------------
// Metal GPU encoder helpers for PLE residual block
// ---------------------------------------------------------------------------

/// Uploaded Metal GPU weights for one PLE layer's dense projections, norms, and
/// dilated depthwise Conv1d.
///
/// All three norm buffers hold pre-shifted one-centered FP32 weights (`1.0 + w`).
pub struct PleGpuWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub rms_norm_eps: f32,
    pub key_proj: GpuLinearWeight,
    pub value_proj: GpuLinearWeight,
    pub norm_key_one_centered: Buffer,
    pub norm_query_one_centered: Buffer,
    pub norm_conv_one_centered: Buffer,
    pub conv1d_weight: Buffer,
}

impl fmt::Debug for PleGpuWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleGpuWeights")
            .field("hc_count", &self.hc_count)
            .field("hidden_size", &self.hidden_size)
            .field("ple_embed_dim", &self.ple_embed_dim)
            .field("ple_conv_kernel_size", &self.ple_conv_kernel_size)
            .field("ngram_size", &self.ngram_size)
            .finish()
    }
}

/// Reusable GPU scratch buffers for [`encode_ple_residual_gpu`].
pub struct PleGpuScratch {
    pub keys_raw: Buffer,
    pub keys_normed: Buffer,
    pub queries_normed: Buffer,
    pub values: Buffer,
    pub gated: Buffer,
    pub normed_conv: Buffer,
    pub linear_activation: Buffer,
    pub linear_row_sums: Buffer,
}

impl fmt::Debug for PleGpuScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleGpuScratch")
            .field("keys_raw_bytes", &self.keys_raw.len())
            .field("values_bytes", &self.values.len())
            .finish()
    }
}

impl PleGpuScratch {
    /// Allocate scratch buffers sized for up to `max_tokens`.
    pub fn new(
        device: &Device,
        max_tokens: usize,
        hc_count: usize,
        hidden_size: usize,
        ple_embed_dim: usize,
    ) -> Result<Self, GpuError> {
        let hc_hidden = hc_count * hidden_size;
        let padded_rows = max_tokens.next_multiple_of(64);
        let padded_k = ple_embed_dim.next_multiple_of(64);
        let groups = ple_embed_dim.div_ceil(64).max(1);
        let row_sums_bytes = (max_tokens * groups * size_of::<f32>())
            .max(w4a8_scales_bytes(max_tokens, padded_k))
            .max(64);

        Ok(Self {
            keys_raw: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            keys_normed: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            queries_normed: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            values: device.buffer(max_tokens * hidden_size * size_of::<f32>())?,
            gated: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            normed_conv: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            linear_activation: device.buffer(padded_rows * padded_k * size_of::<u16>())?,
            linear_row_sums: device.buffer(row_sums_bytes)?,
        })
    }
}

fn encode_ple_key_value_pair(
    encoder: &Encoder<'_>,
    weights: &PleGpuWeights,
    tokens: usize,
    ple_embeddings: &Buffer,
    scratch: &PleGpuScratch,
) -> Result<(), PleError> {
    if let (GpuLinearWeight::PlanarBf16(kp), GpuLinearWeight::PlanarBf16(vp)) =
        (&weights.key_proj, &weights.value_proj)
    {
        if kp.in_features == vp.in_features {
            let in_features = kp.in_features;
            if tokens == 1
                && ple_embeddings.gpu_address().is_multiple_of(16)
                && encoder
                    .device()
                    .max_threads_per_threadgroup(BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL)
                    .is_some()
            {
                let _ = encode_bf16_planar_sibling_gemv_r1_f32(
                    encoder,
                    in_features,
                    ple_embeddings,
                    &[
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarBf16(kp),
                            &scratch.keys_raw,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarBf16(vp),
                            &scratch.values,
                        ),
                    ],
                )?;
                return Ok(());
            }
            if (2..=32).contains(&tokens)
                && encoder
                    .device()
                    .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                    .is_some()
            {
                let (sched, req_kernel) =
                    bf16_planar_sibling_m16_schedule_and_kernel(tokens, in_features);
                if encoder
                    .device()
                    .max_threads_per_threadgroup(req_kernel)
                    .is_some()
                    && scratch.linear_activation.len()
                        >= q4_tensor_padded_rows(tokens) * in_features * size_of::<u16>()
                {
                    let x_raw_f16 = encode_f32_to_f16_into(
                        encoder,
                        ple_embeddings,
                        &scratch.linear_activation,
                        tokens,
                        in_features,
                    )?;
                    let _ = encode_planar_siblings_f16a_m16_typed(
                        encoder,
                        &x_raw_f16,
                        &[
                            PlanarSiblingLeg::contiguous(
                                PlanarSiblingWeight::PlanarBf16(kp),
                                &scratch.keys_raw,
                            ),
                            PlanarSiblingLeg::contiguous(
                                PlanarSiblingWeight::PlanarBf16(vp),
                                &scratch.values,
                            ),
                        ],
                        false,
                        sched,
                    )?;
                    return Ok(());
                }
            }
            if tokens > 32 {
                let padded_rows = tokens.div_ceil(64) * 64;
                let needed_act_bytes = padded_rows * in_features * size_of::<u16>();
                if scratch.linear_activation.len() >= needed_act_bytes {
                    let req_bf16 = if tokens <= 64 {
                        PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL
                    } else {
                        PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL
                    };
                    if encoder
                        .device()
                        .max_threads_per_threadgroup(F32_TO_BF16_KERNEL)
                        .is_some()
                        && encoder
                            .device()
                            .max_threads_per_threadgroup(req_bf16)
                            .is_some()
                    {
                        let x_raw_bf16 = encode_f32_to_bf16_into(
                            encoder,
                            ple_embeddings,
                            &scratch.linear_activation,
                            tokens,
                            in_features,
                        )?;
                        let _ = encode_planar_siblings_bf16a_typed(
                            encoder,
                            &x_raw_bf16,
                            &[
                                PlanarSiblingLeg::contiguous(
                                    PlanarSiblingWeight::PlanarBf16(kp),
                                    &scratch.keys_raw,
                                ),
                                PlanarSiblingLeg::contiguous(
                                    PlanarSiblingWeight::PlanarBf16(vp),
                                    &scratch.values,
                                ),
                            ],
                            false,
                        )?;
                        return Ok(());
                    }
                    let req_f16 = if tokens <= 64 {
                        PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL
                    } else {
                        PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL
                    };
                    if encoder
                        .device()
                        .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                        .is_some()
                        && encoder
                            .device()
                            .max_threads_per_threadgroup(req_f16)
                            .is_some()
                    {
                        let x_raw_f16 = encode_f32_to_f16_into(
                            encoder,
                            ple_embeddings,
                            &scratch.linear_activation,
                            tokens,
                            in_features,
                        )?;
                        let _ = encode_planar_siblings_f16a_typed(
                            encoder,
                            &x_raw_f16,
                            &[
                                PlanarSiblingLeg::contiguous(
                                    PlanarSiblingWeight::PlanarBf16(kp),
                                    &scratch.keys_raw,
                                ),
                                PlanarSiblingLeg::contiguous(
                                    PlanarSiblingWeight::PlanarBf16(vp),
                                    &scratch.values,
                                ),
                            ],
                            false,
                        )?;
                        return Ok(());
                    }
                }
            }
        }
    }

    if (2..=32).contains(&tokens)
        && encoder
            .device()
            .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_R8_KERNEL)
            .is_some()
        && encoder
            .device()
            .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_M16_KERNEL)
            .is_some()
        && encoder
            .device()
            .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
            .is_some()
    {
        if let (
            GpuLinearWeight::Bf16 {
                out_features: key_out,
                in_features: key_in,
                weight: key_w,
            },
            GpuLinearWeight::Bf16 {
                out_features: val_out,
                in_features: val_in,
                weight: val_w,
            },
        ) = (&weights.key_proj, &weights.value_proj)
        {
            if *key_in == *val_in
                && *key_in >= 512
                && scratch.linear_activation.len()
                    >= q4_tensor_padded_rows(tokens) * *key_in * size_of::<u16>()
            {
                let need_keys_bytes = tokens
                    .checked_mul(*key_out)
                    .and_then(|n| n.checked_mul(size_of::<f32>()))
                    .ok_or_else(|| PleError::InvalidShape {
                        context: "encode_ple_key_value_pair",
                        detail: format!(
                            "keys_raw byte size overflow (tokens={tokens}, key_out={key_out})"
                        ),
                    })?;
                if scratch.keys_raw.len() < need_keys_bytes {
                    return Err(PleError::InvalidShape {
                        context: "encode_ple_key_value_pair",
                        detail: format!(
                            "scratch.keys_raw len {} < required {need_keys_bytes}",
                            scratch.keys_raw.len()
                        ),
                    });
                }
                let need_values_bytes = tokens
                    .checked_mul(*val_out)
                    .and_then(|n| n.checked_mul(size_of::<f32>()))
                    .ok_or_else(|| PleError::InvalidShape {
                        context: "encode_ple_key_value_pair",
                        detail: format!(
                            "values byte size overflow (tokens={tokens}, val_out={val_out})"
                        ),
                    })?;
                if scratch.values.len() < need_values_bytes {
                    return Err(PleError::InvalidShape {
                        context: "encode_ple_key_value_pair",
                        detail: format!(
                            "scratch.values len {} < required {need_values_bytes}",
                            scratch.values.len()
                        ),
                    });
                }
                let x_raw_f16 = encode_f32_to_f16_into(
                    encoder,
                    ple_embeddings,
                    &scratch.linear_activation,
                    tokens,
                    *key_in,
                )?;
                encoder.with_concurrent(|| {
                    encode_bf16_f16a_matmul_tensor_f16(
                        encoder,
                        tokens,
                        *key_out,
                        *key_in,
                        x_raw_f16.buf(),
                        key_w,
                        &scratch.keys_raw,
                    )?;
                    encode_bf16_f16a_matmul_tensor_f16(
                        encoder,
                        tokens,
                        *val_out,
                        *val_in,
                        x_raw_f16.buf(),
                        val_w,
                        &scratch.values,
                    )
                })?;
                return Ok(());
            }
        }
    }

    encode_gpu_linear_pair(
        encoder,
        tokens,
        ple_embeddings,
        &weights.key_proj,
        &scratch.keys_raw,
        &weights.value_proj,
        &scratch.values,
        Some(&scratch.linear_activation),
        Some(&scratch.linear_row_sums),
    )?;
    Ok(())
}

/// Encode the complete PLE residual block onto `encoder`, updating `conv_state`
/// in place. `hyper_out` may alias `hyper_in`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_residual_gpu(
    encoder: &Encoder<'_>,
    weights: &PleGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    ple_embeddings: &Buffer,
    conv_state: &Buffer,
    hyper_out: &Buffer,
    scratch: &PleGpuScratch,
) -> Result<(), PleError> {
    encode_ple_key_value_pair(encoder, weights, tokens, ple_embeddings, scratch)?;

    let norm_shape = GroupedRmsNormShape::new(
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.keys_raw,
        &weights.norm_key_one_centered,
        &scratch.keys_normed,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        hyper_in,
        &weights.norm_query_one_centered,
        &scratch.queries_normed,
    )?;

    let gate_shape =
        GatedBroadcastMulShape::new(tokens, weights.hc_count, weights.hidden_size, PLE_GATE_EPS)?;
    encode_gated_broadcast_mul(
        encoder,
        gate_shape,
        &scratch.keys_normed,
        &scratch.queries_normed,
        &scratch.values,
        &scratch.gated,
    )?;

    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.gated,
        &weights.norm_conv_one_centered,
        &scratch.normed_conv,
    )?;

    let conv_shape = DilatedConvShape::new(
        tokens,
        weights.hc_count * weights.hidden_size,
        weights.ple_conv_kernel_size,
        weights.ngram_size,
    )?;
    encode_dilated_conv1d_silu_add(
        encoder,
        conv_shape,
        &scratch.normed_conv,
        &weights.conv1d_weight,
        conv_state,
        hyper_in,
        &scratch.gated,
        hyper_out,
    )?;
    Ok(())
}

/// Like [`encode_ple_residual_gpu`], executing the key/value projections,
/// grouped RMSNorms, and broadcast gate **once** across all `tokens`, while
/// segmenting only the stateful `encode_dilated_conv1d_silu_add` recurrence at
/// strictly ascending `boundary_ends` (`1 <= b <= tokens`) and invoking
/// `on_boundary(boundary_end, encoder, conv_state)` at each boundary (`S7a`).
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_residual_gpu_segmented<F>(
    encoder: &Encoder<'_>,
    weights: &PleGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    ple_embeddings: &Buffer,
    conv_state: &Buffer,
    hyper_out: &Buffer,
    scratch: &PleGpuScratch,
    boundary_ends: &[usize],
    mut on_boundary: F,
) -> Result<(), PleError>
where
    F: FnMut(usize, &Encoder<'_>, &Buffer) -> Result<(), PleError>,
{
    if boundary_ends.is_empty() {
        return encode_ple_residual_gpu(
            encoder,
            weights,
            tokens,
            hyper_in,
            ple_embeddings,
            conv_state,
            hyper_out,
            scratch,
        );
    }
    let mut prev_end = 0usize;
    for &b in boundary_ends {
        if b <= prev_end || b > tokens {
            return Err(PleError::InvalidShape {
                context: "encode_ple_residual_gpu_segmented",
                detail: format!("boundary_end {b} must be strictly ascending within 1..={tokens}"),
            });
        }
        prev_end = b;
    }

    encode_ple_key_value_pair(encoder, weights, tokens, ple_embeddings, scratch)?;

    let norm_shape = GroupedRmsNormShape::new(
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.keys_raw,
        &weights.norm_key_one_centered,
        &scratch.keys_normed,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        hyper_in,
        &weights.norm_query_one_centered,
        &scratch.queries_normed,
    )?;

    let gate_shape =
        GatedBroadcastMulShape::new(tokens, weights.hc_count, weights.hidden_size, PLE_GATE_EPS)?;
    encode_gated_broadcast_mul(
        encoder,
        gate_shape,
        &scratch.keys_normed,
        &scratch.queries_normed,
        &scratch.values,
        &scratch.gated,
    )?;

    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.gated,
        &weights.norm_conv_one_centered,
        &scratch.normed_conv,
    )?;

    let hc_channels = weights.hc_count * weights.hidden_size;
    let hc_row_bytes = hc_channels * std::mem::size_of::<f32>();
    let device = encoder.device();
    let mut seg_start = 0usize;
    for &b in boundary_ends {
        let seg_rows = b - seg_start;
        let byte_off = seg_start * hc_row_bytes;
        let byte_len = seg_rows * hc_row_bytes;
        let nc_v = device.buffer_view(&scratch.normed_conv, byte_off, byte_len)?;
        let hin_v = device.buffer_view(hyper_in, byte_off, byte_len)?;
        let gate_v = device.buffer_view(&scratch.gated, byte_off, byte_len)?;
        let hout_v = device.buffer_view(hyper_out, byte_off, byte_len)?;
        let conv_shape = DilatedConvShape::new(
            seg_rows,
            hc_channels,
            weights.ple_conv_kernel_size,
            weights.ngram_size,
        )?;
        encode_dilated_conv1d_silu_add(
            encoder,
            conv_shape,
            &nc_v,
            &weights.conv1d_weight,
            conv_state,
            &hin_v,
            &gate_v,
            &hout_v,
        )?;
        on_boundary(b, encoder, conv_state)?;
        seg_start = b;
    }
    if seg_start < tokens {
        let seg_rows = tokens - seg_start;
        let byte_off = seg_start * hc_row_bytes;
        let byte_len = seg_rows * hc_row_bytes;
        let nc_v = device.buffer_view(&scratch.normed_conv, byte_off, byte_len)?;
        let hin_v = device.buffer_view(hyper_in, byte_off, byte_len)?;
        let gate_v = device.buffer_view(&scratch.gated, byte_off, byte_len)?;
        let hout_v = device.buffer_view(hyper_out, byte_off, byte_len)?;
        let conv_shape = DilatedConvShape::new(
            seg_rows,
            hc_channels,
            weights.ple_conv_kernel_size,
            weights.ngram_size,
        )?;
        encode_dilated_conv1d_silu_add(
            encoder,
            conv_shape,
            &nc_v,
            &weights.conv1d_weight,
            conv_state,
            &hin_v,
            &gate_v,
            &hout_v,
        )?;
    }
    Ok(())
}

/// Non-mutating tree variant of [`encode_ple_residual_gpu`] for speculative tree
/// verification. Uses precomputed `[tokens, kernel_size]` gather indices `conv_idx`
/// and leaves `conv_state` untouched (accepted path compaction updates `conv_state`).
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_residual_tree_gpu(
    encoder: &Encoder<'_>,
    weights: &PleGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    ple_embeddings: &Buffer,
    conv_state: &Buffer,
    conv_idx: &Buffer,
    hyper_out: &Buffer,
    scratch: &PleGpuScratch,
) -> Result<(), PleError> {
    encode_ple_key_value_pair(encoder, weights, tokens, ple_embeddings, scratch)?;

    let norm_shape = GroupedRmsNormShape::new(
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.keys_raw,
        &weights.norm_key_one_centered,
        &scratch.keys_normed,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        hyper_in,
        &weights.norm_query_one_centered,
        &scratch.queries_normed,
    )?;

    let gate_shape =
        GatedBroadcastMulShape::new(tokens, weights.hc_count, weights.hidden_size, PLE_GATE_EPS)?;
    encode_gated_broadcast_mul(
        encoder,
        gate_shape,
        &scratch.keys_normed,
        &scratch.queries_normed,
        &scratch.values,
        &scratch.gated,
    )?;

    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.gated,
        &weights.norm_conv_one_centered,
        &scratch.normed_conv,
    )?;

    let conv_shape = DilatedConvShape::new(
        tokens,
        weights.hc_count * weights.hidden_size,
        weights.ple_conv_kernel_size,
        weights.ngram_size,
    )?;
    encode_dilated_conv1d_silu_add_tree(
        encoder,
        conv_shape,
        &scratch.normed_conv,
        &weights.conv1d_weight,
        conv_state,
        hyper_in,
        &scratch.gated,
        conv_idx,
        hyper_out,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Qwen4Config;
    use crate::weights::{f32_to_bf16_rne, Qwen4Weights};
    use serde_json::{json, Map, Value};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("qwen4-ple-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &std::path::Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in entries {
            let end = offset + data.len();
            header.insert(
                (*name).to_owned(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            payload.extend_from_slice(data);
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out).unwrap();
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn tiny_ple_config_json(vocab_base: usize, split_parts: usize) -> String {
        format!(
            r#"{{
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {{
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 128,
                    "max_position_embeddings": 256,
                    "rms_norm_eps": 1e-6,
                    "full_attention_interval": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 16,
                    "linear_value_head_dim": 16,
                    "linear_conv_kernel_dim": 4,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 16,
                    "indexer_budget": 8,
                    "indexer_compress_ratio": 4,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                    "norm_topk_prob": true,
                    "hc_count": 4,
                    "hc_lowrank": 16,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": 32,
                    "ple_conv_kernel_size": 4,
                    "ngram_size": 3,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": {vocab_base},
                    "make_ngram_vocab_size_divisible_by": 4,
                    "split_ngram_parts": {split_parts},
                    "seed": 42,
                    "output_gate_type": "sigmoid",
                    "eos_token_id": [15],
                    "rope_parameters": {{
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.5,
                        "mrope_section": [2, 1, 1],
                        "mrope_interleaved": true
                    }}
                }}
            }}"#
        )
    }

    #[test]
    fn splitmix64_primes_and_multipliers_are_deterministic() {
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(find_nth_prime_after(10, 1), 11);
        assert_eq!(find_nth_prime_after(10, 2), 13);
        assert_eq!(find_nth_prime_after(10, 3), 17);
        assert_eq!(find_nth_prime_after(10, 4), 19);

        let m0 = build_layer_multipliers(248_320, 3, 0, 42);
        let m1 = build_layer_multipliers(248_320, 3, 1, 42);
        assert_eq!(m0.len(), 3);
        assert!(m0.iter().all(|&m| m > 0 && m % 2 == 1));
        assert_ne!(m0, m1);

        // Verify exact consistency with independent computation.
        let half_bound = ((i64::MAX as u64) / 248_320) / 2;
        let expected_0 =
            (2 * (splitmix64(42u64.wrapping_add(SPLITMIX_GAMMA)) % half_bound) + 1) as i64;
        assert_eq!(m0[0], expected_0);
    }

    #[test]
    fn eos_reset_masks_prior_context_but_not_eos_itself() {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        assert_eq!(spec.eos_token_id, 15);
        assert_eq!(spec.ngram_heads, 4);

        // Sequence `[3, 4, 15, 5, 6]`:
        // - token 2 (`15` == EOS) should still see shifted[1]=4, shifted[2]=3!
        // - token 3 (`5`) immediately follows EOS, so shifted[1]=15, shifted[2]=15 (reset!).
        // - token 4 (`6`) sees shifted[1]=5, shifted[2]=15 (reset before EOS!).
        let mut ctx_full = vec![spec.eos_token_id; spec.context_len()];
        let full = spec.hash_tokens(&[3, 4, 15, 5, 6], &mut ctx_full).unwrap();

        let mut ctx_fresh = vec![spec.eos_token_id; spec.context_len()];
        let fresh_after_eos = spec.hash_tokens(&[5, 6], &mut ctx_fresh).unwrap();

        // Tokens 3 and 4 after EOS must hash identically to a brand-new sequence `[5, 6]`.
        assert_eq!(&full[3 * 4..5 * 4], &fresh_after_eos[..]);

        // Meanwhile token 2 (`15`) MUST differ from a fresh `[15]` because it still sees `[3, 4]`.
        let mut ctx_eos_only = vec![spec.eos_token_id; spec.context_len()];
        let fresh_eos = spec.hash_tokens(&[15], &mut ctx_eos_only).unwrap();
        assert_ne!(&full[2 * 4..3 * 4], &fresh_eos[..]);

        // Step-by-step single-token hashing must match full-sequence hashing identically.
        let mut ctx_step = vec![spec.eos_token_id; spec.context_len()];
        let mut stepped = Vec::new();
        for &tok in &[3u32, 4, 15, 5, 6] {
            stepped.extend(spec.hash_tokens(&[tok], &mut ctx_step).unwrap());
        }
        assert_eq!(full, stepped);
        assert_eq!(ctx_full, ctx_step);
    }

    #[test]
    fn mmap_lookup_matches_across_sharded_per_head_and_single_flat() {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        let head_dim = spec.ple_head_dim;
        let total_rows = spec.padded_vocab_size;

        // Build deterministic BF16 rows so all 3 physical layouts carry identical values.
        let mut expected_rows = vec![0.0f32; total_rows * head_dim];
        let mut bf16_bytes = Vec::with_capacity(total_rows * head_dim * 2);
        for r in 0..total_rows {
            for d in 0..head_dim {
                let val = ((r * 13 + d * 7) % 97) as f32 * 0.03125 - 1.5;
                let bits = f32_to_bf16_rne(val);
                expected_rows[r * head_dim + d] = crate::weights::bf16_to_f32(bits);
                bf16_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let tokens = [3u32, 7, 15, 9, 11, 2];

        // 1. SingleFlat
        let dir_single = temp_dir("single");
        fs::write(dir_single.join("config.json"), tiny_ple_config_json(11, 1)).unwrap();
        write_safetensors(
            &dir_single.join("model.safetensors"),
            &[(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                "BF16",
                vec![total_rows, head_dim],
                bf16_bytes.clone(),
            )],
        );
        let w_single = Qwen4Weights::open(&dir_single).unwrap();
        let t_single = w_single.open_ple_table(1).unwrap();
        assert_eq!(t_single.layout(), PleMmapLayout::SingleFlat);

        // 2. ShardedFlat (2 shards)
        let dir_sharded = temp_dir("sharded");
        fs::write(dir_sharded.join("config.json"), tiny_ple_config_json(11, 2)).unwrap();
        let half = total_rows / 2;
        let split_byte = half * head_dim * 2;
        write_safetensors(
            &dir_sharded.join("model.safetensors"),
            &[
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
                    "BF16",
                    vec![half, head_dim],
                    bf16_bytes[..split_byte].to_vec(),
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight",
                    "BF16",
                    vec![total_rows - half, head_dim],
                    bf16_bytes[split_byte..].to_vec(),
                ),
            ],
        );
        let w_sharded = Qwen4Weights::open(&dir_sharded).unwrap();
        let t_sharded = w_sharded.open_ple_table(1).unwrap();
        assert_eq!(
            t_sharded.layout(),
            PleMmapLayout::ShardedFlat { shard_count: 2 }
        );

        // 3. PerHead (4 heads)
        let dir_per_head = temp_dir("perhead");
        fs::write(
            dir_per_head.join("config.json"),
            tiny_ple_config_json(11, 2),
        )
        .unwrap();
        let mut head_entries = Vec::new();
        for h in 0..spec.ngram_heads {
            let start_row = spec.head_offsets[h] as usize;
            let count = spec.head_vocab_sizes[h] as usize;
            let b0 = start_row * head_dim * 2;
            let b1 = (start_row + count) * head_dim * 2;
            head_entries.push((
                format!(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.{h}.weight"
                ),
                "BF16",
                vec![count, head_dim],
                bf16_bytes[b0..b1].to_vec(),
            ));
        }
        let head_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = head_entries
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&dir_per_head.join("model.safetensors"), &head_refs);
        let w_per_head = Qwen4Weights::open(&dir_per_head).unwrap();
        let t_per_head = w_per_head.open_ple_table(1).unwrap();
        assert_eq!(
            t_per_head.layout(),
            PleMmapLayout::PerHead {
                head_count: spec.ngram_heads
            }
        );

        let mut ctx = vec![spec.eos_token_id; spec.context_len()];
        let lookups = spec.hash_tokens(&tokens, &mut ctx).unwrap();

        let mut c_single = PleRowCache::new(t_single, 16);
        let mut c_sharded = PleRowCache::new(t_sharded, 16);
        let mut c_per_head = PleRowCache::new(t_per_head, 16);

        let e_single = c_single
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();
        let e_sharded = c_sharded
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();
        let e_per_head = c_per_head
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();

        assert_eq!(e_single, e_sharded);
        assert_eq!(e_single, e_per_head);

        // Repeat lookup exercises bounded LRU cache hits.
        let prev_hits = c_single.hits();
        let _ = c_single
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();
        assert!(c_single.hits() > prev_hits);

        let _ = fs::remove_dir_all(&dir_single);
        let _ = fs::remove_dir_all(&dir_sharded);
        let _ = fs::remove_dir_all(&dir_per_head);
    }

    #[test]
    fn cpu_prefill_vs_token_by_token_decode_and_state_codec() {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        let hc_count = cfg.text.hc_count;
        let hidden_size = cfg.text.hidden_size;
        let hc_hidden = hc_count * hidden_size;
        let ple_embed_dim = cfg.text.ple_embed_dim;
        let kernel = cfg.text.ple_conv_kernel_size;

        let table = InMemoryPleTable::new(
            spec.padded_vocab_size,
            spec.ple_head_dim,
            det_vec(spec.padded_vocab_size * spec.ple_head_dim, 301, 0.4),
        )
        .unwrap();
        let weights = PleCpuWeights {
            hc_count,
            hidden_size,
            ple_embed_dim,
            ple_conv_kernel_size: kernel,
            ngram_size: cfg.text.ngram_size,
            rms_norm_eps: cfg.text.rms_norm_eps,
            key_proj: det_vec(hc_hidden * ple_embed_dim, 302, 0.15),
            value_proj: det_vec(hidden_size * ple_embed_dim, 303, 0.15),
            norm_key: det_vec(hc_hidden, 304, 0.2),
            norm_query: det_vec(hc_hidden, 305, 0.2),
            norm_conv: det_vec(hc_hidden, 306, 0.2),
            conv1d_weight: det_vec(hc_hidden * kernel, 307, 0.25),
        };

        // 13 tokens (> state_len = (4-1)*3 = 9) including an EOS reset in the middle.
        let tokens = [4u32, 9, 2, 11, 15, 3, 8, 12, 1, 6, 10, 5, 7];
        let hyper_in = det_vec(tokens.len() * hc_hidden, 308, 0.5);

        let mut cache_prefill = PleRowCache::new(table.clone(), 64);
        let mut state_prefill = PleState::new(cfg.text.ngram_size, kernel, hc_hidden, 15).unwrap();
        let out_prefill = ple_forward_cpu(
            &spec,
            &weights,
            &mut cache_prefill,
            &hyper_in,
            &tokens,
            &mut state_prefill,
        )
        .unwrap();

        let mut cache_decode = PleRowCache::new(table, 64);
        let mut state_decode = PleState::new(cfg.text.ngram_size, kernel, hc_hidden, 15).unwrap();
        let mut out_decode = Vec::with_capacity(out_prefill.len());
        let mut mid_snapshot = None;
        for (t, &tok) in tokens.iter().enumerate() {
            if t == 6 {
                mid_snapshot = Some(state_decode.snapshot());
            }
            let slice = &hyper_in[t * hc_hidden..(t + 1) * hc_hidden];
            let step = ple_forward_cpu(
                &spec,
                &weights,
                &mut cache_decode,
                slice,
                &[tok],
                &mut state_decode,
            )
            .unwrap();
            out_decode.extend_from_slice(&step);
        }

        assert!(
            max_abs_diff(&out_prefill, &out_decode) < 1e-5,
            "PLE prefill vs decode diff = {}",
            max_abs_diff(&out_prefill, &out_decode)
        );
        assert_eq!(state_prefill.token_context, state_decode.token_context);
        assert!(max_abs_diff(&state_prefill.conv_state, &state_decode.conv_state) < 1e-5);

        // Snapshot/restore and binary codec roundtrip.
        let encoded = state_prefill.to_bytes();
        let decoded = PleState::from_bytes(&encoded).unwrap();
        assert_eq!(state_prefill, decoded);
        assert!(PleState::from_bytes(&encoded[..10]).is_err());

        let snap = mid_snapshot.unwrap();
        state_decode.restore(&snap).unwrap();
        let mut branch_out = Vec::new();
        for (t, &tok) in tokens.iter().enumerate().skip(6) {
            let slice = &hyper_in[t * hc_hidden..(t + 1) * hc_hidden];
            branch_out.extend(
                ple_forward_cpu(
                    &spec,
                    &weights,
                    &mut cache_decode,
                    slice,
                    &[tok],
                    &mut state_decode,
                )
                .unwrap(),
            );
        }
        assert_eq!(branch_out, out_decode[6 * hc_hidden..]);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_ple_residual_prefill_and_decode() {
        use crate::hc::{
            buffer_from_f32, one_centered_norm_weights, read_buffer_f32, required_hc_kernels,
        };
        use crate::weights::bf16_to_f32;
        use metal::nn::{required_linear_kernels, Device, HardwareTier, WeightFormat};

        let probe = Device::open(&[]).expect("open metal device");
        let tier = HardwareTier::from_device(&probe);
        let mut kernels = required_hc_kernels();
        for k in required_linear_kernels(&[WeightFormat::Bf16], tier, false) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels).expect("open device with ple kernels");

        let tokens = 6;
        let hc_count = 4;
        let hidden_size = 64;
        let hc_hidden = hc_count * hidden_size;
        let ple_embed_dim = 64;
        let kernel = 4;
        let ngram_size = 3;

        let quant_bf16 = |vals: &[f32]| -> (Vec<f32>, Vec<u8>) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            let mut rounded = Vec::with_capacity(vals.len());
            for &v in vals {
                let bits = f32_to_bf16_rne(v);
                bytes.extend_from_slice(&bits.to_le_bytes());
                rounded.push(bf16_to_f32(bits));
            }
            (rounded, bytes)
        };

        let hyper_in = det_vec(tokens * hc_hidden, 401, 0.5);
        // Use BF16-exact input embeddings so BF16 matmul activation conversion
        // does not introduce extra input rounding before RMSNorm amplification.
        let (ple_emb, _) = quant_bf16(&det_vec(tokens * ple_embed_dim, 402, 0.4));
        let (kp_f32, kp_bf16) = quant_bf16(&det_vec(hc_hidden * ple_embed_dim, 403, 0.12));
        let (vp_f32, vp_bf16) = quant_bf16(&det_vec(hidden_size * ple_embed_dim, 404, 0.12));
        let norm_key = det_vec(hc_hidden, 405, 0.2);
        let norm_query = det_vec(hc_hidden, 406, 0.2);
        let norm_conv = det_vec(hc_hidden, 407, 0.2);
        let conv_w = det_vec(hc_hidden * kernel, 408, 0.2);

        let cpu_w = PleCpuWeights {
            hc_count,
            hidden_size,
            ple_embed_dim,
            ple_conv_kernel_size: kernel,
            ngram_size,
            rms_norm_eps: 1e-6,
            key_proj: kp_f32,
            value_proj: vp_f32,
            norm_key: norm_key.clone(),
            norm_query: norm_query.clone(),
            norm_conv: norm_conv.clone(),
            conv1d_weight: conv_w.clone(),
        };
        let mut cpu_state = PleState::new(ngram_size, kernel, hc_hidden, 0).unwrap();
        let cpu_out =
            ple_residual_forward_cpu(&cpu_w, &hyper_in, &ple_emb, tokens, &mut cpu_state).unwrap();

        let gpu_w = PleGpuWeights {
            hc_count,
            hidden_size,
            ple_embed_dim,
            ple_conv_kernel_size: kernel,
            ngram_size,
            rms_norm_eps: 1e-6,
            key_proj: GpuLinearWeight::Bf16 {
                out_features: hc_hidden,
                in_features: ple_embed_dim,
                weight: device.buffer_from_bytes(&kp_bf16).unwrap(),
            },
            value_proj: GpuLinearWeight::Bf16 {
                out_features: hidden_size,
                in_features: ple_embed_dim,
                weight: device.buffer_from_bytes(&vp_bf16).unwrap(),
            },
            norm_key_one_centered: buffer_from_f32(&device, &one_centered_norm_weights(&norm_key))
                .unwrap(),
            norm_query_one_centered: buffer_from_f32(
                &device,
                &one_centered_norm_weights(&norm_query),
            )
            .unwrap(),
            norm_conv_one_centered: buffer_from_f32(
                &device,
                &one_centered_norm_weights(&norm_conv),
            )
            .unwrap(),
            conv1d_weight: buffer_from_f32(&device, &conv_w).unwrap(),
        };
        let scratch =
            PleGpuScratch::new(&device, tokens, hc_count, hidden_size, ple_embed_dim).unwrap();
        let hyper_buf = buffer_from_f32(&device, &hyper_in).unwrap();
        let emb_buf = buffer_from_f32(&device, &ple_emb).unwrap();
        let state_len = (kernel - 1) * ngram_size;
        let state_buf = buffer_from_f32(&device, &vec![0.0f32; state_len * hc_hidden]).unwrap();
        let out_buf = device.buffer(tokens * hc_hidden * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_ple_residual_gpu(
            &enc, &gpu_w, tokens, &hyper_buf, &emb_buf, &state_buf, &out_buf, &scratch,
        )
        .unwrap();
        enc.finish().unwrap();

        let gpu_out = read_buffer_f32(&out_buf, tokens * hc_hidden).unwrap();
        let gpu_state = read_buffer_f32(&state_buf, state_len * hc_hidden).unwrap();
        assert!(
            max_abs_diff(&gpu_out, &cpu_out) < 5e-3,
            "PLE GPU output diff = {}",
            max_abs_diff(&gpu_out, &cpu_out)
        );
        assert!(
            max_abs_diff(&gpu_state, &cpu_state.conv_state) < 5e-3,
            "PLE GPU conv_state diff = {}",
            max_abs_diff(&gpu_state, &cpu_state.conv_state)
        );
    }

    #[test]
    fn parallel_prefetch_deduplicates_misses_and_matches_sync_gather_bit_for_bit() {
        #[derive(Debug)]
        struct CountingTable {
            inner: InMemoryPleTable,
            reads: AtomicUsize,
        }
        impl PleTableSource for CountingTable {
            fn row_width(&self) -> usize {
                self.inner.row_width()
            }
            fn read_lookup_f32(
                &self,
                lookup: PleHeadLookup,
                dst: &mut [f32],
            ) -> Result<(), PleError> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_lookup_f32(lookup, dst)
            }
        }

        let rows = det_vec(64 * 16, 888, 0.5);
        let table_a = InMemoryPleTable::new(64, 16, rows.clone()).unwrap();
        let table_b = CountingTable {
            inner: InMemoryPleTable::new(64, 16, rows).unwrap(),
            reads: AtomicUsize::new(0),
        };
        let mut sync_cache = PleRowCache::new(table_a, 8);
        let mut async_cache = PleRowCache::new(table_b, 8);

        // Include duplicate lookups `(0, 3)` and `(1, 12)` in the same batch.
        let lookups = vec![
            PleHeadLookup {
                head_idx: 0,
                local_row: 3,
                global_row: 3,
            },
            PleHeadLookup {
                head_idx: 1,
                local_row: 12,
                global_row: 12,
            },
            PleHeadLookup {
                head_idx: 0,
                local_row: 3,
                global_row: 3,
            },
            PleHeadLookup {
                head_idx: 1,
                local_row: 12,
                global_row: 12,
            },
        ];

        let sync_emb = sync_cache.gather_embeddings(2, 2, &lookups).unwrap();
        let ticket = async_cache.prefetch_embeddings(2, 2, &lookups).unwrap();
        let mut async_bytes = vec![0u8; sync_emb.len() * 4];
        async_cache
            .finish_prefetch_into_le_bytes(ticket, &mut async_bytes)
            .unwrap();
        let async_emb: Vec<f32> = async_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(sync_emb, async_emb);
        // 4 lookups over 2 unique rows -> only 2 underlying reads!
        assert_eq!(async_cache.source().reads.load(Ordering::Acquire), 2);

        // Second pass hits the LRU with 0 additional underlying reads.
        let ticket2 = async_cache.prefetch_embeddings(2, 2, &lookups).unwrap();
        async_cache
            .finish_prefetch_into_le_bytes(ticket2, &mut async_bytes)
            .unwrap();
        assert_eq!(async_cache.source().reads.load(Ordering::Acquire), 2);
        assert_eq!(async_cache.hits(), 4);
    }

    #[derive(Debug, Clone)]
    struct SyntheticQ4G64PleTable {
        row_count: usize,
        row_width: usize,
        scale_dtype: RowCacheScaleDtype,
        packed: Vec<u8>,
        meta: Vec<u8>,
    }

    impl SyntheticQ4G64PleTable {
        fn new(row_count: usize, row_width: usize, scale_dtype: RowCacheScaleDtype) -> Self {
            assert!(row_width.is_multiple_of(64));
            let fmt = RowCacheAffineG64Format::q4(scale_dtype);
            let p_row = fmt.packed_bytes_per_row(row_width);
            let m_row = fmt.meta_bytes_per_row(row_width);
            let groups = row_width / 64;
            let mut packed = vec![0u8; row_count * p_row];
            let mut meta = vec![0u8; row_count * m_row];
            for r in 0..row_count {
                for w in 0..(p_row / 4) {
                    let word = ((r as u32).wrapping_mul(0x9E37_79B1))
                        .wrapping_add((w as u32).wrapping_mul(0x1357_9BDF))
                        ^ 0x5A5A_3C3C;
                    let off = r * p_row + w * 4;
                    packed[off..off + 4].copy_from_slice(&word.to_le_bytes());
                }
                for g in 0..groups {
                    let sc = 0.03125f32 * (((r * groups + g) % 13 + 1) as f32);
                    let bi = -0.25f32 + 0.0625f32 * (((r + g) % 9) as f32);
                    let (sb, bb) = match scale_dtype {
                        RowCacheScaleDtype::Bf16 => (f32_to_bf16_bits(sc), f32_to_bf16_bits(bi)),
                        RowCacheScaleDtype::F16 => {
                            (f32_to_f16_bits_test(sc), f32_to_f16_bits_test(bi))
                        }
                    };
                    let m_off = r * m_row + g * 4;
                    meta[m_off..m_off + 2].copy_from_slice(&sb.to_le_bytes());
                    meta[m_off + 2..m_off + 4].copy_from_slice(&bb.to_le_bytes());
                }
            }
            Self {
                row_count,
                row_width,
                scale_dtype,
                packed,
                meta,
            }
        }
    }

    fn f32_to_f16_bits_test(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03FF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    impl PleTableSource for SyntheticQ4G64PleTable {
        fn row_width(&self) -> usize {
            self.row_width
        }

        fn row_count(&self) -> Option<usize> {
            Some(self.row_count)
        }

        fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
            let fmt = RowCacheAffineG64Format::q4(self.scale_dtype);
            let p_row = fmt.packed_bytes_per_row(self.row_width);
            let m_row = fmt.meta_bytes_per_row(self.row_width);
            let r = lookup.global_row % self.row_count;
            dequant_raw_affine_g64_to_f32(
                &self.packed[r * p_row..(r + 1) * p_row],
                &self.meta[r * m_row..(r + 1) * m_row],
                fmt,
                dst,
            );
            Ok(())
        }

        fn uniform_q4g64_scale_dtype(&self) -> Option<RowCacheScaleDtype> {
            Some(self.scale_dtype)
        }

        fn read_lookup_raw_q4g64(
            &self,
            lookup: PleHeadLookup,
            dst_packed: &mut [u8],
            dst_meta: &mut [u8],
        ) -> Result<(), PleError> {
            let fmt = RowCacheAffineG64Format::q4(self.scale_dtype);
            let p_row = fmt.packed_bytes_per_row(self.row_width);
            let m_row = fmt.meta_bytes_per_row(self.row_width);
            let r = lookup.global_row % self.row_count;
            dst_packed.copy_from_slice(&self.packed[r * p_row..(r + 1) * p_row]);
            dst_meta.copy_from_slice(&self.meta[r * m_row..(r + 1) * m_row]);
            Ok(())
        }
    }

    #[test]
    fn ple_row_cache_float_fallback_and_zero_upfront_q4g64() {
        let float_table = InMemoryPleTable::new(8, 128, vec![0.5f32; 8 * 128]).unwrap();
        let float_cache = PleRowCache::new_raw_q4g64_or_bf16(float_table, 64);
        assert!(
            !float_cache.is_gpu_q4g64(),
            "Float table must cleanly fall back to host BF16 slab"
        );

        let q4_table = SyntheticQ4G64PleTable::new(32, 128, RowCacheScaleDtype::Bf16);
        let q4_cache = PleRowCache::new_raw_q4g64_or_bf16(q4_table, DEFAULT_PLE_CACHE_ROWS);
        assert!(q4_cache.is_gpu_q4g64());
        assert_eq!(
            q4_cache.allocated_gpu_slots(),
            0,
            "0 B upfront before ensure_headroom"
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn ple_row_cache_gpu_q4g64_bf16_f16_overflow_and_epoch_pinning_parity() {
        use metal::nn::{
            encode_row_cache_gather_q4g64_f32, RowCacheGatherQ4G64Shape,
            ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
        };

        let device = Device::open(&[ROW_CACHE_GATHER_Q4G64_F32_KERNEL]).expect("open Metal device");
        let row_width = 128usize;

        for &scale_dtype in &[RowCacheScaleDtype::Bf16, RowCacheScaleDtype::F16] {
            for &max_rows in &[0usize, 4usize, 64usize] {
                let table = SyntheticQ4G64PleTable::new(48, row_width, scale_dtype);
                let mut cache = PleRowCache::new_raw_q4g64_or_bf16(table.clone(), max_rows);
                let mut gpu_slab = PleGpuSlab::new(row_width, scale_dtype);
                assert_eq!(gpu_slab.total_bytes(), 0);

                // Round 1: 16 unique lookups (> max_rows for 0 and 4!).
                let lookups: Vec<PleHeadLookup> = (0..16)
                    .map(|i| PleHeadLookup {
                        head_idx: i % 8,
                        local_row: i + 10,
                        global_row: i + 10,
                    })
                    .collect();
                cache
                    .ensure_headroom(&device, &mut gpu_slab, lookups.len())
                    .unwrap();
                assert!(gpu_slab.allocated_slots() >= lookups.len());

                let slot_buf = device.buffer(lookups.len() * 4).unwrap();
                let mut slot_view = HostBufferMutView::whole(&slot_buf);
                cache
                    .stage_lookups_into_gpu_slots(&lookups, &mut slot_view)
                    .unwrap();

                let out_buf = device.buffer(lookups.len() * row_width * 4).unwrap();
                let shape = RowCacheGatherQ4G64Shape::new(
                    lookups.len(),
                    row_width,
                    gpu_slab.allocated_slots(),
                    scale_dtype,
                )
                .unwrap();
                let enc = device.encode().unwrap();
                encode_row_cache_gather_q4g64_f32(
                    &enc,
                    shape,
                    &slot_buf,
                    gpu_slab.packed().unwrap(),
                    gpu_slab.meta().unwrap(),
                    &out_buf,
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                for (idx, &lk) in lookups.iter().enumerate() {
                    let mut expected = vec![0.0f32; row_width];
                    table.read_lookup_f32(lk, &mut expected).unwrap();
                    for c in 0..row_width {
                        let diff = (got[idx * row_width + c] - expected[c]).abs();
                        assert!(
                            diff <= 1e-6,
                            "dtype={scale_dtype:?} max_rows={max_rows} idx={idx} col={c}: got={} exp={}",
                            got[idx * row_width + c],
                            expected[c]
                        );
                    }
                }

                // Round 2: mix 2 hits from Round 1 with 6 brand-new misses under eviction pressure
                // (proving active-round pinned hits are never overwritten before GPU gather!).
                let round2 = vec![
                    lookups[0],
                    lookups[1],
                    PleHeadLookup {
                        head_idx: 0,
                        local_row: 30,
                        global_row: 30,
                    },
                    PleHeadLookup {
                        head_idx: 1,
                        local_row: 31,
                        global_row: 31,
                    },
                    PleHeadLookup {
                        head_idx: 2,
                        local_row: 32,
                        global_row: 32,
                    },
                    PleHeadLookup {
                        head_idx: 3,
                        local_row: 33,
                        global_row: 33,
                    },
                    PleHeadLookup {
                        head_idx: 4,
                        local_row: 34,
                        global_row: 34,
                    },
                    PleHeadLookup {
                        head_idx: 5,
                        local_row: 35,
                        global_row: 35,
                    },
                ];
                cache
                    .ensure_headroom(&device, &mut gpu_slab, round2.len())
                    .unwrap();
                let slot_buf2 = device.buffer(round2.len() * 4).unwrap();
                let mut slot_view2 = HostBufferMutView::whole(&slot_buf2);
                cache
                    .stage_lookups_into_gpu_slots(&round2, &mut slot_view2)
                    .unwrap();
                let out_buf2 = device.buffer(round2.len() * row_width * 4).unwrap();
                let shape2 = RowCacheGatherQ4G64Shape::new(
                    round2.len(),
                    row_width,
                    gpu_slab.allocated_slots(),
                    scale_dtype,
                )
                .unwrap();
                let enc2 = device.encode().unwrap();
                encode_row_cache_gather_q4g64_f32(
                    &enc2,
                    shape2,
                    &slot_buf2,
                    gpu_slab.packed().unwrap(),
                    gpu_slab.meta().unwrap(),
                    &out_buf2,
                )
                .unwrap();
                enc2.finish().unwrap();

                let got2 = out_buf2.read_f32().unwrap();
                for (idx, &lk) in round2.iter().enumerate() {
                    let mut expected = vec![0.0f32; row_width];
                    table.read_lookup_f32(lk, &mut expected).unwrap();
                    for c in 0..row_width {
                        let diff = (got2[idx * row_width + c] - expected[c]).abs();
                        assert!(
                            diff <= 1e-6,
                            "round2 dtype={scale_dtype:?} max_rows={max_rows} idx={idx} col={c}: got={} exp={}",
                            got2[idx * row_width + c],
                            expected[c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn weights_cache_root_and_packed_rows_path_resolution() {
        let explicit = resolve_ple_weights_cache_root_with(|k| match k {
            "GENIE_CACHE_DIR" => Some("/tmp/custom-genie-cache".to_owned()),
            "HOME" => Some("/Users/example".to_owned()),
            _ => None,
        });
        assert_eq!(
            explicit,
            Some(PathBuf::from("/tmp/custom-genie-cache/weights-cache"))
        );

        // Empty GENIE_CACHE_DIR falls through to $HOME/.cache/genie/weights-cache.
        let home_default = resolve_ple_weights_cache_root_with(|k| match k {
            "GENIE_CACHE_DIR" => Some(String::new()),
            "HOME" => Some("/Users/example".to_owned()),
            _ => None,
        });
        assert_eq!(
            home_default,
            Some(PathBuf::from("/Users/example/.cache/genie/weights-cache"))
        );

        let none = resolve_ple_weights_cache_root_with(|_| None);
        assert_eq!(none, None);

        let root = Path::new("/Users/example/.cache/genie/weights-cache");
        let primary = ple_packed_rows_path(root, "deadbeef01234567", 0, 1).unwrap();
        assert_eq!(
            primary,
            PathBuf::from(
                "/Users/example/.cache/genie/weights-cache/deadbeef01234567/ple-rows.bin"
            )
        );
        let secondary = ple_packed_rows_path(root, "deadbeef01234567", 1, 5).unwrap();
        assert_eq!(
            secondary,
            PathBuf::from(
                "/Users/example/.cache/genie/weights-cache/deadbeef01234567/ple-rows-layer-5.bin"
            )
        );
        assert!(ple_packed_rows_path(root, "", 0, 1).is_none());
    }

    #[test]
    fn packed_single_pread_matches_legacy_3_read_byte_for_byte() {
        let dir = temp_dir("packed-parity");
        let row_width = 128usize;
        let row_count = 64usize;

        for &scale_dtype in &[RowCacheScaleDtype::Bf16, RowCacheScaleDtype::F16] {
            let synthetic = SyntheticQ4G64PleTable::new(row_count, row_width, scale_dtype);
            let weights_key = format!("testkey-{scale_dtype:?}");
            let packed_path = dir.join(format!("{scale_dtype:?}")).join("ple-rows.bin");
            let packed_table =
                PackedPleTable::open_or_build(synthetic.clone(), &packed_path, &weights_key, 1);
            assert!(packed_table.is_packed_active());
            assert!(!PleTableSource::supports_split_raw_q4g64_parts(
                &packed_table
            ));
            assert_eq!(packed_table.packed_path(), Some(packed_path.as_path()));

            let fmt = RowCacheAffineG64Format::q4(scale_dtype);
            let p_len = fmt.packed_bytes_per_row(row_width);
            let m_len = fmt.meta_bytes_per_row(row_width);
            let expected_file_len =
                (PLE_PACKED_ROWS_HEADER_BYTES + row_count * (p_len + m_len)) as u64;
            assert_eq!(fs::metadata(&packed_path).unwrap().len(), expected_file_len);

            // Verify every row matches byte-for-byte in raw Q4G64 and FP32 dequant,
            // issuing exactly 1 pread per lookup.
            let mut p_legacy = vec![0u8; p_len];
            let mut m_legacy = vec![0u8; m_len];
            let mut p_packed = vec![0u8; p_len];
            let mut m_packed = vec![0u8; m_len];
            let mut f_legacy = vec![0.0f32; row_width];
            let mut f_packed = vec![0.0f32; row_width];

            for r in 0..row_count {
                let lk = PleHeadLookup {
                    head_idx: r % 4,
                    local_row: r,
                    global_row: r,
                };
                synthetic
                    .read_lookup_raw_q4g64(lk, &mut p_legacy, &mut m_legacy)
                    .unwrap();
                packed_table
                    .read_lookup_raw_q4g64(lk, &mut p_packed, &mut m_packed)
                    .unwrap();
                assert_eq!(p_packed, p_legacy);
                assert_eq!(m_packed, m_legacy);

                synthetic.read_lookup_f32(lk, &mut f_legacy).unwrap();
                packed_table.read_lookup_f32(lk, &mut f_packed).unwrap();
                assert_eq!(f_packed, f_legacy);
            }
            assert_eq!(packed_table.packed_pread_count(), (row_count * 2) as u64);

            // Re-opening warm cache reuses the validated file without rebuilding.
            let reopened = PackedPleTable::open_or_build(synthetic, &packed_path, &weights_key, 1);
            assert!(reopened.is_packed_active());
            assert_eq!(reopened.packed_pread_count(), 0);
        }

        // Also test against a real Q4G64 safetensors PleMmapTable (3-read legacy vs 1-pread).
        let model_dir = dir.join("q4-model");
        fs::create_dir_all(&model_dir).unwrap();
        let cfg_json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "quantization": { "group_size": 64, "bits": 4 },
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 128,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "norm_topk_prob": true,
                "hc_count": 4,
                "hc_lowrank": 16,
                "ple_layer_ids": [2],
                "ple_embed_dim": 256,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 1,
                "ngram_vocab_size_base": 11,
                "make_ngram_vocab_size_divisible_by": 4,
                "split_ngram_parts": 1,
                "seed": 42,
                "output_gate_type": "sigmoid",
                "eos_token_id": [15],
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": true
                }
            }
        }"#;
        fs::write(model_dir.join("config.json"), cfg_json).unwrap();
        let cfg = Qwen4Config::from_json_str(cfg_json).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        assert_eq!(spec.ple_head_dim, 128);
        let rows = spec.padded_vocab_size;
        let synth = SyntheticQ4G64PleTable::new(rows, 128, RowCacheScaleDtype::Bf16);
        let groups = 128 / 64;
        let mut scales_bytes = Vec::with_capacity(rows * groups * 2);
        let mut biases_bytes = Vec::with_capacity(rows * groups * 2);
        for r in 0..rows {
            for g in 0..groups {
                let off = r * (groups * 4) + g * 4;
                scales_bytes.extend_from_slice(&synth.meta[off..off + 2]);
                biases_bytes.extend_from_slice(&synth.meta[off + 2..off + 4]);
            }
        }
        write_safetensors(
            &model_dir.join("model.safetensors"),
            &[
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                    "U32",
                    vec![rows, 128 / 8],
                    synth.packed.clone(),
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.scales",
                    "BF16",
                    vec![rows, groups],
                    scales_bytes,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.biases",
                    "BF16",
                    vec![rows, groups],
                    biases_bytes,
                ),
            ],
        );
        let weights = Qwen4Weights::open(&model_dir).unwrap();
        let legacy_table = weights.open_ple_table(1).unwrap();
        assert!(PleTableSource::supports_split_raw_q4g64_parts(
            &legacy_table
        ));
        let packed_cache_path = dir
            .join("weights-cache")
            .join(weights.weight_identity())
            .join("ple-rows.bin");
        let packed_mmap = PackedPleTable::open_or_build(
            weights.open_ple_table(1).unwrap(),
            &packed_cache_path,
            weights.weight_identity(),
            1,
        );
        assert!(packed_mmap.is_packed_active());
        assert!(!PleTableSource::supports_split_raw_q4g64_parts(
            &packed_mmap
        ));

        let mut ctx = vec![spec.eos_token_id; spec.context_len()];
        let lookups = spec.hash_tokens(&[3, 7, 15, 9, 11, 2], &mut ctx).unwrap();
        let mut legacy_cache = PleRowCache::new(legacy_table, 0);
        let mut packed_cache = PleRowCache::new(packed_mmap, 0);
        let legacy_emb = legacy_cache
            .gather_embeddings(6, spec.ngram_heads, &lookups)
            .unwrap();
        let packed_emb = packed_cache
            .gather_embeddings(6, spec.ngram_heads, &lookups)
            .unwrap();
        assert_eq!(packed_emb, legacy_emb);
        assert_eq!(
            packed_cache.source().packed_pread_count(),
            lookups.len() as u64
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_truncated_mismatched_packed_file_rebuilds_and_readonly_falls_back() {
        let dir = temp_dir("packed-corrupt");
        let row_width = 128usize;
        let row_count = 32usize;
        let source = SyntheticQ4G64PleTable::new(row_count, row_width, RowCacheScaleDtype::Bf16);
        let packed_path = dir.join("cache").join("ple-rows.bin");
        let key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        // Build initial valid file.
        let valid = PackedPleTable::open_or_build(source.clone(), &packed_path, key, 1);
        assert!(valid.is_packed_active());
        let good_bytes = fs::read(&packed_path).unwrap();
        drop(valid);

        // 1. Bad magic -> rejected by open_validated, atomically rebuilt by open_or_build.
        let mut bad_magic = good_bytes.clone();
        bad_magic[0] ^= 0xFF;
        fs::write(&packed_path, &bad_magic).unwrap();
        assert!(PlePackedRowFile::open_validated(
            &packed_path,
            key,
            1,
            RowCacheScaleDtype::Bf16,
            row_count,
            row_width
        )
        .is_err());
        let rebuilt = PackedPleTable::open_or_build(source.clone(), &packed_path, key, 1);
        assert!(rebuilt.is_packed_active());
        assert_eq!(fs::read(&packed_path).unwrap(), good_bytes);

        // 2. Unsupported version -> rejected.
        let mut bad_ver = good_bytes.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&packed_path, &bad_ver).unwrap();
        assert!(PlePackedRowFile::open_validated(
            &packed_path,
            key,
            1,
            RowCacheScaleDtype::Bf16,
            row_count,
            row_width
        )
        .is_err());

        // 3. Mismatched weights_key -> rejected.
        fs::write(&packed_path, &good_bytes).unwrap();
        assert!(PlePackedRowFile::open_validated(
            &packed_path,
            "different-weights-key",
            1,
            RowCacheScaleDtype::Bf16,
            row_count,
            row_width
        )
        .is_err());

        // 4. Mismatched layer_idx, row_count, scale_dtype -> rejected.
        assert!(PlePackedRowFile::open_validated(
            &packed_path,
            key,
            2,
            RowCacheScaleDtype::Bf16,
            row_count,
            row_width
        )
        .is_err());
        assert!(PlePackedRowFile::open_validated(
            &packed_path,
            key,
            1,
            RowCacheScaleDtype::Bf16,
            row_count + 1,
            row_width
        )
        .is_err());
        assert!(PlePackedRowFile::open_validated(
            &packed_path,
            key,
            1,
            RowCacheScaleDtype::F16,
            row_count,
            row_width
        )
        .is_err());

        // 5. Truncated payload -> rejected and cleanly rebuilt.
        fs::write(&packed_path, &good_bytes[..good_bytes.len() - 7]).unwrap();
        assert!(PlePackedRowFile::open_validated(
            &packed_path,
            key,
            1,
            RowCacheScaleDtype::Bf16,
            row_count,
            row_width
        )
        .is_err());
        let rebuilt_trunc = PackedPleTable::open_or_build(source.clone(), &packed_path, key, 1);
        assert!(rebuilt_trunc.is_packed_active());
        assert_eq!(fs::read(&packed_path).unwrap(), good_bytes);

        // 6. Unavailable / non-directory parent path -> graceful fallback to legacy 3-read path.
        let blocker_file = dir.join("not-a-directory");
        fs::write(&blocker_file, b"blocker").unwrap();
        let blocked_path = blocker_file.join("ple-rows.bin");
        let fallback = PackedPleTable::open_or_build(source.clone(), &blocked_path, key, 1);
        assert!(!fallback.is_packed_active());
        let q4_fmt = RowCacheAffineG64Format::q4(RowCacheScaleDtype::Bf16);
        let mut p_fb = vec![0u8; q4_fmt.packed_bytes_per_row(row_width)];
        let mut m_fb = vec![0u8; q4_fmt.meta_bytes_per_row(row_width)];
        let mut p_ref = vec![0u8; p_fb.len()];
        let mut m_ref = vec![0u8; m_fb.len()];
        let lk = PleHeadLookup {
            head_idx: 0,
            local_row: 5,
            global_row: 5,
        };
        fallback
            .read_lookup_raw_q4g64(lk, &mut p_fb, &mut m_fb)
            .unwrap();
        source
            .read_lookup_raw_q4g64(lk, &mut p_ref, &mut m_ref)
            .unwrap();
        assert_eq!(p_fb, p_ref);
        assert_eq!(m_fb, m_ref);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_chunk_readahead_hit_mismatch_discard_and_cancel() {
        #[derive(Debug)]
        struct DelayCountingTable {
            inner: InMemoryPleTable,
            reads: AtomicUsize,
            delay_us: u64,
        }
        impl PleTableSource for DelayCountingTable {
            fn row_width(&self) -> usize {
                self.inner.row_width()
            }
            fn read_lookup_f32(
                &self,
                lookup: PleHeadLookup,
                dst: &mut [f32],
            ) -> Result<(), PleError> {
                if self.delay_us > 0 {
                    std::thread::sleep(std::time::Duration::from_micros(self.delay_us));
                }
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_lookup_f32(lookup, dst)
            }
        }

        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        let rows = det_vec(spec.padded_vocab_size * spec.ple_head_dim, 909, 0.5);

        let ref_table =
            InMemoryPleTable::new(spec.padded_vocab_size, spec.ple_head_dim, rows.clone()).unwrap();
        let table = DelayCountingTable {
            inner: InMemoryPleTable::new(spec.padded_vocab_size, spec.ple_head_dim, rows).unwrap(),
            reads: AtomicUsize::new(0),
            delay_us: 0,
        };

        let chunk0 = [3u32, 7, 11, 4];
        let chunk1 = [9u32, 2, 15, 6];
        let wrong_chunk = [8u32, 1, 5, 10];

        // 1. Cross-chunk hit: prefetch chunk1 with post-chunk0 context, consume on chunk1,
        // verify bit-for-bit parity with synchronous gather and zero duplicate reads.
        let mut ref_ctx = vec![spec.eos_token_id; spec.context_len()];
        let mut ref_cache = PleRowCache::new(ref_table, 64);
        let lk0 = spec.hash_tokens(&chunk0, &mut ref_ctx).unwrap();
        let _ = ref_cache
            .gather_embeddings(chunk0.len(), spec.ngram_heads, &lk0)
            .unwrap();
        let lk1 = spec.hash_tokens(&chunk1, &mut ref_ctx).unwrap();
        let ref_emb1 = ref_cache
            .gather_embeddings(chunk1.len(), spec.ngram_heads, &lk1)
            .unwrap();

        let mut ctx = vec![spec.eos_token_id; spec.context_len()];
        let mut cache = PleRowCache::new(table, 64);
        let c0_lk = spec.hash_tokens(&chunk0, &mut ctx).unwrap();
        let t0 = cache
            .prefetch_embeddings(chunk0.len(), spec.ngram_heads, &c0_lk)
            .unwrap();
        let mut b0 = vec![0u8; c0_lk.len() * spec.ple_head_dim * 4];
        cache.finish_prefetch_into_le_bytes(t0, &mut b0).unwrap();

        let ra1 = cache
            .prefetch_chunk_readahead(&spec, &ctx, &chunk1)
            .unwrap();
        assert!(ra1.matches(&ctx, &chunk1));
        assert!(!ra1.matches(&ctx, &wrong_chunk));

        let consumed = cache
            .consume_chunk_readahead(ra1, &mut ctx, &chunk1)
            .unwrap()
            .expect("matching chunk1 read-ahead must hit");
        assert_eq!(ctx, ref_ctx);
        let mut b1 = vec![0u8; chunk1.len() * spec.ngram_heads * spec.ple_head_dim * 4];
        cache
            .finish_prefetch_into_le_bytes(consumed, &mut b1)
            .unwrap();
        let got_emb1: Vec<f32> = b1
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(got_emb1, ref_emb1);

        // 2. Mismatch discard: read-ahead launched for `chunk1` is cleanly rejected when
        // `wrong_chunk` arrives, leaving `ctx` untouched.
        let ctx_before_mismatch = ctx.clone();
        let ra_mismatch = cache
            .prefetch_chunk_readahead(&spec, &ctx, &chunk1)
            .unwrap();
        let res = cache
            .consume_chunk_readahead(ra_mismatch, &mut ctx, &wrong_chunk)
            .unwrap();
        assert!(res.is_none(), "mismatched chunk must discard read-ahead");
        assert_eq!(
            ctx, ctx_before_mismatch,
            "mismatch must not mutate token_context"
        );

        // 3. Cancellation stops remaining background work without leaking or stalling.
        let slow_rows = det_vec(spec.padded_vocab_size * spec.ple_head_dim, 910, 0.5);
        let slow_table = DelayCountingTable {
            inner: InMemoryPleTable::new(spec.padded_vocab_size, spec.ple_head_dim, slow_rows)
                .unwrap(),
            reads: AtomicUsize::new(0),
            delay_us: 200,
        };
        let mut slow_cache = PleRowCache::new(slow_table, 0);
        let big_chunk: Vec<u32> = (0..64).map(|i| (i % 14) as u32 + 1).collect();
        let ra_cancel = slow_cache
            .prefetch_chunk_readahead(&spec, &ctx, &big_chunk)
            .unwrap();
        ra_cancel.cancel();
        // Dropping a fresh ticket without consuming also cancels cleanly.
        let ra_drop = slow_cache
            .prefetch_chunk_readahead(&spec, &ctx, &big_chunk)
            .unwrap();
        drop(ra_drop);
    }

    #[test]
    fn prefaulted_ram_lru_slab_eviction_and_lookup_correctness() {
        let row_width = 128usize;
        let total_rows = 96usize;
        let max_rows = 16usize;
        let data = det_vec(total_rows * row_width, 777, 0.75);

        // Test both FP32 and BF16 host slabs.
        for use_bf16 in [false, true] {
            let table = InMemoryPleTable::new(total_rows, row_width, data.clone()).unwrap();
            let mut cache = if use_bf16 {
                PleRowCache::new_bf16(table.clone(), max_rows)
            } else {
                PleRowCache::new(table.clone(), max_rows)
            };

            // Zero bytes upfront before headroom pre-fault.
            assert_eq!(cache.prefaulted_slots(), 0);
            cache.prefault_slab_headroom(max_rows);
            assert_eq!(cache.prefaulted_slots(), max_rows);

            // Insert 3x capacity to force multiple CLOCK eviction sweeps.
            let round1: Vec<PleHeadLookup> = (0..48)
                .map(|r| PleHeadLookup {
                    head_idx: r % 4,
                    local_row: r,
                    global_row: r,
                })
                .collect();
            let got1 = cache.gather_embeddings(12, 4, &round1).unwrap();
            assert_eq!(cache.len(), max_rows);
            assert_eq!(cache.prefaulted_slots(), max_rows);

            // Re-query the trailing `max_rows` entries: all must be cache hits.
            let prev_hits = cache.hits();
            let prev_misses = cache.misses();
            let tail = &round1[round1.len() - max_rows..];
            let got_tail = cache.gather_embeddings(4, 4, tail).unwrap();
            assert_eq!(cache.hits() - prev_hits, max_rows as u64);
            assert_eq!(cache.misses(), prev_misses);

            for (i, &lk) in round1.iter().enumerate() {
                let expected = &data[lk.global_row * row_width..(lk.global_row + 1) * row_width];
                let actual = &got1[i * row_width..(i + 1) * row_width];
                let tol = if use_bf16 { 1e-2 } else { 0.0 };
                assert!(
                    max_abs_diff(actual, expected) <= tol,
                    "use_bf16={use_bf16} row={i} diff={}",
                    max_abs_diff(actual, expected)
                );
            }
            for (i, &lk) in tail.iter().enumerate() {
                let expected = &data[lk.global_row * row_width..(lk.global_row + 1) * row_width];
                let actual = &got_tail[i * row_width..(i + 1) * row_width];
                let tol = if use_bf16 { 1e-2 } else { 0.0 };
                assert!(max_abs_diff(actual, expected) <= tol);
            }
        }
    }

    #[test]
    fn harvest_chunk_readahead_commits_completed_rows_on_context_switch() {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let hash_spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        let row_width = hash_spec.ple_head_dim;
        let total_rows = hash_spec.padded_vocab_size;
        let data = det_vec(total_rows * row_width, 913, 0.5);
        let table = InMemoryPleTable::new(total_rows, row_width, data).unwrap();
        let mut cache = PleRowCache::new(table, 128);
        cache.prefault_slab_headroom(128);

        let pre_ctx = vec![hash_spec.eos_token_id; hash_spec.context_len()];
        let tokens = vec![5u32, 9, 13, 17, 21, 25];
        let readahead = cache
            .prefetch_chunk_readahead(&hash_spec, &pre_ctx, &tokens)
            .unwrap();
        // Wait for background pread workers to complete the rows before simulating
        // a context-switch mismatch.
        if let Some(job) = readahead.ticket.job.as_ref() {
            job.wait_completed();
        }
        assert_eq!(cache.len(), 0, "readahead has not been committed yet");

        // Context switch: different tokens mismatch, but completed rows must be
        // harvested into `PleRowCache` rather than discarded.
        let mut other_ctx = pre_ctx.clone();
        let consumed = cache
            .consume_chunk_readahead(readahead, &mut other_ctx, &[99u32, 100])
            .unwrap();
        assert!(consumed.is_none());
        assert!(
            !cache.is_empty(),
            "completed read-ahead rows must be harvested into PleRowCache"
        );

        // Re-running the original chunk now hits the harvested rows with zero misses.
        let prev_misses = cache.misses();
        let mut ctx_again = pre_ctx;
        let lookups = hash_spec.hash_tokens(&tokens, &mut ctx_again).unwrap();
        let _ = cache
            .gather_embeddings(tokens.len(), hash_spec.ngram_heads, &lookups)
            .unwrap();
        assert_eq!(
            cache.misses(),
            prev_misses,
            "re-running original chunk must hit harvested PLE cache rows"
        );
    }

    #[derive(Debug, Clone)]
    struct SyntheticAffineG64PleTable {
        row_count: usize,
        row_width: usize,
        format: RowCacheAffineG64Format,
        packed: Vec<u8>,
        meta: Vec<u8>,
    }

    impl SyntheticAffineG64PleTable {
        fn new(row_count: usize, row_width: usize, format: RowCacheAffineG64Format) -> Self {
            assert!(row_width.is_multiple_of(64));
            let p_row = format.packed_bytes_per_row(row_width);
            let m_row = format.meta_bytes_per_row(row_width);
            let groups = row_width / 64;
            let mut packed = vec![0u8; row_count * p_row];
            let mut meta = vec![0u8; row_count * m_row];
            let bit_seed = u32::from(format.bits.bits()).wrapping_mul(0x0101_0101);
            for r in 0..row_count {
                for w in 0..(p_row / 4) {
                    let word = ((r as u32).wrapping_mul(0x9E37_79B1))
                        .wrapping_add((w as u32).wrapping_mul(0x1357_9BDF))
                        ^ (0x5A5A_3C3C ^ bit_seed);
                    let off = r * p_row + w * 4;
                    packed[off..off + 4].copy_from_slice(&word.to_le_bytes());
                }
                for g in 0..groups {
                    // Use non-power-of-two finite scales and biases to exercise full mantissa precision.
                    let sc = 0.0175f32 * (((r * groups + g) % 17 + 1) as f32);
                    let bi = -0.375f32 + 0.071f32 * (((r + g * 3) % 11) as f32);
                    let (sb, bb) = match format.scale_dtype {
                        RowCacheScaleDtype::Bf16 => (f32_to_bf16_bits(sc), f32_to_bf16_bits(bi)),
                        RowCacheScaleDtype::F16 => {
                            (f32_to_f16_bits_test(sc), f32_to_f16_bits_test(bi))
                        }
                    };
                    let m_off = r * m_row + g * 4;
                    meta[m_off..m_off + 2].copy_from_slice(&sb.to_le_bytes());
                    meta[m_off + 2..m_off + 4].copy_from_slice(&bb.to_le_bytes());
                }
            }
            Self {
                row_count,
                row_width,
                format,
                packed,
                meta,
            }
        }

        fn to_in_memory_table(&self) -> InMemoryPleTable {
            let p_row = self.format.packed_bytes_per_row(self.row_width);
            let m_row = self.format.meta_bytes_per_row(self.row_width);
            let mut rows = vec![0.0f32; self.row_count * self.row_width];
            for r in 0..self.row_count {
                dequant_raw_affine_g64_to_f32(
                    &self.packed[r * p_row..(r + 1) * p_row],
                    &self.meta[r * m_row..(r + 1) * m_row],
                    self.format,
                    &mut rows[r * self.row_width..(r + 1) * self.row_width],
                );
            }
            InMemoryPleTable::new(self.row_count, self.row_width, rows).unwrap()
        }
    }

    impl PleTableSource for SyntheticAffineG64PleTable {
        fn row_width(&self) -> usize {
            self.row_width
        }

        fn row_count(&self) -> Option<usize> {
            Some(self.row_count)
        }

        fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
            let p_row = self.format.packed_bytes_per_row(self.row_width);
            let m_row = self.format.meta_bytes_per_row(self.row_width);
            let r = lookup.global_row % self.row_count;
            dequant_raw_affine_g64_to_f32(
                &self.packed[r * p_row..(r + 1) * p_row],
                &self.meta[r * m_row..(r + 1) * m_row],
                self.format,
                dst,
            );
            Ok(())
        }

        fn uniform_affine_g64_format(&self) -> Option<RowCacheAffineG64Format> {
            Some(self.format)
        }

        fn uniform_q4g64_scale_dtype(&self) -> Option<RowCacheScaleDtype> {
            (self.format.bits == RowCacheAffineBits::Q4).then_some(self.format.scale_dtype)
        }

        fn read_lookup_raw_affine_g64(
            &self,
            lookup: PleHeadLookup,
            dst_packed: &mut [u8],
            dst_meta: &mut [u8],
        ) -> Result<(), PleError> {
            let p_row = self.format.packed_bytes_per_row(self.row_width);
            let m_row = self.format.meta_bytes_per_row(self.row_width);
            let r = lookup.global_row % self.row_count;
            dst_packed.copy_from_slice(&self.packed[r * p_row..(r + 1) * p_row]);
            dst_meta.copy_from_slice(&self.meta[r * m_row..(r + 1) * m_row]);
            Ok(())
        }
    }

    #[test]
    fn legacy_v1_q4g64_packed_header_opens_without_rebuild() {
        let dir = temp_dir("packed-v1-q4-compat");
        let row_width = 128usize;
        let row_count = 16usize;
        let layer_idx = 1usize;
        let key = "fedcba9876543210fedcba9876543210";

        for &(scale_dtype, raw_v1_tag) in &[
            (RowCacheScaleDtype::Bf16, 0u32),
            (RowCacheScaleDtype::F16, 1u32),
        ] {
            let fmt = RowCacheAffineG64Format::q4(scale_dtype);
            let p_len = fmt.packed_bytes_per_row(row_width);
            let m_len = fmt.meta_bytes_per_row(row_width);
            let stride = p_len + m_len;
            let payload_bytes = (row_count * stride) as u64;

            // Hand-craft a verbatim legacy v1 Q4G64 `ple-rows.bin` where `hdr[16..20]`
            // holds raw `0` (`Bf16`) or `1` (`F16`) and the payload contains a distinct
            // sentinel pattern that differs from `source` so any unintended rebuild is caught.
            let mut v1_file = vec![0u8; PLE_PACKED_ROWS_HEADER_BYTES + payload_bytes as usize];
            v1_file[0..8].copy_from_slice(&PLE_PACKED_ROWS_MAGIC);
            v1_file[8..12].copy_from_slice(&PLE_PACKED_ROWS_VERSION.to_le_bytes());
            v1_file[12..16].copy_from_slice(&(layer_idx as u32).to_le_bytes());
            v1_file[16..20].copy_from_slice(&raw_v1_tag.to_le_bytes());
            v1_file[20..24].copy_from_slice(&(row_width as u32).to_le_bytes());
            v1_file[24..28].copy_from_slice(&(p_len as u32).to_le_bytes());
            v1_file[28..32].copy_from_slice(&(m_len as u32).to_le_bytes());
            v1_file[32..36].copy_from_slice(&(stride as u32).to_le_bytes());
            v1_file[36..40].copy_from_slice(&(key.len() as u32).to_le_bytes());
            v1_file[40..48].copy_from_slice(&(row_count as u64).to_le_bytes());
            v1_file[48..56].copy_from_slice(&payload_bytes.to_le_bytes());
            v1_file[56..64].copy_from_slice(&0u64.to_le_bytes());
            v1_file[64..64 + key.len()].copy_from_slice(key.as_bytes());
            for (i, b) in v1_file[PLE_PACKED_ROWS_HEADER_BYTES..]
                .iter_mut()
                .enumerate()
            {
                *b = ((i * 7 + 3) & 0xFF) as u8;
            }

            let packed_path = dir.join(format!("v1-{scale_dtype:?}")).join("ple-rows.bin");
            fs::create_dir_all(packed_path.parent().unwrap()).unwrap();
            fs::write(&packed_path, &v1_file).unwrap();

            let source = SyntheticQ4G64PleTable::new(row_count, row_width, scale_dtype);
            let opened = PackedPleTable::open_or_build(source, &packed_path, key, layer_idx);
            assert!(opened.is_packed_active());
            assert_eq!(
                fs::read(&packed_path).unwrap(),
                v1_file,
                "existing v1 Q4G64 cache file must open directly without rebuilding"
            );

            let mut got_p = vec![0u8; p_len];
            let mut got_m = vec![0u8; m_len];
            opened
                .read_lookup_raw_affine_g64(
                    PleHeadLookup {
                        head_idx: 0,
                        local_row: 3,
                        global_row: 3,
                    },
                    &mut got_p,
                    &mut got_m,
                )
                .unwrap();
            let row_off = PLE_PACKED_ROWS_HEADER_BYTES + 3 * stride;
            assert_eq!(&got_p[..], &v1_file[row_off..row_off + p_len]);
            assert_eq!(&got_m[..], &v1_file[row_off + p_len..row_off + stride]);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn packed_affine_g64_q5_q6_q8_build_reopen_reject_and_bit_exact_parity() {
        let dir = temp_dir("packed-affine-g64");
        let row_width = 128usize;
        let row_count = 48usize;
        let layer_idx = 1usize;

        for &bits in &[
            RowCacheAffineBits::Q5,
            RowCacheAffineBits::Q6,
            RowCacheAffineBits::Q8,
        ] {
            for &scale_dtype in &[RowCacheScaleDtype::Bf16, RowCacheScaleDtype::F16] {
                let format = RowCacheAffineG64Format::new(bits, scale_dtype);
                let synth = SyntheticAffineG64PleTable::new(row_count, row_width, format);
                let in_mem = synth.to_in_memory_table();
                let key = format!("affine-{bits:?}-{scale_dtype:?}");
                let packed_path = dir
                    .join(format!("{bits:?}-{scale_dtype:?}"))
                    .join("ple-rows.bin");

                // 1. Build and validate header fields including `(bits << 8) | scale_tag`.
                let packed =
                    PackedPleTable::open_or_build(synth.clone(), &packed_path, &key, layer_idx);
                assert!(packed.is_packed_active());
                assert!(!PleTableSource::supports_split_raw_affine_g64_parts(
                    &packed
                ));
                let file_bytes = fs::read(&packed_path).unwrap();
                let p_len = format.packed_bytes_per_row(row_width);
                let m_len = format.meta_bytes_per_row(row_width);
                let stride = p_len + m_len;
                assert_eq!(
                    file_bytes.len(),
                    PLE_PACKED_ROWS_HEADER_BYTES + row_count * stride
                );
                let raw_tag = u32::from_le_bytes(file_bytes[16..20].try_into().unwrap());
                let expected_scale_tag = match scale_dtype {
                    RowCacheScaleDtype::Bf16 => 0u32,
                    RowCacheScaleDtype::F16 => 1u32,
                };
                assert_eq!(raw_tag, (u32::from(bits.bits()) << 8) | expected_scale_tag);

                // 2. Match `InMemoryPleTable` to exact 0.0 ULP (`f32::to_bits()`) and raw bytes.
                let mut got_p = vec![0u8; p_len];
                let mut got_m = vec![0u8; m_len];
                let mut ref_p = vec![0u8; p_len];
                let mut ref_m = vec![0u8; m_len];
                let mut got_f32 = vec![0.0f32; row_width];
                let mut ref_f32 = vec![0.0f32; row_width];
                for r in 0..row_count {
                    let lk = PleHeadLookup {
                        head_idx: r % 4,
                        local_row: r,
                        global_row: r,
                    };
                    synth
                        .read_lookup_raw_affine_g64(lk, &mut ref_p, &mut ref_m)
                        .unwrap();
                    packed
                        .read_lookup_raw_affine_g64(lk, &mut got_p, &mut got_m)
                        .unwrap();
                    assert_eq!(got_p, ref_p);
                    assert_eq!(got_m, ref_m);

                    in_mem.read_lookup_f32(lk, &mut ref_f32).unwrap();
                    packed.read_lookup_f32(lk, &mut got_f32).unwrap();
                    for c in 0..row_width {
                        assert_eq!(
                            got_f32[c].to_bits(),
                            ref_f32[c].to_bits(),
                            "0.0 ULP mismatch for {format:?} row={r} col={c}: got={} ref={}",
                            got_f32[c],
                            ref_f32[c]
                        );
                    }
                }
                assert_eq!(packed.packed_pread_count(), (row_count * 2) as u64);

                // 3. Reopen warm cache without rebuilding.
                drop(packed);
                let reopened =
                    PackedPleTable::open_or_build(synth.clone(), &packed_path, &key, layer_idx);
                assert!(reopened.is_packed_active());
                assert_eq!(reopened.packed_pread_count(), 0);
                drop(reopened);

                // 4. Reject mismatched bits, scale_dtype, invalid header tags, bad stride, truncation.
                let wrong_bits = match bits {
                    RowCacheAffineBits::Q5 => RowCacheAffineBits::Q6,
                    RowCacheAffineBits::Q6 => RowCacheAffineBits::Q8,
                    RowCacheAffineBits::Q8 => RowCacheAffineBits::Q5,
                    RowCacheAffineBits::Q4 => RowCacheAffineBits::Q5,
                };
                assert!(PlePackedRowFile::open_validated_affine(
                    &packed_path,
                    &key,
                    layer_idx,
                    RowCacheAffineG64Format::new(wrong_bits, scale_dtype),
                    row_count,
                    row_width,
                )
                .is_err());
                let wrong_scale = match scale_dtype {
                    RowCacheScaleDtype::Bf16 => RowCacheScaleDtype::F16,
                    RowCacheScaleDtype::F16 => RowCacheScaleDtype::Bf16,
                };
                assert!(PlePackedRowFile::open_validated_affine(
                    &packed_path,
                    &key,
                    layer_idx,
                    RowCacheAffineG64Format::new(bits, wrong_scale),
                    row_count,
                    row_width,
                )
                .is_err());

                // Corrupted invalid bits tag (7 << 8) and non-canonical (4 << 8) must fail.
                for &bad_tag in &[
                    (7u32 << 8) | expected_scale_tag,
                    (4u32 << 8) | expected_scale_tag,
                    (u32::from(bits.bits()) << 8) | 2u32,
                ] {
                    let mut bad = file_bytes.clone();
                    bad[16..20].copy_from_slice(&bad_tag.to_le_bytes());
                    fs::write(&packed_path, &bad).unwrap();
                    assert!(PlePackedRowFile::open_validated_affine(
                        &packed_path,
                        &key,
                        layer_idx,
                        format,
                        row_count,
                        row_width,
                    )
                    .is_err());
                }

                // Corrupted packed_row_bytes / truncated payload must fail and rebuild cleanly.
                let mut bad_stride = file_bytes.clone();
                bad_stride[24..28].copy_from_slice(&((p_len + 4) as u32).to_le_bytes());
                fs::write(&packed_path, &bad_stride).unwrap();
                assert!(PlePackedRowFile::open_validated_affine(
                    &packed_path,
                    &key,
                    layer_idx,
                    format,
                    row_count,
                    row_width,
                )
                .is_err());

                fs::write(&packed_path, &file_bytes[..file_bytes.len() - 5]).unwrap();
                assert!(PlePackedRowFile::open_validated_affine(
                    &packed_path,
                    &key,
                    layer_idx,
                    format,
                    row_count,
                    row_width,
                )
                .is_err());
                let rebuilt =
                    PackedPleTable::open_or_build(synth.clone(), &packed_path, &key, layer_idx);
                assert!(rebuilt.is_packed_active());
                assert_eq!(fs::read(&packed_path).unwrap(), file_bytes);

                // 5. Real safetensors 3-read `PleMmapTable` vs 1-pread `PackedPleTable` (0.0 ULP exact!).
                let model_dir = dir.join(format!("safetensors-{bits:?}-{scale_dtype:?}"));
                fs::create_dir_all(&model_dir).unwrap();
                let bits_num = bits.bits();
                let cfg_json = format!(
                    r#"{{
                        "architectures": ["Qwen4MoeForConditionalGeneration"],
                        "model_type": "qwen4_moe",
                        "quantization": {{ "group_size": 64, "bits": {bits_num} }},
                        "text_config": {{
                            "model_type": "qwen4_moe_text",
                            "hidden_size": 32,
                            "num_hidden_layers": 4,
                            "num_attention_heads": 4,
                            "num_key_value_heads": 2,
                            "head_dim": 16,
                            "vocab_size": 128,
                            "max_position_embeddings": 256,
                            "rms_norm_eps": 1e-6,
                            "full_attention_interval": 4,
                            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                            "linear_num_key_heads": 2,
                            "linear_num_value_heads": 4,
                            "linear_key_head_dim": 16,
                            "linear_value_head_dim": 16,
                            "linear_conv_kernel_dim": 4,
                            "indexer_n_heads": 2,
                            "indexer_kv_heads": 1,
                            "indexer_head_dim": 16,
                            "indexer_budget": 8,
                            "indexer_compress_ratio": 4,
                            "num_experts": 4,
                            "num_experts_per_tok": 2,
                            "moe_intermediate_size": 32,
                            "shared_expert_intermediate_size": 32,
                            "norm_topk_prob": true,
                            "hc_count": 4,
                            "hc_lowrank": 16,
                            "ple_layer_ids": [2],
                            "ple_embed_dim": 256,
                            "ple_conv_kernel_size": 4,
                            "ngram_size": 3,
                            "heads_per_ngram": 1,
                            "ngram_vocab_size_base": 11,
                            "make_ngram_vocab_size_divisible_by": 4,
                            "split_ngram_parts": 1,
                            "seed": 42,
                            "output_gate_type": "sigmoid",
                            "eos_token_id": [15],
                            "rope_parameters": {{
                                "rope_theta": 10000000.0,
                                "partial_rotary_factor": 0.5,
                                "mrope_section": [2, 1, 1],
                                "mrope_interleaved": true
                            }}
                        }}
                    }}"#
                );
                fs::write(model_dir.join("config.json"), &cfg_json).unwrap();
                let cfg = Qwen4Config::from_json_str(&cfg_json).unwrap();
                let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
                assert_eq!(spec.ple_head_dim, 128);
                let st_rows = spec.padded_vocab_size;
                let st_synth = SyntheticAffineG64PleTable::new(st_rows, 128, format);
                let groups = 128 / 64;
                let words_per_row = format.packed_bytes_per_row(128) / 4;
                let mut scales_bytes = Vec::with_capacity(st_rows * groups * 2);
                let mut biases_bytes = Vec::with_capacity(st_rows * groups * 2);
                for r in 0..st_rows {
                    for g in 0..groups {
                        let off = r * (groups * 4) + g * 4;
                        scales_bytes.extend_from_slice(&st_synth.meta[off..off + 2]);
                        biases_bytes.extend_from_slice(&st_synth.meta[off + 2..off + 4]);
                    }
                }
                let st_dtype = match scale_dtype {
                    RowCacheScaleDtype::Bf16 => "BF16",
                    RowCacheScaleDtype::F16 => "F16",
                };
                write_safetensors(
                    &model_dir.join("model.safetensors"),
                    &[
                        (
                            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                            "U32",
                            vec![st_rows, words_per_row],
                            st_synth.packed.clone(),
                        ),
                        (
                            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.scales",
                            st_dtype,
                            vec![st_rows, groups],
                            scales_bytes,
                        ),
                        (
                            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.biases",
                            st_dtype,
                            vec![st_rows, groups],
                            biases_bytes,
                        ),
                    ],
                );
                let weights = Qwen4Weights::open(&model_dir).unwrap();
                let legacy_mmap = weights.open_ple_table(1).unwrap();
                assert_eq!(legacy_mmap.uniform_affine_g64_format(), Some(format));
                assert_eq!(legacy_mmap.uniform_q4g64_scale_dtype(), None);
                assert!(PleTableSource::supports_split_raw_affine_g64_parts(
                    &legacy_mmap
                ));

                let mmap_cache_path = dir
                    .join("weights-cache")
                    .join(format!("{bits:?}-{scale_dtype:?}"))
                    .join("ple-rows.bin");
                let packed_mmap = PackedPleTable::open_or_build(
                    weights.open_ple_table(1).unwrap(),
                    &mmap_cache_path,
                    weights.weight_identity(),
                    1,
                );
                assert!(packed_mmap.is_packed_active());
                assert!(!PleTableSource::supports_split_raw_affine_g64_parts(
                    &packed_mmap
                ));

                let mut ctx = vec![spec.eos_token_id; spec.context_len()];
                let lookups = spec.hash_tokens(&[3, 7, 15, 9, 11, 2], &mut ctx).unwrap();
                let mut legacy_cache = PleRowCache::new(legacy_mmap, 0);
                let mut packed_cache = PleRowCache::new(packed_mmap, 0);
                let legacy_emb = legacy_cache
                    .gather_embeddings(6, spec.ngram_heads, &lookups)
                    .unwrap();
                let packed_emb = packed_cache
                    .gather_embeddings(6, spec.ngram_heads, &lookups)
                    .unwrap();
                assert_eq!(packed_emb.len(), legacy_emb.len());
                for (i, (&got_v, &exp_v)) in packed_emb.iter().zip(legacy_emb.iter()).enumerate() {
                    assert_eq!(
                        got_v.to_bits(),
                        exp_v.to_bits(),
                        "safetensors 3-read vs 1-pread 0.0 ULP mismatch ({format:?}) idx={i}: got={got_v} exp={exp_v}"
                    );
                }
                assert_eq!(
                    packed_cache.source().packed_pread_count(),
                    lookups.len() as u64
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_row_cache_raw_affine_g64_zero_upfront_and_fallback() {
        let float_table = InMemoryPleTable::new(8, 128, vec![0.5f32; 8 * 128]).unwrap();
        let float_cache = PleRowCache::new_raw_affine_g64_or_bf16(float_table, 64);
        assert!(!float_cache.is_gpu_affine_g64());
        assert_eq!(float_cache.gpu_affine_g64_format(), None);

        for &bits in &[
            RowCacheAffineBits::Q4,
            RowCacheAffineBits::Q5,
            RowCacheAffineBits::Q6,
            RowCacheAffineBits::Q8,
        ] {
            let fmt = RowCacheAffineG64Format::new(bits, RowCacheScaleDtype::Bf16);
            let table = SyntheticAffineG64PleTable::new(32, 128, fmt);
            let cache = PleRowCache::new_raw_affine_g64_or_bf16(table, DEFAULT_PLE_CACHE_ROWS);
            assert!(cache.is_gpu_affine_g64());
            assert_eq!(cache.gpu_affine_g64_format(), Some(fmt));
            assert_eq!(cache.is_gpu_q4g64(), bits == RowCacheAffineBits::Q4);
            assert_eq!(cache.allocated_gpu_slots(), 0);
            let slab = PleGpuSlab::new_affine(128, fmt);
            assert_eq!(slab.format(), fmt);
            assert_eq!(slab.scale_dtype(), RowCacheScaleDtype::Bf16);
            assert_eq!(slab.total_bytes(), 0);
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn ple_row_cache_gpu_affine_g64_q5_q6_q8_parity() {
        use metal::nn::gated_hc::{
            encode_row_cache_gather_affine_g64_f32, RowCacheGatherAffineG64Shape,
            ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL, ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
        };

        let device = Device::open(&[
            ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
            ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL,
        ])
        .expect("open Metal device");

        for &bits in &[
            RowCacheAffineBits::Q5,
            RowCacheAffineBits::Q6,
            RowCacheAffineBits::Q8,
        ] {
            for &scale_dtype in &[RowCacheScaleDtype::Bf16, RowCacheScaleDtype::F16] {
                for &row_width in &[128usize, 192usize] {
                    let format = RowCacheAffineG64Format::new(bits, scale_dtype);
                    let table = SyntheticAffineG64PleTable::new(48, row_width, format);
                    let mut cache = PleRowCache::new_raw_affine_g64_or_bf16(table.clone(), 4);
                    let mut gpu_slab = PleGpuSlab::new_affine(row_width, format);
                    let lookups: Vec<PleHeadLookup> = (0..12)
                        .map(|i| PleHeadLookup {
                            head_idx: i % 4,
                            local_row: i + 7,
                            global_row: i + 7,
                        })
                        .collect();
                    cache
                        .ensure_headroom(&device, &mut gpu_slab, lookups.len())
                        .unwrap();
                    assert_eq!(
                        gpu_slab.total_bytes(),
                        gpu_slab.allocated_slots() * format.row_stride_bytes(row_width)
                    );

                    let slot_buf = device.buffer(lookups.len() * 4).unwrap();
                    let mut slot_view = HostBufferMutView::whole(&slot_buf);
                    cache
                        .stage_lookups_into_gpu_slots(&lookups, &mut slot_view)
                        .unwrap();

                    let out_buf = device.buffer(lookups.len() * row_width * 4).unwrap();
                    let shape = RowCacheGatherAffineG64Shape::new(
                        lookups.len(),
                        row_width,
                        gpu_slab.allocated_slots(),
                        format,
                    )
                    .unwrap();
                    let enc = device.encode().unwrap();
                    encode_row_cache_gather_affine_g64_f32(
                        &enc,
                        shape,
                        &slot_buf,
                        gpu_slab.packed().unwrap(),
                        gpu_slab.meta().unwrap(),
                        &out_buf,
                    )
                    .unwrap();
                    enc.finish().unwrap();

                    let got = out_buf.read_f32().unwrap();
                    for (idx, &lk) in lookups.iter().enumerate() {
                        let mut expected = vec![0.0f32; row_width];
                        table.read_lookup_f32(lk, &mut expected).unwrap();
                        for c in 0..row_width {
                            assert_eq!(
                                got[idx * row_width + c].to_bits(),
                                expected[c].to_bits(),
                                "GPU gather 0.0 ULP mismatch format={format:?} w={row_width} idx={idx} col={c}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn read_flat_rows_interleaved_affine_g64_rejects_short_dst_and_oob_rows() {
        let fmt = RowCacheAffineG64Format::new(RowCacheAffineBits::Q5, RowCacheScaleDtype::Bf16);
        let table = SyntheticAffineG64PleTable::new(8, 128, fmt);
        let row_stride = fmt.row_stride_bytes(128);
        let (mut sw, mut ss, mut sb) = (Vec::new(), Vec::new(), Vec::new());

        let mut short_dst = vec![0u8; 2 * row_stride - 1];
        assert!(matches!(
            table.read_flat_rows_interleaved_affine_g64(
                0,
                2,
                &mut short_dst,
                &mut sw,
                &mut ss,
                &mut sb
            ),
            Err(PleError::InvalidShape { .. })
        ));

        let mut oob_dst = vec![0u8; 3 * row_stride];
        assert!(matches!(
            table.read_flat_rows_interleaved_affine_g64(
                6,
                3,
                &mut oob_dst,
                &mut sw,
                &mut ss,
                &mut sb
            ),
            Err(PleError::InvalidShape { .. })
        ));

        let mut ok_dst = vec![0u8; 2 * row_stride];
        table
            .read_flat_rows_interleaved_affine_g64(6, 2, &mut ok_dst, &mut sw, &mut ss, &mut sb)
            .unwrap();
    }

    fn make_synthetic_iq4_nl_table(num_rows: usize, head_dim: usize) -> Vec<u8> {
        let row_bytes = iq4_nl_row_bytes(head_dim).unwrap();
        let blocks_per_row = head_dim / IQ4_NL_BLOCK_VALUES;
        let mut bytes = vec![0u8; num_rows * row_bytes];
        for r in 0..num_rows {
            for b in 0..blocks_per_row {
                let off = r * row_bytes + b * IQ4_NL_BLOCK_BYTES;
                let scale = (((r * 7 + b * 3) % 19) as f32 + 1.0) * 0.015_625;
                let d_bits = f32_to_f16_bits_test(scale);
                bytes[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r + b * 5 + j) & 0x0F) as u8;
                    let hi = ((r * 3 + b + j * 7 + 1) & 0x0F) as u8;
                    bytes[off + 2 + j] = lo | (hi << 4);
                }
            }
        }
        bytes
    }

    #[test]
    fn gguf_nvme_iq4_nl_90b_row_pread_clock_lru_shedding_and_readahead() {
        let dir = temp_dir("gguf-iq4nl");
        let path = dir.join("ple-iq4nl.bin");
        let head_dim = 160usize;
        let row_bytes = iq4_nl_row_bytes(head_dim).unwrap();
        assert_eq!(row_bytes, 90);
        let num_rows = 128usize;
        let file_offset = 64u64;
        let raw_table = make_synthetic_iq4_nl_table(num_rows, head_dim);
        let mut file_bytes = vec![0xA5u8; file_offset as usize];
        file_bytes.extend_from_slice(&raw_table);
        fs::write(&path, &file_bytes).unwrap();

        let tensor = GgufIq4NlPleTensor {
            path: path.clone(),
            format: GgufPleFormat::Iq4Nl,
            file_offset,
            total_rows: num_rows as u64,
            head_dim,
            row_bytes,
        };
        // Budget enough for ~64 cached rows (slot_bytes > 90 B).
        let backend = PleTableBackend::open_gguf_iq4_nl(tensor, 16 * 1024, 0).unwrap();
        assert!(backend.is_gguf_iq4_nl());
        assert_eq!(backend.row_width(), 160);
        assert_eq!(backend.raw_iq4_nl_row_bytes(), Some(90));
        let store = backend.as_gguf_iq4_nl().unwrap();
        assert_eq!(store.pread_worker_count(), DEFAULT_GGUF_PLE_PREAD_THREADS);
        assert_eq!(backend.host_cache_resident_bytes(), 0);

        // Cold parallel gather (`12` unique rows >= MIN_GGUF_PLE_PARALLEL_PREAD_MISSES)
        let lookups: Vec<PleHeadLookup> = (0..12)
            .map(|i| PleHeadLookup {
                head_idx: i % 4,
                local_row: i * 5 + 3,
                global_row: i * 5 + 3,
            })
            .collect();
        let mut dst = vec![0u8; lookups.len() * row_bytes];
        let stats1 = backend.gather_raw_iq4_nl_into(&lookups, &mut dst).unwrap();
        assert_eq!(stats1.lookups, 12);
        assert_eq!(stats1.hits, 0);
        assert_eq!(stats1.misses, 12);
        assert_eq!(stats1.unique_disk_reads, 12);
        assert_eq!(backend.host_cache_resident_bytes(), 12 * row_bytes);
        for (i, lk) in lookups.iter().enumerate() {
            let expected = &raw_table[lk.global_row * row_bytes..(lk.global_row + 1) * row_bytes];
            assert_eq!(&dst[i * row_bytes..(i + 1) * row_bytes], expected);
        }

        // Second gather of identical rows is 100% cache hit (`0` disk reads).
        let mut dst2 = vec![0u8; lookups.len() * row_bytes];
        let stats2 = backend.gather_raw_iq4_nl_into(&lookups, &mut dst2).unwrap();
        assert_eq!(stats2.hits, 12);
        assert_eq!(stats2.misses, 0);
        assert_eq!(stats2.unique_disk_reads, 0);
        assert_eq!(dst, dst2);

        // Memory-pressure shedding (`shed_host_cache_bytes` and `clear_host_cache`).
        let evicted = backend.shed_host_cache_bytes(5 * row_bytes);
        assert_eq!(evicted, 5 * row_bytes);
        assert_eq!(backend.host_cache_resident_bytes(), 7 * row_bytes);
        let budget_before = backend.host_cache_budget_bytes();
        let shrunk = backend.shrink_host_cache_to_bytes(4 * 1024);
        assert!(shrunk > 0);
        assert!(backend.host_cache_budget_bytes() < budget_before);
        backend.clear_host_cache();
        assert_eq!(backend.host_cache_resident_bytes(), 0);

        // Cross-chunk async read-ahead warms the cache before chunk `k + 1` gathers.
        let spec = PleHashSpec {
            layer_idx: 1,
            ple_layer_index: 0,
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_heads: 4,
            ple_head_dim: head_dim,
            eos_token_id: 15,
            image_token_id: Some(248_056),
            layer_multipliers: vec![131, 257, 521],
            head_vocab_sizes: vec![31, 29, 31, 29],
            head_offsets: vec![0, 31, 60, 91],
            total_vocab_size: 120,
            padded_vocab_size: 128,
        };
        let pre_ctx = vec![15i64, 15i64];
        let chunk_ids = [10u32, 99, 20];
        let vis_mask = [false, true, false];
        let ticket = store
            .prefetch_chunk_readahead(&spec, &pre_ctx, &chunk_ids, Some(&vis_mask))
            .unwrap();
        let expected_eff = spec
            .substitute_vision_tokens(&chunk_ids, &vis_mask)
            .unwrap();
        assert!(ticket.matches(&pre_ctx, &expected_eff));
        let pf_stats = ticket.wait().unwrap();
        assert!(pf_stats.unique_disk_reads > 0);

        // Gathering the prefetched chunk now hits 100% in Clock-LRU (`0` disk reads).
        let mut ctx_now = pre_ctx.clone();
        let prefetched_lookups = spec
            .hash_tokens_with_vision_mask(&chunk_ids, Some(&vis_mask), &mut ctx_now)
            .unwrap();
        let mut raw_pf = vec![0u8; prefetched_lookups.len() * row_bytes];
        let gather_pf = store
            .gather_raw_iq4_nl_into(&prefetched_lookups, &mut raw_pf)
            .unwrap();
        assert_eq!(gather_pf.misses, 0);
        assert_eq!(gather_pf.unique_disk_reads, 0);
        assert_eq!(gather_pf.hits, prefetched_lookups.len());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gguf_iq4_nl_gpu_unpack_matches_fp64_reference_for_90b_rows() {
        let device = Device::open(&[IQ4_NL_UNPACK_ROWS_F32_KERNEL, IQ4_NL_UNPACK_ROWS_F16_KERNEL])
            .expect("open Metal device for IQ4_NL unpack");

        let tokens = 5usize;
        let ngram_heads = 16usize;
        let head_dim = 160usize;
        let row_bytes = iq4_nl_row_bytes(head_dim).unwrap();
        assert_eq!(row_bytes, 90); // `% 4 == 2` stride!

        let total_rows = tokens * ngram_heads;
        let raw_bytes = make_synthetic_iq4_nl_table(total_rows, head_dim);
        let raw_buf = device.buffer_from_bytes(&raw_bytes).unwrap();
        let out_f32_buf = device
            .buffer(total_rows * head_dim * size_of::<f32>())
            .unwrap();
        let out_f16_buf = device
            .buffer(total_rows * head_dim * size_of::<u16>())
            .unwrap();

        let enc = device.encode().unwrap();
        encode_ple_iq4_nl_unpack_gpu(
            &enc,
            tokens,
            ngram_heads,
            head_dim,
            Iq4NlOutDtype::F32,
            &raw_buf,
            0,
            &out_f32_buf,
        )
        .unwrap();
        encode_ple_iq4_nl_unpack_gpu(
            &enc,
            tokens,
            ngram_heads,
            head_dim,
            Iq4NlOutDtype::F16,
            &raw_buf,
            0,
            &out_f16_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let gpu_f32 = out_f32_buf.read_f32().unwrap();
        let gpu_f16_bytes = out_f16_buf.read_bytes();

        let mut ref_row = vec![0.0f64; head_dim];
        let mut max_err_f32 = 0.0f64;
        let mut max_err_f16 = 0.0f64;
        for r in 0..total_rows {
            dequant_iq4_nl_row_f64(&raw_bytes[r * row_bytes..(r + 1) * row_bytes], &mut ref_row)
                .unwrap();
            for (c, &ref_val) in ref_row.iter().enumerate() {
                let idx = r * head_dim + c;
                let err32 = (f64::from(gpu_f32[idx]) - ref_val).abs();
                max_err_f32 = max_err_f32.max(err32);
                let h_bits =
                    u16::from_le_bytes([gpu_f16_bytes[idx * 2], gpu_f16_bytes[idx * 2 + 1]]);
                let err16 = (f64::from(f16_to_f32(h_bits)) - ref_val).abs();
                max_err_f16 = max_err_f16.max(err16);
            }
        }
        assert!(
            max_err_f32 < 1e-6,
            "GPU IQ4_NL F32 unpack max abs error vs FP64 ref = {max_err_f32}"
        );
        assert!(
            max_err_f16 < 2e-2,
            "GPU IQ4_NL F16 unpack max abs error vs FP64 ref = {max_err_f16}"
        );
    }

    #[test]
    fn ple_image_token_id_substitution_consistent_across_sequential_tree_readahead_and_9_conv_tail()
    {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(17, 1)).unwrap();
        let spec_with_img = PleHashSpec::from_config(&cfg.text, 1)
            .unwrap()
            .with_image_token_id(Some(248_056));
        assert_eq!(spec_with_img.effective_image_token_id(), 248_056);

        // When `ple.image_token_id` is absent (`None`), falls back to `ple.eos_token_id`.
        let spec_fallback = spec_with_img.clone().with_image_token_id(None);
        assert_eq!(
            spec_fallback.effective_image_token_id(),
            spec_fallback.eos_token_id as u32
        );

        // Sequence with 2 vision positions followed by 10 text tokens (covering all
        // 9 trailing dilated-conv1d history slots: `(kernel=4 - 1) * dilation=3 = 9`).
        // Caller passes arbitrary sentinel `0` at vision slots; substitution replaces
        // them with `248_056` (NOT zero-masking!).
        let raw_tokens = [4u32, 0, 0, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17];
        let vision_mask = [
            false, true, true, false, false, false, false, false, false, false, false, false, false,
        ];
        let explicit_img_tokens = [4u32, 248_056, 248_056, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17];

        // 1. Sequential hashing with vision mask == hashing explicit `248_056` stream.
        let mut ctx_masked = vec![spec_with_img.eos_token_id; spec_with_img.context_len()];
        let lk_masked = spec_with_img
            .hash_tokens_with_vision_mask(&raw_tokens, Some(&vision_mask), &mut ctx_masked)
            .unwrap();
        let mut ctx_explicit = vec![spec_with_img.eos_token_id; spec_with_img.context_len()];
        let lk_explicit = spec_with_img
            .hash_tokens(&explicit_img_tokens, &mut ctx_explicit)
            .unwrap();
        assert_eq!(lk_masked, lk_explicit);
        assert_eq!(ctx_masked, ctx_explicit);

        // 2. Tree-verify hashing along a chain matches sequential bit-for-bit.
        let parents: Vec<i32> = (0..raw_tokens.len()).map(|i| i as i32 - 1).collect();
        let init_ctx = vec![spec_with_img.eos_token_id; spec_with_img.context_len()];
        let lk_tree = spec_with_img
            .hash_tokens_tree_with_vision_mask(&raw_tokens, &parents, Some(&vision_mask), &init_ctx)
            .unwrap();
        assert_eq!(lk_tree, lk_explicit);

        // 3. Readahead path produces identical effective token stream and post context.
        let total_rows = spec_with_img.padded_vocab_size;
        let head_dim = spec_with_img.ple_head_dim;
        let table = InMemoryPleTable::new(
            total_rows,
            head_dim,
            det_vec(total_rows * head_dim, 701, 0.5),
        )
        .unwrap();
        let mut cache_ra = PleRowCache::new(table.clone(), 128);
        let ra = cache_ra
            .prefetch_chunk_readahead_with_vision_mask(
                &spec_with_img,
                &init_ctx,
                &raw_tokens,
                Some(&vision_mask),
            )
            .unwrap();
        assert!(ra.matches(&init_ctx, &explicit_img_tokens));
        let mut ctx_ra = init_ctx.clone();
        let ticket = cache_ra
            .consume_chunk_readahead(ra, &mut ctx_ra, &explicit_img_tokens)
            .unwrap()
            .expect("readahead must match substituted tokens");
        assert_eq!(ctx_ra, ctx_explicit);
        ticket.cancel();

        // 4. End-to-end CPU PLE forward (`ple_forward_cpu_with_vision_mask`) matches
        // explicit `248_056` stream across all 13 tokens (including all 9 trailing
        // dilated-conv1d tokens), while zero-masking vision positions diverges!
        let hc_hidden = cfg.text.hc_hidden_size();
        let weights = PleCpuWeights {
            hc_count: cfg.text.hc_count,
            hidden_size: cfg.text.hidden_size,
            ple_embed_dim: cfg.text.ple_embed_dim,
            ple_conv_kernel_size: cfg.text.ple_conv_kernel_size,
            ngram_size: cfg.text.ngram_size,
            rms_norm_eps: cfg.text.rms_norm_eps,
            key_proj: det_vec(hc_hidden * cfg.text.ple_embed_dim, 710, 0.2),
            value_proj: det_vec(cfg.text.hidden_size * cfg.text.ple_embed_dim, 711, 0.2),
            norm_key: det_vec(hc_hidden, 712, 0.1),
            norm_query: det_vec(hc_hidden, 713, 0.1),
            norm_conv: det_vec(hc_hidden, 714, 0.1),
            conv1d_weight: det_vec(hc_hidden * cfg.text.ple_conv_kernel_size, 715, 0.3),
        };
        let hyper_in = det_vec(raw_tokens.len() * hc_hidden, 720, 0.4);

        let mut st_masked = PleState::new(
            cfg.text.ngram_size,
            cfg.text.ple_conv_kernel_size,
            hc_hidden,
            cfg.text.primary_eos_token_id().unwrap(),
        )
        .unwrap();
        let mut cache_masked = PleRowCache::new(table.clone(), 128);
        let out_masked = ple_forward_cpu_with_vision_mask(
            &spec_with_img,
            &weights,
            &mut cache_masked,
            &hyper_in,
            &raw_tokens,
            Some(&vision_mask),
            &mut st_masked,
        )
        .unwrap();

        let mut st_explicit = PleState::new(
            cfg.text.ngram_size,
            cfg.text.ple_conv_kernel_size,
            hc_hidden,
            cfg.text.primary_eos_token_id().unwrap(),
        )
        .unwrap();
        let mut cache_explicit = PleRowCache::new(table.clone(), 128);
        let out_explicit = ple_forward_cpu(
            &spec_with_img,
            &weights,
            &mut cache_explicit,
            &hyper_in,
            &explicit_img_tokens,
            &mut st_explicit,
        )
        .unwrap();

        assert_eq!(out_masked, out_explicit);
        assert_eq!(st_masked, st_explicit);

        // Negative control: zero-masking vision PLE embeddings instead of hashing
        // `248_056` diverges on the vision positions AND across the 9 trailing
        // dilated-conv1d tokens (positions `2 + 3`, `2 + 6`, `2 + 9`, i.e., up to index 11).
        let mut zero_emb = cache_explicit
            .gather_embeddings(raw_tokens.len(), spec_with_img.ngram_heads, &lk_explicit)
            .unwrap();
        for (t, &is_vis) in vision_mask.iter().enumerate() {
            if is_vis {
                zero_emb[t * cfg.text.ple_embed_dim..(t + 1) * cfg.text.ple_embed_dim].fill(0.0);
            }
        }
        let mut st_zero = PleState::new(
            cfg.text.ngram_size,
            cfg.text.ple_conv_kernel_size,
            hc_hidden,
            cfg.text.primary_eos_token_id().unwrap(),
        )
        .unwrap();
        let out_zero = ple_residual_forward_cpu(
            &weights,
            &hyper_in,
            &zero_emb,
            raw_tokens.len(),
            &mut st_zero,
        )
        .unwrap();
        // Verify divergence specifically on the 9th trailing token after vision index 2 (t = 11 = 2 + 3*3).
        let tail_t = 11usize;
        let tail_diff = max_abs_diff(
            &out_masked[tail_t * hc_hidden..(tail_t + 1) * hc_hidden],
            &out_zero[tail_t * hc_hidden..(tail_t + 1) * hc_hidden],
        );
        assert!(
            tail_diff > 1e-4,
            "zero-masking must diverge at 9th trailing conv1d token (diff={tail_diff})"
        );
    }

    #[test]
    fn gguf_iq4_nl_ple_tensor_validate_against_hash_spec() {
        let mut cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(17, 1)).unwrap();
        cfg.text.ple_embed_dim = 160 * cfg.text.ngram_heads();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();

        let valid = GgufIq4NlPleTensor {
            path: PathBuf::from("ple.gguf"),
            format: GgufPleFormat::Iq4Nl,
            file_offset: 0,
            total_rows: spec.padded_vocab_size as u64,
            head_dim: spec.ple_head_dim,
            row_bytes: iq4_nl_row_bytes(spec.ple_head_dim).unwrap(),
        };
        assert!(valid.validate_against_hash_spec(&spec).is_ok());

        let larger = GgufIq4NlPleTensor {
            total_rows: spec.padded_vocab_size as u64 + 64,
            ..valid.clone()
        };
        assert!(larger.validate_against_hash_spec(&spec).is_ok());

        let bad_head_dim = GgufIq4NlPleTensor {
            head_dim: spec.ple_head_dim + 32,
            row_bytes: iq4_nl_row_bytes(spec.ple_head_dim + 32).unwrap(),
            ..valid.clone()
        };
        assert!(matches!(
            bad_head_dim.validate_against_hash_spec(&spec),
            Err(PleError::InvalidShape { .. })
        ));

        let truncated_rows = GgufIq4NlPleTensor {
            total_rows: (spec.padded_vocab_size - 1) as u64,
            ..valid
        };
        assert!(matches!(
            truncated_rows.validate_against_hash_spec(&spec),
            Err(PleError::InvalidShape { .. })
        ));
    }

    #[test]
    fn gguf_ple_readahead_ticket_drop_sets_canceled() {
        let state = Arc::new(GgufPrefetchState {
            done: Mutex::new(false),
            cv: Condvar::new(),
            canceled: AtomicBool::new(false),
            result: Mutex::new(None),
        });
        {
            let _ticket = GgufPleReadaheadTicket {
                pre_token_context: vec![1, 2],
                post_token_context: vec![2, 3],
                effective_token_ids: vec![3],
                fingerprint: 0,
                state: Arc::clone(&state),
            };
            assert!(!state.canceled.load(Ordering::Acquire));
        }
        assert!(
            state.canceled.load(Ordering::Acquire),
            "dropping an unconsumed GgufPleReadaheadTicket must cancel pending prefetch work"
        );
    }
}
