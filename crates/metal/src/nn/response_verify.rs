//! Host dispatch wrappers for GPU response-only penalty transforms and
//! single-pass online entropy / exact prefix acceptance (`sampling.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{ensure_disjoint_buffers, Buffer, Encoder, GpuError};

/// Kernel file stem for the portable GPU sampling / verification library (`genie.metallib`).
pub const SAMPLING_KERNEL_STEM: &str = "sampling";

/// Multi-row (`rows <= 32`) response-only penalty transform in exact upstream FP32 order:
/// `frequency -> presence -> repetition -> row_stop_bias -> row_think_bias -> banned_token_id`.
pub const SAMPLE_RESPONSE_PENALTIES_F32_KERNEL: &str = "sample_response_penalties_f32";

/// Pass 1 of single-pass zero-writeback fused penalty + online `(m, id, Z, M)` reduction.
pub const SAMPLE_VERIFY_ENTROPY_PARTIAL_F32_KERNEL: &str = "sample_verify_entropy_partial_f32";

/// Pass 2 of single-pass online entropy / exact candidate verification and greedy argmax extraction.
pub const SAMPLE_VERIFY_ENTROPY_FINAL_F32_KERNEL: &str = "sample_verify_entropy_final_f32";

/// All response-penalty and verification entry points added to `sampling.metal`.
pub const RESPONSE_VERIFY_KERNELS: &[&str] = &[
    SAMPLE_RESPONSE_PENALTIES_F32_KERNEL,
    SAMPLE_VERIFY_ENTROPY_PARTIAL_F32_KERNEL,
    SAMPLE_VERIFY_ENTROPY_FINAL_F32_KERNEL,
];

/// Maximum rows per [`encode_sample_response_penalties`] launch (`LowConfidence` width `32`).
pub const MAX_RESPONSE_PENALTY_ROWS: usize = 32;

/// Maximum deduplicated stop token IDs supported in [`SampleResponsePenaltyParams`].
pub const MAX_RESPONSE_STOP_TOKENS: usize = 16;

/// Maximum rows per [`encode_sample_verify_entropy`] launch (`Self-Speculative` width `16`).
pub const MAX_VERIFY_ENTROPY_ROWS: usize = 16;

/// Maximum vocab tiles per row in `sample_verify_entropy_partial_f32`.
pub const MAX_VERIFY_ENTROPY_TILES: usize = 64;

/// Target vocabulary elements per tile when sizing `num_tiles`.
pub const VERIFY_ENTROPY_ELEMS_PER_TILE: usize = 4096;

/// Sentinel token ID indicating "no token" for optional `think_end_token_id` or `banned_token_id`.
pub const RESPONSE_TOKEN_NONE: u32 = u32::MAX;

/// Default maximum probability cap for entropy acceptance (`min(ratio, delta * exp(-H))`).
pub const DEFAULT_VERIFY_ENTROPY_RATIO: f32 = 0.9;

/// Default entropy multiplier for entropy acceptance (`min(ratio, delta * exp(-H))`).
pub const DEFAULT_VERIFY_ENTROPY_DELTA: f32 = 0.6;

const RESPONSE_VERIFY_TG_THREADS: usize = 256;

/// Kernel-list collector for callers registering response-penalty and entropy-verify pipelines.
pub fn required_response_verify_kernels() -> Vec<&'static str> {
    RESPONSE_VERIFY_KERNELS.to_vec()
}

/// Candidate verification acceptance policy for [`encode_sample_verify_entropy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerifyAcceptMode {
    /// Lossless exact greedy acceptance (`draft_token == argmax`).
    #[default]
    Exact = 0,
    /// Entropy-adaptive acceptance (`p(draft_token) >= min(entropy_ratio, entropy_delta * exp(-H))`).
    Entropy = 1,
}

metal_params! {
    /// Mirrors `struct SampleResponsePenaltyParams` in `crates/metal/kernels/sampling.metal`.
    pub(crate) struct SampleResponsePenaltyParams {
        pub vocab_size: u32,
        pub rows: u32,
        pub has_counts: u32,
        pub num_stop_tokens: u32,
        pub frequency_penalty: f32,
        pub presence_penalty: f32,
        pub repetition_penalty: f32,
        pub think_end_token_id: u32,
        pub banned_token_id: u32,
        pub pad0: u32,
        pub pad1: u32,
        pub pad2: u32,
        pub stop_token_ids: [u32; MAX_RESPONSE_STOP_TOKENS],
        pub row_stop_bias: [f32; MAX_RESPONSE_PENALTY_ROWS],
        pub row_think_bias: [f32; MAX_RESPONSE_PENALTY_ROWS],
    }
}
const _: () = assert!(size_of::<SampleResponsePenaltyParams>() == 368);

metal_params! {
    /// Mirrors `struct SampleVerifyEntropyParams` in `crates/metal/kernels/sampling.metal`.
    pub(crate) struct SampleVerifyEntropyParams {
        pub penalty: SampleResponsePenaltyParams,
        pub num_tiles: u32,
        pub draft_len: u32,
        pub mode: u32,
        pub entropy_ratio: f32,
        pub entropy_delta: f32,
        pub pad0: u32,
        pub pad1: u32,
        pub pad2: u32,
        pub draft_tokens: [u32; MAX_VERIFY_ENTROPY_ROWS],
    }
}
const _: () = assert!(size_of::<SampleVerifyEntropyParams>() == 464);

/// Model-agnostic response-only penalty configuration over `rows` logit rows.
#[derive(Clone, Copy)]
pub struct ResponsePenaltyConfig<'a> {
    /// Vocabulary width (`>= 1`).
    pub vocab_size: usize,
    /// Number of rows (`1..=32` for penalties, `1..=16` for entropy verify).
    pub rows: usize,
    /// Committed-response frequency penalty (`val -= count * frequency_penalty`).
    pub frequency_penalty: f32,
    /// Committed-response presence penalty (`val -= presence_penalty` when `count > 0`).
    pub presence_penalty: f32,
    /// Committed-response repetition divisor/multiplier (`val < 0 ? val * rep : val / rep`).
    pub repetition_penalty: f32,
    /// Stop/EOS token IDs receiving `row_stop_bias[r]` (`len <= 16`).
    pub stop_token_ids: &'a [u32],
    /// Per-row additive stop bias (`len == rows`).
    pub row_stop_bias: &'a [f32],
    /// Optional think-close token ID receiving `row_think_bias[r]`.
    pub think_end_token_id: Option<u32>,
    /// Per-row additive think-close bias (`len == rows`).
    pub row_think_bias: &'a [f32],
    /// Optional token ID forced to `-INFINITY` (e.g., `<|mask|>`).
    pub banned_token_id: Option<u32>,
}

/// Launch configuration and buffers for [`encode_sample_response_penalties`].
#[derive(Clone, Copy)]
pub struct ResponsePenaltyLaunch<'a> {
    /// Penalty scalars, token IDs, and per-row bias vectors.
    pub config: ResponsePenaltyConfig<'a>,
    /// Input `[rows, vocab_size]` `f32` logits (may alias `out_logits`).
    pub in_logits: &'a Buffer,
    /// Optional `[vocab_size]` `u32` committed-response counts (`None` when all zero / inactive).
    pub counts: Option<&'a Buffer>,
    /// Output `[rows, vocab_size]` `f32` penalized logits (may alias `in_logits`).
    pub out_logits: &'a Buffer,
}

/// Launch configuration and buffers for [`encode_sample_verify_entropy`].
#[derive(Clone, Copy)]
pub struct VerifyEntropyLaunch<'a> {
    /// Penalty scalars, token IDs, and per-row bias vectors (`rows <= 16`).
    pub config: ResponsePenaltyConfig<'a>,
    /// Acceptance policy (`Exact` or `Entropy`).
    pub mode: VerifyAcceptMode,
    /// Entropy acceptance ceiling (`0.9` default).
    pub entropy_ratio: f32,
    /// Entropy acceptance slope (`0.6` default).
    pub entropy_delta: f32,
    /// Draft candidate tokens `[0..draft_len]` verified against rows `0..draft_len` (`draft_len <= rows`).
    pub draft_tokens: &'a [u32],
    /// Input `[rows, vocab_size]` raw `f32` logits (`const`, never mutated).
    pub logits: &'a Buffer,
    /// Optional `[vocab_size]` `u32` committed-response counts.
    pub counts: Option<&'a Buffer>,
    /// Scratch `[rows * num_tiles]` `float4` partial reduction buffer (`>= verify_entropy_partial_scratch_bytes`).
    pub partial_scratch: &'a Buffer,
    /// Output `[rows]` `u32` greedy argmax token IDs per penalized row.
    pub best_tokens_out: &'a Buffer,
    /// Output `[4]` `u32` summary: `[accepted_count, next_token, raw_pass_mask, 0]`.
    pub summary_out: &'a Buffer,
    /// Output `[rows]` `float4` per-row `(p_cand, entropy_h, threshold, max_logit)` diagnostics.
    pub row_stats_out: &'a Buffer,
}

/// Tile count (`1..=64`) used by [`encode_sample_verify_entropy`] for `vocab_size`.
pub fn verify_entropy_tile_count(vocab_size: usize) -> usize {
    vocab_size
        .max(1)
        .div_ceil(VERIFY_ENTROPY_ELEMS_PER_TILE)
        .clamp(1, MAX_VERIFY_ENTROPY_TILES)
}

/// Required byte size of `partial_scratch` for [`encode_sample_verify_entropy`].
pub fn verify_entropy_partial_scratch_bytes(rows: usize, vocab_size: usize) -> usize {
    rows * verify_entropy_tile_count(vocab_size) * size_of::<[f32; 4]>()
}

fn check_buf_bytes_aligned(
    label: &'static str,
    buf: &Buffer,
    needed_bytes: usize,
    align_bytes: usize,
) -> Result<(), GpuError> {
    if !buf.span_offset().is_multiple_of(align_bytes) {
        return Err(GpuError::Encode(format!(
            "{label} offset ({}) must be {align_bytes}-byte aligned",
            buf.span_offset()
        )));
    }
    if buf.len() < needed_bytes {
        return Err(GpuError::RangeOutOfBounds {
            offset: 0,
            len: needed_bytes,
            available: buf.len(),
        });
    }
    Ok(())
}

fn build_penalty_params(
    cfg: &ResponsePenaltyConfig<'_>,
    max_rows: usize,
    has_counts: bool,
) -> Result<SampleResponsePenaltyParams, GpuError> {
    if cfg.vocab_size == 0 || u32::try_from(cfg.vocab_size).is_err() {
        return Err(GpuError::Encode(format!(
            "response_penalties invalid vocab_size={}",
            cfg.vocab_size
        )));
    }
    if cfg.rows == 0 || cfg.rows > max_rows {
        return Err(GpuError::Encode(format!(
            "response_penalties rows {} must be in 1..={max_rows}",
            cfg.rows
        )));
    }
    if !cfg.frequency_penalty.is_finite() || !cfg.presence_penalty.is_finite() {
        return Err(GpuError::Encode(
            "response_penalties frequency/presence penalties must be finite".to_owned(),
        ));
    }
    if !cfg.repetition_penalty.is_finite() || cfg.repetition_penalty <= 0.0 {
        return Err(GpuError::Encode(format!(
            "response_penalties repetition_penalty must be finite and > 0, got {}",
            cfg.repetition_penalty
        )));
    }
    if cfg.stop_token_ids.len() > MAX_RESPONSE_STOP_TOKENS {
        return Err(GpuError::Encode(format!(
            "response_penalties stop_token_ids len {} exceeds {MAX_RESPONSE_STOP_TOKENS}",
            cfg.stop_token_ids.len()
        )));
    }
    if cfg.row_stop_bias.len() != cfg.rows || cfg.row_think_bias.len() != cfg.rows {
        return Err(GpuError::Encode(format!(
            "response_penalties row bias lengths ({}, {}) must equal rows={}",
            cfg.row_stop_bias.len(),
            cfg.row_think_bias.len(),
            cfg.rows
        )));
    }

    let mut stop_arr = [RESPONSE_TOKEN_NONE; MAX_RESPONSE_STOP_TOKENS];
    let mut stop_len = 0usize;
    for &id in cfg.stop_token_ids {
        if (id as usize) >= cfg.vocab_size {
            return Err(GpuError::Encode(format!(
                "response_penalties stop_token_id {id} >= vocab_size {}",
                cfg.vocab_size
            )));
        }
        if !stop_arr[..stop_len].contains(&id) {
            stop_arr[stop_len] = id;
            stop_len += 1;
        }
    }

    let think_end_token_id = match cfg.think_end_token_id {
        Some(id) if (id as usize) < cfg.vocab_size => id,
        Some(id) => {
            return Err(GpuError::Encode(format!(
                "response_penalties think_end_token_id {id} >= vocab_size {}",
                cfg.vocab_size
            )));
        }
        None => RESPONSE_TOKEN_NONE,
    };
    let banned_token_id = match cfg.banned_token_id {
        Some(id) if (id as usize) < cfg.vocab_size => id,
        Some(id) => {
            return Err(GpuError::Encode(format!(
                "response_penalties banned_token_id {id} >= vocab_size {}",
                cfg.vocab_size
            )));
        }
        None => RESPONSE_TOKEN_NONE,
    };

    let mut stop_bias_arr = [0.0f32; MAX_RESPONSE_PENALTY_ROWS];
    let mut think_bias_arr = [0.0f32; MAX_RESPONSE_PENALTY_ROWS];
    for (r, (&sb, &tb)) in cfg
        .row_stop_bias
        .iter()
        .zip(cfg.row_think_bias.iter())
        .enumerate()
    {
        if !sb.is_finite() || !tb.is_finite() {
            return Err(GpuError::Encode(format!(
                "response_penalties non-finite row bias at row {r}"
            )));
        }
        stop_bias_arr[r] = sb;
        think_bias_arr[r] = tb;
    }

    Ok(SampleResponsePenaltyParams {
        vocab_size: cfg.vocab_size as u32,
        rows: cfg.rows as u32,
        has_counts: u32::from(has_counts),
        num_stop_tokens: stop_len as u32,
        frequency_penalty: cfg.frequency_penalty,
        presence_penalty: cfg.presence_penalty,
        repetition_penalty: cfg.repetition_penalty,
        think_end_token_id,
        banned_token_id,
        pad0: 0,
        pad1: 0,
        pad2: 0,
        stop_token_ids: stop_arr,
        row_stop_bias: stop_bias_arr,
        row_think_bias: think_bias_arr,
    })
}

/// Encode vertical-tiled response-only penalty transform (`sample_response_penalties_f32`).
///
/// Supports `rows <= 32` and in-place aliasing (`out_logits == in_logits`).
pub fn encode_sample_response_penalties(
    encoder: &Encoder<'_>,
    launch: &ResponsePenaltyLaunch<'_>,
) -> Result<(), GpuError> {
    let cfg = &launch.config;
    let params = build_penalty_params(cfg, MAX_RESPONSE_PENALTY_ROWS, launch.counts.is_some())?;
    let logits_bytes = cfg
        .rows
        .checked_mul(cfg.vocab_size)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| {
            GpuError::Encode("sample_response_penalties byte length overflow".to_owned())
        })?;
    check_buf_bytes_aligned(
        "sample_response_penalties.in_logits",
        launch.in_logits,
        logits_bytes,
        size_of::<f32>(),
    )?;
    check_buf_bytes_aligned(
        "sample_response_penalties.out_logits",
        launch.out_logits,
        logits_bytes,
        size_of::<f32>(),
    )?;

    let counts_buf = match launch.counts {
        Some(c) => {
            let counts_bytes = cfg
                .vocab_size
                .checked_mul(size_of::<u32>())
                .ok_or_else(|| GpuError::Encode("counts byte length overflow".to_owned()))?;
            check_buf_bytes_aligned(
                "sample_response_penalties.counts",
                c,
                counts_bytes,
                size_of::<u32>(),
            )?;
            c
        }
        None => launch.in_logits,
    };

    encoder.bind(0, launch.in_logits);
    encoder.bind(1, counts_buf);
    encoder.bind(2, launch.out_logits);
    encoder.set_inline_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        SAMPLE_RESPONSE_PENALTIES_F32_KERNEL,
        cfg.vocab_size.div_ceil(RESPONSE_VERIFY_TG_THREADS),
        1,
        RESPONSE_VERIFY_TG_THREADS,
    )
}

/// Encode single-pass zero-writeback fused response penalties + online entropy / exact
/// candidate verification (`sample_verify_entropy_partial_f32` followed by
/// `sample_verify_entropy_final_f32`).
pub fn encode_sample_verify_entropy(
    encoder: &Encoder<'_>,
    launch: &VerifyEntropyLaunch<'_>,
) -> Result<(), GpuError> {
    let cfg = &launch.config;
    let penalty = build_penalty_params(cfg, MAX_VERIFY_ENTROPY_ROWS, launch.counts.is_some())?;
    if !launch.entropy_ratio.is_finite()
        || launch.entropy_ratio < 0.0
        || !launch.entropy_delta.is_finite()
        || launch.entropy_delta < 0.0
    {
        return Err(GpuError::Encode(format!(
            "sample_verify_entropy requires finite non-negative entropy_ratio ({}) and entropy_delta ({})",
            launch.entropy_ratio, launch.entropy_delta
        )));
    }
    if launch.draft_tokens.len() > cfg.rows || launch.draft_tokens.len() > MAX_VERIFY_ENTROPY_ROWS {
        return Err(GpuError::Encode(format!(
            "sample_verify_entropy draft_tokens len {} exceeds rows={} (max {MAX_VERIFY_ENTROPY_ROWS})",
            launch.draft_tokens.len(),
            cfg.rows
        )));
    }

    let mut draft_arr = [0u32; MAX_VERIFY_ENTROPY_ROWS];
    for (idx, &tok) in launch.draft_tokens.iter().enumerate() {
        if (tok as usize) >= cfg.vocab_size {
            return Err(GpuError::Encode(format!(
                "sample_verify_entropy draft_tokens[{idx}]={tok} >= vocab_size {}",
                cfg.vocab_size
            )));
        }
        draft_arr[idx] = tok;
    }

    let logits_bytes = cfg
        .rows
        .checked_mul(cfg.vocab_size)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("sample_verify_entropy logits byte overflow".to_owned()))?;
    check_buf_bytes_aligned(
        "sample_verify_entropy.logits",
        launch.logits,
        logits_bytes,
        size_of::<f32>(),
    )?;

    let counts_buf = match launch.counts {
        Some(c) => {
            let counts_bytes = cfg
                .vocab_size
                .checked_mul(size_of::<u32>())
                .ok_or_else(|| GpuError::Encode("counts byte length overflow".to_owned()))?;
            check_buf_bytes_aligned(
                "sample_verify_entropy.counts",
                c,
                counts_bytes,
                size_of::<u32>(),
            )?;
            c
        }
        None => launch.logits,
    };

    let num_tiles = verify_entropy_tile_count(cfg.vocab_size);
    let partial_bytes = verify_entropy_partial_scratch_bytes(cfg.rows, cfg.vocab_size);
    let best_bytes = cfg.rows * size_of::<u32>();
    let summary_bytes = 4 * size_of::<u32>();
    let row_stats_bytes = cfg.rows * size_of::<[f32; 4]>();

    check_buf_bytes_aligned(
        "sample_verify_entropy.partial_scratch",
        launch.partial_scratch,
        partial_bytes,
        size_of::<[f32; 4]>(),
    )?;
    check_buf_bytes_aligned(
        "sample_verify_entropy.best_tokens_out",
        launch.best_tokens_out,
        best_bytes,
        size_of::<u32>(),
    )?;
    check_buf_bytes_aligned(
        "sample_verify_entropy.summary_out",
        launch.summary_out,
        summary_bytes,
        size_of::<u32>(),
    )?;
    check_buf_bytes_aligned(
        "sample_verify_entropy.row_stats_out",
        launch.row_stats_out,
        row_stats_bytes,
        size_of::<[f32; 4]>(),
    )?;

    ensure_disjoint_buffers(
        launch.partial_scratch,
        "partial_scratch",
        launch.best_tokens_out,
        "best_tokens_out",
    )?;
    ensure_disjoint_buffers(
        launch.partial_scratch,
        "partial_scratch",
        launch.summary_out,
        "summary_out",
    )?;
    ensure_disjoint_buffers(
        launch.partial_scratch,
        "partial_scratch",
        launch.row_stats_out,
        "row_stats_out",
    )?;
    ensure_disjoint_buffers(
        launch.best_tokens_out,
        "best_tokens_out",
        launch.summary_out,
        "summary_out",
    )?;
    ensure_disjoint_buffers(
        launch.best_tokens_out,
        "best_tokens_out",
        launch.row_stats_out,
        "row_stats_out",
    )?;
    ensure_disjoint_buffers(
        launch.summary_out,
        "summary_out",
        launch.row_stats_out,
        "row_stats_out",
    )?;

    let params = SampleVerifyEntropyParams {
        penalty,
        num_tiles: num_tiles as u32,
        draft_len: launch.draft_tokens.len() as u32,
        mode: launch.mode as u32,
        entropy_ratio: launch.entropy_ratio,
        entropy_delta: launch.entropy_delta,
        pad0: 0,
        pad1: 0,
        pad2: 0,
        draft_tokens: draft_arr,
    };

    encoder.bind(0, launch.logits);
    encoder.bind(1, counts_buf);
    encoder.bind(2, launch.partial_scratch);
    encoder.set_inline_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        SAMPLE_VERIFY_ENTROPY_PARTIAL_F32_KERNEL,
        num_tiles,
        cfg.rows,
        RESPONSE_VERIFY_TG_THREADS,
    )?;

    encoder.bind(0, launch.logits);
    encoder.bind(1, counts_buf);
    encoder.bind(2, launch.partial_scratch);
    encoder.bind(3, launch.best_tokens_out);
    encoder.bind(4, launch.summary_out);
    encoder.bind(5, launch.row_stats_out);
    encoder.set_inline_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        SAMPLE_VERIFY_ENTROPY_FINAL_F32_KERNEL,
        1,
        1,
        RESPONSE_VERIFY_TG_THREADS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn response_verify_params_match_expected_byte_sizes() {
        assert_eq!(size_of::<SampleResponsePenaltyParams>(), 368);
        assert_eq!(size_of::<SampleVerifyEntropyParams>(), 464);
    }

    #[test]
    fn response_verify_wrappers_reject_invalid_configs_and_bounds() {
        let Ok(dev) = Device::open(&required_response_verify_kernels()) else {
            return;
        };
        let vocab = 512usize;
        let rows = 4usize;
        let logits = dev.buffer(rows * vocab * size_of::<f32>()).unwrap();
        let out_logits = dev.buffer(rows * vocab * size_of::<f32>()).unwrap();
        let counts = dev.buffer(vocab * size_of::<u32>()).unwrap();
        let partial = dev
            .buffer(verify_entropy_partial_scratch_bytes(rows, vocab))
            .unwrap();
        let best = dev.buffer(rows * size_of::<u32>()).unwrap();
        let summary = dev.buffer(4 * size_of::<u32>()).unwrap();
        let row_stats = dev.buffer(rows * size_of::<[f32; 4]>()).unwrap();
        let tiny = dev.buffer(4).unwrap();
        let biases = vec![0.0f32; rows];

        let cfg = ResponsePenaltyConfig {
            vocab_size: vocab,
            rows,
            frequency_penalty: 0.2,
            presence_penalty: 0.5,
            repetition_penalty: 1.1,
            stop_token_ids: &[10, 20],
            row_stop_bias: &biases,
            think_end_token_id: Some(30),
            row_think_bias: &biases,
            banned_token_id: Some(40),
        };

        let enc = dev.encode().unwrap();

        // vocab_size == 0 rejected.
        assert!(encode_sample_response_penalties(
            &enc,
            &ResponsePenaltyLaunch {
                config: ResponsePenaltyConfig {
                    vocab_size: 0,
                    ..cfg
                },
                in_logits: &logits,
                counts: Some(&counts),
                out_logits: &out_logits,
            }
        )
        .is_err());

        // rows > 32 rejected for response penalties.
        assert!(encode_sample_response_penalties(
            &enc,
            &ResponsePenaltyLaunch {
                config: ResponsePenaltyConfig {
                    rows: 33,
                    row_stop_bias: &[0.0; 33],
                    row_think_bias: &[0.0; 33],
                    ..cfg
                },
                in_logits: &logits,
                counts: Some(&counts),
                out_logits: &out_logits,
            }
        )
        .is_err());

        // draft_tokens[r] >= vocab_size rejected.
        assert!(encode_sample_verify_entropy(
            &enc,
            &VerifyEntropyLaunch {
                config: cfg,
                mode: VerifyAcceptMode::Entropy,
                entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
                entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
                draft_tokens: &[1, vocab as u32],
                logits: &logits,
                counts: Some(&counts),
                partial_scratch: &partial,
                best_tokens_out: &best,
                summary_out: &summary,
                row_stats_out: &row_stats,
            }
        )
        .is_err());

        // rows > 16 rejected for verify entropy.
        assert!(encode_sample_verify_entropy(
            &enc,
            &VerifyEntropyLaunch {
                config: ResponsePenaltyConfig {
                    rows: 17,
                    row_stop_bias: &[0.0; 17],
                    row_think_bias: &[0.0; 17],
                    ..cfg
                },
                mode: VerifyAcceptMode::Exact,
                entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
                entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
                draft_tokens: &[1, 2],
                logits: &logits,
                counts: Some(&counts),
                partial_scratch: &partial,
                best_tokens_out: &best,
                summary_out: &summary,
                row_stats_out: &row_stats,
            }
        )
        .is_err());

        // Undersized scratch rejected.
        assert!(matches!(
            encode_sample_verify_entropy(
                &enc,
                &VerifyEntropyLaunch {
                    config: cfg,
                    mode: VerifyAcceptMode::Entropy,
                    entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
                    entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
                    draft_tokens: &[1, 2],
                    logits: &logits,
                    counts: Some(&counts),
                    partial_scratch: &tiny,
                    best_tokens_out: &best,
                    summary_out: &summary,
                    row_stats_out: &row_stats,
                }
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        drop(enc);

        for &kernel in required_response_verify_kernels().iter() {
            let max_tg = dev
                .max_threads_per_threadgroup(kernel)
                .unwrap_or_else(|| panic!("missing PSO for {kernel}"));
            assert!(max_tg >= RESPONSE_VERIFY_TG_THREADS);
        }
    }
}
