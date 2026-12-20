#![forbid(unsafe_code)]

//! Dual alignment heads (`aux_ctc.heads.8` 80 ms CTC head + `aux_ctc.boundary_head`
//! 10 ms dense dilated Conv1d / masked GroupNorm head) and exact CPU Viterbi +
//! boundary-placement DP forced aligner matching `CohereAsrV2Processor`.

use std::collections::BTreeSet;

use metal::nn::{
    encode_bias_add_scale_residual_f32, encode_conv1d_dilated_dense_f32,
    encode_masked_group_norm_f32, BiasResidualLaunch, Buffer, ConvActivation,
    DilatedDenseConv1dLaunch, Encoder, GpuError, LinearScratch, MaskedGroupNormLaunch, ParamDtype,
};
use thiserror::Error;

use crate::config::{CohereAsrV2AlignmentHeadConfig, CohereAsrV2ProcessorConfig};
use crate::encoder::encode_cohere_linear;
use crate::tokenizer::MappedCtcLabels;
use crate::weights::{BoundaryHeadGpuWeights, CohereLinear};

/// Maximum number of Viterbi backpointer cells (`128 MiB`) allocated by [`ctc_forced_align`].
pub const MAX_CTC_BACKPTR_CELLS: usize = 128 * 1024 * 1024;

/// Errors returned by low-level CTC and alignment routines on invalid bounds or workspace limits.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CohereAlignmentError {
    #[error("invalid alignment dimensions: {reason}")]
    InvalidDimensions { reason: String },
    #[error("class id {id} out of bounds for num_classes={num_classes}")]
    InvalidClassId { id: u32, num_classes: usize },
    #[error("blank id {blank_id} must not appear in CTC targets")]
    BlankInTargets { blank_id: u32 },
    #[error("insufficient frames ({num_frames}) for {needed_frames} required CTC steps")]
    InsufficientFrames {
        num_frames: usize,
        needed_frames: usize,
    },
    #[error("CTC Viterbi workspace ({requested_cells} cells) exceeds limit ({max_cells})")]
    WorkspaceLimitExceeded {
        requested_cells: usize,
        max_cells: usize,
    },
    #[error("CTC Viterbi failed to reach a finite terminal state")]
    UnreachableTerminalState,
}

/// Masked GroupNorm epsilon in `aux_ctc.boundary_head.blocks.<B>.norm`.
const BOUNDARY_GROUP_NORM_EPS: f32 = 1e-5;

/// Negative infinity sentinel matching upstream `processing_cohere_asr_v2.py` DP (`-1e18`).
const BOUNDARY_DP_UNREACHABLE: f64 = -1e18;

/// Mel spectrogram frame hop duration at `16 kHz` (`160 / 16000 = 0.01 s`).
const MEL_HOP_SECS: f64 = 0.01;

/// One timed word returned by transcription or forced alignment.
#[derive(Debug, Clone, PartialEq)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// One timed sentence/clause segment returned by transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentTimestamp {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Result of aligning one chunk or multi-chunk audio against a transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentOutcome {
    pub words: Vec<WordTimestamp>,
    pub unaligned_words: Vec<String>,
    pub alignment_error: Option<String>,
}

// ---------------------------------------------------------------------------
// GPU alignment head dispatch (`aux_ctc`)
// ---------------------------------------------------------------------------

/// Scratch buffers for `aux_ctc.boundary_head` (`[B, padded_mel_t, hidden_size]`).
pub struct BoundaryHeadScratch<'a> {
    pub bnd_a: &'a Buffer,
    pub bnd_h: &'a Buffer,
    pub bnd_norm: &'a Buffer,
    pub bnd_conv: &'a Buffer,
    pub bnd_pw: &'a Buffer,
}

/// Dispatch the 80 ms CTC head (`aux_ctc.heads.8.net.1`: `[B * t3, D] -> [B * t3, 14965]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_ctc_head(
    encoder: &Encoder<'_>,
    batch_size: usize,
    enc_seq_len: usize,
    h_layer8: &Buffer,
    ctc_head: &CohereLinear,
    ctc_logits_out: &Buffer,
    linear_scratch: LinearScratch<'_>,
    allow_bf16_tensor_act: bool,
) -> Result<(), GpuError> {
    let rows = batch_size * enc_seq_len;
    encode_cohere_linear(
        encoder,
        rows,
        h_layer8,
        ctc_head,
        ctc_logits_out,
        linear_scratch,
        allow_bf16_tensor_act,
    )?;
    let (bias, bias_dtype) = ctc_head.bias_parts();
    encode_bias_add_scale_residual_f32(
        encoder,
        &BiasResidualLaunch {
            batch_size,
            seq_len: enc_seq_len,
            cols: ctc_head.out_features,
            bias_dtype,
            scale: 1.0,
            x: ctc_logits_out,
            bias,
            residual: None,
            valid_lens: None,
            out: ctc_logits_out,
        },
    )
}

/// Dispatch the 10 ms dense dilated Conv1d + masked GroupNorm boundary head
/// (`aux_ctc.boundary_head`: `[B, padded_mel_t, 2]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_boundary_head(
    encoder: &Encoder<'_>,
    cfg: &CohereAsrV2AlignmentHeadConfig,
    num_mel_bins: usize,
    batch_size: usize,
    enc_seq_len: usize,
    padded_mel_t: usize,
    h_boundary: &Buffer,
    mel_buf: &Buffer,
    valid_mel_lens: &Buffer,
    weights: &BoundaryHeadGpuWeights,
    scratch: &BoundaryHeadScratch<'_>,
    boundary_logits_out: &Buffer,
    linear_scratch: LinearScratch<'_>,
    allow_bf16_tensor_act: bool,
) -> Result<(), GpuError> {
    debug_assert_eq!(enc_seq_len * 8, padded_mel_t);
    let enc_rows = batch_size * enc_seq_len;
    let mel_rows = batch_size * padded_mel_t;
    let aln_h = cfg.hidden_size;
    let aln_k = cfg.kernel_size;
    let half_k = aln_k / 2;
    let block_act = match cfg.hidden_act.as_str() {
        "silu" => ConvActivation::Silu,
        _ => ConvActivation::GeluExact,
    };

    // Step 1: Pre-tiled 8x encoder upsample + subframe embedding fold:
    // `[B * enc_seq_len, enc_d] -> [B * enc_seq_len, 8 * aln_h] == [B, padded_mel_t, aln_h]`.
    encode_cohere_linear(
        encoder,
        enc_rows,
        h_boundary,
        &weights.enc_proj_8x,
        scratch.bnd_a,
        linear_scratch,
        allow_bf16_tensor_act,
    )?;
    let (ep_bias, ep_bias_dtype) = weights.enc_proj_8x.bias_parts();
    encode_bias_add_scale_residual_f32(
        encoder,
        &BiasResidualLaunch {
            batch_size,
            seq_len: enc_seq_len,
            cols: weights.enc_proj_8x.out_features,
            bias_dtype: ep_bias_dtype,
            scale: 1.0,
            x: scratch.bnd_a,
            bias: ep_bias,
            residual: None,
            valid_lens: None,
            out: scratch.bnd_a,
        },
    )?;

    // Step 2: `mel_proj` (`k=5, dilation=1, padding=2, act=None`) + residual `bnd_a`, masked to `valid_mel_lens`.
    encode_conv1d_dilated_dense_f32(
        encoder,
        &DilatedDenseConv1dLaunch {
            batch_size,
            seq_len: padded_mel_t,
            in_channels: num_mel_bins,
            out_channels: aln_h,
            kernel_size: aln_k,
            dilation: 1,
            padding: half_k,
            activation: ConvActivation::None,
            weight_dtype: weights.mel_proj.weight_dtype,
            bias_dtype: weights.mel_proj.bias_dtype,
            x: mel_buf,
            weight: &weights.mel_proj.weight,
            bias: Some(&weights.mel_proj.bias),
            residual: Some(scratch.bnd_a),
            valid_lens: Some(valid_mel_lens),
            out: scratch.bnd_h,
        },
    )?;

    // Step 3: 4 residual dilated Conv1d + masked GroupNorm(1, 256) blocks (`dilations = [1, 2, 4, 8]`).
    for block in &weights.blocks {
        encode_masked_group_norm_f32(
            encoder,
            &MaskedGroupNormLaunch {
                batch_size,
                seq_len: padded_mel_t,
                channels: aln_h,
                num_groups: 1,
                eps: BOUNDARY_GROUP_NORM_EPS,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                x: scratch.bnd_h,
                weight: Some(&block.norm_weight),
                bias: Some(&block.norm_bias),
                valid_lens: Some(valid_mel_lens),
                scratch: Some(scratch.bnd_a),
                out: scratch.bnd_norm,
            },
        )?;
        encode_conv1d_dilated_dense_f32(
            encoder,
            &DilatedDenseConv1dLaunch {
                batch_size,
                seq_len: padded_mel_t,
                in_channels: aln_h,
                out_channels: aln_h,
                kernel_size: aln_k,
                dilation: block.dilation,
                padding: half_k * block.dilation,
                activation: block_act,
                weight_dtype: block.conv.weight_dtype,
                bias_dtype: block.conv.bias_dtype,
                x: scratch.bnd_norm,
                weight: &block.conv.weight,
                bias: Some(&block.conv.bias),
                residual: None,
                valid_lens: Some(valid_mel_lens),
                out: scratch.bnd_conv,
            },
        )?;
        encode_cohere_linear(
            encoder,
            mel_rows,
            scratch.bnd_conv,
            &block.pw,
            scratch.bnd_pw,
            linear_scratch,
            allow_bf16_tensor_act,
        )?;
        let (pw_bias, pw_bias_dtype) = block.pw.bias_parts();
        encode_bias_add_scale_residual_f32(
            encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: padded_mel_t,
                cols: aln_h,
                bias_dtype: pw_bias_dtype,
                scale: 1.0,
                x: scratch.bnd_pw,
                bias: pw_bias,
                residual: Some(scratch.bnd_h),
                valid_lens: Some(valid_mel_lens),
                out: scratch.bnd_h,
            },
        )?;
    }

    // Step 4: Classifier `out` (`[2, 256, 1]` + `bias [2]`, padded frames zeroed).
    encode_cohere_linear(
        encoder,
        mel_rows,
        scratch.bnd_h,
        &weights.out,
        boundary_logits_out,
        linear_scratch,
        allow_bf16_tensor_act,
    )?;
    let (out_bias, out_bias_dtype) = weights.out.bias_parts();
    encode_bias_add_scale_residual_f32(
        encoder,
        &BiasResidualLaunch {
            batch_size,
            seq_len: padded_mel_t,
            cols: weights.out.out_features,
            bias_dtype: out_bias_dtype,
            scale: 1.0,
            x: boundary_logits_out,
            bias: out_bias,
            residual: None,
            valid_lens: Some(valid_mel_lens),
            out: boundary_logits_out,
        },
    )
}

// ---------------------------------------------------------------------------
// CPU Viterbi CTC Forced Alignment & 10 ms Boundary-Placement DP
// ---------------------------------------------------------------------------

/// Compute numerically stable row-wise `log_softmax` over `[num_frames, vocab_size]`.
pub fn log_softmax_rows(
    logits: &[f32],
    num_frames: usize,
    vocab_size: usize,
) -> Result<Vec<f32>, CohereAlignmentError> {
    if vocab_size == 0 {
        return Err(CohereAlignmentError::InvalidDimensions {
            reason: "vocab_size must be > 0".to_owned(),
        });
    }
    let needed = num_frames.checked_mul(vocab_size).ok_or_else(|| {
        CohereAlignmentError::InvalidDimensions {
            reason: format!("num_frames ({num_frames}) * vocab_size ({vocab_size}) overflow"),
        }
    })?;
    if logits.len() < needed {
        return Err(CohereAlignmentError::InvalidDimensions {
            reason: format!(
                "logits length ({}) < num_frames ({num_frames}) * vocab_size ({vocab_size}) = {needed}",
                logits.len()
            ),
        });
    }

    let mut out = vec![0.0_f32; needed];
    for t in 0..num_frames {
        let row_in = &logits[t * vocab_size..(t + 1) * vocab_size];
        let row_out = &mut out[t * vocab_size..(t + 1) * vocab_size];
        let mut max_v = f32::NEG_INFINITY;
        for &v in row_in {
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum_exp = 0.0_f64;
        for &v in row_in {
            sum_exp += f64::from(v - max_v).exp();
        }
        let log_sum = f64::from(max_v) + sum_exp.ln();
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            *dst = (f64::from(v) - log_sum) as f32;
        }
    }
    Ok(out)
}

/// Exact `torchaudio.functional.forced_align` CTC Viterbi aligner.
///
/// `log_probs` has row-major shape `[num_frames, num_classes]`.
/// `targets` has length `L >= 1` and contains no `blank_id`.
/// Requires `num_frames >= targets.len() + adjacent_repeats`, all IDs `< num_classes`,
/// and `num_frames * (2 * L + 1) <= MAX_CTC_BACKPTR_CELLS`.
pub fn ctc_forced_align(
    log_probs: &[f32],
    num_frames: usize,
    num_classes: usize,
    targets: &[u32],
    blank_id: u32,
) -> Result<Vec<u32>, CohereAlignmentError> {
    let l = targets.len();
    if l == 0 || num_frames == 0 || num_classes == 0 {
        return Err(CohereAlignmentError::InvalidDimensions {
            reason: format!(
                "non-empty targets ({l}), num_frames ({num_frames}), and num_classes ({num_classes}) required"
            ),
        });
    }
    let needed_lp = num_frames.checked_mul(num_classes).ok_or_else(|| {
        CohereAlignmentError::InvalidDimensions {
            reason: format!("num_frames ({num_frames}) * num_classes ({num_classes}) overflow"),
        }
    })?;
    if log_probs.len() < needed_lp {
        return Err(CohereAlignmentError::InvalidDimensions {
            reason: format!(
                "log_probs length ({}) < num_frames ({num_frames}) * num_classes ({num_classes}) = {needed_lp}",
                log_probs.len()
            ),
        });
    }
    if (blank_id as usize) >= num_classes {
        return Err(CohereAlignmentError::InvalidClassId {
            id: blank_id,
            num_classes,
        });
    }
    for &tok in targets {
        if (tok as usize) >= num_classes {
            return Err(CohereAlignmentError::InvalidClassId {
                id: tok,
                num_classes,
            });
        }
        if tok == blank_id {
            return Err(CohereAlignmentError::BlankInTargets { blank_id });
        }
    }

    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    let needed_frames = l.saturating_add(repeats);
    if num_frames < needed_frames {
        return Err(CohereAlignmentError::InsufficientFrames {
            num_frames,
            needed_frames,
        });
    }

    let num_states = l
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| CohereAlignmentError::InvalidDimensions {
            reason: format!("CTC state count overflow for targets.len()={l}"),
        })?;
    let backptr_cells =
        num_frames
            .checked_mul(num_states)
            .ok_or(CohereAlignmentError::WorkspaceLimitExceeded {
                requested_cells: usize::MAX,
                max_cells: MAX_CTC_BACKPTR_CELLS,
            })?;
    if backptr_cells > MAX_CTC_BACKPTR_CELLS {
        return Err(CohereAlignmentError::WorkspaceLimitExceeded {
            requested_cells: backptr_cells,
            max_cells: MAX_CTC_BACKPTR_CELLS,
        });
    }

    let mut ext = vec![blank_id; num_states];
    for (k, &tok) in targets.iter().enumerate() {
        ext[2 * k + 1] = tok;
    }

    // Backward reachability: minimum remaining transitions needed from state `s`
    // to reach a valid terminal state `{S - 2, S - 1}`.
    let mut rem_rep = vec![0usize; l];
    for k in (0..l.saturating_sub(1)).rev() {
        rem_rep[k] = rem_rep[k + 1] + usize::from(targets[k] == targets[k + 1]);
    }
    let mut min_steps = vec![0usize; num_states];
    for k in 0..l {
        min_steps[2 * k] = (l - k) + rem_rep[k];
        min_steps[2 * k + 1] = (l - 1 - k) + rem_rep[k];
    }
    min_steps[2 * l] = 0;

    let mut alpha_prev = vec![f32::NEG_INFINITY; num_states];
    let mut alpha_curr = vec![f32::NEG_INFINITY; num_states];
    // Backpointer step delta `0 => s`, `1 => s - 1`, `2 => s - 2`.
    let mut backptr = vec![0u8; backptr_cells];

    let steps_left_0 = num_frames - 1;
    for s in 0..2.min(num_states) {
        if min_steps[s] <= steps_left_0 {
            let cls = ext[s] as usize;
            alpha_prev[s] = log_probs[cls];
        }
    }

    for t in 1..num_frames {
        let steps_left = num_frames - 1 - t;
        let row = &log_probs[t * num_classes..(t + 1) * num_classes];
        let bp_row = &mut backptr[t * num_states..(t + 1) * num_states];
        for s in 0..num_states {
            if min_steps[s] > steps_left {
                alpha_curr[s] = f32::NEG_INFINITY;
                continue;
            }
            let x0 = alpha_prev[s];
            let x1 = if s >= 1 {
                alpha_prev[s - 1]
            } else {
                f32::NEG_INFINITY
            };
            let x2 = if (s & 1) == 1 && s >= 3 && ext[s] != ext[s - 2] {
                alpha_prev[s - 2]
            } else {
                f32::NEG_INFINITY
            };

            // Exact torchaudio C++ tie-breaking priority: x2 > x1 && x2 > x0 -> 2;
            // else if x1 > x0 && x1 >= x2 -> 1; else -> 0.
            let (best, delta) = if x2 > x1 && x2 > x0 {
                (x2, 2u8)
            } else if x1 > x0 && x1 >= x2 {
                (x1, 1u8)
            } else {
                (x0, 0u8)
            };
            let cls = ext[s] as usize;
            alpha_curr[s] = best + row[cls];
            bp_row[s] = delta;
        }
        std::mem::swap(&mut alpha_prev, &mut alpha_curr);
    }

    let mut cur_s = if num_states >= 2 && alpha_prev[num_states - 2] > alpha_prev[num_states - 1] {
        num_states - 2
    } else {
        num_states - 1
    };
    if !alpha_prev[cur_s].is_finite() {
        return Err(CohereAlignmentError::UnreachableTerminalState);
    }

    let mut frame_labels = vec![blank_id; num_frames];
    for t in (0..num_frames).rev() {
        frame_labels[t] = ext[cur_s];
        if t > 0 {
            let delta = backptr[t * num_states + cur_s] as usize;
            cur_s -= delta;
        }
    }
    Ok(frame_labels)
}

/// Group maximal contiguous non-blank runs `[start, end)` in `frame_labels`.
pub fn merge_ctc_tokens(frame_labels: &[u32], blank_id: u32) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < frame_labels.len() {
        let tok = frame_labels[i];
        let mut j = i + 1;
        while j < frame_labels.len() && frame_labels[j] == tok {
            j += 1;
        }
        if tok != blank_id {
            spans.push((i, j));
        }
        i = j;
    }
    spans
}

/// Collect the sorted unique CTC class IDs `{mapped.labels} ∪ {blank_id}` needed
/// for Viterbi forced alignment, along with `blank_local` and `local_labels`
/// remapped into `0..classes.len()`.
pub fn collect_unique_ctc_classes(
    mapped: &MappedCtcLabels,
    blank_id: u32,
    ctc_vocab_size: usize,
) -> Result<(Vec<u32>, u32, Vec<u32>), CohereAlignmentError> {
    let mut class_set: BTreeSet<u32> = mapped.labels.iter().copied().collect();
    class_set.insert(blank_id);
    let classes: Vec<u32> = class_set.into_iter().collect();
    if let Some(&bad) = classes.iter().find(|&&c| (c as usize) >= ctc_vocab_size) {
        return Err(CohereAlignmentError::InvalidClassId {
            id: bad,
            num_classes: ctc_vocab_size,
        });
    }
    let blank_local = classes
        .binary_search(&blank_id)
        .expect("blank_id inserted into class_set") as u32;
    let local_labels: Vec<u32> = mapped
        .labels
        .iter()
        .map(|tok| {
            classes
                .binary_search(tok)
                .expect("mapped label inserted into class_set") as u32
        })
        .collect();
    Ok((classes, blank_local, local_labels))
}

/// Align one chunk using compact GPU-gathered log-probabilities (`[num_frames, num_cols]`)
/// computed for `classes = sorted({mapped.labels} ∪ {blank_id})`.
#[allow(clippy::too_many_arguments)]
pub fn align_chunk_mapped_gathered(
    mapped: &MappedCtcLabels,
    blank_id: u32,
    processor_cfg: &CohereAsrV2ProcessorConfig,
    classes: &[u32],
    gathered_log_probs: &[f32],
    valid_mel_frames: usize,
    boundary_logits: Option<&[f32]>,
) -> AlignmentOutcome {
    if mapped.labels.is_empty() {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: Vec::new(),
            alignment_error: None,
        };
    }

    let num_frames = valid_mel_frames.div_ceil(8);
    let num_cols = classes.len();
    let needed = mapped.labels.len() + mapped.repeats;
    let split = if num_frames >= needed {
        1usize
    } else if num_frames * 2 >= needed {
        2usize
    } else {
        let unaligned_words = timeable_words(mapped, 0);
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words,
            alignment_error: Some(format!(
                "{num_frames} frames are too few for {} CTC labels with {} adjacent repeats, even with each frame split in two.",
                mapped.labels.len(),
                mapped.repeats
            )),
        };
    };

    if gathered_log_probs.len() < num_frames * num_cols || num_cols == 0 {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: timeable_words(mapped, 0),
            alignment_error: Some(format!(
                "gathered log_probs too short: got {}, expected {}",
                gathered_log_probs.len(),
                num_frames * num_cols
            )),
        };
    }

    let Some(blank_local) = classes.binary_search(&blank_id).ok().map(|i| i as u32) else {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: timeable_words(mapped, 0),
            alignment_error: Some(format!("blank_id {blank_id} missing from gathered classes")),
        };
    };
    let mut local_labels = Vec::with_capacity(mapped.labels.len());
    for &tok in &mapped.labels {
        match classes.binary_search(&tok) {
            Ok(idx) => local_labels.push(idx as u32),
            Err(_) => {
                return AlignmentOutcome {
                    words: Vec::new(),
                    unaligned_words: timeable_words(mapped, 0),
                    alignment_error: Some(format!("label {tok} missing from gathered classes")),
                };
            }
        }
    }

    let doubled_storage;
    let (eff_log_probs, eff_frames) = if split == 1 {
        (&gathered_log_probs[..num_frames * num_cols], num_frames)
    } else {
        let mut doubled = Vec::with_capacity(num_frames * 2 * num_cols);
        for t in 0..num_frames {
            let row = &gathered_log_probs[t * num_cols..(t + 1) * num_cols];
            doubled.extend_from_slice(row);
            doubled.extend_from_slice(row);
        }
        doubled_storage = doubled;
        (doubled_storage.as_slice(), num_frames * 2)
    };

    let frame_labels = match ctc_forced_align(
        eff_log_probs,
        eff_frames,
        num_cols,
        &local_labels,
        blank_local,
    ) {
        Ok(fl) => fl,
        Err(err) => {
            return AlignmentOutcome {
                words: Vec::new(),
                unaligned_words: timeable_words(mapped, 0),
                alignment_error: Some(err.to_string()),
            };
        }
    };

    let step = 8 / split;
    let label_spans: Vec<(usize, usize)> = merge_ctc_tokens(&frame_labels, blank_local)
        .into_iter()
        .map(|(s, e)| (s * step, e * step))
        .collect();

    let (words, alignment_error) = time_words(
        mapped,
        &label_spans,
        valid_mel_frames,
        boundary_logits,
        processor_cfg,
    );
    AlignmentOutcome {
        words,
        unaligned_words: Vec::new(),
        alignment_error,
    }
}

/// Multi-chunk reference forced alignment using compact GPU-gathered log-probabilities
/// (`[chunk_enc_frames[c], classes.len()]` per chunk).
#[allow(clippy::too_many_arguments)]
pub fn align_text_across_chunks_mapped_gathered(
    mapped: &MappedCtcLabels,
    blank_id: u32,
    processor_cfg: &CohereAsrV2ProcessorConfig,
    classes: &[u32],
    chunk_gathered_log_probs: &[&[f32]],
    chunk_valid_mel_frames: &[usize],
    chunk_boundary_logits: Option<&[&[f32]]>,
) -> AlignmentOutcome {
    if mapped.labels.is_empty() || chunk_gathered_log_probs.is_empty() {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: Vec::new(),
            alignment_error: None,
        };
    }
    if chunk_valid_mel_frames.len() != chunk_gathered_log_probs.len() {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: timeable_words(mapped, 0),
            alignment_error: Some(format!(
                "chunk_valid_mel_frames length ({}) does not match chunk_gathered_log_probs length ({})",
                chunk_valid_mel_frames.len(),
                chunk_gathered_log_probs.len()
            )),
        };
    }
    if let Some(boundary) = chunk_boundary_logits {
        if boundary.len() != chunk_gathered_log_probs.len() {
            return AlignmentOutcome {
                words: Vec::new(),
                unaligned_words: timeable_words(mapped, 0),
                alignment_error: Some(format!(
                    "chunk_boundary_logits length ({}) does not match chunk_gathered_log_probs length ({})",
                    boundary.len(),
                    chunk_gathered_log_probs.len()
                )),
            };
        }
    }
    if chunk_gathered_log_probs.len() == 1 {
        return align_chunk_mapped_gathered(
            mapped,
            blank_id,
            processor_cfg,
            classes,
            chunk_gathered_log_probs[0],
            chunk_valid_mel_frames[0],
            chunk_boundary_logits.map(|b| b[0]),
        );
    }

    let num_chunks = chunk_gathered_log_probs.len();
    let num_cols = classes.len();
    let chunk_enc_frames: Vec<usize> = chunk_valid_mel_frames
        .iter()
        .map(|&m| m.div_ceil(8))
        .collect();

    for (c_idx, (&lp, &nf)) in chunk_gathered_log_probs
        .iter()
        .zip(chunk_enc_frames.iter())
        .enumerate()
    {
        if nf
            .checked_mul(num_cols)
            .is_none_or(|needed| lp.len() < needed)
        {
            return AlignmentOutcome {
                words: Vec::new(),
                unaligned_words: timeable_words(mapped, 0),
                alignment_error: Some(format!(
                    "chunk {c_idx} gathered_log_probs length {} < {} * {} frames*classes",
                    lp.len(),
                    nf,
                    num_cols
                )),
            };
        }
    }

    let Some(blank_local_global) = classes.binary_search(&blank_id).ok().map(|i| i as u32) else {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: timeable_words(mapped, 0),
            alignment_error: Some(format!("blank_id {blank_id} missing from gathered classes")),
        };
    };

    let mut enc_label_spans: Vec<(usize, usize)> = Vec::new();
    let mut first_chunk = 0usize;
    let mut first_label = 0usize;

    for cut in 1..=num_chunks {
        if first_label >= mapped.labels.len() {
            break;
        }
        let win_end_chunk = (cut + 2).min(num_chunks);
        let reaches_end = win_end_chunk == num_chunks;
        let window_frames: usize = chunk_enc_frames[first_chunk..win_end_chunk].iter().sum();
        let cut_frames: usize = chunk_enc_frames[first_chunk..cut].iter().sum();

        let end_label = first_label
            .saturating_add(window_frames)
            .saturating_add(1)
            .min(mapped.labels.len());
        let piece_labels = &mapped.labels[first_label..end_label];
        if piece_labels.is_empty() {
            break;
        }
        let piece_repeats = piece_labels.windows(2).filter(|w| w[0] == w[1]).count();

        let mut sub_cols_set: BTreeSet<usize> = BTreeSet::new();
        sub_cols_set.insert(blank_local_global as usize);
        for &tok in piece_labels {
            match classes.binary_search(&tok) {
                Ok(idx) => {
                    sub_cols_set.insert(idx);
                }
                Err(_) => {
                    let first_word = aligned_word_prefix_for_labels(mapped, first_label);
                    return AlignmentOutcome {
                        words: Vec::new(),
                        unaligned_words: timeable_words(mapped, first_word),
                        alignment_error: Some(format!(
                            "CTC class id {tok} missing from gathered classes"
                        )),
                    };
                }
            }
        }
        let sub_cols: Vec<usize> = sub_cols_set.into_iter().collect();
        let num_cls = sub_cols.len();
        let blank_local = sub_cols
            .binary_search(&(blank_local_global as usize))
            .expect("blank_local_global inserted") as u32;
        let local_targets: Vec<u32> = piece_labels
            .iter()
            .map(|tok| {
                let gidx = classes.binary_search(tok).expect("label present");
                sub_cols.binary_search(&gidx).expect("sub_col inserted") as u32
            })
            .collect();

        let free_frames = if !reaches_end
            || end_label < mapped.labels.len()
            || window_frames < piece_labels.len() + piece_repeats
        {
            piece_labels.len() + piece_repeats
        } else {
            0
        };
        let total_t = window_frames + free_frames;
        let mut reduced = vec![0.0_f32; total_t * num_cls];
        let mut row_cursor = 0usize;
        for c_idx in first_chunk..win_end_chunk {
            let nf = chunk_enc_frames[c_idx];
            let lp = chunk_gathered_log_probs[c_idx];
            for t in 0..nf {
                let src = &lp[t * num_cols..(t + 1) * num_cols];
                let dst = &mut reduced[row_cursor * num_cls..(row_cursor + 1) * num_cls];
                for (j, &col_pos) in sub_cols.iter().enumerate() {
                    dst[j] = src[col_pos];
                }
                row_cursor += 1;
            }
        }

        let Ok(frame_labels) =
            ctc_forced_align(&reduced, total_t, num_cls, &local_targets, blank_local)
        else {
            continue;
        };

        let end_frame = cut_frames;
        if cut < num_chunks
            && !(end_frame > 0
                && end_frame < frame_labels.len()
                && frame_labels[end_frame - 1] == blank_local
                && frame_labels[end_frame] == blank_local)
        {
            continue;
        }

        let offset: usize = chunk_enc_frames[..first_chunk].iter().sum();
        let kept = merge_ctc_tokens(&frame_labels[..end_frame.min(window_frames)], blank_local);
        for (s, e) in &kept {
            enc_label_spans.push((offset + *s, offset + *e));
        }
        first_chunk = cut;
        first_label += kept.len();
    }

    finalize_multi_chunk_spans(
        mapped,
        &enc_label_spans,
        &chunk_enc_frames,
        chunk_valid_mel_frames,
        chunk_boundary_logits,
        processor_cfg,
    )
}

fn finalize_multi_chunk_spans(
    mapped: &MappedCtcLabels,
    enc_label_spans: &[(usize, usize)],
    chunk_enc_frames: &[usize],
    chunk_valid_mel_frames: &[usize],
    chunk_boundary_logits: Option<&[&[f32]]>,
    processor_cfg: &CohereAsrV2ProcessorConfig,
) -> AlignmentOutcome {
    let mut frame_starts = Vec::new();
    let mut chunk_ends = Vec::new();
    let mut mel_offset = 0usize;
    for (&mel_len, &enc_len) in chunk_valid_mel_frames.iter().zip(chunk_enc_frames.iter()) {
        let chunk_end = mel_offset + mel_len;
        for f in 0..enc_len {
            frame_starts.push(mel_offset + 8 * f);
            chunk_ends.push(chunk_end);
        }
        mel_offset = chunk_end;
    }

    let spec_spans: Vec<(usize, usize)> = enc_label_spans
        .iter()
        .map(|&(s, e)| {
            let start_mel = frame_starts[s];
            let last_f = e.saturating_sub(1);
            let end_mel = (frame_starts[last_f] + 8).min(chunk_ends[last_f]);
            (start_mel, end_mel)
        })
        .collect();

    let mut aligned_label_count = 0usize;
    let mut aligned_word_prefix = 0usize;
    for w_labels in &mapped.word_labels {
        if aligned_label_count + w_labels.len() > spec_spans.len() {
            break;
        }
        aligned_label_count += w_labels.len();
        aligned_word_prefix += 1;
    }

    let aligned_mapped = MappedCtcLabels {
        words: mapped.words[..aligned_word_prefix].to_vec(),
        word_labels: mapped.word_labels[..aligned_word_prefix].to_vec(),
        labels: mapped.labels[..aligned_label_count].to_vec(),
        repeats: 0,
    };
    let unaligned_words = timeable_words(mapped, aligned_word_prefix);

    let total_mel_frames: usize = chunk_valid_mel_frames.iter().sum();
    let concat_boundary: Option<Vec<f32>> = chunk_boundary_logits.and_then(|chunks| {
        if chunks.len() != chunk_valid_mel_frames.len() {
            return None;
        }
        let mut all = Vec::with_capacity(total_mel_frames.saturating_mul(2));
        for (logits, &mel_len) in chunks.iter().zip(chunk_valid_mel_frames.iter()) {
            let needed = mel_len.checked_mul(2)?;
            let slice = logits.get(..needed)?;
            all.extend_from_slice(slice);
        }
        Some(all)
    });

    let (words, boundary_err) = time_words(
        &aligned_mapped,
        &spec_spans[..aligned_label_count],
        total_mel_frames,
        concat_boundary.as_deref(),
        processor_cfg,
    );

    let alignment_error = if !unaligned_words.is_empty() {
        Some(format!(
            "The last {} words of the text could not be aligned; it may not match the audio.",
            unaligned_words.len()
        ))
    } else {
        boundary_err
    };

    AlignmentOutcome {
        words,
        unaligned_words,
        alignment_error,
    }
}

fn gather_full_ctc_log_probs(
    ctc_logits: &[f32],
    num_frames: usize,
    ctc_vocab_size: usize,
    classes: &[u32],
) -> Result<Vec<f32>, CohereAlignmentError> {
    let full = log_softmax_rows(ctc_logits, num_frames, ctc_vocab_size)?;
    let num_cols = classes.len();
    let mut gathered = Vec::with_capacity(num_frames.saturating_mul(num_cols));
    for t in 0..num_frames {
        let row = &full[t * ctc_vocab_size..(t + 1) * ctc_vocab_size];
        for &cls in classes {
            gathered.push(row[cls as usize]);
        }
    }
    Ok(gathered)
}

/// Lower-level single-chunk aligner taking pre-mapped CTC labels and full-vocab logits.
/// Gathers the unique target classes from `log_softmax_rows` and delegates directly to
/// [`align_chunk_mapped_gathered`] so CPU unit tests exercise the live production aligner.
pub fn align_chunk_mapped(
    mapped: &MappedCtcLabels,
    blank_id: u32,
    processor_cfg: &CohereAsrV2ProcessorConfig,
    ctc_logits: &[f32],
    ctc_vocab_size: usize,
    valid_mel_frames: usize,
    boundary_logits: Option<&[f32]>,
) -> AlignmentOutcome {
    if mapped.labels.is_empty() {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: Vec::new(),
            alignment_error: None,
        };
    }
    let num_frames = valid_mel_frames.div_ceil(8);
    let (classes, _, _) = match collect_unique_ctc_classes(mapped, blank_id, ctc_vocab_size) {
        Ok(v) => v,
        Err(err) => {
            return AlignmentOutcome {
                words: Vec::new(),
                unaligned_words: timeable_words(mapped, 0),
                alignment_error: Some(err.to_string()),
            };
        }
    };
    let gathered = match gather_full_ctc_log_probs(ctc_logits, num_frames, ctc_vocab_size, &classes)
    {
        Ok(g) => g,
        Err(err) => {
            return AlignmentOutcome {
                words: Vec::new(),
                unaligned_words: timeable_words(mapped, 0),
                alignment_error: Some(err.to_string()),
            };
        }
    };
    align_chunk_mapped_gathered(
        mapped,
        blank_id,
        processor_cfg,
        &classes,
        &gathered,
        valid_mel_frames,
        boundary_logits,
    )
}

/// Lower-level multi-chunk aligner taking pre-mapped CTC labels and full-vocab logits.
/// Gathers the unique target classes from `log_softmax_rows` and delegates directly to
/// [`align_text_across_chunks_mapped_gathered`].
pub fn align_text_across_chunks_mapped(
    mapped: &MappedCtcLabels,
    blank_id: u32,
    processor_cfg: &CohereAsrV2ProcessorConfig,
    chunk_ctc_logits: &[&[f32]],
    ctc_vocab_size: usize,
    chunk_valid_mel_frames: &[usize],
    chunk_boundary_logits: Option<&[&[f32]]>,
) -> AlignmentOutcome {
    if mapped.labels.is_empty() || chunk_ctc_logits.is_empty() {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: Vec::new(),
            alignment_error: None,
        };
    }
    if chunk_valid_mel_frames.len() != chunk_ctc_logits.len() {
        return AlignmentOutcome {
            words: Vec::new(),
            unaligned_words: timeable_words(mapped, 0),
            alignment_error: Some(format!(
                "chunk_valid_mel_frames length ({}) does not match chunk_ctc_logits length ({})",
                chunk_valid_mel_frames.len(),
                chunk_ctc_logits.len()
            )),
        };
    }
    if let Some(boundary) = chunk_boundary_logits {
        if boundary.len() != chunk_ctc_logits.len() {
            return AlignmentOutcome {
                words: Vec::new(),
                unaligned_words: timeable_words(mapped, 0),
                alignment_error: Some(format!(
                    "chunk_boundary_logits length ({}) does not match chunk_ctc_logits length ({})",
                    boundary.len(),
                    chunk_ctc_logits.len()
                )),
            };
        }
    }
    let (classes, _, _) = match collect_unique_ctc_classes(mapped, blank_id, ctc_vocab_size) {
        Ok(v) => v,
        Err(err) => {
            return AlignmentOutcome {
                words: Vec::new(),
                unaligned_words: timeable_words(mapped, 0),
                alignment_error: Some(err.to_string()),
            };
        }
    };
    let mut gathered_chunks = Vec::with_capacity(chunk_ctc_logits.len());
    for (logits, &mel_len) in chunk_ctc_logits.iter().zip(chunk_valid_mel_frames.iter()) {
        let nf = mel_len.div_ceil(8);
        match gather_full_ctc_log_probs(logits, nf, ctc_vocab_size, &classes) {
            Ok(g) => gathered_chunks.push(g),
            Err(err) => {
                return AlignmentOutcome {
                    words: Vec::new(),
                    unaligned_words: timeable_words(mapped, 0),
                    alignment_error: Some(err.to_string()),
                };
            }
        }
    }
    let chunk_slices: Vec<&[f32]> = gathered_chunks.iter().map(Vec::as_slice).collect();
    align_text_across_chunks_mapped_gathered(
        mapped,
        blank_id,
        processor_cfg,
        &classes,
        &chunk_slices,
        chunk_valid_mel_frames,
        chunk_boundary_logits,
    )
}

fn aligned_word_prefix_for_labels(mapped: &MappedCtcLabels, label_count: usize) -> usize {
    let mut aligned_labels = 0usize;
    let mut aligned_words = 0usize;
    for w_labels in &mapped.word_labels {
        if aligned_labels + w_labels.len() > label_count {
            break;
        }
        aligned_labels += w_labels.len();
        aligned_words += 1;
    }
    aligned_words
}

fn timeable_words(mapped: &MappedCtcLabels, start_word_idx: usize) -> Vec<String> {
    mapped.words[start_word_idx..]
        .iter()
        .zip(mapped.word_labels[start_word_idx..].iter())
        .filter(|(_, labels)| !labels.is_empty())
        .map(|(w, _)| w.clone())
        .collect()
}

/// Convert per-label spectrogram spans into timed words, optionally refining via the
/// 10 ms boundary-placement DP (falling back to 80 ms CTC times + `alignment_error` on infeasible DP).
fn time_words(
    mapped: &MappedCtcLabels,
    label_spans: &[(usize, usize)],
    total_mel_frames: usize,
    boundary_logits: Option<&[f32]>,
    processor_cfg: &CohereAsrV2ProcessorConfig,
) -> (Vec<WordTimestamp>, Option<String>) {
    let mut word_spans: Vec<(&str, usize, usize)> = Vec::new();
    let mut label_cursor = 0usize;
    for (word, w_labels) in mapped.words.iter().zip(mapped.word_labels.iter()) {
        if w_labels.is_empty() {
            continue;
        }
        let end_cursor = label_cursor + w_labels.len();
        if end_cursor > label_spans.len() {
            break;
        }
        let start_f = label_spans[label_cursor].0;
        let end_f = label_spans[end_cursor - 1].1;
        word_spans.push((word.as_str(), start_f, end_f));
        label_cursor = end_cursor;
    }

    if word_spans.is_empty() {
        return (Vec::new(), None);
    }

    let ctc_timed: Vec<WordTimestamp> = word_spans
        .iter()
        .map(|&(word, s, e)| WordTimestamp {
            word: word.to_owned(),
            start: round_2dp((s.min(total_mel_frames) as f64) * MEL_HOP_SECS),
            end: round_2dp((e.min(total_mel_frames) as f64) * MEL_HOP_SECS),
        })
        .collect();

    let Some(bnd_logits) = boundary_logits else {
        return (ctc_timed, None);
    };
    if total_mel_frames == 0 || bnd_logits.len() < total_mel_frames * 2 {
        return (ctc_timed, None);
    }

    let anchors: Vec<(usize, usize)> = word_spans.iter().map(|&(_, s, e)| (s, e)).collect();
    if let Some(positions) = place_word_boundaries(
        &bnd_logits[..total_mel_frames * 2],
        total_mel_frames,
        &anchors,
        processor_cfg.word_boundary_window_frames,
        processor_cfg.word_boundary_penalty,
        processor_cfg.word_boundary_min_duration_frames,
    ) {
        let refined = word_spans
            .iter()
            .enumerate()
            .map(|(idx, &(word, _, _))| WordTimestamp {
                word: word.to_owned(),
                start: round_2dp((positions[2 * idx] as f64) * MEL_HOP_SECS),
                end: round_2dp((positions[2 * idx + 1] as f64) * MEL_HOP_SECS),
            })
            .collect();
        (refined, None)
    } else {
        let err = format!(
            "Infeasible word boundary placement: {} words in {total_mel_frames} spectrogram frames with `word_boundary_min_duration_frames={}` and `word_boundary_window_frames={}`; the words keep the word timestamp head's times.",
            word_spans.len(),
            processor_cfg.word_boundary_min_duration_frames,
            processor_cfg.word_boundary_window_frames,
        );
        (ctc_timed, Some(err))
    }
}

#[inline]
fn log_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - x.exp().ln_1p()
    }
}

/// Exact `f64` banded 10 ms word-boundary placement DP matching
/// `processing_cohere_asr_v2.py:_place_word_boundaries` bit-for-bit in `O(W * window_frames)` memory.
///
/// `boundary_logits` has row-major shape `[total_mel_frames, 2]` (`[start_logit, end_logit]`).
/// Conceptually appends one repeated copy of the last frame so `num_positions = total_mel_frames + 1`.
pub fn place_word_boundaries(
    boundary_logits: &[f32],
    total_mel_frames: usize,
    word_anchors: &[(usize, usize)],
    window_frames: usize,
    penalty: f64,
    min_duration_frames: usize,
) -> Option<Vec<usize>> {
    let num_words = word_anchors.len();
    if num_words == 0 || total_mel_frames == 0 {
        return Some(Vec::new());
    }
    let needed_logits = total_mel_frames.checked_mul(2)?;
    if boundary_logits.len() < needed_logits {
        return None;
    }

    let num_positions = total_mel_frames + 1;
    let num_boundaries = 2 * num_words;
    let window = window_frames as f64;
    let min_dur = min_duration_frames as isize;
    let max_band_width = window_frames.saturating_mul(2).saturating_add(3);

    let mut band_lows = Vec::with_capacity(num_boundaries);
    let mut band_offsets = Vec::with_capacity(num_boundaries);
    let mut backptr = Vec::with_capacity(num_boundaries.saturating_mul(max_band_width));

    let mut prev_low = 0usize;
    let mut prev_high = 0usize;
    let mut prev_dp: Vec<f64> = Vec::new();
    let mut prev_prefix_best: Vec<f64> = Vec::new();
    let mut prev_prefix_idx: Vec<usize> = Vec::new();

    let score_at = |pos: usize, is_end: bool| -> f64 {
        let frame = pos.min(total_mel_frames - 1);
        log_sigmoid_f64(f64::from(boundary_logits[2 * frame + usize::from(is_end)]))
    };

    for b in 0..num_boundaries {
        let is_end = (b & 1) == 1;
        let anchor = if is_end {
            word_anchors[b / 2].1 as f64
        } else {
            word_anchors[b / 2].0 as f64
        };
        let low_i = (anchor - window).floor().max(0.0) as isize;
        let high_i = (anchor + window).ceil().min((num_positions - 1) as f64) as isize;
        if low_i > high_i {
            return None;
        }
        let low = low_i as usize;
        let high = high_i as usize;
        let band_len = high - low + 1;
        let band_off = backptr.len();

        band_lows.push(low);
        band_offsets.push(band_off);
        backptr.resize(band_off + band_len, 0usize);

        if b == 0 {
            let mut cur_dp = Vec::with_capacity(band_len);
            for pos in low..=high {
                cur_dp.push(score_at(pos, false) - penalty * ((pos as f64) - anchor).abs());
            }
            prev_low = low;
            prev_high = high;
            prev_dp = cur_dp;
            continue;
        }

        // Running prefix maxima over previous band `prev_low..=prev_high`, breaking ties
        // toward the LATEST index (`val >= best_val`), matching
        // `np.where(values >= previous_best, indices, 0)` in `processing_cohere_asr_v2.py`.
        prev_prefix_best.clear();
        prev_prefix_idx.clear();
        let mut best_val = BOUNDARY_DP_UNREACHABLE;
        let mut best_i = 0usize;
        for (j, &val) in prev_dp.iter().enumerate() {
            if val >= best_val {
                best_val = val;
                best_i = prev_low + j;
            }
            prev_prefix_best.push(best_val);
            prev_prefix_idx.push(best_i);
        }

        let gap: isize = if is_end { min_dur } else { 0 };
        let mut next_dp = vec![BOUNDARY_DP_UNREACHABLE; band_len];
        let bp_slice = &mut backptr[band_off..band_off + band_len];
        let mut any_reachable = false;

        for pos in low..=high {
            let prev_limit = (pos as isize) - gap;
            if prev_limit < (prev_low as isize) {
                continue;
            }
            let pl = prev_limit as usize;
            // Positions `> prev_high` inherit the final prefix maximum of `prev_low..=prev_high`.
            let lookup_idx = pl.min(prev_high) - prev_low;
            let prev_score = prev_prefix_best[lookup_idx];
            if prev_score <= BOUNDARY_DP_UNREACHABLE * 0.5 {
                continue;
            }
            let local_idx = pos - low;
            next_dp[local_idx] =
                prev_score + score_at(pos, is_end) - penalty * ((pos as f64) - anchor).abs();
            bp_slice[local_idx] = prev_prefix_idx[lookup_idx];
            any_reachable = true;
        }

        if !any_reachable {
            return None;
        }
        prev_low = low;
        prev_high = high;
        prev_dp = next_dp;
    }

    // Final argmax over last band `prev_low..=prev_high`, breaking ties toward the EARLIEST
    // index (`>`), matching `np.argmax`.
    let mut best_pos = prev_low;
    let mut best_score = BOUNDARY_DP_UNREACHABLE;
    for (j, &score) in prev_dp.iter().enumerate() {
        if score > best_score {
            best_score = score;
            best_pos = prev_low + j;
        }
    }
    if best_score <= BOUNDARY_DP_UNREACHABLE * 0.5 {
        return None;
    }

    let mut result = vec![0usize; num_boundaries];
    let mut cur = best_pos;
    for b in (0..num_boundaries).rev() {
        result[b] = cur;
        if b > 0 {
            let local = cur.checked_sub(band_lows[b])?;
            cur = *backptr.get(band_offsets[b] + local)?;
        }
    }
    Some(result)
}

/// Round seconds to 2 decimal places (`round(v, 2)` in Python).
#[inline]
pub fn round_2dp(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Per-chunk transcript and aligned word timestamps for segment assembly.
#[derive(Debug, Clone)]
pub struct ChunkSegmentInput<'a> {
    /// Decoded transcript text for this audio chunk.
    pub text: &'a str,
    /// Absolute chunk start timestamp in seconds.
    pub start_secs: f64,
    /// Absolute chunk end timestamp in seconds.
    pub end_secs: f64,
    /// Timed words aligned within this chunk (already shifted by chunk offset).
    pub words: &'a [WordTimestamp],
}

/// Build sentence-punctuated [`SegmentTimestamp`] cues across one or more chunks.
///
/// When every non-empty chunk aligned cleanly (or no chunk produced timed words),
/// delegates directly to [`build_segments`] so cross-chunk sentence grouping is
/// preserved. When some chunks aligned and another non-empty chunk produced zero
/// timed words (e.g., partial multi-chunk CTC alignment failure), builds cues per
/// chunk in chronological order and synthesizes a chunk-bounded fallback segment
/// so unaligned chunks' transcript text is never dropped from `segments`/`SRT`/`VTT`.
pub fn build_segments_from_chunks(
    chunks: &[ChunkSegmentInput<'_>],
    all_words: &[WordTimestamp],
    full_text: &str,
    language: Option<&str>,
    duration_secs: f64,
) -> Vec<SegmentTimestamp> {
    let has_partial_unaligned = !all_words.is_empty()
        && chunks
            .iter()
            .any(|c| !c.text.trim().is_empty() && c.words.is_empty());
    if !has_partial_unaligned {
        return build_segments(all_words, full_text, language, duration_secs);
    }

    let mut segments = Vec::new();
    for chunk in chunks {
        let trimmed = chunk.text.trim();
        if chunk.words.is_empty() {
            if !trimmed.is_empty() {
                segments.push(SegmentTimestamp {
                    id: segments.len(),
                    start: round_2dp(chunk.start_secs),
                    end: round_2dp(chunk.end_secs.max(chunk.start_secs)),
                    text: trimmed.to_owned(),
                });
            }
        } else {
            let chunk_segs = build_segments(
                chunk.words,
                trimmed,
                language,
                (chunk.end_secs - chunk.start_secs).max(0.0),
            );
            for mut seg in chunk_segs {
                seg.id = segments.len();
                segments.push(seg);
            }
        }
    }
    segments
}

/// Build sentence-punctuated [`SegmentTimestamp`] cues from timed words.
pub fn build_segments(
    words: &[WordTimestamp],
    full_text: &str,
    language: Option<&str>,
    duration_secs: f64,
) -> Vec<SegmentTimestamp> {
    if words.is_empty() {
        let trimmed = full_text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        return vec![SegmentTimestamp {
            id: 0,
            start: 0.0,
            end: round_2dp(duration_secs),
            text: trimmed.to_owned(),
        }];
    }

    let norm_lang = language.map(|l| l.trim().to_ascii_lowercase());
    let no_space = match norm_lang.as_deref() {
        Some("zh" | "ja") => true,
        None | Some("" | "auto") => audio::is_chinese_or_japanese_script(full_text),
        Some(_) => false,
    };
    let sep = if no_space { "" } else { " " };

    let mut segments = Vec::new();
    let mut seg_words: Vec<&str> = Vec::new();
    let mut seg_start = words[0].start;
    let mut seg_end;

    for (idx, w) in words.iter().enumerate() {
        if seg_words.is_empty() {
            seg_start = w.start;
        }
        seg_words.push(w.word.as_str());
        seg_end = w.end;

        let ends_sentence = w
            .word
            .chars()
            .last()
            .is_some_and(|ch| matches!(ch, '.' | '!' | '?' | '。' | '！' | '？' | '؟' | '…'));
        if ends_sentence || idx + 1 == words.len() {
            let text = seg_words.join(sep).trim().to_owned();
            if !text.is_empty() {
                segments.push(SegmentTimestamp {
                    id: segments.len(),
                    start: seg_start,
                    end: seg_end,
                    text,
                });
            }
            seg_words.clear();
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_viterbi_handles_split2_and_too_few_frames() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        let blank_id = 4u32;
        let vocab = 5usize;
        // Target sequence with adjacent repeat: [1, 1, 2] -> needs 3 + 1 = 4 frames!
        let mapped = MappedCtcLabels {
            words: vec!["aa".to_owned(), "b".to_owned()],
            word_labels: vec![vec![1, 1], vec![2]],
            labels: vec![1, 1, 2],
            repeats: 1,
        };

        // 2 encoder frames (16 mel frames): 2 < 4, but 2*2 == 4 -> triggers split=2!
        let logits_2 = vec![
            0.0, 5.0, 0.0, 0.0, 4.0, // frame 0 favors 1 and blank
            0.0, 4.0, 5.0, 0.0, 3.0, // frame 1 favors 1 and 2
        ];
        let res = align_chunk_mapped(&mapped, blank_id, &cfg, &logits_2, vocab, 16, None);
        assert!(res.alignment_error.is_none());
        assert_eq!(res.words.len(), 2);
        assert_eq!(res.words[0].word, "aa");
        assert_eq!(res.words[1].word, "b");
        assert!(res.words[0].end <= res.words[1].start);

        // 1 encoder frame (8 mel frames): even 1*2 = 2 < 4 -> unaligned with exact error!
        let logits_1 = vec![0.0, 5.0, 0.0, 0.0, 4.0];
        let res_err = align_chunk_mapped(&mapped, blank_id, &cfg, &logits_1, vocab, 8, None);
        assert!(res_err.words.is_empty());
        assert_eq!(res_err.unaligned_words, vec!["aa", "b"]);
        let err = res_err.alignment_error.expect("expected error");
        assert!(err.contains("1 frames are too few for 3 CTC labels with 1 adjacent repeats"));
    }

    #[test]
    fn boundary_dp_falls_back_to_80ms_when_infeasible() {
        let cfg = CohereAsrV2ProcessorConfig {
            word_boundary_min_duration_frames: 6,
            word_boundary_window_frames: 48,
            ..CohereAsrV2ProcessorConfig::default()
        };
        let blank_id = 4u32;
        let vocab = 5usize;
        // 3 words in only 12 mel frames -> 3 * 6 = 18 > 12 -> boundary DP infeasible!
        let mapped = MappedCtcLabels {
            words: vec!["one".to_owned(), "two".to_owned(), "three".to_owned()],
            word_labels: vec![vec![1], vec![2], vec![3]],
            labels: vec![1, 2, 3],
            repeats: 0,
        };
        // 2 encoder frames (12 mel frames) -> split = 2 (4 frames >= 3 labels).
        let ctc_logits = vec![0.0, 5.0, 4.0, 0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 1.0];
        let bnd_logits = vec![0.0_f32; 12 * 2];
        let res = align_chunk_mapped(
            &mapped,
            blank_id,
            &cfg,
            &ctc_logits,
            vocab,
            12,
            Some(&bnd_logits),
        );
        assert_eq!(res.words.len(), 3);
        let err = res.alignment_error.expect("expected 80ms fallback error");
        assert!(err.contains("Infeasible word boundary placement"));
        assert!(err.contains("word_boundary_min_duration_frames=6"));
    }

    #[test]
    fn empty_and_punctuation_only_produce_empty_words_no_error() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        let mapped = MappedCtcLabels {
            words: vec!["...".to_owned(), "!".to_owned()],
            word_labels: vec![vec![], vec![]],
            labels: Vec::new(),
            repeats: 0,
        };
        let res = align_chunk_mapped(&mapped, 4, &cfg, &[0.0; 10], 5, 16, None);
        assert!(res.words.is_empty());
        assert!(res.unaligned_words.is_empty());
        assert!(res.alignment_error.is_none());
    }

    #[test]
    fn multi_chunk_alignment_reports_trailing_unaligned_words() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        let blank_id = 3u32;
        let vocab = 4usize;
        // 2 chunks of 3 enc frames each (24 mel frames each).
        // Make chunk 0 favor token 1 at frame 1, blank at frames 0,2;
        // chunk 1 favor blank at frame 0, token 2 at frame 1, blank at frame 2.
        let mut c0 = vec![-10.0_f32; 3 * vocab];
        c0[3] = 0.0;
        c0[vocab + 1] = 0.0;
        c0[2 * vocab + 3] = 0.0;

        let mut c1 = vec![-10.0_f32; 3 * vocab];
        c1[3] = 0.0;
        c1[vocab + 2] = 0.0;
        c1[2 * vocab + 3] = 0.0;

        let mapped = MappedCtcLabels {
            words: vec!["first".to_owned(), "second".to_owned()],
            word_labels: vec![vec![1], vec![2]],
            labels: vec![1, 2],
            repeats: 0,
        };
        let res = align_text_across_chunks_mapped(
            &mapped,
            blank_id,
            &cfg,
            &[&c0, &c1],
            vocab,
            &[24, 24],
            None,
        );
        assert!(res.alignment_error.is_none());
        assert!(res.unaligned_words.is_empty());
        assert_eq!(res.words.len(), 2);
        assert!((res.words[0].start - 0.08).abs() < 1e-6);
        assert!((res.words[1].start - 0.32).abs() < 1e-6);
    }

    #[test]
    fn log_softmax_and_ctc_forced_align_validate_bounds_without_panicking() {
        // Short logits slice / zero vocab
        assert!(matches!(
            log_softmax_rows(&[0.0; 3], 2, 2),
            Err(CohereAlignmentError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            log_softmax_rows(&[0.0; 4], 2, 0),
            Err(CohereAlignmentError::InvalidDimensions { .. })
        ));

        // Short log_probs, OOB blank_id, OOB target, blank in target, workspace cap
        let lp = vec![0.0_f32; 4 * 5];
        assert!(matches!(
            ctc_forced_align(&lp[..10], 4, 5, &[1], 4),
            Err(CohereAlignmentError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            ctc_forced_align(&lp, 4, 5, &[1], 5),
            Err(CohereAlignmentError::InvalidClassId { id: 5, .. })
        ));
        assert!(matches!(
            ctc_forced_align(&lp, 4, 5, &[9], 4),
            Err(CohereAlignmentError::InvalidClassId { id: 9, .. })
        ));
        assert!(matches!(
            ctc_forced_align(&lp, 4, 5, &[4], 4),
            Err(CohereAlignmentError::BlankInTargets { blank_id: 4 })
        ));
    }

    #[test]
    fn multi_chunk_large_text_is_bounded_and_reports_unaligned_tail() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        let blank_id = 3u32;
        let vocab = 4usize;

        let mut c0 = vec![-10.0_f32; 4 * vocab];
        c0[3] = 0.0;
        c0[vocab + 1] = 0.0;
        c0[2 * vocab + 2] = 0.0;
        c0[3 * vocab + 3] = 0.0;

        let mut c1 = vec![-10.0_f32; 4 * vocab];
        c1[3] = 0.0;
        c1[vocab + 1] = 0.0;
        c1[2 * vocab + 2] = 0.0;
        c1[3 * vocab + 3] = 0.0;

        // 12,000 words on 2 short 4-frame chunks — previously OOM'd trying to allocate
        // `24,000 * 24,000` cells; with capped `end_label`, runs in < 5 ms!
        let num_words = 12_000usize;
        let words: Vec<String> = (0..num_words).map(|i| format!("w{i}")).collect();
        let word_labels: Vec<Vec<u32>> = (0..num_words)
            .map(|i| vec![if i % 2 == 0 { 1 } else { 2 }])
            .collect();
        let labels: Vec<u32> = word_labels.iter().map(|v| v[0]).collect();
        let mapped = MappedCtcLabels {
            words,
            word_labels,
            labels,
            repeats: 0,
        };

        let res = align_text_across_chunks_mapped(
            &mapped,
            blank_id,
            &cfg,
            &[&c0, &c1],
            vocab,
            &[32, 32],
            None,
        );
        assert!(res.words.len() <= 8);
        assert_eq!(res.words.len() + res.unaligned_words.len(), num_words);
        let err = res.alignment_error.expect("expected unaligned tail error");
        assert!(err.contains("could not be aligned"));
    }

    /// Dense O(W * T) reference implementation matching `processing_cohere_asr_v2.py`
    /// verbatim for bit-exact equivalence verification against banded `place_word_boundaries`.
    fn reference_dense_place_word_boundaries(
        boundary_logits: &[f32],
        total_mel_frames: usize,
        word_anchors: &[(usize, usize)],
        window_frames: usize,
        penalty: f64,
        min_duration_frames: usize,
    ) -> Option<Vec<usize>> {
        let num_words = word_anchors.len();
        if num_words == 0 || total_mel_frames == 0 {
            return Some(Vec::new());
        }
        let num_positions = total_mel_frames + 1;
        let mut s0 = Vec::with_capacity(num_positions);
        let mut s1 = Vec::with_capacity(num_positions);
        for t in 0..total_mel_frames {
            s0.push(log_sigmoid_f64(f64::from(boundary_logits[2 * t])));
            s1.push(log_sigmoid_f64(f64::from(boundary_logits[2 * t + 1])));
        }
        s0.push(*s0.last().unwrap());
        s1.push(*s1.last().unwrap());

        let num_boundaries = 2 * num_words;
        let window = window_frames as f64;
        let min_dur = min_duration_frames as isize;
        let mut dp = vec![BOUNDARY_DP_UNREACHABLE; num_positions];
        let mut backptr = vec![0usize; num_boundaries * num_positions];

        for b in 0..num_boundaries {
            let is_end = (b & 1) == 1;
            let anchor = if is_end {
                word_anchors[b / 2].1 as f64
            } else {
                word_anchors[b / 2].0 as f64
            };
            let low = (anchor - window).floor().max(0.0) as isize;
            let high = (anchor + window).ceil().min((num_positions - 1) as f64) as isize;
            if low > high {
                return None;
            }
            let col = if is_end { &s1 } else { &s0 };
            if b == 0 {
                for pos in low..=high {
                    let p = pos as usize;
                    dp[p] = col[p] - penalty * ((p as f64) - anchor).abs();
                }
                continue;
            }
            let mut prefix_best = vec![BOUNDARY_DP_UNREACHABLE; num_positions];
            let mut prefix_idx = vec![0usize; num_positions];
            let mut best_val = BOUNDARY_DP_UNREACHABLE;
            let mut best_i = 0usize;
            for (i, &val) in dp.iter().enumerate() {
                if val >= best_val {
                    best_val = val;
                    best_i = i;
                }
                prefix_best[i] = best_val;
                prefix_idx[i] = best_i;
            }
            let gap = if is_end { min_dur } else { 0 };
            let mut next_dp = vec![BOUNDARY_DP_UNREACHABLE; num_positions];
            let bp_row = &mut backptr[b * num_positions..(b + 1) * num_positions];
            let mut any = false;
            for pos in low..=high {
                let pl = pos - gap;
                if pl < 0 {
                    continue;
                }
                let ps = prefix_best[pl as usize];
                if ps <= BOUNDARY_DP_UNREACHABLE * 0.5 {
                    continue;
                }
                let p = pos as usize;
                next_dp[p] = ps + col[p] - penalty * ((p as f64) - anchor).abs();
                bp_row[p] = prefix_idx[pl as usize];
                any = true;
            }
            if !any {
                return None;
            }
            dp = next_dp;
        }
        let mut best_pos = 0usize;
        let mut best_score = BOUNDARY_DP_UNREACHABLE;
        for (p, &score) in dp.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_pos = p;
            }
        }
        if best_score <= BOUNDARY_DP_UNREACHABLE * 0.5 {
            return None;
        }
        let mut res = vec![0usize; num_boundaries];
        let mut cur = best_pos;
        for b in (0..num_boundaries).rev() {
            res[b] = cur;
            if b > 0 {
                cur = backptr[b * num_positions + cur];
            }
        }
        Some(res)
    }

    #[test]
    fn banded_boundary_dp_matches_dense_reference_bit_for_bit_and_scales_to_long_audio() {
        // 1. Bit-exact equivalence vs dense reference across 20 randomized configs (including ties & infeasible).
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng
        };

        for case in 0..20 {
            let frames = 40 + (next_u64() as usize % 200);
            let num_words = 1 + (next_u64() as usize % 15);
            let window = 6 + (next_u64() as usize % 45);
            let min_dur = 2 + (next_u64() as usize % 8);
            let penalty = if case % 4 == 0 { 0.0 } else { 0.05 }; // `0.0` stresses exact tie-breaking!

            let mut logits = Vec::with_capacity(frames * 2);
            for _ in 0..frames * 2 {
                let r = (next_u64() % 11) as f32 - 5.0; // quantized integers create frequent ties!
                logits.push(r);
            }
            let mut anchors = Vec::with_capacity(num_words);
            let step = (frames / num_words).max(1);
            for w in 0..num_words {
                let s = (w * step).min(frames - 1);
                let e = (s + step.min(12)).min(frames);
                anchors.push((s, e));
            }

            let banded = place_word_boundaries(&logits, frames, &anchors, window, penalty, min_dur);
            let dense = reference_dense_place_word_boundaries(
                &logits, frames, &anchors, window, penalty, min_dur,
            );
            assert_eq!(
                banded, dense,
                "banded vs dense mismatch on case {case} (frames={frames}, words={num_words}, window={window}, min_dur={min_dur})"
            );
        }

        // 2. Long-recording stress test: 200,000 frames (33+ min), 2,500 words = 5,000 boundaries!
        // Dense would allocate 5,000 * 200,001 * 8 = 8.0 GiB; banded uses ~3.9 MiB!
        let long_frames = 200_000usize;
        let long_words = 2_500usize;
        let long_logits = vec![0.0_f32; long_frames * 2];
        let long_anchors: Vec<(usize, usize)> =
            (0..long_words).map(|w| (w * 80 + 5, w * 80 + 60)).collect();
        let long_res = place_word_boundaries(&long_logits, long_frames, &long_anchors, 48, 0.05, 6)
            .expect("long recording banded DP must succeed");
        assert_eq!(long_res.len(), long_words * 2);
        for w in 0..long_words {
            assert!(long_res[2 * w + 1] >= long_res[2 * w] + 6);
            if w > 0 {
                assert!(long_res[2 * w] >= long_res[2 * (w - 1) + 1]);
            }
        }
    }

    #[test]
    fn align_across_chunks_rejects_mismatched_slice_lengths_without_panicking() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        let mapped = MappedCtcLabels {
            words: vec!["hello".to_owned(), "world".to_owned()],
            word_labels: vec![vec![1, 2], vec![3]],
            labels: vec![1, 2, 3],
            repeats: 0,
        };
        let classes = [0u32, 1, 2, 3];
        let chunk0 = vec![0.0_f32; 4 * classes.len()];
        let chunk1 = vec![0.0_f32; 4 * classes.len()];
        let chunks = [chunk0.as_slice(), chunk1.as_slice()];

        // Mismatched chunk_valid_mel_frames on gathered entry point.
        let res_mel = align_text_across_chunks_mapped_gathered(
            &mapped,
            0,
            &cfg,
            &classes,
            &chunks,
            &[32],
            None,
        );
        assert!(res_mel.words.is_empty());
        assert_eq!(res_mel.unaligned_words, vec!["hello", "world"]);
        assert!(res_mel
            .alignment_error
            .as_deref()
            .is_some_and(|e| e.contains("chunk_valid_mel_frames")));

        // Mismatched chunk_boundary_logits on gathered entry point.
        let b0 = vec![0.0_f32; 64];
        let res_b = align_text_across_chunks_mapped_gathered(
            &mapped,
            0,
            &cfg,
            &classes,
            &chunks,
            &[32, 32],
            Some(&[b0.as_slice()]),
        );
        assert!(res_b.words.is_empty());
        assert_eq!(res_b.unaligned_words, vec!["hello", "world"]);
        assert!(res_b
            .alignment_error
            .as_deref()
            .is_some_and(|e| e.contains("chunk_boundary_logits")));

        // Mismatched lengths on full-logit entry point too.
        let res_full = align_text_across_chunks_mapped(&mapped, 0, &cfg, &chunks, 4, &[32], None);
        assert!(res_full.words.is_empty());
        assert_eq!(res_full.unaligned_words, vec!["hello", "world"]);
        assert!(res_full.alignment_error.is_some());
    }

    #[test]
    fn align_across_chunks_missing_class_with_first_label_gt_word_count_does_not_panic() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        // 2 words total, word 0 has 3 labels [1, 2, 3], word 1 has 12 labels ending in missing class 99.
        // After chunk 0 aligns word 0, first_label == 3 > mapped.words.len() == 2.
        let mapped = MappedCtcLabels {
            words: vec!["alpha".to_owned(), "beta".to_owned()],
            word_labels: vec![vec![1, 2, 3], vec![1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 99]],
            labels: vec![1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 99],
            repeats: 0,
        };
        let classes = [0u32, 1, 2, 3]; // 0 = blank; 99 intentionally absent
        let num_cols = classes.len();
        let make_chunk = |pattern: &[usize]| -> Vec<f32> {
            let mut lp = vec![-10.0_f32; pattern.len() * num_cols];
            for (t, &cls_idx) in pattern.iter().enumerate() {
                lp[t * num_cols + cls_idx] = -0.01;
            }
            lp
        };

        // 4 chunks: cut=1 has win_end_chunk=3 (window_frames=12 -> end_label=13, excludes index 14=99).
        // Chunk 0 emits labels 1,2,3 then blank; chunk 1 starts with blank so cut=1 commits 3 labels.
        // Then cut=2 has first_label=3 (> words.len()==2) and window_frames=16 -> reaches label 99!
        let c0 = make_chunk(&[1, 2, 3, 0]);
        let c1 = make_chunk(&[0, 1, 2, 1]);
        let c2 = make_chunk(&[2, 1, 2, 1]);
        let c3 = make_chunk(&[2, 1, 2, 1, 2, 1, 2, 1]);
        let chunks = [c0.as_slice(), c1.as_slice(), c2.as_slice(), c3.as_slice()];
        let mel_frames = [32usize, 32, 32, 64];

        let outcome = align_text_across_chunks_mapped_gathered(
            &mapped,
            0,
            &cfg,
            &classes,
            &chunks,
            &mel_frames,
            None,
        );
        assert!(outcome.words.is_empty());
        assert_eq!(outcome.unaligned_words, vec!["beta"]);
        assert!(outcome
            .alignment_error
            .as_deref()
            .is_some_and(|e| e.contains("99")));
    }

    #[test]
    fn align_across_chunks_short_boundary_logits_falls_back_to_80ms_without_panicking() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        let mapped = MappedCtcLabels {
            words: vec!["hi".to_owned(), "there".to_owned()],
            word_labels: vec![vec![1], vec![2]],
            labels: vec![1, 2],
            repeats: 0,
        };
        let classes = [0u32, 1, 2];
        let num_cols = classes.len();
        let make_chunk = |pattern: &[usize]| -> Vec<f32> {
            let mut lp = vec![-10.0_f32; pattern.len() * num_cols];
            for (t, &cls_idx) in pattern.iter().enumerate() {
                lp[t * num_cols + cls_idx] = -0.01;
            }
            lp
        };
        let c0 = make_chunk(&[1, 0, 0]);
        let c1 = make_chunk(&[0, 2, 0]);
        let chunks = [c0.as_slice(), c1.as_slice()];
        let mel_frames = [24usize, 24];
        // Truncated boundary logits (needs 24 * 2 = 48 floats per chunk, provide only 4).
        let short_b0 = vec![0.0_f32; 4];
        let short_b1 = vec![0.0_f32; 4];

        let outcome = align_text_across_chunks_mapped_gathered(
            &mapped,
            0,
            &cfg,
            &classes,
            &chunks,
            &mel_frames,
            Some(&[short_b0.as_slice(), short_b1.as_slice()]),
        );
        assert_eq!(outcome.words.len(), 2);
        assert_eq!(outcome.words[0].word, "hi");
        assert_eq!(outcome.words[1].word, "there");
        assert!(outcome.unaligned_words.is_empty());
        assert!(outcome.alignment_error.is_none());
    }

    #[test]
    fn align_across_chunks_rejects_truncated_gathered_log_probs_without_panicking() {
        let cfg = CohereAsrV2ProcessorConfig::default();
        let mapped = MappedCtcLabels {
            words: vec!["hi".to_owned(), "there".to_owned()],
            word_labels: vec![vec![1], vec![2]],
            labels: vec![1, 2],
            repeats: 0,
        };
        let classes = [0u32, 1, 2];
        let full_c0 = vec![-1.0_f32; 3 * classes.len()];
        let truncated_c1 = vec![-1.0_f32; 2]; // needs 3 * 3 = 9 floats
        let outcome = align_text_across_chunks_mapped_gathered(
            &mapped,
            0,
            &cfg,
            &classes,
            &[full_c0.as_slice(), truncated_c1.as_slice()],
            &[24, 24],
            None,
        );
        assert!(outcome.words.is_empty());
        assert_eq!(outcome.unaligned_words, vec!["hi", "there"]);
        assert!(outcome
            .alignment_error
            .as_deref()
            .is_some_and(|e| e.contains("chunk 1 gathered_log_probs")));
    }

    #[test]
    fn build_segments_from_chunks_preserves_unaligned_chunk_text() {
        let w0 = vec![
            WordTimestamp {
                word: "First".to_owned(),
                start: 0.1,
                end: 0.5,
            },
            WordTimestamp {
                word: "part.".to_owned(),
                start: 0.6,
                end: 1.0,
            },
        ];
        let inputs = [
            ChunkSegmentInput {
                text: "First part.",
                start_secs: 0.0,
                end_secs: 35.0,
                words: &w0,
            },
            ChunkSegmentInput {
                text: "Second part.",
                start_secs: 35.0,
                end_secs: 50.0,
                words: &[],
            },
        ];
        let segs =
            build_segments_from_chunks(&inputs, &w0, "First part. Second part.", Some("en"), 50.0);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].id, 0);
        assert_eq!(segs[0].text, "First part.");
        assert_eq!(segs[1].id, 1);
        assert_eq!(segs[1].start, 35.0);
        assert_eq!(segs[1].end, 50.0);
        assert_eq!(segs[1].text, "Second part.");
    }
}
