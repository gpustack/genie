//! Bicubic resampling, the `1/255` rescale and per-channel normalisation.
//!
//! The order is the reference's order and it matters: resample the **8-bit**
//! image, then rescale by `1/255`, then normalise. Normalising before resampling
//! would resample already-normalised values and change the result.
//!
//! The bicubic filter reproduces the reference exactly **on the fixtures tested
//! here**. That is narrower than it sounds: the goldens below are one Pillow
//! build's `Image.BICUBIC` output on 8-bit truecolour sources, and they say
//! nothing about other codecs, other colour types, or the wider input domain.
//! Real-codec behaviour at scale is unverified.
//!
//! Within that scope the claim is measured rather than intended, and the worst
//! difference observed against the goldens is zero. Two details carry it, and
//! both come from the reference rather than from taste.
//!
//!   - **Half-pixel sample centres.** Source pixel `i` sits at `i + 0.5` and
//!     destination pixel `j` at `(j + 0.5) * scale`, in the same units.
//!   - **One rounding per integer pass.** The reference resizes through an
//!     8-bit intermediate, so the horizontal result is rounded and clamped
//!     before the vertical pass reads it.
//!
//! Rounding once at the end instead measures up to 29/255 away from the
//! reference on a 33x33 upscale, so the intermediate is part of the result
//! rather than an approximation of it.

use std::fmt;

/// Channels the vision processor consumes.
pub const RGB_CHANNELS: usize = 3;

/// The `uint8` to unit-interval factor the reference applies.
pub const RESCALE: f32 = 1.0 / 255.0;

/// The processor's per-channel mean, from the checkpoint's
/// `preprocessor_config.json`.
pub const PROCESSOR_MEAN: [f32; RGB_CHANNELS] = [0.5, 0.5, 0.5];

/// The processor's per-channel standard deviation.
pub const PROCESSOR_STD: [f32; RGB_CHANNELS] = [0.5, 0.5, 0.5];

/// OpenCLIP / Pixtral per-channel RGB mean.
pub const OPENCLIP_MEAN: [f32; RGB_CHANNELS] = [0.48145466, 0.4578275, 0.40821073];

/// OpenCLIP / Pixtral per-channel RGB standard deviation.
#[allow(clippy::excessive_precision)]
pub const OPENCLIP_STD: [f32; RGB_CHANNELS] = [0.26862954, 0.26130258, 0.27577711];

/// Why a resample, rescale or normalise was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResampleError {
    /// A source or target extent is zero.
    ZeroExtent,
    /// A buffer's length does not match the extent and channel count given.
    LengthMismatch {
        quantity: &'static str,
        expected: u64,
        found: u64,
    },
    /// The per-channel mean or standard deviation has the wrong length.
    ChannelCount {
        quantity: &'static str,
        expected: usize,
        found: usize,
    },
    /// A standard deviation is zero, which would divide by zero.
    ZeroStd { channel: usize },
    /// A channel count of zero, which has no plane to normalise.
    ///
    /// Checked before anything is divided, because every other length
    /// comparison in this function is satisfied by zero and the division by
    /// the channel count that follows would otherwise panic.
    ZeroChannels,
    /// The buffer is not a whole number of pixels.
    ///
    /// A trailing partial pixel belongs to no sample and would otherwise be
    /// skipped in silence, leaving the caller with a partly normalised buffer
    /// that still looks well formed.
    PartialPixel { samples: usize, channels: usize },
    /// A checked product did not fit.
    Overflow { quantity: &'static str },
}

impl fmt::Display for ResampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroExtent => write!(f, "an extent must be greater than zero"),
            Self::LengthMismatch {
                quantity,
                expected,
                found,
            } => write!(f, "{quantity} length {expected} does not match {found}"),
            Self::ChannelCount {
                quantity,
                expected,
                found,
            } => write!(
                f,
                "{quantity} has {expected} channels but {found} were given"
            ),
            Self::ZeroChannels => write!(f, "a plane needs at least one channel"),
            Self::PartialPixel { samples, channels } => write!(
                f,
                "{samples} samples is not a whole number of {channels}-channel pixels"
            ),
            Self::ZeroStd { channel } => {
                write!(f, "standard deviation of channel {channel} is zero")
            }
            Self::Overflow { quantity } => {
                write!(f, "{quantity} overflowed the checked arithmetic")
            }
        }
    }
}

impl std::error::Error for ResampleError {}

/// `width * height * channels`, checked.
fn elements(width: u32, height: u32, channels: usize) -> Result<u64, ResampleError> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|value| value.checked_mul(channels as u64))
        .ok_or(ResampleError::Overflow {
            quantity: "width * height * channels",
        })
}

/// Rescales `uint8` samples to the unit interval.
pub fn rescale_to_unit(samples: &[u8]) -> Vec<f32> {
    samples.iter().map(|v| f32::from(*v) * RESCALE).collect()
}

/// Rescales interleaved 8-bit RGB samples by `1/255` and applies per-channel
/// `(x - mean) / std` normalization in one pass.
pub fn rescale_and_normalize_rgb(
    samples: &[u8],
    mean: &[f32; RGB_CHANNELS],
    std: &[f32; RGB_CHANNELS],
) -> Result<Vec<f32>, ResampleError> {
    if !samples.len().is_multiple_of(RGB_CHANNELS) {
        return Err(ResampleError::PartialPixel {
            samples: samples.len(),
            channels: RGB_CHANNELS,
        });
    }
    if let Some(channel) = std
        .iter()
        .position(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(ResampleError::ZeroStd { channel });
    }
    let mut lut = [[0.0f32; 256]; RGB_CHANNELS];
    for (channel, channel_lut) in lut.iter_mut().enumerate() {
        for (sample, slot) in channel_lut.iter_mut().enumerate() {
            *slot = (f32::from(sample as u8) * RESCALE - mean[channel]) / std[channel];
        }
    }
    let mut out = Vec::with_capacity(samples.len());
    for px in samples.as_chunks::<RGB_CHANNELS>().0 {
        out.push(lut[0][usize::from(px[0])]);
        out.push(lut[1][usize::from(px[1])]);
        out.push(lut[2][usize::from(px[2])]);
    }
    Ok(out)
}

/// Applies `(x - mean) / std` per channel, in place.
///
/// The mean and standard deviation are the caller's, because they come from the
/// checkpoint's processor configuration rather than from this crate.
pub fn normalize_in_place(
    plane: &mut [f32],
    channels: usize,
    mean: &[f32],
    std: &[f32],
) -> Result<(), ResampleError> {
    // Before every other length comparison, and before anything divides by the
    // channel count.
    if channels == 0 {
        return Err(ResampleError::ZeroChannels);
    }
    if !plane.len().is_multiple_of(channels) {
        return Err(ResampleError::PartialPixel {
            samples: plane.len(),
            channels,
        });
    }
    if mean.len() != channels {
        return Err(ResampleError::ChannelCount {
            quantity: "mean",
            expected: channels,
            found: mean.len(),
        });
    }
    if std.len() != channels {
        return Err(ResampleError::ChannelCount {
            quantity: "std",
            expected: channels,
            found: std.len(),
        });
    }
    if let Some(channel) = std
        .iter()
        .position(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(ResampleError::ZeroStd { channel });
    }
    if channels == RGB_CHANNELS {
        let [m0, m1, m2] = [mean[0], mean[1], mean[2]];
        let [s0, s1, s2] = [std[0], std[1], std[2]];
        for pixel in plane.as_chunks_mut::<RGB_CHANNELS>().0 {
            pixel[0] = (pixel[0] - m0) / s0;
            pixel[1] = (pixel[1] - m1) / s1;
            pixel[2] = (pixel[2] - m2) / s2;
        }
    } else if channels == 1 {
        let m0 = mean[0];
        let s0 = std[0];
        for value in plane.iter_mut() {
            *value = (*value - m0) / s0;
        }
    } else {
        for pixel in plane.chunks_exact_mut(channels) {
            for channel in 0..channels {
                pixel[channel] = (pixel[channel] - mean[channel]) / std[channel];
            }
        }
    }
    Ok(())
}

/// Minimum pixel work before spawning row-strip worker threads.
///
/// Small images stay single-threaded so thread launch overhead never dominates
/// tiny fixtures or single-pixel calls.
const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

/// Upper bound on worker threads per pass to match memory-bandwidth saturation
/// without over-subscribing on high-core-count machines.
const MAX_WORKER_THREADS: usize = 8;

/// Chooses the worker thread count for a row-parallel pass.
pub(crate) fn worker_count(work_pixels: usize, rows: usize) -> usize {
    if work_pixels < PARALLEL_PIXEL_THRESHOLD || rows < 2 {
        return 1;
    }
    let available = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    available.min(MAX_WORKER_THREADS).min(rows)
}

/// The cubic convolution kernel the reference uses, with `a = -0.5`.
fn bicubic_kernel(distance: f64) -> f64 {
    const A: f64 = -0.5;
    let x = distance.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Flat separable tap table for one axis.
///
/// Storing all tap weights in one contiguous vector avoids per-position heap
/// allocations and keeps the filter table hot in L1 cache.
#[derive(Debug, Clone)]
struct AxisTaps {
    /// Per output position: `(source_start, weight_offset, weight_len)`.
    entries: Vec<(usize, usize, usize)>,
    weights: Vec<f64>,
}

/// Rounds and clamps one accumulated sample to 8 bits.
///
/// `floor(x + 0.5)` is round-half-up, which is what the reference's integer
/// passes do. It is applied once per pass, not once at the end: the reference
/// stores its intermediate as an 8-bit image, and that quantisation is part of
/// the result rather than an approximation of it.
#[inline]
fn quantise(value: f64) -> u8 {
    (value + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// Precomputes the separable weights for one axis.
///
/// The convention that matters is where a sample **sits**. Source pixel `i` is
/// centred on `i + 0.5` in source units, and destination pixel `j` is centred
/// on `(j + 0.5) * scale` in the same units, so a tap's distance is
/// `(i + 0.5 - centre)`. Centring on the index `i` instead of `i + 0.5` is a
/// half-pixel shift of the whole kernel and is worth up to 173/255 against the
/// reference on an upsample.
///
/// The kernel is the reference's cubic convolution with `a = -0.5`, widened only
/// when magnifying, clipped to the available taps and normalised to sum to one.
fn axis_taps(input: u32, output: u32) -> AxisTaps {
    let scale = f64::from(input) / f64::from(output);
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let length = i64::from(input);
    let out_len = output as usize;
    let est_taps = (support.ceil() as usize * 2 + 2).max(4);
    let mut entries = Vec::with_capacity(out_len);
    let mut weights = Vec::with_capacity(out_len.saturating_mul(est_taps));

    for position in 0..output {
        let centre = (f64::from(position) + 0.5) * scale;
        // `as i64` truncates toward zero, matching the reference's own
        // bound arithmetic, and the clamps reproduce its edge handling.
        let low = ((centre - support + 0.5) as i64).clamp(0, length);
        let high = ((centre + support + 0.5) as i64).clamp(0, length);
        let start = low as usize;
        let stop = (high as usize).max(start);
        let weight_offset = weights.len();
        let mut total = 0.0f64;
        for index in start..stop {
            let weight = bicubic_kernel((index as f64 + 0.5 - centre) / filter_scale);
            weights.push(weight);
            total += weight;
        }
        let weight_len = weights.len() - weight_offset;
        if total != 0.0 {
            for weight in &mut weights[weight_offset..weight_offset + weight_len] {
                *weight /= total;
            }
        }
        entries.push((start, weight_offset, weight_len));
    }

    AxisTaps { entries, weights }
}

fn resample_horizontal_rgb_strip(
    src_strip: &[u8],
    dst_strip: &mut [u8],
    src_row_stride: usize,
    dst_row_stride: usize,
    horizontal: &AxisTaps,
) {
    let entries = &horizontal.entries;
    let all_weights = &horizontal.weights;
    let mut src_rows = src_strip.chunks_exact(src_row_stride);
    let mut dst_rows = dst_strip.chunks_exact_mut(dst_row_stride);

    // Process two rows simultaneously so tap metadata and weights are loaded
    // once and independent row accumulators vectorize cleanly across NEON lanes.
    while let Some(src0) = src_rows.next() {
        let dst0 = dst_rows.next().expect("matching dst row");
        if let Some(src1) = src_rows.next() {
            let dst1 = dst_rows.next().expect("matching dst row");
            for ((out0, out1), &(start, w_off, w_len)) in dst0
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(dst1.as_chunks_mut::<3>().0.iter_mut())
                .zip(entries.iter())
            {
                let weights = &all_weights[w_off..w_off + w_len];
                let range = start * 3..(start + w_len) * 3;
                let taps0 = &src0[range.clone()];
                let taps1 = &src1[range];
                let (mut a0, mut a1, mut a2) = (0.0f64, 0.0f64, 0.0f64);
                let (mut b0, mut b1, mut b2) = (0.0f64, 0.0f64, 0.0f64);
                for ((&weight, p0), p1) in weights
                    .iter()
                    .zip(taps0.as_chunks::<3>().0.iter())
                    .zip(taps1.as_chunks::<3>().0.iter())
                {
                    a0 += weight * f64::from(p0[0]);
                    a1 += weight * f64::from(p0[1]);
                    a2 += weight * f64::from(p0[2]);
                    b0 += weight * f64::from(p1[0]);
                    b1 += weight * f64::from(p1[1]);
                    b2 += weight * f64::from(p1[2]);
                }
                out0[0] = quantise(a0);
                out0[1] = quantise(a1);
                out0[2] = quantise(a2);
                out1[0] = quantise(b0);
                out1[1] = quantise(b1);
                out1[2] = quantise(b2);
            }
        } else {
            for (out_px, &(start, w_off, w_len)) in
                dst0.as_chunks_mut::<3>().0.iter_mut().zip(entries.iter())
            {
                let weights = &all_weights[w_off..w_off + w_len];
                let src_taps = &src0[start * 3..(start + w_len) * 3];
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                for (&weight, px) in weights.iter().zip(src_taps.as_chunks::<3>().0.iter()) {
                    s0 += weight * f64::from(px[0]);
                    s1 += weight * f64::from(px[1]);
                    s2 += weight * f64::from(px[2]);
                }
                out_px[0] = quantise(s0);
                out_px[1] = quantise(s1);
                out_px[2] = quantise(s2);
            }
        }
    }
}

fn resample_horizontal_generic_strip(
    src_strip: &[u8],
    dst_strip: &mut [u8],
    src_row_stride: usize,
    dst_row_stride: usize,
    channels: usize,
    horizontal: &AxisTaps,
) {
    let entries = &horizontal.entries;
    let all_weights = &horizontal.weights;
    for (src_row, dst_row) in src_strip
        .chunks_exact(src_row_stride)
        .zip(dst_strip.chunks_exact_mut(dst_row_stride))
    {
        for (out_px, &(start, w_off, w_len)) in
            dst_row.chunks_exact_mut(channels).zip(entries.iter())
        {
            let weights = &all_weights[w_off..w_off + w_len];
            for (channel, out_slot) in out_px.iter_mut().enumerate() {
                let mut sum = 0.0f64;
                for (offset, &weight) in weights.iter().enumerate() {
                    let index = (start + offset) * channels + channel;
                    sum += weight * f64::from(src_row[index]);
                }
                *out_slot = quantise(sum);
            }
        }
    }
}

/// Cache-friendly vertical pass over a contiguous slice of output rows.
///
/// Iterates tap offsets on the outside and contiguous row samples on the inside
/// into a reusable `f64` row accumulator, eliminating strided row-gather cache
/// misses while preserving exact tap accumulation order and per-pass `quantise`.
fn resample_vertical_strip(
    middle: &[u8],
    dst_strip: &mut [u8],
    row_stride: usize,
    entries: &[(usize, usize, usize)],
    all_weights: &[f64],
) {
    let mut acc = vec![0.0f64; row_stride];
    for (dst_row, &(start, w_off, w_len)) in
        dst_strip.chunks_exact_mut(row_stride).zip(entries.iter())
    {
        let weights = &all_weights[w_off..w_off + w_len];
        if let Some((&first_weight, rest_weights)) = weights.split_first() {
            let first_src = &middle[start * row_stride..(start + 1) * row_stride];
            for (slot, &sample) in acc.iter_mut().zip(first_src) {
                *slot = first_weight * f64::from(sample);
            }
            for (offset, &weight) in rest_weights.iter().enumerate() {
                let src_row =
                    &middle[(start + 1 + offset) * row_stride..(start + 2 + offset) * row_stride];
                for (slot, &sample) in acc.iter_mut().zip(src_row) {
                    *slot += weight * f64::from(sample);
                }
            }
            for (out, &value) in dst_row.iter_mut().zip(&acc) {
                *out = quantise(value);
            }
        } else {
            dst_row.fill(0);
        }
    }
}

/// Resamples an interleaved 8-bit image to `target_width` by `target_height`.
///
/// Separable, in the reference's order: horizontal into an intermediate, that
/// intermediate **rounded and clamped to 8 bits**, then vertical, then a final
/// rounding. Quantising the intermediate is part of the result, not an
/// approximation of it: with a single rounding at the end the residual against
/// the reference is up to 18/255 on a gradient, and exact with the per-pass one.
pub fn resample_bicubic(
    source: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    target_width: u32,
    target_height: u32,
) -> Result<Vec<u8>, ResampleError> {
    if width == 0 || height == 0 || target_width == 0 || target_height == 0 || channels == 0 {
        return Err(ResampleError::ZeroExtent);
    }
    let expected = elements(width, height, channels)?;
    if source.len() as u64 != expected {
        return Err(ResampleError::LengthMismatch {
            quantity: "source",
            expected,
            found: source.len() as u64,
        });
    }

    if target_width == width && target_height == height {
        return Ok(source.to_vec());
    }

    let w = width as usize;
    let tw = target_width as usize;
    let h = height as usize;
    let th = target_height as usize;

    // When `target_width == width`, the bicubic kernel at integer offsets has
    // weight 1 at the source pixel and 0 at all neighbours, so the horizontal
    // pass is bit-exact identity and we can feed `source` straight to vertical.
    let owned_middle: Vec<u8>;
    let middle: &[u8] = if target_width == width {
        source
    } else {
        let horizontal = axis_taps(width, target_width);
        let intermediate_len = elements(target_width, height, channels)? as usize;
        // The reference's intermediate is an 8-bit image, so quantise each
        // horizontal sample directly into `middle` instead of materialising a
        // full f64 intermediate buffer.
        let mut mid = vec![0u8; intermediate_len];
        let src_row_stride = w * channels;
        let mid_row_stride = tw * channels;
        let workers = worker_count(tw.saturating_mul(h), h);
        if workers == 1 {
            if channels == RGB_CHANNELS {
                resample_horizontal_rgb_strip(
                    source,
                    &mut mid,
                    src_row_stride,
                    mid_row_stride,
                    &horizontal,
                );
            } else {
                resample_horizontal_generic_strip(
                    source,
                    &mut mid,
                    src_row_stride,
                    mid_row_stride,
                    channels,
                    &horizontal,
                );
            }
        } else {
            let rows_per_chunk = h.div_ceil(workers);
            let src_chunk_bytes = rows_per_chunk * src_row_stride;
            let dst_chunk_bytes = rows_per_chunk * mid_row_stride;
            let horizontal_ref = &horizontal;
            std::thread::scope(|scope| {
                for (src_chunk, dst_chunk) in source
                    .chunks(src_chunk_bytes)
                    .zip(mid.chunks_mut(dst_chunk_bytes))
                {
                    scope.spawn(move || {
                        if channels == RGB_CHANNELS {
                            resample_horizontal_rgb_strip(
                                src_chunk,
                                dst_chunk,
                                src_row_stride,
                                mid_row_stride,
                                horizontal_ref,
                            );
                        } else {
                            resample_horizontal_generic_strip(
                                src_chunk,
                                dst_chunk,
                                src_row_stride,
                                mid_row_stride,
                                channels,
                                horizontal_ref,
                            );
                        }
                    });
                }
            });
        }
        if target_height == height {
            return Ok(mid);
        }
        owned_middle = mid;
        &owned_middle
    };

    let vertical = axis_taps(height, target_height);
    let output_len = elements(target_width, target_height, channels)? as usize;
    let mut output = vec![0u8; output_len];
    let row_stride = tw * channels;
    let workers = worker_count(tw.saturating_mul(th), th);
    if workers == 1 {
        resample_vertical_strip(
            middle,
            &mut output,
            row_stride,
            &vertical.entries,
            &vertical.weights,
        );
    } else {
        let rows_per_chunk = th.div_ceil(workers);
        let dst_chunk_bytes = rows_per_chunk * row_stride;
        let all_weights = &vertical.weights;
        std::thread::scope(|scope| {
            for (dst_chunk, entry_chunk) in output
                .chunks_mut(dst_chunk_bytes)
                .zip(vertical.entries.chunks(rows_per_chunk))
            {
                scope.spawn(move || {
                    resample_vertical_strip(
                        middle,
                        dst_chunk,
                        row_stride,
                        entry_chunk,
                        all_weights,
                    );
                });
            }
        });
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic 8x8 RGB source, written to match the golden below.
    const SOURCE: [u8; 192] = [
        0, 5, 10, 20, 25, 30, 40, 45, 50, 60, 65, 70, 80, 85, 90, 100, 105, 110, 120, 125, 130,
        140, 145, 150, 10, 15, 20, 30, 35, 40, 50, 55, 60, 70, 75, 80, 90, 95, 100, 110, 115, 120,
        130, 135, 140, 150, 155, 160, 20, 25, 30, 40, 45, 50, 60, 65, 70, 80, 85, 90, 100, 105,
        110, 120, 125, 130, 140, 145, 150, 160, 165, 170, 30, 35, 40, 50, 55, 60, 70, 75, 80, 90,
        95, 100, 110, 115, 120, 130, 135, 140, 150, 155, 160, 170, 175, 180, 40, 45, 50, 60, 65,
        70, 80, 85, 90, 100, 105, 110, 120, 125, 130, 140, 145, 150, 160, 165, 170, 180, 185, 190,
        50, 55, 60, 70, 75, 80, 90, 95, 100, 110, 115, 120, 130, 135, 140, 150, 155, 160, 170, 175,
        180, 190, 195, 200, 60, 65, 70, 80, 85, 90, 100, 105, 110, 120, 125, 130, 140, 145, 150,
        160, 165, 170, 180, 185, 190, 200, 205, 210, 70, 75, 80, 90, 95, 100, 110, 115, 120, 130,
        135, 140, 150, 155, 160, 170, 175, 180, 190, 195, 200, 210, 215, 220,
    ];

    /// The reference's own bicubic answer for [`SOURCE`] resized to 5x3,
    /// produced with Pillow's `Image.BICUBIC`.
    const GOLDEN: [u8; 45] = [
        16, 21, 26, 47, 52, 57, 79, 84, 89, 111, 116, 121, 142, 147, 152, 42, 47, 52, 73, 78, 83,
        105, 110, 115, 137, 142, 147, 168, 173, 178, 68, 73, 78, 99, 104, 109, 131, 136, 141, 163,
        168, 173, 194, 199, 204,
    ];

    /// The reference's own bicubic answer for an image whose first row and first
    /// column are white and whose body is black, resized to 5x3.
    ///
    /// This is the case that separates a cubic filter from anything smoother: a
    /// hard step in both axes overshoots and undershoots, so an implementation
    /// that is merely close on gradients still fails here.
    const EDGE_GOLDEN: [u8; 45] = [
        // Row 0: the white row survives as a bright band, overshooting to 188.
        188, 188, 188, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83,
        // Row 1: the white column, undershooting to 153.
        153, 153, 153, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        // Row 2: the white column again, at 156.
        156, 156, 156, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// The worst-case difference allowed against a golden, in 8-bit levels.
    ///
    /// On the fixture measured here the difference is **zero**. The gate stays
    /// at one because a reference that rounds differently on inputs this crate
    /// has not tested is not disproven: the headroom covers rounding differences
    /// it has not observed, it is not permission to drift.
    ///
    /// This does **not** prove general pixel equality. One small fixture at one
    /// ratio and one Pillow build cannot speak for other ratios, colour types,
    /// decoders or Pillow versions, and it says nothing about model inference.
    const REFERENCE_RESIDUAL: u8 = 1;

    fn resampled() -> Vec<u8> {
        resample_bicubic(&SOURCE, 8, 8, 3, 5, 3).expect("resampled")
    }

    #[test]
    fn a_linear_ramp_resamples_to_its_sample_positions() {
        // The defining property of a normalised interpolation kernel: sampling a
        // linear ramp returns the ramp evaluated at the sample centre, because
        // the normalised weights have that centre as their weighted mean.
        //
        // The ramp is defined on *centres*, not on indices. Pixel `i` holds
        // `4 * (i + 0.5)`, so the oracle is the same expression evaluated at the
        // destination centre. A ramp of `4 * i` instead would fail by a flat
        // two levels at every position, because that is exactly the half-pixel
        // shift between a sample and its centre.
        //
        // Every row is the same ramp and the height is unchanged, so the
        // vertical pass is an identity and this measures the horizontal kernel
        // alone.
        let mut source = Vec::new();
        for _ in 0..8 {
            for x in 0..8u8 {
                source.push(x * 4 + 2);
            }
        }
        let got = resample_bicubic(&source, 8, 8, 1, 5, 8).expect("resampled");
        let scale = 8.0 / 5.0;
        // Interior positions only. At the first and last output the kernel runs
        // past the edge of the source and is clipped, so its weighted mean is no
        // longer the destination centre; the reference goldens cover the edges.
        for (position, value) in got.iter().take(5).enumerate().skip(1) {
            let expected = 4.0 * (position as f64 + 0.5) * scale;
            let deviation = (f64::from(*value) - expected).abs();
            assert!(
                deviation <= 1.0,
                "sample {position}: got {value}, expected {expected} (off by {deviation})"
            );
        }
        // Every row is the same, because the vertical pass is an identity.
        for row in 1..8 {
            assert_eq!(&got[row * 5..row * 5 + 5], &got[..5], "row {row}");
        }
    }

    #[test]
    fn an_identity_height_resample_never_mixes_neighbouring_rows() {
        // The negative control for the ramp test. Every row here is a different
        // constant, so a correct vertical pass leaves each row at its own value
        // and a vertical pass that reached into a neighbouring row would show up
        // as a row that moved. The height is unchanged, so this is the one-axis
        // case: the horizontal kernel works and the vertical one is identity.
        let source: Vec<u8> = (0..8u8)
            .flat_map(|row| std::iter::repeat_n(row * 30, 8))
            .collect();
        let got = resample_bicubic(&source, 8, 8, 1, 5, 8).expect("resampled");
        for row in 0..8u8 {
            let expected = row * 30;
            for (column, value) in got[row as usize * 5..row as usize * 5 + 5]
                .iter()
                .enumerate()
            {
                assert_eq!(
                    *value, expected,
                    "row {row} column {column} moved off its own constant"
                );
            }
        }
    }

    #[test]
    fn an_edge_image_resamples_to_the_reference() {
        // The hard case. A white row and a white column against a black body
        // step by 255 in one sample, so the cubic overshoots and undershoots and
        // the intermediate rounding is visible in the result.
        let source: Vec<u8> = (0..8u8)
            .flat_map(|y| {
                (0..8u8).flat_map(move |x| {
                    let value = if x == 0 || y == 0 { 255u8 } else { 0u8 };
                    [value, value, value]
                })
            })
            .collect();
        let got = resample_bicubic(&source, 8, 8, 3, 5, 3).expect("resampled");
        let residual = got
            .iter()
            .zip(EDGE_GOLDEN.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .expect("non-empty");
        assert!(
            residual <= REFERENCE_RESIDUAL,
            "residual {residual} exceeds the named {REFERENCE_RESIDUAL}: {got:?}"
        );
    }

    #[test]
    fn bicubic_agrees_with_the_reference_within_the_named_residual() {
        let got = resampled();
        let residual = got
            .iter()
            .zip(GOLDEN.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .expect("non-empty");
        assert!(
            residual <= REFERENCE_RESIDUAL,
            "residual {residual} exceeds the named {REFERENCE_RESIDUAL}: {got:?}"
        );
    }

    #[test]
    fn the_resample_is_not_a_copy_of_its_source() {
        // Guards against a resampler that silently does nothing.
        let got = resampled();
        assert_ne!(got, SOURCE[..got.len()].to_vec());
    }

    #[test]
    fn bicubic_is_not_nearest_neighbour() {
        // Nearest neighbour on this downscale would take whole source pixels and
        // reproduce their exact values; the cubic kernel produces intermediate
        // values between them instead.
        let got = resampled();
        let source_values: std::collections::BTreeSet<u8> = SOURCE.iter().copied().collect();
        assert!(
            got.iter().any(|value| !source_values.contains(value)),
            "a cubic filter produces values the source does not contain: {got:?}"
        );
    }

    #[test]
    fn a_constant_image_resamples_to_that_constant() {
        let source = vec![77u8; 8 * 8 * 3];
        let got = resample_bicubic(&source, 8, 8, 3, 5, 3).expect("resampled");
        assert_eq!(got.len(), 5 * 3 * 3);
        assert!(
            got.iter().all(|v| (*v as i32 - 77).abs() <= 1),
            "a constant stays a constant: {got:?}"
        );
    }

    #[test]
    fn an_identity_resample_returns_the_source() {
        let got = resample_bicubic(&SOURCE, 8, 8, 3, 8, 8).expect("identity");
        assert_eq!(got, SOURCE.to_vec());
    }

    #[test]
    fn upscaling_uses_the_wider_kernel_and_stays_in_range() {
        let got = resample_bicubic(&SOURCE, 8, 8, 3, 13, 11).expect("upscaled");
        assert_eq!(got.len(), 13 * 11 * 3);
        // A cubic kernel overshoots on a sharp edge, so the output is allowed to
        // exceed the source's brightest sample — but only by a little, and it
        // must be clamped rather than wrapped into black. The source's brightest
        // sample is well below 255, so this is a real bound and not a restatement
        // of the return type.
        let ceiling = SOURCE.iter().copied().max().expect("non-empty");
        let brightest = got.iter().copied().max().expect("non-empty");
        assert!(
            brightest <= ceiling + 16,
            "an upsample overshot by {}: source ceiling {ceiling}, output {brightest}",
            brightest - ceiling
        );
        assert!(got.iter().any(|value| *value > 0));
    }

    #[test]
    fn a_single_pixel_image_resamples_to_that_value() {
        let got = resample_bicubic(&[200, 100, 50], 1, 1, 3, 4, 4).expect("resampled");
        assert_eq!(got.len(), 4 * 4 * 3);
        // A single pixel has no neighbours, so every output sample is that
        // pixel: a convolution kernel normalised over one tap returns it exactly.
        for (index, value) in got.iter().enumerate() {
            let expected = [200u8, 100, 50][index % 3];
            assert_eq!(*value, expected, "pixel {index}");
        }
    }

    #[test]
    fn a_length_that_does_not_match_is_refused() {
        assert!(matches!(
            resample_bicubic(&SOURCE[..100], 8, 8, 3, 5, 3).expect_err("short"),
            ResampleError::LengthMismatch {
                quantity: "source",
                ..
            }
        ));
    }

    #[test]
    fn a_zero_extent_is_refused() {
        assert_eq!(
            resample_bicubic(&[], 0, 8, 3, 5, 3).expect_err("zero width"),
            ResampleError::ZeroExtent
        );
        assert_eq!(
            resample_bicubic(&SOURCE, 8, 8, 3, 0, 3).expect_err("zero target"),
            ResampleError::ZeroExtent
        );
    }

    #[test]
    fn rescale_is_exactly_1_over_255() {
        assert_eq!(RESCALE, 1.0 / 255.0);
        let scaled = rescale_to_unit(&[0, 1, 128, 255]);
        assert_eq!(scaled[0], 0.0);
        assert_eq!(scaled[1], 1.0 / 255.0);
        assert_eq!(scaled[2], 128.0 / 255.0);
        assert_eq!(scaled[3], 1.0);
    }

    #[test]
    fn normalisation_is_exactly_the_processor_rule() {
        let scaled = rescale_to_unit(&[0, 255, 128]);
        let mut plane = scaled.clone();
        normalize_in_place(&mut plane, 1, &[PROCESSOR_MEAN[0]], &[PROCESSOR_STD[0]])
            .expect("normalised");
        assert_eq!(plane[0], (0.0 - 0.5) / 0.5);
        assert_eq!(plane[1], (1.0 - 0.5) / 0.5);
        assert_eq!(plane[2], ((128.0 / 255.0) - 0.5) / 0.5);
    }

    #[test]
    fn the_processor_mean_and_std_are_the_checkpoint_values() {
        assert_eq!(PROCESSOR_MEAN, [0.5, 0.5, 0.5]);
        assert_eq!(PROCESSOR_STD, [0.5, 0.5, 0.5]);
    }

    #[test]
    fn normalisation_applies_per_channel_not_per_sample() {
        let mut plane = rescale_to_unit(&[0, 255, 0, 255, 0, 255]);
        normalize_in_place(&mut plane, RGB_CHANNELS, &PROCESSOR_MEAN, &PROCESSOR_STD)
            .expect("normalised");
        assert_eq!(plane.len(), 6);
        // Two RGB pixels: the extremes map to -1 and 1 on every channel.
        for value in &plane {
            assert!((value.abs() - 1.0).abs() < 1e-6, "got {value}");
        }
    }

    #[test]
    fn a_wrong_length_mean_or_std_is_refused() {
        let mut plane = vec![0.0f32; 6];
        assert_eq!(
            normalize_in_place(&mut plane, 3, &[0.5], &[0.5; 3]).expect_err("mean"),
            ResampleError::ChannelCount {
                quantity: "mean",
                expected: 3,
                found: 1
            }
        );
        assert_eq!(
            normalize_in_place(&mut plane, 3, &[0.5; 3], &[0.5; 2]).expect_err("std"),
            ResampleError::ChannelCount {
                quantity: "std",
                expected: 3,
                found: 2
            }
        );
    }

    #[test]
    fn a_zero_standard_deviation_is_refused_rather_than_dividing_by_it() {
        let mut plane = vec![0.0f32; 6];
        assert_eq!(
            normalize_in_place(&mut plane, 3, &[0.5; 3], &[0.5, 0.0, 0.5]).expect_err("zero std"),
            ResampleError::ZeroStd { channel: 1 }
        );
    }

    #[test]
    fn an_alternate_channel_count_round_trips() {
        // A single-channel source is not what the tower consumes, but the
        // resampler must not be hardwired to three.
        let source = vec![10u8, 20, 30, 40];
        let got = resample_bicubic(&source, 2, 2, 1, 4, 4).expect("resampled");
        assert_eq!(got.len(), 4 * 4);
        let mut plane = rescale_to_unit(&got);
        normalize_in_place(&mut plane, 1, &[0.5], &[0.5]).expect("normalised");
        assert_eq!(plane.len(), 16);
    }

    /// Reference single-threaded scalar implementation for bit-exact equivalence checks.
    fn reference_resample_bicubic(
        source: &[u8],
        width: u32,
        height: u32,
        channels: usize,
        target_width: u32,
        target_height: u32,
    ) -> Vec<u8> {
        let compute_taps = |input: u32, output: u32| -> Vec<(usize, Vec<f64>)> {
            let scale = f64::from(input) / f64::from(output);
            let filter_scale = scale.max(1.0);
            let support = 2.0 * filter_scale;
            let length = i64::from(input);
            (0..output)
                .map(|position| {
                    let centre = (f64::from(position) + 0.5) * scale;
                    let low = ((centre - support + 0.5) as i64).clamp(0, length);
                    let high = ((centre + support + 0.5) as i64).clamp(0, length);
                    let start = low as usize;
                    let stop = (high as usize).max(start);
                    let mut weights: Vec<f64> = (start..stop)
                        .map(|index| bicubic_kernel((index as f64 + 0.5 - centre) / filter_scale))
                        .collect();
                    let total: f64 = weights.iter().sum();
                    if total != 0.0 {
                        for weight in weights.iter_mut() {
                            *weight /= total;
                        }
                    }
                    (start, weights)
                })
                .collect()
        };

        let horizontal = compute_taps(width, target_width);
        let vertical = compute_taps(height, target_height);
        let w = width as usize;
        let tw = target_width as usize;
        let h = height as usize;
        let th = target_height as usize;

        let mut middle = vec![0u8; tw * h * channels];
        for row in 0..h {
            let base = row * w * channels;
            for (column, (start, weights)) in horizontal.iter().enumerate() {
                let out = row * tw * channels + column * channels;
                for channel in 0..channels {
                    let mut sum = 0.0f64;
                    for (offset, weight) in weights.iter().enumerate() {
                        let index = (start + offset) * channels + channel;
                        sum += weight * f64::from(source[base + index]);
                    }
                    middle[out + channel] = quantise(sum);
                }
            }
        }

        let mut output = vec![0u8; tw * th * channels];
        for (row, (start, weights)) in vertical.iter().enumerate() {
            for column in 0..tw {
                let out = row * tw * channels + column * channels;
                for channel in 0..channels {
                    let mut sum = 0.0f64;
                    for (offset, weight) in weights.iter().enumerate() {
                        let index = (start + offset) * tw * channels + column * channels + channel;
                        sum += weight * f64::from(middle[index]);
                    }
                    output[out + channel] = quantise(sum);
                }
            }
        }
        output
    }

    fn deterministic_image(width: u32, height: u32, channels: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width as usize * height as usize * channels);
        for y in 0..height {
            for x in 0..width {
                for c in 0..channels as u32 {
                    let v = x
                        .wrapping_mul(37)
                        .wrapping_add(y.wrapping_mul(17))
                        .wrapping_add(c.wrapping_mul(53))
                        .wrapping_add((x ^ y).wrapping_mul(13));
                    out.push((v & 0xff) as u8);
                }
            }
        }
        out
    }

    #[test]
    fn optimized_resample_is_bit_exact_against_scalar_reference() {
        let cases: &[(u32, u32, usize, u32, u32)] = &[
            // Small & single-pixel
            (1, 1, 3, 1, 1),
            (1, 1, 3, 4, 4),
            (8, 8, 3, 5, 3),
            // Odd & non-multiple extents
            (17, 13, 3, 23, 19),
            (33, 29, 3, 13, 17),
            // Single-row & single-column
            (1, 64, 3, 1, 37),
            (64, 1, 3, 37, 1),
            (1, 257, 3, 5, 193),
            (257, 1, 3, 193, 5),
            // One-axis identity (small and multi-threaded)
            (19, 23, 3, 19, 11),
            (19, 23, 3, 11, 23),
            (320, 257, 3, 320, 224),
            (320, 257, 3, 289, 257),
            // Alternate channel counts (small and multi-threaded)
            (17, 15, 1, 11, 19),
            (17, 15, 4, 11, 19),
            (300, 260, 1, 270, 230),
            (300, 260, 4, 270, 230),
            // Multi-threaded large RGB (including odd row counts for 2-row remainder)
            (320, 257, 3, 289, 211),
            (400, 300, 3, 317, 229),
        ];

        for &(w, h, channels, tw, th) in cases {
            let src = deterministic_image(w, h, channels);
            let expected = reference_resample_bicubic(&src, w, h, channels, tw, th);
            let got = resample_bicubic(&src, w, h, channels, tw, th).expect("resampled");
            assert_eq!(
                got, expected,
                "bit-exact mismatch for {w}x{h}x{channels} -> {tw}x{th}"
            );
        }
    }

    #[test]
    fn small_images_do_not_spawn_worker_threads() {
        assert_eq!(worker_count(1, 1), 1);
        assert_eq!(worker_count(8 * 8, 8), 1);
        assert_eq!(worker_count(PARALLEL_PIXEL_THRESHOLD - 1, 256), 1);
        assert_eq!(worker_count(PARALLEL_PIXEL_THRESHOLD * 4, 1), 1);
        let parallel = worker_count(PARALLEL_PIXEL_THRESHOLD, 256);
        assert!((1..=MAX_WORKER_THREADS).contains(&parallel));
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    // ---- Correction round, phase one -------------------------------------
    //
    // `normalize_in_place` is public, so these call it directly rather than
    // going through `compose`, which guards its own channel count and would
    // hide the defect.

    #[test]
    fn zero_channels_are_refused_before_anything_is_divided() {
        // Every earlier guard compares a length against `channels` and so
        // passes when both are zero, leaving the division by `channels` to
        // panic. A named refusal is the contract.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            normalize_in_place(&mut [], 0, &[], &[])
        }));

        assert!(
            outcome.is_ok(),
            "zero channels panicked instead of being refused"
        );
        assert!(
            outcome.expect("no panic").is_err(),
            "zero channels must be a refusal, not Ok"
        );
    }

    #[test]
    fn a_partial_pixel_is_refused_rather_than_silently_dropped() {
        // Four samples over three channels leaves one sample belonging to no
        // pixel. Iterating whole frames would drop it without a word.
        let mut plane = vec![1.0f32, 2.0, 3.0, 4.0];
        let outcome = normalize_in_place(&mut plane, 3, &[0.0; 3], &[1.0; 3]);

        assert!(
            outcome.is_err(),
            "a partial pixel must be refused, got {outcome:?}"
        );
    }

    #[test]
    fn a_zero_channel_count_is_refused_even_with_a_long_plane() {
        // The same defect with a non-empty buffer, so the refusal cannot be an
        // artefact of an empty slice.
        let mut plane = vec![1.0f32; 9];
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            normalize_in_place(&mut plane, 0, &[], &[])
        }));

        assert!(outcome.is_ok(), "zero channels panicked");
        assert!(outcome.expect("no panic").is_err());
    }

    // Positive control: the ordinary call is untouched.
    #[test]
    fn a_whole_number_of_pixels_still_normalises() {
        let mut plane = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        normalize_in_place(&mut plane, 3, &[0.5, 0.5, 0.5], &[0.5, 0.5, 0.5])
            .expect("two whole pixels");
        assert_eq!(plane, vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0]);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn openclip_rgb_normalization_matches_hand_computed_reference() {
        assert_eq!(OPENCLIP_MEAN, [0.48145466, 0.4578275, 0.40821073]);
        assert_eq!(OPENCLIP_STD, [0.26862954, 0.26130258, 0.27577711]);

        let rgb = [0u8, 128, 255, 255, 0, 128];
        let got = rescale_and_normalize_rgb(&rgb, &OPENCLIP_MEAN, &OPENCLIP_STD)
            .expect("openclip normalize");

        // Hand-computed: (u8 * (1/255) - mean[c]) / std[c].
        let expected = [
            (0.0f32 * RESCALE - 0.48145466f32) / 0.26862954f32,
            (128.0f32 * RESCALE - 0.4578275f32) / 0.26130258f32,
            (255.0f32 * RESCALE - 0.40821073f32) / 0.27577711f32,
            (255.0f32 * RESCALE - 0.48145466f32) / 0.26862954f32,
            (0.0f32 * RESCALE - 0.4578275f32) / 0.26130258f32,
            (128.0f32 * RESCALE - 0.40821073f32) / 0.27577711f32,
        ];
        assert_eq!(got.len(), expected.len());
        for (idx, (&actual, &ref_val)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - ref_val).abs() <= 1e-6,
                "channel sample {idx}: got {actual}, expected {ref_val}"
            );
        }

        // Failure paths: partial pixel and zero std are refused.
        assert_eq!(
            rescale_and_normalize_rgb(&[1, 2], &OPENCLIP_MEAN, &OPENCLIP_STD),
            Err(ResampleError::PartialPixel {
                samples: 2,
                channels: RGB_CHANNELS,
            })
        );
        assert_eq!(
            rescale_and_normalize_rgb(&[1, 2, 3], &OPENCLIP_MEAN, &[0.25, 0.0, 0.25]),
            Err(ResampleError::ZeroStd { channel: 1 })
        );
    }
}
