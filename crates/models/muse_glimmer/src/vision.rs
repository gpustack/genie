#![forbid(unsafe_code)]

//! 50-layer ViT-G/14 perception encoder (`muse_glimmer_vision`), `vision_adapter`,
//! and `vision_projection` for `muse_glimmer`.
//!
//! Architecture contract verified against upstream `modeling_muse_glimmer.py`:
//! - Patchification: `(T_patch, C, pH, pW)` (`2 * 3 * 14 * 14 = 1176`), odd-frame
//!   videos pad by repeating the last frame to a multiple of `patch_temporal = 2`.
//! - `patch_embedder`: linear `[1536, 1176]` + 32×32 `ij` bilinear
//!   (`align_corners = false`, `padding = "zeros"`) position interpolation over
//!   `(t, w, h)`.
//! - `ln_pre` (`LayerNorm`, `eps = 1e-5`) -> gather into `window_index` order
//!   (`window_size = pos_emb_height * patch_size = 448`, `spatial_merge_size = 1`).
//! - 50 transformer blocks (`3:1` `window_attention` / `full_attention` with
//!   Layer 49 `full_attention`), 2D axial NeoX RoPE (`theta = 10000.0`,
//!   `head_dim = 96`, `position_ids = (w + 1, h + 1)`), `LayerNorm` (`1e-5`),
//!   exact `GELU` MLP (`1536 -> 8960 -> 1536`).
//! - Un-permute via `argsort(window_index)` -> `ln_post` (`1e-5`).
//! - For video inputs when `video_compression_ratio > 1` (e.g. `4`, `side = 2`):
//!   `side × side` spatial average pooling AFTER `ln_post` and BEFORE
//!   `pixel_shuffle` + `vision_adapter` + `vision_projection`.
//! - Channel-major `pixel_shuffle`: `[N, merge^2, dim] -> permute(0, 2, 1) -> [N, dim * merge^2]`.
//! - `vision_adapter`: `gelu(fc2(gelu(fc1(x))))` (`[6144 -> 4096 -> 4096]`, no bias).
//! - `vision_projection`: linear `[4096 -> 6656]`, no bias.
//! - Outputs raw `vision_projection` rows (`[merged_tokens, text_hidden_size]`)
//!   WITHOUT applying `perception_emb_norm` here — `model.rs` applies the single
//!   weightless FP32 RMSNorm (`rmsnorm_unit_f32`, `eps = 1e-5`) ONCE over all
//!   prompt rows (text + injected vision) right before Layer 0.

use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;

use blocks::gguf::{GgmlType, GgufError, GgufFile};
use metal::nn::ggml_linear::{
    encode_ggml_linear, GgmlLinearScratch, GgmlLinearShape, GgmlWeightFormat, GGML_MAX_PANEL_BYTES,
    GGML_TILED_DEQUANT_MIN_ROWS,
};
use metal::nn::loop_ops::{encode_add_f32, ADD_VEC4_F32_KERNEL};
use metal::nn::{
    encode_linear, encode_vision_axial_rope, encode_vision_axial_rope_interleaved,
    encode_vision_bias, encode_vision_gelu, encode_vision_layer_norm,
    encode_vision_segment_attention, required_ggml_linear_kernels, required_linear_kernels, Buffer,
    Device, Encoder, GpuError, HardwareTier, LinearParams, LinearScratch, VisionAttentionShape,
    VisionBiasShape, VisionError as MetalVisionError, VisionNormShape, VisionRopeShape,
    WeightFormat, VISION_AXIAL_ROPE_INTERLEAVED_KERNEL, VISION_AXIAL_ROPE_KERNEL,
    VISION_BIAS_KERNEL, VISION_GELU_EXACT_KERNEL, VISION_GELU_TANH_KERNEL,
    VISION_LAYER_NORM_KERNEL, VISION_SEG_ATTENTION_KERNEL,
};

use crate::config::{
    MuseGlimmerConfig, MuseGlimmerConfigError, MuseGlimmerVisionConfig, MuseGlimmerVisionLayerType,
};
use crate::ggml_dequant::dequantize_ggml_matrix_to_f32;
use crate::mmap::MappedShard;
use crate::weights::{
    bind_gguf_linear_zero_copy, bytes_to_f32_vec, decode_gguf_1d_f32_from_shard,
    f32_slice_to_bytes, ggml_type_to_weight_format, GpuLinearWeight, MuseGlimmerUploader,
    MuseGlimmerWeightError, MuseGlimmerWeights,
};

const ADD_F32_KERNEL: &str = "add_f32";

/// Vision tower geometry, weight-loading, or execution errors.
#[derive(Debug)]
pub enum MuseGlimmerVisionError {
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    Config(MuseGlimmerConfigError),
    Gguf(GgufError),
    Weight(MuseGlimmerWeightError),
    MetalVision(MetalVisionError),
    Gpu(GpuError),
}

impl fmt::Display for MuseGlimmerVisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { context, detail } => {
                write!(f, "vision shape error in {context}: {detail}")
            }
            Self::Config(err) => write!(f, "vision config error: {err}"),
            Self::Gguf(err) => write!(f, "vision GGUF error: {err}"),
            Self::Weight(err) => write!(f, "vision weight error: {err}"),
            Self::MetalVision(err) => write!(f, "vision kernel error: {err}"),
            Self::Gpu(err) => write!(f, "vision GPU error: {err}"),
        }
    }
}

impl std::error::Error for MuseGlimmerVisionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidShape { .. } => None,
            Self::Config(err) => Some(err),
            Self::Gguf(err) => Some(err),
            Self::Weight(err) => Some(err),
            Self::MetalVision(err) => Some(err),
            Self::Gpu(err) => Some(err),
        }
    }
}

impl From<MuseGlimmerConfigError> for MuseGlimmerVisionError {
    fn from(err: MuseGlimmerConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<GgufError> for MuseGlimmerVisionError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<MuseGlimmerWeightError> for MuseGlimmerVisionError {
    fn from(err: MuseGlimmerWeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<MetalVisionError> for MuseGlimmerVisionError {
    fn from(err: MetalVisionError) -> Self {
        Self::MetalVision(err)
    }
}

impl From<GpuError> for MuseGlimmerVisionError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Patch grid dimensions `(t, h, w)` for one image (`t == 1`) or video clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGrid {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl VisionGrid {
    pub fn new(
        t: usize,
        h: usize,
        w: usize,
        merge_size: usize,
        compression_side: usize,
    ) -> Result<Self, MuseGlimmerVisionError> {
        let divisor = merge_size * compression_side;
        if t == 0 || h == 0 || w == 0 || divisor == 0 {
            return Err(MuseGlimmerVisionError::InvalidShape {
                context: "VisionGrid::new",
                detail: format!(
                    "non-positive grid ({t}, {h}, {w}), merge_size={merge_size}, compression_side={compression_side}"
                ),
            });
        }
        if !h.is_multiple_of(divisor) || !w.is_multiple_of(divisor) {
            return Err(MuseGlimmerVisionError::InvalidShape {
                context: "VisionGrid::new",
                detail: format!(
                    "grid ({h}, {w}) must be divisible by merge_size * compression_side ({divisor})"
                ),
            });
        }
        Ok(Self { t, h, w })
    }

    pub const fn patch_rows(self) -> usize {
        self.t * self.h * self.w
    }

    pub const fn pooled_grid(self, compression_side: usize) -> (usize, usize, usize) {
        (self.t, self.h / compression_side, self.w / compression_side)
    }

    pub const fn output_tokens(self, merge_size: usize, compression_side: usize) -> usize {
        let (t, ph, pw) = self.pooled_grid(compression_side);
        t * (ph / merge_size) * (pw / merge_size)
    }
}

/// Required Metal kernels for [`MuseGlimmerVisionTower`].
pub fn required_vision_kernels(tier: HardwareTier) -> Vec<&'static str> {
    let mut kernels = required_linear_kernels(&[WeightFormat::Bf16, WeightFormat::F32], tier, true);
    for k in [
        VISION_LAYER_NORM_KERNEL,
        VISION_BIAS_KERNEL,
        VISION_GELU_EXACT_KERNEL,
        VISION_GELU_TANH_KERNEL,
        VISION_AXIAL_ROPE_KERNEL,
        VISION_AXIAL_ROPE_INTERLEAVED_KERNEL,
        VISION_SEG_ATTENTION_KERNEL,
        ADD_F32_KERNEL,
        ADD_VEC4_F32_KERNEL,
    ] {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    kernels
}

/// Required GGML linear Metal kernels for a quantized `mmproj` (e.g. `Q8_0`).
pub fn required_vision_ggml_kernels(
    mmproj_formats: &[GgmlWeightFormat],
    tier: HardwareTier,
) -> Vec<&'static str> {
    required_ggml_linear_kernels(mmproj_formats, tier)
}

/// Inspect unique [`GgmlWeightFormat`]s used by 2D matrices in an `mmproj` GGUF file.
pub(crate) fn mmproj_ggml_formats(mmproj: &GgufFile) -> Vec<GgmlWeightFormat> {
    let mut formats = Vec::new();
    for t in &mmproj.tensors {
        if t.dims.len() == 2 {
            if let Some(fmt) = ggml_type_to_weight_format(t.ggml_type) {
                if !formats.contains(&fmt) {
                    formats.push(fmt);
                }
            }
        }
    }
    formats
}

/// Merge `v.patch_embd.weight` (`t = 0`) and `v.patch_embd.weight.1` (`t = 1`),
/// each `[out_channels, elems_per_frame]` in `(C, H, W)` order (e.g. `3 * 14 * 14 = 588`),
/// into `[out_channels, 2 * elems_per_frame]` matching [`patchify_video`]'s whole-slab
/// `(T, C, H, W)` patch layout.
pub fn merge_muse_glimmer_conv3d_slabs_f32(
    slab_t0: &[f32],
    slab_t1: &[f32],
    out_channels: usize,
    elems_per_frame: usize,
) -> Result<Vec<f32>, MuseGlimmerVisionError> {
    let expected = out_channels.checked_mul(elems_per_frame).ok_or_else(|| {
        MuseGlimmerVisionError::InvalidShape {
            context: "merge_muse_glimmer_conv3d_slabs_f32",
            detail: "out_channels * elems_per_frame overflow".into(),
        }
    })?;
    if out_channels == 0 || elems_per_frame == 0 {
        return Err(MuseGlimmerVisionError::InvalidShape {
            context: "merge_muse_glimmer_conv3d_slabs_f32",
            detail: format!(
                "non-positive dimensions out_channels={out_channels}, elems_per_frame={elems_per_frame}"
            ),
        });
    }
    if slab_t0.len() != expected || slab_t1.len() != expected {
        return Err(MuseGlimmerVisionError::InvalidShape {
            context: "merge_muse_glimmer_conv3d_slabs_f32",
            detail: format!(
                "slab lengths ({}, {}) != expected {expected} ({out_channels} * {elems_per_frame})",
                slab_t0.len(),
                slab_t1.len()
            ),
        });
    }
    let mut merged = Vec::with_capacity(expected * 2);
    for o in 0..out_channels {
        let base = o * elems_per_frame;
        merged.extend_from_slice(&slab_t0[base..base + elems_per_frame]);
        merged.extend_from_slice(&slab_t1[base..base + elems_per_frame]);
    }
    Ok(merged)
}

/// Exact Gaussian Error Linear Unit (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
pub fn gelu_exact(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_approx(x * std::f64::consts::FRAC_1_SQRT_2))
}

/// Tanh-approximated GELU (`gelu_pytorch_tanh`).
#[inline]
pub fn gelu_tanh(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7, matches libm closely in pure safe Rust).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Patchify a single normalized RGB image (`[3, H, W]` CHW) into
/// `[grid_h * grid_w, patch_temporal * 3 * patch_size * patch_size]` rows
/// matching upstream `(T_patch, C, pH, pW)` layout (frame repeated `patch_temporal` times).
pub fn patchify_image(
    chw: &[f32],
    height: usize,
    width: usize,
    patch_size: usize,
    patch_temporal: usize,
) -> Result<(Vec<f32>, VisionGrid), MuseGlimmerVisionError> {
    patchify_video(&[chw], height, width, patch_size, patch_temporal, 1, 1)
}

/// Patchify a sequence of normalized RGB frames (`&[&[f32]]`, each `[3, H, W]` CHW)
/// into `[grid_t * grid_h * grid_w, patch_temporal * 3 * patch_size * patch_size]`.
///
/// Odd frame counts (or any count not divisible by `patch_temporal`) repeat the
/// final frame so `padded_frames = ceil(frames / patch_temporal) * patch_temporal`,
/// matching upstream `MuseGlimmerVideoProcessor.patchify`.
pub fn patchify_video(
    frames_chw: &[&[f32]],
    height: usize,
    width: usize,
    patch_size: usize,
    patch_temporal: usize,
    merge_size: usize,
    compression_side: usize,
) -> Result<(Vec<f32>, VisionGrid), MuseGlimmerVisionError> {
    if frames_chw.is_empty() || patch_size == 0 || patch_temporal == 0 {
        return Err(MuseGlimmerVisionError::InvalidShape {
            context: "patchify_video",
            detail: "empty frame list or zero patch geometry".into(),
        });
    }
    if !height.is_multiple_of(patch_size) || !width.is_multiple_of(patch_size) {
        return Err(MuseGlimmerVisionError::InvalidShape {
            context: "patchify_video",
            detail: format!("image ({height}, {width}) not divisible by patch_size {patch_size}"),
        });
    }
    let expected_frame_len = 3 * height * width;
    for (idx, frame) in frames_chw.iter().enumerate() {
        if frame.len() != expected_frame_len {
            return Err(MuseGlimmerVisionError::InvalidShape {
                context: "patchify_video",
                detail: format!(
                    "frame {idx} length {} != 3 * {height} * {width} ({expected_frame_len})",
                    frame.len()
                ),
            });
        }
    }

    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let padded_frames = frames_chw.len().div_ceil(patch_temporal) * patch_temporal;
    let grid_t = padded_frames / patch_temporal;
    let grid = VisionGrid::new(grid_t, grid_h, grid_w, merge_size, compression_side)?;

    let patch_dim = patch_temporal * 3 * patch_size * patch_size;
    let mut out = Vec::with_capacity(grid.patch_rows() * patch_dim);
    let plane_stride = height * width;

    for gt in 0..grid_t {
        for gh in 0..grid_h {
            for gw in 0..grid_w {
                // Upstream layout: (temporal, channel, patch_h, patch_w).
                for dt in 0..patch_temporal {
                    let frame_idx = (gt * patch_temporal + dt).min(frames_chw.len() - 1);
                    let frame = frames_chw[frame_idx];
                    for c in 0..3 {
                        let c_base = c * plane_stride;
                        for ph in 0..patch_size {
                            let y = gh * patch_size + ph;
                            let row_base = c_base + y * width + gw * patch_size;
                            out.extend_from_slice(&frame[row_base..row_base + patch_size]);
                        }
                    }
                }
            }
        }
    }

    Ok((out, grid))
}

/// Compute exact upstream 32×32 `ij` bilinear position interpolation
/// (`align_corners = false`, `padding = "zeros"` over swapped `grid_thw[:, [0, 2, 1]]`).
///
/// Mirrors `MuseGlimmerVisionPatchEmbedder.forward` +
/// `get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], side, "bilinear", False, 1, "zeros")`.
pub fn interpolate_ij_position_embedding(
    pos_table: &[f32],
    side: usize,
    hidden_size: usize,
    grids: &[VisionGrid],
) -> Result<Vec<f32>, MuseGlimmerVisionError> {
    if pos_table.len() != side * side * hidden_size {
        return Err(MuseGlimmerVisionError::InvalidShape {
            context: "interpolate_ij_position_embedding",
            detail: format!(
                "pos_table len {} != {} * {} * {}",
                pos_table.len(),
                side,
                side,
                hidden_size
            ),
        });
    }
    let total_rows: usize = grids.iter().map(|g| g.patch_rows()).sum();
    let mut out = vec![0.0f32; total_rows * hidden_size];
    let mut row_cursor = 0usize;

    for &g in grids {
        // Upstream passes `grid_thw[:, [0, 2, 1]]` => axis0_size = w, axis1_size = h.
        let axis0_size = g.w;
        let axis1_size = g.h;
        let frame_patches = g.h * g.w;
        for _t in 0..g.t {
            for within in 0..frame_patches {
                let r = within / axis1_size;
                let c = within % axis1_size;
                let (r_taps, r_weights) = bilinear_axis_taps_zero_pad(r, axis0_size, side);
                let (c_taps, c_weights) = bilinear_axis_taps_zero_pad(c, axis1_size, side);

                let dst = &mut out[row_cursor * hidden_size..(row_cursor + 1) * hidden_size];
                for (&rt, &rw) in r_taps.iter().zip(r_weights.iter()) {
                    if rw == 0.0 {
                        continue;
                    }
                    for (&ct, &cw) in c_taps.iter().zip(c_weights.iter()) {
                        let w = rw * cw;
                        if w == 0.0 {
                            continue;
                        }
                        let tbl_idx = rt * side + ct;
                        let src = &pos_table[tbl_idx * hidden_size..(tbl_idx + 1) * hidden_size];
                        for d in 0..hidden_size {
                            dst[d] += src[d] * w;
                        }
                    }
                }
                row_cursor += 1;
            }
        }
    }

    Ok(out)
}

#[inline]
fn bilinear_axis_taps_zero_pad(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = (index as f32 + 0.5) * (side as f32) / (size as f32) - 0.5;
    let floor = src.floor();
    let floor_i = floor as isize;
    let max_i = (side as isize) - 1;
    let mut taps = [0usize; 2];
    let mut weights = [0.0f32; 2];
    for (k, offset) in [0isize, 1isize].into_iter().enumerate() {
        let raw = floor_i + offset;
        let dist = (src - (floor + offset as f32)).abs();
        let mut w = (1.0 - dist).max(0.0);
        if raw < 0 || raw > max_i {
            w = 0.0;
        }
        taps[k] = raw.clamp(0, max_i) as usize;
        weights[k] = w;
    }
    (taps, weights)
}

/// Build cumulative full-attention segment boundaries (`merge_temporal = false`: one segment per frame).
pub fn build_full_cu_seqlens(grids: &[VisionGrid]) -> Vec<u32> {
    let mut cu = vec![0u32];
    let mut acc = 0u32;
    for &g in grids {
        let frame_len = (g.h * g.w) as u32;
        for _ in 0..g.t {
            acc += frame_len;
            cu.push(acc);
        }
    }
    cu
}

/// Build exact upstream `(window_index, cu_window_seqlens)` with `spatial_merge_size = 1`
/// and `window_patches = pos_emb_height` (`32` patches per window side on ViT-G/14).
pub fn build_window_index(grids: &[VisionGrid], window_patches: usize) -> (Vec<usize>, Vec<u32>) {
    let mut window_index = Vec::new();
    let mut cu_window = vec![0u32];
    let mut base_offset = 0usize;

    for &g in grids {
        let num_wh = g.h.div_ceil(window_patches);
        let num_ww = g.w.div_ceil(window_patches);
        for t in 0..g.t {
            let t_base = base_offset + t * g.h * g.w;
            for wh in 0..num_wh {
                let h_start = wh * window_patches;
                let h_end = (h_start + window_patches).min(g.h);
                for ww in 0..num_ww {
                    let w_start = ww * window_patches;
                    let w_end = (w_start + window_patches).min(g.w);
                    let mut count = 0u32;
                    for h in h_start..h_end {
                        for w in w_start..w_end {
                            window_index.push(t_base + h * g.w + w);
                            count += 1;
                        }
                    }
                    if count > 0 {
                        let prev = *cu_window.last().unwrap_or(&0);
                        cu_window.push(prev + count);
                    }
                }
            }
        }
        base_offset += g.patch_rows();
    }

    (window_index, cu_window)
}

/// Build 2D axial RoPE `uint2(w + 1, h + 1)` position coordinates in raster order
/// (matching upstream `get_vision_position_ids(grid_thw, 1).flip(-1) + 1`).
pub fn build_vision_rope_positions(grids: &[VisionGrid]) -> Vec<[u32; 2]> {
    let total: usize = grids.iter().map(|g| g.patch_rows()).sum();
    let mut pos = Vec::with_capacity(total);
    for &g in grids {
        for _ in 0..g.t {
            for h in 0..g.h {
                for w in 0..g.w {
                    pos.push([(w + 1) as u32, (h + 1) as u32]);
                }
            }
        }
    }
    pos
}

/// Spatial average pooling over `side × side` blocks on each `(t, h, w, dim)` grid.
///
/// Applied AFTER `ln_post` and BEFORE `pixel_shuffle` + `vision_adapter` +
/// `vision_projection` for video inputs when `video_compression_ratio > 1`.
pub fn spatial_avg_pool_grid(
    hidden: &[f32],
    grids: &[VisionGrid],
    dim: usize,
    side: usize,
) -> Result<(Vec<f32>, Vec<VisionGrid>), MuseGlimmerVisionError> {
    if side <= 1 {
        return Ok((hidden.to_vec(), grids.to_vec()));
    }
    let total_in: usize = grids.iter().map(|g| g.patch_rows()).sum();
    if hidden.len() != total_in * dim {
        return Err(MuseGlimmerVisionError::InvalidShape {
            context: "spatial_avg_pool_grid",
            detail: format!("hidden len {} != {} * {dim}", hidden.len(), total_in),
        });
    }
    let area = (side * side) as f64;
    let mut pooled_grids = Vec::with_capacity(grids.len());
    let mut total_out = 0usize;
    for &g in grids {
        if !g.h.is_multiple_of(side) || !g.w.is_multiple_of(side) {
            return Err(MuseGlimmerVisionError::InvalidShape {
                context: "spatial_avg_pool_grid",
                detail: format!("grid ({}, {}) not divisible by pool side {side}", g.h, g.w),
            });
        }
        let pg = VisionGrid {
            t: g.t,
            h: g.h / side,
            w: g.w / side,
        };
        total_out += pg.patch_rows();
        pooled_grids.push(pg);
    }

    let mut out = vec![0.0f32; total_out * dim];
    let mut in_base = 0usize;
    let mut out_row = 0usize;

    for (&g, &pg) in grids.iter().zip(pooled_grids.iter()) {
        for t in 0..g.t {
            let frame_base = in_base + t * g.h * g.w;
            for oh in 0..pg.h {
                for ow in 0..pg.w {
                    let dst = &mut out[out_row * dim..(out_row + 1) * dim];
                    let mut acc = vec![0.0f64; dim];
                    for dh in 0..side {
                        let ih = oh * side + dh;
                        for dw in 0..side {
                            let iw = ow * side + dw;
                            let idx = frame_base + ih * g.w + iw;
                            let src = &hidden[idx * dim..(idx + 1) * dim];
                            for d in 0..dim {
                                acc[d] += f64::from(src[d]);
                            }
                        }
                    }
                    for d in 0..dim {
                        dst[d] = (acc[d] / area) as f32;
                    }
                    out_row += 1;
                }
            }
        }
        in_base += g.patch_rows();
    }

    Ok((out, pooled_grids))
}

/// Channel-major `pixel_shuffle` matching upstream `MuseGlimmerVisionModel.pixel_shuffle`:
/// groups each `merge × merge` spatial block and transposes `[merge^2, dim]` -> `[dim, merge^2]`.
pub fn pixel_shuffle_channel_major(
    hidden: &[f32],
    grids: &[VisionGrid],
    dim: usize,
    merge_size: usize,
) -> Result<Vec<f32>, MuseGlimmerVisionError> {
    let total_in: usize = grids.iter().map(|g| g.patch_rows()).sum();
    if hidden.len() != total_in * dim {
        return Err(MuseGlimmerVisionError::InvalidShape {
            context: "pixel_shuffle_channel_major",
            detail: format!("hidden len {} != {} * {dim}", hidden.len(), total_in),
        });
    }
    let m2 = merge_size * merge_size;
    let out_dim = dim * m2;
    let total_out: usize = grids
        .iter()
        .map(|g| g.t * (g.h / merge_size) * (g.w / merge_size))
        .sum();
    let mut out = vec![0.0f32; total_out * out_dim];
    let mut in_base = 0usize;
    let mut out_row = 0usize;

    for &g in grids {
        if !g.h.is_multiple_of(merge_size) || !g.w.is_multiple_of(merge_size) {
            return Err(MuseGlimmerVisionError::InvalidShape {
                context: "pixel_shuffle_channel_major",
                detail: format!(
                    "grid ({}, {}) not divisible by merge_size {merge_size}",
                    g.h, g.w
                ),
            });
        }
        let bh_count = g.h / merge_size;
        let bw_count = g.w / merge_size;
        for t in 0..g.t {
            let frame_base = in_base + t * g.h * g.w;
            for bh in 0..bh_count {
                for bw in 0..bw_count {
                    let dst = &mut out[out_row * out_dim..(out_row + 1) * out_dim];
                    // Upstream: `hidden_states[shuffle_index].view(-1, m2, dim).permute(0, 2, 1).reshape(-1, dim * m2)`
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let s = mh * merge_size + mw;
                            let ih = bh * merge_size + mh;
                            let iw = bw * merge_size + mw;
                            let src_idx = frame_base + ih * g.w + iw;
                            let src = &hidden[src_idx * dim..(src_idx + 1) * dim];
                            for d in 0..dim {
                                dst[d * m2 + s] = src[d];
                            }
                        }
                    }
                    out_row += 1;
                }
            }
        }
        in_base += g.patch_rows();
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// GPU ViT-G/14 Vision Tower
// ---------------------------------------------------------------------------

struct VisionBlockGpuWeights {
    norm1_w: Buffer,
    norm1_b: Buffer,
    q_proj: GpuLinearWeight,
    q_bias: Buffer,
    k_proj: GpuLinearWeight,
    k_bias: Buffer,
    v_proj: GpuLinearWeight,
    v_bias: Buffer,
    proj: GpuLinearWeight,
    proj_bias: Buffer,
    norm2_w: Buffer,
    norm2_b: Buffer,
    fc1: GpuLinearWeight,
    fc1_bias: Buffer,
    fc2: GpuLinearWeight,
    fc2_bias: Buffer,
}

/// GPU-resident 50-layer ViT-G/14 vision tower + `vision_adapter` + `vision_projection`.
pub struct MuseGlimmerVisionTower {
    config: MuseGlimmerVisionConfig,
    text_hidden_size: usize,
    projector_hidden_size: usize,
    projector_hidden_act: String,
    /// `false` for HF SafeTensors NeoX 2D axial RoPE; `true` for GGUF `mmproj`
    /// `_unpermute_for_rope` adjacent-pair (`NORM`) 2D axial RoPE (`0` dirty COW pages).
    rope_is_interleaved: bool,
    patch_embedding: GpuLinearWeight,
    position_embedding_table: Vec<f32>,
    ln_pre_w: Buffer,
    ln_pre_b: Buffer,
    layers: Vec<VisionBlockGpuWeights>,
    ln_post_w: Buffer,
    ln_post_b: Buffer,
    adapter_fc1: GpuLinearWeight,
    adapter_fc2: GpuLinearWeight,
    vision_projection: GpuLinearWeight,
    ggml_formats: Vec<GgmlWeightFormat>,
    _mmproj_shard: Option<Arc<MappedShard>>,
    gpu_bytes: usize,
}

impl MuseGlimmerVisionTower {
    /// Try loading the vision tower from `weights`.
    ///
    /// Returns `Ok((None, warning))` if the checkpoint omits the vision tower or
    /// stores unsupported quantized vision weights, allowing clean text-only
    /// operation with a `genie: warning:` diagnostic.
    pub fn try_load(
        device: &Device,
        cfg: &MuseGlimmerConfig,
        weights: &MuseGlimmerWeights,
    ) -> Result<(Option<Self>, Option<String>), MuseGlimmerVisionError> {
        let (eligible, warning) = weights.check_vision_eligibility(cfg);
        if !eligible {
            if let Some(msg) = &warning {
                eprintln!("{msg}");
            }
            return Ok((None, warning));
        }
        let tower = Self::load(device, cfg, weights)?;
        Ok((Some(tower), None))
    }

    /// Load all ViT-G/14, `vision_adapter`, and `vision_projection` weights onto `device`.
    pub fn load(
        device: &Device,
        cfg: &MuseGlimmerConfig,
        weights: &MuseGlimmerWeights,
    ) -> Result<Self, MuseGlimmerVisionError> {
        let vc = cfg
            .vision_config
            .as_ref()
            .ok_or_else(|| MuseGlimmerVisionError::InvalidShape {
                context: "MuseGlimmerVisionTower::load",
                detail: "config has no vision_config".into(),
            })?
            .clone();
        let root = weights.prefixes.vision_root.as_deref().ok_or_else(|| {
            MuseGlimmerVisionError::Weight(MuseGlimmerWeightError::MissingTensor(
                "model.vision_tower.*".into(),
            ))
        })?;

        let mut uploader = MuseGlimmerUploader::new(device, weights)?;
        let dim = vc.hidden_size;
        let inter = vc.intermediate_size;
        let patch_in = vc.patch_input_dim();
        let pos_rows = vc.pos_emb_height * vc.pos_emb_width;
        let merged_dim = vc.merged_hidden_size();
        let proj_dim = cfg.projector_hidden_size;
        let text_h = cfg.text_config.hidden_size;

        let patch_embedding = uploader.upload_linear(
            &format!("{root}vision_tower.patch_embedder.patch_embedding"),
            dim,
            patch_in,
        )?;
        let pos_key = format!("{root}vision_tower.patch_embedder.position_embedding_table.weight");
        let pos_meta = weights.tensor(&pos_key)?;
        if pos_meta.shape != [pos_rows, dim] {
            return Err(MuseGlimmerVisionError::Weight(
                MuseGlimmerWeightError::ShapeMismatch {
                    tensor: pos_key,
                    expected: vec![pos_rows, dim],
                    actual: pos_meta.shape.clone(),
                },
            ));
        }
        let position_embedding_table = weights.read_tensor_f32(&pos_key)?;

        // Vision LayerNorm weights & biases are ALWAYS unshifted (`shift = 0.0`).
        let (ln_pre_w, _) =
            uploader.upload_1d_f32(&format!("{root}vision_tower.ln_pre.weight"), dim, 0.0)?;
        let (ln_pre_b, _) =
            uploader.upload_1d_f32(&format!("{root}vision_tower.ln_pre.bias"), dim, 0.0)?;
        let (ln_post_w, _) =
            uploader.upload_1d_f32(&format!("{root}vision_tower.ln_post.weight"), dim, 0.0)?;
        let (ln_post_b, _) =
            uploader.upload_1d_f32(&format!("{root}vision_tower.ln_post.bias"), dim, 0.0)?;

        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for i in 0..vc.num_hidden_layers {
            let p = format!("{root}vision_tower.layers.{i}.");
            let (norm1_w, _) = uploader.upload_1d_f32(&format!("{p}norm1.weight"), dim, 0.0)?;
            let (norm1_b, _) = uploader.upload_1d_f32(&format!("{p}norm1.bias"), dim, 0.0)?;
            let q_proj = uploader.upload_linear(&format!("{p}attn.q_proj"), dim, dim)?;
            let (q_bias, _) = uploader.upload_1d_f32(&format!("{p}attn.q_proj.bias"), dim, 0.0)?;
            let k_proj = uploader.upload_linear(&format!("{p}attn.k_proj"), dim, dim)?;
            let (k_bias, _) = uploader.upload_1d_f32(&format!("{p}attn.k_proj.bias"), dim, 0.0)?;
            let v_proj = uploader.upload_linear(&format!("{p}attn.v_proj"), dim, dim)?;
            let (v_bias, _) = uploader.upload_1d_f32(&format!("{p}attn.v_proj.bias"), dim, 0.0)?;
            let proj = uploader.upload_linear(&format!("{p}attn.proj"), dim, dim)?;
            let (proj_bias, _) = uploader.upload_1d_f32(&format!("{p}attn.proj.bias"), dim, 0.0)?;
            let (norm2_w, _) = uploader.upload_1d_f32(&format!("{p}norm2.weight"), dim, 0.0)?;
            let (norm2_b, _) = uploader.upload_1d_f32(&format!("{p}norm2.bias"), dim, 0.0)?;
            let fc1 = uploader.upload_linear(&format!("{p}mlp.fc1"), inter, dim)?;
            let (fc1_bias, _) = uploader.upload_1d_f32(&format!("{p}mlp.fc1.bias"), inter, 0.0)?;
            let fc2 = uploader.upload_linear(&format!("{p}mlp.fc2"), dim, inter)?;
            let (fc2_bias, _) = uploader.upload_1d_f32(&format!("{p}mlp.fc2.bias"), dim, 0.0)?;

            layers.push(VisionBlockGpuWeights {
                norm1_w,
                norm1_b,
                q_proj,
                q_bias,
                k_proj,
                k_bias,
                v_proj,
                v_bias,
                proj,
                proj_bias,
                norm2_w,
                norm2_b,
                fc1,
                fc1_bias,
                fc2,
                fc2_bias,
            });
        }

        let adapter_fc1 =
            uploader.upload_linear(&format!("{root}vision_adapter.fc1"), proj_dim, merged_dim)?;
        let adapter_fc2 =
            uploader.upload_linear(&format!("{root}vision_adapter.fc2"), proj_dim, proj_dim)?;
        let vision_projection =
            uploader.upload_linear(&format!("{root}vision_projection"), text_h, proj_dim)?;

        Ok(Self {
            config: vc,
            text_hidden_size: text_h,
            projector_hidden_size: proj_dim,
            projector_hidden_act: cfg.projector_hidden_act.clone(),
            rope_is_interleaved: false,
            patch_embedding,
            position_embedding_table,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1,
            adapter_fc2,
            vision_projection,
            ggml_formats: Vec::new(),
            _mmproj_shard: None,
            gpu_bytes: uploader.uploaded_bytes(),
        })
    }

    /// Load a `muse-glimmer-1.5` `mmproj` GGUF v3 file (`BF16` or `Q8_0`) onto `device`
    /// using zero-copy `MAP_PRIVATE` shard binding (`0` dirty COW pages) and
    /// adjacent-pair `NORM` 2D axial RoPE.
    pub fn load_mmproj(
        device: &Device,
        mmproj_path: &Path,
        text_hidden_size: usize,
    ) -> Result<(Self, MuseGlimmerVisionConfig), MuseGlimmerVisionError> {
        let mmproj = GgufFile::open(mmproj_path)?;
        Self::load_mmproj_file(device, &mmproj, text_hidden_size)
    }

    /// Load from an already-parsed `mmproj` [`GgufFile`].
    pub fn load_mmproj_file(
        device: &Device,
        mmproj: &GgufFile,
        text_hidden_size: usize,
    ) -> Result<(Self, MuseGlimmerVisionConfig), MuseGlimmerVisionError> {
        let (vc, merged_dim, proj_dim) =
            MuseGlimmerVisionConfig::from_mmproj_gguf(mmproj, text_hidden_size)?;
        let mm_path = mmproj.path.as_deref().ok_or_else(|| {
            MuseGlimmerVisionError::Config(MuseGlimmerConfigError::Invalid(
                "mmproj GgufFile has no backing path".into(),
            ))
        })?;
        let shard = Arc::new(MappedShard::open(mm_path).map_err(MuseGlimmerWeightError::from)?);
        let shard_buf = shard
            .bind_zero_copy_readonly(device)
            .map_err(MuseGlimmerWeightError::from)?;

        let dim = vc.hidden_size;
        let inter = vc.intermediate_size;
        let elems_per_frame = 3 * vc.patch_size * vc.patch_size;
        let pos_rows = vc.pos_emb_height * vc.pos_emb_width;
        let extra_uploaded_bytes = std::cell::Cell::new(0usize);
        let mut ggml_formats: Vec<GgmlWeightFormat> = Vec::new();

        let req_tensor =
            |name: &str| -> Result<&blocks::gguf::GgufTensorInfo, MuseGlimmerVisionError> {
                mmproj.tensor(name).ok_or_else(|| {
                    MuseGlimmerVisionError::Weight(MuseGlimmerWeightError::MissingTensor(
                        name.to_string(),
                    ))
                })
            };

        let read_f32_flat =
            |name: &str, expected_elems: usize| -> Result<Vec<f32>, MuseGlimmerVisionError> {
                let t = req_tensor(name)?;
                let vals = decode_gguf_1d_f32_from_shard(
                    &shard,
                    name,
                    t.ggml_type,
                    t.data_offset,
                    t.byte_len,
                    expected_elems,
                )?;
                Ok(vals)
            };

        // 1. Merge `v.patch_embd.weight` (t=0) and `v.patch_embd.weight.1` (t=1) into whole-slab (T, C, H, W).
        let slab_t0 = read_f32_flat("v.patch_embd.weight", dim * elems_per_frame)?;
        let slab_t1 = read_f32_flat("v.patch_embd.weight.1", dim * elems_per_frame)?;
        let merged_patch =
            merge_muse_glimmer_conv3d_slabs_f32(&slab_t0, &slab_t1, dim, elems_per_frame)?;
        let patch_buf = device.buffer_from_bytes(&f32_slice_to_bytes(&merged_patch))?;
        extra_uploaded_bytes.set(extra_uploaded_bytes.get() + patch_buf.len());
        let patch_embedding = GpuLinearWeight::F32 {
            weight: patch_buf,
            out_features: dim,
            in_features: elems_per_frame * 2,
        };

        // 2. Position embedding table `[pos_rows, dim]` (`ne0 = dim`, `ne1 = pos_rows`).
        let position_embedding_table = read_f32_flat("v.position_embd.weight", pos_rows * dim)?;

        // 3. LayerNorm weights & biases (validate per-tensor mean > 0.10 and aggregate mean in [0.35, 15.0]).
        let mut ln_means: Vec<f64> = Vec::with_capacity(2 + vc.num_hidden_layers * 2);
        let mut upload_ln_weight = |name: &str,
                                    expected: usize|
         -> Result<Buffer, MuseGlimmerVisionError> {
            let vals = read_f32_flat(name, expected)?;
            for (idx, &v) in vals.iter().enumerate() {
                if !v.is_finite() {
                    return Err(MuseGlimmerVisionError::Weight(
                        MuseGlimmerWeightError::InvalidNormStatistics {
                            tensor: name.to_string(),
                            class: "VisionLayerNorm",
                            detail: format!("non-finite value {v} at index {idx}"),
                        },
                    ));
                }
            }
            let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / (vals.len().max(1) as f64);
            if mean <= 0.10 {
                return Err(MuseGlimmerVisionError::Weight(
                    MuseGlimmerWeightError::InvalidNormStatistics {
                        tensor: name.to_string(),
                        class: "VisionLayerNorm",
                        detail: format!("expected LayerNorm weight mean > 0.10, got {mean:.5}"),
                    },
                ));
            }
            ln_means.push(mean);
            let buf = device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?;
            extra_uploaded_bytes.set(extra_uploaded_bytes.get() + buf.len());
            Ok(buf)
        };
        let upload_1d_bias =
            |name: &str, expected: usize| -> Result<Buffer, MuseGlimmerVisionError> {
                let vals = read_f32_flat(name, expected)?;
                let buf = device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?;
                extra_uploaded_bytes.set(extra_uploaded_bytes.get() + buf.len());
                Ok(buf)
            };

        let mut bind_matrix = |name: &str,
                               out_f: usize,
                               in_f: usize|
         -> Result<GpuLinearWeight, MuseGlimmerVisionError> {
            let t = req_tensor(name)?;
            if t.dims.as_slice() != [in_f as u64, out_f as u64] {
                return Err(MuseGlimmerVisionError::Weight(
                    MuseGlimmerWeightError::ShapeMismatch {
                        tensor: name.to_string(),
                        expected: vec![in_f, out_f],
                        actual: t.dims.iter().map(|&d| d as usize).collect(),
                    },
                ));
            }
            let w = bind_gguf_linear_zero_copy(
                device,
                &shard,
                &shard_buf,
                0,
                name,
                t.ggml_type,
                t.data_offset,
                t.byte_len,
                out_f,
                in_f,
            )?;
            if let Some(fmt) = w.ggml_format() {
                if !ggml_formats.contains(&fmt) {
                    ggml_formats.push(fmt);
                }
            }
            if t.ggml_type == GgmlType::F16 {
                extra_uploaded_bytes.set(extra_uploaded_bytes.get() + w.gpu_bytes());
            }
            Ok(w)
        };

        let ln_pre_w = upload_ln_weight("v.pre_ln.weight", dim)?;
        let ln_pre_b = upload_1d_bias("v.pre_ln.bias", dim)?;
        let ln_post_w = upload_ln_weight("v.post_ln.weight", dim)?;
        let ln_post_b = upload_1d_bias("v.post_ln.bias", dim)?;

        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for i in 0..vc.num_hidden_layers {
            let p = format!("v.blk.{i}.");
            let norm1_w = upload_ln_weight(&format!("{p}ln1.weight"), dim)?;
            let norm1_b = upload_1d_bias(&format!("{p}ln1.bias"), dim)?;
            let q_proj = bind_matrix(&format!("{p}attn_q.weight"), dim, dim)?;
            let q_bias = upload_1d_bias(&format!("{p}attn_q.bias"), dim)?;
            let k_proj = bind_matrix(&format!("{p}attn_k.weight"), dim, dim)?;
            let k_bias = upload_1d_bias(&format!("{p}attn_k.bias"), dim)?;
            let v_proj = bind_matrix(&format!("{p}attn_v.weight"), dim, dim)?;
            let v_bias = upload_1d_bias(&format!("{p}attn_v.bias"), dim)?;
            let proj = bind_matrix(&format!("{p}attn_out.weight"), dim, dim)?;
            let proj_bias = upload_1d_bias(&format!("{p}attn_out.bias"), dim)?;
            let norm2_w = upload_ln_weight(&format!("{p}ln2.weight"), dim)?;
            let norm2_b = upload_1d_bias(&format!("{p}ln2.bias"), dim)?;
            let fc1 = bind_matrix(&format!("{p}ffn_up.weight"), inter, dim)?;
            let fc1_bias = upload_1d_bias(&format!("{p}ffn_up.bias"), inter)?;
            let fc2 = bind_matrix(&format!("{p}ffn_down.weight"), dim, inter)?;
            let fc2_bias = upload_1d_bias(&format!("{p}ffn_down.bias"), dim)?;

            layers.push(VisionBlockGpuWeights {
                norm1_w,
                norm1_b,
                q_proj,
                q_bias,
                k_proj,
                k_bias,
                v_proj,
                v_bias,
                proj,
                proj_bias,
                norm2_w,
                norm2_b,
                fc1,
                fc1_bias,
                fc2,
                fc2_bias,
            });
        }

        let avg_ln_mean = ln_means.iter().sum::<f64>() / (ln_means.len().max(1) as f64);
        if !(0.35..=15.0).contains(&avg_ln_mean) {
            return Err(MuseGlimmerVisionError::Weight(
                MuseGlimmerWeightError::InvalidNormStatistics {
                    tensor: "v.blk.*.ln{1,2}.weight".to_string(),
                    class: "VisionLayerNormAggregate",
                    detail: format!(
                        "expected multi-layer Vision LayerNorm mean in [0.35, 15.0], got {avg_ln_mean:.5}"
                    ),
                },
            ));
        }

        let adapter_fc1 = bind_matrix("mm.0.weight", proj_dim, merged_dim)?;
        let adapter_fc2 = bind_matrix("mm.1.weight", proj_dim, proj_dim)?;
        let vision_projection = bind_matrix("mm.2.weight", text_hidden_size, proj_dim)?;

        let gpu_bytes = shard.file_len().saturating_add(extra_uploaded_bytes.get());
        let tower = Self {
            config: vc.clone(),
            text_hidden_size,
            projector_hidden_size: proj_dim,
            projector_hidden_act: "gelu".to_string(),
            rope_is_interleaved: true,
            patch_embedding,
            position_embedding_table,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1,
            adapter_fc2,
            vision_projection,
            ggml_formats,
            _mmproj_shard: Some(shard),
            gpu_bytes,
        };
        Ok((tower, vc))
    }

    pub const fn rope_is_interleaved(&self) -> bool {
        self.rope_is_interleaved
    }

    pub fn ggml_formats(&self) -> &[GgmlWeightFormat] {
        &self.ggml_formats
    }

    pub const fn config(&self) -> &MuseGlimmerVisionConfig {
        &self.config
    }

    pub const fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    /// Encode packed image or video patch rows on Metal GPU, returning raw
    /// `vision_projection` embeddings (`[output_tokens, text_hidden_size]` FP32).
    ///
    /// Does NOT apply `perception_emb_norm` — `MuseGlimmerModel` applies the
    /// single weightless FP32 RMSNorm (`rmsnorm_unit_f32`, `eps = 1e-5`) once
    /// over both text and injected vision rows right before Layer 0.
    pub fn forward(
        &self,
        device: &Device,
        pixel_patches: &[f32],
        grids: &[VisionGrid],
        is_video: bool,
    ) -> Result<Vec<f32>, MuseGlimmerVisionError> {
        let vc = &self.config;
        let dim = vc.hidden_size;
        let inter = vc.intermediate_size;
        let heads = vc.num_attention_heads;
        let head_dim = vc.head_dim();
        let patch_in = vc.patch_input_dim();
        let total_patches: usize = grids.iter().map(|g| g.patch_rows()).sum();
        if total_patches == 0 || pixel_patches.len() != total_patches * patch_in {
            return Err(MuseGlimmerVisionError::InvalidShape {
                context: "MuseGlimmerVisionTower::forward",
                detail: format!(
                    "pixel_patches len {} != {} * {patch_in}",
                    pixel_patches.len(),
                    total_patches
                ),
            });
        }

        // 1. Patch embed + 32x32 ij bilinear position embedding.
        let pos_emb = interpolate_ij_position_embedding(
            &self.position_embedding_table,
            vc.pos_emb_height,
            dim,
            grids,
        )?;
        let (window_index, cu_window) = build_window_index(grids, vc.pos_emb_height);
        let cu_full = build_full_cu_seqlens(grids);
        let raster_pos = build_vision_rope_positions(grids);
        let windowed_pos: Vec<u8> = window_index
            .iter()
            .flat_map(|&idx| {
                let [x, y] = raster_pos[idx];
                [x.to_le_bytes(), y.to_le_bytes()].concat()
            })
            .collect();

        let patches_buf = device.buffer_from_bytes(&f32_slice_to_bytes(pixel_patches))?;
        let pos_emb_buf = device.buffer_from_bytes(&f32_slice_to_bytes(&pos_emb))?;
        let rope_pos_buf = device.buffer_from_bytes(&windowed_pos)?;

        let row_bytes = total_patches * dim * size_of::<f32>();
        let inter_bytes = total_patches * inter * size_of::<f32>();
        let max_k_vit = dim.max(inter).max(patch_in);
        let act_scratch = device.buffer(
            total_patches
                .div_ceil(64)
                .saturating_mul(64)
                .saturating_mul(max_k_vit)
                .saturating_mul(size_of::<f32>()),
        )?;
        let scratch = LinearScratch::new().with_activation(Some(&act_scratch));
        let ggml_w_tiled_vit = if !self.ggml_formats.is_empty()
            && !device.supports_ggml_linear_tensor()
            && total_patches >= GGML_TILED_DEQUANT_MIN_ROWS
        {
            let max_panel = (inter * inter * size_of::<u16>()).min(GGML_MAX_PANEL_BYTES);
            Some(device.buffer(max_panel)?)
        } else {
            None
        };
        let ggml_scratch_vit = GgmlLinearScratch {
            x_half: Some(&act_scratch),
            w_tiled: ggml_w_tiled_vit.as_ref(),
        };

        let x_buf = device.buffer(row_bytes)?;
        let ln_buf = device.buffer(row_bytes)?;
        {
            let enc = device.encode()?;
            encode_vision_linear(
                &enc,
                total_patches,
                dim,
                patch_in,
                &patches_buf,
                &self.patch_embedding,
                &x_buf,
                scratch,
                ggml_scratch_vit,
            )?;
            encode_add_f32(&enc, &x_buf, &pos_emb_buf, &x_buf, total_patches * dim)?;
            encode_vision_layer_norm(
                &enc,
                VisionNormShape::new(total_patches, dim)?,
                &x_buf,
                &self.ln_pre_w,
                &self.ln_pre_b,
                &ln_buf,
                vc.layer_norm_eps,
            )?;
            enc.finish()?;
        }

        // Permute into window_index order on host (tiny relative to 50 ViT layers).
        let ln_host = bytes_to_f32_vec(&ln_buf.read_range(0, row_bytes)?);
        let mut hidden_win = vec![0.0f32; total_patches * dim];
        for (dst_r, &src_r) in window_index.iter().enumerate() {
            hidden_win[dst_r * dim..(dst_r + 1) * dim]
                .copy_from_slice(&ln_host[src_r * dim..(src_r + 1) * dim]);
        }

        // 2. 50 ViT-G/14 layers in window_index order.
        let hidden_buf = device.buffer_from_bytes(&f32_slice_to_bytes(&hidden_win))?;
        let norm_buf = device.buffer(row_bytes)?;
        let q_buf = device.buffer(row_bytes)?;
        let k_buf = device.buffer(row_bytes)?;
        let v_buf = device.buffer(row_bytes)?;
        let attn_buf = device.buffer(row_bytes)?;
        let proj_buf = device.buffer(row_bytes)?;
        let mlp_buf = device.buffer(inter_bytes)?;

        let norm_shape = VisionNormShape::new(total_patches, dim)?;
        let bias_dim = VisionBiasShape::new(total_patches, dim)?;
        let bias_inter = VisionBiasShape::new(total_patches, inter)?;
        let rope_shape = VisionRopeShape::new(total_patches, heads, head_dim)?;
        let gelu_kernel = if vc.hidden_act == "gelu_pytorch_tanh" {
            VISION_GELU_TANH_KERNEL
        } else {
            VISION_GELU_EXACT_KERNEL
        };

        {
            let enc = device.encode()?;
            for (i, layer) in self.layers.iter().enumerate() {
                encode_vision_layer_norm(
                    &enc,
                    norm_shape,
                    &hidden_buf,
                    &layer.norm1_w,
                    &layer.norm1_b,
                    &norm_buf,
                    vc.layer_norm_eps,
                )?;
                encode_vision_linear(
                    &enc,
                    total_patches,
                    dim,
                    dim,
                    &norm_buf,
                    &layer.q_proj,
                    &q_buf,
                    scratch,
                    ggml_scratch_vit,
                )?;
                encode_vision_bias(&enc, bias_dim, &q_buf, &layer.q_bias, &q_buf)?;
                encode_vision_linear(
                    &enc,
                    total_patches,
                    dim,
                    dim,
                    &norm_buf,
                    &layer.k_proj,
                    &k_buf,
                    scratch,
                    ggml_scratch_vit,
                )?;
                encode_vision_bias(&enc, bias_dim, &k_buf, &layer.k_bias, &k_buf)?;
                encode_vision_linear(
                    &enc,
                    total_patches,
                    dim,
                    dim,
                    &norm_buf,
                    &layer.v_proj,
                    &v_buf,
                    scratch,
                    ggml_scratch_vit,
                )?;
                encode_vision_bias(&enc, bias_dim, &v_buf, &layer.v_bias, &v_buf)?;

                if self.rope_is_interleaved {
                    encode_vision_axial_rope_interleaved(
                        &enc,
                        rope_shape,
                        &q_buf,
                        &rope_pos_buf,
                        &q_buf,
                    )?;
                    encode_vision_axial_rope_interleaved(
                        &enc,
                        rope_shape,
                        &k_buf,
                        &rope_pos_buf,
                        &k_buf,
                    )?;
                } else {
                    encode_vision_axial_rope(&enc, rope_shape, &q_buf, &rope_pos_buf, &q_buf)?;
                    encode_vision_axial_rope(&enc, rope_shape, &k_buf, &rope_pos_buf, &k_buf)?;
                }

                let cu = match vc.layer_types[i] {
                    MuseGlimmerVisionLayerType::WindowAttention => &cu_window,
                    MuseGlimmerVisionLayerType::FullAttention => &cu_full,
                };
                let attn_shape =
                    VisionAttentionShape::new(total_patches, heads, head_dim, cu.len() - 1)?;
                encode_vision_segment_attention(
                    &enc, attn_shape, &q_buf, &k_buf, &v_buf, cu, &attn_buf,
                )?;

                encode_vision_linear(
                    &enc,
                    total_patches,
                    dim,
                    dim,
                    &attn_buf,
                    &layer.proj,
                    &proj_buf,
                    scratch,
                    ggml_scratch_vit,
                )?;
                encode_vision_bias(&enc, bias_dim, &proj_buf, &layer.proj_bias, &proj_buf)?;
                encode_add_f32(
                    &enc,
                    &hidden_buf,
                    &proj_buf,
                    &hidden_buf,
                    total_patches * dim,
                )?;

                encode_vision_layer_norm(
                    &enc,
                    norm_shape,
                    &hidden_buf,
                    &layer.norm2_w,
                    &layer.norm2_b,
                    &norm_buf,
                    vc.layer_norm_eps,
                )?;
                encode_vision_linear(
                    &enc,
                    total_patches,
                    inter,
                    dim,
                    &norm_buf,
                    &layer.fc1,
                    &mlp_buf,
                    scratch,
                    ggml_scratch_vit,
                )?;
                encode_vision_bias(&enc, bias_inter, &mlp_buf, &layer.fc1_bias, &mlp_buf)?;
                encode_vision_gelu(&enc, gelu_kernel, total_patches * inter, &mlp_buf, &mlp_buf)?;
                encode_vision_linear(
                    &enc,
                    total_patches,
                    dim,
                    inter,
                    &mlp_buf,
                    &layer.fc2,
                    &proj_buf,
                    scratch,
                    ggml_scratch_vit,
                )?;
                encode_vision_bias(&enc, bias_dim, &proj_buf, &layer.fc2_bias, &proj_buf)?;
                encode_add_f32(
                    &enc,
                    &hidden_buf,
                    &proj_buf,
                    &hidden_buf,
                    total_patches * dim,
                )?;
            }
            enc.finish()?;
        }

        // 3. Un-permute via inverse window_index -> ln_post.
        let win_out = bytes_to_f32_vec(&hidden_buf.read_range(0, row_bytes)?);
        let mut raster_out = vec![0.0f32; total_patches * dim];
        for (win_r, &orig_r) in window_index.iter().enumerate() {
            raster_out[orig_r * dim..(orig_r + 1) * dim]
                .copy_from_slice(&win_out[win_r * dim..(win_r + 1) * dim]);
        }
        let raster_buf = device.buffer_from_bytes(&f32_slice_to_bytes(&raster_out))?;
        let post_buf = device.buffer(row_bytes)?;
        {
            let enc = device.encode()?;
            encode_vision_layer_norm(
                &enc,
                norm_shape,
                &raster_buf,
                &self.ln_post_w,
                &self.ln_post_b,
                &post_buf,
                vc.layer_norm_eps,
            )?;
            enc.finish()?;
        }
        let post_host = bytes_to_f32_vec(&post_buf.read_range(0, row_bytes)?);

        // 4. Video compression_ratio spatial average pooling AFTER ln_post and BEFORE pixel_shuffle!
        let compression_side = if is_video {
            vc.video_compression_side()
        } else {
            1
        };
        let (pooled_host, pooled_grids) =
            spatial_avg_pool_grid(&post_host, grids, dim, compression_side)?;

        // 5. Channel-major pixel_shuffle -> vision_adapter (double GELU) -> vision_projection (raw!).
        let shuffled =
            pixel_shuffle_channel_major(&pooled_host, &pooled_grids, dim, vc.merge_size)?;
        let merged_dim = vc.merged_hidden_size();
        let merged_tokens = shuffled.len() / merged_dim;
        if merged_tokens == 0 {
            return Ok(Vec::new());
        }

        let proj_dim = self.projector_hidden_size;
        let text_h = self.text_hidden_size;
        let adapter_act_kernel = if self.projector_hidden_act == "gelu_pytorch_tanh" {
            VISION_GELU_TANH_KERNEL
        } else {
            VISION_GELU_EXACT_KERNEL
        };

        let shuffled_buf = device.buffer_from_bytes(&f32_slice_to_bytes(&shuffled))?;
        let ad1_buf = device.buffer(merged_tokens * proj_dim * size_of::<f32>())?;
        let ad2_buf = device.buffer(merged_tokens * proj_dim * size_of::<f32>())?;
        let out_buf = device.buffer(merged_tokens * text_h * size_of::<f32>())?;
        let ad_scratch_buf = device.buffer(
            merged_tokens
                .div_ceil(64)
                .saturating_mul(64)
                .saturating_mul(merged_dim.max(proj_dim).max(text_h))
                .saturating_mul(size_of::<f32>()),
        )?;
        let ad_scratch = LinearScratch::new().with_activation(Some(&ad_scratch_buf));
        let ggml_w_tiled_ad = if !self.ggml_formats.is_empty()
            && !device.supports_ggml_linear_tensor()
            && merged_tokens >= GGML_TILED_DEQUANT_MIN_ROWS
        {
            let max_panel =
                (merged_dim.max(text_h) * proj_dim * size_of::<u16>()).min(GGML_MAX_PANEL_BYTES);
            Some(device.buffer(max_panel)?)
        } else {
            None
        };
        let ggml_scratch_ad = GgmlLinearScratch {
            x_half: Some(&ad_scratch_buf),
            w_tiled: ggml_w_tiled_ad.as_ref(),
        };

        {
            let enc = device.encode()?;
            encode_vision_linear(
                &enc,
                merged_tokens,
                proj_dim,
                merged_dim,
                &shuffled_buf,
                &self.adapter_fc1,
                &ad1_buf,
                ad_scratch,
                ggml_scratch_ad,
            )?;
            encode_vision_gelu(
                &enc,
                adapter_act_kernel,
                merged_tokens * proj_dim,
                &ad1_buf,
                &ad1_buf,
            )?;
            encode_vision_linear(
                &enc,
                merged_tokens,
                proj_dim,
                proj_dim,
                &ad1_buf,
                &self.adapter_fc2,
                &ad2_buf,
                ad_scratch,
                ggml_scratch_ad,
            )?;
            encode_vision_gelu(
                &enc,
                adapter_act_kernel,
                merged_tokens * proj_dim,
                &ad2_buf,
                &ad2_buf,
            )?;
            encode_vision_linear(
                &enc,
                merged_tokens,
                text_h,
                proj_dim,
                &ad2_buf,
                &self.vision_projection,
                &out_buf,
                ad_scratch,
                ggml_scratch_ad,
            )?;
            enc.finish()?;
        }

        let out_bytes = out_buf.read_range(0, merged_tokens * text_h * size_of::<f32>())?;
        Ok(bytes_to_f32_vec(&out_bytes))
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_vision_linear(
    enc: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_f32: &Buffer,
    weight: &GpuLinearWeight,
    out_f32: &Buffer,
    linear_scratch: LinearScratch<'_>,
    ggml_scratch: GgmlLinearScratch<'_>,
) -> Result<(), GpuError> {
    if let Some(ggml_w) = weight.as_ggml_weight() {
        let shape = GgmlLinearShape::new(ggml_w.format, rows, out_features, in_features)?;
        encode_ggml_linear(enc, shape, x_f32, ggml_w, out_f32, ggml_scratch)?;
        Ok(())
    } else {
        encode_linear(
            enc,
            LinearParams::f32_out(rows, out_features, in_features),
            x_f32,
            weight.as_linear_weight(),
            out_f32,
            linear_scratch,
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Independent FP64 CPU Reference for Vision Parity Verification
// ---------------------------------------------------------------------------

/// CPU FP32 weight bundle for exact FP64 vision reference verification.
pub struct VisionBlockCpuWeights {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub q_w: Vec<f32>,
    pub q_b: Vec<f32>,
    pub k_w: Vec<f32>,
    pub k_b: Vec<f32>,
    pub v_w: Vec<f32>,
    pub v_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

pub struct VisionCpuWeights {
    pub config: MuseGlimmerVisionConfig,
    pub text_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub projector_hidden_act: String,
    pub rope_is_interleaved: bool,
    pub patch_embedding_w: Vec<f32>,
    pub position_embedding_table: Vec<f32>,
    pub ln_pre_w: Vec<f32>,
    pub ln_pre_b: Vec<f32>,
    pub layers: Vec<VisionBlockCpuWeights>,
    pub ln_post_w: Vec<f32>,
    pub ln_post_b: Vec<f32>,
    pub adapter_fc1_w: Vec<f32>,
    pub adapter_fc2_w: Vec<f32>,
    pub vision_projection_w: Vec<f32>,
}

impl VisionCpuWeights {
    /// Load CPU reference weights from an indexed checkpoint directory.
    pub fn from_weights(
        cfg: &MuseGlimmerConfig,
        weights: &MuseGlimmerWeights,
    ) -> Result<Self, MuseGlimmerVisionError> {
        let vc = cfg
            .vision_config
            .as_ref()
            .ok_or_else(|| MuseGlimmerVisionError::InvalidShape {
                context: "VisionCpuWeights::from_weights",
                detail: "missing vision_config".into(),
            })?
            .clone();
        let root = weights.prefixes.vision_root.as_deref().ok_or_else(|| {
            MuseGlimmerVisionError::Weight(MuseGlimmerWeightError::MissingTensor(
                "vision_tower.*".into(),
            ))
        })?;
        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for i in 0..vc.num_hidden_layers {
            let p = format!("{root}vision_tower.layers.{i}.");
            layers.push(VisionBlockCpuWeights {
                norm1_w: weights.read_tensor_f32(&format!("{p}norm1.weight"))?,
                norm1_b: weights.read_tensor_f32(&format!("{p}norm1.bias"))?,
                q_w: weights.read_tensor_f32(&format!("{p}attn.q_proj.weight"))?,
                q_b: weights.read_tensor_f32(&format!("{p}attn.q_proj.bias"))?,
                k_w: weights.read_tensor_f32(&format!("{p}attn.k_proj.weight"))?,
                k_b: weights.read_tensor_f32(&format!("{p}attn.k_proj.bias"))?,
                v_w: weights.read_tensor_f32(&format!("{p}attn.v_proj.weight"))?,
                v_b: weights.read_tensor_f32(&format!("{p}attn.v_proj.bias"))?,
                proj_w: weights.read_tensor_f32(&format!("{p}attn.proj.weight"))?,
                proj_b: weights.read_tensor_f32(&format!("{p}attn.proj.bias"))?,
                norm2_w: weights.read_tensor_f32(&format!("{p}norm2.weight"))?,
                norm2_b: weights.read_tensor_f32(&format!("{p}norm2.bias"))?,
                fc1_w: weights.read_tensor_f32(&format!("{p}mlp.fc1.weight"))?,
                fc1_b: weights.read_tensor_f32(&format!("{p}mlp.fc1.bias"))?,
                fc2_w: weights.read_tensor_f32(&format!("{p}mlp.fc2.weight"))?,
                fc2_b: weights.read_tensor_f32(&format!("{p}mlp.fc2.bias"))?,
            });
        }
        Ok(Self {
            config: vc,
            text_hidden_size: cfg.text_config.hidden_size,
            projector_hidden_size: cfg.projector_hidden_size,
            projector_hidden_act: cfg.projector_hidden_act.clone(),
            rope_is_interleaved: false,
            patch_embedding_w: weights.read_tensor_f32(&format!(
                "{root}vision_tower.patch_embedder.patch_embedding.weight"
            ))?,
            position_embedding_table: weights.read_tensor_f32(&format!(
                "{root}vision_tower.patch_embedder.position_embedding_table.weight"
            ))?,
            ln_pre_w: weights.read_tensor_f32(&format!("{root}vision_tower.ln_pre.weight"))?,
            ln_pre_b: weights.read_tensor_f32(&format!("{root}vision_tower.ln_pre.bias"))?,
            layers,
            ln_post_w: weights.read_tensor_f32(&format!("{root}vision_tower.ln_post.weight"))?,
            ln_post_b: weights.read_tensor_f32(&format!("{root}vision_tower.ln_post.bias"))?,
            adapter_fc1_w: weights.read_tensor_f32(&format!("{root}vision_adapter.fc1.weight"))?,
            adapter_fc2_w: weights.read_tensor_f32(&format!("{root}vision_adapter.fc2.weight"))?,
            vision_projection_w: weights
                .read_tensor_f32(&format!("{root}vision_projection.weight"))?,
        })
    }

    /// Load independent pure-CPU FP32 reference weights directly from a `muse-glimmer-1.5`
    /// `mmproj` GGUF file (`BF16` or `Q8_0`) without touching Metal.
    pub fn from_mmproj(
        mmproj_path: &Path,
        text_hidden_size: usize,
    ) -> Result<Self, MuseGlimmerVisionError> {
        let mmproj = GgufFile::open(mmproj_path)?;
        let (vc, merged_dim, proj_dim) =
            MuseGlimmerVisionConfig::from_mmproj_gguf(&mmproj, text_hidden_size)?;
        let shard = MappedShard::open(mmproj_path).map_err(MuseGlimmerWeightError::from)?;
        let dim = vc.hidden_size;
        let inter = vc.intermediate_size;
        let elems_per_frame = 3 * vc.patch_size * vc.patch_size;
        let pos_rows = vc.pos_emb_height * vc.pos_emb_width;

        let read_1d = |name: &str, expected: usize| -> Result<Vec<f32>, MuseGlimmerVisionError> {
            let t = mmproj.tensor(name).ok_or_else(|| {
                MuseGlimmerVisionError::Weight(MuseGlimmerWeightError::MissingTensor(
                    name.to_string(),
                ))
            })?;
            Ok(decode_gguf_1d_f32_from_shard(
                &shard,
                name,
                t.ggml_type,
                t.data_offset,
                t.byte_len,
                expected,
            )?)
        };
        let read_2d =
            |name: &str, out_f: usize, in_f: usize| -> Result<Vec<f32>, MuseGlimmerVisionError> {
                let t = mmproj.tensor(name).ok_or_else(|| {
                    MuseGlimmerVisionError::Weight(MuseGlimmerWeightError::MissingTensor(
                        name.to_string(),
                    ))
                })?;
                let byte_len = usize::try_from(t.byte_len).map_err(|_| {
                    MuseGlimmerVisionError::Weight(MuseGlimmerWeightError::UnsupportedQuantization(
                        format!("tensor '{name}' byte_len overflow"),
                    ))
                })?;
                let raw = shard
                    .slice(t.data_offset, byte_len)
                    .map_err(MuseGlimmerWeightError::from)?;
                Ok(dequantize_ggml_matrix_to_f32(
                    t.ggml_type,
                    raw,
                    out_f,
                    in_f,
                )?)
            };

        let slab_t0 = read_1d("v.patch_embd.weight", dim * elems_per_frame)?;
        let slab_t1 = read_1d("v.patch_embd.weight.1", dim * elems_per_frame)?;
        let patch_embedding_w =
            merge_muse_glimmer_conv3d_slabs_f32(&slab_t0, &slab_t1, dim, elems_per_frame)?;
        let position_embedding_table = read_1d("v.position_embd.weight", pos_rows * dim)?;

        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for i in 0..vc.num_hidden_layers {
            let p = format!("v.blk.{i}.");
            layers.push(VisionBlockCpuWeights {
                norm1_w: read_1d(&format!("{p}ln1.weight"), dim)?,
                norm1_b: read_1d(&format!("{p}ln1.bias"), dim)?,
                q_w: read_2d(&format!("{p}attn_q.weight"), dim, dim)?,
                q_b: read_1d(&format!("{p}attn_q.bias"), dim)?,
                k_w: read_2d(&format!("{p}attn_k.weight"), dim, dim)?,
                k_b: read_1d(&format!("{p}attn_k.bias"), dim)?,
                v_w: read_2d(&format!("{p}attn_v.weight"), dim, dim)?,
                v_b: read_1d(&format!("{p}attn_v.bias"), dim)?,
                proj_w: read_2d(&format!("{p}attn_out.weight"), dim, dim)?,
                proj_b: read_1d(&format!("{p}attn_out.bias"), dim)?,
                norm2_w: read_1d(&format!("{p}ln2.weight"), dim)?,
                norm2_b: read_1d(&format!("{p}ln2.bias"), dim)?,
                fc1_w: read_2d(&format!("{p}ffn_up.weight"), inter, dim)?,
                fc1_b: read_1d(&format!("{p}ffn_up.bias"), inter)?,
                fc2_w: read_2d(&format!("{p}ffn_down.weight"), dim, inter)?,
                fc2_b: read_1d(&format!("{p}ffn_down.bias"), dim)?,
            });
        }

        Ok(Self {
            config: vc,
            text_hidden_size,
            projector_hidden_size: proj_dim,
            projector_hidden_act: "gelu".to_string(),
            rope_is_interleaved: true,
            patch_embedding_w,
            position_embedding_table,
            ln_pre_w: read_1d("v.pre_ln.weight", dim)?,
            ln_pre_b: read_1d("v.pre_ln.bias", dim)?,
            layers,
            ln_post_w: read_1d("v.post_ln.weight", dim)?,
            ln_post_b: read_1d("v.post_ln.bias", dim)?,
            adapter_fc1_w: read_2d("mm.0.weight", proj_dim, merged_dim)?,
            adapter_fc2_w: read_2d("mm.1.weight", proj_dim, proj_dim)?,
            vision_projection_w: read_2d("mm.2.weight", text_hidden_size, proj_dim)?,
        })
    }
}

/// Exact FP64 CPU reference matching [`MuseGlimmerVisionTower::forward`].
pub fn vision_forward_cpu(
    w: &VisionCpuWeights,
    pixel_patches: &[f32],
    grids: &[VisionGrid],
    is_video: bool,
) -> Result<Vec<f32>, MuseGlimmerVisionError> {
    let vc = &w.config;
    let dim = vc.hidden_size;
    let inter = vc.intermediate_size;
    let heads = vc.num_attention_heads;
    let head_dim = vc.head_dim();
    let patch_in = vc.patch_input_dim();
    let total_patches: usize = grids.iter().map(|g| g.patch_rows()).sum();

    let mut x = linear_nt_f64(
        pixel_patches,
        &w.patch_embedding_w,
        None,
        total_patches,
        dim,
        patch_in,
    );
    let pos_emb = interpolate_ij_position_embedding(
        &w.position_embedding_table,
        vc.pos_emb_height,
        dim,
        grids,
    )?;
    for (dst, &pe) in x.iter_mut().zip(pos_emb.iter()) {
        *dst += pe;
    }
    x = layer_norm_f64(
        &x,
        &w.ln_pre_w,
        &w.ln_pre_b,
        total_patches,
        dim,
        f64::from(vc.layer_norm_eps),
    );

    let (window_index, cu_window) = build_window_index(grids, vc.pos_emb_height);
    let cu_full = build_full_cu_seqlens(grids);
    let raster_pos = build_vision_rope_positions(grids);

    let mut h_win = vec![0.0f32; total_patches * dim];
    let mut win_pos = Vec::with_capacity(total_patches);
    for (dst_r, &src_r) in window_index.iter().enumerate() {
        h_win[dst_r * dim..(dst_r + 1) * dim].copy_from_slice(&x[src_r * dim..(src_r + 1) * dim]);
        win_pos.push(raster_pos[src_r]);
    }

    let use_tanh = vc.hidden_act == "gelu_pytorch_tanh";
    for (i, layer) in w.layers.iter().enumerate() {
        let n1 = layer_norm_f64(
            &h_win,
            &layer.norm1_w,
            &layer.norm1_b,
            total_patches,
            dim,
            f64::from(vc.layer_norm_eps),
        );
        let mut q = linear_nt_f64(&n1, &layer.q_w, Some(&layer.q_b), total_patches, dim, dim);
        let mut k = linear_nt_f64(&n1, &layer.k_w, Some(&layer.k_b), total_patches, dim, dim);
        let v = linear_nt_f64(&n1, &layer.v_w, Some(&layer.v_b), total_patches, dim, dim);

        if w.rope_is_interleaved {
            apply_vision_axial_rope_interleaved_f64(
                &mut q,
                &win_pos,
                total_patches,
                heads,
                head_dim,
                f64::from(vc.rope_theta),
            );
            apply_vision_axial_rope_interleaved_f64(
                &mut k,
                &win_pos,
                total_patches,
                heads,
                head_dim,
                f64::from(vc.rope_theta),
            );
        } else {
            apply_vision_axial_rope_f64(
                &mut q,
                &win_pos,
                total_patches,
                heads,
                head_dim,
                f64::from(vc.rope_theta),
            );
            apply_vision_axial_rope_f64(
                &mut k,
                &win_pos,
                total_patches,
                heads,
                head_dim,
                f64::from(vc.rope_theta),
            );
        }

        let cu = match vc.layer_types[i] {
            MuseGlimmerVisionLayerType::WindowAttention => &cu_window,
            MuseGlimmerVisionLayerType::FullAttention => &cu_full,
        };
        let attn = vision_segment_attention_f64(&q, &k, &v, cu, total_patches, heads, head_dim);
        let proj = linear_nt_f64(
            &attn,
            &layer.proj_w,
            Some(&layer.proj_b),
            total_patches,
            dim,
            dim,
        );
        for (dst, &p) in h_win.iter_mut().zip(proj.iter()) {
            *dst += p;
        }

        let n2 = layer_norm_f64(
            &h_win,
            &layer.norm2_w,
            &layer.norm2_b,
            total_patches,
            dim,
            f64::from(vc.layer_norm_eps),
        );
        let mut mlp = linear_nt_f64(
            &n2,
            &layer.fc1_w,
            Some(&layer.fc1_b),
            total_patches,
            inter,
            dim,
        );
        for v in &mut mlp {
            *v = if use_tanh {
                gelu_tanh(f64::from(*v)) as f32
            } else {
                gelu_exact(f64::from(*v)) as f32
            };
        }
        let mlp_out = linear_nt_f64(
            &mlp,
            &layer.fc2_w,
            Some(&layer.fc2_b),
            total_patches,
            dim,
            inter,
        );
        for (dst, &m) in h_win.iter_mut().zip(mlp_out.iter()) {
            *dst += m;
        }
    }

    let mut raster = vec![0.0f32; total_patches * dim];
    for (win_r, &orig_r) in window_index.iter().enumerate() {
        raster[orig_r * dim..(orig_r + 1) * dim]
            .copy_from_slice(&h_win[win_r * dim..(win_r + 1) * dim]);
    }
    let post = layer_norm_f64(
        &raster,
        &w.ln_post_w,
        &w.ln_post_b,
        total_patches,
        dim,
        f64::from(vc.layer_norm_eps),
    );

    let compression_side = if is_video {
        vc.video_compression_side()
    } else {
        1
    };
    let (pooled, pooled_grids) = spatial_avg_pool_grid(&post, grids, dim, compression_side)?;
    let shuffled = pixel_shuffle_channel_major(&pooled, &pooled_grids, dim, vc.merge_size)?;
    let merged_dim = vc.merged_hidden_size();
    let merged_tokens = shuffled.len() / merged_dim;

    let ad_tanh = w.projector_hidden_act == "gelu_pytorch_tanh";
    let mut ad1 = linear_nt_f64(
        &shuffled,
        &w.adapter_fc1_w,
        None,
        merged_tokens,
        w.projector_hidden_size,
        merged_dim,
    );
    for v in &mut ad1 {
        *v = if ad_tanh {
            gelu_tanh(f64::from(*v)) as f32
        } else {
            gelu_exact(f64::from(*v)) as f32
        };
    }
    let mut ad2 = linear_nt_f64(
        &ad1,
        &w.adapter_fc2_w,
        None,
        merged_tokens,
        w.projector_hidden_size,
        w.projector_hidden_size,
    );
    for v in &mut ad2 {
        *v = if ad_tanh {
            gelu_tanh(f64::from(*v)) as f32
        } else {
            gelu_exact(f64::from(*v)) as f32
        };
    }
    Ok(linear_nt_f64(
        &ad2,
        &w.vision_projection_w,
        None,
        merged_tokens,
        w.text_hidden_size,
        w.projector_hidden_size,
    ))
}

fn linear_nt_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    out_f: usize,
    in_f: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let mut acc = bias.map_or(0.0f64, |b| f64::from(b[o]));
            for c in 0..in_f {
                acc += f64::from(xr[c]) * f64::from(wr[c]);
            }
            out[r * out_f + o] = acc as f32;
        }
    }
    out
}

fn layer_norm_f64(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    dim: usize,
    eps: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
        let var = xr
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / dim as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            out[r * dim + c] = ((f64::from(xr[c]) - mean) * inv * f64::from(weight[c])
                + f64::from(bias[c])) as f32;
        }
    }
    out
}

fn apply_vision_axial_rope_f64(
    x: &mut [f32],
    positions: &[[u32; 2]],
    rows: usize,
    heads: usize,
    head_dim: usize,
    theta: f64,
) {
    let half = head_dim / 2;
    let per_axis = half / 2;
    for (r, &[px, py]) in positions.iter().enumerate().take(rows) {
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for low in 0..half {
                let high = low + half;
                let p = low % per_axis;
                let coord = if low < per_axis {
                    f64::from(px)
                } else {
                    f64::from(py)
                };
                let freq = theta.powf(-2.0 * (p as f64) / (half as f64));
                let angle = coord * freq;
                let c = angle.cos();
                let s = angle.sin();
                let x0 = f64::from(x[base + low]);
                let x1 = f64::from(x[base + high]);
                x[base + low] = (x0 * c - x1 * s) as f32;
                x[base + high] = (x1 * c + x0 * s) as f32;
            }
        }
    }
}

fn apply_vision_axial_rope_interleaved_f64(
    x: &mut [f32],
    positions: &[[u32; 2]],
    rows: usize,
    heads: usize,
    head_dim: usize,
    theta: f64,
) {
    let half = head_dim / 2;
    let per_axis = half / 2;
    for (r, &[px, py]) in positions.iter().enumerate().take(rows) {
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for pair_idx in 0..half {
                let p = pair_idx % per_axis;
                let coord = if pair_idx < per_axis {
                    f64::from(px)
                } else {
                    f64::from(py)
                };
                let freq = theta.powf(-2.0 * (p as f64) / (half as f64));
                let angle = coord * freq;
                let c = angle.cos();
                let s = angle.sin();
                let d0 = base + pair_idx * 2;
                let x0 = f64::from(x[d0]);
                let x1 = f64::from(x[d0 + 1]);
                x[d0] = (x0 * c - x1 * s) as f32;
                x[d0 + 1] = (x1 * c + x0 * s) as f32;
            }
        }
    }
}

fn vision_segment_attention_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu: &[u32],
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; rows * heads * head_dim];
    for seg in cu.windows(2) {
        let start = seg[0] as usize;
        let end = seg[1] as usize;
        let seg_len = end - start;
        for h in 0..heads {
            for qi in start..end {
                let q_base = (qi * heads + h) * head_dim;
                let mut scores = vec![0.0f64; seg_len];
                let mut max_s = f64::NEG_INFINITY;
                for (ki_off, ki) in (start..end).enumerate() {
                    let k_base = (ki * heads + h) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_base + d]) * f64::from(k[k_base + d]);
                    }
                    let s = dot * scale;
                    scores[ki_off] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let o_base = (qi * heads + h) * head_dim;
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (ki_off, ki) in (start..end).enumerate() {
                        let v_base = (ki * heads + h) * head_dim;
                        acc += (scores[ki_off] / denom) * f64::from(v[v_base + d]);
                    }
                    out[o_base + d] = acc as f32;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ij_bilinear_pos_interp_matches_exact_grid_sample_and_swaps_hw() {
        // 4x4 table where entry (r, c) encodes [r as f32, c as f32].
        let side = 4usize;
        let dim = 2usize;
        let mut table = vec![0.0f32; side * side * dim];
        for r in 0..side {
            for c in 0..side {
                table[(r * side + c) * dim] = r as f32;
                table[(r * side + c) * dim + 1] = c as f32;
            }
        }
        // Identity 4x4 grid should recover exact [r, c] coordinates!
        let g4 = VisionGrid { t: 1, h: 4, w: 4 };
        let id = interpolate_ij_position_embedding(&table, side, dim, &[g4]).expect("interp");
        for r in 0..4 {
            for c in 0..4 {
                let off = (r * 4 + c) * dim;
                assert!((id[off] - r as f32).abs() < 1e-6);
                assert!((id[off + 1] - c as f32).abs() < 1e-6);
            }
        }
        // Non-square 2x4 grid: axis0 uses w=4 (steps of 1.0 -> 0,1,2,3), axis1 uses h=2 (0.5, 2.5).
        let g24 = VisionGrid { t: 1, h: 2, w: 4 };
        let rect = interpolate_ij_position_embedding(&table, side, dim, &[g24]).expect("rect");
        // within=0 => r=0, c=0 => src_r = 0.0, src_c = (0.5)*4/2 - 0.5 = 0.5
        assert!((rect[0] - 0.0).abs() < 1e-6);
        assert!((rect[1] - 0.5).abs() < 1e-6);
        // within=1 => r=0, c=1 => src_r = 0.0, src_c = (1.5)*4/2 - 0.5 = 2.5
        assert!((rect[2] - 0.0).abs() < 1e-6);
        assert!((rect[3] - 2.5).abs() < 1e-6);
        // within=2 => r=1, c=0 => src_r = 1.0, src_c = 0.5
        assert!((rect[4] - 1.0).abs() < 1e-6);
        assert!((rect[5] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn odd_frame_video_pads_last_frame_and_video_compression_pools_before_pixel_shuffle() {
        // 3 frames (odd) -> padded to 4 -> grid_t = 2.
        // 56x56 pixels, patch_size = 14 -> 4x4 patches.
        let h = 56usize;
        let w = 56usize;
        let f0 = vec![1.0f32; 3 * h * w];
        let f1 = vec![2.0f32; 3 * h * w];
        let f2 = vec![3.0f32; 3 * h * w];
        let (patches, grid) = patchify_video(&[&f0, &f1, &f2], h, w, 14, 2, 2, 2).expect("patch");
        assert_eq!(grid, VisionGrid { t: 2, h: 4, w: 4 });
        let patch_dim = 2 * 3 * 14 * 14;
        assert_eq!(patches.len(), 2 * 4 * 4 * patch_dim);
        // Second temporal group repeats f2 in both dt=0 and dt=1.
        let g1_start = 16 * patch_dim;
        assert!((patches[g1_start] - 3.0).abs() < 1e-6);
        assert!((patches[g1_start + 3 * 14 * 14] - 3.0).abs() < 1e-6);

        // Video compression_ratio = 4 (side = 2) pools 4x4 -> 2x2 BEFORE pixel_shuffle (merge=2 -> 1x1 = 1 token/group).
        let dim = 4usize;
        let mut hidden = vec![0.0f32; grid.patch_rows() * dim];
        for r in 0..grid.patch_rows() {
            for d in 0..dim {
                hidden[r * dim + d] = (r as f32) * 0.1 + (d as f32);
            }
        }
        let (pooled, pgrids) = spatial_avg_pool_grid(&hidden, &[grid], dim, 2).expect("pool");
        assert_eq!(pgrids, vec![VisionGrid { t: 2, h: 2, w: 2 }]);
        assert_eq!(pooled.len(), 2 * 2 * 2 * dim);
        let shuffled = pixel_shuffle_channel_major(&pooled, &pgrids, dim, 2).expect("shuffle");
        // Output: 2 temporal groups * 1 compressed token/group * (dim * 4).
        assert_eq!(shuffled.len(), 2 * (dim * 4));
        assert_eq!(grid.output_tokens(2, 2), 2);
    }

    #[test]
    fn pixel_shuffle_is_channel_major_dim_by_m2() {
        // 1x2x2 grid with dim=2: patch s has values [10*s + 1, 10*s + 2].
        let g = VisionGrid { t: 1, h: 2, w: 2 };
        let hidden = vec![1.0, 2.0, 11.0, 12.0, 21.0, 22.0, 31.0, 32.0];
        let out = pixel_shuffle_channel_major(&hidden, &[g], 2, 2).expect("shuffle");
        // Channel 0 across 4 spatial positions, then Channel 1 across 4 spatial positions.
        assert_eq!(out, vec![1.0, 11.0, 21.0, 31.0, 2.0, 12.0, 22.0, 32.0]);
    }
}
