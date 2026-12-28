#![forbid(unsafe_code)]

//! 27-layer ViT vision encoder (`qwen4_moe_vision`) for `qwen4_moe`.
//!
//! Shares the Qwen3-VL / Qwen3.5 ViT architecture (`patch_embed`, 48x48
//! bilinear `pos_embed` interpolation, 27 blocks with `LayerNorm`, fused `qkv`,
//! 2D axial RoPE `theta = 10000`, segmented full bidirectional attention, and
//! `gelu_pytorch_tanh` MLP, plus a 2x2 spatial `merger` with `gelu_exact`)
//! while remaining fully parameterized by [`crate::config::Qwen4VisionConfig`]
//! (`out_hidden_size = 2048` for Qwen4-35B-A3B).

use std::fmt;
use std::mem::size_of;
use std::path::Path;

use blocks::gguf::{
    inspect_mmproj_gguf, GgmlType, GgufError, GgufFile, GgufMetadataArray, GgufTensorInfo,
};
use metal::nn::loop_ops::{encode_add_f32, ADD_VEC4_F32_KERNEL};
use metal::nn::{
    encode_bf16_matmul_tensor_epilogue, encode_f32_to_bf16, encode_vision_axial_rope,
    encode_vision_bias, encode_vision_gelu, encode_vision_layer_norm,
    encode_vision_layer_norm_bf16, encode_vision_qkv_rope_bf16, encode_vision_segment_attention,
    encode_vision_segment_attention_tensor_fast, required_linear_kernels, Buffer, Device, GpuError,
    HardwareTier, VisionAttentionShape, VisionBiasShape, VisionError as MetalVisionError,
    VisionNormShape, VisionRopeShape, WeightFormat, BF16_TENSOR_BIAS_BF16_KERNEL,
    BF16_TENSOR_BIAS_F32_KERNEL, BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
    BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL, BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
    F32_TO_BF16_KERNEL, VISION_AXIAL_ROPE_KERNEL, VISION_BIAS_KERNEL, VISION_GELU_EXACT_KERNEL,
    VISION_GELU_TANH_KERNEL, VISION_LAYER_NORM_BF16_KERNEL, VISION_LAYER_NORM_KERNEL,
    VISION_QKV_ROPE_BF16_KERNEL, VISION_ROPE_THETA, VISION_SEG_ATTENTION_KERNEL,
    VISION_SEG_ATTENTION_TENSOR_FAST_D64_KERNEL, VISION_SEG_ATTENTION_TENSOR_FAST_D72_KERNEL,
    VISION_SEG_ATTENTION_TENSOR_KERNELS,
};

use crate::config::{Qwen4ConfigError, Qwen4VisionConfig, QWEN3VL_MERGER_PROJECTOR_TYPE};
use crate::hc::{buffer_from_f32, encode_gpu_linear, matmul_nt_cpu, read_buffer_f32};
use crate::mmap::MappedShard;
use crate::weights::{
    bf16_to_f32, f16_to_f32, f32_to_bf16_rne, Dtype, GpuLinearWeight, Qwen4WeightError,
    Qwen4Weights,
};

/// Scalar FP32 vector add kernel name used by `metal::nn::loop_ops::encode_add_f32`.
const ADD_F32_KERNEL: &str = "add_f32";

/// Default LayerNorm epsilon for the Qwen4 vision encoder.
pub const VISION_NORM_EPS: f32 = 1e-6;

fn deepstack_feature_rejection(file: &GgufFile) -> Option<&'static str> {
    if let Some(val) = file.metadata("clip.vision.is_deepstack_layers") {
        if let Some(GgufMetadataArray::Bool(flags)) = val.as_array() {
            if flags.iter().any(|&enabled| enabled) {
                return Some("Qwen4 does not support deepstack visual features");
            }
        }
    }
    if file
        .tensors
        .iter()
        .any(|t| t.name.starts_with("v.deepstack."))
    {
        return Some("unexpected v.deepstack.* tensor in Qwen4 mmproj GGUF");
    }
    None
}

/// Return `true` when `file` declares or contains unsupported deepstack vision
/// features (`clip.vision.is_deepstack_layers` or `v.deepstack.*` tensors).
pub fn has_deepstack_features(file: &GgufFile) -> bool {
    deepstack_feature_rejection(file).is_some()
}

/// Errors produced by vision geometry validation, weight loading, CPU reference,
/// or Metal GPU execution.
#[derive(Debug)]
pub enum Qwen4VisionError {
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    Config(Qwen4ConfigError),
    Gguf(GgufError),
    Weight(Qwen4WeightError),
    MetalVision(MetalVisionError),
    Gpu(GpuError),
}

impl fmt::Display for Qwen4VisionError {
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

impl std::error::Error for Qwen4VisionError {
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

impl From<Qwen4ConfigError> for Qwen4VisionError {
    fn from(err: Qwen4ConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<GgufError> for Qwen4VisionError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<Qwen4WeightError> for Qwen4VisionError {
    fn from(err: Qwen4WeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<MetalVisionError> for Qwen4VisionError {
    fn from(err: MetalVisionError) -> Self {
        Self::MetalVision(err)
    }
}

impl From<GpuError> for Qwen4VisionError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Patch grid dimensions `(temporal, height, width)` for one image or video clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGrid {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl VisionGrid {
    /// Validate grid dimensions against `spatial_merge_size`.
    pub fn new(
        t: usize,
        h: usize,
        w: usize,
        spatial_merge_size: usize,
    ) -> Result<Self, Qwen4VisionError> {
        if t == 0 || h == 0 || w == 0 || spatial_merge_size == 0 {
            return Err(Qwen4VisionError::InvalidShape {
                context: "VisionGrid::new",
                detail: format!(
                    "non-positive grid ({t}, {h}, {w}) or merge_size {spatial_merge_size}"
                ),
            });
        }
        if !h.is_multiple_of(spatial_merge_size) || !w.is_multiple_of(spatial_merge_size) {
            return Err(Qwen4VisionError::InvalidShape {
                context: "VisionGrid::new",
                detail: format!(
                    "height ({h}) and width ({w}) must be divisible by spatial_merge_size ({spatial_merge_size})"
                ),
            });
        }
        Ok(Self { t, h, w })
    }

    /// Total unmerged patch tokens (`t * h * w`).
    pub const fn patch_rows(self) -> usize {
        self.t * self.h * self.w
    }

    /// Total post-merger visual tokens (`t * (h / merge) * (w / merge)`).
    pub const fn merged_rows(self, spatial_merge_size: usize) -> usize {
        self.t * (self.h / spatial_merge_size) * (self.w / spatial_merge_size)
    }
}

/// Transpose a 5D BF16 Conv3d weight from channels-last `[O, T, H, W, C]` into
/// channels-first `[O, C, T, H, W]`.
pub fn transpose_conv3d_channels_last_bf16(
    dims: [usize; 5],
    raw_bf16: &[u8],
) -> Result<Vec<u8>, Qwen4VisionError> {
    let [out_c, t, h, w, in_c] = dims;
    let elems = out_c
        .checked_mul(t)
        .and_then(|v| v.checked_mul(h))
        .and_then(|v| v.checked_mul(w))
        .and_then(|v| v.checked_mul(in_c))
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "transpose_conv3d_channels_last_bf16",
            detail: format!("conv3d shape {dims:?} overflows usize"),
        })?;
    let expected_bytes = elems * 2;
    if raw_bf16.len() != expected_bytes {
        return Err(Qwen4VisionError::InvalidShape {
            context: "transpose_conv3d_channels_last_bf16",
            detail: format!("expected {expected_bytes} bytes, got {}", raw_bf16.len()),
        });
    }
    let mut out = vec![0u8; expected_bytes];
    for o in 0..out_c {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    for c in 0..in_c {
                        let src = ((((o * t + ti) * h + hi) * w + wi) * in_c + c) * 2;
                        let dst = ((((o * in_c + c) * t + ti) * h + hi) * w + wi) * 2;
                        out[dst] = raw_bf16[src];
                        out[dst + 1] = raw_bf16[src + 1];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Interleave `mmproj` Conv3D temporal slabs `v.patch_embd.weight` (`t = 0`,
/// row-major `[O, C, H, W]`, GGML `ne = [W, H, C, O]`) and `v.patch_embd.weight.1`
/// (`t = 1`, row-major `[O, C, H, W]`) per `(o, c)` into row-major
/// `[O, C, 2, H, W]` (`[O, C * 2 * H * W]`) matching [`Qwen4VisionTower`]'s
/// SafeTensors Conv3D layout without `(c, t)` channel scrambling.
pub fn interleave_mmproj_conv3d_bf16(
    out_channels: usize,
    in_channels: usize,
    patch_size: usize,
    t0_bf16: &[u8],
    t1_bf16: &[u8],
) -> Result<Vec<u8>, Qwen4VisionError> {
    let hw_bytes = patch_size
        .checked_mul(patch_size)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "interleave_mmproj_conv3d_bf16",
            detail: "patch_size^2 * 2 overflow".to_owned(),
        })?;
    let slab_bytes = out_channels
        .checked_mul(in_channels)
        .and_then(|v| v.checked_mul(hw_bytes))
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "interleave_mmproj_conv3d_bf16",
            detail: "Conv3D slab byte length overflow".to_owned(),
        })?;
    if slab_bytes == 0 {
        return Err(Qwen4VisionError::InvalidShape {
            context: "interleave_mmproj_conv3d_bf16",
            detail: "Conv3D dimensions must be non-zero".to_owned(),
        });
    }
    if t0_bf16.len() != slab_bytes || t1_bf16.len() != slab_bytes {
        return Err(Qwen4VisionError::InvalidShape {
            context: "interleave_mmproj_conv3d_bf16",
            detail: format!(
                "expected {slab_bytes} bytes per temporal slab, got t0={} t1={}",
                t0_bf16.len(),
                t1_bf16.len()
            ),
        });
    }
    let total_bytes = slab_bytes
        .checked_mul(2)
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "interleave_mmproj_conv3d_bf16",
            detail: "interleaved Conv3D byte length overflow".to_owned(),
        })?;
    let mut out = vec![0u8; total_bytes];
    for o in 0..out_channels {
        for c in 0..in_channels {
            let src_off = (o * in_channels + c) * hw_bytes;
            let dst_t0 = ((o * in_channels + c) * 2) * hw_bytes;
            let dst_t1 = dst_t0 + hw_bytes;
            out[dst_t0..dst_t0 + hw_bytes].copy_from_slice(&t0_bf16[src_off..src_off + hw_bytes]);
            out[dst_t1..dst_t1 + hw_bytes].copy_from_slice(&t1_bf16[src_off..src_off + hw_bytes]);
        }
    }
    Ok(out)
}

/// Normalize `patch_embed.proj.weight` BF16 bytes into row-major
/// `[hidden_size, patch_dim]` (`[O, C, T, H, W]` flattened), accepting:
/// - 5D channels-first `[O, C, T, H, W]`
/// - 5D channels-last `[O, T, H, W, C]`
/// - 2D flattened `[O, patch_dim]`
pub fn normalize_patch_embed_weight(
    config: &Qwen4VisionConfig,
    shape: &[usize],
    raw_bf16: &[u8],
) -> Result<Vec<u8>, Qwen4VisionError> {
    let patch_dim = config
        .patch_dim()
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "normalize_patch_embed_weight",
            detail: "patch_dim overflow".to_owned(),
        })?;
    let expected_bytes = config.hidden_size * patch_dim * 2;
    let nchw = [
        config.hidden_size,
        config.in_channels,
        config.temporal_patch_size,
        config.patch_size,
        config.patch_size,
    ];
    let nhwc = [
        config.hidden_size,
        config.temporal_patch_size,
        config.patch_size,
        config.patch_size,
        config.in_channels,
    ];
    let flat = [config.hidden_size, patch_dim];

    if shape == nchw || shape == flat {
        if raw_bf16.len() != expected_bytes {
            return Err(Qwen4VisionError::InvalidShape {
                context: "normalize_patch_embed_weight",
                detail: format!("expected {expected_bytes} bytes, got {}", raw_bf16.len()),
            });
        }
        Ok(raw_bf16.to_vec())
    } else if shape == nhwc {
        transpose_conv3d_channels_last_bf16(nhwc, raw_bf16)
    } else {
        Err(Qwen4VisionError::InvalidShape {
            context: "normalize_patch_embed_weight",
            detail: format!("unexpected shape {shape:?}; expected {nchw:?}, {nhwc:?}, or {flat:?}"),
        })
    }
}

/// Bilinearly interpolate the learned `pos_grid_side x pos_grid_side` position
/// table `[num_position_embeddings, hidden_size]` onto `grid` in
/// `spatial_merge_size x spatial_merge_size` merge-group-major patch order.
pub fn interpolate_position_embedding(
    config: &Qwen4VisionConfig,
    source: &[f32],
    grid: VisionGrid,
) -> Result<Vec<f32>, Qwen4VisionError> {
    let mut out = Vec::with_capacity(grid.patch_rows() * config.hidden_size);
    interpolate_position_embedding_into(config, source, grid, &mut out)?;
    Ok(out)
}

fn interpolate_position_embedding_into(
    config: &Qwen4VisionConfig,
    source: &[f32],
    grid: VisionGrid,
    out: &mut Vec<f32>,
) -> Result<(), Qwen4VisionError> {
    let side = config.pos_grid_side();
    let hidden = config.hidden_size;
    let merge = config.spatial_merge_size;
    let expected = config.num_position_embeddings * hidden;
    if source.len() != expected {
        return Err(Qwen4VisionError::InvalidShape {
            context: "interpolate_position_embedding",
            detail: format!("expected {expected} elements, got {}", source.len()),
        });
    }
    if !grid.h.is_multiple_of(merge) || !grid.w.is_multiple_of(merge) {
        return Err(Qwen4VisionError::InvalidShape {
            context: "interpolate_position_embedding",
            detail: format!(
                "grid ({}, {}) not divisible by spatial_merge_size ({merge})",
                grid.h, grid.w
            ),
        });
    }

    let sample_axis = |idx: usize, extent: usize| -> (usize, usize, f32) {
        let last = side - 1;
        let coord =
            (idx as f64 * (last as f64) / ((extent.saturating_sub(1)).max(1) as f64)) as f32;
        let low = (coord.floor() as usize).min(last);
        let high = (low + 1).min(last);
        (low, high, coord - low as f32)
    };
    let row = |y: usize, x: usize| -> &[f32] {
        let off = (y * side + x) * hidden;
        &source[off..off + hidden]
    };

    out.reserve(grid.patch_rows() * hidden);
    for _ in 0..grid.t {
        for block_y in (0..grid.h).step_by(merge) {
            for block_x in (0..grid.w).step_by(merge) {
                for dy_i in 0..merge {
                    let (y0, y1, fy) = sample_axis(block_y + dy_i, grid.h);
                    for dx_i in 0..merge {
                        let (x0, x1, fx) = sample_axis(block_x + dx_i, grid.w);
                        let tl = row(y0, x0);
                        if fy == 0.0 && fx == 0.0 {
                            out.extend_from_slice(tl);
                            continue;
                        }
                        let tr = row(y0, x1);
                        let bl = row(y1, x0);
                        let br = row(y1, x1);
                        let w00 = (1.0 - fy) * (1.0 - fx);
                        let w01 = (1.0 - fy) * fx;
                        let w10 = fy * (1.0 - fx);
                        let w11 = fy * fx;
                        for c in 0..hidden {
                            out.push(tl[c] * w00 + tr[c] * w01 + bl[c] * w10 + br[c] * w11);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Build 2D `(row, col)` axial RoPE coordinates per patch in merge-group-major
/// order across all `grids`.
pub fn build_2d_axial_positions(config: &Qwen4VisionConfig, grids: &[VisionGrid]) -> Vec<[u32; 2]> {
    let merge = config.spatial_merge_size;
    let total_rows: usize = grids.iter().map(|g| g.patch_rows()).sum();
    let mut positions = Vec::with_capacity(total_rows);
    for &grid in grids {
        for _ in 0..grid.t {
            for block_y in (0..grid.h).step_by(merge) {
                for block_x in (0..grid.w).step_by(merge) {
                    for dy in 0..merge {
                        for dx in 0..merge {
                            positions.push([(block_y + dy) as u32, (block_x + dx) as u32]);
                        }
                    }
                }
            }
        }
    }
    positions
}

fn build_2d_axial_positions_u32_into(
    config: &Qwen4VisionConfig,
    grids: &[VisionGrid],
    out: &mut Vec<u32>,
) {
    let merge = config.spatial_merge_size;
    let total_rows: usize = grids.iter().map(|g| g.patch_rows()).sum();
    out.clear();
    out.reserve(total_rows * 2);
    for &grid in grids {
        for _ in 0..grid.t {
            for block_y in (0..grid.h).step_by(merge) {
                for block_x in (0..grid.w).step_by(merge) {
                    for dy in 0..merge {
                        for dx in 0..merge {
                            out.push((block_y + dy) as u32);
                            out.push((block_x + dx) as u32);
                        }
                    }
                }
            }
        }
    }
}

/// Build cumulative sequence lengths (`cu_seqlens`) partitioning patch rows into
/// one attention segment per temporal frame (`h * w` rows per frame).
pub fn build_cu_seqlens(grids: &[VisionGrid]) -> Vec<u32> {
    let mut cu = vec![0u32];
    let mut acc = 0u32;
    for &grid in grids {
        let frame_rows = (grid.h * grid.w) as u32;
        for _ in 0..grid.t {
            acc += frame_rows;
            cu.push(acc);
        }
    }
    cu
}

/// Exact Gaussian Error Linear Unit (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    let xf = f64::from(x);
    let z = xf * std::f64::consts::FRAC_1_SQRT_2;
    (0.5 * xf * (1.0 + erf_f64(z))) as f32
}

/// Tanh-approximated GELU (`gelu_pytorch_tanh`).
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    let xf = f64::from(x);
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let inner = SQRT_2_OVER_PI * (xf + 0.044_715 * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

/// Abramowitz-Stegun 7.1.26 approximation to `erf(x)` (max error `< 1.5e-7`).
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

// ---------------------------------------------------------------------------
// CPU FP32 reference for Qwen4 ViT
// ---------------------------------------------------------------------------

/// CPU weights for one ViT transformer block.
#[derive(Debug, Clone)]
pub struct VisionBlockCpuWeights {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    /// Fused `[3 * hidden_size, hidden_size]` (`[Q; K; V]` row blocks).
    pub qkv_weight: Vec<f32>,
    pub qkv_bias: Vec<f32>,
    pub proj_weight: Vec<f32>,
    pub proj_bias: Vec<f32>,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    pub fc1_weight: Vec<f32>,
    pub fc1_bias: Vec<f32>,
    pub fc2_weight: Vec<f32>,
    pub fc2_bias: Vec<f32>,
}

/// Complete CPU weights for [`Qwen4VisionConfig`].
#[derive(Debug, Clone)]
pub struct Qwen4VisionCpuWeights {
    pub patch_weight: Vec<f32>,
    pub patch_bias: Vec<f32>,
    pub pos_embed: Vec<f32>,
    pub blocks: Vec<VisionBlockCpuWeights>,
    pub merger_norm_weight: Vec<f32>,
    pub merger_norm_bias: Vec<f32>,
    pub merger_fc1_weight: Vec<f32>,
    pub merger_fc1_bias: Vec<f32>,
    pub merger_fc2_weight: Vec<f32>,
    pub merger_fc2_bias: Vec<f32>,
}

fn layer_norm_cpu(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    width: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mut mean = 0.0f64;
        for &v in row {
            mean += f64::from(v);
        }
        mean /= width as f64;
        let mut var = 0.0f64;
        for &v in row {
            let d = f64::from(v) - mean;
            var += d * d;
        }
        let inv_std = 1.0f64 / (var / (width as f64) + f64::from(eps)).sqrt();
        let dst = &mut out[r * width..(r + 1) * width];
        for c in 0..width {
            dst[c] = ((f64::from(row[c]) - mean) * inv_std * f64::from(weight[c])
                + f64::from(bias[c])) as f32;
        }
    }
    out
}

fn add_bias_cpu(x: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &mut x[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row[c] += bias[c];
        }
    }
}

fn apply_vision_axial_rope_cpu(
    x: &[f32],
    positions: &[[u32; 2]],
    heads: usize,
    head_dim: usize,
    theta: f64,
) -> Vec<f32> {
    let half = head_dim / 2;
    let per_axis = half / 2;
    let mut out = x.to_vec();
    for (r, &[py, px]) in positions.iter().enumerate() {
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for low in 0..half {
                let high = low + half;
                let p = low % per_axis;
                let coord = if low < per_axis {
                    f64::from(py)
                } else {
                    f64::from(px)
                };
                let freq = theta.powf(-2.0 * (p as f64) / (half as f64));
                let (s, c) = (coord * freq).sin_cos();
                let x_low = f64::from(x[base + low]);
                let x_high = f64::from(x[base + high]);
                out[base + low] = (x_low * c - x_high * s) as f32;
                out[base + high] = (x_high * c + x_low * s) as f32;
            }
        }
    }
    out
}

fn segment_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu_seqlens: &[u32],
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let rows = *cu_seqlens.last().unwrap_or(&0) as usize;
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; rows * heads * head_dim];

    for seg in cu_seqlens.windows(2) {
        let start = seg[0] as usize;
        let end = seg[1] as usize;
        for r in start..end {
            for h in 0..heads {
                let q_row = &q[(r * heads + h) * head_dim..(r * heads + h + 1) * head_dim];
                let mut max_s = f64::NEG_INFINITY;
                let mut scores = Vec::with_capacity(end - start);
                for c in start..end {
                    let k_row = &k[(c * heads + h) * head_dim..(c * heads + h + 1) * head_dim];
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q_row[d]) * f64::from(k_row[d]);
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut sum_exp = 0.0f64;
                let mut acc = vec![0.0f64; head_dim];
                for (offset, s) in scores.into_iter().enumerate() {
                    let w = (s - max_s).exp();
                    sum_exp += w;
                    let c = start + offset;
                    let v_row = &v[(c * heads + h) * head_dim..(c * heads + h + 1) * head_dim];
                    for d in 0..head_dim {
                        acc[d] += w * f64::from(v_row[d]);
                    }
                }
                let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let o_row = &mut out[(r * heads + h) * head_dim..(r * heads + h + 1) * head_dim];
                for d in 0..head_dim {
                    o_row[d] = (acc[d] * inv) as f32;
                }
            }
        }
    }
    out
}

/// CPU FP64/FP32 reference forward for the Qwen4 ViT vision encoder.
///
/// `patches` has shape `[total_patch_rows, patch_dim]` in merge-group-major
/// order; returns `[total_merged_rows, out_hidden_size]`.
pub fn vision_forward_cpu(
    config: &Qwen4VisionConfig,
    weights: &Qwen4VisionCpuWeights,
    patches: &[f32],
    grids: &[VisionGrid],
) -> Result<Vec<f32>, Qwen4VisionError> {
    let patch_dim = config
        .patch_dim()
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "vision_forward_cpu",
            detail: "patch_dim overflow".to_owned(),
        })?;
    let total_rows: usize = grids.iter().map(|g| g.patch_rows()).sum();
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let head_dim = config.head_dim();
    let inter = config.intermediate_size;
    let merge_area = config.spatial_merge_size * config.spatial_merge_size;
    let merged_rows = total_rows / merge_area;

    if total_rows == 0 || patches.len() != total_rows * patch_dim {
        return Err(Qwen4VisionError::InvalidShape {
            context: "vision_forward_cpu.patches",
            detail: format!(
                "expected {} elements for [{total_rows}, {patch_dim}], got {}",
                total_rows * patch_dim,
                patches.len()
            ),
        });
    }
    if weights.blocks.len() != config.depth {
        return Err(Qwen4VisionError::InvalidShape {
            context: "vision_forward_cpu.blocks",
            detail: format!(
                "expected {} blocks, got {}",
                config.depth,
                weights.blocks.len()
            ),
        });
    }

    // 1. Patch projection + bias + interpolated positional embedding
    let mut x = matmul_nt_cpu(
        patches,
        &weights.patch_weight,
        total_rows,
        hidden,
        patch_dim,
    );
    add_bias_cpu(&mut x, &weights.patch_bias, total_rows, hidden);
    let mut pos_all = Vec::with_capacity(total_rows * hidden);
    for &grid in grids {
        pos_all.extend(interpolate_position_embedding(
            config,
            &weights.pos_embed,
            grid,
        )?);
    }
    for (dst, &p) in x.iter_mut().zip(pos_all.iter()) {
        *dst += p;
    }

    let positions = build_2d_axial_positions(config, grids);
    let cu_seqlens = build_cu_seqlens(grids);

    // 2. Vision transformer blocks
    for block in &weights.blocks {
        let h1 = layer_norm_cpu(
            &x,
            &block.norm1_weight,
            &block.norm1_bias,
            total_rows,
            hidden,
            VISION_NORM_EPS,
        );
        let q_w = &block.qkv_weight[0..hidden * hidden];
        let k_w = &block.qkv_weight[hidden * hidden..2 * hidden * hidden];
        let v_w = &block.qkv_weight[2 * hidden * hidden..3 * hidden * hidden];
        let mut q = matmul_nt_cpu(&h1, q_w, total_rows, hidden, hidden);
        let mut k = matmul_nt_cpu(&h1, k_w, total_rows, hidden, hidden);
        let mut v = matmul_nt_cpu(&h1, v_w, total_rows, hidden, hidden);
        add_bias_cpu(&mut q, &block.qkv_bias[0..hidden], total_rows, hidden);
        add_bias_cpu(
            &mut k,
            &block.qkv_bias[hidden..2 * hidden],
            total_rows,
            hidden,
        );
        add_bias_cpu(
            &mut v,
            &block.qkv_bias[2 * hidden..3 * hidden],
            total_rows,
            hidden,
        );

        let q_rot = apply_vision_axial_rope_cpu(&q, &positions, heads, head_dim, config.rope_theta);
        let k_rot = apply_vision_axial_rope_cpu(&k, &positions, heads, head_dim, config.rope_theta);
        let attn = segment_attention_cpu(&q_rot, &k_rot, &v, &cu_seqlens, heads, head_dim);
        let mut proj = matmul_nt_cpu(&attn, &block.proj_weight, total_rows, hidden, hidden);
        add_bias_cpu(&mut proj, &block.proj_bias, total_rows, hidden);
        for (dst, &delta) in x.iter_mut().zip(proj.iter()) {
            *dst += delta;
        }

        let h2 = layer_norm_cpu(
            &x,
            &block.norm2_weight,
            &block.norm2_bias,
            total_rows,
            hidden,
            VISION_NORM_EPS,
        );
        let mut fc1 = matmul_nt_cpu(&h2, &block.fc1_weight, total_rows, inter, hidden);
        add_bias_cpu(&mut fc1, &block.fc1_bias, total_rows, inter);
        for v in &mut fc1 {
            *v = gelu_tanh(*v);
        }
        let mut fc2 = matmul_nt_cpu(&fc1, &block.fc2_weight, total_rows, hidden, inter);
        add_bias_cpu(&mut fc2, &block.fc2_bias, total_rows, hidden);
        for (dst, &delta) in x.iter_mut().zip(fc2.iter()) {
            *dst += delta;
        }
    }

    // 3. Spatial 2x2 merger (`LayerNorm(hidden)` -> concat `[merged_rows, merge_area * hidden]` -> fc1 -> gelu_exact -> fc2)
    let normed_m = layer_norm_cpu(
        &x,
        &weights.merger_norm_weight,
        &weights.merger_norm_bias,
        total_rows,
        hidden,
        VISION_NORM_EPS,
    );
    let merger_in_width = merge_area * hidden;
    let mut m_fc1 = matmul_nt_cpu(
        &normed_m,
        &weights.merger_fc1_weight,
        merged_rows,
        merger_in_width,
        merger_in_width,
    );
    add_bias_cpu(
        &mut m_fc1,
        &weights.merger_fc1_bias,
        merged_rows,
        merger_in_width,
    );
    for v in &mut m_fc1 {
        *v = gelu_exact(*v);
    }
    let mut out = matmul_nt_cpu(
        &m_fc1,
        &weights.merger_fc2_weight,
        merged_rows,
        config.out_hidden_size,
        merger_in_width,
    );
    add_bias_cpu(
        &mut out,
        &weights.merger_fc2_bias,
        merged_rows,
        config.out_hidden_size,
    );
    Ok(out)
}

// ---------------------------------------------------------------------------
// Metal GPU Qwen4VisionTower
// ---------------------------------------------------------------------------

/// Metal kernels required by [`Qwen4VisionTower`].
pub fn required_vision_kernels(tier: HardwareTier) -> Vec<&'static str> {
    let mut kernels = vec![
        VISION_LAYER_NORM_KERNEL,
        VISION_BIAS_KERNEL,
        VISION_AXIAL_ROPE_KERNEL,
        VISION_SEG_ATTENTION_KERNEL,
        VISION_GELU_TANH_KERNEL,
        VISION_GELU_EXACT_KERNEL,
        ADD_F32_KERNEL,
        ADD_VEC4_F32_KERNEL,
    ];
    let mut push_unique = |k: &'static str| {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    };
    for k in required_linear_kernels(&[WeightFormat::Bf16], tier, false) {
        push_unique(k);
    }
    if matches!(tier, HardwareTier::TensorOps) {
        for &k in VISION_SEG_ATTENTION_TENSOR_KERNELS {
            push_unique(k);
        }
        for k in [
            VISION_LAYER_NORM_BF16_KERNEL,
            VISION_QKV_ROPE_BF16_KERNEL,
            VISION_SEG_ATTENTION_TENSOR_FAST_D64_KERNEL,
            VISION_SEG_ATTENTION_TENSOR_FAST_D72_KERNEL,
            BF16_TENSOR_BIAS_BF16_KERNEL,
            BF16_TENSOR_BIAS_F32_KERNEL,
            BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
            BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
            BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
            F32_TO_BF16_KERNEL,
        ] {
            push_unique(k);
        }
    }
    kernels
}

fn bf16_weight_buffer(weight: &GpuLinearWeight) -> Option<&Buffer> {
    match weight {
        GpuLinearWeight::Bf16 { weight, .. } => Some(weight),
        _ => None,
    }
}

struct VisionBlockGpuWeights {
    norm1_weight: Buffer,
    norm1_bias: Buffer,
    qkv_weight: Buffer,
    qkv_bias: Buffer,
    q_weight: GpuLinearWeight,
    k_weight: GpuLinearWeight,
    v_weight: GpuLinearWeight,
    q_bias: Buffer,
    k_bias: Buffer,
    v_bias: Buffer,
    proj_weight: GpuLinearWeight,
    proj_bias: Buffer,
    norm2_weight: Buffer,
    norm2_bias: Buffer,
    fc1_weight: GpuLinearWeight,
    fc1_bias: Buffer,
    fc2_weight: GpuLinearWeight,
    fc2_bias: Buffer,
}

/// Metal GPU vision encoder for `qwen4_moe_vision`.
pub struct Qwen4VisionTower {
    config: Qwen4VisionConfig,
    norm_eps: f32,
    resident_weight_bytes: usize,
    patch_weight: GpuLinearWeight,
    patch_bias: Buffer,
    pos_embed: Vec<f32>,
    blocks: Vec<VisionBlockGpuWeights>,
    merger_norm_weight: Buffer,
    merger_norm_bias: Buffer,
    merger_fc1_weight: GpuLinearWeight,
    merger_fc1_bias: Buffer,
    merger_fc2_weight: GpuLinearWeight,
    merger_fc2_bias: Buffer,
}

impl fmt::Debug for Qwen4VisionTower {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4VisionTower")
            .field("depth", &self.config.depth)
            .field("hidden_size", &self.config.hidden_size)
            .field("out_hidden_size", &self.config.out_hidden_size)
            .finish()
    }
}

fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn read_vision_bf16_bytes(
    weights: &Qwen4Weights,
    suffix: &str,
) -> Result<(Vec<usize>, Vec<u8>), Qwen4VisionError> {
    let meta =
        weights
            .resolve_vision_tensor(suffix)
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("visual.{suffix}"),
            })?;
    if meta.dtype == Dtype::Bf16 {
        Ok((
            meta.shape.clone(),
            weights.read_tensor_bytes(meta)?.to_vec(),
        ))
    } else {
        let vals = weights.read_tensor_f32(meta)?;
        Ok((meta.shape.clone(), f32_slice_to_bf16_bytes(&vals)))
    }
}

fn read_vision_f32(weights: &Qwen4Weights, suffix: &str) -> Result<Vec<f32>, Qwen4VisionError> {
    let meta =
        weights
            .resolve_vision_tensor(suffix)
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("visual.{suffix}"),
            })?;
    Ok(weights.read_tensor_f32(meta)?)
}

/// Grow-only reusable Metal scratch arena for [`Qwen4VisionTower`].
///
/// Reuses all input-upload and intermediate activation buffers (plus host
/// staging vectors for bilinear position interpolation and 2D axial coordinates)
/// across varying image resolutions and multi-image requests (`--max-images 32+`).
/// Output feature buffers are intentionally NOT stored in this arena so callers
/// can publish immutable `Arc<Buffer>` handles directly into `VisualEngineCache`.
///
/// **Peak-retention policy:** Slots grow monotonically to the largest patch batch
/// observed (bounded by per-batch caps in callers or single-image area limits) and
/// stay resident for zero-allocation steady-state execution until the arena is
/// dropped or reclaimed explicitly via [`Self::clear`].
#[derive(Default)]
pub struct Qwen4VisionScratchArena {
    allocation_count: usize,
    // Host staging buffers (reused across calls without heap reallocation)
    pos_embed_host: Vec<f32>,
    pos_coord_host: Vec<u32>,
    // GPU input upload buffers
    patch_buf: Option<Buffer>,
    pos_embed_buf: Option<Buffer>,
    pos_coord_buf: Option<Buffer>,
    cu_seqlens_buf: Option<Buffer>,
    // GPU ViT block & spatial-merger intermediate buffers
    x_buf: Option<Buffer>,
    norm_buf: Option<Buffer>,
    q_buf: Option<Buffer>,
    k_buf: Option<Buffer>,
    v_buf: Option<Buffer>,
    q_rot_buf: Option<Buffer>,
    k_rot_buf: Option<Buffer>,
    attn_buf: Option<Buffer>,
    proj_buf: Option<Buffer>,
    fc1_buf: Option<Buffer>,
    fc1_act_buf: Option<Buffer>,
    fc2_buf: Option<Buffer>,
    m_fc1_buf: Option<Buffer>,
    m_fc1_act_buf: Option<Buffer>,
    // GPU linear dispatch staging scratch
    act_scratch: Option<Buffer>,
    rs_scratch: Option<Buffer>,
}

impl fmt::Debug for Qwen4VisionScratchArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4VisionScratchArena")
            .field("allocation_count", &self.allocation_count)
            .field("resident_bytes", &self.resident_bytes())
            .finish()
    }
}

impl Qwen4VisionScratchArena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cumulative number of arena `MTLBuffer` allocations performed since creation or last reset.
    pub const fn allocation_count(&self) -> usize {
        self.allocation_count
    }

    /// Reset `allocation_count` to `0` (for deterministic zero-allocation steady-state tests).
    pub fn reset_allocation_count(&mut self) {
        self.allocation_count = 0;
    }

    /// Release all retained GPU scratch buffers and shrink host staging vectors.
    ///
    /// Callers can invoke this after an outlier-resolution vision request (or on
    /// idle/memory pressure) to reclaim peak arena memory; subsequent vision runs
    /// reallocate slots on demand.
    pub fn clear(&mut self) {
        let allocation_count = self.allocation_count;
        *self = Self {
            allocation_count,
            ..Self::default()
        };
    }

    /// Total GPU bytes currently held across all reusable arena slots.
    pub fn resident_bytes(&self) -> usize {
        [
            &self.patch_buf,
            &self.pos_embed_buf,
            &self.pos_coord_buf,
            &self.cu_seqlens_buf,
            &self.x_buf,
            &self.norm_buf,
            &self.q_buf,
            &self.k_buf,
            &self.v_buf,
            &self.q_rot_buf,
            &self.k_rot_buf,
            &self.attn_buf,
            &self.proj_buf,
            &self.fc1_buf,
            &self.fc1_act_buf,
            &self.fc2_buf,
            &self.m_fc1_buf,
            &self.m_fc1_act_buf,
            &self.act_scratch,
            &self.rs_scratch,
        ]
        .into_iter()
        .filter_map(|slot| slot.as_ref().map(Buffer::len))
        .sum()
    }

    fn ensure_slot<'a>(
        slot: &'a mut Option<Buffer>,
        allocation_count: &mut usize,
        device: &Device,
        min_bytes: usize,
    ) -> Result<&'a mut Buffer, GpuError> {
        let target = min_bytes.max(16);
        let needs_alloc = slot.as_ref().is_none_or(|b| b.len() < target);
        if needs_alloc {
            *slot = Some(device.buffer(target)?);
            *allocation_count += 1;
        }
        Ok(slot.as_mut().expect("allocated above"))
    }
}

impl Qwen4VisionTower {
    /// Load and upload the vision tower from a [`Qwen4Weights`] checkpoint.
    pub fn from_weights(device: &Device, weights: &Qwen4Weights) -> Result<Self, Qwen4VisionError> {
        let config =
            weights
                .config()
                .vision
                .clone()
                .ok_or_else(|| Qwen4VisionError::InvalidShape {
                    context: "Qwen4VisionTower::from_weights",
                    detail: "checkpoint config has no vision_config".to_owned(),
                })?;
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let patch_dim = config
            .patch_dim()
            .ok_or_else(|| Qwen4VisionError::InvalidShape {
                context: "Qwen4VisionTower::from_weights",
                detail: "patch_dim overflow".to_owned(),
            })?;
        let merge_area = config.spatial_merge_size * config.spatial_merge_size;
        let merger_width = merge_area * hidden;

        let (patch_shape, patch_raw) = read_vision_bf16_bytes(weights, "patch_embed.proj.weight")?;
        let patch_norm = normalize_patch_embed_weight(&config, &patch_shape, &patch_raw)?;
        let patch_weight = GpuLinearWeight::Bf16 {
            out_features: hidden,
            in_features: patch_dim,
            weight: device.buffer_from_bytes(&patch_norm)?,
        };
        let patch_bias =
            buffer_from_f32(device, &read_vision_f32(weights, "patch_embed.proj.bias")?)?;
        let pos_embed = read_vision_f32(weights, "pos_embed.weight")?;

        let mut blocks = Vec::with_capacity(config.depth);
        for idx in 0..config.depth {
            let p = format!("blocks.{idx}");
            let (_, qkv_bytes) = read_vision_bf16_bytes(weights, &format!("{p}.attn.qkv.weight"))?;
            let arm_bytes = hidden * hidden * 2;
            if qkv_bytes.len() != 3 * arm_bytes {
                return Err(Qwen4VisionError::InvalidShape {
                    context: "qkv.weight",
                    detail: format!("expected {} bytes, got {}", 3 * arm_bytes, qkv_bytes.len()),
                });
            }
            let qkv_bias = read_vision_f32(weights, &format!("{p}.attn.qkv.bias"))?;
            if qkv_bias.len() != 3 * hidden {
                return Err(Qwen4VisionError::InvalidShape {
                    context: "qkv.bias",
                    detail: format!("expected {} floats, got {}", 3 * hidden, qkv_bias.len()),
                });
            }
            let (_, proj_bytes) =
                read_vision_bf16_bytes(weights, &format!("{p}.attn.proj.weight"))?;
            let (_, fc1_bytes) =
                read_vision_bf16_bytes(weights, &format!("{p}.mlp.linear_fc1.weight"))?;
            let (_, fc2_bytes) =
                read_vision_bf16_bytes(weights, &format!("{p}.mlp.linear_fc2.weight"))?;

            let qkv_weight_buf = device.buffer_from_bytes(&qkv_bytes)?;
            let qkv_bias_buf = buffer_from_f32(device, &qkv_bias)?;
            let bias_arm_bytes = hidden * size_of::<f32>();

            blocks.push(VisionBlockGpuWeights {
                norm1_weight: buffer_from_f32(
                    device,
                    &read_vision_f32(weights, &format!("{p}.norm1.weight"))?,
                )?,
                norm1_bias: buffer_from_f32(
                    device,
                    &read_vision_f32(weights, &format!("{p}.norm1.bias"))?,
                )?,
                q_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, 0, arm_bytes)?,
                },
                k_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, arm_bytes, arm_bytes)?,
                },
                v_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, 2 * arm_bytes, arm_bytes)?,
                },
                q_bias: device.buffer_view(&qkv_bias_buf, 0, bias_arm_bytes)?,
                k_bias: device.buffer_view(&qkv_bias_buf, bias_arm_bytes, bias_arm_bytes)?,
                v_bias: device.buffer_view(&qkv_bias_buf, 2 * bias_arm_bytes, bias_arm_bytes)?,
                qkv_weight: qkv_weight_buf,
                qkv_bias: qkv_bias_buf,
                proj_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_from_bytes(&proj_bytes)?,
                },
                proj_bias: buffer_from_f32(
                    device,
                    &read_vision_f32(weights, &format!("{p}.attn.proj.bias"))?,
                )?,
                norm2_weight: buffer_from_f32(
                    device,
                    &read_vision_f32(weights, &format!("{p}.norm2.weight"))?,
                )?,
                norm2_bias: buffer_from_f32(
                    device,
                    &read_vision_f32(weights, &format!("{p}.norm2.bias"))?,
                )?,
                fc1_weight: GpuLinearWeight::Bf16 {
                    out_features: inter,
                    in_features: hidden,
                    weight: device.buffer_from_bytes(&fc1_bytes)?,
                },
                fc1_bias: buffer_from_f32(
                    device,
                    &read_vision_f32(weights, &format!("{p}.mlp.linear_fc1.bias"))?,
                )?,
                fc2_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: inter,
                    weight: device.buffer_from_bytes(&fc2_bytes)?,
                },
                fc2_bias: buffer_from_f32(
                    device,
                    &read_vision_f32(weights, &format!("{p}.mlp.linear_fc2.bias"))?,
                )?,
            });
        }

        let (_, m_fc1_bytes) = read_vision_bf16_bytes(weights, "merger.linear_fc1.weight")?;
        let (_, m_fc2_bytes) = read_vision_bf16_bytes(weights, "merger.linear_fc2.weight")?;
        let merger_norm_weight =
            buffer_from_f32(device, &read_vision_f32(weights, "merger.norm.weight")?)?;
        let merger_norm_bias =
            buffer_from_f32(device, &read_vision_f32(weights, "merger.norm.bias")?)?;
        let merger_fc1_weight = GpuLinearWeight::Bf16 {
            out_features: merger_width,
            in_features: merger_width,
            weight: device.buffer_from_bytes(&m_fc1_bytes)?,
        };
        let merger_fc1_bias =
            buffer_from_f32(device, &read_vision_f32(weights, "merger.linear_fc1.bias")?)?;
        let merger_fc2_weight = GpuLinearWeight::Bf16 {
            out_features: config.out_hidden_size,
            in_features: merger_width,
            weight: device.buffer_from_bytes(&m_fc2_bytes)?,
        };
        let merger_fc2_bias =
            buffer_from_f32(device, &read_vision_f32(weights, "merger.linear_fc2.bias")?)?;
        let resident_weight_bytes = compute_vision_resident_bytes(
            &patch_weight,
            &patch_bias,
            &blocks,
            &merger_norm_weight,
            &merger_norm_bias,
            &merger_fc1_weight,
            &merger_fc1_bias,
            &merger_fc2_weight,
            &merger_fc2_bias,
        );
        Ok(Self {
            config: config.clone(),
            norm_eps: VISION_NORM_EPS,
            resident_weight_bytes,
            patch_weight,
            patch_bias,
            pos_embed,
            blocks,
            merger_norm_weight,
            merger_norm_bias,
            merger_fc1_weight,
            merger_fc1_bias,
            merger_fc2_weight,
            merger_fc2_bias,
        })
    }

    /// Load and upload a `qwen3vl_merger` `mmproj` GGUF vision projector
    /// (`mmproj-Qwen3.8-Flash-Next-BF16.gguf`, 27-layer ViT, `BF16`/`F32` tensors,
    /// split Conv3D `v.patch_embd.weight` + `.1`, `F32` `v.position_embd.weight`,
    /// `deepstack = []`) directly into [`Qwen4VisionTower`].
    pub fn from_mmproj_gguf(
        device: &Device,
        mmproj_path: impl AsRef<Path>,
        expected_out_hidden_size: Option<usize>,
    ) -> Result<Self, Qwen4VisionError> {
        let path = mmproj_path.as_ref();
        let metadata = inspect_mmproj_gguf(path)?;
        if metadata.projector_type != QWEN3VL_MERGER_PROJECTOR_TYPE {
            return Err(Qwen4VisionError::InvalidShape {
                context: "Qwen4VisionTower::from_mmproj_gguf",
                detail: format!(
                    "expected clip.projector_type '{QWEN3VL_MERGER_PROJECTOR_TYPE}', got '{}'",
                    metadata.projector_type
                ),
            });
        }
        if let Some(expected) = expected_out_hidden_size {
            if metadata.projection_dim != expected {
                return Err(Qwen4VisionError::InvalidShape {
                    context: "Qwen4VisionTower::from_mmproj_gguf",
                    detail: format!(
                        "mmproj projection_dim ({}) != expected backbone hidden_size ({expected})",
                        metadata.projection_dim
                    ),
                });
            }
        }
        let file = GgufFile::open(path)?;

        // Qwen4 / Qwen3.8-Flash-Next has `deepstack = []`; reject deepstack checkpoints cleanly.
        if let Some(detail) = deepstack_feature_rejection(&file) {
            return Err(Qwen4VisionError::InvalidShape {
                context: "Qwen4VisionTower::from_mmproj_gguf",
                detail: detail.to_owned(),
            });
        }

        let hidden = metadata.embedding_length;
        let inter = metadata.feed_forward_length;
        let patch_size = metadata.patch_size;
        let out_hidden = metadata.projection_dim;
        let h_u64 = hidden as u64;
        let inter_u64 = inter as u64;
        let p_u64 = patch_size as u64;
        let out_u64 = out_hidden as u64;

        let patch_t0_info =
            require_mmproj_tensor(&file, "v.patch_embd.weight", &[p_u64, p_u64, 3, h_u64])?;
        let patch_t1_info =
            require_mmproj_tensor(&file, "v.patch_embd.weight.1", &[p_u64, p_u64, 3, h_u64])?;
        let patch_bias_info = require_mmproj_tensor(&file, "v.patch_embd.bias", &[h_u64])?;

        let pos_info = file.tensor("v.position_embd.weight").ok_or_else(|| {
            Qwen4WeightError::MissingTensor {
                name: "v.position_embd.weight".to_owned(),
            }
        })?;
        if pos_info.dims.len() != 2 || pos_info.dims[0] != h_u64 || pos_info.dims[1] == 0 {
            return Err(Qwen4VisionError::InvalidShape {
                context: "v.position_embd.weight",
                detail: format!(
                    "expected 2D dims [{h_u64}, num_position_embeddings], got {:?}",
                    pos_info.dims
                ),
            });
        }
        let num_position_embeddings =
            usize::try_from(pos_info.dims[1]).map_err(|_| Qwen4VisionError::InvalidShape {
                context: "v.position_embd.weight",
                detail: "num_position_embeddings overflows usize".to_owned(),
            })?;

        let config =
            Qwen4VisionConfig::from_mmproj_metadata(&metadata, num_position_embeddings, 2, 3)?;
        let patch_dim = config
            .patch_dim()
            .ok_or_else(|| Qwen4VisionError::InvalidShape {
                context: "Qwen4VisionTower::from_mmproj_gguf",
                detail: "patch_dim overflow".to_owned(),
            })?;
        let merge_area = config
            .spatial_merge_size
            .checked_mul(config.spatial_merge_size)
            .ok_or_else(|| Qwen4VisionError::InvalidShape {
                context: "Qwen4VisionTower::from_mmproj_gguf",
                detail: "spatial_merge_size * spatial_merge_size overflow".to_owned(),
            })?;
        let merger_width =
            merge_area
                .checked_mul(hidden)
                .ok_or_else(|| Qwen4VisionError::InvalidShape {
                    context: "Qwen4VisionTower::from_mmproj_gguf",
                    detail: "merge_area * hidden_size overflow".to_owned(),
                })?;
        let merger_u64 = merger_width as u64;

        struct RawMmprojBlock<'a> {
            ln1_w: &'a GgufTensorInfo,
            ln1_b: &'a GgufTensorInfo,
            qkv_w: &'a GgufTensorInfo,
            qkv_b: &'a GgufTensorInfo,
            out_w: &'a GgufTensorInfo,
            out_b: &'a GgufTensorInfo,
            ln2_w: &'a GgufTensorInfo,
            ln2_b: &'a GgufTensorInfo,
            fc1_w: &'a GgufTensorInfo,
            fc1_b: &'a GgufTensorInfo,
            fc2_w: &'a GgufTensorInfo,
            fc2_b: &'a GgufTensorInfo,
        }

        let mut raw_blocks = Vec::with_capacity(config.depth);
        for idx in 0..config.depth {
            let p = format!("v.blk.{idx}");
            raw_blocks.push(RawMmprojBlock {
                ln1_w: require_mmproj_tensor(&file, &format!("{p}.ln1.weight"), &[h_u64])?,
                ln1_b: require_mmproj_tensor(&file, &format!("{p}.ln1.bias"), &[h_u64])?,
                qkv_w: require_mmproj_tensor(
                    &file,
                    &format!("{p}.attn_qkv.weight"),
                    &[h_u64, 3 * h_u64],
                )?,
                qkv_b: require_mmproj_tensor(&file, &format!("{p}.attn_qkv.bias"), &[3 * h_u64])?,
                out_w: require_mmproj_tensor(
                    &file,
                    &format!("{p}.attn_out.weight"),
                    &[h_u64, h_u64],
                )?,
                out_b: require_mmproj_tensor(&file, &format!("{p}.attn_out.bias"), &[h_u64])?,
                ln2_w: require_mmproj_tensor(&file, &format!("{p}.ln2.weight"), &[h_u64])?,
                ln2_b: require_mmproj_tensor(&file, &format!("{p}.ln2.bias"), &[h_u64])?,
                fc1_w: require_mmproj_tensor(
                    &file,
                    &format!("{p}.ffn_up.weight"),
                    &[h_u64, inter_u64],
                )?,
                fc1_b: require_mmproj_tensor(&file, &format!("{p}.ffn_up.bias"), &[inter_u64])?,
                fc2_w: require_mmproj_tensor(
                    &file,
                    &format!("{p}.ffn_down.weight"),
                    &[inter_u64, h_u64],
                )?,
                fc2_b: require_mmproj_tensor(&file, &format!("{p}.ffn_down.bias"), &[h_u64])?,
            });
        }

        let post_ln_w_info = require_mmproj_tensor(&file, "v.post_ln.weight", &[h_u64])?;
        let post_ln_b_info = require_mmproj_tensor(&file, "v.post_ln.bias", &[h_u64])?;
        let mm0_w_info = require_mmproj_tensor(&file, "mm.0.weight", &[merger_u64, merger_u64])?;
        let mm0_b_info = require_mmproj_tensor(&file, "mm.0.bias", &[merger_u64])?;
        let mm2_w_info = require_mmproj_tensor(&file, "mm.2.weight", &[merger_u64, out_u64])?;
        let mm2_b_info = require_mmproj_tensor(&file, "mm.2.bias", &[out_u64])?;

        let mapped = MappedShard::open(path).map_err(|source| Qwen4WeightError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let shard_bytes = mapped.as_slice();

        let patch_t0_bf16 = read_gguf_tensor_bf16_bytes(shard_bytes, patch_t0_info)?;
        let patch_t1_bf16 = read_gguf_tensor_bf16_bytes(shard_bytes, patch_t1_info)?;
        let patch_interleaved =
            interleave_mmproj_conv3d_bf16(hidden, 3, patch_size, &patch_t0_bf16, &patch_t1_bf16)?;
        let patch_weight = GpuLinearWeight::Bf16 {
            out_features: hidden,
            in_features: patch_dim,
            weight: device.buffer_from_bytes(&patch_interleaved)?,
        };
        let patch_bias =
            buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, patch_bias_info)?)?;
        let pos_embed = read_gguf_tensor_f32(shard_bytes, pos_info)?;

        let arm_bytes = hidden * hidden * size_of::<u16>();
        let bias_arm_bytes = hidden * size_of::<f32>();
        let mut blocks = Vec::with_capacity(raw_blocks.len());
        for raw in raw_blocks {
            let qkv_bytes = read_gguf_tensor_bf16_bytes(shard_bytes, raw.qkv_w)?;
            let qkv_bias_vals = read_gguf_tensor_f32(shard_bytes, raw.qkv_b)?;
            let proj_bytes = read_gguf_tensor_bf16_bytes(shard_bytes, raw.out_w)?;
            let fc1_bytes = read_gguf_tensor_bf16_bytes(shard_bytes, raw.fc1_w)?;
            let fc2_bytes = read_gguf_tensor_bf16_bytes(shard_bytes, raw.fc2_w)?;

            let qkv_weight_buf = device.buffer_from_bytes(&qkv_bytes)?;
            let qkv_bias_buf = buffer_from_f32(device, &qkv_bias_vals)?;

            blocks.push(VisionBlockGpuWeights {
                norm1_weight: buffer_from_f32(
                    device,
                    &read_gguf_tensor_f32(shard_bytes, raw.ln1_w)?,
                )?,
                norm1_bias: buffer_from_f32(
                    device,
                    &read_gguf_tensor_f32(shard_bytes, raw.ln1_b)?,
                )?,
                q_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, 0, arm_bytes)?,
                },
                k_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, arm_bytes, arm_bytes)?,
                },
                v_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, 2 * arm_bytes, arm_bytes)?,
                },
                q_bias: device.buffer_view(&qkv_bias_buf, 0, bias_arm_bytes)?,
                k_bias: device.buffer_view(&qkv_bias_buf, bias_arm_bytes, bias_arm_bytes)?,
                v_bias: device.buffer_view(&qkv_bias_buf, 2 * bias_arm_bytes, bias_arm_bytes)?,
                qkv_weight: qkv_weight_buf,
                qkv_bias: qkv_bias_buf,
                proj_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_from_bytes(&proj_bytes)?,
                },
                proj_bias: buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, raw.out_b)?)?,
                norm2_weight: buffer_from_f32(
                    device,
                    &read_gguf_tensor_f32(shard_bytes, raw.ln2_w)?,
                )?,
                norm2_bias: buffer_from_f32(
                    device,
                    &read_gguf_tensor_f32(shard_bytes, raw.ln2_b)?,
                )?,
                fc1_weight: GpuLinearWeight::Bf16 {
                    out_features: inter,
                    in_features: hidden,
                    weight: device.buffer_from_bytes(&fc1_bytes)?,
                },
                fc1_bias: buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, raw.fc1_b)?)?,
                fc2_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: inter,
                    weight: device.buffer_from_bytes(&fc2_bytes)?,
                },
                fc2_bias: buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, raw.fc2_b)?)?,
            });
        }

        let merger_norm_weight =
            buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, post_ln_w_info)?)?;
        let merger_norm_bias =
            buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, post_ln_b_info)?)?;
        let merger_fc1_weight = GpuLinearWeight::Bf16 {
            out_features: merger_width,
            in_features: merger_width,
            weight: device
                .buffer_from_bytes(&read_gguf_tensor_bf16_bytes(shard_bytes, mm0_w_info)?)?,
        };
        let merger_fc1_bias =
            buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, mm0_b_info)?)?;
        let merger_fc2_weight = GpuLinearWeight::Bf16 {
            out_features: out_hidden,
            in_features: merger_width,
            weight: device
                .buffer_from_bytes(&read_gguf_tensor_bf16_bytes(shard_bytes, mm2_w_info)?)?,
        };
        let merger_fc2_bias =
            buffer_from_f32(device, &read_gguf_tensor_f32(shard_bytes, mm2_b_info)?)?;
        let resident_weight_bytes = compute_vision_resident_bytes(
            &patch_weight,
            &patch_bias,
            &blocks,
            &merger_norm_weight,
            &merger_norm_bias,
            &merger_fc1_weight,
            &merger_fc1_bias,
            &merger_fc2_weight,
            &merger_fc2_bias,
        );

        Ok(Self {
            config,
            norm_eps: metadata.layer_norm_epsilon,
            resident_weight_bytes,
            patch_weight,
            patch_bias,
            pos_embed,
            blocks,
            merger_norm_weight,
            merger_norm_bias,
            merger_fc1_weight,
            merger_fc1_bias,
            merger_fc2_weight,
            merger_fc2_bias,
        })
    }

    /// Upload synthetic [`Qwen4VisionCpuWeights`] onto `device` (quantizing dense
    /// linear matrices to BF16 to match checkpoint storage).
    pub fn from_cpu_weights(
        device: &Device,
        config: Qwen4VisionConfig,
        weights: &Qwen4VisionCpuWeights,
    ) -> Result<Self, Qwen4VisionError> {
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let patch_dim = config
            .patch_dim()
            .ok_or_else(|| Qwen4VisionError::InvalidShape {
                context: "Qwen4VisionTower::from_cpu_weights",
                detail: "patch_dim overflow".to_owned(),
            })?;
        let merge_area = config.spatial_merge_size * config.spatial_merge_size;
        let merger_width = merge_area * hidden;

        let upload_bf16 =
            |out_f: usize, in_f: usize, vals: &[f32]| -> Result<GpuLinearWeight, GpuError> {
                Ok(GpuLinearWeight::Bf16 {
                    out_features: out_f,
                    in_features: in_f,
                    weight: device.buffer_from_bytes(&f32_slice_to_bf16_bytes(vals))?,
                })
            };

        let arm_bytes = hidden * hidden * size_of::<u16>();
        let bias_arm_bytes = hidden * size_of::<f32>();
        let mut blocks = Vec::with_capacity(weights.blocks.len());
        for b in &weights.blocks {
            let qkv_weight_buf =
                device.buffer_from_bytes(&f32_slice_to_bf16_bytes(&b.qkv_weight))?;
            let qkv_bias_buf = buffer_from_f32(device, &b.qkv_bias)?;
            blocks.push(VisionBlockGpuWeights {
                norm1_weight: buffer_from_f32(device, &b.norm1_weight)?,
                norm1_bias: buffer_from_f32(device, &b.norm1_bias)?,
                q_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, 0, arm_bytes)?,
                },
                k_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, arm_bytes, arm_bytes)?,
                },
                v_weight: GpuLinearWeight::Bf16 {
                    out_features: hidden,
                    in_features: hidden,
                    weight: device.buffer_view(&qkv_weight_buf, 2 * arm_bytes, arm_bytes)?,
                },
                q_bias: device.buffer_view(&qkv_bias_buf, 0, bias_arm_bytes)?,
                k_bias: device.buffer_view(&qkv_bias_buf, bias_arm_bytes, bias_arm_bytes)?,
                v_bias: device.buffer_view(&qkv_bias_buf, 2 * bias_arm_bytes, bias_arm_bytes)?,
                qkv_weight: qkv_weight_buf,
                qkv_bias: qkv_bias_buf,
                proj_weight: upload_bf16(hidden, hidden, &b.proj_weight)?,
                proj_bias: buffer_from_f32(device, &b.proj_bias)?,
                norm2_weight: buffer_from_f32(device, &b.norm2_weight)?,
                norm2_bias: buffer_from_f32(device, &b.norm2_bias)?,
                fc1_weight: upload_bf16(inter, hidden, &b.fc1_weight)?,
                fc1_bias: buffer_from_f32(device, &b.fc1_bias)?,
                fc2_weight: upload_bf16(hidden, inter, &b.fc2_weight)?,
                fc2_bias: buffer_from_f32(device, &b.fc2_bias)?,
            });
        }

        let patch_weight = upload_bf16(hidden, patch_dim, &weights.patch_weight)?;
        let patch_bias = buffer_from_f32(device, &weights.patch_bias)?;
        let merger_norm_weight = buffer_from_f32(device, &weights.merger_norm_weight)?;
        let merger_norm_bias = buffer_from_f32(device, &weights.merger_norm_bias)?;
        let merger_fc1_weight =
            upload_bf16(merger_width, merger_width, &weights.merger_fc1_weight)?;
        let merger_fc1_bias = buffer_from_f32(device, &weights.merger_fc1_bias)?;
        let merger_fc2_weight = upload_bf16(
            config.out_hidden_size,
            merger_width,
            &weights.merger_fc2_weight,
        )?;
        let merger_fc2_bias = buffer_from_f32(device, &weights.merger_fc2_bias)?;
        let resident_weight_bytes = compute_vision_resident_bytes(
            &patch_weight,
            &patch_bias,
            &blocks,
            &merger_norm_weight,
            &merger_norm_bias,
            &merger_fc1_weight,
            &merger_fc1_bias,
            &merger_fc2_weight,
            &merger_fc2_bias,
        );

        Ok(Self {
            patch_weight,
            patch_bias,
            pos_embed: weights.pos_embed.clone(),
            blocks,
            merger_norm_weight,
            merger_norm_bias,
            merger_fc1_weight,
            merger_fc1_bias,
            merger_fc2_weight,
            merger_fc2_bias,
            norm_eps: VISION_NORM_EPS,
            resident_weight_bytes,
            config,
        })
    }

    /// Vision tower configuration.
    pub fn config(&self) -> &Qwen4VisionConfig {
        &self.config
    }

    /// LayerNorm epsilon configured for this vision tower.
    pub const fn norm_eps(&self) -> f32 {
        self.norm_eps
    }

    /// Total GPU weight bytes resident for this vision tower.
    pub const fn resident_weight_bytes(&self) -> usize {
        self.resident_weight_bytes
    }

    /// Borrow the loaded FP32 learned positional embedding table (`[num_position_embeddings, hidden_size]`).
    pub fn pos_embed(&self) -> &[f32] {
        &self.pos_embed
    }

    fn validate_patch_inputs(
        &self,
        context: &'static str,
        patches: &[f32],
        grids: &[VisionGrid],
    ) -> Result<(usize, usize, usize), Qwen4VisionError> {
        let patch_dim = self
            .config
            .patch_dim()
            .ok_or_else(|| Qwen4VisionError::InvalidShape {
                context,
                detail: "patch_dim overflow".to_owned(),
            })?;
        let merge = self.config.spatial_merge_size;
        let merge_area = merge * merge;
        let mut rows = 0usize;
        for &grid in grids {
            if grid.t == 0
                || grid.h == 0
                || grid.w == 0
                || !grid.h.is_multiple_of(merge)
                || !grid.w.is_multiple_of(merge)
            {
                return Err(Qwen4VisionError::InvalidShape {
                    context,
                    detail: format!(
                        "grid ({}, {}, {}) must be non-zero with h, w divisible by spatial_merge_size ({merge})",
                        grid.t, grid.h, grid.w
                    ),
                });
            }
            rows = rows.checked_add(grid.patch_rows()).ok_or_else(|| {
                Qwen4VisionError::InvalidShape {
                    context,
                    detail: "total patch rows overflow".to_owned(),
                }
            })?;
        }
        let expected_elems =
            rows.checked_mul(patch_dim)
                .ok_or_else(|| Qwen4VisionError::InvalidShape {
                    context,
                    detail: "patches element count overflow".to_owned(),
                })?;
        if rows == 0 || patches.len() != expected_elems {
            return Err(Qwen4VisionError::InvalidShape {
                context,
                detail: format!(
                    "expected {expected_elems} elements for [{rows}, {patch_dim}], got {}",
                    patches.len()
                ),
            });
        }
        let merged_rows = rows / merge_area;
        Ok((patch_dim, rows, merged_rows))
    }

    /// Encode `patches` (`[total_patch_rows, patch_dim]` FP32) on Metal GPU using
    /// reusable `arena` scratch, writing `[total_merged_rows, out_hidden_size]` FP32
    /// visual features into `dst_out` starting at row `dst_row_offset` (`0` host readback).
    ///
    /// Returns `total_merged_rows`.
    pub fn encode_patches_into_with_arena(
        &self,
        device: &Device,
        arena: &mut Qwen4VisionScratchArena,
        patches: &[f32],
        grids: &[VisionGrid],
        dst_out: &Buffer,
        dst_row_offset: usize,
    ) -> Result<usize, Qwen4VisionError> {
        let context = "Qwen4VisionTower::encode_patches_into_with_arena";
        let (patch_dim, rows, merged_rows) = self.validate_patch_inputs(context, patches, grids)?;

        let hidden = self.config.hidden_size;
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim();
        let inter = self.config.intermediate_size;
        let merge_area = self.config.spatial_merge_size * self.config.spatial_merge_size;
        let merger_width = merge_area * hidden;
        let out_hidden = self.config.out_hidden_size;

        let out_row_bytes = out_hidden.checked_mul(size_of::<f32>()).ok_or_else(|| {
            Qwen4VisionError::InvalidShape {
                context,
                detail: "out_hidden_size * size_of::<f32>() overflow".to_owned(),
            }
        })?;
        let offset_bytes = dst_row_offset.checked_mul(out_row_bytes).ok_or_else(|| {
            Qwen4VisionError::InvalidShape {
                context,
                detail: "dst_row_offset byte offset overflow".to_owned(),
            }
        })?;
        let len_bytes = merged_rows.checked_mul(out_row_bytes).ok_or_else(|| {
            Qwen4VisionError::InvalidShape {
                context,
                detail: "output byte length overflow".to_owned(),
            }
        })?;
        let end_bytes =
            offset_bytes
                .checked_add(len_bytes)
                .ok_or_else(|| Qwen4VisionError::InvalidShape {
                    context,
                    detail: "dst_out end byte offset overflow".to_owned(),
                })?;
        if end_bytes > dst_out.len() {
            return Err(Qwen4VisionError::InvalidShape {
                context,
                detail: format!(
                    "dst_out holds {} bytes, need {end_bytes} for dst_row_offset={dst_row_offset} merged_rows={merged_rows} out_hidden={out_hidden}",
                    dst_out.len()
                ),
            });
        }
        let out_view = device.buffer_view(dst_out, offset_bytes, len_bytes)?;

        arena.pos_embed_host.clear();
        for &grid in grids {
            interpolate_position_embedding_into(
                &self.config,
                &self.pos_embed,
                grid,
                &mut arena.pos_embed_host,
            )?;
        }
        build_2d_axial_positions_u32_into(&self.config, grids, &mut arena.pos_coord_host);
        let cu_seqlens = build_cu_seqlens(grids);
        let segments = cu_seqlens.len() - 1;

        let fast_attn_kernel = match head_dim {
            64 => Some((VISION_SEG_ATTENTION_TENSOR_FAST_D64_KERNEL, 64usize)),
            72 => Some((VISION_SEG_ATTENTION_TENSOR_FAST_D72_KERNEL, 80usize)),
            _ => None,
        };
        let use_metal4_fused = device.supports_vision_tensor_fast_path()
            && fast_attn_kernel
                .is_some_and(|(k, _)| device.max_threads_per_threadgroup(k).is_some())
            && (self.config.rope_theta - f64::from(VISION_ROPE_THETA)).abs() <= 1e-3
            && patch_dim.is_multiple_of(16)
            && hidden.is_multiple_of(16)
            && inter.is_multiple_of(16)
            && merger_width.is_multiple_of(16)
            && out_hidden.is_multiple_of(16)
            && bf16_weight_buffer(&self.patch_weight).is_some()
            && bf16_weight_buffer(&self.merger_fc1_weight).is_some()
            && bf16_weight_buffer(&self.merger_fc2_weight).is_some()
            && self.blocks.iter().all(|b| {
                bf16_weight_buffer(&b.proj_weight).is_some()
                    && bf16_weight_buffer(&b.fc1_weight).is_some()
                    && bf16_weight_buffer(&b.fc2_weight).is_some()
            });

        if use_metal4_fused {
            let dq = fast_attn_kernel.expect("checked above").1;
            let padded_64 = rows.next_multiple_of(64);
            let padded_128 = rows.next_multiple_of(128);
            let merged_padded_64 = merged_rows.next_multiple_of(64);
            let hidden_bytes = rows * hidden * size_of::<f32>();
            let act_bytes = padded_64.max(merged_padded_64)
                * patch_dim.max(3 * hidden).max(inter).max(merger_width)
                * size_of::<u16>();
            let norm_bytes = (padded_64 * hidden * size_of::<u16>())
                .max(merged_padded_64 * merger_width * size_of::<u16>())
                .max(hidden_bytes);
            let qkv_plane_bytes = heads * padded_128 * dq * size_of::<u16>();
            let fc1_bf16_bytes = padded_64 * (3 * hidden).max(inter) * size_of::<u16>();

            let alloc_cnt = &mut arena.allocation_count;
            let patch_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.patch_buf,
                alloc_cnt,
                device,
                rows * patch_dim * size_of::<f32>(),
            )?;
            patch_buf.write_f32(patches)?;
            let pos_coord_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.pos_coord_buf,
                alloc_cnt,
                device,
                rows * 2 * size_of::<u32>(),
            )?;
            pos_coord_buf.write_u32(&arena.pos_coord_host)?;
            let cu_seqlens_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.cu_seqlens_buf,
                alloc_cnt,
                device,
                cu_seqlens.len() * size_of::<u32>(),
            )?;
            cu_seqlens_buf.write_u32(&cu_seqlens)?;
            let x_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.x_buf,
                alloc_cnt,
                device,
                hidden_bytes,
            )?;
            x_buf.write_f32(&arena.pos_embed_host)?;
            let norm_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.norm_buf,
                alloc_cnt,
                device,
                norm_bytes,
            )?;
            let q_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.q_buf,
                alloc_cnt,
                device,
                qkv_plane_bytes,
            )?;
            let k_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.k_buf,
                alloc_cnt,
                device,
                qkv_plane_bytes,
            )?;
            let v_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.v_buf,
                alloc_cnt,
                device,
                qkv_plane_bytes,
            )?;
            let proj_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.proj_buf,
                alloc_cnt,
                device,
                hidden_bytes,
            )?;
            let fc1_buf = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.fc1_buf,
                alloc_cnt,
                device,
                fc1_bf16_bytes,
            )?;
            let act_scratch = Qwen4VisionScratchArena::ensure_slot(
                &mut arena.act_scratch,
                alloc_cnt,
                device,
                act_bytes,
            )?;

            let norm_shape = VisionNormShape::new(rows, hidden)?;
            let attn_shape = VisionAttentionShape::new(rows, heads, head_dim, segments)?;
            let patch_w_buf = bf16_weight_buffer(&self.patch_weight).expect("checked above");
            let m_fc1_w_buf = bf16_weight_buffer(&self.merger_fc1_weight).expect("checked above");
            let m_fc2_w_buf = bf16_weight_buffer(&self.merger_fc2_weight).expect("checked above");

            let enc = device.encode()?;
            // 1. Patch embed + bias + residual add onto uploaded `pos_embed` in `x_buf`.
            encode_f32_to_bf16(&enc, patch_buf, act_scratch, rows, patch_dim)?;
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                rows,
                hidden,
                patch_dim,
                act_scratch,
                patch_w_buf,
                &self.patch_bias,
                x_buf,
            )?;

            // 2. ViT blocks (8 fused Metal 4 dispatches per block).
            for block in &self.blocks {
                let proj_w_buf = bf16_weight_buffer(&block.proj_weight).expect("checked above");
                let fc1_w_buf = bf16_weight_buffer(&block.fc1_weight).expect("checked above");
                let fc2_w_buf = bf16_weight_buffer(&block.fc2_weight).expect("checked above");

                encode_vision_layer_norm_bf16(
                    &enc,
                    norm_shape,
                    x_buf,
                    &block.norm1_weight,
                    &block.norm1_bias,
                    norm_buf,
                    self.norm_eps,
                )?;
                encode_bf16_matmul_tensor_epilogue(
                    &enc,
                    BF16_TENSOR_BIAS_BF16_KERNEL,
                    rows,
                    3 * hidden,
                    hidden,
                    norm_buf,
                    &block.qkv_weight,
                    &block.qkv_bias,
                    fc1_buf,
                )?;
                encode_vision_qkv_rope_bf16(
                    &enc,
                    rows,
                    heads,
                    head_dim,
                    fc1_buf,
                    pos_coord_buf,
                    q_buf,
                    k_buf,
                    v_buf,
                )?;
                encode_vision_segment_attention_tensor_fast(
                    &enc,
                    attn_shape,
                    q_buf,
                    k_buf,
                    v_buf,
                    cu_seqlens_buf,
                    fc1_buf,
                )?;
                encode_bf16_matmul_tensor_epilogue(
                    &enc,
                    BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                    rows,
                    hidden,
                    hidden,
                    fc1_buf,
                    proj_w_buf,
                    &block.proj_bias,
                    x_buf,
                )?;

                encode_vision_layer_norm_bf16(
                    &enc,
                    norm_shape,
                    x_buf,
                    &block.norm2_weight,
                    &block.norm2_bias,
                    norm_buf,
                    self.norm_eps,
                )?;
                encode_bf16_matmul_tensor_epilogue(
                    &enc,
                    BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
                    rows,
                    inter,
                    hidden,
                    norm_buf,
                    fc1_w_buf,
                    &block.fc1_bias,
                    fc1_buf,
                )?;
                encode_bf16_matmul_tensor_epilogue(
                    &enc,
                    BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                    rows,
                    hidden,
                    inter,
                    fc1_buf,
                    fc2_w_buf,
                    &block.fc2_bias,
                    x_buf,
                )?;
            }

            // 3. Spatial 2x2 merger honoring `merged_rows % 64` zero-padding invariant.
            if merged_rows.is_multiple_of(64) {
                encode_vision_layer_norm_bf16(
                    &enc,
                    norm_shape,
                    x_buf,
                    &self.merger_norm_weight,
                    &self.merger_norm_bias,
                    norm_buf,
                    self.norm_eps,
                )?;
            } else {
                encode_vision_layer_norm(
                    &enc,
                    norm_shape,
                    x_buf,
                    &self.merger_norm_weight,
                    &self.merger_norm_bias,
                    proj_buf,
                    self.norm_eps,
                )?;
                encode_f32_to_bf16(&enc, proj_buf, norm_buf, merged_rows, merger_width)?;
            }
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                merged_rows,
                merger_width,
                merger_width,
                norm_buf,
                m_fc1_w_buf,
                &self.merger_fc1_bias,
                act_scratch,
            )?;
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_F32_KERNEL,
                merged_rows,
                out_hidden,
                merger_width,
                act_scratch,
                m_fc2_w_buf,
                &self.merger_fc2_bias,
                &out_view,
            )?;
            enc.finish()?;
            return Ok(merged_rows);
        }

        let max_k = patch_dim.max(hidden).max(inter).max(merger_width);
        let max_rows = rows.max(merged_rows);
        let hidden_bytes = rows * hidden * size_of::<f32>();
        let inter_bytes = rows * inter * size_of::<f32>();
        let merger_bytes = merged_rows * merger_width * size_of::<f32>();
        let act_bytes =
            max_rows.next_multiple_of(64) * max_k.next_multiple_of(64) * size_of::<u16>();
        let rs_bytes = max_rows * max_k.div_ceil(64).max(1) * size_of::<f32>();

        let alloc_cnt = &mut arena.allocation_count;
        let patch_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.patch_buf,
            alloc_cnt,
            device,
            rows * patch_dim * size_of::<f32>(),
        )?;
        patch_buf.write_f32(patches)?;
        let pos_embed_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.pos_embed_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        pos_embed_buf.write_f32(&arena.pos_embed_host)?;
        let pos_coord_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.pos_coord_buf,
            alloc_cnt,
            device,
            rows * 2 * size_of::<u32>(),
        )?;
        pos_coord_buf.write_u32(&arena.pos_coord_host)?;

        let x_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.x_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let norm_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.norm_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let q_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.q_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let k_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.k_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let v_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.v_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let q_rot_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.q_rot_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let k_rot_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.k_rot_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let attn_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.attn_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let proj_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.proj_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let fc1_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.fc1_buf,
            alloc_cnt,
            device,
            inter_bytes,
        )?;
        let fc1_act_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.fc1_act_buf,
            alloc_cnt,
            device,
            inter_bytes,
        )?;
        let fc2_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.fc2_buf,
            alloc_cnt,
            device,
            hidden_bytes,
        )?;
        let m_fc1_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.m_fc1_buf,
            alloc_cnt,
            device,
            merger_bytes,
        )?;
        let m_fc1_act_buf = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.m_fc1_act_buf,
            alloc_cnt,
            device,
            merger_bytes,
        )?;
        let act_scratch = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.act_scratch,
            alloc_cnt,
            device,
            act_bytes,
        )?;
        let rs_scratch = Qwen4VisionScratchArena::ensure_slot(
            &mut arena.rs_scratch,
            alloc_cnt,
            device,
            rs_bytes,
        )?;

        let norm_shape = VisionNormShape::new(rows, hidden)?;
        let hidden_bias = VisionBiasShape::new(rows, hidden)?;
        let inter_bias = VisionBiasShape::new(rows, inter)?;
        let rope_shape = VisionRopeShape::new(rows, heads, head_dim)?;
        let attn_shape = VisionAttentionShape::new(rows, heads, head_dim, segments)?;
        let m_fc1_bias = VisionBiasShape::new(merged_rows, merger_width)?;
        let m_fc2_bias = VisionBiasShape::new(merged_rows, out_hidden)?;

        let enc = device.encode()?;
        // 1. Patch embed + bias + interpolated pos_embed
        encode_gpu_linear(
            &enc,
            rows,
            &self.patch_weight,
            patch_buf,
            x_buf,
            Some(&*act_scratch),
            Some(&*rs_scratch),
        )?;
        encode_vision_bias(&enc, hidden_bias, x_buf, &self.patch_bias, x_buf)?;
        encode_add_f32(&enc, x_buf, pos_embed_buf, x_buf, rows * hidden)?;

        // 2. ViT blocks
        for block in &self.blocks {
            encode_vision_layer_norm(
                &enc,
                norm_shape,
                x_buf,
                &block.norm1_weight,
                &block.norm1_bias,
                norm_buf,
                self.norm_eps,
            )?;

            for (w, b, dst) in [
                (&block.q_weight, &block.q_bias, &*q_buf),
                (&block.k_weight, &block.k_bias, &*k_buf),
                (&block.v_weight, &block.v_bias, &*v_buf),
            ] {
                encode_gpu_linear(
                    &enc,
                    rows,
                    w,
                    norm_buf,
                    dst,
                    Some(&*act_scratch),
                    Some(&*rs_scratch),
                )?;
                encode_vision_bias(&enc, hidden_bias, dst, b, dst)?;
            }

            encode_vision_axial_rope(&enc, rope_shape, q_buf, pos_coord_buf, q_rot_buf)?;
            encode_vision_axial_rope(&enc, rope_shape, k_buf, pos_coord_buf, k_rot_buf)?;
            encode_vision_segment_attention(
                &enc,
                attn_shape,
                q_rot_buf,
                k_rot_buf,
                v_buf,
                &cu_seqlens,
                attn_buf,
            )?;

            encode_gpu_linear(
                &enc,
                rows,
                &block.proj_weight,
                attn_buf,
                proj_buf,
                Some(&*act_scratch),
                Some(&*rs_scratch),
            )?;
            encode_vision_bias(&enc, hidden_bias, proj_buf, &block.proj_bias, proj_buf)?;
            encode_add_f32(&enc, x_buf, proj_buf, x_buf, rows * hidden)?;

            encode_vision_layer_norm(
                &enc,
                norm_shape,
                x_buf,
                &block.norm2_weight,
                &block.norm2_bias,
                norm_buf,
                self.norm_eps,
            )?;
            encode_gpu_linear(
                &enc,
                rows,
                &block.fc1_weight,
                norm_buf,
                fc1_buf,
                Some(&*act_scratch),
                Some(&*rs_scratch),
            )?;
            encode_vision_bias(&enc, inter_bias, fc1_buf, &block.fc1_bias, fc1_buf)?;
            encode_vision_gelu(
                &enc,
                VISION_GELU_TANH_KERNEL,
                rows * inter,
                fc1_buf,
                fc1_act_buf,
            )?;
            encode_gpu_linear(
                &enc,
                rows,
                &block.fc2_weight,
                fc1_act_buf,
                fc2_buf,
                Some(&*act_scratch),
                Some(&*rs_scratch),
            )?;
            encode_vision_bias(&enc, hidden_bias, fc2_buf, &block.fc2_bias, fc2_buf)?;
            encode_add_f32(&enc, x_buf, fc2_buf, x_buf, rows * hidden)?;
        }

        // 3. Spatial 2x2 merger
        encode_vision_layer_norm(
            &enc,
            norm_shape,
            x_buf,
            &self.merger_norm_weight,
            &self.merger_norm_bias,
            norm_buf,
            self.norm_eps,
        )?;
        encode_gpu_linear(
            &enc,
            merged_rows,
            &self.merger_fc1_weight,
            norm_buf,
            m_fc1_buf,
            Some(&*act_scratch),
            Some(&*rs_scratch),
        )?;
        encode_vision_bias(
            &enc,
            m_fc1_bias,
            m_fc1_buf,
            &self.merger_fc1_bias,
            m_fc1_buf,
        )?;
        encode_vision_gelu(
            &enc,
            VISION_GELU_EXACT_KERNEL,
            merged_rows * merger_width,
            m_fc1_buf,
            m_fc1_act_buf,
        )?;
        encode_gpu_linear(
            &enc,
            merged_rows,
            &self.merger_fc2_weight,
            m_fc1_act_buf,
            &out_view,
            Some(&*act_scratch),
            Some(&*rs_scratch),
        )?;
        encode_vision_bias(
            &enc,
            m_fc2_bias,
            &out_view,
            &self.merger_fc2_bias,
            &out_view,
        )?;
        enc.finish()?;

        Ok(merged_rows)
    }

    /// Encode `patches` on Metal GPU using reusable `arena` scratch and return a
    /// tight owned GPU [`Buffer`] containing `[total_merged_rows, out_hidden_size]`
    /// FP32 features (`total_merged_rows * out_hidden_size * 4` bytes), ready for
    /// zero-copy publication into `VisualEngineCache` and `GpuVisionSpan`.
    pub fn encode_patches_to_buffer_with_arena(
        &self,
        device: &Device,
        arena: &mut Qwen4VisionScratchArena,
        patches: &[f32],
        grids: &[VisionGrid],
    ) -> Result<(Buffer, usize), Qwen4VisionError> {
        let context = "Qwen4VisionTower::encode_patches_to_buffer_with_arena";
        let (_, _, merged_rows) = self.validate_patch_inputs(context, patches, grids)?;
        let out_bytes = merged_rows
            .checked_mul(self.config.out_hidden_size)
            .and_then(|elems| elems.checked_mul(size_of::<f32>()))
            .ok_or_else(|| Qwen4VisionError::InvalidShape {
                context,
                detail: "output buffer byte size overflow".to_owned(),
            })?;
        let out_buf = device.buffer(out_bytes)?;
        self.encode_patches_into_with_arena(device, arena, patches, grids, &out_buf, 0)?;
        Ok((out_buf, merged_rows))
    }

    /// Run the full vision tower on Metal GPU for `patches` (`[total_patch_rows, patch_dim]`),
    /// returning `[total_merged_rows, out_hidden_size]`.
    pub fn encode_patches(
        &self,
        device: &Device,
        patches: &[f32],
        grids: &[VisionGrid],
    ) -> Result<Vec<f32>, Qwen4VisionError> {
        let mut arena = Qwen4VisionScratchArena::new();
        let (out_buf, merged_rows) =
            self.encode_patches_to_buffer_with_arena(device, &mut arena, patches, grids)?;
        Ok(read_buffer_f32(
            &out_buf,
            merged_rows * self.config.out_hidden_size,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_vision_resident_bytes(
    patch_weight: &GpuLinearWeight,
    patch_bias: &Buffer,
    blocks: &[VisionBlockGpuWeights],
    merger_norm_weight: &Buffer,
    merger_norm_bias: &Buffer,
    merger_fc1_weight: &GpuLinearWeight,
    merger_fc1_bias: &Buffer,
    merger_fc2_weight: &GpuLinearWeight,
    merger_fc2_bias: &Buffer,
) -> usize {
    let w_bytes = |w: &GpuLinearWeight| bf16_weight_buffer(w).map_or(0, Buffer::len);
    let mut total = w_bytes(patch_weight)
        + patch_bias.len()
        + merger_norm_weight.len()
        + merger_norm_bias.len()
        + w_bytes(merger_fc1_weight)
        + merger_fc1_bias.len()
        + w_bytes(merger_fc2_weight)
        + merger_fc2_bias.len();
    for b in blocks {
        total += b.norm1_weight.len()
            + b.norm1_bias.len()
            + b.qkv_weight.len()
            + b.qkv_bias.len()
            + w_bytes(&b.proj_weight)
            + b.proj_bias.len()
            + b.norm2_weight.len()
            + b.norm2_bias.len()
            + w_bytes(&b.fc1_weight)
            + b.fc1_bias.len()
            + w_bytes(&b.fc2_weight)
            + b.fc2_bias.len();
    }
    total
}

fn require_mmproj_tensor<'a>(
    file: &'a GgufFile,
    name: &str,
    expected_dims: &[u64],
) -> Result<&'a GgufTensorInfo, Qwen4VisionError> {
    let info = file
        .tensor(name)
        .ok_or_else(|| Qwen4WeightError::MissingTensor {
            name: name.to_owned(),
        })?;
    if info.dims.as_slice() != expected_dims {
        return Err(Qwen4VisionError::InvalidShape {
            context: "mmproj_tensor",
            detail: format!(
                "tensor '{name}' dims {:?} != expected {expected_dims:?}",
                info.dims
            ),
        });
    }
    Ok(info)
}

fn gguf_tensor_slice<'a>(
    shard_bytes: &'a [u8],
    info: &GgufTensorInfo,
) -> Result<&'a [u8], Qwen4VisionError> {
    let start = usize::try_from(info.data_offset).map_err(|_| Qwen4VisionError::InvalidShape {
        context: "gguf_tensor_slice",
        detail: format!("tensor '{}' offset overflows usize", info.name),
    })?;
    let len = usize::try_from(info.byte_len).map_err(|_| Qwen4VisionError::InvalidShape {
        context: "gguf_tensor_slice",
        detail: format!("tensor '{}' byte_len overflows usize", info.name),
    })?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "gguf_tensor_slice",
            detail: format!("tensor '{}' end offset overflows usize", info.name),
        })?;
    shard_bytes
        .get(start..end)
        .ok_or_else(|| Qwen4VisionError::InvalidShape {
            context: "gguf_tensor_slice",
            detail: format!(
                "tensor '{}' span [{start}, {end}) exceeds file length {}",
                info.name,
                shard_bytes.len()
            ),
        })
}

fn read_gguf_tensor_f32(
    shard_bytes: &[u8],
    info: &GgufTensorInfo,
) -> Result<Vec<f32>, Qwen4VisionError> {
    let raw = gguf_tensor_slice(shard_bytes, info)?;
    match info.ggml_type {
        GgmlType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(Qwen4VisionError::InvalidShape {
                    context: "read_gguf_tensor_f32",
                    detail: format!(
                        "F32 tensor '{}' byte length {} not divisible by 4",
                        info.name,
                        raw.len()
                    ),
                });
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for &chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        }
        GgmlType::Bf16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Qwen4VisionError::InvalidShape {
                    context: "read_gguf_tensor_f32",
                    detail: format!(
                        "BF16 tensor '{}' byte length {} not divisible by 2",
                        info.name,
                        raw.len()
                    ),
                });
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Qwen4VisionError::InvalidShape {
                    context: "read_gguf_tensor_f32",
                    detail: format!(
                        "F16 tensor '{}' byte length {} not divisible by 2",
                        info.name,
                        raw.len()
                    ),
                });
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes(chunk)));
            }
            Ok(out)
        }
        other => Err(Qwen4VisionError::Gguf(GgufError::UnsupportedKernelType {
            tensor: info.name.clone(),
            ggml_type: other,
        })),
    }
}

fn read_gguf_tensor_bf16_bytes(
    shard_bytes: &[u8],
    info: &GgufTensorInfo,
) -> Result<Vec<u8>, Qwen4VisionError> {
    let raw = gguf_tensor_slice(shard_bytes, info)?;
    match info.ggml_type {
        GgmlType::Bf16 => Ok(raw.to_vec()),
        GgmlType::F32 | GgmlType::F16 => {
            let vals = read_gguf_tensor_f32(shard_bytes, info)?;
            Ok(f32_slice_to_bf16_bytes(&vals))
        }
        other => Err(Qwen4VisionError::Gguf(GgufError::UnsupportedKernelType {
            tensor: info.name.clone(),
            ggml_type: other,
        })),
    }
}

/// Round every element to BF16 and back to F32 for exact BF16-weight parity fixtures.
#[cfg(test)]
fn round_to_bf16(vals: &[f32]) -> Vec<f32> {
    vals.iter()
        .map(|&v| crate::weights::bf16_to_f32(f32_to_bf16_rne(v)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn tiny_vision_config() -> Qwen4VisionConfig {
        Qwen4VisionConfig {
            model_type: "qwen4_moe_vision".to_owned(),
            depth: 2,
            hidden_size: 64,
            num_heads: 4,
            intermediate_size: 128,
            out_hidden_size: 32,
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            in_channels: 3,
            num_position_embeddings: 16, // 4x4 grid
            hidden_act: "gelu_pytorch_tanh".to_owned(),
            rope_theta: 10_000.0,
        }
    }

    fn tiny_vision_weights(cfg: &Qwen4VisionConfig) -> Qwen4VisionCpuWeights {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let patch_dim = cfg.patch_dim().unwrap();
        let merge_w = cfg.spatial_merge_size * cfg.spatial_merge_size * h;

        let blocks = (0..cfg.depth)
            .map(|i| {
                let s = 800 + (i as u64) * 20;
                VisionBlockCpuWeights {
                    norm1_weight: det_vec(h, s + 1, 0.2)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    norm1_bias: det_vec(h, s + 2, 0.05),
                    qkv_weight: round_to_bf16(&det_vec(3 * h * h, s + 3, 0.12)),
                    qkv_bias: det_vec(3 * h, s + 4, 0.05),
                    proj_weight: round_to_bf16(&det_vec(h * h, s + 5, 0.12)),
                    proj_bias: det_vec(h, s + 6, 0.05),
                    norm2_weight: det_vec(h, s + 7, 0.2)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    norm2_bias: det_vec(h, s + 8, 0.05),
                    fc1_weight: round_to_bf16(&det_vec(inter * h, s + 9, 0.12)),
                    fc1_bias: det_vec(inter, s + 10, 0.05),
                    fc2_weight: round_to_bf16(&det_vec(h * inter, s + 11, 0.12)),
                    fc2_bias: det_vec(h, s + 12, 0.05),
                }
            })
            .collect();

        Qwen4VisionCpuWeights {
            patch_weight: round_to_bf16(&det_vec(h * patch_dim, 780, 0.15)),
            patch_bias: det_vec(h, 781, 0.05),
            pos_embed: det_vec(cfg.num_position_embeddings * h, 782, 0.1),
            blocks,
            merger_norm_weight: det_vec(h, 783, 0.2).into_iter().map(|v| 1.0 + v).collect(),
            merger_norm_bias: det_vec(h, 784, 0.05),
            merger_fc1_weight: round_to_bf16(&det_vec(merge_w * merge_w, 785, 0.1)),
            merger_fc1_bias: det_vec(merge_w, 786, 0.05),
            merger_fc2_weight: round_to_bf16(&det_vec(cfg.out_hidden_size * merge_w, 787, 0.1)),
            merger_fc2_bias: det_vec(cfg.out_hidden_size, 788, 0.05),
        }
    }

    #[test]
    fn normalize_patch_embed_accepts_nchw_nhwc_and_2d() {
        let cfg = tiny_vision_config();
        let o = cfg.hidden_size;
        let c = cfg.in_channels;
        let t = cfg.temporal_patch_size;
        let h = cfg.patch_size;
        let w = cfg.patch_size;

        let mut nchw_bytes = vec![0u8; o * c * t * h * w * 2];
        let mut nhwc_bytes = vec![0u8; o * c * t * h * w * 2];
        for oi in 0..o {
            for ci in 0..c {
                for ti in 0..t {
                    for hi in 0..h {
                        for wi in 0..w {
                            let val = f32_to_bf16_rne(
                                ((oi * 31 + ci * 17 + ti * 7 + hi * 3 + wi) % 101) as f32 * 0.01,
                            );
                            let dst_nchw = ((((oi * c + ci) * t + ti) * h + hi) * w + wi) * 2;
                            let dst_nhwc = ((((oi * t + ti) * h + hi) * w + wi) * c + ci) * 2;
                            nchw_bytes[dst_nchw..dst_nchw + 2].copy_from_slice(&val.to_le_bytes());
                            nhwc_bytes[dst_nhwc..dst_nhwc + 2].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                }
            }
        }

        let norm_nchw = normalize_patch_embed_weight(&cfg, &[o, c, t, h, w], &nchw_bytes).unwrap();
        let norm_nhwc = normalize_patch_embed_weight(&cfg, &[o, t, h, w, c], &nhwc_bytes).unwrap();
        let norm_2d = normalize_patch_embed_weight(&cfg, &[o, c * t * h * w], &nchw_bytes).unwrap();
        assert_eq!(norm_nchw, norm_nhwc);
        assert_eq!(norm_nchw, norm_2d);
    }

    #[test]
    fn cpu_vision_forward_is_deterministic_and_isolates_segments() {
        let cfg = tiny_vision_config();
        let weights = tiny_vision_weights(&cfg);
        let g0 = VisionGrid::new(1, 4, 4, cfg.spatial_merge_size).unwrap();
        let g1 = VisionGrid::new(1, 2, 4, cfg.spatial_merge_size).unwrap();
        let patch_dim = cfg.patch_dim().unwrap();

        let p0 = det_vec(g0.patch_rows() * patch_dim, 901, 0.5);
        let p1 = det_vec(g1.patch_rows() * patch_dim, 902, 0.5);
        let mut combined = p0.clone();
        combined.extend_from_slice(&p1);

        let out_combined = vision_forward_cpu(&cfg, &weights, &combined, &[g0, g1]).unwrap();
        let out_0 = vision_forward_cpu(&cfg, &weights, &p0, &[g0]).unwrap();
        let out_1 = vision_forward_cpu(&cfg, &weights, &p1, &[g1]).unwrap();

        let n0 = g0.merged_rows(cfg.spatial_merge_size) * cfg.out_hidden_size;
        let n1 = g1.merged_rows(cfg.spatial_merge_size) * cfg.out_hidden_size;
        assert_eq!(out_combined.len(), n0 + n1);
        assert!(max_abs_diff(&out_combined[..n0], &out_0) < 1e-6);
        assert!(max_abs_diff(&out_combined[n0..], &out_1) < 1e-6);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_synthetic_tiny_vit() {
        let probe = Device::open(&[]).expect("open metal device");
        let tier = HardwareTier::from_device(&probe);
        let device = Device::open(&required_vision_kernels(tier)).expect("open vision device");

        let cfg = tiny_vision_config();
        let weights = tiny_vision_weights(&cfg);
        let grids = [
            VisionGrid::new(2, 2, 4, cfg.spatial_merge_size).unwrap(),
            VisionGrid::new(1, 4, 2, cfg.spatial_merge_size).unwrap(),
        ];
        let total_rows: usize = grids.iter().map(|g| g.patch_rows()).sum();
        let patches = det_vec(total_rows * cfg.patch_dim().unwrap(), 950, 0.5);

        let cpu_out = vision_forward_cpu(&cfg, &weights, &patches, &grids).unwrap();
        let tower = Qwen4VisionTower::from_cpu_weights(&device, cfg, &weights).unwrap();
        let gpu_out = tower.encode_patches(&device, &patches, &grids).unwrap();

        let diff = max_abs_diff(&gpu_out, &cpu_out);
        assert!(diff < 1e-2, "tiny ViT CPU vs GPU max_abs_diff = {diff}");
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn vision_scratch_arena_zero_alloc_reuse_and_output_buffer_isolation() {
        let probe = Device::open(&[]).expect("open metal device");
        let tier = HardwareTier::from_device(&probe);
        let device = Device::open(&required_vision_kernels(tier)).expect("open vision device");

        let cfg = tiny_vision_config();
        let weights = tiny_vision_weights(&cfg);
        let patch_dim = cfg.patch_dim().unwrap();
        let out_hidden = cfg.out_hidden_size;
        let tower = Qwen4VisionTower::from_cpu_weights(&device, cfg.clone(), &weights).unwrap();

        let grid_large = VisionGrid::new(1, 4, 4, cfg.spatial_merge_size).unwrap();
        let grid_small = VisionGrid::new(1, 2, 2, cfg.spatial_merge_size).unwrap();
        let grid_medium = VisionGrid::new(1, 2, 4, cfg.spatial_merge_size).unwrap();

        let p_large_a = det_vec(grid_large.patch_rows() * patch_dim, 1201, 0.5);
        let p_small = det_vec(grid_small.patch_rows() * patch_dim, 1202, 0.5);
        let p_medium = det_vec(grid_medium.patch_rows() * patch_dim, 1203, 0.5);
        let p_large_b = det_vec(grid_large.patch_rows() * patch_dim, 1204, 0.5);

        let ref_large_a = tower
            .encode_patches(&device, &p_large_a, &[grid_large])
            .unwrap();
        let ref_small = tower
            .encode_patches(&device, &p_small, &[grid_small])
            .unwrap();
        let ref_medium = tower
            .encode_patches(&device, &p_medium, &[grid_medium])
            .unwrap();
        let ref_large_b = tower
            .encode_patches(&device, &p_large_b, &[grid_large])
            .unwrap();

        let mut arena = Qwen4VisionScratchArena::new();
        assert_eq!(arena.allocation_count(), 0);
        assert_eq!(arena.resident_bytes(), 0);

        let (buf_large_a, rows_large_a) = tower
            .encode_patches_to_buffer_with_arena(&device, &mut arena, &p_large_a, &[grid_large])
            .unwrap();
        assert_eq!(rows_large_a, grid_large.merged_rows(cfg.spatial_merge_size));
        assert!(arena.allocation_count() > 0);
        let warmed_bytes = arena.resident_bytes();
        assert!(warmed_bytes > 0);

        arena.reset_allocation_count();
        assert_eq!(arena.allocation_count(), 0);

        let (buf_small, rows_small) = tower
            .encode_patches_to_buffer_with_arena(&device, &mut arena, &p_small, &[grid_small])
            .unwrap();
        assert_eq!(rows_small, grid_small.merged_rows(cfg.spatial_merge_size));
        assert_eq!(arena.allocation_count(), 0, "small image must reuse arena");

        let (buf_medium, rows_medium) = tower
            .encode_patches_to_buffer_with_arena(&device, &mut arena, &p_medium, &[grid_medium])
            .unwrap();
        assert_eq!(rows_medium, grid_medium.merged_rows(cfg.spatial_merge_size));
        assert_eq!(arena.allocation_count(), 0, "medium image must reuse arena");

        let (buf_large_b, rows_large_b) = tower
            .encode_patches_to_buffer_with_arena(&device, &mut arena, &p_large_b, &[grid_large])
            .unwrap();
        assert_eq!(rows_large_b, grid_large.merged_rows(cfg.spatial_merge_size));
        assert_eq!(
            arena.allocation_count(),
            0,
            "second large image must reuse arena"
        );
        assert_eq!(arena.resident_bytes(), warmed_bytes);

        // Verify all 4 retained output buffers remain isolated and bit-identical to standalone runs.
        assert_eq!(
            max_abs_diff(
                &read_buffer_f32(&buf_large_a, rows_large_a * out_hidden).unwrap(),
                &ref_large_a
            ),
            0.0
        );
        assert_eq!(
            max_abs_diff(
                &read_buffer_f32(&buf_small, rows_small * out_hidden).unwrap(),
                &ref_small
            ),
            0.0
        );
        assert_eq!(
            max_abs_diff(
                &read_buffer_f32(&buf_medium, rows_medium * out_hidden).unwrap(),
                &ref_medium
            ),
            0.0
        );
        assert_eq!(
            max_abs_diff(
                &read_buffer_f32(&buf_large_b, rows_large_b * out_hidden).unwrap(),
                &ref_large_b
            ),
            0.0
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_metal4_fused_vit_d64_and_d72_multi_image_parity_and_zero_alloc() {
        let probe = Device::open(&[]).expect("open metal device");
        let tier = HardwareTier::from_device(&probe);
        let device = Device::open(&required_vision_kernels(tier)).expect("open vision device");

        for &head_dim in &[64usize, 72usize] {
            let cfg = Qwen4VisionConfig {
                model_type: "qwen4_moe_vision".to_owned(),
                depth: 2,
                hidden_size: 2 * head_dim,
                num_heads: 2,
                intermediate_size: 4 * head_dim,
                out_hidden_size: 64,
                patch_size: 4,
                temporal_patch_size: 2,
                spatial_merge_size: 2,
                in_channels: 3,
                num_position_embeddings: 16,
                hidden_act: "gelu_pytorch_tanh".to_owned(),
                rope_theta: 10_000.0,
            };
            let weights = tiny_vision_weights(&cfg);
            let patch_dim = cfg.patch_dim().unwrap();
            let out_hidden = cfg.out_hidden_size;
            let tower = Qwen4VisionTower::from_cpu_weights(&device, cfg.clone(), &weights).unwrap();

            // 1. Multi-image batch with `merged_rows == 64` (multiple of 64) + 3 segments.
            let grids_aligned = [
                VisionGrid::new(1, 8, 16, cfg.spatial_merge_size).unwrap(),
                VisionGrid::new(1, 8, 8, cfg.spatial_merge_size).unwrap(),
                VisionGrid::new(1, 8, 8, cfg.spatial_merge_size).unwrap(),
            ];
            let rows_aligned: usize = grids_aligned.iter().map(|g| g.patch_rows()).sum();
            let merged_aligned: usize = grids_aligned
                .iter()
                .map(|g| g.merged_rows(cfg.spatial_merge_size))
                .sum();
            assert_eq!(merged_aligned, 64);
            let patches_aligned = det_vec(rows_aligned * patch_dim, 2100 + head_dim as u64, 0.45);
            let cpu_aligned =
                vision_forward_cpu(&cfg, &weights, &patches_aligned, &grids_aligned).unwrap();

            let mut arena = Qwen4VisionScratchArena::new();
            let (gpu_aligned_buf, n_aligned) = tower
                .encode_patches_to_buffer_with_arena(
                    &device,
                    &mut arena,
                    &patches_aligned,
                    &grids_aligned,
                )
                .unwrap();
            assert_eq!(n_aligned, merged_aligned);
            let gpu_aligned = read_buffer_f32(&gpu_aligned_buf, n_aligned * out_hidden).unwrap();
            let diff_aligned = max_abs_diff(&gpu_aligned, &cpu_aligned);
            let max_ref_aligned = cpu_aligned.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let cos_aligned = {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&a, &b) in gpu_aligned.iter().zip(&cpu_aligned) {
                    dot += f64::from(a) * f64::from(b);
                    na += f64::from(a) * f64::from(a);
                    nb += f64::from(b) * f64::from(b);
                }
                dot / (na.sqrt() * nb.sqrt())
            };
            assert!(
                cos_aligned >= 0.9999 && diff_aligned <= (max_ref_aligned * 0.015).max(1e-2),
                "Metal 4 fused ViT d={head_dim} aligned (64 merged) CPU vs GPU: diff={diff_aligned}, max_ref={max_ref_aligned}, cos={cos_aligned}"
            );

            // Reset allocation count after warming on the largest batch (`256` patch rows, `3` segments).
            arena.reset_allocation_count();

            // 2. Multi-image batch with `merged_rows == 24` (`!merged_rows.is_multiple_of(64)`).
            let grids_unaligned = [
                VisionGrid::new(1, 8, 8, cfg.spatial_merge_size).unwrap(),
                VisionGrid::new(1, 4, 8, cfg.spatial_merge_size).unwrap(),
            ];
            let p0 = det_vec(
                grids_unaligned[0].patch_rows() * patch_dim,
                2200 + head_dim as u64,
                0.45,
            );
            let p1 = det_vec(
                grids_unaligned[1].patch_rows() * patch_dim,
                2300 + head_dim as u64,
                0.45,
            );
            let mut patches_unaligned = p0.clone();
            patches_unaligned.extend_from_slice(&p1);
            let cpu_unaligned =
                vision_forward_cpu(&cfg, &weights, &patches_unaligned, &grids_unaligned).unwrap();

            let (gpu_unaligned_buf, n_unaligned) = tower
                .encode_patches_to_buffer_with_arena(
                    &device,
                    &mut arena,
                    &patches_unaligned,
                    &grids_unaligned,
                )
                .unwrap();
            assert_eq!(n_unaligned, 24);
            assert_eq!(
                arena.allocation_count(),
                0,
                "steady-state smaller unaligned batch must incur 0 arena allocations (d={head_dim})"
            );
            let gpu_unaligned =
                read_buffer_f32(&gpu_unaligned_buf, n_unaligned * out_hidden).unwrap();
            let diff_unaligned = max_abs_diff(&gpu_unaligned, &cpu_unaligned);
            let max_ref_unaligned = cpu_unaligned.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let cos_unaligned = {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&a, &b) in gpu_unaligned.iter().zip(&cpu_unaligned) {
                    dot += f64::from(a) * f64::from(b);
                    na += f64::from(a) * f64::from(a);
                    nb += f64::from(b) * f64::from(b);
                }
                dot / (na.sqrt() * nb.sqrt())
            };
            assert!(
                cos_unaligned >= 0.9999 && diff_unaligned <= (max_ref_unaligned * 0.015).max(1e-2),
                "Metal 4 fused ViT d={head_dim} unaligned (24 merged) CPU vs GPU: diff={diff_unaligned}, max_ref={max_ref_unaligned}, cos={cos_unaligned}"
            );

            // 3. Multi-image batched segments must isolate and match single-image GPU runs.
            let (gpu_s0_buf, n0) = tower
                .encode_patches_to_buffer_with_arena(
                    &device,
                    &mut arena,
                    &p0,
                    &[grids_unaligned[0]],
                )
                .unwrap();
            let (gpu_s1_buf, n1) = tower
                .encode_patches_to_buffer_with_arena(
                    &device,
                    &mut arena,
                    &p1,
                    &[grids_unaligned[1]],
                )
                .unwrap();
            assert_eq!(arena.allocation_count(), 0);
            let gpu_s0 = read_buffer_f32(&gpu_s0_buf, n0 * out_hidden).unwrap();
            let gpu_s1 = read_buffer_f32(&gpu_s1_buf, n1 * out_hidden).unwrap();
            let diff_s0 = max_abs_diff(&gpu_unaligned[..n0 * out_hidden], &gpu_s0);
            let diff_s1 = max_abs_diff(&gpu_unaligned[n0 * out_hidden..], &gpu_s1);
            assert!(
                diff_s0 <= 1e-4 && diff_s1 <= 1e-4,
                "multi-image segment isolation drift (d={head_dim}): seg0={diff_s0:.6e}, seg1={diff_s1:.6e}"
            );

            // 4. `clear()` releases all retained GPU scratch buffers cleanly.
            assert!(arena.resident_bytes() > 0);
            arena.clear();
            assert_eq!(arena.resident_bytes(), 0);
        }
    }

    #[test]
    fn interleave_mmproj_conv3d_asymmetric_c3_t2_prevents_channel_scrambling() {
        // Asymmetric (O = 5, C = 3, T = 2, H = 4, W = 4) ensures any (c, t) swap
        // or flat [O, T, C, H, W] concatenation is caught immediately.
        let o = 5usize;
        let c = 3usize;
        let t = 2usize;
        let p = 4usize;
        let mut expected_nchw = vec![0u8; o * c * t * p * p * 2];
        let mut t0_slab = vec![0u8; o * c * p * p * 2];
        let mut t1_slab = vec![0u8; o * c * p * p * 2];

        for oi in 0..o {
            for ci in 0..c {
                for ti in 0..t {
                    for hi in 0..p {
                        for wi in 0..p {
                            // Unique BF16 bit tag per (o, c, t, h, w)
                            let unique_val = ((oi * 1000 + ci * 100 + ti * 50 + hi * 4 + wi)
                                as f32)
                                * 0.001_953_125;
                            let bits = f32_to_bf16_rne(unique_val).to_le_bytes();
                            let dst_nchw = ((((oi * c + ci) * t + ti) * p + hi) * p + wi) * 2;
                            expected_nchw[dst_nchw..dst_nchw + 2].copy_from_slice(&bits);
                            let dst_slab = (((oi * c + ci) * p + hi) * p + wi) * 2;
                            if ti == 0 {
                                t0_slab[dst_slab..dst_slab + 2].copy_from_slice(&bits);
                            } else {
                                t1_slab[dst_slab..dst_slab + 2].copy_from_slice(&bits);
                            }
                        }
                    }
                }
            }
        }

        let interleaved = interleave_mmproj_conv3d_bf16(o, c, p, &t0_slab, &t1_slab).unwrap();
        assert_eq!(interleaved, expected_nchw);

        // Negative control: naive per-output [O, T, C, H, W] concatenation scrambles (c, t).
        let mut naive_otchw = vec![0u8; expected_nchw.len()];
        let chw_bytes = c * p * p * 2;
        for oi in 0..o {
            naive_otchw[oi * 2 * chw_bytes..oi * 2 * chw_bytes + chw_bytes]
                .copy_from_slice(&t0_slab[oi * chw_bytes..(oi + 1) * chw_bytes]);
            naive_otchw[oi * 2 * chw_bytes + chw_bytes..(oi + 1) * 2 * chw_bytes]
                .copy_from_slice(&t1_slab[oi * chw_bytes..(oi + 1) * chw_bytes]);
        }
        assert_ne!(interleaved, naive_otchw);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn mmproj_qwen3vl_merger_gguf_loads_f32_pos_embed_and_matches_cpu_forward() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TMP_ID: AtomicU64 = AtomicU64::new(0);

        fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        fn write_mmproj_gguf(
            path: &Path,
            cfg: &Qwen4VisionConfig,
            weights: &Qwen4VisionCpuWeights,
            projector_type: &str,
            deepstack_flags: Option<&[bool]>,
        ) {
            let h = cfg.hidden_size;
            let inter = cfg.intermediate_size;
            let p = cfg.patch_size;
            let c = cfg.in_channels;
            let merge_w = cfg.spatial_merge_size * cfg.spatial_merge_size * h;
            let out_h = cfg.out_hidden_size;
            let side = cfg.pos_grid_side();
            let image_size = (side * p) as u32;

            // Split Conv3D [O, C, 2, P, P] into t=0 and t=1 [O, C, P, P] slabs (GGML ne [P, P, C, O]).
            let hw = p * p;
            let mut t0_f32 = vec![0.0f32; h * c * hw];
            let mut t1_f32 = vec![0.0f32; h * c * hw];
            for oi in 0..h {
                for ci in 0..c {
                    let src_t0 = ((oi * c + ci) * 2) * hw;
                    let src_t1 = src_t0 + hw;
                    let dst = (oi * c + ci) * hw;
                    t0_f32[dst..dst + hw]
                        .copy_from_slice(&weights.patch_weight[src_t0..src_t0 + hw]);
                    t1_f32[dst..dst + hw]
                        .copy_from_slice(&weights.patch_weight[src_t1..src_t1 + hw]);
                }
            }

            // ggml_type: F32 = 0, BF16 = 30
            let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
                (
                    "v.patch_embd.weight".to_owned(),
                    vec![p as u64, p as u64, c as u64, h as u64],
                    30,
                    f32_slice_to_bf16_bytes(&t0_f32),
                ),
                (
                    "v.patch_embd.weight.1".to_owned(),
                    vec![p as u64, p as u64, c as u64, h as u64],
                    30,
                    f32_slice_to_bf16_bytes(&t1_f32),
                ),
                (
                    "v.patch_embd.bias".to_owned(),
                    vec![h as u64],
                    0,
                    f32_to_le_bytes(&weights.patch_bias),
                ),
                // Deliberately store `v.position_embd.weight` in `F32` (matches real mmproj!)
                (
                    "v.position_embd.weight".to_owned(),
                    vec![h as u64, cfg.num_position_embeddings as u64],
                    0,
                    f32_to_le_bytes(&weights.pos_embed),
                ),
            ];

            for (i, b) in weights.blocks.iter().enumerate() {
                let pfx = format!("v.blk.{i}");
                tensors.push((
                    format!("{pfx}.ln1.weight"),
                    vec![h as u64],
                    0,
                    f32_to_le_bytes(&b.norm1_weight),
                ));
                tensors.push((
                    format!("{pfx}.ln1.bias"),
                    vec![h as u64],
                    0,
                    f32_to_le_bytes(&b.norm1_bias),
                ));
                tensors.push((
                    format!("{pfx}.attn_qkv.weight"),
                    vec![h as u64, (3 * h) as u64],
                    30,
                    f32_slice_to_bf16_bytes(&b.qkv_weight),
                ));
                tensors.push((
                    format!("{pfx}.attn_qkv.bias"),
                    vec![(3 * h) as u64],
                    0,
                    f32_to_le_bytes(&b.qkv_bias),
                ));
                tensors.push((
                    format!("{pfx}.attn_out.weight"),
                    vec![h as u64, h as u64],
                    30,
                    f32_slice_to_bf16_bytes(&b.proj_weight),
                ));
                tensors.push((
                    format!("{pfx}.attn_out.bias"),
                    vec![h as u64],
                    0,
                    f32_to_le_bytes(&b.proj_bias),
                ));
                tensors.push((
                    format!("{pfx}.ln2.weight"),
                    vec![h as u64],
                    0,
                    f32_to_le_bytes(&b.norm2_weight),
                ));
                tensors.push((
                    format!("{pfx}.ln2.bias"),
                    vec![h as u64],
                    0,
                    f32_to_le_bytes(&b.norm2_bias),
                ));
                tensors.push((
                    format!("{pfx}.ffn_up.weight"),
                    vec![h as u64, inter as u64],
                    30,
                    f32_slice_to_bf16_bytes(&b.fc1_weight),
                ));
                tensors.push((
                    format!("{pfx}.ffn_up.bias"),
                    vec![inter as u64],
                    0,
                    f32_to_le_bytes(&b.fc1_bias),
                ));
                tensors.push((
                    format!("{pfx}.ffn_down.weight"),
                    vec![inter as u64, h as u64],
                    30,
                    f32_slice_to_bf16_bytes(&b.fc2_weight),
                ));
                tensors.push((
                    format!("{pfx}.ffn_down.bias"),
                    vec![h as u64],
                    0,
                    f32_to_le_bytes(&b.fc2_bias),
                ));
            }

            tensors.push((
                "v.post_ln.weight".to_owned(),
                vec![h as u64],
                0,
                f32_to_le_bytes(&weights.merger_norm_weight),
            ));
            tensors.push((
                "v.post_ln.bias".to_owned(),
                vec![h as u64],
                0,
                f32_to_le_bytes(&weights.merger_norm_bias),
            ));
            tensors.push((
                "mm.0.weight".to_owned(),
                vec![merge_w as u64, merge_w as u64],
                30,
                f32_slice_to_bf16_bytes(&weights.merger_fc1_weight),
            ));
            tensors.push((
                "mm.0.bias".to_owned(),
                vec![merge_w as u64],
                0,
                f32_to_le_bytes(&weights.merger_fc1_bias),
            ));
            tensors.push((
                "mm.2.weight".to_owned(),
                vec![merge_w as u64, out_h as u64],
                30,
                f32_slice_to_bf16_bytes(&weights.merger_fc2_weight),
            ));
            tensors.push((
                "mm.2.bias".to_owned(),
                vec![out_h as u64],
                0,
                f32_to_le_bytes(&weights.merger_fc2_bias),
            ));

            let kv_count = 15u64 + u64::from(deepstack_flags.is_some());
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            buf.extend_from_slice(&kv_count.to_le_bytes());

            let push_str_kv = |b: &mut Vec<u8>, k: &str, v: &str| {
                push_gguf_str(b, k);
                b.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(b, v);
            };
            let push_u32_kv = |b: &mut Vec<u8>, k: &str, v: u32| {
                push_gguf_str(b, k);
                b.extend_from_slice(&4u32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            };
            let push_f32_kv = |b: &mut Vec<u8>, k: &str, v: f32| {
                push_gguf_str(b, k);
                b.extend_from_slice(&6u32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            };
            let push_bool_kv = |b: &mut Vec<u8>, k: &str, v: bool| {
                push_gguf_str(b, k);
                b.extend_from_slice(&7u32.to_le_bytes());
                b.push(u8::from(v));
            };
            let push_f32_arr = |b: &mut Vec<u8>, k: &str, arr: &[f32]| {
                push_gguf_str(b, k);
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&6u32.to_le_bytes());
                b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &x in arr {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            };

            push_str_kv(&mut buf, "general.architecture", "clip");
            push_str_kv(&mut buf, "general.type", "mmproj");
            push_str_kv(&mut buf, "clip.projector_type", projector_type);
            push_bool_kv(&mut buf, "clip.has_vision_encoder", true);
            push_u32_kv(&mut buf, "clip.vision.embedding_length", h as u32);
            push_u32_kv(&mut buf, "clip.vision.block_count", cfg.depth as u32);
            push_u32_kv(
                &mut buf,
                "clip.vision.attention.head_count",
                cfg.num_heads as u32,
            );
            push_u32_kv(&mut buf, "clip.vision.feed_forward_length", inter as u32);
            push_u32_kv(&mut buf, "clip.vision.patch_size", p as u32);
            push_u32_kv(&mut buf, "clip.vision.image_size", image_size);
            push_f32_arr(&mut buf, "clip.vision.image_mean", &[0.5, 0.5, 0.5]);
            push_f32_arr(&mut buf, "clip.vision.image_std", &[0.5, 0.5, 0.5]);
            push_f32_kv(
                &mut buf,
                "clip.vision.attention.layer_norm_epsilon",
                VISION_NORM_EPS,
            );
            push_u32_kv(
                &mut buf,
                "clip.vision.spatial_merge_size",
                cfg.spatial_merge_size as u32,
            );
            push_u32_kv(&mut buf, "clip.vision.projection_dim", out_h as u32);
            if let Some(flags) = deepstack_flags {
                push_gguf_str(&mut buf, "clip.vision.is_deepstack_layers");
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.extend_from_slice(&(flags.len() as u64).to_le_bytes());
                for &fl in flags {
                    buf.push(u8::from(fl));
                }
            }

            let mut rel_off = 0u64;
            let mut offsets = Vec::with_capacity(tensors.len());
            for (name, dims, gtype, data) in &tensors {
                push_gguf_str(&mut buf, name);
                buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    buf.extend_from_slice(&d.to_le_bytes());
                }
                buf.extend_from_slice(&gtype.to_le_bytes());
                buf.extend_from_slice(&rel_off.to_le_bytes());
                offsets.push(rel_off);
                rel_off += (data.len() as u64).next_multiple_of(32);
            }

            let hdr_pad = (32 - (buf.len() % 32)) % 32;
            buf.resize(buf.len() + hdr_pad, 0);
            let data_base = buf.len();
            buf.resize(data_base + rel_off as usize, 0);
            for ((_, _, _, data), off) in tensors.iter().zip(offsets) {
                let dst = data_base + off as usize;
                buf[dst..dst + data.len()].copy_from_slice(data);
            }
            std::fs::write(path, buf).unwrap();
        }

        let probe = Device::open(&[]).expect("open metal device");
        let tier = HardwareTier::from_device(&probe);
        let device = Device::open(&required_vision_kernels(tier)).expect("open vision device");

        let cfg = tiny_vision_config();
        let mut weights = tiny_vision_weights(&cfg);
        // Inject sub-BF16 F32 precision in `pos_embed` to prove lossless F32 loading.
        weights.pos_embed[0] = 0.123_456_79;
        weights.pos_embed[1] = -0.987_654_3;

        let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("qwen4-mmproj-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mmproj_path = dir.join("mmproj-qwen4-bf16.gguf");

        write_mmproj_gguf(
            &mmproj_path,
            &cfg,
            &weights,
            QWEN3VL_MERGER_PROJECTOR_TYPE,
            Some(&[false, false]),
        );

        let tower =
            Qwen4VisionTower::from_mmproj_gguf(&device, &mmproj_path, Some(cfg.out_hidden_size))
                .expect("load qwen3vl_merger mmproj GGUF");
        assert_eq!(tower.config().depth, cfg.depth);
        assert_eq!(tower.config().hidden_size, cfg.hidden_size);
        assert_eq!(tower.config().out_hidden_size, cfg.out_hidden_size);
        assert_eq!(tower.config().temporal_patch_size, 2);
        assert_eq!(tower.config().spatial_merge_size, 2);
        assert!(tower.resident_weight_bytes() > 0);
        // Lossless F32 `v.position_embd.weight` check (0 ULP vs F32 source!)
        assert_eq!(tower.pos_embed()[0].to_bits(), 0.123_456_79f32.to_bits());
        assert_eq!(tower.pos_embed()[1].to_bits(), (-0.987_654_3f32).to_bits());

        let grids = [VisionGrid::new(1, 4, 4, cfg.spatial_merge_size).unwrap()];
        let patches = det_vec(grids[0].patch_rows() * cfg.patch_dim().unwrap(), 3100, 0.5);
        let cpu_out = vision_forward_cpu(&cfg, &weights, &patches, &grids).unwrap();
        let gpu_out = tower.encode_patches(&device, &patches, &grids).unwrap();
        let diff = max_abs_diff(&gpu_out, &cpu_out);
        assert!(
            diff < 1e-2,
            "mmproj qwen3vl_merger GPU vs CPU max_abs_diff = {diff}"
        );

        // Negative controls: mismatched out_hidden_size, wrong projector_type, non-empty deepstack.
        assert!(Qwen4VisionTower::from_mmproj_gguf(&device, &mmproj_path, Some(9999)).is_err());

        let bad_proj = dir.join("mmproj-bad-proj.gguf");
        write_mmproj_gguf(&bad_proj, &cfg, &weights, "deepseek41v", None);
        assert!(Qwen4VisionTower::from_mmproj_gguf(&device, &bad_proj, None).is_err());

        let bad_ds = dir.join("mmproj-bad-deepstack.gguf");
        write_mmproj_gguf(
            &bad_ds,
            &cfg,
            &weights,
            QWEN3VL_MERGER_PROJECTOR_TYPE,
            Some(&[false, true]),
        );
        assert!(Qwen4VisionTower::from_mmproj_gguf(&device, &bad_ds, None).is_err());

        // Negative control: overflowing `clip.vision.spatial_merge_size` returns typed error.
        let bad_merge = dir.join("mmproj-bad-merge-overflow.gguf");
        {
            // Patch the valid mmproj file's `clip.vision.spatial_merge_size` KV from U32(2)
            // to U64(1 << 32) so `spatial_merge_size * spatial_merge_size` overflows `usize`.
            let valid_bytes = std::fs::read(&mmproj_path).unwrap();
            let key = b"clip.vision.spatial_merge_size";
            let key_pos = valid_bytes
                .windows(key.len())
                .position(|w| w == key)
                .expect("locate spatial_merge_size key");
            let val_type_pos = key_pos + key.len();
            // Original layout: key bytes, u32(4 = U32), u32(2).
            // Replace with u32(10 = U64), u64(1 << 32) (4 extra bytes, adjust data alignment if needed).
            let mut bad_bytes = Vec::with_capacity(valid_bytes.len() + 32);
            bad_bytes.extend_from_slice(&valid_bytes[..val_type_pos]);
            bad_bytes.extend_from_slice(&10u32.to_le_bytes());
            bad_bytes.extend_from_slice(&(1u64 << 32).to_le_bytes());
            bad_bytes.extend_from_slice(&valid_bytes[val_type_pos + 8..]);
            std::fs::write(&bad_merge, &bad_bytes).unwrap();
        }
        assert!(
            matches!(
                Qwen4VisionTower::from_mmproj_gguf(&device, &bad_merge, None),
                Err(Qwen4VisionError::InvalidShape { ref detail, .. }) if detail.contains("overflow")
            ),
            "overflowing spatial_merge_size must fail with InvalidShape overflow"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
