#![forbid(unsafe_code)]

//! Lazy-loaded 30-layer Pixtral Vision Encoder (`vision_tower.*` +
//! `multi_modal_projector.*`) for `mistral_large5`.
//!
//! - Zero GPU/UMA allocation during text-only runs (`ensure_vision_encoder`).
//! - Preprocessing integrates directly with `crates/vision`
//!   (`VisionProcessorConfig::pixtral`, `VisualPlan::image_with_config`,
//!   `vision::resample::{resample_bicubic, rescale_and_normalize_rgb}`,
//!   `vision::axial_patch_positions`, `vision::MergedImageTokenLayout`).
//! - Attention reuses `metal::nn::conformer::encode_bidir_attn_bf16`
//!   (`BIDIR_ATTN_{TENSOR,MMA}_D128_BF16_KERNEL`), MLP uses `encode_swiglu`
//!   (`SiLU`), and projector uses `encode_vision_gelu(..., VISION_GELU_TANH_KERNEL)`.

use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use blocks::gguf::{inspect_mmproj_gguf, GgmlType, GgufFile};
use blocks::{rms_norm_f64, NormWeightCentering};
use metal::dflash::{encode_swiglu, SWIGLU_KERNEL};
use metal::nn::conformer::{
    encode_bidir_attn_bf16, BidirAttnLaunch, BidirAttnSchedule, BIDIR_ATTN_KERNELS,
    BIDIR_ATTN_TENSOR_KERNELS,
};
use metal::nn::loop_ops::{encode_add_f32, ADD_VEC4_F32_KERNEL};
use metal::nn::state_codec::{
    encode_state_codec_bf16_to_f32, encode_state_codec_f32_to_bf16, StateCodecShape,
    STATE_CODEC_DECODE_BF16_KERNEL, STATE_CODEC_ENCODE_BF16_KERNEL,
};
use metal::nn::{
    encode_rmsnorm, encode_vision_gelu, Buffer, Device, GpuError, LinearParams, LinearScratch,
    RMSNORM_KERNEL, VISION_GELU_TANH_KERNEL,
};
use vision::resample::{resample_bicubic, rescale_and_normalize_rgb, OPENCLIP_MEAN, OPENCLIP_STD};
use vision::{
    axial_patch_positions, ImageTokenIds, MergedImageTokenLayout, VisionProcessorConfig, VisualPlan,
};

use crate::config::{MistralLarge5Config, MistralLarge5VisionConfig};
use crate::ggml_dequant::dequantize_ggml_matrix_to_f32;
use crate::weights::{
    decode_bytes_to_f32, f32_slice_to_bytes, ggml_type_to_weight_format, map_gguf_shard_zero_copy,
    validate_pixtral_mmproj_aggregate_norms, validate_pixtral_vit_norm_tensor, Dtype,
    GpuLinearWeight, MappedMistralLarge5Weights, MistralLarge5Weights, MistralLarge5WeightsError,
    NormCenteringReport, PersistentWeightTransport, WEIGHT_BUFFER_ALIGNMENT,
};

/// Scalar elementwise `f32` residual add kernel (`nn_loop_ops.metal`, fallback for `count < 256`).
const ADD_F32_KERNEL: &str = "add_f32";

/// Errors produced during Pixtral image preprocessing, loading, or forward execution.
#[derive(Debug)]
pub enum MistralLarge5VisionError {
    InvalidInput(String),
    InvalidWeights(String),
    Weights(MistralLarge5WeightsError),
    Gpu(GpuError),
}

impl fmt::Display for MistralLarge5VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid Pixtral vision input: {msg}"),
            Self::InvalidWeights(msg) => write!(f, "invalid Pixtral vision weights: {msg}"),
            Self::Weights(err) => fmt::Display::fmt(err, f),
            Self::Gpu(err) => write!(f, "Pixtral vision GPU error: {err}"),
        }
    }
}

impl std::error::Error for MistralLarge5VisionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Weights(err) => Some(err),
            Self::Gpu(err) => Some(err),
            _ => None,
        }
    }
}

impl From<MistralLarge5WeightsError> for MistralLarge5VisionError {
    fn from(err: MistralLarge5WeightsError) -> Self {
        Self::Weights(err)
    }
}

impl From<GpuError> for MistralLarge5VisionError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Collect Metal kernels required by [`MistralLarge5VisionEncoder`].
pub fn required_pixtral_vision_kernels(include_tensor: bool) -> Vec<&'static str> {
    let mut out = vec![
        RMSNORM_KERNEL,
        "add",
        ADD_F32_KERNEL,
        ADD_VEC4_F32_KERNEL,
        SWIGLU_KERNEL,
        VISION_GELU_TANH_KERNEL,
        STATE_CODEC_ENCODE_BF16_KERNEL,
        STATE_CODEC_DECODE_BF16_KERNEL,
    ];
    for &k in BIDIR_ATTN_KERNELS {
        if !out.contains(&k) {
            out.push(k);
        }
    }
    if include_tensor {
        for &k in BIDIR_ATTN_TENSOR_KERNELS {
            if !out.contains(&k) {
                out.push(k);
            }
        }
    }
    out
}

/// Raw 8-bit RGB image input for Pixtral encoding.
#[derive(Debug, Clone)]
pub struct PixtralImageInput {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Preprocessed Pixtral image ready for `patch_conv` and 2D axial RoPE.
#[derive(Debug, Clone)]
pub struct PixtralPreparedImage {
    pub plan: VisualPlan,
    pub layout: MergedImageTokenLayout,
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub merged_rows: usize,
    pub merged_cols: usize,
    /// Row-major 2D `(row, col)` axial patch coordinates (`[num_patches]`).
    pub axial_positions: Vec<[u32; 2]>,
    /// Flattened CHW patches `[num_patches, 3 * patch_size * patch_size]`.
    pub patches_chw: Vec<f32>,
}

/// Build the exact `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` token layout for a prepared Pixtral image.
pub fn pixtral_merged_token_layout(
    prepared: &PixtralPreparedImage,
    ids: ImageTokenIds,
) -> Vec<u32> {
    prepared.layout.token_ids(ids)
}

/// Resize (`VisionProcessorConfig::pixtral` downscale-only), normalize (OpenCLIP RGB),
/// and patchify an 8-bit RGB image for Pixtral.
pub fn prepare_pixtral_image(
    vcfg: &MistralLarge5VisionConfig,
    input: &PixtralImageInput,
) -> Result<PixtralPreparedImage, MistralLarge5VisionError> {
    let expected_bytes = (input.width as usize)
        .checked_mul(input.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            MistralLarge5VisionError::InvalidInput("image dimensions overflow".into())
        })?;
    if input.rgb.len() != expected_bytes {
        return Err(MistralLarge5VisionError::InvalidInput(format!(
            "RGB buffer length {} != expected {} ({}x{}x3)",
            input.rgb.len(),
            expected_bytes,
            input.width,
            input.height
        )));
    }
    let proc_cfg: VisionProcessorConfig = vcfg.processor_config();
    let plan = VisualPlan::image_with_config(&proc_cfg, input.width, input.height)
        .map_err(|e| MistralLarge5VisionError::InvalidInput(e.to_string()))?;
    let resized = plan.resized();
    let rgb_resized = if resized.width == input.width && resized.height == input.height {
        input.rgb.clone()
    } else {
        resample_bicubic(
            &input.rgb,
            input.width,
            input.height,
            3,
            resized.width,
            resized.height,
        )
        .map_err(|e| MistralLarge5VisionError::InvalidInput(e.to_string()))?
    };
    let normalized = rescale_and_normalize_rgb(&rgb_resized, &OPENCLIP_MEAN, &OPENCLIP_STD)
        .map_err(|e| MistralLarge5VisionError::InvalidInput(e.to_string()))?;
    let grid = plan.grid();
    let patch_rows = grid.h as usize;
    let patch_cols = grid.w as usize;
    let layout = MergedImageTokenLayout::from_visual_plan(&plan)
        .map_err(|e| MistralLarge5VisionError::InvalidInput(e.to_string()))?;
    let axial_positions = axial_patch_positions(grid.h, grid.w)
        .map_err(|e| MistralLarge5VisionError::InvalidInput(e.to_string()))?;
    let patches_chw = patchify_pixtral_rgb(
        &normalized,
        resized.height as usize,
        resized.width as usize,
        vcfg.patch_size,
    )?;

    Ok(PixtralPreparedImage {
        plan,
        layout,
        patch_rows,
        patch_cols,
        merged_rows: layout.merged_rows() as usize,
        merged_cols: layout.merged_cols() as usize,
        axial_positions,
        patches_chw,
    })
}

/// Pack normalized HWC RGB `[height, width, 3]` into raster patch-major CHW rows
/// `[patch_rows * patch_cols, 3 * patch_size * patch_size]`.
pub fn patchify_pixtral_rgb(
    normalized_hwc: &[f32],
    height: usize,
    width: usize,
    patch_size: usize,
) -> Result<Vec<f32>, MistralLarge5VisionError> {
    if patch_size == 0
        || height == 0
        || width == 0
        || !height.is_multiple_of(patch_size)
        || !width.is_multiple_of(patch_size)
    {
        return Err(MistralLarge5VisionError::InvalidInput(format!(
            "image {height}x{width} must be positive multiples of patch_size {patch_size}"
        )));
    }
    if normalized_hwc.len() != height * width * 3 {
        return Err(MistralLarge5VisionError::InvalidInput(format!(
            "normalized RGB length {} != {}",
            normalized_hwc.len(),
            height * width * 3
        )));
    }
    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let patch_dim = 3 * patch_size * patch_size;
    let mut out = vec![0.0f32; grid_h * grid_w * patch_dim];
    for pr in 0..grid_h {
        for pc in 0..grid_w {
            let dst = &mut out[(pr * grid_w + pc) * patch_dim..(pr * grid_w + pc + 1) * patch_dim];
            let mut idx = 0usize;
            for c in 0..3 {
                for dy in 0..patch_size {
                    let y = pr * patch_size + dy;
                    for dx in 0..patch_size {
                        let x = pc * patch_size + dx;
                        dst[idx] = normalized_hwc[(y * width + x) * 3 + c];
                        idx += 1;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Exact `GELU(tanh)` activation (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
#[inline]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Apply exact Pixtral 2D axial RoPE in-place on `[rows, heads, head_dim]` FP32.
///
/// Matches HF `PixtralRotaryEmbedding`:
/// - `freqs[j] = theta^(-2j / head_dim)` for `j in 0..head_dim/2`
/// - `freqs_h = freqs[0::2]` (first `head_dim/4` pairs use patch `row`)
/// - `freqs_w = freqs[1::2]` (second `head_dim/4` pairs use patch `col`)
/// - Half-split NeoX rotation over `(low, low + head_dim / 2)`.
pub fn apply_pixtral_2d_rope_cpu(
    x: &mut [f32],
    positions: &[[u32; 2]],
    heads: usize,
    head_dim: usize,
    theta: f32,
) -> Result<(), MistralLarge5VisionError> {
    let rows = positions.len();
    if head_dim == 0 || !head_dim.is_multiple_of(4) || x.len() != rows * heads * head_dim {
        return Err(MistralLarge5VisionError::InvalidInput(format!(
            "Pixtral 2D RoPE shape mismatch: len={}, rows={rows}, heads={heads}, head_dim={head_dim}",
            x.len()
        )));
    }
    let half = head_dim / 2;
    let quarter = half / 2;
    let mut inv_h = Vec::with_capacity(quarter);
    let mut inv_w = Vec::with_capacity(quarter);
    for p in 0..quarter {
        let j_h = (2 * p) as f64;
        let j_w = (2 * p + 1) as f64;
        inv_h.push(f64::from(theta).powf(-2.0 * j_h / head_dim as f64));
        inv_w.push(f64::from(theta).powf(-2.0 * j_w / head_dim as f64));
    }

    let mut cos_t = vec![0.0f32; half];
    let mut sin_t = vec![0.0f32; half];
    for (r, &[py, px]) in positions.iter().enumerate() {
        let row_f = f64::from(py);
        let col_f = f64::from(px);
        for p in 0..quarter {
            let ah = row_f * inv_h[p];
            cos_t[p] = ah.cos() as f32;
            sin_t[p] = ah.sin() as f32;
            let aw = col_f * inv_w[p];
            cos_t[quarter + p] = aw.cos() as f32;
            sin_t[quarter + p] = aw.sin() as f32;
        }
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for i in 0..half {
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                let c = cos_t[i];
                let s = sin_t[i];
                x[base + i] = x0 * c - x1 * s;
                x[base + half + i] = x1 * c + x0 * s;
            }
        }
    }
    Ok(())
}

/// 2D axial RoPE pairing layout for Pixtral ViT queries and keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixtralRopeLayout {
    /// Hugging Face / SafeTensors half-split NeoX pairs `(i, i + head_dim / 2)`.
    HfNeoxHalfSplit,
    /// GGUF `mmproj` `LLAMA_ROPE_TYPE_NORM` adjacent pairs `(2 * i, 2 * i + 1)`
    /// matching `llama.cpp` `conversion/llava.py`'s Q/K permutation (zero weight-page COW).
    GgufNormAdjacent,
}

/// Apply exact Pixtral 2D axial RoPE in-place on `[rows, heads, head_dim]` FP32
/// using GGUF `LLAMA_ROPE_TYPE_NORM` adjacent pairs `(2 * i, 2 * i + 1)`:
/// - `i in 0..head_dim/4`: height angle `row * theta^(-4i / head_dim)` on `(2*i, 2*i + 1)`
/// - `i = head_dim/4 + p`: width angle `col * theta^(-(4p + 2) / head_dim)` on `(2*i, 2*i + 1)`
pub fn apply_pixtral_2d_rope_gguf_norm_cpu(
    x: &mut [f32],
    positions: &[[u32; 2]],
    heads: usize,
    head_dim: usize,
    theta: f32,
) -> Result<(), MistralLarge5VisionError> {
    let rows = positions.len();
    if head_dim == 0 || !head_dim.is_multiple_of(4) || x.len() != rows * heads * head_dim {
        return Err(MistralLarge5VisionError::InvalidInput(format!(
            "Pixtral GGUF NORM 2D RoPE shape mismatch: len={}, rows={rows}, heads={heads}, head_dim={head_dim}",
            x.len()
        )));
    }
    let half = head_dim / 2;
    let quarter = half / 2;
    let mut inv_h = Vec::with_capacity(quarter);
    let mut inv_w = Vec::with_capacity(quarter);
    for p in 0..quarter {
        let j_h = (2 * p) as f64;
        let j_w = (2 * p + 1) as f64;
        inv_h.push(f64::from(theta).powf(-2.0 * j_h / head_dim as f64));
        inv_w.push(f64::from(theta).powf(-2.0 * j_w / head_dim as f64));
    }

    let mut cos_t = vec![0.0f32; half];
    let mut sin_t = vec![0.0f32; half];
    for (r, &[py, px]) in positions.iter().enumerate() {
        let row_f = f64::from(py);
        let col_f = f64::from(px);
        for p in 0..quarter {
            let ah = row_f * inv_h[p];
            cos_t[p] = ah.cos() as f32;
            sin_t[p] = ah.sin() as f32;
            let aw = col_f * inv_w[p];
            cos_t[quarter + p] = aw.cos() as f32;
            sin_t[quarter + p] = aw.sin() as f32;
        }
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for i in 0..half {
                let x0 = x[base + 2 * i];
                let x1 = x[base + 2 * i + 1];
                let c = cos_t[i];
                let s = sin_t[i];
                x[base + 2 * i] = x0 * c - x1 * s;
                x[base + 2 * i + 1] = x1 * c + x0 * s;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GPU Pixtral Vision Encoder (Lazy-Loaded)
// ---------------------------------------------------------------------------

struct PixtralGpuBlock {
    attention_norm: Buffer,
    q_proj: GpuLinearWeight,
    k_proj: GpuLinearWeight,
    v_proj: GpuLinearWeight,
    o_proj: GpuLinearWeight,
    ffn_norm: Buffer,
    gate_proj: GpuLinearWeight,
    up_proj: GpuLinearWeight,
    down_proj: GpuLinearWeight,
}

impl PixtralGpuBlock {
    fn gpu_bytes(&self) -> usize {
        self.attention_norm.len()
            + self.q_proj.gpu_bytes()
            + self.k_proj.gpu_bytes()
            + self.v_proj.gpu_bytes()
            + self.o_proj.gpu_bytes()
            + self.ffn_norm.len()
            + self.gate_proj.gpu_bytes()
            + self.up_proj.gpu_bytes()
            + self.down_proj.gpu_bytes()
    }
}

/// GPU 30-layer Pixtral vision encoder and `patch_merge` projector,
/// instantiated lazily via `MistralLarge5Model::ensure_vision_encoder`.
pub struct MistralLarge5VisionEncoder {
    vcfg: MistralLarge5VisionConfig,
    text_hidden_size: usize,
    rope_layout: PixtralRopeLayout,
    patch_conv: GpuLinearWeight,
    ln_pre: Buffer,
    layers: Vec<PixtralGpuBlock>,
    pre_mm_projector_norm: Buffer,
    patch_merger: GpuLinearWeight,
    linear_1: GpuLinearWeight,
    linear_2: GpuLinearWeight,
    img_break_embedding: Option<Vec<f32>>,
    gpu_bytes: usize,
}

impl MistralLarge5VisionEncoder {
    /// Load Pixtral vision tower and multimodal projector weights onto `device`.
    pub fn load(
        device: &Device,
        cfg: &MistralLarge5Config,
        weights: &MistralLarge5Weights,
        centering: &NormCenteringReport,
    ) -> Result<Self, MistralLarge5VisionError> {
        let mut transport = PersistentWeightTransport::open(device, weights)?;
        Self::load_with_transport(device, cfg, weights, centering, &mut transport)
    }

    pub fn load_with_transport(
        device: &Device,
        cfg: &MistralLarge5Config,
        weights: &MistralLarge5Weights,
        centering: &NormCenteringReport,
        transport: &mut PersistentWeightTransport,
    ) -> Result<Self, MistralLarge5VisionError> {
        let vcfg = cfg.vision_config.clone().ok_or_else(|| {
            MistralLarge5VisionError::InvalidWeights("config.json has no vision_config".to_string())
        })?;
        if !weights.has_vision_weights(cfg) {
            return Err(MistralLarge5VisionError::InvalidWeights(
                "checkpoint omits Pixtral vision_tower weights".to_string(),
            ));
        }

        let mut uploader = MappedMistralLarge5Weights::with_transport(device, weights, transport);
        let vh = vcfg.hidden_size;
        let vi = vcfg.intermediate_size;
        let th = cfg.text_config.hidden_size;
        let p = vcfg.patch_size;
        let patch_in = 3 * p * p;

        let vk = |suffix: &str| {
            weights
                .vision_key(suffix)
                .ok_or_else(|| MistralLarge5VisionError::InvalidWeights(suffix.to_string()))
        };

        // `patch_conv.weight` may be HF `[vh, 3, P, P]` or MLX `[vh, P, P, 3]`;
        // normalize to flat `[vh, 3 * P * P]` F32 (or BF16 if already HF CHW BF16).
        let patch_key = vk("vision_tower.patch_conv.weight")?;
        let patch_meta = weights.tensor(&patch_key)?;
        let patch_conv = load_patch_conv_weight(device, weights, patch_meta, vh, p)?;

        let ln_pre = uploader.upload_norm_f32(
            &vk("vision_tower.ln_pre.weight")?,
            vh,
            NormWeightCentering::OneCentered,
        )?;

        let attn_centering = centering
            .vision_attention_centering
            .unwrap_or(NormWeightCentering::OneCentered);
        let ffn_centering = centering
            .vision_ffn_centering
            .unwrap_or(NormWeightCentering::OneCentered);

        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let lp = vk(&format!("vision_tower.transformer.layers.{l}."))?;
            let attention_norm = uploader.upload_norm_f32(
                &format!("{lp}attention_norm.weight"),
                vh,
                attn_centering,
            )?;
            let q_proj = uploader.upload_linear(&format!("{lp}attention.q_proj"), vh, vh)?;
            let k_proj = uploader.upload_linear(&format!("{lp}attention.k_proj"), vh, vh)?;
            let v_proj = uploader.upload_linear(&format!("{lp}attention.v_proj"), vh, vh)?;
            let o_proj = uploader.upload_linear(&format!("{lp}attention.o_proj"), vh, vh)?;
            let ffn_norm =
                uploader.upload_norm_f32(&format!("{lp}ffn_norm.weight"), vh, ffn_centering)?;
            let gate_proj =
                uploader.upload_linear(&format!("{lp}feed_forward.gate_proj"), vi, vh)?;
            let up_proj = uploader.upload_linear(&format!("{lp}feed_forward.up_proj"), vi, vh)?;
            let down_proj =
                uploader.upload_linear(&format!("{lp}feed_forward.down_proj"), vh, vi)?;
            layers.push(PixtralGpuBlock {
                attention_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ffn_norm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let pre_mm_projector_norm = uploader.upload_norm_f32(
            &vk("multi_modal_projector.norm.weight")?,
            vh,
            NormWeightCentering::OneCentered,
        )?;
        let merged_in = vcfg.merged_hidden_size();
        let patch_merger = uploader.upload_linear(
            &vk("multi_modal_projector.patch_merger.merging_layer")?,
            vh,
            merged_in,
        )?;
        let linear_1 = uploader.upload_linear(&vk("multi_modal_projector.linear_1")?, th, vh)?;
        let linear_2 = uploader.upload_linear(&vk("multi_modal_projector.linear_2")?, th, th)?;

        let gpu_bytes = patch_conv.gpu_bytes()
            + ln_pre.len()
            + layers.iter().map(PixtralGpuBlock::gpu_bytes).sum::<usize>()
            + pre_mm_projector_norm.len()
            + patch_merger.gpu_bytes()
            + linear_1.gpu_bytes()
            + linear_2.gpu_bytes();
        let _ = patch_in;

        Ok(Self {
            vcfg,
            text_hidden_size: th,
            rope_layout: PixtralRopeLayout::HfNeoxHalfSplit,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            patch_merger,
            linear_1,
            linear_2,
            img_break_embedding: None,
            gpu_bytes,
        })
    }

    /// Lazily load a companion `pixtral` `mmproj-*.gguf` (`BF16` or `Q8_0`, supporting
    /// `F32` `v.patch_embd.weight` and `F32` `mm.patch_merger.weight`) onto `device`
    /// via zero-copy `MAP_PRIVATE` mapping with zero weight-page mutation (`GgufNormAdjacent`).
    pub fn load_from_mmproj(
        device: &Device,
        mmproj_path: &Path,
        expected_text_hidden_size: usize,
    ) -> Result<Self, MistralLarge5VisionError> {
        let meta = inspect_mmproj_gguf(mmproj_path)
            .map_err(|e| MistralLarge5VisionError::InvalidWeights(e.to_string()))?;
        let file = GgufFile::open(mmproj_path)
            .map_err(|e| MistralLarge5VisionError::InvalidWeights(e.to_string()))?;
        let vcfg = MistralLarge5VisionConfig::from_mmproj_metadata(
            &meta,
            &file,
            expected_text_hidden_size,
        )
        .map_err(|e| MistralLarge5VisionError::InvalidWeights(e.to_string()))?;

        let vh = vcfg.hidden_size;
        let vi = vcfg.intermediate_size;
        let th = expected_text_hidden_size;
        let p = vcfg.patch_size;
        let patch_in = 3 * p * p;
        let merged_in = vcfg.merged_hidden_size();

        let shard_buf = map_gguf_shard_zero_copy(device, mmproj_path);

        struct RawMmprojTensor {
            ty: GgmlType,
            dims: Vec<u64>,
            bytes: Vec<u8>,
        }

        let read_raw = |name: &str| -> Result<RawMmprojTensor, MistralLarge5VisionError> {
            let info = file.tensor(name).ok_or_else(|| {
                MistralLarge5VisionError::InvalidWeights(format!(
                    "missing required mmproj tensor '{name}'"
                ))
            })?;
            let byte_len = usize::try_from(info.byte_len).map_err(|_| {
                MistralLarge5VisionError::InvalidWeights(format!(
                    "mmproj tensor '{name}' byte_len exceeds usize"
                ))
            })?;
            let mut f = File::open(mmproj_path).map_err(|e| {
                MistralLarge5VisionError::InvalidWeights(format!(
                    "cannot open {}: {e}",
                    mmproj_path.display()
                ))
            })?;
            f.seek(SeekFrom::Start(info.data_offset)).map_err(|e| {
                MistralLarge5VisionError::InvalidWeights(format!("seek '{name}': {e}"))
            })?;
            let mut bytes = vec![0u8; byte_len];
            f.read_exact(&mut bytes).map_err(|e| {
                MistralLarge5VisionError::InvalidWeights(format!("read '{name}': {e}"))
            })?;
            Ok(RawMmprojTensor {
                ty: info.ggml_type,
                dims: info.dims.clone(),
                bytes,
            })
        };

        let load_f32_vec =
            |name: &str, expected_len: usize| -> Result<Vec<f32>, MistralLarge5VisionError> {
                let raw = read_raw(name)?;
                let elems: u64 = raw.dims.iter().product();
                if elems != expected_len as u64 {
                    return Err(MistralLarge5VisionError::InvalidWeights(format!(
                        "mmproj tensor '{name}' dims {:?} != expected {expected_len} elements",
                        raw.dims
                    )));
                }
                let vals = match raw.ty {
                    GgmlType::F32 => decode_bytes_to_f32(Dtype::F32, &raw.bytes)?,
                    GgmlType::Bf16 => decode_bytes_to_f32(Dtype::Bf16, &raw.bytes)?,
                    GgmlType::F16 => decode_bytes_to_f32(Dtype::F16, &raw.bytes)?,
                    other => {
                        return Err(MistralLarge5VisionError::InvalidWeights(format!(
                            "mmproj tensor '{name}' expected float dtype, got {other:?}"
                        )));
                    }
                };
                Ok(vals)
            };

        let bind_linear_2d = |name: &str,
                              out_f: usize,
                              in_f: usize,
                              expected_dims_override: Option<&[u64]>|
         -> Result<GpuLinearWeight, MistralLarge5VisionError> {
            let info = file.tensor(name).ok_or_else(|| {
                MistralLarge5VisionError::InvalidWeights(format!(
                    "missing required mmproj tensor '{name}'"
                ))
            })?;
            let valid_dims = if let Some(exp) = expected_dims_override {
                info.dims.as_slice() == exp || info.dims == [in_f as u64, out_f as u64]
            } else {
                info.dims == [in_f as u64, out_f as u64]
            };
            if !valid_dims {
                return Err(MistralLarge5VisionError::InvalidWeights(format!(
                    "mmproj tensor '{name}' dims {:?} disagree with [in={in_f}, out={out_f}]",
                    info.dims
                )));
            }
            let byte_len = usize::try_from(info.byte_len).map_err(|_| {
                MistralLarge5VisionError::InvalidWeights(format!(
                    "mmproj tensor '{name}' byte_len exceeds usize"
                ))
            })?;
            match info.ggml_type {
                GgmlType::F32 => {
                    let weight = if let Some(sb) = shard_buf.as_ref().filter(|_| {
                        info.data_offset
                            .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                    }) {
                        sb.byte_slice(info.data_offset as usize, byte_len)?
                    } else {
                        let raw = read_raw(name)?;
                        device.buffer_from_bytes(&raw.bytes)?
                    };
                    Ok(GpuLinearWeight::F32 {
                        weight,
                        out_features: out_f,
                        in_features: in_f,
                    })
                }
                GgmlType::Bf16 => {
                    let weight = if let Some(sb) = shard_buf.as_ref().filter(|_| {
                        info.data_offset
                            .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                    }) {
                        sb.byte_slice(info.data_offset as usize, byte_len)?
                    } else {
                        let raw = read_raw(name)?;
                        device.buffer_from_bytes(&raw.bytes)?
                    };
                    Ok(GpuLinearWeight::Bf16 {
                        weight,
                        out_features: out_f,
                        in_features: in_f,
                    })
                }
                ty => {
                    let fmt = ggml_type_to_weight_format(ty).ok_or_else(|| {
                        MistralLarge5VisionError::InvalidWeights(format!(
                            "mmproj tensor '{name}' has unsupported dtype {ty:?}"
                        ))
                    })?;
                    let (weight, byte_offset) = if let Some(sb) = &shard_buf {
                        let off = usize::try_from(info.data_offset).map_err(|_| {
                            MistralLarge5VisionError::InvalidWeights(format!(
                                "mmproj tensor '{name}' offset {} overflows usize",
                                info.data_offset
                            ))
                        })?;
                        if off.checked_add(byte_len).is_none_or(|end| end > sb.len()) {
                            return Err(MistralLarge5VisionError::InvalidWeights(format!(
                                "mmproj tensor '{name}' span [{off}..+{byte_len}) exceeds mapped shard length {}",
                                sb.len()
                            )));
                        }
                        (sb.clone(), info.data_offset)
                    } else {
                        let raw = read_raw(name)?;
                        (device.buffer_from_bytes(&raw.bytes)?, 0u64)
                    };
                    Ok(GpuLinearWeight::Ggml {
                        format: fmt,
                        weight,
                        byte_offset,
                        byte_len,
                        out_features: out_f,
                        in_features: in_f,
                    })
                }
            }
        };

        // GGML `[W=P, H=P, C=3, O=vh]` is byte-for-byte row-major CHW `[O=vh, C=3, H=P, W=P]`.
        let patch_conv = bind_linear_2d(
            "v.patch_embd.weight",
            vh,
            patch_in,
            Some(&[p as u64, p as u64, 3, vh as u64]),
        )?;

        let pre_ln_vals = load_f32_vec("v.pre_ln.weight", vh)?;
        let _ = validate_pixtral_vit_norm_tensor("v.pre_ln.weight", &pre_ln_vals)?;
        let ln_pre = device.buffer_from_bytes(&f32_slice_to_bytes(&pre_ln_vals))?;

        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        let mut block_norm_means = Vec::with_capacity(vcfg.num_hidden_layers * 2);
        for l in 0..vcfg.num_hidden_layers {
            let ln1_name = format!("v.blk.{l}.ln1.weight");
            let ln1_vals = load_f32_vec(&ln1_name, vh)?;
            let (ln1_mean, _) = validate_pixtral_vit_norm_tensor(&ln1_name, &ln1_vals)?;
            block_norm_means.push(ln1_mean);
            let attention_norm = device.buffer_from_bytes(&f32_slice_to_bytes(&ln1_vals))?;

            let q_proj = bind_linear_2d(&format!("v.blk.{l}.attn_q.weight"), vh, vh, None)?;
            let k_proj = bind_linear_2d(&format!("v.blk.{l}.attn_k.weight"), vh, vh, None)?;
            let v_proj = bind_linear_2d(&format!("v.blk.{l}.attn_v.weight"), vh, vh, None)?;
            let o_proj = bind_linear_2d(&format!("v.blk.{l}.attn_out.weight"), vh, vh, None)?;

            let ln2_name = format!("v.blk.{l}.ln2.weight");
            let ln2_vals = load_f32_vec(&ln2_name, vh)?;
            let (ln2_mean, _) = validate_pixtral_vit_norm_tensor(&ln2_name, &ln2_vals)?;
            block_norm_means.push(ln2_mean);
            let ffn_norm = device.buffer_from_bytes(&f32_slice_to_bytes(&ln2_vals))?;

            let gate_proj = bind_linear_2d(&format!("v.blk.{l}.ffn_gate.weight"), vi, vh, None)?;
            let up_proj = bind_linear_2d(&format!("v.blk.{l}.ffn_up.weight"), vi, vh, None)?;
            let down_proj = bind_linear_2d(&format!("v.blk.{l}.ffn_down.weight"), vh, vi, None)?;

            layers.push(PixtralGpuBlock {
                attention_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ffn_norm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let mm_norm_vals = load_f32_vec("mm.input_norm.weight", vh)?;
        let (mm_norm_mean, _) =
            validate_pixtral_vit_norm_tensor("mm.input_norm.weight", &mm_norm_vals)?;
        validate_pixtral_mmproj_aggregate_norms(&block_norm_means, mm_norm_mean)?;
        let pre_mm_projector_norm = device.buffer_from_bytes(&f32_slice_to_bytes(&mm_norm_vals))?;

        let patch_merger = bind_linear_2d("mm.patch_merger.weight", vh, merged_in, None)?;
        let linear_1 = bind_linear_2d("mm.1.weight", th, vh, None)?;
        let linear_2 = bind_linear_2d("mm.2.weight", th, th, None)?;

        let img_break_embedding = if file.tensor("v.token_embd.img_break").is_some() {
            let vals = load_f32_vec("v.token_embd.img_break", th)?;
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(MistralLarge5VisionError::InvalidWeights(
                    "v.token_embd.img_break contains non-finite values".to_string(),
                ));
            }
            Some(vals)
        } else {
            None
        };

        let gpu_bytes = patch_conv.gpu_bytes()
            + ln_pre.len()
            + layers.iter().map(PixtralGpuBlock::gpu_bytes).sum::<usize>()
            + pre_mm_projector_norm.len()
            + patch_merger.gpu_bytes()
            + linear_1.gpu_bytes()
            + linear_2.gpu_bytes();

        Ok(Self {
            vcfg,
            text_hidden_size: th,
            rope_layout: PixtralRopeLayout::GgufNormAdjacent,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            patch_merger,
            linear_1,
            linear_2,
            img_break_embedding,
            gpu_bytes,
        })
    }

    pub const fn config(&self) -> &MistralLarge5VisionConfig {
        &self.vcfg
    }

    pub const fn rope_layout(&self) -> PixtralRopeLayout {
        self.rope_layout
    }

    pub fn img_break_embedding(&self) -> Option<&[f32]> {
        self.img_break_embedding.as_deref()
    }

    /// Total GPU/UMA weight bytes owned by this vision encoder.
    pub const fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    /// Encode one preprocessed Pixtral image into `[merged_rows * merged_cols, text_hidden_size]` FP32 embeddings.
    pub fn encode_prepared(
        &self,
        device: &Device,
        prepared: &PixtralPreparedImage,
    ) -> Result<Vec<f32>, MistralLarge5VisionError> {
        let num_patches = prepared.patch_rows * prepared.patch_cols;
        let vh = self.vcfg.hidden_size;
        let vi = self.vcfg.intermediate_size;
        let th = self.text_hidden_size;
        let patch_in = 3 * self.vcfg.patch_size * self.vcfg.patch_size;
        let eps = self.vcfg.rms_norm_eps;
        let scale = (self.vcfg.head_dim as f32).sqrt().recip();

        let patches_buf = device.buffer_from_bytes(&f32_slice_to_bytes(&prepared.patches_chw))?;
        let x_buf = device.buffer(num_patches * vh * 4)?;
        let normed_buf = device.buffer(num_patches * vh * 4)?;
        let mut q_buf = device.buffer(num_patches * vh * 4)?;
        let mut k_buf = device.buffer(num_patches * vh * 4)?;
        let v_buf = device.buffer(num_patches * vh * 4)?;
        let q_bf16 = device.buffer(num_patches * vh * 2)?;
        let k_bf16 = device.buffer(num_patches * vh * 2)?;
        let v_bf16 = device.buffer(num_patches * vh * 2)?;
        let attn_bf16 = device.buffer(num_patches * vh * 2)?;
        let attn_f32 = device.buffer(num_patches * vh * 4)?;
        let proj_out = device.buffer(num_patches * vh * 4)?;
        let gate_buf = device.buffer(num_patches * vi * 4)?;
        let up_buf = device.buffer(num_patches * vi * 4)?;
        let act_buf = device.buffer(num_patches * vi * 4)?;
        let max_act_cols = patch_in
            .max(vh)
            .max(vi)
            .max(self.vcfg.merged_hidden_size())
            .max(th);
        let padded_rows = num_patches.div_ceil(64) * 64;
        let act_scratch = device.buffer(padded_rows * max_act_cols * 2)?;
        let scratch = LinearScratch::new().with_activation(Some(&act_scratch));

        // 1. patch_conv + ln_pre
        {
            let enc = device.encode()?;
            self.patch_conv.encode(
                &enc,
                LinearParams::f32_out(num_patches, vh, patch_in),
                &patches_buf,
                &x_buf,
                scratch,
            )?;
            encode_rmsnorm(&enc, &x_buf, &self.ln_pre, &x_buf, vh, num_patches, eps)?;
            enc.finish()?;
        }

        let bf16_codec_shape = StateCodecShape::packed_bf16(1, num_patches * vh)?;

        // 2. Transformer layers (30L in production)
        for layer in &self.layers {
            {
                let enc = device.encode()?;
                encode_rmsnorm(
                    &enc,
                    &x_buf,
                    &layer.attention_norm,
                    &normed_buf,
                    vh,
                    num_patches,
                    eps,
                )?;
                layer.q_proj.encode(
                    &enc,
                    LinearParams::f32_out(num_patches, vh, vh),
                    &normed_buf,
                    &q_buf,
                    scratch,
                )?;
                layer.k_proj.encode(
                    &enc,
                    LinearParams::f32_out(num_patches, vh, vh),
                    &normed_buf,
                    &k_buf,
                    scratch,
                )?;
                layer.v_proj.encode(
                    &enc,
                    LinearParams::f32_out(num_patches, vh, vh),
                    &normed_buf,
                    &v_buf,
                    scratch,
                )?;
                enc.finish()?;
            }

            // SLOW PATH (Pixtral 2D axial RoPE uses freqs[0::2] for H and freqs[1::2] for W,
            // distinct from crates/metal's Qwen-VL `vision_axial_rope` which shares identical
            // H/W frequencies): rotate Q/K in host UMA until a dedicated `pixtral_axial_rope_2d`
            // kernel is added to `crates/metal`.
            let mut q_host = read_f32_buf(&q_buf, num_patches * vh)?;
            let mut k_host = read_f32_buf(&k_buf, num_patches * vh)?;
            match self.rope_layout {
                PixtralRopeLayout::HfNeoxHalfSplit => {
                    apply_pixtral_2d_rope_cpu(
                        &mut q_host,
                        &prepared.axial_positions,
                        self.vcfg.num_attention_heads,
                        self.vcfg.head_dim,
                        self.vcfg.rope_theta,
                    )?;
                    apply_pixtral_2d_rope_cpu(
                        &mut k_host,
                        &prepared.axial_positions,
                        self.vcfg.num_attention_heads,
                        self.vcfg.head_dim,
                        self.vcfg.rope_theta,
                    )?;
                }
                PixtralRopeLayout::GgufNormAdjacent => {
                    apply_pixtral_2d_rope_gguf_norm_cpu(
                        &mut q_host,
                        &prepared.axial_positions,
                        self.vcfg.num_attention_heads,
                        self.vcfg.head_dim,
                        self.vcfg.rope_theta,
                    )?;
                    apply_pixtral_2d_rope_gguf_norm_cpu(
                        &mut k_host,
                        &prepared.axial_positions,
                        self.vcfg.num_attention_heads,
                        self.vcfg.head_dim,
                        self.vcfg.rope_theta,
                    )?;
                }
            }
            q_buf.write_range(0, &f32_slice_to_bytes(&q_host))?;
            k_buf.write_range(0, &f32_slice_to_bytes(&k_host))?;

            {
                let enc = device.encode()?;
                encode_state_codec_f32_to_bf16(&enc, bf16_codec_shape, &q_buf, 0, &q_bf16, 0)?;
                encode_state_codec_f32_to_bf16(&enc, bf16_codec_shape, &k_buf, 0, &k_bf16, 0)?;
                encode_state_codec_f32_to_bf16(&enc, bf16_codec_shape, &v_buf, 0, &v_bf16, 0)?;
                encode_bidir_attn_bf16(
                    &enc,
                    &BidirAttnLaunch {
                        batch_size: 1,
                        seq_len: num_patches,
                        max_seq_len: num_patches,
                        num_q_heads: self.vcfg.num_attention_heads,
                        num_kv_heads: self.vcfg.num_attention_heads,
                        head_dim: self.vcfg.head_dim,
                        scale,
                        schedule: BidirAttnSchedule::Auto,
                        q: &q_bf16,
                        k: &k_bf16,
                        v: &v_bf16,
                        valid_lens: None,
                        cu_seqlens: None,
                        out: &attn_bf16,
                        q_offset_bytes: 0,
                        k_offset_bytes: 0,
                        v_offset_bytes: 0,
                        out_offset_bytes: 0,
                    },
                )?;
                encode_state_codec_bf16_to_f32(
                    &enc,
                    bf16_codec_shape,
                    &attn_bf16,
                    0,
                    &attn_f32,
                    0,
                )?;
                layer.o_proj.encode(
                    &enc,
                    LinearParams::f32_out(num_patches, vh, vh),
                    &attn_f32,
                    &proj_out,
                    scratch,
                )?;
                encode_add_f32(&enc, &x_buf, &proj_out, &x_buf, num_patches * vh)?;

                // SiLU gated MLP
                encode_rmsnorm(
                    &enc,
                    &x_buf,
                    &layer.ffn_norm,
                    &normed_buf,
                    vh,
                    num_patches,
                    eps,
                )?;
                layer.gate_proj.encode(
                    &enc,
                    LinearParams::f32_out(num_patches, vi, vh),
                    &normed_buf,
                    &gate_buf,
                    scratch,
                )?;
                layer.up_proj.encode(
                    &enc,
                    LinearParams::f32_out(num_patches, vi, vh),
                    &normed_buf,
                    &up_buf,
                    scratch,
                )?;
                encode_swiglu(&enc, &gate_buf, &up_buf, &act_buf, num_patches, vi)
                    .map_err(|e| MistralLarge5VisionError::Gpu(GpuError::Encode(e.to_string())))?;
                layer.down_proj.encode(
                    &enc,
                    LinearParams::f32_out(num_patches, vh, vi),
                    &act_buf,
                    &proj_out,
                    scratch,
                )?;
                encode_add_f32(&enc, &x_buf, &proj_out, &x_buf, num_patches * vh)?;
                enc.finish()?;
            }
        }

        // 3. pre_mm_projector_norm
        {
            let enc = device.encode()?;
            encode_rmsnorm(
                &enc,
                &x_buf,
                &self.pre_mm_projector_norm,
                &x_buf,
                vh,
                num_patches,
                eps,
            )?;
            enc.finish()?;
        }

        // 4. Spatial merge (`F.unfold` channel-major `[vh, merge, merge]`) -> patch_merger -> linear_1 -> GELU(tanh) -> linear_2
        let normed_patches = read_f32_buf(&x_buf, num_patches * vh)?;
        let merge = self.vcfg.spatial_merge_size;
        let merged_tokens = prepared.merged_rows * prepared.merged_cols;
        let merged_in = self.vcfg.merged_hidden_size();
        let merged_concat = spatial_merge_channel_major(
            &normed_patches,
            prepared.patch_rows,
            prepared.patch_cols,
            vh,
            merge,
        )?;

        let merged_in_buf = device.buffer_from_bytes(&f32_slice_to_bytes(&merged_concat))?;
        let merged_h_buf = device.buffer(merged_tokens * vh * 4)?;
        let proj1_buf = device.buffer(merged_tokens * th * 4)?;
        let gelu_buf = device.buffer(merged_tokens * th * 4)?;
        let out_buf = device.buffer(merged_tokens * th * 4)?;
        {
            let enc = device.encode()?;
            self.patch_merger.encode(
                &enc,
                LinearParams::f32_out(merged_tokens, vh, merged_in),
                &merged_in_buf,
                &merged_h_buf,
                scratch,
            )?;
            self.linear_1.encode(
                &enc,
                LinearParams::f32_out(merged_tokens, th, vh),
                &merged_h_buf,
                &proj1_buf,
                scratch,
            )?;
            encode_vision_gelu(
                &enc,
                VISION_GELU_TANH_KERNEL,
                merged_tokens * th,
                &proj1_buf,
                &gelu_buf,
            )
            .map_err(|e| MistralLarge5VisionError::Gpu(GpuError::Encode(e.to_string())))?;
            self.linear_2.encode(
                &enc,
                LinearParams::f32_out(merged_tokens, th, th),
                &gelu_buf,
                &out_buf,
                scratch,
            )?;
            enc.finish()?;
        }

        read_f32_buf(&out_buf, merged_tokens * th)
    }

    /// End-to-end convenience wrapper: preprocess RGB image and encode to text-space embeddings.
    pub fn encode_image(
        &self,
        device: &Device,
        input: &PixtralImageInput,
    ) -> Result<(PixtralPreparedImage, Vec<f32>), MistralLarge5VisionError> {
        let prepared = prepare_pixtral_image(&self.vcfg, input)?;
        let embeddings = self.encode_prepared(device, &prepared)?;
        Ok((prepared, embeddings))
    }
}

fn load_patch_conv_weight(
    device: &Device,
    weights: &MistralLarge5Weights,
    meta: &crate::weights::TensorMeta,
    v_hidden: usize,
    patch_size: usize,
) -> Result<GpuLinearWeight, MistralLarge5VisionError> {
    let raw = weights.read_tensor_bytes(&meta.name)?;
    let patch_in = 3 * patch_size * patch_size;
    let is_hf_chw =
        meta.shape == [v_hidden, 3, patch_size, patch_size] || meta.shape == [v_hidden, patch_in];
    if is_hf_chw && meta.dtype == crate::weights::Dtype::Bf16 {
        let expected_bytes = v_hidden
            .checked_mul(patch_in)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| {
                MistralLarge5VisionError::InvalidWeights(
                    "patch_conv.weight byte length overflow".to_string(),
                )
            })?;
        if raw.len() != expected_bytes {
            return Err(MistralLarge5VisionError::InvalidWeights(format!(
                "patch_conv.weight '{}' expected {expected_bytes} BF16 bytes, got {}",
                meta.name,
                raw.len()
            )));
        }
        let buf = device.buffer_from_bytes(&raw)?;
        return Ok(GpuLinearWeight::Bf16 {
            weight: buf,
            out_features: v_hidden,
            in_features: patch_in,
        });
    }
    let vals = decode_bytes_to_f32(meta.dtype, &raw)?;
    let chw_f32 = if is_hf_chw {
        vals
    } else if meta.shape == [v_hidden, patch_size, patch_size, 3] {
        // Transpose MLX `[O, P, P, 3]` -> `[O, 3, P, P]`
        let mut transposed = vec![0.0f32; v_hidden * patch_in];
        for o in 0..v_hidden {
            for c in 0..3 {
                for dy in 0..patch_size {
                    for dx in 0..patch_size {
                        let src_idx = ((o * patch_size + dy) * patch_size + dx) * 3 + c;
                        let dst_idx = ((o * 3 + c) * patch_size + dy) * patch_size + dx;
                        transposed[dst_idx] = vals[src_idx];
                    }
                }
            }
        }
        transposed
    } else {
        return Err(MistralLarge5VisionError::InvalidWeights(format!(
            "patch_conv.weight shape {:?} expected [{v_hidden}, 3, {patch_size}, {patch_size}] or [{v_hidden}, {patch_size}, {patch_size}, 3]",
            meta.shape
        )));
    };
    let buf = device.buffer_from_bytes(&f32_slice_to_bytes(&chw_f32))?;
    Ok(GpuLinearWeight::F32 {
        weight: buf,
        out_features: v_hidden,
        in_features: patch_in,
    })
}

fn read_f32_buf(buf: &Buffer, count: usize) -> Result<Vec<f32>, MistralLarge5VisionError> {
    Ok(buf.read_range_f32(0, count)?)
}

// ---------------------------------------------------------------------------
// Independent FP32/FP64 CPU Reference for Pixtral Vision Parity
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PixtralVisionBlockCpuWeights {
    pub attention_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct PixtralVisionCpuWeights {
    pub vcfg: MistralLarge5VisionConfig,
    pub text_hidden_size: usize,
    pub patch_conv: Vec<f32>,
    pub ln_pre: Vec<f32>,
    pub layers: Vec<PixtralVisionBlockCpuWeights>,
    pub pre_mm_projector_norm: Vec<f32>,
    pub patch_merger: Vec<f32>,
    pub linear_1: Vec<f32>,
    pub linear_2: Vec<f32>,
}

impl PixtralVisionCpuWeights {
    /// Load and CPU-dequantize a companion `pixtral` `mmproj-*.gguf` (`BF16` or `Q8_0`)
    /// into host FP32 buffers for independent CPU parity reference.
    pub fn load_from_mmproj(
        mmproj_path: &Path,
        expected_text_hidden_size: usize,
    ) -> Result<Self, MistralLarge5VisionError> {
        let meta = inspect_mmproj_gguf(mmproj_path)
            .map_err(|e| MistralLarge5VisionError::InvalidWeights(e.to_string()))?;
        let file = GgufFile::open(mmproj_path)
            .map_err(|e| MistralLarge5VisionError::InvalidWeights(e.to_string()))?;
        let vcfg = MistralLarge5VisionConfig::from_mmproj_metadata(
            &meta,
            &file,
            expected_text_hidden_size,
        )
        .map_err(|e| MistralLarge5VisionError::InvalidWeights(e.to_string()))?;

        let vh = vcfg.hidden_size;
        let vi = vcfg.intermediate_size;
        let th = expected_text_hidden_size;
        let patch_in = 3 * vcfg.patch_size * vcfg.patch_size;
        let merged_in = vcfg.merged_hidden_size();

        let read_mat = |name: &str,
                        out_f: usize,
                        in_f: usize|
         -> Result<Vec<f32>, MistralLarge5VisionError> {
            let info = file.tensor(name).ok_or_else(|| {
                MistralLarge5VisionError::InvalidWeights(format!("missing mmproj tensor '{name}'"))
            })?;
            let byte_len = usize::try_from(info.byte_len).map_err(|_| {
                MistralLarge5VisionError::InvalidWeights(format!(
                    "mmproj tensor '{name}' byte_len overflow"
                ))
            })?;
            let mut f = File::open(mmproj_path).map_err(|e| {
                MistralLarge5VisionError::InvalidWeights(format!(
                    "cannot open {}: {e}",
                    mmproj_path.display()
                ))
            })?;
            f.seek(SeekFrom::Start(info.data_offset)).map_err(|e| {
                MistralLarge5VisionError::InvalidWeights(format!("seek '{name}': {e}"))
            })?;
            let mut raw = vec![0u8; byte_len];
            f.read_exact(&mut raw).map_err(|e| {
                MistralLarge5VisionError::InvalidWeights(format!("read '{name}': {e}"))
            })?;
            Ok(dequantize_ggml_matrix_to_f32(
                info.ggml_type,
                &raw,
                out_f,
                in_f,
                name,
            )?)
        };

        let read_vec = |name: &str, len: usize| -> Result<Vec<f32>, MistralLarge5VisionError> {
            read_mat(name, 1, len)
        };

        let patch_conv = read_mat("v.patch_embd.weight", vh, patch_in)?;
        let ln_pre = read_vec("v.pre_ln.weight", vh)?;
        let _ = validate_pixtral_vit_norm_tensor("v.pre_ln.weight", &ln_pre)?;

        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        let mut block_means = Vec::with_capacity(vcfg.num_hidden_layers * 2);
        for l in 0..vcfg.num_hidden_layers {
            let ln1_name = format!("v.blk.{l}.ln1.weight");
            let attention_norm = read_vec(&ln1_name, vh)?;
            let (m1, _) = validate_pixtral_vit_norm_tensor(&ln1_name, &attention_norm)?;
            block_means.push(m1);

            let ln2_name = format!("v.blk.{l}.ln2.weight");
            let ffn_norm = read_vec(&ln2_name, vh)?;
            let (m2, _) = validate_pixtral_vit_norm_tensor(&ln2_name, &ffn_norm)?;
            block_means.push(m2);

            layers.push(PixtralVisionBlockCpuWeights {
                attention_norm,
                q_proj: read_mat(&format!("v.blk.{l}.attn_q.weight"), vh, vh)?,
                k_proj: read_mat(&format!("v.blk.{l}.attn_k.weight"), vh, vh)?,
                v_proj: read_mat(&format!("v.blk.{l}.attn_v.weight"), vh, vh)?,
                o_proj: read_mat(&format!("v.blk.{l}.attn_out.weight"), vh, vh)?,
                ffn_norm,
                gate_proj: read_mat(&format!("v.blk.{l}.ffn_gate.weight"), vi, vh)?,
                up_proj: read_mat(&format!("v.blk.{l}.ffn_up.weight"), vi, vh)?,
                down_proj: read_mat(&format!("v.blk.{l}.ffn_down.weight"), vh, vi)?,
            });
        }

        let pre_mm_projector_norm = read_vec("mm.input_norm.weight", vh)?;
        let (mm_mean, _) =
            validate_pixtral_vit_norm_tensor("mm.input_norm.weight", &pre_mm_projector_norm)?;
        validate_pixtral_mmproj_aggregate_norms(&block_means, mm_mean)?;

        let patch_merger = read_mat("mm.patch_merger.weight", vh, merged_in)?;
        let linear_1 = read_mat("mm.1.weight", th, vh)?;
        let linear_2 = read_mat("mm.2.weight", th, th)?;

        Ok(Self {
            vcfg,
            text_hidden_size: th,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            patch_merger,
            linear_1,
            linear_2,
        })
    }
}

fn cpu_linear_f32(x: &[f32], w: &[f32], rows: usize, out_f: usize, in_f: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let acc: f64 = xr
                .iter()
                .zip(wr.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            out[r * out_f + o] = acc as f32;
        }
    }
    out
}

fn cpu_rmsnorm_rows(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    let w64: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
    let mut tmp_in = vec![0.0f64; dim];
    let mut tmp_out = vec![0.0f64; dim];
    for r in 0..rows {
        for i in 0..dim {
            tmp_in[i] = f64::from(x[r * dim + i]);
        }
        let _ = rms_norm_f64(&tmp_in, Some(&w64), f64::from(eps), &mut tmp_out);
        for i in 0..dim {
            out[r * dim + i] = tmp_out[i] as f32;
        }
    }
    out
}

/// Independent FP64-accumulated CPU reference for Pixtral vision + `patch_merge` projector
/// (using HF NeoX half-split 2D RoPE).
pub fn vision_forward_cpu(
    w: &PixtralVisionCpuWeights,
    prepared: &PixtralPreparedImage,
) -> Result<Vec<f32>, MistralLarge5VisionError> {
    vision_forward_cpu_with_rope_layout(w, prepared, PixtralRopeLayout::HfNeoxHalfSplit)
}

/// Independent FP64-accumulated CPU reference for Pixtral vision + `patch_merge` projector
/// with explicit 2D RoPE pairing layout (`HfNeoxHalfSplit` vs GGUF `GgufNormAdjacent`).
pub fn vision_forward_cpu_with_rope_layout(
    w: &PixtralVisionCpuWeights,
    prepared: &PixtralPreparedImage,
    rope_layout: PixtralRopeLayout,
) -> Result<Vec<f32>, MistralLarge5VisionError> {
    let num_patches = prepared.patch_rows * prepared.patch_cols;
    let vh = w.vcfg.hidden_size;
    let vi = w.vcfg.intermediate_size;
    let th = w.text_hidden_size;
    let heads = w.vcfg.num_attention_heads;
    let hd = w.vcfg.head_dim;
    let eps = w.vcfg.rms_norm_eps;
    let patch_in = 3 * w.vcfg.patch_size * w.vcfg.patch_size;

    let mut x = cpu_linear_f32(
        &prepared.patches_chw,
        &w.patch_conv,
        num_patches,
        vh,
        patch_in,
    );
    x = cpu_rmsnorm_rows(&x, &w.ln_pre, num_patches, vh, eps);

    let scale = 1.0 / (hd as f64).sqrt();
    for layer in &w.layers {
        let h = cpu_rmsnorm_rows(&x, &layer.attention_norm, num_patches, vh, eps);
        let mut q = cpu_linear_f32(&h, &layer.q_proj, num_patches, vh, vh);
        let mut k = cpu_linear_f32(&h, &layer.k_proj, num_patches, vh, vh);
        let v = cpu_linear_f32(&h, &layer.v_proj, num_patches, vh, vh);
        match rope_layout {
            PixtralRopeLayout::HfNeoxHalfSplit => {
                apply_pixtral_2d_rope_cpu(
                    &mut q,
                    &prepared.axial_positions,
                    heads,
                    hd,
                    w.vcfg.rope_theta,
                )?;
                apply_pixtral_2d_rope_cpu(
                    &mut k,
                    &prepared.axial_positions,
                    heads,
                    hd,
                    w.vcfg.rope_theta,
                )?;
            }
            PixtralRopeLayout::GgufNormAdjacent => {
                apply_pixtral_2d_rope_gguf_norm_cpu(
                    &mut q,
                    &prepared.axial_positions,
                    heads,
                    hd,
                    w.vcfg.rope_theta,
                )?;
                apply_pixtral_2d_rope_gguf_norm_cpu(
                    &mut k,
                    &prepared.axial_positions,
                    heads,
                    hd,
                    w.vcfg.rope_theta,
                )?;
            }
        }

        let mut attn = vec![0.0f32; num_patches * vh];
        let mut scores = vec![0.0f64; num_patches];
        for hd_i in 0..heads {
            for qi in 0..num_patches {
                let q_off = (qi * heads + hd_i) * hd;
                let mut max_s = f64::NEG_INFINITY;
                for (ki, score_slot) in scores.iter_mut().enumerate().take(num_patches) {
                    let k_off = (ki * heads + hd_i) * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for (ki, &w_score) in scores.iter().enumerate().take(num_patches) {
                        let v_off = (ki * heads + hd_i) * hd;
                        acc += (w_score / sum_exp) * f64::from(v[v_off + d]);
                    }
                    attn[q_off + d] = acc as f32;
                }
            }
        }
        let attn_out = cpu_linear_f32(&attn, &layer.o_proj, num_patches, vh, vh);
        for (dst, src) in x.iter_mut().zip(attn_out.iter()) {
            *dst += *src;
        }

        let h_mlp = cpu_rmsnorm_rows(&x, &layer.ffn_norm, num_patches, vh, eps);
        let gate = cpu_linear_f32(&h_mlp, &layer.gate_proj, num_patches, vi, vh);
        let up = cpu_linear_f32(&h_mlp, &layer.up_proj, num_patches, vi, vh);
        let act: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let sg = g / (1.0 + (-g).exp());
                sg * u
            })
            .collect();
        let mlp_out = cpu_linear_f32(&act, &layer.down_proj, num_patches, vh, vi);
        for (dst, src) in x.iter_mut().zip(mlp_out.iter()) {
            *dst += *src;
        }
    }

    let x_norm = cpu_rmsnorm_rows(&x, &w.pre_mm_projector_norm, num_patches, vh, eps);
    let merge = w.vcfg.spatial_merge_size;
    let merged_tokens = prepared.merged_rows * prepared.merged_cols;
    let merged_in = w.vcfg.merged_hidden_size();
    let merged_concat =
        spatial_merge_channel_major(&x_norm, prepared.patch_rows, prepared.patch_cols, vh, merge)?;
    let merged_h = cpu_linear_f32(
        &merged_concat,
        &w.patch_merger,
        merged_tokens,
        vh,
        merged_in,
    );
    let mut proj1 = cpu_linear_f32(&merged_h, &w.linear_1, merged_tokens, th, vh);
    for v in &mut proj1 {
        *v = gelu_tanh_f32(*v);
    }
    Ok(cpu_linear_f32(&proj1, &w.linear_2, merged_tokens, th, th))
}

/// Pack `[patch_rows * patch_cols, hidden]` patch features into
/// `[(patch_rows / merge) * (patch_cols / merge), hidden * merge * merge]`
/// using upstream Pixtral / `Mistral3PatchMerger` `F.unfold` channel-major
/// `[hidden, merge, merge]` order: `dst[(c * merge + dr) * merge + dc]`.
pub fn spatial_merge_channel_major(
    patches: &[f32],
    patch_rows: usize,
    patch_cols: usize,
    hidden: usize,
    merge: usize,
) -> Result<Vec<f32>, MistralLarge5VisionError> {
    if merge == 0 || !patch_rows.is_multiple_of(merge) || !patch_cols.is_multiple_of(merge) {
        return Err(MistralLarge5VisionError::InvalidInput(format!(
            "spatial_merge_channel_major requires merge > 0 and patch grid ({patch_rows}x{patch_cols}) divisible by merge ({merge})"
        )));
    }
    let expected_len = patch_rows
        .checked_mul(patch_cols)
        .and_then(|n| n.checked_mul(hidden))
        .ok_or_else(|| {
            MistralLarge5VisionError::InvalidInput(
                "spatial_merge_channel_major input length overflow".to_string(),
            )
        })?;
    if patches.len() != expected_len {
        return Err(MistralLarge5VisionError::InvalidInput(format!(
            "spatial_merge_channel_major expected {expected_len} floats, got {}",
            patches.len()
        )));
    }
    let merged_rows = patch_rows / merge;
    let merged_cols = patch_cols / merge;
    let merged_tokens = merged_rows * merged_cols;
    let merged_in = hidden * merge * merge;
    let mut out = vec![0.0f32; merged_tokens * merged_in];
    for mr in 0..merged_rows {
        for mc in 0..merged_cols {
            let dst = &mut out
                [(mr * merged_cols + mc) * merged_in..(mr * merged_cols + mc + 1) * merged_in];
            for c in 0..hidden {
                let c_base = c * merge * merge;
                for dr in 0..merge {
                    let pr = mr * merge + dr;
                    for dc in 0..merge {
                        let pc = mc * merge + dc;
                        dst[c_base + dr * merge + dc] =
                            patches[(pr * patch_cols + pc) * hidden + c];
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_merger_unfold_channel_major_layout() {
        // 4x4 patch grid, hidden = 3, spatial_merge_size = 2 -> 2x2 merged tokens, merged_in = 12.
        // Encode unique value `pr * 1000 + pc * 100 + c` at every `(pr, pc, c)` so any
        // patch-major vs channel-major transposition fails immediately.
        let (patch_rows, patch_cols, hidden, merge) = (4, 4, 3, 2);
        let mut patches = vec![0.0f32; patch_rows * patch_cols * hidden];
        for pr in 0..patch_rows {
            for pc in 0..patch_cols {
                for c in 0..hidden {
                    patches[(pr * patch_cols + pc) * hidden + c] =
                        (pr * 1000 + pc * 100 + c) as f32;
                }
            }
        }
        let merged = spatial_merge_channel_major(&patches, patch_rows, patch_cols, hidden, merge)
            .expect("valid patch merge");
        assert!(
            matches!(
                spatial_merge_channel_major(&patches, patch_rows, patch_cols, hidden, 0),
                Err(MistralLarge5VisionError::InvalidInput(_))
            ),
            "zero merge size must return typed InvalidInput error"
        );
        assert!(
            matches!(
                spatial_merge_channel_major(&patches, patch_rows, patch_cols + 1, hidden, merge),
                Err(MistralLarge5VisionError::InvalidInput(_))
            ),
            "non-divisible patch grid must return typed InvalidInput error"
        );
        assert!(
            matches!(
                spatial_merge_channel_major(
                    &patches[..patches.len() - hidden],
                    patch_rows,
                    patch_cols,
                    hidden,
                    merge,
                ),
                Err(MistralLarge5VisionError::InvalidInput(_))
            ),
            "input length mismatch must return typed InvalidInput error"
        );
        assert_eq!(merged.len(), 4 * 12);
        for mr in 0..2 {
            for mc in 0..2 {
                let row = &merged[(mr * 2 + mc) * 12..(mr * 2 + mc + 1) * 12];
                for c in 0..hidden {
                    for dr in 0..merge {
                        for dc in 0..merge {
                            let expected =
                                ((mr * merge + dr) * 1000 + (mc * merge + dc) * 100 + c) as f32;
                            assert_eq!(
                                row[(c * merge + dr) * merge + dc],
                                expected,
                                "mismatch at mr={mr} mc={mc} c={c} dr={dr} dc={dc}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pixtral_2d_rope_matches_hf_rotate_half_golden() {
        // Independent HF Pixtral golden for head_dim = 4, theta = 10_000.0:
        // freqs[0] = 10000^(-0/4) = 1.0 (row), freqs[1] = 10000^(-2/4) = 0.01 (col).
        // For position (py=2, px=3), cos_t = [cos(2.0), cos(0.03)], sin_t = [sin(2.0), sin(0.03)].
        // rotate_half([x0, x1, x2, x3]) = [-x2, -x3, x0, x1].
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        apply_pixtral_2d_rope_cpu(&mut x, &[[2, 3]], 1, 4, 10_000.0).expect("2d rope");
        let ch = 2.0_f64.cos() as f32;
        let sh = 2.0_f64.sin() as f32;
        let cw = 0.03_f64.cos() as f32;
        let sw = 0.03_f64.sin() as f32;
        let expected = [
            1.0 * ch - 3.0 * sh,
            2.0 * cw - 4.0 * sw,
            3.0 * ch + 1.0 * sh,
            4.0 * cw + 2.0 * sw,
        ];
        for (i, (&got, &want)) in x.iter().zip(expected.iter()).enumerate() {
            assert!((got - want).abs() < 1e-6, "dim {i}: got {got} want {want}");
        }
    }
}
