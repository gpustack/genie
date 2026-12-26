#![forbid(unsafe_code)]

//! Native Apple Silicon Metal `deepseek41v` ViT encoder and 3×3 spatial-unfold
//! aligner (`BF16` and `Q8_0` `mmproj` GGUF).
//!
//! # Architecture (`PROJECTOR_TYPE_DEEPSEEK41V`, verified against `llama.cpp`)
//! - **Patch embedding**: `v.patch_embd.weight` (`[P, P, 3, D]`, `F32`) applied
//!   as stride-`P` Conv2D over CHW normalized RGB patches (`[c, dy, dx]` feature
//!   order) plus `v.patch_embd.bias` (`[D]`, `F32`), with no learned positional
//!   embedding or CLS token.
//! - **Native-resolution ViT blocks** (`v.blk.{0..block_count}`):
//!   - Pre-RMSNorm `ln1` (`eps = layer_norm_epsilon`, canonical `1e-6`).
//!   - Fused `attn_qkv` (`[D, 3*D]`, `BF16` or `Q8_0`) + `attn_qkv.bias` (`[3*D]`,
//!     `F32`) laid out as 3 contiguous `[D]` slices `[Q, K, V]` per token row.
//!   - 2D Vision RoPE (`GGML_ROPE_TYPE_VISION`, `theta = 10000.0`,
//!     `sections = [head_dim/4, head_dim/4, 0, 0]`) via `vision_axial_rope` with
//!     `(patch_row, patch_col)` coordinates and split-half `(low, low + head_dim/2)`
//!     pairing.
//!   - Full bidirectional self-attention across all image patches via
//!     `vision_seg_attention` / `vision_seg_attention_mma_d64`.
//!   - `attn_out` (`[D, D]`) + `attn_out.bias` (`[D]`) + residual add.
//!   - Pre-RMSNorm `ln2`, unclamped SwiGLU FFN (`ffn_gate`, `ffn_up`, `ffn_down`,
//!     no biases) via `swiglu_bias_f32`, + residual add.
//! - **Post-norm**: `v.post_ln.weight` (`RMSNorm`).
//! - **Aligner**:
//!   - Right/bottom zero-padding of the `[patch_rows, patch_cols, D]` grid to
//!     multiples of `scale_factor` (`3`), followed by `F.unfold` (`im2col`) with
//!     channel-major feature order `c * (s * s) + dy * s + dx`.
//!   - 2-layer exact-ERF GELU MLP (`mm.1` + bias -> `vision_gelu_exact` -> `mm.2`
//!     + bias).
//! - **Reading-order sentinel assembly**:
//!   `[START] ([IMAGE]*merged_cols [NEWLINE])*merged_rows [END]` using
//!   `v.token_embd.img_start`, `v.image_newline`, and `v.token_embd.img_end`
//!   (`F32`), yielding `merged_rows * (merged_cols + 1) + 2` embeddings of width
//!   `projection_dim`.

use std::collections::HashSet;
use std::fmt;
use std::mem::size_of;
use std::path::Path;

use blocks::gguf::{
    inspect_mmproj_gguf, GgmlType, GgufError, GgufFile, GgufTensorInfo, MmprojHeaderMetadata,
    MmprojPrecision,
};
use metal::nn::conformer::{
    encode_swiglu_bias_f32, ParamDtype, SwigluBiasLaunch, SWIGLU_BIAS_F32_KERNEL,
};
use metal::nn::ggml_linear::{
    encode_ggml_f32_to_f16, encode_ggml_linear, encode_ggml_linear_f16, GgmlLinearScratch,
    GgmlLinearShape, GgmlWeight, GgmlWeightFormat, GGML_Q8_0_DEQUANT_F16_TILED_KERNEL,
    GGML_Q8_0_F16_MATMUL_M64_KERNEL, GGML_Q8_0_F16_SKINNY_R8_KERNEL, GGML_Q8_0_F32_GEMV_R1_KERNEL,
    GGML_Q8_0_F32_GEMV_R4_KERNEL, GGML_TILED_DEQUANT_MIN_ROWS,
};
use metal::nn::loop_ops::{
    encode_add_f32, encode_bf16_matmul_f32, encode_f32_matmul_row, ADD_VEC4_F32_KERNEL,
};
use metal::nn::{
    encode_rmsnorm, encode_vision_axial_rope, encode_vision_bias, encode_vision_gelu,
    encode_vision_segment_attention, Buffer, Device, Encoder, GpuError, VisionAttentionShape,
    VisionBiasShape, VisionError as MetalVisionError, VisionRopeShape, F16_MATMUL_MMA_TILED_KERNEL,
    MMA_F32_TO_F16_KERNEL, RMSNORM_KERNEL, VISION_AXIAL_ROPE_KERNEL, VISION_BIAS_KERNEL,
    VISION_GELU_EXACT_KERNEL, VISION_SEG_ATTENTION_KERNEL,
};

use crate::config::{DeepSeekV4ConfigError, DeepSeekV4VisionConfig};
use crate::mmap::{MappedShard, MmapError};
use crate::vision_preprocess::{
    preprocess_encoded_image, DeepSeekV4VisionPreprocessConfig, PreprocessedDeepSeekV4Image,
    VisionPreprocessError,
};

const ADD_F32_KERNEL: &str = "add_f32";
const F32_MATMUL_ROW_KERNEL: &str = "f32_matmul_row";
const BF16_MATMUL_ROW_F32_KERNEL: &str = "bf16_matmul_row_f32";
const BF16_MATMUL_TILE_F32_KERNEL: &str = "bf16_matmul_tile_f32";
const VISION_SEG_ATTENTION_MMA_D64_KERNEL: &str = "vision_seg_attention_mma_d64";

/// Cap on transient `Q8_0` tiled FP16 dequant scratch per `encode_preprocessed`
/// call (`16 MiB`), keeping peak UMA bounded on 64 GiB Macs while still paneling
/// `mm.1` (`9216 -> 5120`) and every ViT projection cleanly.
const VISION_MAX_TILED_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

/// Errors returned by `deepseek41v` vision weight loading and Metal execution.
#[derive(Debug)]
pub enum DeepSeekV4VisionError {
    /// GGUF header inspection or parsing error.
    Gguf(GgufError),
    /// Vision metadata or geometry validation error.
    Config(DeepSeekV4ConfigError),
    /// `mmproj` file mapping or `maxBufferLength` zero-copy binding error.
    Mmap(MmapError),
    /// Metal GPU buffer or dispatch error.
    Gpu(GpuError),
    /// Shipped Metal vision primitive validation or dispatch error.
    MetalVision(MetalVisionError),
    /// Image decoding or preprocessing error.
    Preprocess(VisionPreprocessError),
    /// Required `mmproj` tensor is absent from the GGUF file.
    MissingTensor(String),
    /// Tensor dimensions disagreed with the validated [`DeepSeekV4VisionConfig`].
    ShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    /// Tensor uses a `ggml_type` unsupported for its role.
    UnsupportedType {
        tensor: String,
        ggml_type: GgmlType,
        role: &'static str,
    },
    /// Malformed or inconsistent runtime input passed to the encoder.
    InvalidInput(String),
}

impl From<GgufError> for DeepSeekV4VisionError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<DeepSeekV4ConfigError> for DeepSeekV4VisionError {
    fn from(err: DeepSeekV4ConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<MmapError> for DeepSeekV4VisionError {
    fn from(err: MmapError) -> Self {
        Self::Mmap(err)
    }
}

impl From<GpuError> for DeepSeekV4VisionError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl From<MetalVisionError> for DeepSeekV4VisionError {
    fn from(err: MetalVisionError) -> Self {
        Self::MetalVision(err)
    }
}

impl From<VisionPreprocessError> for DeepSeekV4VisionError {
    fn from(err: VisionPreprocessError) -> Self {
        Self::Preprocess(err)
    }
}

impl fmt::Display for DeepSeekV4VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => fmt::Display::fmt(err, f),
            Self::Config(err) => fmt::Display::fmt(err, f),
            Self::Mmap(err) => fmt::Display::fmt(err, f),
            Self::Gpu(err) => fmt::Display::fmt(err, f),
            Self::MetalVision(err) => write!(f, "metal vision kernel error: {err}"),
            Self::Preprocess(err) => fmt::Display::fmt(err, f),
            Self::MissingTensor(name) => {
                write!(f, "missing required deepseek41v mmproj tensor '{name}'")
            }
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "mmproj tensor '{tensor}' shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::UnsupportedType {
                tensor,
                ggml_type,
                role,
            } => write!(
                f,
                "mmproj tensor '{tensor}' uses unsupported ggml_type {ggml_type} for {role}"
            ),
            Self::InvalidInput(msg) => write!(f, "invalid deepseek41v vision input: {msg}"),
        }
    }
}

impl std::error::Error for DeepSeekV4VisionError {}

/// Collect every Metal kernel required to execute [`DeepSeekV4VisionEncoder`]
/// across both `BF16` and `Q8_0` `mmproj` weights.
pub fn required_deepseek_v4_vision_kernels() -> Vec<&'static str> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let candidates = [
        F32_MATMUL_ROW_KERNEL,
        BF16_MATMUL_ROW_F32_KERNEL,
        BF16_MATMUL_TILE_F32_KERNEL,
        RMSNORM_KERNEL,
        ADD_F32_KERNEL,
        ADD_VEC4_F32_KERNEL,
        SWIGLU_BIAS_F32_KERNEL,
        VISION_BIAS_KERNEL,
        VISION_AXIAL_ROPE_KERNEL,
        VISION_SEG_ATTENTION_KERNEL,
        VISION_SEG_ATTENTION_MMA_D64_KERNEL,
        VISION_GELU_EXACT_KERNEL,
        MMA_F32_TO_F16_KERNEL,
        F16_MATMUL_MMA_TILED_KERNEL,
        GGML_Q8_0_F32_GEMV_R1_KERNEL,
        GGML_Q8_0_F32_GEMV_R4_KERNEL,
        GGML_Q8_0_F16_SKINNY_R8_KERNEL,
        GGML_Q8_0_F16_MATMUL_M64_KERNEL,
        GGML_Q8_0_DEQUANT_F16_TILED_KERNEL,
    ];
    for name in candidates {
        if seen.insert(name) {
            out.push(name);
        }
    }
    out
}

/// Bound 2D `mmproj` linear matrix (`[out_features, in_features]`), supporting
/// per-tensor `BF16` and `Q8_0` dispatch inside a single whole-shard buffer.
enum VisionLinearWeight {
    Bf16 {
        buffer: Buffer,
        out_features: usize,
        in_features: usize,
    },
    Q8_0 {
        byte_offset: u64,
        out_features: usize,
        in_features: usize,
    },
}

impl VisionLinearWeight {
    const fn is_q8_0(&self) -> bool {
        matches!(self, Self::Q8_0 { .. })
    }

    fn encode(
        &self,
        encoder: &Encoder<'_>,
        shard_buffer: &Buffer,
        rows: usize,
        x_f32: &Buffer,
        out_f32: &Buffer,
        scratch: GgmlLinearScratch<'_>,
    ) -> Result<(), DeepSeekV4VisionError> {
        match *self {
            Self::Bf16 {
                ref buffer,
                out_features,
                in_features,
            } => {
                encode_bf16_matmul_f32(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    x_f32,
                    buffer,
                    out_f32,
                )?;
            }
            Self::Q8_0 {
                byte_offset,
                out_features,
                in_features,
            } => {
                let shape =
                    GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows, out_features, in_features)?;
                let weight = GgmlWeight::new(GgmlWeightFormat::Q8_0, shard_buffer, byte_offset);
                let _ = encode_ggml_linear(encoder, shape, x_f32, weight, out_f32, scratch)?;
            }
        }
        Ok(())
    }

    fn encode_q8_0_f16(
        &self,
        encoder: &Encoder<'_>,
        shard_buffer: &Buffer,
        rows: usize,
        x_half: &Buffer,
        out_f32: &Buffer,
        w_tiled: Option<&Buffer>,
    ) -> Result<(), DeepSeekV4VisionError> {
        match *self {
            Self::Q8_0 {
                byte_offset,
                out_features,
                in_features,
            } => {
                let shape =
                    GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows, out_features, in_features)?;
                let weight = GgmlWeight::new(GgmlWeightFormat::Q8_0, shard_buffer, byte_offset);
                let _ = encode_ggml_linear_f16(encoder, shape, x_half, weight, out_f32, w_tiled)?;
                Ok(())
            }
            Self::Bf16 { .. } => Err(DeepSeekV4VisionError::InvalidInput(
                "encode_q8_0_f16 called on BF16 weight".to_owned(),
            )),
        }
    }
}

struct VisionBlockWeights {
    ln1_weight: Buffer,
    q_weight: VisionLinearWeight,
    k_weight: VisionLinearWeight,
    v_weight: VisionLinearWeight,
    qkv_bias: Buffer,
    attn_out_weight: VisionLinearWeight,
    attn_out_bias: Buffer,
    ln2_weight: Buffer,
    ffn_gate_weight: VisionLinearWeight,
    ffn_up_weight: VisionLinearWeight,
    ffn_down_weight: VisionLinearWeight,
}

/// Resident Metal `deepseek41v` visual encoder & 3×3 spatial-unfold aligner.
///
/// Weights live in a single zero-copy `MAP_PRIVATE` Metal buffer bound to the
/// `mmproj` GGUF file. All intermediate activation scratch buffers are allocated
/// transiently per [`Self::encode_preprocessed`] call and released immediately on
/// return (`0 B` idle scratch UMA).
pub struct DeepSeekV4VisionEncoder {
    metadata: MmprojHeaderMetadata,
    config: DeepSeekV4VisionConfig,
    shard_buffer: Buffer,
    resident_weight_bytes: u64,
    has_q8_0_vit: bool,
    has_q8_0_aligner: bool,

    patch_embd_weight: Buffer,
    patch_embd_bias: Buffer,
    blocks: Vec<VisionBlockWeights>,
    post_ln_weight: Buffer,
    mm1_weight: VisionLinearWeight,
    mm1_bias: Buffer,
    mm2_weight: VisionLinearWeight,
    mm2_bias: Buffer,

    img_start_f32: Vec<f32>,
    img_end_f32: Vec<f32>,
    image_newline_f32: Vec<f32>,
}

impl DeepSeekV4VisionEncoder {
    /// Open, validate, and zero-copy bind a `deepseek41v` `mmproj` GGUF file
    /// (`BF16` or `Q8_0`) on `device`.
    pub fn open(
        device: &Device,
        mmproj_path: impl AsRef<Path>,
        expected_projection_dim: usize,
    ) -> Result<Self, DeepSeekV4VisionError> {
        let path = mmproj_path.as_ref();
        let metadata = inspect_mmproj_gguf(path)?;
        let config =
            DeepSeekV4VisionConfig::from_mmproj_metadata(&metadata, expected_projection_dim)?;
        let file = GgufFile::open(path)?;

        let p = config.patch_size as u64;
        let d = config.embedding_length;
        let d_u64 = d as u64;
        let ff = config.feed_forward_length;
        let ff_u64 = ff as u64;
        let aligner_in = config.aligner_in_features();
        let aligner_in_u64 = aligner_in as u64;
        let proj = config.projection_dim;
        let proj_u64 = proj as u64;

        // Validate every required tensor descriptor (name, exact shape, dtype)
        // before mapping the file or allocating GPU resources.
        let patch_w_info = require_f32_tensor(
            &file,
            "v.patch_embd.weight",
            &[p, p, 3, d_u64],
            "patch embedding weight",
        )?;
        let patch_b_info =
            require_f32_tensor(&file, "v.patch_embd.bias", &[d_u64], "patch embedding bias")?;

        struct RawBlockInfos<'a> {
            ln1: &'a GgufTensorInfo,
            qkv_w: &'a GgufTensorInfo,
            qkv_b: &'a GgufTensorInfo,
            out_w: &'a GgufTensorInfo,
            out_b: &'a GgufTensorInfo,
            ln2: &'a GgufTensorInfo,
            gate_w: &'a GgufTensorInfo,
            up_w: &'a GgufTensorInfo,
            down_w: &'a GgufTensorInfo,
        }

        let mut raw_blocks = Vec::with_capacity(config.block_count);
        for block_idx in 0..config.block_count {
            let ln1_name = format!("v.blk.{block_idx}.ln1.weight");
            let qkv_w_name = format!("v.blk.{block_idx}.attn_qkv.weight");
            let qkv_b_name = format!("v.blk.{block_idx}.attn_qkv.bias");
            let out_w_name = format!("v.blk.{block_idx}.attn_out.weight");
            let out_b_name = format!("v.blk.{block_idx}.attn_out.bias");
            let ln2_name = format!("v.blk.{block_idx}.ln2.weight");
            let gate_w_name = format!("v.blk.{block_idx}.ffn_gate.weight");
            let up_w_name = format!("v.blk.{block_idx}.ffn_up.weight");
            let down_w_name = format!("v.blk.{block_idx}.ffn_down.weight");

            raw_blocks.push(RawBlockInfos {
                ln1: require_f32_tensor(&file, &ln1_name, &[d_u64], "ViT ln1 weight")?,
                qkv_w: require_matrix_tensor(
                    &file,
                    &qkv_w_name,
                    &[d_u64, 3 * d_u64],
                    "ViT attn_qkv weight",
                )?,
                qkv_b: require_f32_tensor(&file, &qkv_b_name, &[3 * d_u64], "ViT attn_qkv bias")?,
                out_w: require_matrix_tensor(
                    &file,
                    &out_w_name,
                    &[d_u64, d_u64],
                    "ViT attn_out weight",
                )?,
                out_b: require_f32_tensor(&file, &out_b_name, &[d_u64], "ViT attn_out bias")?,
                ln2: require_f32_tensor(&file, &ln2_name, &[d_u64], "ViT ln2 weight")?,
                gate_w: require_matrix_tensor(
                    &file,
                    &gate_w_name,
                    &[d_u64, ff_u64],
                    "ViT ffn_gate weight",
                )?,
                up_w: require_matrix_tensor(
                    &file,
                    &up_w_name,
                    &[d_u64, ff_u64],
                    "ViT ffn_up weight",
                )?,
                down_w: require_matrix_tensor(
                    &file,
                    &down_w_name,
                    &[ff_u64, d_u64],
                    "ViT ffn_down weight",
                )?,
            });
        }

        let post_ln_info =
            require_f32_tensor(&file, "v.post_ln.weight", &[d_u64], "ViT post_ln weight")?;
        let mm1_w_info = require_matrix_tensor(
            &file,
            "mm.1.weight",
            &[aligner_in_u64, proj_u64],
            "aligner mm.1 weight",
        )?;
        let mm1_b_info = require_f32_tensor(&file, "mm.1.bias", &[proj_u64], "aligner mm.1 bias")?;
        let mm2_w_info = require_matrix_tensor(
            &file,
            "mm.2.weight",
            &[proj_u64, proj_u64],
            "aligner mm.2 weight",
        )?;
        let mm2_b_info = require_f32_tensor(&file, "mm.2.bias", &[proj_u64], "aligner mm.2 bias")?;
        let img_start_info = require_f32_tensor(
            &file,
            "v.token_embd.img_start",
            &[proj_u64],
            "image start sentinel embedding",
        )?;
        let img_end_info = require_f32_tensor(
            &file,
            "v.token_embd.img_end",
            &[proj_u64],
            "image end sentinel embedding",
        )?;
        let img_newline_info = require_f32_tensor(
            &file,
            "v.image_newline",
            &[proj_u64],
            "image newline sentinel embedding",
        )?;

        let mapped = MappedShard::open(path)?;
        let shard_buffer = mapped.bind_zero_copy_readonly(device)?;
        let resident_weight_bytes = DeepSeekV4VisionConfig::mmproj_resident_bytes(&file);

        let patch_embd_weight = slice_tensor_buffer(&shard_buffer, patch_w_info)?;
        let patch_embd_bias = slice_tensor_buffer(&shard_buffer, patch_b_info)?;

        let mut has_q8_0_vit = false;
        let mut blocks = Vec::with_capacity(raw_blocks.len());
        for raw in raw_blocks {
            let (q_weight, k_weight, v_weight) = split_qkv_linear(&shard_buffer, raw.qkv_w, d)?;
            let attn_out_weight = bind_linear(&shard_buffer, raw.out_w, d, d)?;
            let ffn_gate_weight = bind_linear(&shard_buffer, raw.gate_w, ff, d)?;
            let ffn_up_weight = bind_linear(&shard_buffer, raw.up_w, ff, d)?;
            let ffn_down_weight = bind_linear(&shard_buffer, raw.down_w, d, ff)?;

            has_q8_0_vit |= q_weight.is_q8_0()
                || attn_out_weight.is_q8_0()
                || ffn_gate_weight.is_q8_0()
                || ffn_up_weight.is_q8_0()
                || ffn_down_weight.is_q8_0();

            blocks.push(VisionBlockWeights {
                ln1_weight: slice_tensor_buffer(&shard_buffer, raw.ln1)?,
                q_weight,
                k_weight,
                v_weight,
                qkv_bias: slice_tensor_buffer(&shard_buffer, raw.qkv_b)?,
                attn_out_weight,
                attn_out_bias: slice_tensor_buffer(&shard_buffer, raw.out_b)?,
                ln2_weight: slice_tensor_buffer(&shard_buffer, raw.ln2)?,
                ffn_gate_weight,
                ffn_up_weight,
                ffn_down_weight,
            });
        }

        let post_ln_weight = slice_tensor_buffer(&shard_buffer, post_ln_info)?;
        let mm1_weight = bind_linear(&shard_buffer, mm1_w_info, proj, aligner_in)?;
        let mm1_bias = slice_tensor_buffer(&shard_buffer, mm1_b_info)?;
        let mm2_weight = bind_linear(&shard_buffer, mm2_w_info, proj, proj)?;
        let mm2_bias = slice_tensor_buffer(&shard_buffer, mm2_b_info)?;
        let has_q8_0_aligner = mm1_weight.is_q8_0() || mm2_weight.is_q8_0();

        let img_start_f32 = read_host_f32_tensor(mapped.as_slice(), img_start_info)?;
        let img_end_f32 = read_host_f32_tensor(mapped.as_slice(), img_end_info)?;
        let image_newline_f32 = read_host_f32_tensor(mapped.as_slice(), img_newline_info)?;

        Ok(Self {
            metadata,
            config,
            shard_buffer,
            resident_weight_bytes,
            has_q8_0_vit,
            has_q8_0_aligner,
            patch_embd_weight,
            patch_embd_bias,
            blocks,
            post_ln_weight,
            mm1_weight,
            mm1_bias,
            mm2_weight,
            mm2_bias,
            img_start_f32,
            img_end_f32,
            image_newline_f32,
        })
    }

    /// Exact sum of tensor payload bytes resident for this `mmproj` encoder.
    pub const fn resident_weight_bytes(&self) -> u64 {
        self.resident_weight_bytes
    }

    /// Validated `deepseek41v` visual encoder & aligner configuration.
    pub const fn config(&self) -> &DeepSeekV4VisionConfig {
        &self.config
    }

    /// Inferred 2D matrix precision (`Bf16` or `Q8_0`).
    pub const fn precision(&self) -> MmprojPrecision {
        self.metadata.precision
    }

    /// Raw GGUF header metadata parsed from the `mmproj` file.
    pub const fn metadata(&self) -> &MmprojHeaderMetadata {
        &self.metadata
    }

    /// Image preprocessing configuration derived from this `mmproj` metadata.
    pub const fn preprocess_config(&self) -> DeepSeekV4VisionPreprocessConfig {
        self.config.preprocess_config()
    }

    /// Encode a [`PreprocessedDeepSeekV4Image`] on Metal `device`, returning
    /// `[grid.token_count * config.projection_dim]` FP32 embeddings in reading
    /// order (`[START] ([IMAGE]*merged_cols [NEWLINE])*merged_rows [END]`).
    pub fn encode_preprocessed(
        &self,
        device: &Device,
        image: &PreprocessedDeepSeekV4Image,
    ) -> Result<Vec<f32>, DeepSeekV4VisionError> {
        validate_preprocessed_image(image, &self.config)?;

        let grid = image.grid;
        let patch_rows = grid.patch_rows;
        let patch_cols = grid.patch_cols;
        let n_patches = patch_rows.checked_mul(patch_cols).ok_or_else(|| {
            DeepSeekV4VisionError::InvalidInput("patch_rows * patch_cols overflow".to_owned())
        })?;
        let d = self.config.embedding_length;
        let ff = self.config.feed_forward_length;
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let eps = self.config.layer_norm_epsilon;
        let s = self.config.projector_scale_factor;
        let aligner_in = self.config.aligner_in_features();
        let proj = self.config.projection_dim;

        // Stage 1: Patchify on CPU + Patch Conv2D + ViT blocks + post_ln on Metal.
        // Scoped so all ViT scratch buffers are released before Stage 2 allocates.
        let vit_out_f32: Vec<f32> = {
            let packed_patches = pack_patches_chw_f32(image, self.config.patch_size)?;
            let positions_bytes = build_patch_positions_le_bytes(patch_rows, patch_cols)?;

            let patches_buf = untracked_f32_buffer(device, &packed_patches)?;
            let positions_buf = untracked_bytes_buffer(device, &positions_bytes)?;

            let nd_bytes = checked_f32_bytes(n_patches, d, "vit [n_patches, d]")?;
            let nff_bytes = checked_f32_bytes(n_patches, ff, "vit [n_patches, ff]")?;
            let nd_aligned = align_up_16(nd_bytes)?;
            let nff_aligned = align_up_16(nff_bytes)?;
            let qkv_work_bytes = nd_aligned.checked_mul(3).ok_or_else(|| {
                DeepSeekV4VisionError::InvalidInput("qkv scratch overflow".into())
            })?;
            let ffn_work_bytes = nff_aligned.checked_mul(2).ok_or_else(|| {
                DeepSeekV4VisionError::InvalidInput("ffn scratch overflow".into())
            })?;
            let work_bytes = qkv_work_bytes.max(ffn_work_bytes);

            let x_buf = device.buffer_untracked(nd_bytes)?;
            let h_buf = device.buffer_untracked(nd_bytes)?;
            let work_buf = device.buffer_untracked(work_bytes)?;

            let q_buf = work_buf.byte_slice(0, nd_bytes)?;
            let k_buf = work_buf.byte_slice(nd_aligned, nd_bytes)?;
            let v_buf = work_buf.byte_slice(nd_aligned * 2, nd_bytes)?;
            let gate_buf = work_buf.byte_slice(0, nff_bytes)?;
            let up_buf = work_buf.byte_slice(nff_aligned, nff_bytes)?;

            let x_half_buf = if self.has_q8_0_vit && n_patches >= 5 {
                let max_in = d.max(ff);
                let bytes = checked_f16_bytes(n_patches, max_in, "vit q8_0 x_half")?;
                Some(device.buffer_untracked(bytes)?)
            } else {
                None
            };
            let w_tiled_buf = if self.has_q8_0_vit
                && n_patches >= GGML_TILED_DEQUANT_MIN_ROWS
                && device.supports_f16_matmul_mma_tiled()
            {
                let max_out = d.max(ff);
                let max_in = d.max(ff);
                allocate_tiled_scratch(device, max_out, max_in)?
            } else {
                None
            };
            let q8_scratch = GgmlLinearScratch {
                x_half: x_half_buf.as_ref(),
                w_tiled: w_tiled_buf.as_ref(),
            };

            let patch_in = self.config.patch_in_features();
            let bias_d_shape = VisionBiasShape::new(n_patches, d)?;
            let q_bias_shape = VisionBiasShape::with_bias_offset(n_patches, d, 0)?;
            let k_bias_shape =
                VisionBiasShape::with_bias_offset(n_patches, d, d * size_of::<f32>())?;
            let v_bias_shape =
                VisionBiasShape::with_bias_offset(n_patches, d, 2 * d * size_of::<f32>())?;
            let rope_shape = VisionRopeShape::new(n_patches, heads, head_dim)?;
            let attn_shape = VisionAttentionShape::new(n_patches, heads, head_dim, 1)?;
            let cu_seqlens = [
                0u32,
                u32::try_from(n_patches).map_err(|_| {
                    DeepSeekV4VisionError::InvalidInput("n_patches exceeds u32::MAX".to_owned())
                })?,
            ];

            {
                let _guard = device.active_work_guard();
                let enc = device.encode()?;
                let res: Result<(), DeepSeekV4VisionError> = (|| {
                    encode_f32_matmul_row(
                        &enc,
                        n_patches,
                        d,
                        patch_in,
                        &patches_buf,
                        &self.patch_embd_weight,
                        &x_buf,
                    )?;
                    encode_vision_bias(&enc, bias_d_shape, &x_buf, &self.patch_embd_bias, &x_buf)?;

                    for block in &self.blocks {
                        encode_rmsnorm(&enc, &x_buf, &block.ln1_weight, &h_buf, d, n_patches, eps)?;

                        if block.q_weight.is_q8_0() && n_patches >= 5 {
                            let x_half = x_half_buf.as_ref().ok_or_else(|| {
                                DeepSeekV4VisionError::InvalidInput(
                                    "missing x_half scratch for Q8_0 QKV".to_owned(),
                                )
                            })?;
                            encode_ggml_f32_to_f16(&enc, n_patches, d, &h_buf, x_half)?;
                            block.q_weight.encode_q8_0_f16(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                x_half,
                                &q_buf,
                                w_tiled_buf.as_ref(),
                            )?;
                            block.k_weight.encode_q8_0_f16(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                x_half,
                                &k_buf,
                                w_tiled_buf.as_ref(),
                            )?;
                            block.v_weight.encode_q8_0_f16(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                x_half,
                                &v_buf,
                                w_tiled_buf.as_ref(),
                            )?;
                        } else {
                            block.q_weight.encode(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                &h_buf,
                                &q_buf,
                                q8_scratch,
                            )?;
                            block.k_weight.encode(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                &h_buf,
                                &k_buf,
                                q8_scratch,
                            )?;
                            block.v_weight.encode(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                &h_buf,
                                &v_buf,
                                q8_scratch,
                            )?;
                        }

                        encode_vision_bias(&enc, q_bias_shape, &q_buf, &block.qkv_bias, &q_buf)?;
                        encode_vision_bias(&enc, k_bias_shape, &k_buf, &block.qkv_bias, &k_buf)?;
                        encode_vision_bias(&enc, v_bias_shape, &v_buf, &block.qkv_bias, &v_buf)?;

                        encode_vision_axial_rope(&enc, rope_shape, &q_buf, &positions_buf, &q_buf)?;
                        encode_vision_axial_rope(&enc, rope_shape, &k_buf, &positions_buf, &k_buf)?;

                        encode_vision_segment_attention(
                            &enc,
                            attn_shape,
                            &q_buf,
                            &k_buf,
                            &v_buf,
                            &cu_seqlens,
                            &h_buf,
                        )?;

                        block.attn_out_weight.encode(
                            &enc,
                            &self.shard_buffer,
                            n_patches,
                            &h_buf,
                            &q_buf,
                            q8_scratch,
                        )?;
                        encode_vision_bias(
                            &enc,
                            bias_d_shape,
                            &q_buf,
                            &block.attn_out_bias,
                            &q_buf,
                        )?;
                        encode_add_f32(&enc, &x_buf, &q_buf, &x_buf, n_patches * d)?;

                        encode_rmsnorm(&enc, &x_buf, &block.ln2_weight, &h_buf, d, n_patches, eps)?;

                        if block.ffn_gate_weight.is_q8_0()
                            && block.ffn_up_weight.is_q8_0()
                            && n_patches >= 5
                        {
                            let x_half = x_half_buf.as_ref().ok_or_else(|| {
                                DeepSeekV4VisionError::InvalidInput(
                                    "missing x_half scratch for Q8_0 FFN".to_owned(),
                                )
                            })?;
                            encode_ggml_f32_to_f16(&enc, n_patches, d, &h_buf, x_half)?;
                            block.ffn_gate_weight.encode_q8_0_f16(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                x_half,
                                &gate_buf,
                                w_tiled_buf.as_ref(),
                            )?;
                            block.ffn_up_weight.encode_q8_0_f16(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                x_half,
                                &up_buf,
                                w_tiled_buf.as_ref(),
                            )?;
                        } else {
                            block.ffn_gate_weight.encode(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                &h_buf,
                                &gate_buf,
                                q8_scratch,
                            )?;
                            block.ffn_up_weight.encode(
                                &enc,
                                &self.shard_buffer,
                                n_patches,
                                &h_buf,
                                &up_buf,
                                q8_scratch,
                            )?;
                        }

                        encode_swiglu_bias_f32(
                            &enc,
                            &SwigluBiasLaunch {
                                rows: n_patches,
                                cols: ff,
                                gate_bias_dtype: ParamDtype::F32,
                                up_bias_dtype: ParamDtype::F32,
                                gate: &gate_buf,
                                up: &up_buf,
                                gate_bias: None,
                                up_bias: None,
                                out: &gate_buf,
                            },
                        )?;

                        block.ffn_down_weight.encode(
                            &enc,
                            &self.shard_buffer,
                            n_patches,
                            &gate_buf,
                            &h_buf,
                            q8_scratch,
                        )?;
                        encode_add_f32(&enc, &x_buf, &h_buf, &x_buf, n_patches * d)?;
                    }

                    encode_rmsnorm(
                        &enc,
                        &x_buf,
                        &self.post_ln_weight,
                        &h_buf,
                        d,
                        n_patches,
                        eps,
                    )?;
                    Ok(())
                })();
                let fin = enc.finish();
                res?;
                fin?;
            }

            h_buf.read_f32()?
        };

        // Stage 2: Zero-padded s x s spatial unfold (F.unfold / im2col order
        // `[c, dy, dx]`) + 2-layer exact-ERF GELU aligner MLP on Metal.
        let n_grid = grid
            .merged_rows
            .checked_mul(grid.merged_cols)
            .ok_or_else(|| {
                DeepSeekV4VisionError::InvalidInput("merged_rows * merged_cols overflow".to_owned())
            })?;
        let aligner_out_f32: Vec<f32> = {
            let unfolded = unfold_spatial_zero_pad_f32(
                &vit_out_f32,
                patch_rows,
                patch_cols,
                d,
                s,
                grid.merged_rows,
                grid.merged_cols,
            )?;

            let unfolded_buf = untracked_f32_buffer(device, &unfolded)?;
            let proj_bytes = checked_f32_bytes(n_grid, proj, "aligner [n_grid, proj]")?;
            let mid_buf = device.buffer_untracked(proj_bytes)?;
            let out_buf = device.buffer_untracked(proj_bytes)?;

            let x_half_buf = if self.has_q8_0_aligner && n_grid >= 5 {
                let max_in = aligner_in.max(proj);
                let bytes = checked_f16_bytes(n_grid, max_in, "aligner q8_0 x_half")?;
                Some(device.buffer_untracked(bytes)?)
            } else {
                None
            };
            let w_tiled_buf = if self.has_q8_0_aligner
                && n_grid >= GGML_TILED_DEQUANT_MIN_ROWS
                && device.supports_f16_matmul_mma_tiled()
            {
                let max_in = aligner_in.max(proj);
                allocate_tiled_scratch(device, proj, max_in)?
            } else {
                None
            };
            let aligner_scratch = GgmlLinearScratch {
                x_half: x_half_buf.as_ref(),
                w_tiled: w_tiled_buf.as_ref(),
            };

            let bias_proj_shape = VisionBiasShape::new(n_grid, proj)?;
            let gelu_count = n_grid.checked_mul(proj).ok_or_else(|| {
                DeepSeekV4VisionError::InvalidInput("aligner gelu element count overflow".into())
            })?;

            {
                let _guard = device.active_work_guard();
                let enc = device.encode()?;
                let res: Result<(), DeepSeekV4VisionError> = (|| {
                    self.mm1_weight.encode(
                        &enc,
                        &self.shard_buffer,
                        n_grid,
                        &unfolded_buf,
                        &mid_buf,
                        aligner_scratch,
                    )?;
                    encode_vision_bias(&enc, bias_proj_shape, &mid_buf, &self.mm1_bias, &mid_buf)?;
                    encode_vision_gelu(
                        &enc,
                        VISION_GELU_EXACT_KERNEL,
                        gelu_count,
                        &mid_buf,
                        &mid_buf,
                    )?;
                    self.mm2_weight.encode(
                        &enc,
                        &self.shard_buffer,
                        n_grid,
                        &mid_buf,
                        &out_buf,
                        aligner_scratch,
                    )?;
                    encode_vision_bias(&enc, bias_proj_shape, &out_buf, &self.mm2_bias, &out_buf)?;
                    Ok(())
                })();
                let fin = enc.finish();
                res?;
                fin?;
            }

            out_buf.read_f32()?
        };

        // Stage 3: Reading-order sentinel assembly:
        // `[START] ([IMAGE]*merged_cols [NEWLINE])*merged_rows [END]`.
        assemble_reading_order_tokens(
            &aligner_out_f32,
            &self.img_start_f32,
            &self.img_end_f32,
            &self.image_newline_f32,
            grid.merged_rows,
            grid.merged_cols,
            proj,
        )
    }

    /// Decode, preprocess, and encode an encoded image (`PNG`/`JPEG`/`WebP`)
    /// into its [`PreprocessedDeepSeekV4Image`] and reading-order FP32 visual
    /// token embeddings.
    pub fn encode_image_bytes(
        &self,
        device: &Device,
        encoded_bytes: &[u8],
        max_decoded_bytes: usize,
    ) -> Result<(PreprocessedDeepSeekV4Image, Vec<f32>), DeepSeekV4VisionError> {
        let preprocess_cfg = self.preprocess_config();
        let prepared = preprocess_encoded_image(encoded_bytes, max_decoded_bytes, &preprocess_cfg)?;
        let embeddings = self.encode_preprocessed(device, &prepared)?;
        Ok((prepared, embeddings))
    }
}

// ---------------------------------------------------------------------------
// Load-time tensor validation & binding helpers
// ---------------------------------------------------------------------------

fn require_tensor<'a>(
    file: &'a GgufFile,
    name: &str,
    expected_dims: &[u64],
) -> Result<&'a GgufTensorInfo, DeepSeekV4VisionError> {
    let info = file
        .tensor(name)
        .ok_or_else(|| DeepSeekV4VisionError::MissingTensor(name.to_owned()))?;
    if info.dims.as_slice() != expected_dims {
        return Err(DeepSeekV4VisionError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: expected_dims.to_vec(),
            actual: info.dims.clone(),
        });
    }
    Ok(info)
}

fn require_f32_tensor<'a>(
    file: &'a GgufFile,
    name: &str,
    expected_dims: &[u64],
    role: &'static str,
) -> Result<&'a GgufTensorInfo, DeepSeekV4VisionError> {
    let info = require_tensor(file, name, expected_dims)?;
    if info.ggml_type != GgmlType::F32 {
        return Err(DeepSeekV4VisionError::UnsupportedType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type,
            role,
        });
    }
    Ok(info)
}

fn require_matrix_tensor<'a>(
    file: &'a GgufFile,
    name: &str,
    expected_dims: &[u64],
    role: &'static str,
) -> Result<&'a GgufTensorInfo, DeepSeekV4VisionError> {
    let info = require_tensor(file, name, expected_dims)?;
    match info.ggml_type {
        GgmlType::Bf16 | GgmlType::Q8_0 => Ok(info),
        other => Err(DeepSeekV4VisionError::UnsupportedType {
            tensor: name.to_owned(),
            ggml_type: other,
            role,
        }),
    }
}

fn slice_tensor_buffer(
    shard_buffer: &Buffer,
    info: &GgufTensorInfo,
) -> Result<Buffer, DeepSeekV4VisionError> {
    let offset = usize::try_from(info.data_offset).map_err(|_| {
        DeepSeekV4VisionError::InvalidInput(format!(
            "tensor '{}' data_offset {} overflows usize",
            info.name, info.data_offset
        ))
    })?;
    let len = usize::try_from(info.byte_len).map_err(|_| {
        DeepSeekV4VisionError::InvalidInput(format!(
            "tensor '{}' byte_len {} overflows usize",
            info.name, info.byte_len
        ))
    })?;
    Ok(shard_buffer.byte_slice(offset, len)?)
}

fn bind_linear(
    shard_buffer: &Buffer,
    info: &GgufTensorInfo,
    out_features: usize,
    in_features: usize,
) -> Result<VisionLinearWeight, DeepSeekV4VisionError> {
    match info.ggml_type {
        GgmlType::Bf16 => {
            let buffer = slice_tensor_buffer(shard_buffer, info)?;
            Ok(VisionLinearWeight::Bf16 {
                buffer,
                out_features,
                in_features,
            })
        }
        GgmlType::Q8_0 => {
            let _ = GgmlWeightFormat::Q8_0.tensor_bytes(out_features, in_features)?;
            Ok(VisionLinearWeight::Q8_0 {
                byte_offset: info.data_offset,
                out_features,
                in_features,
            })
        }
        other => Err(DeepSeekV4VisionError::UnsupportedType {
            tensor: info.name.clone(),
            ggml_type: other,
            role: "2D linear projection weight",
        }),
    }
}

fn split_qkv_linear(
    shard_buffer: &Buffer,
    info: &GgufTensorInfo,
    embedding_length: usize,
) -> Result<(VisionLinearWeight, VisionLinearWeight, VisionLinearWeight), DeepSeekV4VisionError> {
    match info.ggml_type {
        GgmlType::Bf16 => {
            let part_bytes = embedding_length
                .checked_mul(embedding_length)
                .and_then(|n| n.checked_mul(size_of::<u16>()))
                .ok_or_else(|| {
                    DeepSeekV4VisionError::InvalidInput("BF16 QKV slice byte overflow".to_owned())
                })?;
            let base = usize::try_from(info.data_offset).map_err(|_| {
                DeepSeekV4VisionError::InvalidInput("BF16 QKV data_offset overflow".to_owned())
            })?;
            let make_slice = |part: usize| -> Result<VisionLinearWeight, DeepSeekV4VisionError> {
                let off = base
                    .checked_add(part.checked_mul(part_bytes).ok_or_else(|| {
                        DeepSeekV4VisionError::InvalidInput("BF16 QKV offset overflow".to_owned())
                    })?)
                    .ok_or_else(|| {
                        DeepSeekV4VisionError::InvalidInput("BF16 QKV offset overflow".to_owned())
                    })?;
                Ok(VisionLinearWeight::Bf16 {
                    buffer: shard_buffer.byte_slice(off, part_bytes)?,
                    out_features: embedding_length,
                    in_features: embedding_length,
                })
            };
            Ok((make_slice(0)?, make_slice(1)?, make_slice(2)?))
        }
        GgmlType::Q8_0 => {
            let part_bytes =
                GgmlWeightFormat::Q8_0.tensor_bytes(embedding_length, embedding_length)? as u64;
            let make_slice = |part: u64| -> Result<VisionLinearWeight, DeepSeekV4VisionError> {
                let off = info
                    .data_offset
                    .checked_add(part.checked_mul(part_bytes).ok_or_else(|| {
                        DeepSeekV4VisionError::InvalidInput("Q8_0 QKV offset overflow".to_owned())
                    })?)
                    .ok_or_else(|| {
                        DeepSeekV4VisionError::InvalidInput("Q8_0 QKV offset overflow".to_owned())
                    })?;
                Ok(VisionLinearWeight::Q8_0 {
                    byte_offset: off,
                    out_features: embedding_length,
                    in_features: embedding_length,
                })
            };
            Ok((make_slice(0)?, make_slice(1)?, make_slice(2)?))
        }
        other => Err(DeepSeekV4VisionError::UnsupportedType {
            tensor: info.name.clone(),
            ggml_type: other,
            role: "ViT attn_qkv weight",
        }),
    }
}

fn read_host_f32_tensor(
    mapped_bytes: &[u8],
    info: &GgufTensorInfo,
) -> Result<Vec<f32>, DeepSeekV4VisionError> {
    let start = usize::try_from(info.data_offset).map_err(|_| {
        DeepSeekV4VisionError::InvalidInput(format!("tensor '{}' offset overflow", info.name))
    })?;
    let len = usize::try_from(info.byte_len).map_err(|_| {
        DeepSeekV4VisionError::InvalidInput(format!("tensor '{}' length overflow", info.name))
    })?;
    let end = start.checked_add(len).ok_or_else(|| {
        DeepSeekV4VisionError::InvalidInput(format!("tensor '{}' span overflow", info.name))
    })?;
    let bytes = mapped_bytes.get(start..end).ok_or_else(|| {
        DeepSeekV4VisionError::InvalidInput(format!(
            "tensor '{}' span [{start}..{end}) out of file bounds ({})",
            info.name,
            mapped_bytes.len()
        ))
    })?;
    if !bytes.len().is_multiple_of(size_of::<f32>()) {
        return Err(DeepSeekV4VisionError::InvalidInput(format!(
            "F32 tensor '{}' byte length {} is not a multiple of 4",
            info.name,
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / size_of::<f32>());
    for &chunk in bytes.as_chunks::<{ size_of::<f32>() }>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Input validation, CPU patch/unfold/assembly & scratch helpers
// ---------------------------------------------------------------------------

fn validate_preprocessed_image(
    image: &PreprocessedDeepSeekV4Image,
    config: &DeepSeekV4VisionConfig,
) -> Result<(), DeepSeekV4VisionError> {
    let grid = image.grid;
    if grid.patch_rows == 0 || grid.patch_cols == 0 {
        return Err(DeepSeekV4VisionError::InvalidInput(
            "preprocessed image grid must have positive patch_rows and patch_cols".to_owned(),
        ));
    }
    let expected_w = grid
        .patch_cols
        .checked_mul(config.patch_size)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("best_width overflow".to_owned()))?;
    let expected_h = grid
        .patch_rows
        .checked_mul(config.patch_size)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("best_height overflow".to_owned()))?;
    if grid.best_width as usize != expected_w || grid.best_height as usize != expected_h {
        return Err(DeepSeekV4VisionError::InvalidInput(format!(
            "preprocessed canvas {}x{} disagrees with patch grid {}x{} * patch_size {}",
            grid.best_width, grid.best_height, grid.patch_cols, grid.patch_rows, config.patch_size
        )));
    }
    let expected_merged_cols = grid.patch_cols.div_ceil(config.projector_scale_factor);
    let expected_merged_rows = grid.patch_rows.div_ceil(config.projector_scale_factor);
    if grid.merged_cols != expected_merged_cols || grid.merged_rows != expected_merged_rows {
        return Err(DeepSeekV4VisionError::InvalidInput(format!(
            "preprocessed merged grid {}x{} disagrees with expected {}x{} for scale_factor {}",
            grid.merged_cols,
            grid.merged_rows,
            expected_merged_cols,
            expected_merged_rows,
            config.projector_scale_factor
        )));
    }
    let expected_tokens = expected_merged_cols
        .checked_add(1)
        .and_then(|row_w| expected_merged_rows.checked_mul(row_w))
        .and_then(|n| n.checked_add(2))
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("token_count overflow".to_owned()))?;
    if grid.token_count != expected_tokens {
        return Err(DeepSeekV4VisionError::InvalidInput(format!(
            "preprocessed token_count {} disagrees with expected {expected_tokens}",
            grid.token_count
        )));
    }
    let expected_pixels = expected_w
        .checked_mul(expected_h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("pixel count overflow".to_owned()))?;
    if image.pixels_rgb.len() != expected_pixels {
        return Err(DeepSeekV4VisionError::InvalidInput(format!(
            "preprocessed pixels_rgb length {} disagrees with expected {expected_pixels}",
            image.pixels_rgb.len()
        )));
    }
    Ok(())
}

/// Pack HWC normalized RGB `[best_height, best_width, 3]` into
/// `[patch_rows * patch_cols, 3 * patch_size * patch_size]` rows matching
/// `ggml_im2col` feature order `c * (P * P) + dy * P + dx`.
fn pack_patches_chw_f32(
    image: &PreprocessedDeepSeekV4Image,
    patch_size: usize,
) -> Result<Vec<f32>, DeepSeekV4VisionError> {
    let grid = image.grid;
    let width = grid.best_width as usize;
    let patch_area = patch_size.checked_mul(patch_size).ok_or_else(|| {
        DeepSeekV4VisionError::InvalidInput("patch_size * patch_size overflow".to_owned())
    })?;
    let patch_dim = patch_area
        .checked_mul(3)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("3 * patch_area overflow".to_owned()))?;
    let n_patches = grid
        .patch_rows
        .checked_mul(grid.patch_cols)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("patch count overflow".to_owned()))?;
    let total = n_patches.checked_mul(patch_dim).ok_or_else(|| {
        DeepSeekV4VisionError::InvalidInput("packed patch element count overflow".to_owned())
    })?;

    let mut out = vec![0.0f32; total];
    let pixels = &image.pixels_rgb;
    let row_stride_f32 = width * 3;

    for (patch_idx, patch_dst) in out.chunks_exact_mut(patch_dim).enumerate() {
        let py = patch_idx / grid.patch_cols;
        let px = patch_idx % grid.patch_cols;
        let y0 = py * patch_size;
        let x0 = px * patch_size;

        let (r_plane, gb_plane) = patch_dst.split_at_mut(patch_area);
        let (g_plane, b_plane) = gb_plane.split_at_mut(patch_area);

        for (dy, ((r_row, g_row), b_row)) in r_plane
            .chunks_exact_mut(patch_size)
            .zip(g_plane.chunks_exact_mut(patch_size))
            .zip(b_plane.chunks_exact_mut(patch_size))
            .enumerate()
        {
            let img_row = &pixels[(y0 + dy) * row_stride_f32 + x0 * 3..];
            for (dx, ((r_dst, g_dst), b_dst)) in r_row
                .iter_mut()
                .zip(g_row.iter_mut())
                .zip(b_row.iter_mut())
                .enumerate()
            {
                let px_off = dx * 3;
                *r_dst = img_row[px_off];
                *g_dst = img_row[px_off + 1];
                *b_dst = img_row[px_off + 2];
            }
        }
    }
    Ok(out)
}

/// Build `[n_patches, 2]` little-endian `u32` `(patch_row, patch_col)` pairs
/// matching `mtmd-subcontext.cpp` `PROJECTOR_TYPE_DEEPSEEK41V` and
/// `vision_axial_rope` (`place.x = row`, `place.y = col`).
fn build_patch_positions_le_bytes(
    patch_rows: usize,
    patch_cols: usize,
) -> Result<Vec<u8>, DeepSeekV4VisionError> {
    let n_patches = patch_rows
        .checked_mul(patch_cols)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("patch count overflow".to_owned()))?;
    let mut bytes = Vec::with_capacity(n_patches * size_of::<[u32; 2]>());
    for py in 0..patch_rows {
        let py_u32 = u32::try_from(py).map_err(|_| {
            DeepSeekV4VisionError::InvalidInput("patch_rows exceeds u32::MAX".to_owned())
        })?;
        for px in 0..patch_cols {
            let px_u32 = u32::try_from(px).map_err(|_| {
                DeepSeekV4VisionError::InvalidInput("patch_cols exceeds u32::MAX".to_owned())
            })?;
            bytes.extend_from_slice(&py_u32.to_le_bytes());
            bytes.extend_from_slice(&px_u32.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// Zero-pad `[patch_rows, patch_cols, d]` on the right and bottom to multiples
/// of `scale_factor` and unfold each `s x s` block into feature index
/// `c * (s * s) + dy * s + dx`, matching `deepseek4v.cpp` (`ggml_im2col`).
fn unfold_spatial_zero_pad_f32(
    vit_out: &[f32],
    patch_rows: usize,
    patch_cols: usize,
    embedding_length: usize,
    scale_factor: usize,
    merged_rows: usize,
    merged_cols: usize,
) -> Result<Vec<f32>, DeepSeekV4VisionError> {
    let expected_in = patch_rows
        .checked_mul(patch_cols)
        .and_then(|n| n.checked_mul(embedding_length))
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("vit_out size overflow".to_owned()))?;
    if vit_out.len() != expected_in {
        return Err(DeepSeekV4VisionError::InvalidInput(format!(
            "vit_out length {} disagrees with expected {expected_in}",
            vit_out.len()
        )));
    }
    let s2 = scale_factor
        .checked_mul(scale_factor)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("scale_factor^2 overflow".to_owned()))?;
    let aligner_in = embedding_length
        .checked_mul(s2)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("aligner_in overflow".to_owned()))?;
    let n_grid = merged_rows.checked_mul(merged_cols).ok_or_else(|| {
        DeepSeekV4VisionError::InvalidInput("merged grid count overflow".to_owned())
    })?;
    let total_out = n_grid.checked_mul(aligner_in).ok_or_else(|| {
        DeepSeekV4VisionError::InvalidInput("unfolded buffer size overflow".to_owned())
    })?;

    let mut out = vec![0.0f32; total_out];
    for (cell_idx, cell_dst) in out.chunks_exact_mut(aligner_in).enumerate() {
        let my = cell_idx / merged_cols;
        let mx = cell_idx % merged_cols;
        for dy in 0..scale_factor {
            let py = my * scale_factor + dy;
            if py >= patch_rows {
                continue;
            }
            for dx in 0..scale_factor {
                let px = mx * scale_factor + dx;
                if px >= patch_cols {
                    continue;
                }
                let src_row = &vit_out[(py * patch_cols + px) * embedding_length
                    ..(py * patch_cols + px + 1) * embedding_length];
                let local_slot = dy * scale_factor + dx;
                for (&val, chan_slots) in src_row.iter().zip(cell_dst.chunks_exact_mut(s2)) {
                    chan_slots[local_slot] = val;
                }
            }
        }
    }
    Ok(out)
}

/// Assemble reading-order LLM token embeddings:
/// `[START] ([IMAGE]*merged_cols [NEWLINE])*merged_rows [END]`.
fn assemble_reading_order_tokens(
    aligner_out: &[f32],
    img_start: &[f32],
    img_end: &[f32],
    image_newline: &[f32],
    merged_rows: usize,
    merged_cols: usize,
    projection_dim: usize,
) -> Result<Vec<f32>, DeepSeekV4VisionError> {
    let token_count = merged_cols
        .checked_add(1)
        .and_then(|row_w| merged_rows.checked_mul(row_w))
        .and_then(|n| n.checked_add(2))
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("token_count overflow".to_owned()))?;
    let total_elems = token_count.checked_mul(projection_dim).ok_or_else(|| {
        DeepSeekV4VisionError::InvalidInput("output embedding element count overflow".to_owned())
    })?;

    let mut out = Vec::with_capacity(total_elems);
    out.extend_from_slice(img_start);
    let row_elems = merged_cols * projection_dim;
    for row_slice in aligner_out.chunks_exact(row_elems) {
        out.extend_from_slice(row_slice);
        out.extend_from_slice(image_newline);
    }
    out.extend_from_slice(img_end);
    debug_assert_eq!(out.len(), total_elems);
    Ok(out)
}

fn allocate_tiled_scratch(
    device: &Device,
    max_out: usize,
    max_in: usize,
) -> Result<Option<Buffer>, DeepSeekV4VisionError> {
    let aligned_out = (max_out / 64) * 64;
    if aligned_out < 64 {
        return Ok(None);
    }
    let min_tile_bytes = 64usize
        .checked_mul(max_in)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            DeepSeekV4VisionError::InvalidInput("tiled scratch tile byte overflow".to_owned())
        })?;
    let full_bytes = aligned_out
        .checked_mul(max_in)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            DeepSeekV4VisionError::InvalidInput("tiled scratch byte overflow".to_owned())
        })?;
    let budget = full_bytes.min(VISION_MAX_TILED_SCRATCH_BYTES);
    if budget < min_tile_bytes {
        return Ok(None);
    }
    Ok(Some(device.buffer_untracked(budget)?))
}

fn untracked_bytes_buffer(device: &Device, bytes: &[u8]) -> Result<Buffer, DeepSeekV4VisionError> {
    let mut buf = device.buffer_untracked(bytes.len())?;
    if !bytes.is_empty() {
        buf.write_bytes(bytes)?;
    }
    Ok(buf)
}

fn untracked_f32_buffer(device: &Device, values: &[f32]) -> Result<Buffer, DeepSeekV4VisionError> {
    let bytes = values
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("f32 buffer byte overflow".into()))?;
    let mut buf = device.buffer_untracked(bytes)?;
    if !values.is_empty() {
        buf.write_f32(values)?;
    }
    Ok(buf)
}

fn checked_f32_bytes(
    rows: usize,
    cols: usize,
    label: &'static str,
) -> Result<usize, DeepSeekV4VisionError> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput(format!("{label} byte overflow")))
}

fn checked_f16_bytes(
    rows: usize,
    cols: usize,
    label: &'static str,
) -> Result<usize, DeepSeekV4VisionError> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput(format!("{label} byte overflow")))
}

fn align_up_16(bytes: usize) -> Result<usize, DeepSeekV4VisionError> {
    bytes
        .checked_add(15)
        .map(|v| v & !15usize)
        .ok_or_else(|| DeepSeekV4VisionError::InvalidInput("16-byte alignment overflow".to_owned()))
}
