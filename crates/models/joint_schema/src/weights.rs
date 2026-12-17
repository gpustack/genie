//! Aligned safetensors reader and GPU weight residency for `JointSchemaHead`.
//!
//! `Cloudflare/clef-flash`'s `joint_head.safetensors` has `data_base = 12376`
//! (`% 16 == 8`) and contains three 0-D 2-byte BF16 scalars (`prior_logit_scale`,
//! `joint_logit_scale`, `residual_gate`) that shift subsequent 2-D BF16 matrices
//! onto `offset % 4 == 2`. This loader therefore never binds raw mmap views to
//! Metal: every 2-D BF16 matrix is copied into a fresh aligned Metal buffer, and
//! every 1-D LayerNorm affine, linear bias, and 0-D scalar is upcast to `f32` at
//! load time.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use metal::nn::{Buffer, Device};
use serde::Deserialize;
use serde_json::Value;

use crate::config::{JointHeadConfig, NUM_QUESTION_TYPES};
use crate::error::JointSchemaError;

/// Maximum safetensors JSON header length we will read into memory (64 MiB).
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Convert one IEEE 754 `bfloat16` bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert one `f32` to IEEE 754 `bfloat16` using round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[derive(Debug, Clone, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
pub(crate) struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct SafetensorsHeader {
    pub data_base: u64,
    pub tensors: HashMap<String, TensorMeta>,
}

/// Parse only the safetensors JSON header from `path`, checking file bounds.
pub(crate) fn read_safetensors_header(path: &Path) -> Result<SafetensorsHeader, JointSchemaError> {
    let mut file = File::open(path).map_err(|err| JointSchemaError::io(path, err))?;
    let file_len = file
        .metadata()
        .map_err(|err| JointSchemaError::io(path, err))?
        .len();
    if file_len < 8 {
        return Err(JointSchemaError::InvalidWeights(format!(
            "{} is truncated ({file_len} bytes < 8-byte header length)",
            path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|err| JointSchemaError::io(path, err))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(JointSchemaError::InvalidWeights(format!(
            "{} has invalid safetensors header length {header_len}",
            path.display()
        )));
    }
    let data_base = 8u64.checked_add(header_len).ok_or_else(|| {
        JointSchemaError::InvalidWeights(format!("{} header length overflow", path.display()))
    })?;
    if data_base > file_len {
        return Err(JointSchemaError::InvalidWeights(format!(
            "{} header length {header_len} exceeds file size {file_len}",
            path.display()
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)
        .map_err(|err| JointSchemaError::io(path, err))?;

    let raw_map: serde_json::Map<String, Value> = serde_json::from_slice(&header_bytes)
        .map_err(|err| JointSchemaError::json(path, err.to_string()))?;

    let mut tensors = HashMap::with_capacity(raw_map.len());
    for (name, value) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        let entry: RawTensorEntry = serde_json::from_value(value).map_err(|err| {
            JointSchemaError::InvalidWeights(format!(
                "invalid safetensors entry for '{name}': {err}"
            ))
        })?;
        let [start, end] = entry.data_offsets;
        if start > end {
            return Err(JointSchemaError::InvalidWeights(format!(
                "tensor '{name}' has inverted data_offsets [{start}, {end}]"
            )));
        }
        let abs_end = data_base.checked_add(end).ok_or_else(|| {
            JointSchemaError::InvalidWeights(format!("tensor '{name}' data_offsets overflow"))
        })?;
        if abs_end > file_len {
            return Err(JointSchemaError::InvalidWeights(format!(
                "tensor '{name}' ends at byte {abs_end}, past file size {file_len}"
            )));
        }
        tensors.insert(
            name,
            TensorMeta {
                dtype: entry.dtype,
                shape: entry.shape,
                start,
                end,
            },
        );
    }

    Ok(SafetensorsHeader { data_base, tensors })
}

/// Validate that `path` contains every expected `BF16` tensor with exact shape and byte extent.
pub(crate) fn validate_safetensors_header(
    path: &Path,
    config: &JointHeadConfig,
) -> Result<SafetensorsHeader, JointSchemaError> {
    config.validate()?;
    let header = read_safetensors_header(path)?;
    for (name, expected_shape) in config.expected_tensors() {
        let meta = header.tensors.get(&name).ok_or_else(|| {
            JointSchemaError::InvalidWeights(format!(
                "missing required tensor '{name}' in {}",
                path.display()
            ))
        })?;
        if meta.dtype != "BF16" {
            return Err(JointSchemaError::InvalidWeights(format!(
                "tensor '{name}' has dtype {}, expected BF16",
                meta.dtype
            )));
        }
        if meta.shape != expected_shape {
            return Err(JointSchemaError::InvalidWeights(format!(
                "tensor '{name}' has shape {:?}, expected {:?}",
                meta.shape, expected_shape
            )));
        }
        let elem_count = expected_shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim as u64))
            .ok_or_else(|| {
                JointSchemaError::InvalidWeights(format!("tensor '{name}' element count overflow"))
            })?;
        let expected_bytes = elem_count.checked_mul(2).ok_or_else(|| {
            JointSchemaError::InvalidWeights(format!("tensor '{name}' byte length overflow"))
        })?;
        let actual_bytes = meta.end - meta.start;
        if actual_bytes != expected_bytes {
            return Err(JointSchemaError::InvalidWeights(format!(
                "tensor '{name}' spans {actual_bytes} bytes, expected {expected_bytes}"
            )));
        }
    }
    Ok(header)
}

/// LayerNorm affine parameters (`weight` and `bias`), upcast to `f32` at load time.
pub(crate) struct LayerNormWeights {
    pub weight: Buffer,
    pub bias: Buffer,
}

/// Linear layer with aligned BF16 weight matrix `[out, in]` and F32 bias `[out]`.
pub(crate) struct LinearBiasWeights {
    pub weight: Buffer,
    pub bias: Buffer,
}

/// Multi-head attention projections split from PyTorch's fused `[3*width, width]`
/// `in_proj_weight` / `[3*width]` `in_proj_bias` into individually 16B-aligned
/// Q, K, and V buffers plus `out_proj`.
pub(crate) struct MultiheadAttentionWeights {
    pub q: LinearBiasWeights,
    pub k: LinearBiasWeights,
    pub v: LinearBiasWeights,
    pub out_proj: LinearBiasWeights,
}

/// Weights for one `EvidenceRoutingLayer`.
pub(crate) struct EvidenceLayerWeights {
    pub query_norm: LayerNormWeights,
    pub memory_norm: LayerNormWeights,
    pub attention: MultiheadAttentionWeights,
    pub feedforward_norm: LayerNormWeights,
    pub ff_up: LinearBiasWeights,
    pub ff_down: LinearBiasWeights,
}

/// Weights for one pre-LN `TransformerDecoderLayer`.
pub(crate) struct DecoderLayerWeights {
    pub norm1: LayerNormWeights,
    pub norm2: LayerNormWeights,
    pub norm3: LayerNormWeights,
    pub self_attn: MultiheadAttentionWeights,
    pub multihead_attn: MultiheadAttentionWeights,
    pub linear1: LinearBiasWeights,
    pub linear2: LinearBiasWeights,
}

/// All aligned Metal buffers and host scalars belonging to `JointSchemaHead`.
pub(crate) struct JointSchemaWeights {
    pub hidden_norm: LayerNormWeights,
    pub memory_projection: Buffer,
    pub question_projection: Buffer,
    pub option_question_projection: Buffer,
    pub global_projection: Buffer,
    pub option_context_projection: Buffer,
    pub option_lexical_projection: Buffer,
    /// Host `f32` `[3, width]` table for `noul`/`choice`/`score` type embeddings.
    pub type_embedding: Vec<f32>,
    pub evidence_layers: Vec<EvidenceLayerWeights>,
    pub option_summary_norm: LayerNormWeights,
    pub decoder_layers: Vec<DecoderLayerWeights>,
    pub field_norm: LayerNormWeights,
    pub option_norm: LayerNormWeights,
    pub residual_scorer_in: LinearBiasWeights,
    pub residual_scorer_out: LinearBiasWeights,
    pub prior_logit_scale: f32,
    pub joint_logit_scale: f32,
    pub residual_gate: f32,
    pub resident_bytes: usize,
}

impl JointSchemaWeights {
    /// Load and validate `joint_head.safetensors` onto `device` using aligned copies.
    pub(crate) fn load(
        device: &Device,
        config: &JointHeadConfig,
        weights_path: &Path,
    ) -> Result<Self, JointSchemaError> {
        let header = validate_safetensors_header(weights_path, config)?;
        let mut loader = WeightLoader::new(device, weights_path, header)?;

        let hidden_norm = loader.load_layer_norm("hidden_norm")?;
        let memory_projection = loader.load_bf16_matrix("memory_projection.weight")?;
        let question_projection = loader.load_bf16_matrix("question_projection.weight")?;
        let option_question_projection =
            loader.load_bf16_matrix("option_question_projection.weight")?;
        let global_projection = loader.load_bf16_matrix("global_projection.weight")?;
        let option_context_projection =
            loader.load_bf16_matrix("option_context_projection.weight")?;
        let option_lexical_projection =
            loader.load_bf16_matrix("option_lexical_projection.weight")?;

        let type_embedding = loader.reader.read_bf16_as_f32("type_embedding.weight")?;
        if type_embedding.len() != NUM_QUESTION_TYPES * config.width {
            return Err(JointSchemaError::InvalidWeights(
                "type_embedding.weight length mismatch".to_owned(),
            ));
        }

        let mut evidence_layers = Vec::with_capacity(config.routing_layers);
        for idx in 0..config.routing_layers {
            let p = format!("evidence_layers.{idx}");
            evidence_layers.push(EvidenceLayerWeights {
                query_norm: loader.load_layer_norm(&format!("{p}.query_norm"))?,
                memory_norm: loader.load_layer_norm(&format!("{p}.memory_norm"))?,
                attention: loader.load_mha(&format!("{p}.attention"), config.width)?,
                feedforward_norm: loader.load_layer_norm(&format!("{p}.feedforward_norm"))?,
                ff_up: loader.load_linear_bias(&format!("{p}.feedforward.0"))?,
                ff_down: loader.load_linear_bias(&format!("{p}.feedforward.3"))?,
            });
        }

        let option_summary_norm = loader.load_layer_norm("option_summary_norm")?;

        let mut decoder_layers = Vec::with_capacity(config.layers);
        for idx in 0..config.layers {
            let p = format!("layers.{idx}");
            decoder_layers.push(DecoderLayerWeights {
                norm1: loader.load_layer_norm(&format!("{p}.norm1"))?,
                norm2: loader.load_layer_norm(&format!("{p}.norm2"))?,
                norm3: loader.load_layer_norm(&format!("{p}.norm3"))?,
                self_attn: loader.load_mha(&format!("{p}.self_attn"), config.width)?,
                multihead_attn: loader.load_mha(&format!("{p}.multihead_attn"), config.width)?,
                linear1: loader.load_linear_bias(&format!("{p}.linear1"))?,
                linear2: loader.load_linear_bias(&format!("{p}.linear2"))?,
            });
        }

        let field_norm = loader.load_layer_norm("field_norm")?;
        let option_norm = loader.load_layer_norm("option_norm")?;
        let residual_scorer_in = loader.load_linear_bias("residual_scorer.0")?;
        let residual_scorer_out = loader.load_linear_bias("residual_scorer.3")?;

        let prior_logit_scale = loader.reader.read_bf16_scalar("prior_logit_scale")?;
        let joint_logit_scale = loader.reader.read_bf16_scalar("joint_logit_scale")?;
        let residual_gate = loader.reader.read_bf16_scalar("residual_gate")?;
        let resident_bytes = loader.resident_bytes;

        Ok(Self {
            hidden_norm,
            memory_projection,
            question_projection,
            option_question_projection,
            global_projection,
            option_context_projection,
            option_lexical_projection,
            type_embedding,
            evidence_layers,
            option_summary_norm,
            decoder_layers,
            field_norm,
            option_norm,
            residual_scorer_in,
            residual_scorer_out,
            prior_logit_scale,
            joint_logit_scale,
            residual_gate,
            resident_bytes,
        })
    }

    /// `prior_logit_scale.clamp(max=ln(100)).exp()` matching `joint_schema_model.py`.
    #[inline]
    pub fn prior_scale(&self) -> f32 {
        self.prior_logit_scale.min(100.0_f32.ln()).exp()
    }

    /// `joint_logit_scale.clamp(max=ln(100)).exp()` matching `joint_schema_model.py`.
    #[inline]
    pub fn joint_scale(&self) -> f32 {
        self.joint_logit_scale.min(100.0_f32.ln()).exp()
    }

    /// `sigmoid(residual_gate)` matching `joint_schema_model.py`.
    #[inline]
    pub fn residual_gate_weight(&self) -> f32 {
        1.0 / (1.0 + (-self.residual_gate).exp())
    }
}

struct WeightLoader<'a> {
    device: &'a Device,
    reader: TensorReader<'a>,
    resident_bytes: usize,
}

impl<'a> WeightLoader<'a> {
    fn new(
        device: &'a Device,
        weights_path: &'a Path,
        header: SafetensorsHeader,
    ) -> Result<Self, JointSchemaError> {
        Ok(Self {
            device,
            reader: TensorReader::new(weights_path, header)?,
            resident_bytes: 0,
        })
    }

    fn upload_bytes(&mut self, bytes: &[u8]) -> Result<Buffer, JointSchemaError> {
        let buf = self.device.buffer_from_bytes(bytes)?;
        self.resident_bytes += buf.len();
        Ok(buf)
    }

    fn load_bf16_matrix(&mut self, name: &str) -> Result<Buffer, JointSchemaError> {
        let raw = self.reader.read_raw(name)?.to_vec();
        self.upload_bytes(&raw)
    }

    fn load_f32_vector(&mut self, name: &str) -> Result<Buffer, JointSchemaError> {
        let values = self.reader.read_bf16_as_f32(name)?;
        let bytes = f32_slice_to_le_bytes(&values);
        self.upload_bytes(&bytes)
    }

    fn load_layer_norm(&mut self, prefix: &str) -> Result<LayerNormWeights, JointSchemaError> {
        let weight = self.load_f32_vector(&format!("{prefix}.weight"))?;
        let bias = self.load_f32_vector(&format!("{prefix}.bias"))?;
        Ok(LayerNormWeights { weight, bias })
    }

    fn load_linear_bias(&mut self, prefix: &str) -> Result<LinearBiasWeights, JointSchemaError> {
        let weight = self.load_bf16_matrix(&format!("{prefix}.weight"))?;
        let bias = self.load_f32_vector(&format!("{prefix}.bias"))?;
        Ok(LinearBiasWeights { weight, bias })
    }

    fn load_mha(
        &mut self,
        prefix: &str,
        width: usize,
    ) -> Result<MultiheadAttentionWeights, JointSchemaError> {
        let proj_weight_bytes = width * width * 2;
        let in_weight = self
            .reader
            .read_raw(&format!("{prefix}.in_proj_weight"))?
            .to_vec();
        if in_weight.len() != 3 * proj_weight_bytes {
            return Err(JointSchemaError::InvalidWeights(format!(
                "tensor '{prefix}.in_proj_weight' byte size mismatch"
            )));
        }
        let q_w = self.upload_bytes(&in_weight[0..proj_weight_bytes])?;
        let k_w = self.upload_bytes(&in_weight[proj_weight_bytes..2 * proj_weight_bytes])?;
        let v_w = self.upload_bytes(&in_weight[2 * proj_weight_bytes..3 * proj_weight_bytes])?;

        let in_bias = self
            .reader
            .read_bf16_as_f32(&format!("{prefix}.in_proj_bias"))?;
        if in_bias.len() != 3 * width {
            return Err(JointSchemaError::InvalidWeights(format!(
                "tensor '{prefix}.in_proj_bias' length mismatch"
            )));
        }
        let q_b = self.upload_bytes(&f32_slice_to_le_bytes(&in_bias[0..width]))?;
        let k_b = self.upload_bytes(&f32_slice_to_le_bytes(&in_bias[width..2 * width]))?;
        let v_b = self.upload_bytes(&f32_slice_to_le_bytes(&in_bias[2 * width..3 * width]))?;

        let out_proj = self.load_linear_bias(&format!("{prefix}.out_proj"))?;
        Ok(MultiheadAttentionWeights {
            q: LinearBiasWeights {
                weight: q_w,
                bias: q_b,
            },
            k: LinearBiasWeights {
                weight: k_w,
                bias: k_b,
            },
            v: LinearBiasWeights {
                weight: v_w,
                bias: v_b,
            },
            out_proj,
        })
    }
}

struct TensorReader<'a> {
    path: &'a Path,
    file: File,
    header: SafetensorsHeader,
    scratch: Vec<u8>,
}

impl<'a> TensorReader<'a> {
    fn new(path: &'a Path, header: SafetensorsHeader) -> Result<Self, JointSchemaError> {
        let file = File::open(path).map_err(|err| JointSchemaError::io(path, err))?;
        Ok(Self {
            path,
            file,
            header,
            scratch: Vec::new(),
        })
    }

    fn read_raw(&mut self, name: &str) -> Result<&[u8], JointSchemaError> {
        let meta =
            self.header.tensors.get(name).ok_or_else(|| {
                JointSchemaError::InvalidWeights(format!("missing tensor '{name}'"))
            })?;
        let byte_len = (meta.end - meta.start) as usize;
        let abs_start = self.header.data_base + meta.start;
        self.file
            .seek(SeekFrom::Start(abs_start))
            .map_err(|err| JointSchemaError::io(self.path, err))?;
        self.scratch.resize(byte_len, 0);
        self.file
            .read_exact(&mut self.scratch)
            .map_err(|err| JointSchemaError::io(self.path, err))?;
        Ok(&self.scratch)
    }

    fn read_bf16_as_f32(&mut self, name: &str) -> Result<Vec<f32>, JointSchemaError> {
        let raw = self.read_raw(name)?;
        if !raw.len().is_multiple_of(2) {
            return Err(JointSchemaError::InvalidWeights(format!(
                "BF16 tensor '{name}' has odd byte length {}",
                raw.len()
            )));
        }
        let mut out = Vec::with_capacity(raw.len() / 2);
        for &chunk in raw.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(chunk);
            out.push(bf16_to_f32(bits));
        }
        Ok(out)
    }

    fn read_bf16_scalar(&mut self, name: &str) -> Result<f32, JointSchemaError> {
        let values = self.read_bf16_as_f32(name)?;
        if values.len() != 1 {
            return Err(JointSchemaError::InvalidWeights(format!(
                "scalar tensor '{name}' has {} elements, expected 1",
                values.len()
            )));
        }
        Ok(values[0])
    }
}

pub(crate) fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}
