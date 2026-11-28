//! Native read-only compatibility loader for `uzu` checkpoints
//! (`config.json` with `"type": "LanguageModelConfig"` + `model.safetensors`).
//!
//! Converts `uzu`'s 4-bit asymmetric group-64 layout (`[groups, out]` `BF16`
//! scales + 4-bit packed `zero_points` with `bias = -zp * scale`) into Genie's
//! native `Q4G64` `(packed, scales, biases)` buffers and bit-packs each
//! projection's Block-32 Random Walsh-Hadamard `input_signs` / `output_signs`
//! (`I32` ±1 vectors) into compact `u32` GPU buffers (1 bit per element).
//!
//! Zero-intrusion guarantee: standard Genie, MLX, and Hugging Face checkpoints
//! bypass this module completely via [`is_uzu_config_json`] / [`is_uzu_model_dir`].

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use metal::identity::StreamingDigest;
use metal::nn::{pack_fwht32_signs, Buffer, Device, GpuError, FWHT32_BLOCK};
use serde::Deserialize;

use crate::config::{
    Config, ConfigError, DeclaredStops, RopeConfig, TextConfig, VisualTokens, ARCHITECTURE,
    MODEL_TYPE, ROPE_TYPE_DEFAULT, TEXT_MODEL_TYPE,
};
use crate::weights::{WeightsError, QUANT_GROUP};

/// Weight identity version tag for `uzu` checkpoints.
const UZU_WEIGHT_IDENTITY_VERSION: &str = "genie-uzu-weights-v1";
const WEIGHT_DIGEST_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Return `true` iff `value` is an `uzu` `LanguageModelConfig` document.
pub fn is_uzu_config_json(value: &serde_json::Value) -> bool {
    value.get("type").and_then(serde_json::Value::as_str) == Some("LanguageModelConfig")
        && value.get("decoder_config").is_some()
}

/// Return `true` iff `directory` is an `uzu` model directory (`config.json`
/// declaring `LanguageModelConfig` alongside `model.safetensors`).
pub fn is_uzu_model_dir(directory: &Path) -> bool {
    if !directory.join("model.safetensors").is_file() {
        return false;
    }
    let Ok(bytes) = std::fs::read(directory.join("config.json")) else {
        return false;
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    is_uzu_config_json(&value)
}

/// Parse an `uzu` `LanguageModelConfig` JSON document into Genie's [`Config`].
pub fn parse_uzu_config(value: &serde_json::Value) -> Result<Config, ConfigError> {
    let invalid = |msg: String| ConfigError::Invalid(format!("uzu config: {msg}"));
    let decoder = value
        .get("decoder_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| invalid("missing decoder_config object".into()))?;
    let vocab_size = decoder
        .get("vocab_size")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("missing decoder_config.vocab_size".into()))?
        as usize;
    let tie_word_embeddings = decoder
        .get("embedding_config")
        .and_then(|e| e.get("type"))
        .and_then(serde_json::Value::as_str)
        .map(|kind| kind != "UntiedEmbeddingConfig")
        .unwrap_or(false);

    let transformer = decoder
        .get("transformer_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| invalid("missing decoder_config.transformer_config".into()))?;
    let hidden_size = transformer
        .get("model_dim")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("missing transformer_config.model_dim".into()))?
        as usize;
    let intermediate_size = transformer
        .get("hidden_dim")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("missing transformer_config.hidden_dim".into()))?
        as usize;
    let rms_norm_eps = transformer
        .get("output_norm_config")
        .and_then(|n| n.get("epsilon"))
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1e-6) as f32;

    let layer_configs = transformer
        .get("layer_configs")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| invalid("missing transformer_config.layer_configs".into()))?;
    let num_hidden_layers = layer_configs.len();
    if num_hidden_layers == 0 {
        return Err(invalid("layer_configs is empty".into()));
    }

    let mut attn_indices = Vec::new();
    let mut first_attn: Option<(&serde_json::Value, &serde_json::Value)> = None;
    let mut first_delta: Option<&serde_json::Value> = None;

    for (index, layer) in layer_configs.iter().enumerate() {
        let body = layer
            .get("mixer")
            .and_then(|m| m.get("body_config"))
            .ok_or_else(|| invalid(format!("layer {index} missing mixer.body_config")))?;
        let kind = body
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| invalid(format!("layer {index} missing mixer.body_config.type")))?;
        match kind {
            "AttentionConfig" => {
                attn_indices.push(index);
                if first_attn.is_none() {
                    first_attn = Some((layer, body));
                }
            }
            "DeltaNetConfig" => {
                if first_delta.is_none() {
                    first_delta = Some(body);
                }
            }
            other => {
                return Err(invalid(format!(
                    "layer {index} uses unsupported mixer type '{other}'"
                )));
            }
        }
    }

    let (attn_layer, attn_body) =
        first_attn.ok_or_else(|| invalid("no AttentionConfig layer found".into()))?;
    let delta_body = first_delta.ok_or_else(|| invalid("no DeltaNetConfig layer found".into()))?;

    let full_attention_interval = attn_indices[0] + 1;
    for (index, layer) in layer_configs.iter().enumerate() {
        let kind = layer["mixer"]["body_config"]["type"].as_str().unwrap_or("");
        let want_attn = (index + 1).is_multiple_of(full_attention_interval);
        let is_attn = kind == "AttentionConfig";
        if want_attn != is_attn {
            return Err(invalid(format!(
                "layer {index} mixer type '{kind}' disagrees with periodic full_attention_interval={full_attention_interval}"
            )));
        }
    }

    let num_attention_heads = attn_body
        .get("num_heads")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("AttentionConfig missing num_heads".into()))?
        as usize;
    let num_key_value_heads = attn_body
        .get("num_groups")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("AttentionConfig missing num_groups".into()))?
        as usize;
    let head_dim = attn_body
        .get("head_dim")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("AttentionConfig missing head_dim".into()))?
        as usize;
    let attn_output_gate = attn_body
        .get("has_gate")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let attention_bias = attn_body
        .get("has_qkvg_biases")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        || attn_body
            .get("has_out_biases")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
    if attention_bias {
        return Err(invalid("attention biases are not supported".into()));
    }

    let rope = attn_layer
        .get("rope_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| invalid("Attention layer missing rope_config".into()))?;
    let rope_theta = rope
        .get("base")
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| invalid("rope_config missing base".into()))? as f32;
    let max_position_embeddings = rope
        .get("max_sequence_length")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(262_144) as usize;
    let rotary_head_dim = rope
        .get("head_dim")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(head_dim as u64) as usize;
    let partial_rotary_factor = rotary_head_dim as f32 / head_dim as f32;

    let linear_num_value_heads = delta_body
        .get("num_heads")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("DeltaNetConfig missing num_heads".into()))?
        as usize;
    let linear_num_key_heads = delta_body
        .get("num_groups")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("DeltaNetConfig missing num_groups".into()))?
        as usize;
    let linear_key_head_dim = delta_body
        .get("head_dim")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("DeltaNetConfig missing head_dim".into()))?
        as usize;
    let linear_value_head_dim = delta_body
        .get("value_head_dim")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| invalid("DeltaNetConfig missing value_head_dim".into()))?
        as usize;
    let linear_conv_kernel_dim = delta_body
        .get("kernel_size")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(4) as usize;

    let eos_token_id = value
        .get("generation_config")
        .and_then(|g| g.get("stop_token_ids"))
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            let ids: Vec<u32> = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|id| id as u32))
                .collect();
            DeclaredStops::Many(ids)
        });

    let text = TextConfig {
        model_type: TEXT_MODEL_TYPE.to_string(),
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        full_attention_interval,
        linear_num_key_heads,
        linear_key_head_dim,
        linear_num_value_heads,
        linear_value_head_dim,
        linear_conv_kernel_dim,
        attention_bias,
        attn_output_gate,
        rms_norm_eps,
        vocab_size,
        max_position_embeddings,
        tie_word_embeddings,
        rope_parameters: Some(RopeConfig {
            rope_type: ROPE_TYPE_DEFAULT.to_string(),
            rope_theta,
            partial_rotary_factor,
            mrope_section: None,
            mrope_interleaved: None,
        }),
        rope_theta: Some(rope_theta),
        partial_rotary_factor: Some(partial_rotary_factor),
        eos_token_id,
    };

    let config = Config {
        text,
        architectures: vec![ARCHITECTURE.to_string()],
        model_type: MODEL_TYPE.to_string(),
        language_model_only: true,
        vision: None,
        tokens: VisualTokens::default(),
    };
    Ok(config)
}

/// Device buffers for one `uzu` Q4G64 linear or embedding weight plus its
/// optional bit-packed Block-32 Hadamard incoherence signs and 4-bit zero-points.
pub struct UzuQuantizedUpload {
    pub packed: Buffer,
    pub scales: Buffer,
    pub biases: Buffer,
    pub zero_points: Option<Buffer>,
    pub input_signs: Option<Buffer>,
    pub output_signs: Option<Buffer>,
    pub out: usize,
    pub input: usize,
}

/// Device buffers for one `uzu` transformer layer.
pub enum UzuLayerUpload {
    Attention {
        q: UzuQuantizedUpload,
        k: UzuQuantizedUpload,
        v: UzuQuantizedUpload,
        o: UzuQuantizedUpload,
        q_norm: Buffer,
        k_norm: Buffer,
        input_layernorm: Buffer,
        post_attention_layernorm: Buffer,
        gate_proj: UzuQuantizedUpload,
        up_proj: UzuQuantizedUpload,
        down_proj: UzuQuantizedUpload,
    },
    Delta {
        in_proj_qkv: UzuQuantizedUpload,
        in_proj_z: UzuQuantizedUpload,
        in_proj_ba: UzuQuantizedUpload,
        out_proj: UzuQuantizedUpload,
        conv: Buffer,
        norm: Buffer,
        a_log: Buffer,
        dt_bias: Buffer,
        input_layernorm: Buffer,
        post_attention_layernorm: Buffer,
        gate_proj: UzuQuantizedUpload,
        up_proj: UzuQuantizedUpload,
        down_proj: UzuQuantizedUpload,
    },
}

/// Complete set of resident GPU buffers loaded from an `uzu` checkpoint.
pub struct UzuLoadedWeights {
    pub weight_identity: Option<String>,
    pub embed: UzuQuantizedUpload,
    pub lm_head: UzuQuantizedUpload,
    pub final_norm: Buffer,
    pub layers: Vec<UzuLayerUpload>,
}

/// Why loading an `uzu` checkpoint failed.
#[derive(Debug)]
pub enum UzuLoadError {
    Weights(WeightsError),
    Gpu(GpuError),
}

impl From<WeightsError> for UzuLoadError {
    fn from(error: WeightsError) -> Self {
        Self::Weights(error)
    }
}

impl From<GpuError> for UzuLoadError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UzuDtype {
    U8,
    Bf16,
    F32,
    I32,
}

impl UzuDtype {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "U8" => Some(Self::U8),
            "BF16" => Some(Self::Bf16),
            "F32" => Some(Self::F32),
            "I32" => Some(Self::I32),
            _ => None,
        }
    }

    fn width(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::Bf16 => 2,
            Self::F32 | Self::I32 => 4,
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct UzuTensor<'a> {
    dtype: UzuDtype,
    shape: &'a [usize],
    bytes: &'a [u8],
}

struct UzuSafetensors {
    map: Mmap,
    data_start: usize,
    entries: BTreeMap<String, RawTensorEntry>,
}

impl UzuSafetensors {
    #[allow(unsafe_code)]
    fn open(path: &Path) -> Result<Self, WeightsError> {
        let file = File::open(path).map_err(|error| WeightsError::Index {
            path: path.to_path_buf(),
            reason: format!("cannot open uzu safetensors: {error}"),
        })?;
        // SAFETY: read-only memory map of an immutable checkpoint file.
        let map = unsafe { Mmap::map(&file) }.map_err(|error| WeightsError::Index {
            path: path.to_path_buf(),
            reason: format!("cannot mmap uzu safetensors: {error}"),
        })?;
        if map.len() < 8 {
            return Err(WeightsError::Index {
                path: path.to_path_buf(),
                reason: "uzu safetensors file is truncated".into(),
            });
        }
        let header_len = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .filter(|&end| end <= map.len())
            .ok_or_else(|| WeightsError::Index {
                path: path.to_path_buf(),
                reason: "uzu safetensors header exceeds file size".into(),
            })?;
        let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&map[8..data_start])
            .map_err(|error| WeightsError::Index {
                path: path.to_path_buf(),
                reason: format!("uzu safetensors header is not valid JSON: {error}"),
            })?;
        let mut entries = BTreeMap::new();
        for (key, value) in raw {
            if key == "__metadata__" {
                continue;
            }
            let entry: RawTensorEntry =
                serde_json::from_value(value).map_err(|error| WeightsError::Index {
                    path: path.to_path_buf(),
                    reason: format!("malformed uzu tensor header '{key}': {error}"),
                })?;
            entries.insert(key, entry);
        }
        Ok(Self {
            map,
            data_start,
            entries,
        })
    }

    fn tensor(&self, key: &str) -> Result<UzuTensor<'_>, WeightsError> {
        let entry = self
            .entries
            .get(key)
            .ok_or_else(|| WeightsError::MissingTensor(key.to_string()))?;
        let dtype =
            UzuDtype::parse(&entry.dtype).ok_or_else(|| WeightsError::UnsupportedShape {
                key: key.to_string(),
                reason: format!("unsupported uzu dtype '{}'", entry.dtype),
            })?;
        let start = self.data_start + entry.data_offsets[0];
        let end = self.data_start + entry.data_offsets[1];
        if entry.data_offsets[1] < entry.data_offsets[0] || end > self.map.len() {
            return Err(WeightsError::UnsupportedShape {
                key: key.to_string(),
                reason: "tensor byte offsets out of bounds".into(),
            });
        }
        let expected = entry.shape.iter().product::<usize>() * dtype.width();
        if end - start != expected {
            return Err(WeightsError::UnsupportedShape {
                key: key.to_string(),
                reason: format!(
                    "byte span {} disagrees with shape {:?} * {}",
                    end - start,
                    entry.shape,
                    dtype.width()
                ),
            });
        }
        Ok(UzuTensor {
            dtype,
            shape: &entry.shape,
            bytes: &self.map[start..end],
        })
    }

    fn weight_identity(&self) -> String {
        let mut digest = StreamingDigest::new();
        digest.update_framed(UZU_WEIGHT_IDENTITY_VERSION.as_bytes());
        digest.update_framed(b"model.safetensors");
        for chunk in self.map.chunks(WEIGHT_DIGEST_CHUNK_BYTES) {
            digest.update(chunk);
        }
        digest.finish_hex()
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn read_i32_vec(
    tensor: &UzuTensor<'_>,
    key: &str,
    want_len: usize,
) -> Result<Vec<i32>, WeightsError> {
    if tensor.dtype != UzuDtype::I32 || tensor.shape != [want_len] {
        return Err(WeightsError::UnsupportedShape {
            key: key.to_string(),
            reason: format!(
                "expected I32 [{want_len}], found {:?} {:?}",
                tensor.dtype, tensor.shape
            ),
        });
    }
    Ok(tensor
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect())
}

fn upload_signs_slice(device: &Device, signs: &[i32]) -> Result<Buffer, UzuLoadError> {
    let packed = pack_fwht32_signs(signs)?;
    let mut buf = device.buffer(packed.len() * size_of::<u32>())?;
    buf.write_u32(&packed)?;
    Ok(buf)
}

fn upload_f32_tensor(
    device: &Device,
    shard: &UzuSafetensors,
    key: &str,
    want_shape: &[usize],
    shift: f32,
) -> Result<Buffer, UzuLoadError> {
    let t = shard.tensor(key)?;
    if t.dtype != UzuDtype::F32 || t.shape != want_shape {
        return Err(WeightsError::UnsupportedShape {
            key: key.to_string(),
            reason: format!(
                "expected F32 {want_shape:?}, found {:?} {:?}",
                t.dtype, t.shape
            ),
        }
        .into());
    }
    if shift == 0.0 {
        return Ok(device.buffer_from_bytes(t.bytes)?);
    }
    let mut bytes = Vec::with_capacity(t.bytes.len());
    for chunk in t.bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk) + shift;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(device.buffer_from_bytes(&bytes)?)
}

fn upload_f32_as_bf16_tensor(
    device: &Device,
    shard: &UzuSafetensors,
    key: &str,
    want_shape: &[usize],
) -> Result<Buffer, UzuLoadError> {
    let t = shard.tensor(key)?;
    if t.dtype != UzuDtype::F32 || t.shape != want_shape {
        return Err(WeightsError::UnsupportedShape {
            key: key.to_string(),
            reason: format!(
                "expected F32 {want_shape:?}, found {:?} {:?}",
                t.dtype, t.shape
            ),
        }
        .into());
    }
    let mut bytes = Vec::with_capacity(t.bytes.len() / 2);
    for chunk in t.bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    Ok(device.buffer_from_bytes(&bytes)?)
}

/// Convert `uzu` `GroupOutput` (`[groups, full_out]` BF16 scales + `[groups, full_out/2]` U8 4-bit ZPs)
/// for a contiguous row range `row_start..row_start + out_rows` into Genie's `Q4G64` `[out_rows, groups]`
/// BF16 `(scales, biases)` byte vectors and optional `[out_rows, groups]` U8 4-bit zero-points.
fn convert_group_output_range(
    uzu_scales: &[u8],
    uzu_zp: &[u8],
    full_out: usize,
    groups: usize,
    row_start: usize,
    out_rows: usize,
    emit_zp: bool,
) -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>) {
    let zp_row_bytes = full_out.div_ceil(2);
    let mut out_scales = vec![0u8; out_rows * groups * 2];
    let mut out_biases = vec![0u8; out_rows * groups * 2];
    let mut out_zp = emit_zp.then(|| vec![0u8; out_rows * groups]);

    const TILE_R: usize = 64;
    for r_tile in (0..out_rows).step_by(TILE_R) {
        let r_end = (r_tile + TILE_R).min(out_rows);
        for g in 0..groups {
            let s_row_off = g * full_out * 2;
            let z_row_off = g * zp_row_bytes;
            for r in r_tile..r_end {
                let full_r = row_start + r;
                let s_off = s_row_off + full_r * 2;
                let s_bits = u16::from_le_bytes([uzu_scales[s_off], uzu_scales[s_off + 1]]);
                let zp_byte = uzu_zp[z_row_off + (full_r >> 1)];
                let zp_u8 = (zp_byte >> (4 * (full_r & 1))) & 0x0f;
                let bias_bits = f32_to_bf16_rne(-bf16_to_f32(s_bits) * f32::from(zp_u8));

                let idx = r * groups + g;
                let dst_off = idx * 2;
                out_scales[dst_off..dst_off + 2].copy_from_slice(&s_bits.to_le_bytes());
                out_biases[dst_off..dst_off + 2].copy_from_slice(&bias_bits.to_le_bytes());
                if let Some(ref mut zbuf) = out_zp {
                    zbuf[idx] = zp_u8;
                }
            }
        }
    }
    (out_scales, out_biases, out_zp)
}

/// Convert `uzu` `OutputGroup` (`[vocab, groups]` BF16 scales + `[vocab, groups/2]` U8 4-bit ZPs),
/// used by `input_embedding`, into Genie's `Q4G64` `[vocab, groups]` BF16 `(scales, biases)`.
fn convert_output_group_biases(
    uzu_scales: &[u8],
    uzu_zp: &[u8],
    out_rows: usize,
    groups: usize,
) -> Vec<u8> {
    let zp_row_bytes = groups.div_ceil(2);
    let mut out_biases = vec![0u8; out_rows * groups * 2];
    for r in 0..out_rows {
        let s_row_off = r * groups * 2;
        let z_row_off = r * zp_row_bytes;
        for g in 0..groups {
            let s_off = s_row_off + g * 2;
            let s_bits = u16::from_le_bytes([uzu_scales[s_off], uzu_scales[s_off + 1]]);
            let zp_byte = uzu_zp[z_row_off + (g >> 1)];
            let zp = ((zp_byte >> (4 * (g & 1))) & 0x0f) as f32;
            let bias_bits = f32_to_bf16_rne(-bf16_to_f32(s_bits) * zp);
            out_biases[s_off..s_off + 2].copy_from_slice(&bias_bits.to_le_bytes());
        }
    }
    out_biases
}

/// Validated borrow of one `uzu` quantized linear tensor bundle (`weights`, `scales`, `zero_points`).
struct RawUzuLinear<'a> {
    weights: &'a [u8],
    scales: &'a [u8],
    zero_points: &'a [u8],
    full_out: usize,
    in_features: usize,
    groups: usize,
    input_signs: Option<Vec<i32>>,
    output_signs: Option<Vec<i32>>,
}

impl<'a> RawUzuLinear<'a> {
    fn open(
        shard: &'a UzuSafetensors,
        prefix: &str,
        expected_out: usize,
        expected_in: usize,
        expect_in_signs: bool,
        expect_out_signs: bool,
    ) -> Result<Self, WeightsError> {
        if !expected_in.is_multiple_of(QUANT_GROUP) || !expected_out.is_multiple_of(FWHT32_BLOCK) {
            return Err(WeightsError::UnsupportedShape {
                key: prefix.to_string(),
                reason: format!(
                    "uzu projection ({expected_out}, {expected_in}) must satisfy out%32==0 and in%64==0"
                ),
            });
        }
        let groups = expected_in / QUANT_GROUP;
        let w_key = format!("{prefix}.quantized.weights");
        let s_key = format!("{prefix}.quantized.scales");
        let z_key = format!("{prefix}.quantized.zero_points");

        let w = shard.tensor(&w_key)?;
        if w.dtype != UzuDtype::U8 || w.shape != [expected_out, expected_in / 2] {
            return Err(WeightsError::UnsupportedShape {
                key: w_key,
                reason: format!(
                    "expected U8 [{expected_out}, {}], found {:?} {:?}",
                    expected_in / 2,
                    w.dtype,
                    w.shape
                ),
            });
        }
        let s = shard.tensor(&s_key)?;
        if s.dtype != UzuDtype::Bf16 || s.shape != [groups, expected_out] {
            return Err(WeightsError::UnsupportedShape {
                key: s_key,
                reason: format!(
                    "expected BF16 [{groups}, {expected_out}], found {:?} {:?}",
                    s.dtype, s.shape
                ),
            });
        }
        let zp_cols = expected_out.div_ceil(2);
        let z = shard.tensor(&z_key)?;
        if z.dtype != UzuDtype::U8 || z.shape != [groups, zp_cols] {
            return Err(WeightsError::UnsupportedShape {
                key: z_key,
                reason: format!(
                    "expected U8 [{groups}, {zp_cols}], found {:?} {:?}",
                    z.dtype, z.shape
                ),
            });
        }

        let input_signs = if expect_in_signs {
            let key = format!("{prefix}.incoherence_signs.input_signs");
            Some(read_i32_vec(&shard.tensor(&key)?, &key, expected_in)?)
        } else {
            None
        };
        let output_signs = if expect_out_signs {
            let key = format!("{prefix}.incoherence_signs.output_signs");
            Some(read_i32_vec(&shard.tensor(&key)?, &key, expected_out)?)
        } else {
            None
        };

        Ok(Self {
            weights: w.bytes,
            scales: s.bytes,
            zero_points: z.bytes,
            full_out: expected_out,
            in_features: expected_in,
            groups,
            input_signs,
            output_signs,
        })
    }

    fn upload_range(
        &self,
        device: &Device,
        row_start: usize,
        out_rows: usize,
        shared_in_signs: Option<&Buffer>,
    ) -> Result<UzuQuantizedUpload, UzuLoadError> {
        if !row_start.is_multiple_of(FWHT32_BLOCK) || !out_rows.is_multiple_of(FWHT32_BLOCK) {
            return Err(WeightsError::UnsupportedShape {
                key: "uzu_slice".into(),
                reason: format!(
                    "row slice {row_start}..{} must align to {FWHT32_BLOCK}",
                    row_start + out_rows
                ),
            }
            .into());
        }
        let row_bytes = self.in_features / 2;
        let w_slice = &self.weights[row_start * row_bytes..(row_start + out_rows) * row_bytes];
        let packed = device.buffer_from_bytes(w_slice)?;
        let emit_zp = device.supports_w4a8_mxu();
        let (scales_bytes, biases_bytes, zp_bytes) = convert_group_output_range(
            self.scales,
            self.zero_points,
            self.full_out,
            self.groups,
            row_start,
            out_rows,
            emit_zp,
        );
        let scales = device.buffer_from_bytes(&scales_bytes)?;
        let biases = device.buffer_from_bytes(&biases_bytes)?;
        let zero_points = match zp_bytes {
            Some(zb) => Some(device.buffer_from_bytes(&zb)?),
            None => None,
        };

        let input_signs = match shared_in_signs {
            Some(buf) => Some(buf.clone()),
            None => match &self.input_signs {
                Some(s) => Some(upload_signs_slice(device, s)?),
                None => None,
            },
        };
        let output_signs = match &self.output_signs {
            Some(s) => Some(upload_signs_slice(
                device,
                &s[row_start..row_start + out_rows],
            )?),
            None => None,
        };

        Ok(UzuQuantizedUpload {
            packed,
            scales,
            biases,
            zero_points,
            input_signs,
            output_signs,
            out: out_rows,
            input: self.in_features,
        })
    }

    /// Build Genie's per-head interleaved `q_proj` (`[Q_0, G_0, Q_1, G_1, ...]`)
    /// from `uzu`'s contiguous `qkvg_projection` (`[Q, K, V, G]`).
    ///
    /// Because `head_dim` (`256`) is a multiple of `FWHT32_BLOCK` (`32`), moving
    /// whole `head_dim`-row blocks preserves every 32-element Hadamard block verbatim.
    fn upload_interleaved_qg(
        &self,
        device: &Device,
        heads: usize,
        head_dim: usize,
        gate_offset: usize,
        shared_in_signs: Option<&Buffer>,
    ) -> Result<UzuQuantizedUpload, UzuLoadError> {
        if !head_dim.is_multiple_of(FWHT32_BLOCK) {
            return Err(WeightsError::UnsupportedShape {
                key: "qkvg_projection".into(),
                reason: format!("head_dim ({head_dim}) must be a multiple of {FWHT32_BLOCK}"),
            }
            .into());
        }
        let out_rows = heads * 2 * head_dim;
        let row_bytes = self.in_features / 2;
        let zp_row_bytes = self.full_out.div_ceil(2);

        let mut packed_bytes = Vec::with_capacity(out_rows * row_bytes);
        let mut out_signs_interleaved = self
            .output_signs
            .as_ref()
            .map(|_| Vec::with_capacity(out_rows));
        for h in 0..heads {
            let q_start = h * head_dim;
            let g_start = gate_offset + h * head_dim;
            packed_bytes.extend_from_slice(
                &self.weights[q_start * row_bytes..(q_start + head_dim) * row_bytes],
            );
            packed_bytes.extend_from_slice(
                &self.weights[g_start * row_bytes..(g_start + head_dim) * row_bytes],
            );
            if let (Some(src), Some(dst)) = (&self.output_signs, &mut out_signs_interleaved) {
                dst.extend_from_slice(&src[q_start..q_start + head_dim]);
                dst.extend_from_slice(&src[g_start..g_start + head_dim]);
            }
        }

        let emit_zp = device.supports_w4a8_mxu();
        let mut out_scales = vec![0u8; out_rows * self.groups * 2];
        let mut out_biases = vec![0u8; out_rows * self.groups * 2];
        let mut out_zp = emit_zp.then(|| vec![0u8; out_rows * self.groups]);
        for g in 0..self.groups {
            let s_row_off = g * self.full_out * 2;
            let z_row_off = g * zp_row_bytes;
            for h in 0..heads {
                for half in 0..2 {
                    let src_base = if half == 0 {
                        h * head_dim
                    } else {
                        gate_offset + h * head_dim
                    };
                    let dst_base = (h * 2 + half) * head_dim;
                    for d in 0..head_dim {
                        let full_r = src_base + d;
                        let s_off = s_row_off + full_r * 2;
                        let s_bits =
                            u16::from_le_bytes([self.scales[s_off], self.scales[s_off + 1]]);
                        let zp_byte = self.zero_points[z_row_off + (full_r >> 1)];
                        let zp_u8 = (zp_byte >> (4 * (full_r & 1))) & 0x0f;
                        let bias_bits = f32_to_bf16_rne(-bf16_to_f32(s_bits) * f32::from(zp_u8));

                        let idx = (dst_base + d) * self.groups + g;
                        let dst_off = idx * 2;
                        out_scales[dst_off..dst_off + 2].copy_from_slice(&s_bits.to_le_bytes());
                        out_biases[dst_off..dst_off + 2].copy_from_slice(&bias_bits.to_le_bytes());
                        if let Some(ref mut zbuf) = out_zp {
                            zbuf[idx] = zp_u8;
                        }
                    }
                }
            }
        }

        let packed = device.buffer_from_bytes(&packed_bytes)?;
        let scales = device.buffer_from_bytes(&out_scales)?;
        let biases = device.buffer_from_bytes(&out_biases)?;
        let zero_points = match out_zp {
            Some(zb) => Some(device.buffer_from_bytes(&zb)?),
            None => None,
        };
        let input_signs = match shared_in_signs {
            Some(buf) => Some(buf.clone()),
            None => match &self.input_signs {
                Some(s) => Some(upload_signs_slice(device, s)?),
                None => None,
            },
        };
        let output_signs = match &out_signs_interleaved {
            Some(s) => Some(upload_signs_slice(device, s)?),
            None => None,
        };

        Ok(UzuQuantizedUpload {
            packed,
            scales,
            biases,
            zero_points,
            input_signs,
            output_signs,
            out: out_rows,
            input: self.in_features,
        })
    }
}

fn load_input_embedding(
    device: &Device,
    shard: &UzuSafetensors,
    vocab: usize,
    hidden: usize,
) -> Result<UzuQuantizedUpload, UzuLoadError> {
    let prefix = "decoder.embedding.input_embedding";
    let groups = hidden / QUANT_GROUP;
    let w_key = format!("{prefix}.quantized.weights");
    let s_key = format!("{prefix}.quantized.scales");
    let z_key = format!("{prefix}.quantized.zero_points");
    let out_signs_key = format!("{prefix}.incoherence_signs.output_signs");

    let w = shard.tensor(&w_key)?;
    if w.dtype != UzuDtype::U8 || w.shape != [vocab, hidden / 2] {
        return Err(WeightsError::UnsupportedShape {
            key: w_key,
            reason: format!(
                "expected U8 [{vocab}, {}], found {:?} {:?}",
                hidden / 2,
                w.dtype,
                w.shape
            ),
        }
        .into());
    }
    let s = shard.tensor(&s_key)?;
    if s.dtype != UzuDtype::Bf16 || s.shape != [vocab, groups] {
        return Err(WeightsError::UnsupportedShape {
            key: s_key,
            reason: format!(
                "expected BF16 [{vocab}, {groups}], found {:?} {:?}",
                s.dtype, s.shape
            ),
        }
        .into());
    }
    let z = shard.tensor(&z_key)?;
    if z.dtype != UzuDtype::U8 || z.shape != [vocab, groups.div_ceil(2)] {
        return Err(WeightsError::UnsupportedShape {
            key: z_key,
            reason: format!(
                "expected U8 [{vocab}, {}], found {:?} {:?}",
                groups.div_ceil(2),
                z.dtype,
                z.shape
            ),
        }
        .into());
    }

    let packed = device.buffer_from_bytes(w.bytes)?;
    let scales = device.buffer_from_bytes(s.bytes)?;
    let biases_bytes = convert_output_group_biases(s.bytes, z.bytes, vocab, groups);
    let biases = device.buffer_from_bytes(&biases_bytes)?;

    let out_signs = read_i32_vec(&shard.tensor(&out_signs_key)?, &out_signs_key, hidden)?;
    let output_signs = Some(upload_signs_slice(device, &out_signs)?);

    Ok(UzuQuantizedUpload {
        packed,
        scales,
        biases,
        zero_points: None,
        input_signs: None,
        output_signs,
        out: vocab,
        input: hidden,
    })
}

/// Load every tensor of an `uzu` checkpoint onto `device` in Genie's native `Q4G64`
/// + bit-packed `FWHT32` sign representation.
pub fn load_uzu_weights(
    directory: &Path,
    config: &TextConfig,
    device: &Device,
    identify: bool,
) -> Result<UzuLoadedWeights, UzuLoadError> {
    let shard_path = directory.join("model.safetensors");
    let shard = UzuSafetensors::open(&shard_path)?;
    let weight_identity = identify.then(|| shard.weight_identity());

    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let vocab = config.vocab_size;

    let embed = load_input_embedding(device, &shard, vocab, hidden)?;
    let lm_head_raw = RawUzuLinear::open(
        &shard,
        "decoder.embedding.output_embedding",
        vocab,
        hidden,
        true,
        false,
    )?;
    let lm_head = lm_head_raw.upload_range(device, 0, vocab, None)?;
    let final_norm = upload_f32_tensor(
        device,
        &shard,
        "decoder.transformer.output_norm.scales",
        &[hidden],
        1.0,
    )?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for index in 0..config.num_hidden_layers {
        let root = format!("decoder.transformer.layers.{index}");
        let input_layernorm = upload_f32_tensor(
            device,
            &shard,
            &format!("{root}.mixer.pre_norm.scales"),
            &[hidden],
            1.0,
        )?;
        let post_attention_layernorm = upload_f32_tensor(
            device,
            &shard,
            &format!("{root}.mlp.pre_norm.scales"),
            &[hidden],
            1.0,
        )?;

        // uzu DenseMLP `up_projection` is `[value (up_proj), gate (gate_proj)]`
        // (verified from `gated_act_mul.metal` lines 65-72 & `common/gated_act_mul.h`).
        let mlp_up_raw = RawUzuLinear::open(
            &shard,
            &format!("{root}.mlp.body.up_projection.weights"),
            2 * intermediate,
            hidden,
            true,
            true,
        )?;
        let mlp_in_signs = match &mlp_up_raw.input_signs {
            Some(s) => Some(upload_signs_slice(device, s)?),
            None => None,
        };
        let up_proj = mlp_up_raw.upload_range(device, 0, intermediate, mlp_in_signs.as_ref())?;
        let gate_proj =
            mlp_up_raw.upload_range(device, intermediate, intermediate, mlp_in_signs.as_ref())?;

        let mlp_down_raw = RawUzuLinear::open(
            &shard,
            &format!("{root}.mlp.body.down_projection.weights"),
            hidden,
            intermediate,
            true,
            true,
        )?;
        let down_proj = mlp_down_raw.upload_range(device, 0, hidden, None)?;

        if config.is_linear_layer(index) {
            let conv_dim = config.conv_dim();
            let value_dim = config.value_dim();
            let v_heads = config.linear_num_value_heads;
            let total_in_proj = conv_dim + value_dim + 2 * v_heads;

            let in_proj_raw = RawUzuLinear::open(
                &shard,
                &format!("{root}.mixer.body.in_proj.weights"),
                total_in_proj,
                hidden,
                true,
                true,
            )?;
            let in_signs = match &in_proj_raw.input_signs {
                Some(s) => Some(upload_signs_slice(device, s)?),
                None => None,
            };
            let in_proj_qkv = in_proj_raw.upload_range(device, 0, conv_dim, in_signs.as_ref())?;
            let in_proj_z =
                in_proj_raw.upload_range(device, conv_dim, value_dim, in_signs.as_ref())?;
            let in_proj_ba = in_proj_raw.upload_range(
                device,
                conv_dim + value_dim,
                2 * v_heads,
                in_signs.as_ref(),
            )?;

            let out_proj_raw = RawUzuLinear::open(
                &shard,
                &format!("{root}.mixer.body.out_proj.weights"),
                hidden,
                value_dim,
                true,
                true,
            )?;
            let out_proj = out_proj_raw.upload_range(device, 0, hidden, None)?;

            let conv = upload_f32_as_bf16_tensor(
                device,
                &shard,
                &format!("{root}.mixer.body.conv.weights"),
                &[conv_dim, config.linear_conv_kernel_dim],
            )?;
            let norm = upload_f32_tensor(
                device,
                &shard,
                &format!("{root}.mixer.body.norm.scales"),
                &[config.linear_value_head_dim],
                0.0,
            )?;
            let a_log = upload_f32_tensor(
                device,
                &shard,
                &format!("{root}.mixer.body.a_log"),
                &[v_heads],
                0.0,
            )?;
            let dt_bias = upload_f32_tensor(
                device,
                &shard,
                &format!("{root}.mixer.body.dt_bias"),
                &[v_heads],
                0.0,
            )?;

            layers.push(UzuLayerUpload::Delta {
                in_proj_qkv,
                in_proj_z,
                in_proj_ba,
                out_proj,
                conv,
                norm,
                a_log,
                dt_bias,
                input_layernorm,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
            });
        } else {
            let heads = config.num_attention_heads;
            let kv_heads = config.num_key_value_heads;
            let head_dim = config.head_dim;
            let q_dim = heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let total_qkvg = q_dim + 2 * kv_dim + q_dim;

            let qkvg_raw = RawUzuLinear::open(
                &shard,
                &format!("{root}.mixer.body.qkvg_projection.weights"),
                total_qkvg,
                hidden,
                true,
                true,
            )?;
            let in_signs = match &qkvg_raw.input_signs {
                Some(s) => Some(upload_signs_slice(device, s)?),
                None => None,
            };
            let q = qkvg_raw.upload_interleaved_qg(
                device,
                heads,
                head_dim,
                q_dim + 2 * kv_dim,
                in_signs.as_ref(),
            )?;
            let k = qkvg_raw.upload_range(device, q_dim, kv_dim, in_signs.as_ref())?;
            let v = qkvg_raw.upload_range(device, q_dim + kv_dim, kv_dim, in_signs.as_ref())?;

            let o_raw = RawUzuLinear::open(
                &shard,
                &format!("{root}.mixer.body.out_projection.weights"),
                hidden,
                q_dim,
                true,
                true,
            )?;
            let o = o_raw.upload_range(device, 0, hidden, None)?;

            let q_norm = upload_f32_tensor(
                device,
                &shard,
                &format!("{root}.mixer.body.query_norm.scales"),
                &[head_dim],
                1.0,
            )?;
            let k_norm = upload_f32_tensor(
                device,
                &shard,
                &format!("{root}.mixer.body.key_norm.scales"),
                &[head_dim],
                1.0,
            )?;

            layers.push(UzuLayerUpload::Attention {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                input_layernorm,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }
    }

    Ok(UzuLoadedWeights {
        weight_identity,
        embed,
        lm_head,
        final_norm,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_group_output_scales_and_packed_zero_points_to_affine_biases() {
        // full_out = 4, groups = 2
        // scales[g, r]: g=0 -> [0.5, 1.0, 2.0, 0.25], g=1 -> [1.5, 0.5, 4.0, 0.125]
        let s_vals: [[f32; 4]; 2] = [[0.5, 1.0, 2.0, 0.25], [1.5, 0.5, 4.0, 0.125]];
        let mut s_bytes = Vec::new();
        for g in &s_vals {
            for &v in g {
                s_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
        }
        // zp[g, r]: low nibble = even r, high nibble = odd r
        // g=0: r=0..3 -> [7, 8, 9, 10] -> bytes [0x87, 0xa9]
        // g=1: r=0..3 -> [1, 2, 3, 4]  -> bytes [0x21, 0x43]
        let zp_bytes = vec![0x87u8, 0xa9, 0x21, 0x43];
        let (scales_out, biases_out, zp_out) =
            convert_group_output_range(&s_bytes, &zp_bytes, 4, 2, 1, 2, true);
        let zp_out = zp_out.expect("emit_zp=true");
        let zps: [[f32; 4]; 2] = [[7.0, 8.0, 9.0, 10.0], [1.0, 2.0, 3.0, 4.0]];
        for local_r in 0..2 {
            let full_r = 1 + local_r;
            for g in 0..2 {
                let off = (local_r * 2 + g) * 2;
                let s = bf16_to_f32(u16::from_le_bytes([scales_out[off], scales_out[off + 1]]));
                let b = bf16_to_f32(u16::from_le_bytes([biases_out[off], biases_out[off + 1]]));
                assert_eq!(s, s_vals[g][full_r]);
                assert_eq!(b, -s_vals[g][full_r] * zps[g][full_r]);
                assert_eq!(zp_out[local_r * 2 + g], zps[g][full_r] as u8);
            }
        }
    }

    #[test]
    fn detects_and_parses_minimal_uzu_config() {
        let doc = serde_json::json!({
            "type": "LanguageModelConfig",
            "decoder_config": {
                "vocab_size": 1024,
                "embedding_config": { "type": "UntiedEmbeddingConfig" },
                "transformer_config": {
                    "model_dim": 128,
                    "hidden_dim": 256,
                    "output_norm_config": { "epsilon": 1e-6, "scale_offset": 1.0 },
                    "layer_configs": [
                        {
                            "mixer": {
                                "body_config": {
                                    "type": "DeltaNetConfig",
                                    "num_heads": 4,
                                    "num_groups": 2,
                                    "head_dim": 32,
                                    "value_head_dim": 32,
                                    "kernel_size": 4
                                }
                            }
                        },
                        {
                            "mixer": {
                                "body_config": {
                                    "type": "AttentionConfig",
                                    "num_heads": 4,
                                    "num_groups": 2,
                                    "head_dim": 32,
                                    "has_gate": true
                                }
                            },
                            "rope_config": {
                                "type": "UnscaledRoPEConfig",
                                "base": 10000000.0,
                                "max_sequence_length": 65536,
                                "head_dim": 16
                            }
                        }
                    ]
                }
            },
            "generation_config": {
                "stop_token_ids": [100, 101]
            }
        });
        assert!(is_uzu_config_json(&doc));
        let cfg = parse_uzu_config(&doc).expect("uzu config parses");
        assert_eq!(cfg.text.hidden_size, 128);
        assert_eq!(cfg.text.intermediate_size, 256);
        assert_eq!(cfg.text.num_hidden_layers, 2);
        assert_eq!(cfg.text.full_attention_interval, 2);
        assert_eq!(cfg.text.rotary_dim(), 16);
        assert!(cfg.text.attn_output_gate);
        assert_eq!(
            cfg.text.stop_ids().into_iter().collect::<Vec<_>>(),
            vec![100, 101]
        );
    }
}
