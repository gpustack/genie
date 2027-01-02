#![forbid(unsafe_code)]

//! Contract PoC and negative-control test suite for `DFly2.1` (`hy_v4_next_dfly`,
//! `schema_version = 2`) and cross-architecture GGUF v3 norm centering & RoPE /
//! Q-K row-order contracts (`hy_v4_flash`, `nemochonk` / `pixtral`, `muse-glimmer`).
//!
//! Pure CPU FP64/FP32 deterministic verification — zero GPU, zero network calls,
//! zero external test fixtures.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use blocks::engram::{bf16_to_f32, f32_to_bf16};
use blocks::gguf::{
    inspect_dfly_gguf, DflyHeaderMetadata, GgmlType, GgufError, GgufFile, GgufMetadataArray,
    GgufMetadataValue, GgufValueType, DEFAULT_GGUF_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_3,
};
use blocks::{norm_weight_centering_warning, rms_norm_f64, NormWeightCentering};
use metal::nn::mla::build_interleaved_mrope_selector;

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG & Vector Math Helpers
// ---------------------------------------------------------------------------

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) / ((1u64 << 53) as f64)
    }

    fn next_signed_f64(&mut self, scale: f64) -> f64 {
        (self.next_unit_f64() * 2.0 - 1.0) * scale
    }

    fn next_normal_approx(&mut self, mean: f64, std_dev: f64) -> f64 {
        let mut sum = 0.0f64;
        for _ in 0..12 {
            sum += self.next_unit_f64();
        }
        mean + (sum - 6.0) * std_dev
    }

    fn fill_f32_bf16_roundtrip(&mut self, len: usize, scale: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            let v = self.next_signed_f64(scale) as f32;
            let bits = f32_to_bf16(v);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn fill_f32_bytes(&mut self, len: usize, mean: f64, spread: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            let v = (mean + self.next_signed_f64(spread)) as f32;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

fn f32_slice_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn cosine_sim_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num = dot_f64(a, b);
    let na = dot_f64(a, a).sqrt();
    let nb = dot_f64(b, b).sqrt();
    assert!(na > 0.0 && nb > 0.0, "zero norm in cosine similarity");
    num / (na * nb)
}

fn max_abs_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn matvec_f64(w: &[f64], x: &[f64], out_features: usize, in_features: usize) -> Vec<f64> {
    assert_eq!(w.len(), out_features * in_features);
    assert_eq!(x.len(), in_features);
    let mut out = Vec::with_capacity(out_features);
    for o in 0..out_features {
        out.push(dot_f64(&w[o * in_features..(o + 1) * in_features], x));
    }
    out
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn rms_norm_vec_f64(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    rms_norm_f64(x, Some(weight), eps, &mut out).expect("valid rms_norm_f64 inputs");
    out
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("genie-hy4-dfly21-{prefix}-{pid}-{nanos}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// 1. SynthGgufBuilder (In-Memory GGUF v3 Serializer)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct SynthTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    payload: Option<Vec<u8>>,
}

#[derive(Clone)]
struct SynthGgufBuilder {
    alignment: Option<u32>,
    kvs: Vec<(String, GgufMetadataValue)>,
    tensors: Vec<SynthTensor>,
}

impl SynthGgufBuilder {
    fn new() -> Self {
        Self {
            alignment: None,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn set_kv(&mut self, key: impl Into<String>, value: GgufMetadataValue) {
        let key_str = key.into();
        if let Some((_, existing)) = self.kvs.iter_mut().find(|(k, _)| k == &key_str) {
            *existing = value;
        } else {
            self.kvs.push((key_str, value));
        }
    }

    fn remove_kv(&mut self, key: &str) {
        self.kvs.retain(|(k, _)| k != key);
    }

    fn add_tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, ggml_type: GgmlType) {
        self.tensors.push(SynthTensor {
            name: name.into(),
            dims,
            ggml_type,
            payload: None,
        });
    }

    fn add_tensor_with_payload(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        payload: Vec<u8>,
    ) {
        let expected = ggml_type
            .tensor_bytes(&dims)
            .expect("valid synthetic tensor shape");
        assert_eq!(
            payload.len() as u64,
            expected,
            "synthetic tensor payload byte length mismatch"
        );
        self.tensors.push(SynthTensor {
            name: name.into(),
            dims,
            ggml_type,
            payload: Some(payload),
        });
    }

    fn remove_tensor(&mut self, name: &str) {
        self.tensors.retain(|t| t.name != name);
    }

    fn replace_tensor_dims(&mut self, name: &str, new_dims: Vec<u64>) {
        let tensor = self
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .expect("tensor present to resize");
        tensor.dims = new_dims;
        tensor.payload = None;
    }

    fn encode_header(&self) -> (Vec<u8>, Vec<u64>, u64) {
        let align = u64::from(self.alignment.unwrap_or(DEFAULT_GGUF_ALIGNMENT as u32));
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (key, value) in &self.kvs {
            write_gguf_str(&mut out, key);
            write_gguf_value(&mut out, value);
        }

        let mut next_offset = 0u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            offsets.push(next_offset);
            let byte_len = t
                .ggml_type
                .tensor_bytes(&t.dims)
                .expect("valid tensor dimensions");
            next_offset = next_offset
                .checked_add(align_up_u64(byte_len, align))
                .expect("tensor layout offset overflow");
        }

        for (t, &offset) in self.tensors.iter().zip(offsets.iter()) {
            write_gguf_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }

        if !self.tensors.is_empty() {
            let data_offset = align_up_u64(out.len() as u64, align);
            out.resize(data_offset as usize, 0);
        }
        (out, offsets, next_offset)
    }

    fn build_header_only(&self) -> (Vec<u8>, u64) {
        let (header, _, total_aligned_tensor_bytes) = self.encode_header();
        let virtual_file_len = (header.len() as u64)
            .checked_add(total_aligned_tensor_bytes)
            .expect("virtual file len overflow");
        (header, virtual_file_len)
    }

    fn build_with_payloads(&self) -> Vec<u8> {
        let (mut out, offsets, total_aligned_tensor_bytes) = self.encode_header();
        let data_offset = out.len();
        out.resize(data_offset + total_aligned_tensor_bytes as usize, 0);
        for (t, &offset) in self.tensors.iter().zip(offsets.iter()) {
            if let Some(payload) = &t.payload {
                let start = data_offset + (offset as usize);
                out[start..start + payload.len()].copy_from_slice(payload);
            }
        }
        out
    }
}

fn align_up_u64(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_value(out: &mut Vec<u8>, value: &GgufMetadataValue) {
    out.extend_from_slice(&value.value_type().as_u32().to_le_bytes());
    write_gguf_value_payload(out, value);
}

fn write_gguf_value_payload(out: &mut Vec<u8>, value: &GgufMetadataValue) {
    match value {
        GgufMetadataValue::U8(v) => out.push(*v),
        GgufMetadataValue::I8(v) => out.push(*v as u8),
        GgufMetadataValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Bool(v) => out.push(u8::from(*v)),
        GgufMetadataValue::String(s) => write_gguf_str(out, s),
        GgufMetadataValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Array(arr) => write_gguf_array_payload(out, arr),
    }
}

fn write_gguf_array_payload(out: &mut Vec<u8>, arr: &GgufMetadataArray) {
    out.extend_from_slice(&arr.element_type().as_u32().to_le_bytes());
    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    match arr {
        GgufMetadataArray::U8(vs) => out.extend_from_slice(vs),
        GgufMetadataArray::I8(vs) => out.extend(vs.iter().map(|&v| v as u8)),
        GgufMetadataArray::U16(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::I16(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::U32(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::I32(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::F32(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::Bool(vs) => out.extend(vs.iter().map(|&v| u8::from(v))),
        GgufMetadataArray::String(vs) => vs.iter().for_each(|s| write_gguf_str(out, s)),
        GgufMetadataArray::U64(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::I64(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::F64(vs) => vs
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        GgufMetadataArray::Array(vs) => vs
            .iter()
            .for_each(|inner| write_gguf_array_payload(out, inner)),
    }
}

// ---------------------------------------------------------------------------
// 2. Dfly21HeaderContract & Dfly21ContractError (All 12 Fail-Closed Rules)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Dfly21ContractError {
    Gguf(GgufError),
    WrongArchitecture(String),
    RejectedFileType(String),
    UnsupportedSchemaVersion(u32),
    IncompatibleMtpFusion {
        schema_version: u32,
        mtp_fusion: String,
    },
    UnsupportedRopeLayout(String),
    InvalidBoolFlag {
        key: &'static str,
        expected: bool,
        actual: bool,
    },
    MissingMetadata(String),
    InvalidMetadataType {
        key: String,
        expected: GgufValueType,
        actual: GgufValueType,
    },
    InvalidMetadataValue {
        key: String,
        reason: String,
    },
    TargetMismatch(String),
    MissingTensor(String),
    InvalidTensorShape {
        tensor: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    UnsupportedTensorType {
        tensor: String,
        expected: &'static str,
        actual: GgmlType,
    },
    UnexpectedTensorCount {
        expected: usize,
        actual: usize,
    },
    InvalidDraftCount {
        n_draft: usize,
        max_draft: usize,
    },
}

impl fmt::Display for Dfly21ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "GGUF error: {e}"),
            Self::WrongArchitecture(arch) => {
                write!(f, "expected architecture 'hy_v4_next_dfly', got '{arch}'")
            }
            Self::RejectedFileType(ty) => write!(f, "rejected general.type '{ty}'"),
            Self::UnsupportedSchemaVersion(v) => {
                write!(f, "unsupported DFly schema_version {v} (expected 2)")
            }
            Self::IncompatibleMtpFusion {
                schema_version,
                mtp_fusion,
            } => write!(
                f,
                "incompatible (schema_version={schema_version}, mtp_fusion='{mtp_fusion}')"
            ),
            Self::UnsupportedRopeLayout(layout) => {
                write!(f, "unsupported rope_layout '{layout}'")
            }
            Self::InvalidBoolFlag {
                key,
                expected,
                actual,
            } => write!(f, "metadata {key}: expected {expected}, got {actual}"),
            Self::MissingMetadata(k) => write!(f, "missing metadata key '{k}'"),
            Self::InvalidMetadataType {
                key,
                expected,
                actual,
            } => write!(
                f,
                "metadata key '{key}' has type {actual:?}, expected {expected:?}"
            ),
            Self::InvalidMetadataValue { key, reason } => {
                write!(f, "invalid metadata '{key}': {reason}")
            }
            Self::TargetMismatch(reason) => write!(f, "target mismatch: {reason}"),
            Self::MissingTensor(name) => write!(f, "missing required tensor '{name}'"),
            Self::InvalidTensorShape {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::UnsupportedTensorType {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' type mismatch: expected {expected}, got {actual}"
            ),
            Self::UnexpectedTensorCount { expected, actual } => {
                write!(f, "expected {expected} tensors, got {actual}")
            }
            Self::InvalidDraftCount { n_draft, max_draft } => {
                write!(
                    f,
                    "invalid draft count {n_draft} (must be in 1..={max_draft})"
                )
            }
        }
    }
}

impl From<GgufError> for Dfly21ContractError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

#[derive(Clone, Copy)]
struct TargetModelSpec<'a> {
    num_layers: usize,
    swa_pattern: &'a [bool],
    head_counts: &'a [usize],
    hidden_size: usize,
    vocab_size: usize,
    mrope_sections: [usize; 3],
    index_top_k: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct Dfly21HeaderContract {
    schema_version: u32,
    mtp_fusion: String,
    logit_correction_rank: usize,
    block_count: usize,
    block_size: usize,
    context_length: usize,
    embedding_length: usize,
    feed_forward_length: usize,
    head_count: usize,
    head_count_kv: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    key_length: usize,
    value_length: usize,
    key_length_mla: usize,
    value_length_mla: usize,
    nope_head_dim: usize,
    rope_dimension_count: usize,
    rope_freq_base: f64,
    rms_norm_eps: f64,
    source_mrope_sections: [usize; 3],
    target_kv_layers: Vec<usize>,
    target_index_layers: Vec<usize>,
    target_index_top_k: usize,
    mask_token_id: usize,
    vocab_size: usize,
    matrix_type: GgmlType,
}

fn req_str<'a>(file: &'a GgufFile, key: &str) -> Result<&'a str, Dfly21ContractError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Dfly21ContractError::MissingMetadata(key.to_string()))?;
    val.as_str()
        .ok_or_else(|| Dfly21ContractError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::String,
            actual: val.value_type(),
        })
}

fn req_bool(file: &GgufFile, key: &str) -> Result<bool, Dfly21ContractError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Dfly21ContractError::MissingMetadata(key.to_string()))?;
    val.as_bool()
        .ok_or_else(|| Dfly21ContractError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::Bool,
            actual: val.value_type(),
        })
}

fn req_u32(file: &GgufFile, key: &str) -> Result<u32, Dfly21ContractError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Dfly21ContractError::MissingMetadata(key.to_string()))?;
    val.as_u32()
        .ok_or_else(|| Dfly21ContractError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::U32,
            actual: val.value_type(),
        })
}

fn req_positive_f64(file: &GgufFile, key: &str) -> Result<f64, Dfly21ContractError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Dfly21ContractError::MissingMetadata(key.to_string()))?;
    let v = match val {
        GgufMetadataValue::F32(x) => f64::from(*x),
        GgufMetadataValue::F64(x) => *x,
        other => {
            return Err(Dfly21ContractError::InvalidMetadataType {
                key: key.to_string(),
                expected: GgufValueType::F32,
                actual: other.value_type(),
            });
        }
    };
    if !v.is_finite() || v <= 0.0 {
        return Err(Dfly21ContractError::InvalidMetadataValue {
            key: key.to_string(),
            reason: format!("expected finite positive float, got {v}"),
        });
    }
    Ok(v)
}

fn req_i32_array_non_negative(
    file: &GgufFile,
    key: &str,
) -> Result<Vec<usize>, Dfly21ContractError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Dfly21ContractError::MissingMetadata(key.to_string()))?;
    let arr = val
        .as_array()
        .ok_or_else(|| Dfly21ContractError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::Array,
            actual: val.value_type(),
        })?;
    let mut out = Vec::with_capacity(arr.len());
    match arr {
        GgufMetadataArray::I32(vs) => {
            for &v in vs {
                if v < 0 {
                    return Err(Dfly21ContractError::InvalidMetadataValue {
                        key: key.to_string(),
                        reason: format!("negative integer element {v}"),
                    });
                }
                out.push(v as usize);
            }
        }
        GgufMetadataArray::U32(vs) => {
            for &v in vs {
                out.push(v as usize);
            }
        }
        other => {
            return Err(Dfly21ContractError::InvalidMetadataType {
                key: key.to_string(),
                expected: GgufValueType::I32,
                actual: other.element_type(),
            });
        }
    }
    Ok(out)
}

fn verify_tensor_spec(
    file: &GgufFile,
    name: &str,
    expected_dims: &[u64],
    expected_type: Option<GgmlType>,
) -> Result<GgmlType, Dfly21ContractError> {
    let info = file
        .tensor(name)
        .ok_or_else(|| Dfly21ContractError::MissingTensor(name.to_string()))?;
    if info.dims != expected_dims {
        return Err(Dfly21ContractError::InvalidTensorShape {
            tensor: name.to_string(),
            expected: expected_dims.to_vec(),
            actual: info.dims.clone(),
        });
    }
    match expected_type {
        Some(ty) if info.ggml_type != ty => Err(Dfly21ContractError::UnsupportedTensorType {
            tensor: name.to_string(),
            expected: ty.name(),
            actual: info.ggml_type,
        }),
        Some(ty) => Ok(ty),
        None => match info.ggml_type {
            GgmlType::Bf16 | GgmlType::Q8_0 => Ok(info.ggml_type),
            other => Err(Dfly21ContractError::UnsupportedTensorType {
                tensor: name.to_string(),
                expected: "bf16 or q8_0",
                actual: other,
            }),
        },
    }
}

impl Dfly21HeaderContract {
    fn from_gguf(
        file: &GgufFile,
        target: &TargetModelSpec<'_>,
    ) -> Result<Self, Dfly21ContractError> {
        // Rule 1: general.architecture & general.type.
        let arch = req_str(file, "general.architecture")?;
        if arch != "hy_v4_next_dfly" {
            return Err(Dfly21ContractError::WrongArchitecture(arch.to_string()));
        }
        if let Some(ty_val) = file.metadata("general.type") {
            let ty = ty_val
                .as_str()
                .ok_or_else(|| Dfly21ContractError::InvalidMetadataType {
                    key: "general.type".to_string(),
                    expected: GgufValueType::String,
                    actual: ty_val.value_type(),
                })?;
            if ty == "mmproj" {
                return Err(Dfly21ContractError::RejectedFileType(ty.to_string()));
            }
        }

        // Rules 2 & 3: schema_version == 2 and mtp_fusion == "fuse012" (reject cross-wiring).
        let schema_version = req_u32(file, "hy_v4_next_dfly.schema_version")?;
        let mtp_fusion = req_str(file, "hy_v4_next_dfly.mtp_fusion")?.to_string();
        match (schema_version, mtp_fusion.as_str()) {
            (2, "fuse012") => {}
            (1, "fuse012") | (2, _) => {
                return Err(Dfly21ContractError::IncompatibleMtpFusion {
                    schema_version,
                    mtp_fusion,
                });
            }
            (v, _) => {
                return Err(Dfly21ContractError::UnsupportedSchemaVersion(v));
            }
        }

        // Rules 4, 5, 6: rope_layout, has_confidence_head, causal, head_count_kv.
        let rope_layout = req_str(file, "hy_v4_next_dfly.rope_layout")?;
        if rope_layout != "norm_adjacent" {
            return Err(Dfly21ContractError::UnsupportedRopeLayout(
                rope_layout.to_string(),
            ));
        }
        let has_conf = req_bool(file, "hy_v4_next_dfly.has_confidence_head")?;
        if !has_conf {
            return Err(Dfly21ContractError::InvalidBoolFlag {
                key: "hy_v4_next_dfly.has_confidence_head",
                expected: true,
                actual: has_conf,
            });
        }
        let causal = req_bool(file, "hy_v4_next_dfly.attention.causal")?;
        if !causal {
            return Err(Dfly21ContractError::InvalidBoolFlag {
                key: "hy_v4_next_dfly.attention.causal",
                expected: true,
                actual: causal,
            });
        }
        let head_count_kv = req_u32(file, "hy_v4_next_dfly.attention.head_count_kv")? as usize;
        if head_count_kv != 1 {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.attention.head_count_kv".to_string(),
                reason: format!("MLA MQA requires head_count_kv == 1, got {head_count_kv}"),
            });
        }

        // Rule 7: block_size, block_count, logit_correction_rank, context_length, H, F.
        let logit_correction_rank =
            req_u32(file, "hy_v4_next_dfly.logit_correction_rank")? as usize;
        if logit_correction_rank == 0 {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.logit_correction_rank".to_string(),
                reason: "must be > 0".to_string(),
            });
        }
        let block_count = req_u32(file, "hy_v4_next_dfly.block_count")? as usize;
        if block_count == 0 {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.block_count".to_string(),
                reason: "must be >= 1".to_string(),
            });
        }
        let block_size = req_u32(file, "hy_v4_next_dfly.block_size")? as usize;
        if !(2..=16).contains(&block_size) {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.block_size".to_string(),
                reason: format!("expected block_size in 2..=16, got {block_size}"),
            });
        }
        let context_length = req_u32(file, "hy_v4_next_dfly.context_length")? as usize;
        if context_length < block_size {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.context_length".to_string(),
                reason: format!("context_length {context_length} < block_size {block_size}"),
            });
        }
        let embedding_length = req_u32(file, "hy_v4_next_dfly.embedding_length")? as usize;
        if embedding_length != target.hidden_size {
            return Err(Dfly21ContractError::TargetMismatch(format!(
                "embedding_length {embedding_length} != target hidden_size {}",
                target.hidden_size
            )));
        }
        let feed_forward_length = req_u32(file, "hy_v4_next_dfly.feed_forward_length")? as usize;
        if feed_forward_length == 0 {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.feed_forward_length".to_string(),
                reason: "must be > 0".to_string(),
            });
        }

        // Rule 8: MLA dimensions.
        let head_count = req_u32(file, "hy_v4_next_dfly.attention.head_count")? as usize;
        let q_lora_rank = req_u32(file, "hy_v4_next_dfly.attention.q_lora_rank")? as usize;
        let kv_lora_rank = req_u32(file, "hy_v4_next_dfly.attention.kv_lora_rank")? as usize;
        let key_length = req_u32(file, "hy_v4_next_dfly.attention.key_length")? as usize;
        let value_length = req_u32(file, "hy_v4_next_dfly.attention.value_length")? as usize;
        let key_length_mla = req_u32(file, "hy_v4_next_dfly.attention.key_length_mla")? as usize;
        let value_length_mla =
            req_u32(file, "hy_v4_next_dfly.attention.value_length_mla")? as usize;
        let rope_dimension_count = req_u32(file, "hy_v4_next_dfly.rope.dimension_count")? as usize;
        let rms_norm_eps =
            req_positive_f64(file, "hy_v4_next_dfly.attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = req_positive_f64(file, "hy_v4_next_dfly.rope.freq_base")?;

        if head_count == 0 || q_lora_rank == 0 || kv_lora_rank == 0 || value_length_mla == 0 {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.attention".to_string(),
                reason: "head_count, q_lora_rank, kv_lora_rank, value_length_mla must be > 0"
                    .to_string(),
            });
        }
        if rope_dimension_count == 0 || !rope_dimension_count.is_multiple_of(2) {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.rope.dimension_count".to_string(),
                reason: format!("must be positive and even, got {rope_dimension_count}"),
            });
        }
        if key_length != kv_lora_rank + rope_dimension_count {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.attention.key_length".to_string(),
                reason: format!(
                    "key_length {key_length} != kv_lora_rank {kv_lora_rank} + rope {rope_dimension_count}"
                ),
            });
        }
        if value_length != kv_lora_rank {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.attention.value_length".to_string(),
                reason: format!("value_length {value_length} != kv_lora_rank {kv_lora_rank}"),
            });
        }
        if key_length_mla <= rope_dimension_count {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.attention.key_length_mla".to_string(),
                reason: format!(
                    "key_length_mla {key_length_mla} <= rope_dimension_count {rope_dimension_count}"
                ),
            });
        }
        let nope_head_dim = key_length_mla - rope_dimension_count;

        // Rule 9: source_mrope_sections.
        let sec_vec = req_i32_array_non_negative(file, "hy_v4_next_dfly.source_mrope_sections")?;
        if sec_vec.len() != 3 || sec_vec.contains(&0) {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.source_mrope_sections".to_string(),
                reason: format!("expected 3 positive sections, got {sec_vec:?}"),
            });
        }
        let source_mrope_sections = [sec_vec[0], sec_vec[1], sec_vec[2]];
        if 2 * source_mrope_sections.iter().sum::<usize>() != rope_dimension_count {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.source_mrope_sections".to_string(),
                reason: format!(
                    "2 * sum({source_mrope_sections:?}) != rope_dimension_count {rope_dimension_count}"
                ),
            });
        }
        if source_mrope_sections != target.mrope_sections {
            return Err(Dfly21ContractError::TargetMismatch(format!(
                "source_mrope_sections {source_mrope_sections:?} != target {:?}",
                target.mrope_sections
            )));
        }
        build_interleaved_mrope_selector(
            [
                source_mrope_sections[0] as u32,
                source_mrope_sections[1] as u32,
                source_mrope_sections[2] as u32,
            ],
            rope_dimension_count,
        )
        .map_err(|e| Dfly21ContractError::InvalidMetadataValue {
            key: "hy_v4_next_dfly.source_mrope_sections".to_string(),
            reason: e.to_string(),
        })?;

        // Rule 10: target_kv_layers, target_index_layers, target_index_top_k.
        let target_kv_layers =
            req_i32_array_non_negative(file, "hy_v4_next_dfly.target_kv_layers")?;
        let target_index_layers =
            req_i32_array_non_negative(file, "hy_v4_next_dfly.target_index_layers")?;
        if target_kv_layers.len() != block_count {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.target_kv_layers".to_string(),
                reason: format!(
                    "len {} != block_count {block_count}",
                    target_kv_layers.len()
                ),
            });
        }
        if target_index_layers != target_kv_layers {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "hy_v4_next_dfly.target_index_layers".to_string(),
                reason: format!(
                    "target_index_layers {target_index_layers:?} != target_kv_layers {target_kv_layers:?}"
                ),
            });
        }
        for w in target_kv_layers.windows(2) {
            if w[0] >= w[1] {
                return Err(Dfly21ContractError::InvalidMetadataValue {
                    key: "hy_v4_next_dfly.target_kv_layers".to_string(),
                    reason: format!("layers must be strictly increasing: {target_kv_layers:?}"),
                });
            }
        }
        for &layer in &target_kv_layers {
            if layer >= target.num_layers {
                return Err(Dfly21ContractError::TargetMismatch(format!(
                    "target_kv_layer {layer} >= target.num_layers {}",
                    target.num_layers
                )));
            }
            if target.swa_pattern[layer] {
                return Err(Dfly21ContractError::TargetMismatch(format!(
                    "target_kv_layer {layer} is an SWA layer, expected DSA"
                )));
            }
            if target.head_counts[layer] != head_count {
                return Err(Dfly21ContractError::TargetMismatch(format!(
                    "target layer {layer} head_count {} != dfly {head_count}",
                    target.head_counts[layer]
                )));
            }
        }
        let target_index_top_k = req_u32(file, "hy_v4_next_dfly.target_index_top_k")? as usize;
        if target_index_top_k == 0 || target_index_top_k != target.index_top_k {
            return Err(Dfly21ContractError::TargetMismatch(format!(
                "target_index_top_k {target_index_top_k} != target {}",
                target.index_top_k
            )));
        }

        // Rule 11: tokenizer.ggml.tokens & mask_token_id.
        let tokens_val = file
            .metadata("tokenizer.ggml.tokens")
            .ok_or_else(|| Dfly21ContractError::MissingMetadata("tokenizer.ggml.tokens".into()))?;
        let tokens = tokens_val.as_string_array().ok_or_else(|| {
            Dfly21ContractError::InvalidMetadataType {
                key: "tokenizer.ggml.tokens".to_string(),
                expected: GgufValueType::String,
                actual: tokens_val.value_type(),
            }
        })?;
        let vocab_size = tokens.len();
        if vocab_size != target.vocab_size {
            return Err(Dfly21ContractError::TargetMismatch(format!(
                "vocab_size {vocab_size} != target {}",
                target.vocab_size
            )));
        }
        let mask_token_id = req_u32(file, "tokenizer.ggml.mask_token_id")? as usize;
        if mask_token_id >= vocab_size {
            return Err(Dfly21ContractError::InvalidMetadataValue {
                key: "tokenizer.ggml.mask_token_id".to_string(),
                reason: format!("mask_token_id {mask_token_id} >= vocab_size {vocab_size}"),
            });
        }

        // Rule 12: Exact 16 * block_count + 16 tensor inventory & shapes.
        let expected_tensor_count = 16 * block_count + 16;
        if file.tensor_count() != expected_tensor_count {
            return Err(Dfly21ContractError::UnexpectedTensorCount {
                expected: expected_tensor_count,
                actual: file.tensor_count(),
            });
        }

        let h = embedding_length as u64;
        let f = feed_forward_length as u64;
        let rq = q_lora_rank as u64;
        let rkv = kv_lora_rank as u64;
        let hq = head_count as u64;
        let dnope = nope_head_dim as u64;
        let drope = rope_dimension_count as u64;
        let dqk = key_length_mla as u64;
        let dv = value_length_mla as u64;
        let rlc = logit_correction_rank as u64;
        let v = vocab_size as u64;

        let mut inferred_matrix_type: Option<GgmlType> = None;
        let mut check_matrix = |name: &str, dims: &[u64]| -> Result<(), Dfly21ContractError> {
            let ty = verify_tensor_spec(file, name, dims, inferred_matrix_type)?;
            inferred_matrix_type.get_or_insert(ty);
            Ok(())
        };

        for i in 0..block_count {
            verify_tensor_spec(
                file,
                &format!("blk.{i}.attn_norm.weight"),
                &[h],
                Some(GgmlType::F32),
            )?;
            check_matrix(&format!("blk.{i}.attn_q_a.weight"), &[h, rq])?;
            verify_tensor_spec(
                file,
                &format!("blk.{i}.attn_q_a_norm.weight"),
                &[rq],
                Some(GgmlType::F32),
            )?;
            check_matrix(&format!("blk.{i}.attn_q_b.weight"), &[rq, hq * dqk])?;
            check_matrix(&format!("blk.{i}.attn_kv_a_mqa.weight"), &[h, rkv + drope])?;
            verify_tensor_spec(
                file,
                &format!("blk.{i}.attn_kv_a_norm.weight"),
                &[rkv],
                Some(GgmlType::F32),
            )?;
            check_matrix(&format!("blk.{i}.attn_k_b.weight"), &[dnope, rkv, hq])?;
            check_matrix(&format!("blk.{i}.attn_v_b.weight"), &[rkv, dv, hq])?;
            verify_tensor_spec(
                file,
                &format!("blk.{i}.attn_sinks.weight"),
                &[hq],
                Some(GgmlType::F32),
            )?;
            check_matrix(&format!("blk.{i}.attn_gate.weight"), &[h, hq * dv])?;
            check_matrix(&format!("blk.{i}.attn_output.weight"), &[hq * dv, h])?;
            verify_tensor_spec(
                file,
                &format!("blk.{i}.post_attention_norm.weight"),
                &[h],
                Some(GgmlType::F32),
            )?;
            verify_tensor_spec(
                file,
                &format!("blk.{i}.ffn_norm.weight"),
                &[h],
                Some(GgmlType::F32),
            )?;
            check_matrix(&format!("blk.{i}.ffn_gate.weight"), &[h, f])?;
            check_matrix(&format!("blk.{i}.ffn_up.weight"), &[h, f])?;
            check_matrix(&format!("blk.{i}.ffn_down.weight"), &[f, h])?;
        }

        verify_tensor_spec(file, "dfly_fusion_enorm.weight", &[h], Some(GgmlType::F32))?;
        verify_tensor_spec(file, "dfly_fusion_hnorm.weight", &[h], Some(GgmlType::F32))?;
        check_matrix("dfly_fusion_eh.weight", &[2 * h, h])?;
        verify_tensor_spec(file, "dfly_fusion_gate.weight", &[h], Some(GgmlType::F32))?;
        verify_tensor_spec(file, "dfly_fusion_gate1.weight", &[h], Some(GgmlType::F32))?;
        verify_tensor_spec(file, "dfly_fusion_gate2.weight", &[h], Some(GgmlType::F32))?;
        verify_tensor_spec(file, "output_norm.weight", &[h], Some(GgmlType::F32))?;
        verify_tensor_spec(
            file,
            "dfly_correction_hnorm.weight",
            &[h],
            Some(GgmlType::F32),
        )?;
        verify_tensor_spec(
            file,
            "dfly_correction_enorm.weight",
            &[h],
            Some(GgmlType::F32),
        )?;
        check_matrix("dfly_correction_gate.weight", &[2 * h, h])?;
        check_matrix("dfly_correction_up.weight", &[2 * h, h])?;
        check_matrix("dfly_correction_down.weight", &[h, rlc])?;
        verify_tensor_spec(
            file,
            "dfly_correction_scale.weight",
            &[(block_size - 1) as u64],
            Some(GgmlType::F32),
        )?;
        check_matrix("dfly_correction_out.weight", &[rlc, v])?;
        verify_tensor_spec(
            file,
            "dfly_confidence.weight",
            &[h + rlc, 1],
            Some(GgmlType::F32),
        )?;
        verify_tensor_spec(file, "dfly_confidence.bias", &[1], Some(GgmlType::F32))?;

        Ok(Self {
            schema_version,
            mtp_fusion,
            logit_correction_rank,
            block_count,
            block_size,
            context_length,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            q_lora_rank,
            kv_lora_rank,
            key_length,
            value_length,
            key_length_mla,
            value_length_mla,
            nope_head_dim,
            rope_dimension_count,
            rope_freq_base,
            rms_norm_eps,
            source_mrope_sections,
            target_kv_layers,
            target_index_layers,
            target_index_top_k,
            mask_token_id,
            vocab_size,
            matrix_type: inferred_matrix_type.expect("at least 16 matrices verified"),
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Dfly21CpuReference (Exact FP64 Forward Reference + dfly_take_count)
// ---------------------------------------------------------------------------

fn dfly_take_count(anchor_pos: usize, top_k: usize, kpool: usize) -> usize {
    assert!(kpool > 0);
    assert!(top_k >= kpool);
    if anchor_pos <= top_k {
        anchor_pos
    } else {
        top_k - kpool + ((anchor_pos - 1) % kpool) + 1
    }
}

fn read_gguf_tensor_f64(file: &GgufFile, bytes: &[u8], name: &str) -> Vec<f64> {
    let info = file.tensor(name).expect("validated tensor exists");
    let start = info.data_offset as usize;
    let end = start + info.byte_len as usize;
    let slice = &bytes[start..end];
    match info.ggml_type {
        GgmlType::F32 => {
            let (chunks, rem) = slice.as_chunks::<4>();
            assert!(rem.is_empty(), "{name}: unaligned F32 tensor bytes");
            chunks
                .iter()
                .map(|c| f64::from(f32::from_le_bytes(*c)))
                .collect()
        }
        GgmlType::Bf16 => {
            let (chunks, rem) = slice.as_chunks::<2>();
            assert!(rem.is_empty(), "{name}: unaligned BF16 tensor bytes");
            chunks
                .iter()
                .map(|c| f64::from(bf16_to_f32(u16::from_le_bytes(*c))))
                .collect()
        }
        other => panic!("unsupported reference payload ggml_type {other} for {name}"),
    }
}

struct LayerPastKv {
    c_kv: Vec<f64>,
    k_pe: Vec<f64>,
    num_tokens: usize,
}

struct Dfly21LayerWeights {
    attn_norm: Vec<f64>,
    attn_q_a: Vec<f64>,
    attn_q_a_norm: Vec<f64>,
    attn_q_b: Vec<f64>,
    attn_kv_a_mqa: Vec<f64>,
    attn_kv_a_norm: Vec<f64>,
    attn_k_b: Vec<f64>,
    attn_v_b: Vec<f64>,
    attn_sinks: Vec<f64>,
    attn_gate: Vec<f64>,
    attn_output: Vec<f64>,
    post_attention_norm: Vec<f64>,
    ffn_norm: Vec<f64>,
    ffn_gate: Vec<f64>,
    ffn_up: Vec<f64>,
    ffn_down: Vec<f64>,
}

struct Dfly21CpuReference {
    contract: Dfly21HeaderContract,
    fusion_enorm: Vec<f64>,
    fusion_hnorm: Vec<f64>,
    fusion_eh: Vec<f64>,
    fusion_gate: Vec<f64>,
    fusion_gate1: Vec<f64>,
    fusion_gate2: Vec<f64>,
    output_norm: Vec<f64>,
    corr_hnorm: Vec<f64>,
    corr_enorm: Vec<f64>,
    corr_gate: Vec<f64>,
    corr_up: Vec<f64>,
    corr_down: Vec<f64>,
    corr_scale: Vec<f64>,
    corr_out: Vec<f64>,
    conf_weight: Vec<f64>,
    conf_bias: f64,
    layers: Vec<Dfly21LayerWeights>,
}

#[derive(Clone, Copy)]
enum ForwardDefect {
    None,
    Slot1ShiftFromAnchor,
    SwappedCorrConcat,
    UnscaledDeltaInLogits,
    UnscaledDeltaInConfidence,
    OmittedConfidenceBias,
    UntransposedAttnKbIndexing,
}

struct Dfly21ProposalOutput {
    draft_tokens: Vec<usize>,
    logits: Vec<Vec<f64>>,
    confidences: Vec<f64>,
    hf_rows: Vec<Vec<f64>>,
    deltas: Vec<Vec<f64>>,
}

impl Dfly21CpuReference {
    fn from_gguf_bytes(
        bytes: &[u8],
        target: &TargetModelSpec<'_>,
    ) -> Result<Self, Dfly21ContractError> {
        let file = GgufFile::from_bytes(bytes)?;
        let contract = Dfly21HeaderContract::from_gguf(&file, target)?;
        let mut layers = Vec::with_capacity(contract.block_count);
        for i in 0..contract.block_count {
            layers.push(Dfly21LayerWeights {
                attn_norm: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.attn_norm.weight")),
                attn_q_a: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.attn_q_a.weight")),
                attn_q_a_norm: read_gguf_tensor_f64(
                    &file,
                    bytes,
                    &format!("blk.{i}.attn_q_a_norm.weight"),
                ),
                attn_q_b: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.attn_q_b.weight")),
                attn_kv_a_mqa: read_gguf_tensor_f64(
                    &file,
                    bytes,
                    &format!("blk.{i}.attn_kv_a_mqa.weight"),
                ),
                attn_kv_a_norm: read_gguf_tensor_f64(
                    &file,
                    bytes,
                    &format!("blk.{i}.attn_kv_a_norm.weight"),
                ),
                attn_k_b: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.attn_k_b.weight")),
                attn_v_b: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.attn_v_b.weight")),
                attn_sinks: read_gguf_tensor_f64(
                    &file,
                    bytes,
                    &format!("blk.{i}.attn_sinks.weight"),
                ),
                attn_gate: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.attn_gate.weight")),
                attn_output: read_gguf_tensor_f64(
                    &file,
                    bytes,
                    &format!("blk.{i}.attn_output.weight"),
                ),
                post_attention_norm: read_gguf_tensor_f64(
                    &file,
                    bytes,
                    &format!("blk.{i}.post_attention_norm.weight"),
                ),
                ffn_norm: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.ffn_norm.weight")),
                ffn_gate: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.ffn_gate.weight")),
                ffn_up: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.ffn_up.weight")),
                ffn_down: read_gguf_tensor_f64(&file, bytes, &format!("blk.{i}.ffn_down.weight")),
            });
        }
        let conf_bias_vec = read_gguf_tensor_f64(&file, bytes, "dfly_confidence.bias");
        Ok(Self {
            contract,
            fusion_enorm: read_gguf_tensor_f64(&file, bytes, "dfly_fusion_enorm.weight"),
            fusion_hnorm: read_gguf_tensor_f64(&file, bytes, "dfly_fusion_hnorm.weight"),
            fusion_eh: read_gguf_tensor_f64(&file, bytes, "dfly_fusion_eh.weight"),
            fusion_gate: read_gguf_tensor_f64(&file, bytes, "dfly_fusion_gate.weight"),
            fusion_gate1: read_gguf_tensor_f64(&file, bytes, "dfly_fusion_gate1.weight"),
            fusion_gate2: read_gguf_tensor_f64(&file, bytes, "dfly_fusion_gate2.weight"),
            output_norm: read_gguf_tensor_f64(&file, bytes, "output_norm.weight"),
            corr_hnorm: read_gguf_tensor_f64(&file, bytes, "dfly_correction_hnorm.weight"),
            corr_enorm: read_gguf_tensor_f64(&file, bytes, "dfly_correction_enorm.weight"),
            corr_gate: read_gguf_tensor_f64(&file, bytes, "dfly_correction_gate.weight"),
            corr_up: read_gguf_tensor_f64(&file, bytes, "dfly_correction_up.weight"),
            corr_down: read_gguf_tensor_f64(&file, bytes, "dfly_correction_down.weight"),
            corr_scale: read_gguf_tensor_f64(&file, bytes, "dfly_correction_scale.weight"),
            corr_out: read_gguf_tensor_f64(&file, bytes, "dfly_correction_out.weight"),
            conf_weight: read_gguf_tensor_f64(&file, bytes, "dfly_confidence.weight"),
            conf_bias: conf_bias_vec[0],
            layers,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn propose(
        &self,
        anchor_token: usize,
        anchor_pos_3d: [usize; 3],
        target_tap_h_prev: &[f64],
        past_target_kv: &[LayerPastKv],
        target_token_embd: &[f64],
        target_lm_head: &[f64],
        n_draft: usize,
    ) -> Result<Dfly21ProposalOutput, Dfly21ContractError> {
        self.propose_internal(
            anchor_token,
            anchor_pos_3d,
            target_tap_h_prev,
            past_target_kv,
            target_token_embd,
            target_lm_head,
            n_draft,
            ForwardDefect::None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn propose_internal(
        &self,
        anchor_token: usize,
        anchor_pos_3d: [usize; 3],
        target_tap_h_prev: &[f64],
        past_target_kv: &[LayerPastKv],
        target_token_embd: &[f64],
        target_lm_head: &[f64],
        n_draft: usize,
        defect: ForwardDefect,
    ) -> Result<Dfly21ProposalOutput, Dfly21ContractError> {
        let c = &self.contract;
        let max_draft = c.block_size - 1;
        if n_draft == 0 || n_draft > max_draft {
            return Err(Dfly21ContractError::InvalidDraftCount { n_draft, max_draft });
        }
        assert_eq!(target_tap_h_prev.len(), c.embedding_length);
        assert_eq!(past_target_kv.len(), c.block_count);

        let h = c.embedding_length;
        let v = c.vocab_size;
        let rq = c.q_lora_rank;
        let rkv = c.kv_lora_rank;
        let hq = c.head_count;
        let dnope = c.nope_head_dim;
        let drope = c.rope_dimension_count;
        let dqk = c.key_length_mla;
        let dv = c.value_length_mla;
        let f = c.feed_forward_length;
        let rlc = c.logit_correction_rank;
        let eps = c.rms_norm_eps;
        let mrope_selector = build_interleaved_mrope_selector(
            [
                c.source_mrope_sections[0] as u32,
                c.source_mrope_sections[1] as u32,
                c.source_mrope_sections[2] as u32,
            ],
            drope,
        )
        .expect("contract already validated mrope selector");

        // Step 1: sample_from_anchor -> W = n_draft, first = 0 (defect tests v1 W = n_draft + 1, first = 1).
        let (width, first_slot) = match defect {
            ForwardDefect::Slot1ShiftFromAnchor => (n_draft + 1, 1usize),
            _ => (n_draft, 0usize),
        };
        let mut tokens = Vec::with_capacity(width);
        tokens.push(anchor_token);
        tokens.resize(width, c.mask_token_id);

        // Step 3: mtp_fusion = "fuse012".
        let emb_row = |tok: usize| &target_token_embd[tok * h..(tok + 1) * h];
        let u_e = rms_norm_vec_f64(emb_row(anchor_token), &self.fusion_enorm, eps);
        let u_h = rms_norm_vec_f64(target_tap_h_prev, &self.fusion_hnorm, eps);
        let mut z_eh = Vec::with_capacity(2 * h);
        z_eh.extend_from_slice(&u_e);
        z_eh.extend_from_slice(&u_h);
        let fused = matvec_f64(&self.fusion_eh, &z_eh, h, 2 * h);

        let mut hidden: Vec<Vec<f64>> = (0..width)
            .map(|j| {
                let mut row = emb_row(tokens[j]).to_vec();
                let gate_opt = match j {
                    0 => Some(&self.fusion_gate),
                    1 => Some(&self.fusion_gate1),
                    2 => Some(&self.fusion_gate2),
                    _ => None,
                };
                if let Some(gate) = gate_opt {
                    for d in 0..h {
                        row[d] += gate[d] * fused[d];
                    }
                }
                row
            })
            .collect();

        // Step 4: 5-layer causal MLA + attention sinks + gated output + SwiGLU.
        let attn_scale = 1.0 / (dqk as f64).sqrt();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let past = &past_target_kv[layer_idx];
            let n_sel = dfly_take_count(past.num_tokens, c.target_index_top_k, 4);

            let mut u_rows = Vec::with_capacity(width);
            let mut q_abs_rows = vec![vec![0.0f64; hq * rkv]; width];
            let mut q_pe_rows = vec![vec![0.0f64; hq * drope]; width];
            let mut draft_ckv = Vec::with_capacity(width);
            let mut draft_kpe = Vec::with_capacity(width);

            for (j, h_row) in hidden.iter().enumerate() {
                let u = rms_norm_vec_f64(h_row, &layer.attn_norm, eps);
                let q_lat = rms_norm_vec_f64(
                    &matvec_f64(&layer.attn_q_a, &u, rq, h),
                    &layer.attn_q_a_norm,
                    eps,
                );
                let q_raw = matvec_f64(&layer.attn_q_b, &q_lat, hq * dqk, rq);
                let pos_j = [
                    anchor_pos_3d[0] + j,
                    anchor_pos_3d[1] + j,
                    anchor_pos_3d[2] + j,
                ];
                for head in 0..hq {
                    let q_slice = &q_raw[head * dqk..(head + 1) * dqk];
                    let q_nope = &q_slice[0..dnope];
                    let mut q_pe = q_slice[dnope..dqk].to_vec();
                    apply_imrope_norm_adjacent_f64(
                        &mut q_pe,
                        pos_j,
                        &mrope_selector,
                        c.rope_freq_base,
                    );
                    q_pe_rows[j][head * drope..(head + 1) * drope].copy_from_slice(&q_pe);

                    let q_abs_dst = &mut q_abs_rows[j][head * rkv..(head + 1) * rkv];
                    for (ci, dst) in q_abs_dst.iter_mut().enumerate() {
                        let mut acc = 0.0f64;
                        for (di, &qn) in q_nope.iter().enumerate() {
                            let idx = match defect {
                                ForwardDefect::UntransposedAttnKbIndexing => {
                                    (head * dnope + di) * rkv + ci
                                }
                                _ => (head * rkv + ci) * dnope + di,
                            };
                            acc += layer.attn_k_b[idx] * qn;
                        }
                        *dst = acc;
                    }
                }

                let kv_a = matvec_f64(&layer.attn_kv_a_mqa, &u, rkv + drope, h);
                let c_kv = rms_norm_vec_f64(&kv_a[0..rkv], &layer.attn_kv_a_norm, eps);
                let mut k_pe = kv_a[rkv..rkv + drope].to_vec();
                apply_imrope_norm_adjacent_f64(&mut k_pe, pos_j, &mrope_selector, c.rope_freq_base);
                draft_ckv.push(c_kv);
                draft_kpe.push(k_pe);
                u_rows.push(u);
            }

            for j in 0..width {
                let total_keys = n_sel + j + 1;
                let mut v_concat = vec![0.0f64; hq * dv];
                for head in 0..hq {
                    let q_abs = &q_abs_rows[j][head * rkv..(head + 1) * rkv];
                    let q_pe = &q_pe_rows[j][head * drope..(head + 1) * drope];
                    let sink_logit = layer.attn_sinks[head];
                    let mut scores = Vec::with_capacity(total_keys);
                    let mut mu = sink_logit;

                    for m in 0..n_sel {
                        let c_m = &past.c_kv[m * rkv..(m + 1) * rkv];
                        let k_m = &past.k_pe[m * drope..(m + 1) * drope];
                        let s = attn_scale * (dot_f64(q_abs, c_m) + dot_f64(q_pe, k_m));
                        if s > mu {
                            mu = s;
                        }
                        scores.push(s);
                    }
                    for s_slot in 0..=j {
                        let s = attn_scale
                            * (dot_f64(q_abs, &draft_ckv[s_slot])
                                + dot_f64(q_pe, &draft_kpe[s_slot]));
                        if s > mu {
                            mu = s;
                        }
                        scores.push(s);
                    }

                    let mut denom = (sink_logit - mu).exp();
                    let mut weights = Vec::with_capacity(total_keys);
                    for s in scores {
                        let e = (s - mu).exp();
                        denom += e;
                        weights.push(e);
                    }
                    let inv_denom = 1.0 / denom;

                    let mut c_bar = vec![0.0f64; rkv];
                    for (m, &ew) in weights[..n_sel].iter().enumerate() {
                        let w = ew * inv_denom;
                        let c_m = &past.c_kv[m * rkv..(m + 1) * rkv];
                        for d in 0..rkv {
                            c_bar[d] += w * c_m[d];
                        }
                    }
                    for (s_slot, &ew) in weights[n_sel..].iter().enumerate() {
                        let w = ew * inv_denom;
                        for d in 0..rkv {
                            c_bar[d] += w * draft_ckv[s_slot][d];
                        }
                    }

                    let v_out = &mut v_concat[head * dv..(head + 1) * dv];
                    for (dv_i, out_slot) in v_out.iter_mut().enumerate() {
                        let row =
                            &layer.attn_v_b[(head * dv + dv_i) * rkv..(head * dv + dv_i + 1) * rkv];
                        *out_slot = dot_f64(row, &c_bar);
                    }
                }

                let gate = matvec_f64(&layer.attn_gate, &u_rows[j], hq * dv, h);
                for (vc, &g) in v_concat.iter_mut().zip(gate.iter()) {
                    *vc *= sigmoid_f64(g);
                }
                let o = matvec_f64(&layer.attn_output, &v_concat, h, hq * dv);
                let o_norm = rms_norm_vec_f64(&o, &layer.post_attention_norm, eps);
                let mut h_mid = vec![0.0f64; h];
                for d in 0..h {
                    h_mid[d] = hidden[j][d] + o_norm[d];
                }

                let u_ffn = rms_norm_vec_f64(&h_mid, &layer.ffn_norm, eps);
                let g_proj = matvec_f64(&layer.ffn_gate, &u_ffn, f, h);
                let u_proj = matvec_f64(&layer.ffn_up, &u_ffn, f, h);
                let mut act = vec![0.0f64; f];
                for d in 0..f {
                    act[d] = silu_f64(g_proj[d]) * u_proj[d];
                }
                let ffn_out = matvec_f64(&layer.ffn_down, &act, h, f);
                for d in 0..h {
                    hidden[j][d] = h_mid[d] + ffn_out[d];
                }
            }
        }

        // Final norm -> Hf.
        let hf_rows: Vec<Vec<f64>> = hidden
            .iter()
            .map(|row| rms_norm_vec_f64(row, &self.output_norm, eps))
            .collect();

        // Step 5: autoregressive rank-R_lc logit_correction + biased confidence_head.
        let mut prev = emb_row(anchor_token).to_vec();
        let mut draft_tokens = Vec::with_capacity(n_draft);
        let mut logits_out = Vec::with_capacity(n_draft);
        let mut confidences = Vec::with_capacity(n_draft);
        let mut deltas = Vec::with_capacity(n_draft);

        for (step, j) in (first_slot..width).enumerate() {
            let h_j = &hf_rows[j];
            let nh = rms_norm_vec_f64(h_j, &self.corr_hnorm, eps);
            let ne = rms_norm_vec_f64(&prev, &self.corr_enorm, eps);
            let mut pair = Vec::with_capacity(2 * h);
            match defect {
                ForwardDefect::SwappedCorrConcat => {
                    pair.extend_from_slice(&ne);
                    pair.extend_from_slice(&nh);
                }
                _ => {
                    pair.extend_from_slice(&nh);
                    pair.extend_from_slice(&ne);
                }
            }
            let cg = matvec_f64(&self.corr_gate, &pair, h, 2 * h);
            let cu = matvec_f64(&self.corr_up, &pair, h, 2 * h);
            let mut act = vec![0.0f64; h];
            for d in 0..h {
                act[d] = silu_f64(cg[d]) * cu[d];
            }
            let delta_raw = matvec_f64(&self.corr_down, &act, rlc, h);
            let scale = self.corr_scale[step];
            let delta_for_logits: Vec<f64> = match defect {
                ForwardDefect::UnscaledDeltaInLogits => delta_raw.clone(),
                _ => delta_raw.iter().map(|&x| x * scale).collect(),
            };
            let delta_for_conf: Vec<f64> = match defect {
                ForwardDefect::UnscaledDeltaInConfidence => delta_raw.clone(),
                _ => delta_for_logits.clone(),
            };

            let base_l = matvec_f64(target_lm_head, h_j, v, h);
            let delta_l = matvec_f64(&self.corr_out, &delta_for_logits, v, rlc);
            let mut l_j = vec![0.0f64; v];
            for t in 0..v {
                l_j[t] = base_l[t] + delta_l[t];
            }

            let mut conf_in = Vec::with_capacity(h + rlc);
            conf_in.extend_from_slice(h_j);
            conf_in.extend_from_slice(&delta_for_conf);
            let conf_raw = dot_f64(&self.conf_weight, &conf_in)
                + match defect {
                    ForwardDefect::OmittedConfidenceBias => 0.0,
                    _ => self.conf_bias,
                };
            let conf = sigmoid_f64(conf_raw);

            let mut best_tok = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for (tok, &val) in l_j.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_tok = tok;
                }
            }

            draft_tokens.push(best_tok);
            logits_out.push(l_j);
            confidences.push(conf);
            deltas.push(delta_for_logits);
            if j + 1 < width {
                prev = emb_row(best_tok).to_vec();
            }
        }

        Ok(Dfly21ProposalOutput {
            draft_tokens,
            logits: logits_out,
            confidences,
            hf_rows,
            deltas,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. GgufNormCenteringRule Validator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufNormCenteringRule {
    UnitScalePositive,
    SmallPositivePreNorm,
    WidePositiveScale,
    SignedHighMagnitude,
}

#[derive(Debug, Clone, PartialEq)]
struct NormStats {
    signed_mean: f64,
    abs_mean: f64,
    positive_fraction: f64,
}

fn compute_norm_stats(weights: &[f64]) -> NormStats {
    assert!(!weights.is_empty());
    let n = weights.len() as f64;
    let sum: f64 = weights.iter().copied().sum();
    let abs_sum: f64 = weights.iter().map(|&v| v.abs()).sum();
    let pos_count = weights.iter().filter(|&&v| v > 0.0).count() as f64;
    NormStats {
        signed_mean: sum / n,
        abs_mean: abs_sum / n,
        positive_fraction: pos_count / n,
    }
}

impl GgufNormCenteringRule {
    fn validate(self, tensor_name: &str, weights: &[f64]) -> Result<NormStats, String> {
        if weights.is_empty() || weights.iter().any(|v| !v.is_finite()) {
            return Err(format!("{tensor_name}: empty or non-finite norm weights"));
        }
        let stats = compute_norm_stats(weights);
        let ok = match self {
            Self::UnitScalePositive => {
                (0.35..=8.0).contains(&stats.signed_mean) && stats.positive_fraction >= 0.90
            }
            Self::SmallPositivePreNorm => {
                (0.010..=4.0).contains(&stats.signed_mean) && stats.positive_fraction >= 0.90
            }
            Self::WidePositiveScale => {
                (0.25..=25.0).contains(&stats.signed_mean) && stats.positive_fraction >= 0.90
            }
            Self::SignedHighMagnitude => (0.50..=10.0).contains(&stats.abs_mean),
        };
        if ok {
            Ok(stats)
        } else {
            Err(format!(
                "{tensor_name}: failed {self:?} gate (signed_mean={:.5}, abs_mean={:.5}, pos_frac={:.4})",
                stats.signed_mean, stats.abs_mean, stats.positive_fraction
            ))
        }
    }
}

fn validate_vit_norm_aggregate(
    early_tensors: &[(&str, &[f64])],
    late_tensors: &[(&str, &[f64])],
) -> Result<f64, String> {
    let mut means = Vec::with_capacity(early_tensors.len() + late_tensors.len());
    for &(name, w) in early_tensors {
        let s = compute_norm_stats(w);
        if s.signed_mean <= 0.010 {
            return Err(format!(
                "{name}: early ViT norm signed_mean {:.5} <= 0.010",
                s.signed_mean
            ));
        }
        means.push(s.signed_mean);
    }
    for &(name, w) in late_tensors {
        let s = GgufNormCenteringRule::UnitScalePositive.validate(name, w)?;
        means.push(s.signed_mean);
    }
    let avg = means.iter().sum::<f64>() / (means.len() as f64);
    if avg < 0.35 {
        return Err(format!("ViT multi-layer norm average {avg:.5} < 0.35"));
    }
    Ok(avg)
}

// ---------------------------------------------------------------------------
// 5. FP64 RoPE & Q/K Permutation Reference Helpers
// ---------------------------------------------------------------------------

fn rotate_pair_f64(x0: f64, x1: f64, angle: f64) -> (f64, f64) {
    let c = angle.cos();
    let s = angle.sin();
    (x0 * c - x1 * s, x1 * c + x0 * s)
}

fn apply_imrope_norm_adjacent_f64(x: &mut [f64], pos_3d: [usize; 3], selector: &[u8], theta: f64) {
    let rotary_dim = x.len();
    assert_eq!(selector.len() * 2, rotary_dim);
    for (p, &axis) in selector.iter().enumerate() {
        let coord = pos_3d[axis as usize] as f64;
        let freq = theta.powf(-2.0 * (p as f64) / (rotary_dim as f64));
        let (y0, y1) = rotate_pair_f64(x[2 * p], x[2 * p + 1], coord * freq);
        x[2 * p] = y0;
        x[2 * p + 1] = y1;
    }
}

fn apply_1d_rope_norm_adjacent_f64(x: &mut [f64], pos: usize, theta: f64) {
    let dim = x.len();
    assert!(dim.is_multiple_of(2));
    let pairs = dim / 2;
    for p in 0..pairs {
        let freq = theta.powf(-2.0 * (p as f64) / (dim as f64));
        let (y0, y1) = rotate_pair_f64(x[2 * p], x[2 * p + 1], (pos as f64) * freq);
        x[2 * p] = y0;
        x[2 * p + 1] = y1;
    }
}

fn apply_1d_rope_neox_f64(x: &mut [f64], pos: usize, theta: f64) {
    let dim = x.len();
    assert!(dim.is_multiple_of(2));
    let half = dim / 2;
    for p in 0..half {
        let freq = theta.powf(-2.0 * (p as f64) / (dim as f64));
        let (y0, y1) = rotate_pair_f64(x[p], x[p + half], (pos as f64) * freq);
        x[p] = y0;
        x[p + half] = y1;
    }
}

fn llama_cpp_rope_to_neox_then_imrope_f64(
    x: &[f64],
    pos_3d: [usize; 3],
    selector: &[u8],
    theta: f64,
) -> Vec<f64> {
    let rotary_dim = x.len();
    let half = rotary_dim / 2;
    let mut u = vec![0.0f64; rotary_dim];
    for p in 0..half {
        u[p] = x[2 * p];
        u[p + half] = x[2 * p + 1];
    }
    for (p, &axis) in selector.iter().enumerate() {
        let coord = pos_3d[axis as usize] as f64;
        let freq = theta.powf(-2.0 * (p as f64) / (rotary_dim as f64));
        let (y0, y1) = rotate_pair_f64(u[p], u[p + half], coord * freq);
        u[p] = y0;
        u[p + half] = y1;
    }
    u
}

fn permute_1d_norm_to_neox(u_gguf: &[f64]) -> Vec<f64> {
    let dim = u_gguf.len();
    assert!(dim.is_multiple_of(2));
    let half = dim / 2;
    let mut u_hf = vec![0.0f64; dim];
    for p in 0..half {
        u_hf[p] = u_gguf[2 * p];
        u_hf[p + half] = u_gguf[2 * p + 1];
    }
    u_hf
}

fn permute_1d_neox_to_norm(u_hf: &[f64]) -> Vec<f64> {
    let dim = u_hf.len();
    assert!(dim.is_multiple_of(2));
    let half = dim / 2;
    let mut u_gguf = vec![0.0f64; dim];
    for p in 0..half {
        u_gguf[2 * p] = u_hf[p];
        u_gguf[2 * p + 1] = u_hf[p + half];
    }
    u_gguf
}

fn permute_pixtral_gguf_to_hf_neox(u_gguf: &[f64]) -> Vec<f64> {
    let dim = u_gguf.len();
    assert!(dim.is_multiple_of(4));
    let half = dim / 2;
    let quarter = half / 2;
    let mut u_hf = vec![0.0f64; dim];
    for p in 0..quarter {
        u_hf[p] = u_gguf[2 * p];
        u_hf[p + half] = u_gguf[2 * p + 1];
        u_hf[quarter + p] = u_gguf[half + 2 * p];
        u_hf[quarter + half + p] = u_gguf[half + 2 * p + 1];
    }
    u_hf
}

fn permute_pixtral_hf_neox_to_gguf(u_hf: &[f64]) -> Vec<f64> {
    let dim = u_hf.len();
    assert!(dim.is_multiple_of(4));
    let half = dim / 2;
    let quarter = half / 2;
    let mut u_gguf = vec![0.0f64; dim];
    for p in 0..quarter {
        u_gguf[2 * p] = u_hf[p];
        u_gguf[2 * p + 1] = u_hf[p + half];
        u_gguf[half + 2 * p] = u_hf[quarter + p];
        u_gguf[half + 2 * p + 1] = u_hf[quarter + half + p];
    }
    u_gguf
}

fn permute_matrix_rows(
    w_in: &[f64],
    out_dim: usize,
    in_dim: usize,
    perm: fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    assert_eq!(w_in.len(), out_dim * in_dim);
    let mut w_out = vec![0.0f64; out_dim * in_dim];
    let mut col_in = vec![0.0f64; out_dim];
    for c in 0..in_dim {
        for r in 0..out_dim {
            col_in[r] = w_in[r * in_dim + c];
        }
        let col_out = perm(&col_in);
        for r in 0..out_dim {
            w_out[r * in_dim + c] = col_out[r];
        }
    }
    w_out
}

fn pixtral_2d_rope_gguf_norm_f64(u: &mut [f64], row: usize, col: usize, theta: f64) {
    let dim = u.len();
    let half = dim / 2;
    let quarter = half / 2;
    for p in 0..quarter {
        let freq_h = theta.powf(-4.0 * (p as f64) / (dim as f64));
        let (h0, h1) = rotate_pair_f64(u[2 * p], u[2 * p + 1], (row as f64) * freq_h);
        u[2 * p] = h0;
        u[2 * p + 1] = h1;

        let freq_w = theta.powf(-(4.0 * (p as f64) + 2.0) / (dim as f64));
        let (w0, w1) = rotate_pair_f64(u[half + 2 * p], u[half + 2 * p + 1], (col as f64) * freq_w);
        u[half + 2 * p] = w0;
        u[half + 2 * p + 1] = w1;
    }
}

fn pixtral_2d_rope_hf_neox_f64(u: &mut [f64], row: usize, col: usize, theta: f64) {
    let dim = u.len();
    let half = dim / 2;
    let quarter = half / 2;
    for p in 0..quarter {
        let freq_h = theta.powf(-4.0 * (p as f64) / (dim as f64));
        let (h0, h1) = rotate_pair_f64(u[p], u[p + half], (row as f64) * freq_h);
        u[p] = h0;
        u[p + half] = h1;

        let freq_w = theta.powf(-(4.0 * (p as f64) + 2.0) / (dim as f64));
        let (w0, w1) =
            rotate_pair_f64(u[quarter + p], u[quarter + half + p], (col as f64) * freq_w);
        u[quarter + p] = w0;
        u[quarter + half + p] = w1;
    }
}

fn muse_vit_2d_rope_gguf_norm_f64(u: &mut [f64], pos_w: usize, pos_h: usize, theta: f64) {
    let dim = u.len();
    let half = dim / 2;
    let per_axis = half / 2;
    for k in 0..per_axis {
        let freq = theta.powf(-2.0 * (k as f64) / (half as f64));
        let (w0, w1) = rotate_pair_f64(u[2 * k], u[2 * k + 1], (pos_w as f64) * freq);
        u[2 * k] = w0;
        u[2 * k + 1] = w1;

        let (h0, h1) = rotate_pair_f64(u[half + 2 * k], u[half + 2 * k + 1], (pos_h as f64) * freq);
        u[half + 2 * k] = h0;
        u[half + 2 * k + 1] = h1;
    }
}

fn muse_vit_2d_rope_hf_neox_f64(u: &mut [f64], pos_w: usize, pos_h: usize, theta: f64) {
    let dim = u.len();
    let half = dim / 2;
    let per_axis = half / 2;
    for k in 0..per_axis {
        let freq = theta.powf(-2.0 * (k as f64) / (half as f64));
        let (w0, w1) = rotate_pair_f64(u[k], u[k + half], (pos_w as f64) * freq);
        u[k] = w0;
        u[k + half] = w1;

        let (h0, h1) = rotate_pair_f64(
            u[per_axis + k],
            u[per_axis + half + k],
            (pos_h as f64) * freq,
        );
        u[per_axis + k] = h0;
        u[per_axis + half + k] = h1;
    }
}

// ---------------------------------------------------------------------------
// Synthetic Production & Miniature DFly2.1 Builders
// ---------------------------------------------------------------------------

fn production_target_spec() -> (Vec<bool>, Vec<usize>) {
    // 48-layer Hy4.1-Flash target layout: DSA at [25, 29, 33, 37, 41], SWA elsewhere.
    let mut swa_pattern = vec![true; 48];
    for &dsa in &[25usize, 29, 33, 37, 41] {
        swa_pattern[dsa] = false;
    }
    let head_counts = vec![32usize; 48];
    (swa_pattern, head_counts)
}

fn build_production_dfly2_1_builder(matrix_ty: GgmlType) -> SynthGgufBuilder {
    let mut b = SynthGgufBuilder::new();
    let file_type = match matrix_ty {
        GgmlType::Bf16 => 32u32,
        GgmlType::Q8_0 => 7u32,
        other => panic!("unexpected matrix_ty {other}"),
    };

    // Exact 52 KV metadata entries from Section 1.1:
    // 1..13 general.*
    b.set_kv(
        "general.architecture",
        GgufMetadataValue::String("hy_v4_next_dfly".into()),
    );
    b.set_kv("general.type", GgufMetadataValue::String("model".into()));
    b.set_kv("general.file_type", GgufMetadataValue::U32(file_type));
    b.set_kv(
        "general.name",
        GgufMetadataValue::String("Hy4.1 flash DFly2.1".into()),
    );
    b.set_kv("general.quantization_version", GgufMetadataValue::U32(2));
    b.set_kv(
        "general.size_label",
        GgufMetadataValue::String("852M".into()),
    );
    b.set_kv("general.license", GgufMetadataValue::String("other".into()));
    b.set_kv(
        "general.license.link",
        GgufMetadataValue::String("https://huggingface.co/tencent/Hy4.1-flash".into()),
    );
    b.set_kv(
        "general.license.name",
        GgufMetadataValue::String("tencent-hy-license".into()),
    );
    b.set_kv("general.sampling.temp", GgufMetadataValue::F32(0.9));
    b.set_kv("general.sampling.top_k", GgufMetadataValue::I32(-1));
    b.set_kv("general.sampling.top_p", GgufMetadataValue::F32(1.0));
    b.set_kv(
        "general.tags",
        GgufMetadataValue::Array(GgufMetadataArray::String(vec![
            "hy_v4".into(),
            "dfly2.1".into(),
            "speculative".into(),
            "mla".into(),
            "dsa".into(),
            "gguf".into(),
        ])),
    );

    // 14..39 hy_v4_next_dfly.*
    b.set_kv("hy_v4_next_dfly.schema_version", GgufMetadataValue::U32(2));
    b.set_kv(
        "hy_v4_next_dfly.mtp_fusion",
        GgufMetadataValue::String("fuse012".into()),
    );
    b.set_kv(
        "hy_v4_next_dfly.logit_correction_rank",
        GgufMetadataValue::U32(128),
    );
    b.set_kv(
        "hy_v4_next_dfly.has_confidence_head",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope_layout",
        GgufMetadataValue::String("norm_adjacent".into()),
    );
    b.set_kv("hy_v4_next_dfly.block_count", GgufMetadataValue::U32(5));
    b.set_kv("hy_v4_next_dfly.block_size", GgufMetadataValue::U32(8));
    b.set_kv(
        "hy_v4_next_dfly.context_length",
        GgufMetadataValue::U32(1_048_576),
    );
    b.set_kv(
        "hy_v4_next_dfly.embedding_length",
        GgufMetadataValue::U32(3072),
    );
    b.set_kv(
        "hy_v4_next_dfly.feed_forward_length",
        GgufMetadataValue::U32(9216),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.causal",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.head_count",
        GgufMetadataValue::U32(32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.head_count_kv",
        GgufMetadataValue::U32(1),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.q_lora_rank",
        GgufMetadataValue::U32(1024),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.kv_lora_rank",
        GgufMetadataValue::U32(512),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.key_length",
        GgufMetadataValue::U32(576),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.value_length",
        GgufMetadataValue::U32(512),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.key_length_mla",
        GgufMetadataValue::U32(256),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.value_length_mla",
        GgufMetadataValue::U32(256),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.layer_norm_rms_epsilon",
        GgufMetadataValue::F32(1e-5),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope.dimension_count",
        GgufMetadataValue::U32(64),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope.freq_base",
        GgufMetadataValue::F32(10_000_000.0),
    );
    b.set_kv(
        "hy_v4_next_dfly.source_mrope_sections",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![12, 10, 10])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_kv_layers",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![25, 29, 33, 37, 41])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_index_layers",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![25, 29, 33, 37, 41])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_index_top_k",
        GgufMetadataValue::U32(2048),
    );

    // 40..=52 tokenizer.* (13 keys)
    b.set_kv(
        "tokenizer.ggml.mask_token_id",
        GgufMetadataValue::U32(120_009),
    );
    b.set_kv(
        "tokenizer.ggml.tokens",
        GgufMetadataValue::Array(GgufMetadataArray::String(vec![String::new(); 120_832])),
    );
    b.set_kv(
        "tokenizer.ggml.bos_token_id",
        GgufMetadataValue::U32(120_000),
    );
    b.set_kv(
        "tokenizer.ggml.eos_token_id",
        GgufMetadataValue::U32(120_025),
    );
    b.set_kv(
        "tokenizer.ggml.padding_token_id",
        GgufMetadataValue::U32(120_002),
    );
    b.set_kv(
        "tokenizer.ggml.pre",
        GgufMetadataValue::String("hy_v4".into()),
    );
    b.set_kv(
        "tokenizer.ggml.model",
        GgufMetadataValue::String("gpt2".into()),
    );
    b.set_kv(
        "tokenizer.ggml.merges",
        GgufMetadataValue::Array(GgufMetadataArray::String(vec![String::new(); 119_744])),
    );
    b.set_kv(
        "tokenizer.ggml.token_type",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![1; 120_832])),
    );
    b.set_kv(
        "tokenizer.chat_template",
        GgufMetadataValue::String("{{ bos_token }}".into()),
    );
    b.set_kv(
        "tokenizer.ggml.add_bos_token",
        GgufMetadataValue::Bool(false),
    );
    b.set_kv(
        "tokenizer.ggml.add_eos_token",
        GgufMetadataValue::Bool(false),
    );
    b.set_kv(
        "tokenizer.ggml.clean_spaces",
        GgufMetadataValue::Bool(false),
    );

    // Exact 96 tensors (5 * 16 + 16):
    for i in 0..5 {
        b.add_tensor(
            format!("blk.{i}.attn_norm.weight"),
            vec![3072],
            GgmlType::F32,
        );
        b.add_tensor(
            format!("blk.{i}.attn_q_a.weight"),
            vec![3072, 1024],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.attn_q_a_norm.weight"),
            vec![1024],
            GgmlType::F32,
        );
        b.add_tensor(
            format!("blk.{i}.attn_q_b.weight"),
            vec![1024, 8192],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.attn_kv_a_mqa.weight"),
            vec![3072, 576],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.attn_kv_a_norm.weight"),
            vec![512],
            GgmlType::F32,
        );
        b.add_tensor(
            format!("blk.{i}.attn_k_b.weight"),
            vec![192, 512, 32],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.attn_v_b.weight"),
            vec![512, 256, 32],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.attn_sinks.weight"),
            vec![32],
            GgmlType::F32,
        );
        b.add_tensor(
            format!("blk.{i}.attn_gate.weight"),
            vec![3072, 8192],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.attn_output.weight"),
            vec![8192, 3072],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.post_attention_norm.weight"),
            vec![3072],
            GgmlType::F32,
        );
        b.add_tensor(
            format!("blk.{i}.ffn_norm.weight"),
            vec![3072],
            GgmlType::F32,
        );
        b.add_tensor(
            format!("blk.{i}.ffn_gate.weight"),
            vec![3072, 9216],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.ffn_up.weight"),
            vec![3072, 9216],
            matrix_ty,
        );
        b.add_tensor(
            format!("blk.{i}.ffn_down.weight"),
            vec![9216, 3072],
            matrix_ty,
        );
    }

    b.add_tensor("dfly_fusion_enorm.weight", vec![3072], GgmlType::F32);
    b.add_tensor("dfly_fusion_hnorm.weight", vec![3072], GgmlType::F32);
    b.add_tensor("dfly_fusion_eh.weight", vec![6144, 3072], matrix_ty);
    b.add_tensor("dfly_fusion_gate.weight", vec![3072], GgmlType::F32);
    b.add_tensor("dfly_fusion_gate1.weight", vec![3072], GgmlType::F32);
    b.add_tensor("dfly_fusion_gate2.weight", vec![3072], GgmlType::F32);
    b.add_tensor("output_norm.weight", vec![3072], GgmlType::F32);
    b.add_tensor("dfly_correction_hnorm.weight", vec![3072], GgmlType::F32);
    b.add_tensor("dfly_correction_enorm.weight", vec![3072], GgmlType::F32);
    b.add_tensor("dfly_correction_gate.weight", vec![6144, 3072], matrix_ty);
    b.add_tensor("dfly_correction_up.weight", vec![6144, 3072], matrix_ty);
    b.add_tensor("dfly_correction_down.weight", vec![3072, 128], matrix_ty);
    b.add_tensor("dfly_correction_scale.weight", vec![7], GgmlType::F32);
    b.add_tensor("dfly_correction_out.weight", vec![128, 120_832], matrix_ty);
    b.add_tensor("dfly_confidence.weight", vec![3200, 1], GgmlType::F32);
    b.add_tensor("dfly_confidence.bias", vec![1], GgmlType::F32);

    assert_eq!(b.kvs.len(), 52);
    assert_eq!(b.tensors.len(), 96);
    b
}

struct MiniatureFixture {
    gguf_bytes: Vec<u8>,
    target_swa: Vec<bool>,
    target_heads: Vec<usize>,
    target_token_embd: Vec<f64>,
    target_lm_head: Vec<f64>,
    target_tap_h_prev: Vec<f64>,
    past_kv: Vec<LayerPastKv>,
}

impl MiniatureFixture {
    fn target_spec(&self) -> TargetModelSpec<'_> {
        TargetModelSpec {
            num_layers: 2,
            swa_pattern: &self.target_swa,
            head_counts: &self.target_heads,
            hidden_size: 32,
            vocab_size: 48,
            mrope_sections: [2, 1, 1],
            index_top_k: 2048,
        }
    }
}

fn build_miniature_dfly2_1_fixture(seed: u64, zero_gate12: bool) -> MiniatureFixture {
    let mut rng = SplitMix64::new(seed);
    let h = 32usize;
    let rq = 16usize;
    let rkv = 16usize;
    let hq = 2usize;
    let dnope = 12usize;
    let drope = 8usize;
    let dqk = 20usize;
    let dv = 16usize;
    let f = 64usize;
    let rlc = 8usize;
    let v = 48usize;
    let block_count = 2usize;
    let block_size = 8usize;

    let mut b = SynthGgufBuilder::new();
    b.set_kv(
        "general.architecture",
        GgufMetadataValue::String("hy_v4_next_dfly".into()),
    );
    b.set_kv("general.type", GgufMetadataValue::String("model".into()));
    b.set_kv("hy_v4_next_dfly.schema_version", GgufMetadataValue::U32(2));
    b.set_kv(
        "hy_v4_next_dfly.mtp_fusion",
        GgufMetadataValue::String("fuse012".into()),
    );
    b.set_kv(
        "hy_v4_next_dfly.logit_correction_rank",
        GgufMetadataValue::U32(rlc as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.has_confidence_head",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope_layout",
        GgufMetadataValue::String("norm_adjacent".into()),
    );
    b.set_kv(
        "hy_v4_next_dfly.block_count",
        GgufMetadataValue::U32(block_count as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.block_size",
        GgufMetadataValue::U32(block_size as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.context_length",
        GgufMetadataValue::U32(4096),
    );
    b.set_kv(
        "hy_v4_next_dfly.embedding_length",
        GgufMetadataValue::U32(h as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.feed_forward_length",
        GgufMetadataValue::U32(f as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.causal",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.head_count",
        GgufMetadataValue::U32(hq as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.head_count_kv",
        GgufMetadataValue::U32(1),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.q_lora_rank",
        GgufMetadataValue::U32(rq as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.kv_lora_rank",
        GgufMetadataValue::U32(rkv as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.key_length",
        GgufMetadataValue::U32((rkv + drope) as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.value_length",
        GgufMetadataValue::U32(rkv as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.key_length_mla",
        GgufMetadataValue::U32(dqk as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.value_length_mla",
        GgufMetadataValue::U32(dv as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.layer_norm_rms_epsilon",
        GgufMetadataValue::F32(1e-5),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope.dimension_count",
        GgufMetadataValue::U32(drope as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope.freq_base",
        GgufMetadataValue::F32(10_000_000.0),
    );
    b.set_kv(
        "hy_v4_next_dfly.source_mrope_sections",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![2, 1, 1])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_kv_layers",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![0, 1])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_index_layers",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![0, 1])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_index_top_k",
        GgufMetadataValue::U32(2048),
    );
    b.set_kv("tokenizer.ggml.mask_token_id", GgufMetadataValue::U32(47));
    b.set_kv(
        "tokenizer.ggml.tokens",
        GgufMetadataValue::Array(GgufMetadataArray::String(vec![String::new(); v])),
    );

    let m_scale = 0.25f64;
    for i in 0..block_count {
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_norm.weight"),
            vec![h as u64],
            GgmlType::F32,
            rng.fill_f32_bytes(h, 1.0, 0.2),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_q_a.weight"),
            vec![h as u64, rq as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(h * rq, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_q_a_norm.weight"),
            vec![rq as u64],
            GgmlType::F32,
            rng.fill_f32_bytes(rq, 1.0, 0.2),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_q_b.weight"),
            vec![rq as u64, (hq * dqk) as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(rq * hq * dqk, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_kv_a_mqa.weight"),
            vec![h as u64, (rkv + drope) as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(h * (rkv + drope), m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_kv_a_norm.weight"),
            vec![rkv as u64],
            GgmlType::F32,
            rng.fill_f32_bytes(rkv, 1.0, 0.2),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_k_b.weight"),
            vec![dnope as u64, rkv as u64, hq as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(dnope * rkv * hq, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_v_b.weight"),
            vec![rkv as u64, dv as u64, hq as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(rkv * dv * hq, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_sinks.weight"),
            vec![hq as u64],
            GgmlType::F32,
            rng.fill_f32_bytes(hq, 0.2, 0.4),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_gate.weight"),
            vec![h as u64, (hq * dv) as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(h * hq * dv, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.attn_output.weight"),
            vec![(hq * dv) as u64, h as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(hq * dv * h, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.post_attention_norm.weight"),
            vec![h as u64],
            GgmlType::F32,
            rng.fill_f32_bytes(h, 1.1, 0.2),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.ffn_norm.weight"),
            vec![h as u64],
            GgmlType::F32,
            rng.fill_f32_bytes(h, 0.9, 0.15),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.ffn_gate.weight"),
            vec![h as u64, f as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(h * f, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.ffn_up.weight"),
            vec![h as u64, f as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(h * f, m_scale),
        );
        b.add_tensor_with_payload(
            format!("blk.{i}.ffn_down.weight"),
            vec![f as u64, h as u64],
            GgmlType::Bf16,
            rng.fill_f32_bf16_roundtrip(f * h, m_scale),
        );
    }

    b.add_tensor_with_payload(
        "dfly_fusion_enorm.weight",
        vec![h as u64],
        GgmlType::F32,
        rng.fill_f32_bytes(h, 0.9, 0.15),
    );
    b.add_tensor_with_payload(
        "dfly_fusion_hnorm.weight",
        vec![h as u64],
        GgmlType::F32,
        rng.fill_f32_bytes(h, 1.1, 0.15),
    );
    b.add_tensor_with_payload(
        "dfly_fusion_eh.weight",
        vec![(2 * h) as u64, h as u64],
        GgmlType::Bf16,
        rng.fill_f32_bf16_roundtrip(2 * h * h, 0.35),
    );
    b.add_tensor_with_payload(
        "dfly_fusion_gate.weight",
        vec![h as u64],
        GgmlType::F32,
        rng.fill_f32_bytes(h, 0.35, 0.2),
    );
    let g1_rand = rng.fill_f32_bytes(h, 0.45, 0.2);
    let g2_rand = rng.fill_f32_bytes(h, -0.45, 0.2);
    let gate1_bytes = if zero_gate12 {
        vec![0u8; h * 4]
    } else {
        g1_rand
    };
    let gate2_bytes = if zero_gate12 {
        vec![0u8; h * 4]
    } else {
        g2_rand
    };
    b.add_tensor_with_payload(
        "dfly_fusion_gate1.weight",
        vec![h as u64],
        GgmlType::F32,
        gate1_bytes,
    );
    b.add_tensor_with_payload(
        "dfly_fusion_gate2.weight",
        vec![h as u64],
        GgmlType::F32,
        gate2_bytes,
    );
    b.add_tensor_with_payload(
        "output_norm.weight",
        vec![h as u64],
        GgmlType::F32,
        rng.fill_f32_bytes(h, 1.15, 0.15),
    );
    b.add_tensor_with_payload(
        "dfly_correction_hnorm.weight",
        vec![h as u64],
        GgmlType::F32,
        rng.fill_f32_bytes(h, 0.75, 0.15),
    );
    b.add_tensor_with_payload(
        "dfly_correction_enorm.weight",
        vec![h as u64],
        GgmlType::F32,
        rng.fill_f32_bytes(h, 0.80, 0.15),
    );
    b.add_tensor_with_payload(
        "dfly_correction_gate.weight",
        vec![(2 * h) as u64, h as u64],
        GgmlType::Bf16,
        rng.fill_f32_bf16_roundtrip(2 * h * h, 0.45),
    );
    b.add_tensor_with_payload(
        "dfly_correction_up.weight",
        vec![(2 * h) as u64, h as u64],
        GgmlType::Bf16,
        rng.fill_f32_bf16_roundtrip(2 * h * h, 0.45),
    );
    b.add_tensor_with_payload(
        "dfly_correction_down.weight",
        vec![h as u64, rlc as u64],
        GgmlType::Bf16,
        rng.fill_f32_bf16_roundtrip(h * rlc, 0.45),
    );
    let scale_vals = [0.55f32, 1.45, 1.55, 1.65, 1.75, 1.85, 1.95];
    b.add_tensor_with_payload(
        "dfly_correction_scale.weight",
        vec![(block_size - 1) as u64],
        GgmlType::F32,
        f32_slice_bytes(&scale_vals),
    );
    b.add_tensor_with_payload(
        "dfly_correction_out.weight",
        vec![rlc as u64, v as u64],
        GgmlType::Bf16,
        rng.fill_f32_bf16_roundtrip(rlc * v, 0.45),
    );
    b.add_tensor_with_payload(
        "dfly_confidence.weight",
        vec![(h + rlc) as u64, 1],
        GgmlType::F32,
        rng.fill_f32_bytes(h + rlc, 0.05, 0.35),
    );
    b.add_tensor_with_payload(
        "dfly_confidence.bias",
        vec![1],
        GgmlType::F32,
        f32_slice_bytes(&[0.45f32]),
    );

    let gguf_bytes = b.build_with_payloads();

    let mut target_token_embd = Vec::with_capacity(v * h);
    for _ in 0..(v * h) {
        target_token_embd.push(rng.next_signed_f64(0.6));
    }
    let mut target_lm_head = Vec::with_capacity(v * h);
    for _ in 0..(v * h) {
        target_lm_head.push(rng.next_signed_f64(0.4));
    }
    let mut target_tap_h_prev = Vec::with_capacity(h);
    for _ in 0..h {
        target_tap_h_prev.push(rng.next_signed_f64(0.8));
    }

    let past_tokens = 6usize;
    let mut past_kv = Vec::with_capacity(block_count);
    for _ in 0..block_count {
        let mut c_kv = Vec::with_capacity(past_tokens * rkv);
        let mut k_pe = Vec::with_capacity(past_tokens * drope);
        for _ in 0..(past_tokens * rkv) {
            c_kv.push(rng.next_signed_f64(0.5));
        }
        for _ in 0..(past_tokens * drope) {
            k_pe.push(rng.next_signed_f64(0.5));
        }
        past_kv.push(LayerPastKv {
            c_kv,
            k_pe,
            num_tokens: past_tokens,
        });
    }

    MiniatureFixture {
        gguf_bytes,
        target_swa: vec![false, false],
        target_heads: vec![hq, hq],
        target_token_embd,
        target_lm_head,
        target_tap_h_prev,
        past_kv,
    }
}

// ---------------------------------------------------------------------------
// 8 Deterministic Contract & Negative-Control Tests
// ---------------------------------------------------------------------------

#[test]
fn dfly2_1_production_bf16_and_q8_0_gguf_schema_contract() {
    let (swa_pattern, head_counts) = production_target_spec();
    let target = TargetModelSpec {
        num_layers: 48,
        swa_pattern: &swa_pattern,
        head_counts: &head_counts,
        hidden_size: 3072,
        vocab_size: 120_832,
        mrope_sections: [12, 10, 10],
        index_top_k: 2048,
    };

    let tmp = TempDir::new("prod-schema");

    for (tag, matrix_ty, min_bytes, max_bytes) in [
        ("bf16", GgmlType::Bf16, 1_700_000_000u64, 1_720_000_000u64),
        ("q8_0", GgmlType::Q8_0, 905_000_000u64, 920_000_000u64),
    ] {
        let builder = build_production_dfly2_1_builder(matrix_ty);
        let (header_bytes, virtual_file_len) = builder.build_header_only();
        assert!(
            (min_bytes..=max_bytes).contains(&virtual_file_len),
            "{tag} virtual file len {virtual_file_len} out of expected production bounds"
        );

        let parsed = GgufFile::from_reader(Cursor::new(&header_bytes), virtual_file_len)
            .expect("parse production DFly2.1 header");
        assert_eq!(parsed.metadata.len(), 52);
        assert_eq!(parsed.tensor_count(), 96);
        assert!(parsed.is_speculator_draft());

        let contract = Dfly21HeaderContract::from_gguf(&parsed, &target)
            .expect("production DFly2.1 schema validates");
        assert_eq!(contract.schema_version, 2);
        assert_eq!(contract.mtp_fusion, "fuse012");
        assert_eq!(contract.logit_correction_rank, 128);
        assert_eq!(contract.block_count, 5);
        assert_eq!(contract.block_size, 8);
        assert_eq!(contract.matrix_type, matrix_ty);

        assert_eq!(
            parsed.tensor("blk.0.attn_k_b.weight").unwrap().dims,
            vec![192, 512, 32]
        );
        assert_eq!(
            parsed.tensor("blk.0.attn_v_b.weight").unwrap().dims,
            vec![512, 256, 32]
        );
        assert_eq!(
            parsed.tensor("dfly_correction_scale.weight").unwrap().dims,
            vec![7]
        );
        assert_eq!(
            parsed.tensor("dfly_correction_out.weight").unwrap().dims,
            vec![128, 120_832]
        );
        assert_eq!(
            parsed.tensor("dfly_confidence.weight").unwrap().dims,
            vec![3200, 1]
        );
        assert_eq!(parsed.tensor("dfly_confidence.bias").unwrap().dims, vec![1]);

        // Cross-check `blocks::gguf::inspect_dfly_gguf` via a zero-block sparse temp file.
        let path = tmp.path().join(format!("dfly-Hy4.1-flash-{tag}.gguf"));
        fs::write(&path, &header_bytes).expect("write sparse header");
        let file = OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open sparse file");
        file.set_len(virtual_file_len).expect("extend sparse len");
        drop(file);

        let inspected: DflyHeaderMetadata =
            inspect_dfly_gguf(&path).expect("inspect_dfly_gguf succeeds on production schema");
        assert_eq!(inspected.general_architecture, "hy_v4_next_dfly");
        assert_eq!(inspected.schema_version, 2);
        assert_eq!(inspected.embedding_length, 3072);
        assert_eq!(inspected.block_count, 5);
        assert_eq!(inspected.block_size, 8);
        assert_eq!(inspected.target_kv_layers, vec![25, 29, 33, 37, 41]);
        assert_eq!(inspected.target_index_layers, vec![25, 29, 33, 37, 41]);
        assert_eq!(inspected.mtp_fusion, "fuse012");
        assert_eq!(inspected.logit_correction_rank, 128);
        assert!(inspected.has_confidence_head);
        assert_eq!(inspected.weight_type, matrix_ty);
        assert_eq!(inspected.file_size_bytes, virtual_file_len);
        assert_eq!(inspected.tensor_count, 96);
    }
}

#[test]
fn dfly2_1_rejects_unknown_schema_version_and_mtp_fusion_negative_controls() {
    let (swa_pattern, head_counts) = production_target_spec();
    let target = TargetModelSpec {
        num_layers: 48,
        swa_pattern: &swa_pattern,
        head_counts: &head_counts,
        hidden_size: 3072,
        vocab_size: 120_832,
        mrope_sections: [12, 10, 10],
        index_top_k: 2048,
    };

    let base = build_production_dfly2_1_builder(GgmlType::Bf16);
    let check_reject = |mutate: fn(&mut SynthGgufBuilder), desc: &str| {
        let mut b = base.clone();
        mutate(&mut b);
        let (hdr, vlen) = b.build_header_only();
        let file = GgufFile::from_reader(Cursor::new(&hdr), vlen).expect("header stays wire-valid");
        let err = Dfly21HeaderContract::from_gguf(&file, &target)
            .expect_err(&format!("expected fail-closed rejection for {desc}"));
        assert!(!err.to_string().is_empty());
        err
    };

    // 1. Wrong architecture.
    assert!(matches!(
        check_reject(
            |b| b.set_kv("general.architecture", GgufMetadataValue::String("dflash".into())),
            "wrong arch",
        ),
        Dfly21ContractError::WrongArchitecture(ref a) if a == "dflash"
    ));

    // 2 & 3. schema_version = 3 and 0.
    assert!(matches!(
        check_reject(
            |b| b.set_kv("hy_v4_next_dfly.schema_version", GgufMetadataValue::U32(3)),
            "schema_version=3",
        ),
        Dfly21ContractError::UnsupportedSchemaVersion(3)
    ));
    assert!(matches!(
        check_reject(
            |b| b.set_kv("hy_v4_next_dfly.schema_version", GgufMetadataValue::U32(0)),
            "schema_version=0",
        ),
        Dfly21ContractError::UnsupportedSchemaVersion(0)
    ));

    // 4 & 5. Cross-wired (1, "fuse012") and (2, "slot0").
    assert!(matches!(
        check_reject(
            |b| b.set_kv("hy_v4_next_dfly.schema_version", GgufMetadataValue::U32(1)),
            "cross-wired (1, fuse012)",
        ),
        Dfly21ContractError::IncompatibleMtpFusion {
            schema_version: 1,
            ..
        }
    ));
    assert!(matches!(
        check_reject(
            |b| b.set_kv("hy_v4_next_dfly.mtp_fusion", GgufMetadataValue::String("slot0".into())),
            "cross-wired (2, slot0)",
        ),
        Dfly21ContractError::IncompatibleMtpFusion { schema_version: 2, ref mtp_fusion }
            if mtp_fusion == "slot0"
    ));

    // 6. Unknown mtp_fusion "fuse_all".
    assert!(matches!(
        check_reject(
            |b| b.set_kv("hy_v4_next_dfly.mtp_fusion", GgufMetadataValue::String("fuse_all".into())),
            "unknown fuse_all",
        ),
        Dfly21ContractError::IncompatibleMtpFusion { ref mtp_fusion, .. }
            if mtp_fusion == "fuse_all"
    ));

    // 7. Wrong rope_layout.
    assert!(matches!(
        check_reject(
            |b| b.set_kv("hy_v4_next_dfly.rope_layout", GgufMetadataValue::String("neox".into())),
            "wrong rope_layout",
        ),
        Dfly21ContractError::UnsupportedRopeLayout(ref l) if l == "neox"
    ));

    // 8. has_confidence_head = false.
    assert!(matches!(
        check_reject(
            |b| b.set_kv(
                "hy_v4_next_dfly.has_confidence_head",
                GgufMetadataValue::Bool(false)
            ),
            "has_confidence_head=false",
        ),
        Dfly21ContractError::InvalidBoolFlag {
            key: "hy_v4_next_dfly.has_confidence_head",
            ..
        }
    ));

    // 9. causal = false.
    assert!(matches!(
        check_reject(
            |b| b.set_kv(
                "hy_v4_next_dfly.attention.causal",
                GgufMetadataValue::Bool(false)
            ),
            "causal=false",
        ),
        Dfly21ContractError::InvalidBoolFlag {
            key: "hy_v4_next_dfly.attention.causal",
            ..
        }
    ));

    // 10. Bad MRoPE sections [16, 8, 4] (2 * 28 = 56 != 64).
    assert!(matches!(
        check_reject(
            |b| b.set_kv(
                "hy_v4_next_dfly.source_mrope_sections",
                GgufMetadataValue::Array(GgufMetadataArray::I32(vec![16, 8, 4])),
            ),
            "bad mrope sections",
        ),
        Dfly21ContractError::InvalidMetadataValue { ref key, .. }
            if key == "hy_v4_next_dfly.source_mrope_sections"
    ));

    // 11. SWA layer 40 in target_kv_layers (and target_index_layers).
    assert!(matches!(
        check_reject(
            |b| {
                let bad =
                    GgufMetadataValue::Array(GgufMetadataArray::I32(vec![25, 29, 33, 37, 40]));
                b.set_kv("hy_v4_next_dfly.target_kv_layers", bad.clone());
                b.set_kv("hy_v4_next_dfly.target_index_layers", bad);
            },
            "SWA layer 40 in target_kv_layers",
        ),
        Dfly21ContractError::TargetMismatch(_)
    ));

    // 12. Mismatched target_index_layers != target_kv_layers.
    assert!(matches!(
        check_reject(
            |b| b.set_kv(
                "hy_v4_next_dfly.target_index_layers",
                GgufMetadataValue::Array(GgufMetadataArray::I32(vec![25, 29, 33, 37, 37])),
            ),
            "mismatched target_index_layers",
        ),
        Dfly21ContractError::InvalidMetadataValue { ref key, .. }
            if key == "hy_v4_next_dfly.target_index_layers"
    ));

    // 13. OOB mask_token_id = 120832 (>= vocab_size).
    assert!(matches!(
        check_reject(
            |b| b.set_kv("tokenizer.ggml.mask_token_id", GgufMetadataValue::U32(120_832)),
            "OOB mask_token_id",
        ),
        Dfly21ContractError::InvalidMetadataValue { ref key, .. }
            if key == "tokenizer.ggml.mask_token_id"
    ));

    // 14a. Missing dfly_confidence.bias (both tensor-count drop and same-count replacement).
    assert!(matches!(
        check_reject(
            |b| b.remove_tensor("dfly_confidence.bias"),
            "missing dfly_confidence.bias",
        ),
        Dfly21ContractError::UnexpectedTensorCount {
            expected: 96,
            actual: 95
        }
    ));
    assert!(matches!(
        check_reject(
            |b| {
                b.remove_tensor("dfly_confidence.bias");
                b.add_tensor("dfly_confidence.unused", vec![1], GgmlType::F32);
            },
            "missing dfly_confidence.bias at 96 tensors",
        ),
        Dfly21ContractError::MissingTensor(ref name) if name == "dfly_confidence.bias"
    ));

    // Also verify missing required metadata key fails closed.
    let mut b_missing_kv = base.clone();
    b_missing_kv.remove_kv("hy_v4_next_dfly.has_confidence_head");
    let (hdr_missing_kv, vlen_missing_kv) = b_missing_kv.build_header_only();
    let parsed_missing_kv =
        GgufFile::from_reader(Cursor::new(&hdr_missing_kv), vlen_missing_kv).unwrap();
    assert!(matches!(
        Dfly21HeaderContract::from_gguf(&parsed_missing_kv, &target),
        Err(Dfly21ContractError::MissingMetadata(_))
    ));

    // 14b. Untransposed SafeTensors-shaped blk.0.attn_k_b.weight [512, 192, 32].
    assert!(matches!(
        check_reject(
            |b| b.replace_tensor_dims("blk.0.attn_k_b.weight", vec![512, 192, 32]),
            "untransposed blk.0.attn_k_b.weight",
        ),
        Dfly21ContractError::InvalidTensorShape { ref tensor, .. }
            if tensor == "blk.0.attn_k_b.weight"
    ));
}

#[test]
fn dfly2_1_fuse012_and_sample_from_anchor_forward_contract() {
    let fx_full = build_miniature_dfly2_1_fixture(0x2026_1230_0001, false);
    let fx_zero12 = build_miniature_dfly2_1_fixture(0x2026_1230_0001, true);
    let ref_full = Dfly21CpuReference::from_gguf_bytes(&fx_full.gguf_bytes, &fx_full.target_spec())
        .expect("valid miniature DFly2.1");
    let ref_zero12 =
        Dfly21CpuReference::from_gguf_bytes(&fx_zero12.gguf_bytes, &fx_zero12.target_spec())
            .expect("valid zeroed-gate12 miniature DFly2.1");

    // Bounds check on n_draft: 0 fails, 7 (block_size - 1) succeeds, 8 (>= block_size) fails.
    assert!(matches!(
        ref_full.propose(
            5,
            [6, 6, 6],
            &fx_full.target_tap_h_prev,
            &fx_full.past_kv,
            &fx_full.target_token_embd,
            &fx_full.target_lm_head,
            0,
        ),
        Err(Dfly21ContractError::InvalidDraftCount {
            n_draft: 0,
            max_draft: 7
        })
    ));
    assert!(matches!(
        ref_full.propose(
            5,
            [6, 6, 6],
            &fx_full.target_tap_h_prev,
            &fx_full.past_kv,
            &fx_full.target_token_embd,
            &fx_full.target_lm_head,
            8,
        ),
        Err(Dfly21ContractError::InvalidDraftCount {
            n_draft: 8,
            max_draft: 7
        })
    ));
    let out7 = ref_full
        .propose(
            5,
            [6, 6, 6],
            &fx_full.target_tap_h_prev,
            &fx_full.past_kv,
            &fx_full.target_token_embd,
            &fx_full.target_lm_head,
            7,
        )
        .expect("n_draft = 7 succeeds");
    assert_eq!(out7.draft_tokens.len(), 7);
    assert_eq!(out7.confidences.len(), 7);
    assert!(out7.confidences.iter().all(|&p| p > 0.0 && p < 1.0));

    // W = n_draft = 5 with sample_from_anchor (first = 0).
    let out_full = ref_full
        .propose(
            5,
            [6, 6, 6],
            &fx_full.target_tap_h_prev,
            &fx_full.past_kv,
            &fx_full.target_token_embd,
            &fx_full.target_lm_head,
            5,
        )
        .expect("n_draft = 5 full");
    let out_zero12 = ref_zero12
        .propose(
            5,
            [6, 6, 6],
            &fx_zero12.target_tap_h_prev,
            &fx_zero12.past_kv,
            &fx_zero12.target_token_embd,
            &fx_zero12.target_lm_head,
            5,
        )
        .expect("n_draft = 5 zeroed gate1/gate2");

    // Strict causal attention + fuse012: zeroing gate1 & gate2 leaves slot 0 bit-identical.
    assert_eq!(out_full.logits[0], out_zero12.logits[0]);
    assert_eq!(out_full.draft_tokens[0], out_zero12.draft_tokens[0]);
    assert_eq!(out_full.confidences[0], out_zero12.confidences[0]);
    // Slots >= 1 MUST change significantly (> 1e-3).
    for slot in 1..5 {
        let diff = max_abs_diff_f64(&out_full.logits[slot], &out_zero12.logits[slot]);
        assert!(
            diff > 1e-3,
            "zeroing gate1/gate2 should perturb slot {slot}, got max_abs_diff={diff}"
        );
    }

    // Negative control: v1-style first = 1 slot shift (W = n_draft + 1, reading slots 1..=5).
    let out_shifted = ref_full
        .propose_internal(
            5,
            [6, 6, 6],
            &fx_full.target_tap_h_prev,
            &fx_full.past_kv,
            &fx_full.target_token_embd,
            &fx_full.target_lm_head,
            5,
            ForwardDefect::Slot1ShiftFromAnchor,
        )
        .expect("shifted control runs");
    let shift_diff0 = max_abs_diff_f64(&out_full.logits[0], &out_shifted.logits[0]);
    assert!(
        shift_diff0 > 1e-2,
        "v1 first=1 shift must drop anchor prediction (diff={shift_diff0})"
    );
}

#[test]
fn dfly2_1_rank128_logit_correction_and_biased_confidence_contract() {
    let fx = build_miniature_dfly2_1_fixture(0x2026_1230_0002, false);
    let cpu_ref = Dfly21CpuReference::from_gguf_bytes(&fx.gguf_bytes, &fx.target_spec())
        .expect("valid miniature DFly2.1");

    let n_draft = 5usize;
    let out = cpu_ref
        .propose(
            7,
            [6, 6, 6],
            &fx.target_tap_h_prev,
            &fx.past_kv,
            &fx.target_token_embd,
            &fx.target_lm_head,
            n_draft,
        )
        .expect("reference propose");

    // Verify Stage-1 batched `W_lm @ Hf` + per-step `W_corr_out @ delta_j` equivalence <= 1e-12.
    let h = cpu_ref.contract.embedding_length;
    let v = cpu_ref.contract.vocab_size;
    let rlc = cpu_ref.contract.logit_correction_rank;
    let batched_base: Vec<Vec<f64>> = out
        .hf_rows
        .iter()
        .map(|hf_row| matvec_f64(&fx.target_lm_head, hf_row, v, h))
        .collect();
    for (j, base) in batched_base.iter().enumerate().take(n_draft) {
        let corr_delta = matvec_f64(&cpu_ref.corr_out, &out.deltas[j], v, rlc);
        let recomposed: Vec<f64> = base
            .iter()
            .zip(corr_delta.iter())
            .map(|(&b, &d)| b + d)
            .collect();
        let diff = max_abs_diff_f64(&out.logits[j], &recomposed);
        assert!(
            diff <= 1e-12,
            "Stage-1 batched base_logits + W_corr_out @ delta[{j}] diff={diff}"
        );
    }

    // 5 deliberate negative controls (all must diverge by > 1e-2):
    let run_defect = |defect| {
        cpu_ref
            .propose_internal(
                7,
                [6, 6, 6],
                &fx.target_tap_h_prev,
                &fx.past_kv,
                &fx.target_token_embd,
                &fx.target_lm_head,
                n_draft,
                defect,
            )
            .expect("defect variant runs")
    };

    let bad_swap = run_defect(ForwardDefect::SwappedCorrConcat);
    assert!(max_abs_diff_f64(&out.logits[0], &bad_swap.logits[0]) > 1e-2);

    let bad_unscaled_logits = run_defect(ForwardDefect::UnscaledDeltaInLogits);
    assert!(max_abs_diff_f64(&out.logits[1], &bad_unscaled_logits.logits[1]) > 1e-2);

    let bad_unscaled_conf = run_defect(ForwardDefect::UnscaledDeltaInConfidence);
    let max_conf_scale_diff = out
        .confidences
        .iter()
        .zip(bad_unscaled_conf.confidences.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_conf_scale_diff > 1e-2,
        "unscaled delta into confidence head diff={max_conf_scale_diff}"
    );

    let bad_no_bias = run_defect(ForwardDefect::OmittedConfidenceBias);
    let max_bias_diff = out
        .confidences
        .iter()
        .zip(bad_no_bias.confidences.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_bias_diff > 1e-2,
        "omitting dfly_confidence.bias diff={max_bias_diff}"
    );

    let bad_kb_layout = run_defect(ForwardDefect::UntransposedAttnKbIndexing);
    assert!(max_abs_diff_f64(&out.logits[0], &bad_kb_layout.logits[0]) > 1e-2);
}

#[test]
fn dfly2_1_dsa_sparse_kv_tail_selection_count_contract() {
    let cases = [
        (1usize, 1usize),
        (4, 4),
        (512, 512),
        (2048, 2048),
        (2049, 2045),
        (2050, 2046),
        (2051, 2047),
        (2052, 2048),
        (2053, 2045),
    ];
    for (a, expected) in cases {
        let got = dfly_take_count(a, 2048, 4);
        assert_eq!(got, expected, "dfly_take_count({a}, 2048, 4)");
        assert!(got <= 2048);
    }
}

#[test]
fn gguf_per_class_norm_centering_contract_and_zero_centered_negative_controls() {
    assert_eq!(NormWeightCentering::OneCentered.load_shift(), 0.0);
    assert!(!NormWeightCentering::OneCentered.needs_load_shift());

    let mut rng = SplitMix64::new(0x2026_1230_0006);

    // 1. hy_v4_flash blk.0.ffn_norm: mean = +0.01845, strictly positive (min >= +0.004).
    let hy4_blk0_ffn: Vec<f64> = (0..3072)
        .map(|_| 0.004 + rng.next_unit_f64() * (2.0 * (0.01845 - 0.004)))
        .collect();
    let hy4_stats = GgufNormCenteringRule::SmallPositivePreNorm
        .validate("hy_v4_flash.blk.0.ffn_norm.weight", &hy4_blk0_ffn)
        .expect("hy_v4_flash early pre-norm passes SmallPositivePreNorm");
    assert!((hy4_stats.signed_mean - 0.01845).abs() < 0.002);

    // 2. nemochonk wide positive scale (e.g. ffn_routed_norm up to +12.31).
    let nemo_routed: Vec<f64> = (0..3072)
        .map(|_| 6.0 + rng.next_unit_f64() * 12.62)
        .collect();
    GgufNormCenteringRule::WidePositiveScale
        .validate("nemochonk.blk.12.ffn_routed_norm.weight", &nemo_routed)
        .expect("nemochonk wide norm passes WidePositiveScale");

    // 3. mmproj-NemoChonk (pixtral): early v.blk.1.ln1 mean=+0.01684 + late v.blk.20..29 -> avg >= 0.35.
    let pixtral_early: Vec<f64> = (0..1024)
        .map(|_| 0.002 + rng.next_unit_f64() * (2.0 * (0.01684 - 0.002)))
        .collect();
    let pixtral_late1: Vec<f64> = (0..1024)
        .map(|_| 0.85 + rng.next_signed_f64(0.35))
        .collect();
    let pixtral_late2: Vec<f64> = (0..1024)
        .map(|_| 1.55 + rng.next_signed_f64(0.45))
        .collect();
    let vit_avg = validate_vit_norm_aggregate(
        &[("v.blk.1.ln1.weight", &pixtral_early)],
        &[
            ("v.blk.20.ln1.weight", &pixtral_late1),
            ("v.blk.29.ln2.weight", &pixtral_late2),
        ],
    )
    .expect("pixtral ViT aggregate passes");
    assert!(vit_avg >= 0.35);

    // 4. muse-glimmer output_norm: signed_mean = -0.0112, |mean| = 2.977.
    let mut muse_output_raw: Vec<f64> = (0..6656)
        .map(|_| rng.next_normal_approx(0.0, 3.731))
        .collect();
    let raw_mean = muse_output_raw.iter().sum::<f64>() / (muse_output_raw.len() as f64);
    for x in &mut muse_output_raw {
        *x -= raw_mean + 0.0112;
    }
    let muse_stats = GgufNormCenteringRule::SignedHighMagnitude
        .validate("muse-glimmer.output_norm.weight", &muse_output_raw)
        .expect("muse-glimmer signed output_norm passes SignedHighMagnitude");
    assert!((muse_stats.signed_mean - (-0.0112)).abs() < 1e-6);
    assert!((muse_stats.abs_mean - 2.977).abs() < 0.20);
    // Confirm naive signed_mean > 0.25 gate (and UnitScalePositive) would falsely reject it.
    assert!(muse_stats.signed_mean < 0.0);
    assert!(GgufNormCenteringRule::UnitScalePositive
        .validate("muse-glimmer.output_norm.weight", &muse_output_raw)
        .is_err());
    // Confirm `blocks::norm_weight_centering_warning` flags a lone negative-mean sample under OneCentered.
    assert!(norm_weight_centering_warning(
        "muse-glimmer-output-only",
        NormWeightCentering::OneCentered,
        &[muse_stats.signed_mean as f32],
    )
    .is_some());

    // 5. Negative controls:
    // (a) Raw ZeroCentered Gaussian weights w ~ N(0, 0.05) fail ALL 4 rules.
    let zero_centered_gauss: Vec<f64> = (0..3072)
        .map(|_| rng.next_normal_approx(0.0, 0.05))
        .collect();
    for rule in [
        GgufNormCenteringRule::UnitScalePositive,
        GgufNormCenteringRule::SmallPositivePreNorm,
        GgufNormCenteringRule::WidePositiveScale,
        GgufNormCenteringRule::SignedHighMagnitude,
    ] {
        assert!(
            rule.validate("neg.zero_centered_gauss", &zero_centered_gauss)
                .is_err(),
            "zero-centered Gaussian must fail {rule:?}"
        );
    }

    // (b) Double-subtracted w - 1.0 (from pre-norm and unit-scale weights) fails.
    let double_sub_unit: Vec<f64> = (0..3072)
        .map(|_| 0.15 + rng.next_signed_f64(0.10) - 1.0)
        .collect();
    let double_sub_pre: Vec<f64> = hy4_blk0_ffn.iter().map(|&v| v - 1.0).collect();
    assert!(GgufNormCenteringRule::UnitScalePositive
        .validate("neg.double_sub_unit", &double_sub_unit)
        .is_err());
    assert!(GgufNormCenteringRule::SmallPositivePreNorm
        .validate("neg.double_sub_pre", &double_sub_pre)
        .is_err());

    // (c) Unshifted Muse-Glimmer sandwich norm w ~ N(0, 0.12) fails UnitScalePositive.
    let unshifted_sandwich: Vec<f64> = (0..3072)
        .map(|_| rng.next_normal_approx(0.0, 0.12))
        .collect();
    assert!(GgufNormCenteringRule::UnitScalePositive
        .validate("neg.unshifted_sandwich", &unshifted_sandwich)
        .is_err());
}

#[test]
fn gguf_hy4_imrope_and_nemochonk_nope_pixtral_2d_rope_contract() {
    let mut rng = SplitMix64::new(0x2026_1230_0007);

    // Part A: hy_v4_flash / hy_v4_next_dfly IMROPE (D_rope = 64, [12, 10, 10], theta = 1e7).
    let d_rope = 64usize;
    let theta_hy4 = 10_000_000.0f64;
    let sections = [12u32, 10, 10];
    let selector = build_interleaved_mrope_selector(sections, d_rope).expect("hy4 selector");
    let q_base: Vec<f64> = (0..d_rope).map(|_| rng.next_signed_f64(1.0)).collect();
    let k_base: Vec<f64> = (0..d_rope).map(|_| rng.next_signed_f64(1.0)).collect();

    let pos_3d = [11usize, 7, 19];
    let mut q_genie = q_base.clone();
    let mut k_genie = k_base.clone();
    apply_imrope_norm_adjacent_f64(&mut q_genie, pos_3d, &selector, theta_hy4);
    apply_imrope_norm_adjacent_f64(&mut k_genie, pos_3d, &selector, theta_hy4);

    let q_llama = llama_cpp_rope_to_neox_then_imrope_f64(&q_base, pos_3d, &selector, theta_hy4);
    let k_llama = llama_cpp_rope_to_neox_then_imrope_f64(&k_base, pos_3d, &selector, theta_hy4);
    assert!(
        (dot_f64(&q_genie, &k_genie) - dot_f64(&q_llama, &k_llama)).abs() <= 1e-12,
        "hy4 norm_adjacent IMROPE dot product must match llama.cpp rope_to_neox + IMROPE"
    );

    // Text specialization t == h == w reduces identically to 1D norm_adjacent RoPE.
    let mut q_text_3d = q_base.clone();
    let mut q_text_1d = q_base.clone();
    apply_imrope_norm_adjacent_f64(&mut q_text_3d, [11, 11, 11], &selector, theta_hy4);
    apply_1d_rope_norm_adjacent_f64(&mut q_text_1d, 11, theta_hy4);
    assert_eq!(q_text_3d, q_text_1d);

    // Negative control: applying 1D NeoX RoPE directly to unpermuted hy4 q_pe diverges.
    let mut q_wrong_neox_11 = q_base.clone();
    apply_1d_rope_neox_f64(&mut q_wrong_neox_11, 11, theta_hy4);
    assert!(
        max_abs_diff_f64(&q_wrong_neox_11, &q_text_1d) > 0.5,
        "1D NeoX on hy4 norm_adjacent at pos=11 must diverge in rotated low dims"
    );
    let mut q_text_500 = q_base.clone();
    let mut q_wrong_neox_500 = q_base.clone();
    apply_1d_rope_norm_adjacent_f64(&mut q_text_500, 500, theta_hy4);
    apply_1d_rope_neox_f64(&mut q_wrong_neox_500, 500, theta_hy4);
    let cos_wrong_hy4 = cosine_sim_f64(&q_wrong_neox_500, &q_text_500);
    assert!(
        cos_wrong_hy4 < 0.85,
        "1D NeoX on hy4 norm_adjacent must diverge (cos={cos_wrong_hy4})"
    );

    // Part B: nemochonk text (Pure NoPE) + pixtral mmproj (NORM 2D RoPE, D = 128, theta = 1e4).
    let d_pix = 128usize;
    let in_dim = 64usize;
    let theta_pix = 10_000.0f64;

    // Text NoPE invariant across positions:
    let q_txt: Vec<f64> = (0..d_pix).map(|_| rng.next_signed_f64(1.0)).collect();
    let k_txt: Vec<f64> = (0..d_pix).map(|_| rng.next_signed_f64(1.0)).collect();
    let mut q_txt_wrong = q_txt.clone();
    apply_1d_rope_norm_adjacent_f64(&mut q_txt_wrong, 500, theta_pix);
    assert!(cosine_sim_f64(&q_txt, &q_txt_wrong) < 0.85);
    assert!(
        (dot_f64(&q_txt_wrong, &k_txt) - dot_f64(&q_txt, &k_txt)).abs() > 1e-2,
        "applying position RoPE to a NoPE text query must perturb attention dot product"
    );

    // Pixtral 2D RoPE: W_hf = Pi_pixtral(W_gguf).
    let wq_gguf: Vec<f64> = (0..d_pix * in_dim)
        .map(|_| rng.next_signed_f64(0.5))
        .collect();
    let wk_gguf: Vec<f64> = (0..d_pix * in_dim)
        .map(|_| rng.next_signed_f64(0.5))
        .collect();
    let wq_hf = permute_matrix_rows(&wq_gguf, d_pix, in_dim, permute_pixtral_gguf_to_hf_neox);
    let wk_hf = permute_matrix_rows(&wk_gguf, d_pix, in_dim, permute_pixtral_gguf_to_hf_neox);
    assert!(
        max_abs_diff_f64(
            &wq_gguf,
            &permute_matrix_rows(&wq_hf, d_pix, in_dim, permute_pixtral_hf_neox_to_gguf),
        ) <= 1e-15
    );

    let x_in: Vec<f64> = (0..in_dim).map(|_| rng.next_signed_f64(1.0)).collect();
    let y_in: Vec<f64> = (0..in_dim).map(|_| rng.next_signed_f64(1.0)).collect();

    let q_row = 5usize;
    let q_col = 9usize;
    let k_row = 1usize;
    let k_col = 2usize;

    let mut q_gguf = matvec_f64(&wq_gguf, &x_in, d_pix, in_dim);
    let mut k_gguf = matvec_f64(&wk_gguf, &y_in, d_pix, in_dim);
    let q_gguf_unrot = q_gguf.clone();
    let k_gguf_unrot = k_gguf.clone();
    pixtral_2d_rope_gguf_norm_f64(&mut q_gguf, q_row, q_col, theta_pix);
    pixtral_2d_rope_gguf_norm_f64(&mut k_gguf, k_row, k_col, theta_pix);

    let mut q_hf = matvec_f64(&wq_hf, &x_in, d_pix, in_dim);
    let mut k_hf = matvec_f64(&wk_hf, &y_in, d_pix, in_dim);
    pixtral_2d_rope_hf_neox_f64(&mut q_hf, q_row, q_col, theta_pix);
    pixtral_2d_rope_hf_neox_f64(&mut k_hf, k_row, k_col, theta_pix);

    let s_gguf = dot_f64(&q_gguf, &k_gguf);
    let s_hf = dot_f64(&q_hf, &k_hf);
    assert!((s_hf - s_gguf).abs() <= 1e-12);
    assert!(cosine_sim_f64(&permute_pixtral_gguf_to_hf_neox(&q_gguf), &q_hf) >= 1.0 - 1e-12);

    // Negative control: running HF NeoX 2D RoPE directly on unpermuted GGUF activations fails.
    let mut q_wrong_pix = q_gguf_unrot;
    let mut k_wrong_pix = k_gguf_unrot;
    pixtral_2d_rope_hf_neox_f64(&mut q_wrong_pix, q_row, q_col, theta_pix);
    pixtral_2d_rope_hf_neox_f64(&mut k_wrong_pix, k_row, k_col, theta_pix);
    let q_expected_gguf = permute_pixtral_hf_neox_to_gguf(&q_hf);
    let cos_wrong_pix = cosine_sim_f64(&q_wrong_pix, &q_expected_gguf);
    let score_diff_pix = (dot_f64(&q_wrong_pix, &k_wrong_pix) - s_hf).abs();
    assert!(cos_wrong_pix < 0.85, "cos_wrong_pix={cos_wrong_pix}");
    assert!(score_diff_pix > 0.2, "score_diff_pix={score_diff_pix}");
}

#[test]
fn gguf_muse_glimmer_text_and_vit_2d_rope_unpermute_contract() {
    let mut rng = SplitMix64::new(0x2026_1230_0008);

    // Part A: muse-glimmer text (D = 128, theta = 500000.0, q_scale = 3.87, k_scale = 1.0).
    let d_text = 128usize;
    let in_text = 64usize;
    let theta_text = 500_000.0f64;
    let eps = 1e-6f64;
    let q_scale_w = vec![3.87f64; d_text];
    let k_scale_w = vec![1.0f64; d_text];

    let wq_hf: Vec<f64> = (0..d_text * in_text)
        .map(|_| rng.next_signed_f64(0.5))
        .collect();
    let wk_hf: Vec<f64> = (0..d_text * in_text)
        .map(|_| rng.next_signed_f64(0.5))
        .collect();
    // GGUF conversion `_unpermute_for_rope`: [2, 64] -> [64, 2] == permute_1d_neox_to_norm.
    let wq_gguf = permute_matrix_rows(&wq_hf, d_text, in_text, permute_1d_neox_to_norm);
    let wk_gguf = permute_matrix_rows(&wk_hf, d_text, in_text, permute_1d_neox_to_norm);

    let x_t: Vec<f64> = (0..in_text).map(|_| rng.next_signed_f64(1.0)).collect();
    let y_t: Vec<f64> = (0..in_text).map(|_| rng.next_signed_f64(1.0)).collect();

    // Verify activation permutation Pi_1d(W_gguf @ x) == W_hf @ x with zero weight mutation.
    let q_act_gguf_raw = matvec_f64(&wq_gguf, &x_t, d_text, in_text);
    let q_act_hf_raw = matvec_f64(&wq_hf, &x_t, d_text, in_text);
    assert!(max_abs_diff_f64(&permute_1d_norm_to_neox(&q_act_gguf_raw), &q_act_hf_raw) <= 1e-12);

    let q_norm_gguf = rms_norm_vec_f64(&q_act_gguf_raw, &q_scale_w, eps);
    let k_norm_gguf = rms_norm_vec_f64(
        &matvec_f64(&wk_gguf, &y_t, d_text, in_text),
        &k_scale_w,
        eps,
    );
    let q_norm_hf = rms_norm_vec_f64(&q_act_hf_raw, &q_scale_w, eps);
    let k_norm_hf = rms_norm_vec_f64(&matvec_f64(&wk_hf, &y_t, d_text, in_text), &k_scale_w, eps);

    // NoPE layer (l % 4 == 3): orthogonal invariance preserves dot product exactly.
    assert!((dot_f64(&q_norm_gguf, &k_norm_gguf) - dot_f64(&q_norm_hf, &k_norm_hf)).abs() <= 1e-12);

    // SWA layer (l % 4 != 3): NORM 1D RoPE on GGUF matches NeoX 1D RoPE on HF.
    let mut q_swa_gguf = q_norm_gguf.clone();
    let mut k_swa_gguf = k_norm_gguf.clone();
    apply_1d_rope_norm_adjacent_f64(&mut q_swa_gguf, 7, theta_text);
    apply_1d_rope_norm_adjacent_f64(&mut k_swa_gguf, 3, theta_text);

    let mut q_swa_hf = q_norm_hf.clone();
    let mut k_swa_hf = k_norm_hf.clone();
    apply_1d_rope_neox_f64(&mut q_swa_hf, 7, theta_text);
    apply_1d_rope_neox_f64(&mut k_swa_hf, 3, theta_text);

    assert!((dot_f64(&q_swa_gguf, &k_swa_gguf) - dot_f64(&q_swa_hf, &k_swa_hf)).abs() <= 1e-12);
    assert!(cosine_sim_f64(&permute_1d_norm_to_neox(&q_swa_gguf), &q_swa_hf) >= 1.0 - 1e-12);

    // Negative control: running HF NeoX RoPE directly on GGUF activations fails.
    let mut q_wrong_text = q_norm_gguf;
    let mut k_wrong_text = k_norm_gguf;
    apply_1d_rope_neox_f64(&mut q_wrong_text, 7, theta_text);
    apply_1d_rope_neox_f64(&mut k_wrong_text, 3, theta_text);
    let cos_wrong_text = cosine_sim_f64(&q_wrong_text, &permute_1d_neox_to_norm(&q_swa_hf));
    let score_diff_text =
        (dot_f64(&q_wrong_text, &k_wrong_text) - dot_f64(&q_swa_hf, &k_swa_hf)).abs();
    assert!(
        cos_wrong_text < 0.85,
        "NeoX on GGUF muse-glimmer text must fail (cos={cos_wrong_text})"
    );
    assert!(
        score_diff_text > 0.2,
        "NeoX on GGUF muse-glimmer text score diff={score_diff_text}"
    );

    // Part B: mmproj-Muse-Glimmer (D = 96, 16 heads, 1-indexed (w+1, h+1), theta = 10000.0).
    let heads_vit = 16usize;
    let d_vit = 96usize;
    let total_vit = heads_vit * d_vit;
    let in_vit = 48usize;
    let theta_vit = 10_000.0f64;
    let qw_coord = 4usize; // 1-indexed pos_w = 5
    let qh_coord = 6usize; // 1-indexed pos_h = 7
    let kw_coord = 1usize; // 1-indexed pos_w = 2
    let kh_coord = 2usize; // 1-indexed pos_h = 3

    let permute_vit_multi_head = |w: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(w.len());
        for head in 0..heads_vit {
            out.extend_from_slice(&permute_1d_neox_to_norm(
                &w[head * d_vit..(head + 1) * d_vit],
            ));
        }
        out
    };
    let unpermute_vit_multi_head = |w: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(w.len());
        for head in 0..heads_vit {
            out.extend_from_slice(&permute_1d_norm_to_neox(
                &w[head * d_vit..(head + 1) * d_vit],
            ));
        }
        out
    };

    let wq_vit_hf: Vec<f64> = (0..total_vit * in_vit)
        .map(|_| rng.next_signed_f64(0.5))
        .collect();
    let wk_vit_hf: Vec<f64> = (0..total_vit * in_vit)
        .map(|_| rng.next_signed_f64(0.5))
        .collect();
    let bq_vit_hf: Vec<f64> = (0..total_vit).map(|_| rng.next_signed_f64(0.3)).collect();
    let bk_vit_hf: Vec<f64> = (0..total_vit).map(|_| rng.next_signed_f64(0.3)).collect();

    let mut wq_vit_gguf = Vec::with_capacity(wq_vit_hf.len());
    let mut wk_vit_gguf = Vec::with_capacity(wk_vit_hf.len());
    for head in 0..heads_vit {
        let q_slice = &wq_vit_hf[head * d_vit * in_vit..(head + 1) * d_vit * in_vit];
        let k_slice = &wk_vit_hf[head * d_vit * in_vit..(head + 1) * d_vit * in_vit];
        wq_vit_gguf.extend_from_slice(&permute_matrix_rows(
            q_slice,
            d_vit,
            in_vit,
            permute_1d_neox_to_norm,
        ));
        wk_vit_gguf.extend_from_slice(&permute_matrix_rows(
            k_slice,
            d_vit,
            in_vit,
            permute_1d_neox_to_norm,
        ));
    }
    let bq_vit_gguf = permute_vit_multi_head(&bq_vit_hf);
    let bk_vit_gguf = permute_vit_multi_head(&bk_vit_hf);

    let xv: Vec<f64> = (0..in_vit).map(|_| rng.next_signed_f64(1.0)).collect();
    let yv: Vec<f64> = (0..in_vit).map(|_| rng.next_signed_f64(1.0)).collect();

    let mut qv_gguf = matvec_f64(&wq_vit_gguf, &xv, total_vit, in_vit);
    let mut kv_gguf = matvec_f64(&wk_vit_gguf, &yv, total_vit, in_vit);
    for d in 0..total_vit {
        qv_gguf[d] += bq_vit_gguf[d];
        kv_gguf[d] += bk_vit_gguf[d];
    }
    let qv_gguf_unrot = qv_gguf.clone();
    let kv_gguf_unrot = kv_gguf.clone();

    let mut qv_hf = matvec_f64(&wq_vit_hf, &xv, total_vit, in_vit);
    let mut kv_hf = matvec_f64(&wk_vit_hf, &yv, total_vit, in_vit);
    for d in 0..total_vit {
        qv_hf[d] += bq_vit_hf[d];
        kv_hf[d] += bk_vit_hf[d];
    }

    for head in 0..heads_vit {
        let range = head * d_vit..(head + 1) * d_vit;
        muse_vit_2d_rope_gguf_norm_f64(
            &mut qv_gguf[range.clone()],
            qw_coord + 1,
            qh_coord + 1,
            theta_vit,
        );
        muse_vit_2d_rope_gguf_norm_f64(
            &mut kv_gguf[range.clone()],
            kw_coord + 1,
            kh_coord + 1,
            theta_vit,
        );
        muse_vit_2d_rope_hf_neox_f64(
            &mut qv_hf[range.clone()],
            qw_coord + 1,
            qh_coord + 1,
            theta_vit,
        );
        muse_vit_2d_rope_hf_neox_f64(&mut kv_hf[range], kw_coord + 1, kh_coord + 1, theta_vit);
    }

    assert!((dot_f64(&qv_gguf, &kv_gguf) - dot_f64(&qv_hf, &kv_hf)).abs() <= 1e-12);
    assert!(cosine_sim_f64(&unpermute_vit_multi_head(&qv_gguf), &qv_hf) >= 1.0 - 1e-12);

    // Negative control: mismatched HF NeoX axial 2D RoPE on unpermuted GGUF ViT activations fails.
    let mut qv_wrong = qv_gguf_unrot;
    let mut kv_wrong = kv_gguf_unrot;
    for head in 0..heads_vit {
        let range = head * d_vit..(head + 1) * d_vit;
        muse_vit_2d_rope_hf_neox_f64(
            &mut qv_wrong[range.clone()],
            qw_coord + 1,
            qh_coord + 1,
            theta_vit,
        );
        muse_vit_2d_rope_hf_neox_f64(&mut kv_wrong[range], kw_coord + 1, kh_coord + 1, theta_vit);
    }
    let cos_wrong_vit = cosine_sim_f64(&qv_wrong, &permute_vit_multi_head(&qv_hf));
    let score_diff_vit = (dot_f64(&qv_wrong, &kv_wrong) - dot_f64(&qv_hf, &kv_hf)).abs();
    assert!(
        cos_wrong_vit < 0.85,
        "mismatched RoPE on GGUF muse-glimmer ViT must fail (cos={cos_wrong_vit})"
    );
    assert!(
        score_diff_vit > 0.2,
        "mismatched RoPE on GGUF muse-glimmer ViT score diff={score_diff_vit}"
    );
}
