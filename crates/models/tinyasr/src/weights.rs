#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;

pub const WEIGHT_BUFFER_ALIGNMENT: usize = 16;
const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    Bf16,
    F32,
    F64,
}

impl Dtype {
    pub const fn width(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "U16" => Some(Self::U16),
            "I16" => Some(Self::I16),
            "U32" => Some(Self::U32),
            "I32" => Some(Self::I32),
            "U64" => Some(Self::U64),
            "I64" => Some(Self::I64),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "F32" => Some(Self::F32),
            "F64" => Some(Self::F64),
            _ => None,
        }
    }

    pub fn checked_elements(shape: &[usize]) -> Option<usize> {
        shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
}

#[derive(Debug, Error)]
pub enum TinyAsrWeightsError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("parse error in '{path}': {reason}")]
    Parse { path: String, reason: String },
    #[error("invalid checkpoint file '{path}': {reason}")]
    InvalidFile { path: String, reason: String },
    #[error("no TinyASR weight file found in '{dir}'")]
    MissingWeightFile { dir: String },
    #[error("unsupported tensor dtype '{dtype}' in '{path}'")]
    UnsupportedDtype { path: String, dtype: String },
}

#[derive(Debug, Deserialize)]
struct RawHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardAlignmentSummary {
    pub shard_name: String,
    pub data_base: u64,
    pub data_base_aligned: bool,
}

#[derive(Debug)]
struct ParsedShardHeader {
    data_base: u64,
    tensors: Vec<TensorMeta>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F16(Vec<u16>),
    F32(Vec<f32>),
    U32(Vec<u32>),
}

impl TensorData {
    pub fn dtype(&self) -> Dtype {
        match self {
            Self::F16(_) => Dtype::F16,
            Self::F32(_) => Dtype::F32,
            Self::U32(_) => Dtype::U32,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F16(values) => values.len(),
            Self::F32(values) => values.len(),
            Self::U32(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f16(&self) -> Option<&[u16]> {
        match self {
            Self::F16(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<&[u32]> {
        match self {
            Self::U32(values) => Some(values),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct TinyAsrWeights {
    shard_path: PathBuf,
    alignment: ShardAlignmentSummary,
    tensors: BTreeMap<String, TensorMeta>,
    data: Option<BTreeMap<String, TensorData>>,
}

pub fn discover_weight_file(dir: &Path) -> Result<PathBuf, TinyAsrWeightsError> {
    for name in ["model.safetensors", "weights.safetensors"] {
        let path = dir.join(name);
        if path.is_file() {
            return Ok(path);
        }
    }
    Err(TinyAsrWeightsError::MissingWeightFile {
        dir: dir.display().to_string(),
    })
}

impl TinyAsrWeights {
    pub fn inspect_headers(dir: &Path) -> Result<Self, TinyAsrWeightsError> {
        let shard_path = discover_weight_file(dir)?;
        let parsed = parse_safetensors_header(&shard_path)?;
        let alignment = ShardAlignmentSummary {
            shard_name: shard_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| shard_path.display().to_string()),
            data_base: parsed.data_base,
            data_base_aligned: parsed
                .data_base
                .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64),
        };
        let tensors = parsed
            .tensors
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect();
        Ok(Self {
            shard_path,
            alignment,
            tensors,
            data: None,
        })
    }

    pub fn open(dir: &Path) -> Result<Self, TinyAsrWeightsError> {
        let mut weights = Self::inspect_headers(dir)?;
        let bytes = fs::read(&weights.shard_path).map_err(|source| TinyAsrWeightsError::Io {
            path: weights.shard_path.display().to_string(),
            source,
        })?;
        let mut data = BTreeMap::new();
        for (name, meta) in &weights.tensors {
            let start = usize::try_from(meta.file_offset).map_err(|_| {
                TinyAsrWeightsError::InvalidFile {
                    path: weights.shard_path.display().to_string(),
                    reason: format!("tensor '{name}' offset does not fit in memory"),
                }
            })?;
            let end = start.checked_add(meta.byte_len).ok_or_else(|| {
                TinyAsrWeightsError::InvalidFile {
                    path: weights.shard_path.display().to_string(),
                    reason: format!("tensor '{name}' byte length overflow"),
                }
            })?;
            let payload =
                bytes
                    .get(start..end)
                    .ok_or_else(|| TinyAsrWeightsError::InvalidFile {
                        path: weights.shard_path.display().to_string(),
                        reason: format!("tensor '{name}' payload is truncated"),
                    })?;
            let tensor = match meta.dtype {
                Dtype::F16 => TensorData::F16(
                    payload
                        .chunks(2)
                        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
                        .collect(),
                ),
                Dtype::F32 => TensorData::F32(
                    payload
                        .chunks(4)
                        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                        .collect(),
                ),
                Dtype::U32 => TensorData::U32(
                    payload
                        .chunks(4)
                        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                        .collect(),
                ),
                other => {
                    return Err(TinyAsrWeightsError::UnsupportedDtype {
                        path: weights.shard_path.display().to_string(),
                        dtype: format!("{other:?}"),
                    })
                }
            };
            data.insert(name.clone(), tensor);
        }
        weights.data = Some(data);
        Ok(weights)
    }

    pub fn tensor_data(&self, name: &str) -> Option<&TensorData> {
        self.data.as_ref()?.get(name)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorMeta> {
        &self.tensors
    }

    pub fn alignment(&self) -> &ShardAlignmentSummary {
        &self.alignment
    }

    pub fn shard_path(&self) -> &Path {
        &self.shard_path
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

fn parse_safetensors_header(path: &Path) -> Result<ParsedShardHeader, TinyAsrWeightsError> {
    let mut file = File::open(path).map_err(|source| TinyAsrWeightsError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| TinyAsrWeightsError::Io {
            path: path.display().to_string(),
            source,
        })?
        .len();
    if file_len < 8 {
        return Err(TinyAsrWeightsError::InvalidFile {
            path: path.display().to_string(),
            reason: format!("file too small ({file_len} bytes < 8)"),
        });
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| TinyAsrWeightsError::Io {
            path: path.display().to_string(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES as u64 {
        return Err(TinyAsrWeightsError::InvalidFile {
            path: path.display().to_string(),
            reason: format!("invalid safetensors header length {header_len}"),
        });
    }
    let data_base =
        8u64.checked_add(header_len)
            .ok_or_else(|| TinyAsrWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: "header length overflow".to_owned(),
            })?;
    if data_base > file_len {
        return Err(TinyAsrWeightsError::InvalidFile {
            path: path.display().to_string(),
            reason: format!("header end {data_base} exceeds file length {file_len}"),
        });
    }

    let header_len_usize =
        usize::try_from(header_len).map_err(|_| TinyAsrWeightsError::InvalidFile {
            path: path.display().to_string(),
            reason: "header length does not fit in memory".to_owned(),
        })?;
    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .map_err(|source| TinyAsrWeightsError::Io {
            path: path.display().to_string(),
            source,
        })?;
    let raw_map: BTreeMap<String, Value> =
        serde_json::from_slice(&header_bytes).map_err(|err| TinyAsrWeightsError::Parse {
            path: path.display().to_string(),
            reason: err.to_string(),
        })?;

    let mut tensors = Vec::with_capacity(raw_map.len());
    for (name, value) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        let entry: RawHeaderEntry =
            serde_json::from_value(value).map_err(|err| TinyAsrWeightsError::Parse {
                path: path.display().to_string(),
                reason: format!("malformed header entry '{name}': {err}"),
            })?;
        let Some(dtype) = Dtype::parse(&entry.dtype) else {
            return Err(TinyAsrWeightsError::Parse {
                path: path.display().to_string(),
                reason: format!("unsupported dtype '{}' for tensor '{name}'", entry.dtype),
            });
        };
        let [start, end] = entry.data_offsets;
        if start > end {
            return Err(TinyAsrWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' has inverted offsets [{start}, {end}]"),
            });
        }
        let absolute_start =
            data_base
                .checked_add(start)
                .ok_or_else(|| TinyAsrWeightsError::InvalidFile {
                    path: path.display().to_string(),
                    reason: format!("tensor '{name}' offset overflow"),
                })?;
        let absolute_end =
            data_base
                .checked_add(end)
                .ok_or_else(|| TinyAsrWeightsError::InvalidFile {
                    path: path.display().to_string(),
                    reason: format!("tensor '{name}' end offset overflow"),
                })?;
        if absolute_end > file_len {
            return Err(TinyAsrWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!(
                    "tensor '{name}' end {absolute_end} exceeds file length {file_len}"
                ),
            });
        }
        let byte_len =
            usize::try_from(end - start).map_err(|_| TinyAsrWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' byte length overflows usize"),
            })?;
        let expected_elements = Dtype::checked_elements(&entry.shape).ok_or_else(|| {
            TinyAsrWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' shape product overflow"),
            }
        })?;
        let expected_bytes = expected_elements
            .checked_mul(dtype.width())
            .ok_or_else(|| TinyAsrWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' byte size overflow"),
            })?;
        if expected_bytes != byte_len {
            return Err(TinyAsrWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!(
                    "tensor '{name}' byte length mismatch: shape {:?} ({dtype:?}) expects {expected_bytes}, header spans {byte_len}",
                    entry.shape
                ),
            });
        }
        tensors.push(TensorMeta {
            name,
            dtype,
            shape: entry.shape,
            file_offset: absolute_start,
            byte_len,
        });
    }
    Ok(ParsedShardHeader { data_base, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_shard(dir: &Path, name: &str, header: Value, payload_len: usize) -> PathBuf {
        let header = serde_json::to_vec(&header).unwrap();
        let path = dir.join(name);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.resize(bytes.len() + payload_len, 0);
        fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn inspects_tensor_metadata_and_alignment() {
        let dir = tempfile::tempdir().unwrap();
        let header = serde_json::json!({
            "weight": {
                "dtype": "F32",
                "shape": [2],
                "data_offsets": [0, 8]
            },
            "__metadata__": { "format": "test" }
        });
        write_shard(dir.path(), "model.safetensors", header, 8);
        let weights = TinyAsrWeights::inspect_headers(dir.path()).unwrap();
        let tensor = weights.tensor("weight").unwrap();
        assert_eq!(tensor.dtype, Dtype::F32);
        assert_eq!(tensor.shape, vec![2]);
        assert_eq!(tensor.byte_len, 8);
        assert_eq!(tensor.file_offset, weights.alignment().data_base);
        assert_eq!(
            weights.alignment().data_base_aligned,
            weights.alignment().data_base.is_multiple_of(16)
        );
        assert_eq!(weights.len(), 1);
    }

    #[test]
    fn discovers_weights_safetensors_name() {
        let dir = tempfile::tempdir().unwrap();
        let header = serde_json::json!({
            "weight": {
                "dtype": "U32",
                "shape": [1],
                "data_offsets": [0, 4]
            }
        });
        write_shard(dir.path(), "weights.safetensors", header, 4);
        let weights = TinyAsrWeights::inspect_headers(dir.path()).unwrap();
        assert_eq!(weights.tensor("weight").unwrap().dtype, Dtype::U32);
    }

    #[test]
    fn loads_typed_tensor_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let header = serde_json::json!({
            "f32": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] },
            "f16": { "dtype": "F16", "shape": [1], "data_offsets": [8, 10] },
            "u32": { "dtype": "U32", "shape": [1], "data_offsets": [10, 14] }
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        bytes.extend_from_slice(&2.0_f32.to_le_bytes());
        bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
        bytes.extend_from_slice(&0x0102_0304_u32.to_le_bytes());
        fs::write(dir.path().join("model.safetensors"), bytes).unwrap();

        let weights = TinyAsrWeights::open(dir.path()).unwrap();
        assert_eq!(
            weights.tensor_data("f32").unwrap().as_f32().unwrap(),
            &[1.0, 2.0]
        );
        assert_eq!(
            weights.tensor_data("f16").unwrap().as_f16().unwrap(),
            &[0x3c00]
        );
        assert_eq!(
            weights.tensor_data("u32").unwrap().as_u32().unwrap(),
            &[0x0102_0304]
        );
    }

    #[test]
    fn rejects_inverted_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let header = serde_json::json!({
            "weight": {
                "dtype": "F32",
                "shape": [2],
                "data_offsets": [8, 0]
            }
        });
        write_shard(dir.path(), "model.safetensors", header, 8);
        assert!(TinyAsrWeights::inspect_headers(dir.path()).is_err());
    }

    #[test]
    fn rejects_missing_weight_file() {
        let dir = tempfile::tempdir().unwrap();
        assert!(TinyAsrWeights::inspect_headers(dir.path()).is_err());
    }
}
