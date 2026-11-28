//! Synthetic checkpoints, written small enough to be read and checked on any
//! machine with no GPU and no model weights.
//!
//! Every fixture here is built from its own declared shape and dtype, so a test
//! that expects a refusal can introduce exactly one fault and know nothing else
//! moved. Nothing in this file reads a real checkpoint's payload.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temporary directory removed when the value is dropped.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Create a fresh directory named after this process and a counter, so
    /// concurrent test binaries never collide.
    pub fn new(tag: &str) -> Self {
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.subsec_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "dflash2-{tag}-{}-{nanos}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("temp directory");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // A leftover fixture is not worth failing a test over, but it is also
        // not wanted, so the tree is removed on the way out.
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// The byte width of one element of a declared dtype.
pub fn element_width(dtype: &str) -> usize {
    match dtype {
        "F8_E4M3" | "F8_E4M3FN" => 1,
        "F32" => 4,
        "BF16" => 2,
        other => panic!("fixture dtype {other} has no width"),
    }
}

/// One tensor as the fixture declares it.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// The element payload. Its length must agree with shape and dtype unless
    /// the test is deliberately introducing a disagreement.
    pub bytes: Vec<u8>,
}

impl Tensor {
    /// A tensor whose payload is the right size, filled with a constant.
    pub fn filled(name: &str, dtype: &str, shape: &[usize], byte: u8) -> Self {
        let mut bytes = Vec::new();
        let count: usize = shape.iter().product();
        bytes.resize(count * element_width(dtype), byte);
        Self {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            bytes,
        }
    }

    /// A tensor whose payload length is deliberately not what its shape needs.
    pub fn with_short_payload(mut self, len: usize) -> Self {
        self.bytes.truncate(len);
        self
    }
}

/// The header the fixture will write, kept so a test can assert on it.
#[derive(Debug, Clone)]
pub struct WrittenCheckpoint {
    pub path: PathBuf,
    pub header_bytes: usize,
    pub payload_bytes: usize,
}

/// Write a safetensors file: an eight-byte length, the JSON header, then the
/// payload. Offsets are laid out in declaration order.
pub fn write_checkpoint(dir: &Path, tensors: &[Tensor]) -> WrittenCheckpoint {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_string(), json!({"format": "pt"}));
    let mut payload: Vec<u8> = Vec::new();
    for tensor in tensors {
        let start = payload.len();
        payload.extend_from_slice(&tensor.bytes);
        header.insert(
            tensor.name.clone(),
            json!({
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let header_text = serde_json::to_string(&Value::Object(header)).expect("header serialises");
    let path = dir.join("model.safetensors");
    let mut file = std::fs::File::create(&path).expect("checkpoint is created");
    use std::io::Write;
    file.write_all(&(header_text.len() as u64).to_le_bytes())
        .expect("length prefix");
    file.write_all(header_text.as_bytes()).expect("header");
    file.write_all(&payload).expect("payload");
    drop(file);
    WrittenCheckpoint {
        path,
        header_bytes: header_text.len(),
        payload_bytes: payload.len(),
    }
}

/// The default drafter configuration, as a mutable value.
///
/// Tests take this, change exactly one field, and write it. Building the JSON
/// as a value rather than editing a rendered string means a fault is introduced
/// deliberately and nothing else can shift underneath it.
pub fn default_config_value() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"],
        "dtype": "bfloat16",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "is_causal": false,
        "max_position_embeddings": 262144,
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "num_target_layers": 64,
        "sliding_window": 2048,
        "tie_word_embeddings": false,
        "vocab_size": 248320,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "rope_type": "default",
        },
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 248070,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [5, 19, 33, 47, 61],
        },
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "float",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "q_proj",
                "k_proj",
                "v_proj",
                "fc",
                "candidate_selector.hidden_projection",
                ".attention_conv.kernel_projection",
                ".mlp_conv.kernel_projection",
            ],
        },
    })
}

/// Write a configuration value to `config.json` and return its path.
pub fn write_config_value(dir: &Path, value: &Value) -> PathBuf {
    let path = dir.join("config.json");
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(value).expect("config serialises"),
    )
    .expect("config is written");
    path
}

/// One declared header entry with its byte range stated outright.
pub struct Declared {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl Declared {
    pub fn new(name: &str, dtype: &str, shape: &[usize], start: usize, end: usize) -> Self {
        Self {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            start,
            end,
        }
    }

    /// A tensor occupying `len` bytes from `start`.
    pub fn sized(name: &str, dtype: &str, shape: &[usize], start: usize, len: usize) -> Self {
        Self::new(name, dtype, shape, start, start + len)
    }
}

/// Write a checkpoint whose header states its own byte ranges.
///
/// The layout is given rather than derived, so a test can declare an overlap or
/// a range that leaves the payload and check that the loader refuses it. The
/// payload is padded to the highest declared end so the fault is the range
/// itself and not a short read.
pub fn write_declared(dir: &Path, declared: &[Declared]) -> WrittenCheckpoint {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_string(), json!({"format": "pt"}));
    let mut highest = 0_usize;
    for entry in declared {
        highest = highest.max(entry.end);
        header.insert(
            entry.name.clone(),
            json!({
                "dtype": entry.dtype,
                "shape": entry.shape,
                "data_offsets": [entry.start, entry.end],
            }),
        );
    }
    let header_text = serde_json::to_string(&Value::Object(header)).expect("header serialises");
    let header_len = header_text.len();
    let path = dir.join("model.safetensors");
    let mut file: Vec<u8> = Vec::new();
    file.extend_from_slice(&(header_len as u64).to_le_bytes());
    file.extend_from_slice(header_text.as_bytes());
    file.resize(file.len() + highest, 0_u8);
    std::fs::write(&path, &file).expect("checkpoint is written");
    WrittenCheckpoint {
        path,
        header_bytes: header_len,
        payload_bytes: highest,
    }
}

/// Write a `config.json` describing a drafter of the given geometry.
///
/// Every value here is something the loader derives geometry from, so a test
/// changes one and asserts the effect.
#[allow(clippy::too_many_arguments)]
pub fn write_config(
    dir: &Path,
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: &[usize],
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_target_layers: usize,
    block_edge: usize,
    retained: &[&str],
) -> PathBuf {
    let mut value = default_config_value();
    let object = value.as_object_mut().expect("the default is an object");
    let dflash = object
        .get_mut("dflash_config")
        .and_then(Value::as_object_mut)
        .expect("the default carries dflash_config");
    dflash.insert("block_size".into(), json!(block_size));
    dflash.insert("conv_group_size".into(), json!(conv_group_size));
    dflash.insert("conv_kernel_size".into(), json!(conv_kernel_size));
    dflash.insert("selector_rank".into(), json!(selector_rank));
    dflash.insert("selector_top_k".into(), json!(selector_top_k));
    dflash.insert("target_layer_ids".into(), json!(target_layer_ids));
    object.insert("hidden_size".into(), json!(hidden_size));
    object.insert("intermediate_size".into(), json!(intermediate_size));
    object.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    object.insert("num_target_layers".into(), json!(num_target_layers));

    let quantization = object
        .get_mut("quantization_config")
        .and_then(Value::as_object_mut)
        .expect("the default carries quantization_config");
    quantization.insert("weight_block_size".into(), json!([block_edge, block_edge]));
    quantization.insert("modules_to_not_convert".into(), json!(retained));

    write_config_value(dir, &value)
}

/// The scale tensor name a quantized weight pairs with.
///
/// The pairing replaces the weight's `.weight` leaf, so
/// `layers.0.mlp.gate_proj.weight` pairs with
/// `layers.0.mlp.gate_proj.weight_scale_inv`.
pub fn scale_name(weight: &str) -> String {
    match weight.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.weight_scale_inv"),
        None => format!("{weight}.weight_scale_inv"),
    }
}

/// The scale grid a shape implies under a block edge.
pub fn grid(shape: &[usize], edge: usize) -> Vec<usize> {
    shape.iter().map(|dim| dim.div_ceil(edge)).collect()
}

/// A quantized weight paired with its correctly shaped scale.
///
/// The payload is filled with `byte` and every scale is filled with `scale`, so a
/// test reads a known value out of it.
pub fn quantized(weight: &str, shape: &[usize], edge: usize, byte: u8, scale: u8) -> Vec<Tensor> {
    let grid_shape = grid(shape, edge);
    vec![
        Tensor::filled(weight, "F8_E4M3", shape, byte),
        Tensor::filled(&scale_name(weight), "F32", &grid_shape, scale),
    ]
}
