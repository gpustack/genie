#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "device-tests"), allow(dead_code))]

//! End-to-end CPU-vs-Metal GPU parity tests for [`qwen4::Qwen4Model`].
//!
//! Each test constructs a deterministic synthetic 4-layer Qwen4 checkpoint
//! (`3 GDN + 1 QSA`, `ple_layer_ids = [2]` -> layer 1, `hc_count = 4`,
//! `num_experts = 8`, `top_k = 2`, `shared_expert` + `shared_expert_gate`,
//! `indexer_compress_ratio = 4`, `indexer_budget = 8`) on disk, builds an exact
//! matching [`Qwen4CpuModel`] oracle from the stored (dequantized) weights, and
//! verifies GPU runtime output parity across:
//! - `BF16` weights (dense + sparse QSA, `KvFormat::{Fp32, Bf16, Int8}`, `forward_prefill_last`)
//! - `Q4G64` stacked `switch_mlp` weights (`ActivationFormat::{Bf16, Auto}`)
//! - `Q8G128 -> G64` expanded weights (`FusedGateUp` MoE layout + folded HC)
//! - Full prefill vs token-by-token decode + `Qwen4SessionSnapshot` `to_bytes`/`from_bytes` restore
//! - Multi-lane `c = 2` batched decode vs single-lane CPU reference (mixed dense + sparse lanes)
//! - ViT vision tower encoding + `VisionInjection` with 3D `(t, h, w)` MRoPE

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use qwen4::config::Qwen4Config;
use qwen4::hc::{HcCpuLayout, HcCpuWeights};
use qwen4::ple::{InMemoryPleTable, PleCpuWeights, PleHashSpec};
use qwen4::qsa::{QsaIndexerConfig, QsaIndexerCpuWeights};
use qwen4::reference::{
    GdnCpuWeights, LayerAttnCpuWeights, LayerPleCpuBundle, MoeCpuWeights, QsaAttnCpuWeights,
    Qwen4CpuCache, Qwen4CpuModel, Qwen4LayerCpuWeights, SwigluCpuWeights,
};
use qwen4::vision::{Qwen4VisionCpuWeights, VisionBlockCpuWeights};
use qwen4::weights::{bf16_to_f32, f32_to_bf16_rne, QuantBits};
use serde_json::{json, Map, Value};

#[cfg(feature = "device-tests")]
use metal::kv_pool::KvFormat;
#[cfg(feature = "device-tests")]
use metal::nn::loop_ops::encode_copy_f32;
#[cfg(feature = "device-tests")]
use metal::nn::{ActivationFormat, Buffer, GpuError};
#[cfg(feature = "device-tests")]
use qwen4::reference::compare_logits;
#[cfg(feature = "device-tests")]
use qwen4::vision::{vision_forward_cpu, VisionGrid};
#[cfg(feature = "device-tests")]
use qwen4::{
    GpuVisionSpan, QsaIndexerFormat, QsaIndexerSnapshotState, Qwen4ChunkedSnapshot,
    Qwen4InLoopCheckpoint, Qwen4Model, Qwen4ModelError, Qwen4RuntimeOptions, Qwen4SessionSnapshot,
    Qwen4VisionInput, Qwen4VisionScratchArena, VisionInjection, QWEN4_PREFILL_CHUNK_TOKENS,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie_qwen4_parity_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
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

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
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

fn round_bf16(vals: &[f32]) -> Vec<f32> {
    vals.iter()
        .map(|&v| bf16_to_f32(f32_to_bf16_rne(v)))
        .collect()
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Quantize a row-major `[rows, cols]` float matrix into affine `bits`-bit
/// packed `U32` words + `BF16` `scales`/`biases` (`group_size`), returning
/// `(packed_bytes, scales_bf16_bytes, biases_bf16_bytes, exact_dequantized_f32)`.
fn quantize_affine(
    vals: &[f32],
    rows: usize,
    cols: usize,
    bits: QuantBits,
    group_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
    assert_eq!(vals.len(), rows * cols);
    assert!(cols.is_multiple_of(group_size));
    let b = bits.bits() as usize;
    let q_max = ((1u32 << b) - 1) as f32;
    let words_per_row = bits.packed_words(cols);
    let groups_per_row = cols / group_size;

    let mut packed_bytes = Vec::with_capacity(rows * words_per_row * 4);
    let mut scales_bytes = Vec::with_capacity(rows * groups_per_row * 2);
    let mut biases_bytes = Vec::with_capacity(rows * groups_per_row * 2);
    let mut dequant = vec![0.0f32; rows * cols];

    for r in 0..rows {
        let mut row_words = vec![0u32; words_per_row];
        let row_in = &vals[r * cols..(r + 1) * cols];
        let row_dq = &mut dequant[r * cols..(r + 1) * cols];

        for g in 0..groups_per_row {
            let g_in = &row_in[g * group_size..(g + 1) * group_size];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in g_in {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let raw_scale = if (max_v - min_v) > 1e-8 {
                (max_v - min_v) / q_max
            } else {
                1.0 / q_max
            };
            let s_bf16 = f32_to_bf16_rne(raw_scale);
            let b_bf16 = f32_to_bf16_rne(min_v);
            let s_f = bf16_to_f32(s_bf16).max(1e-7);
            let b_f = bf16_to_f32(b_bf16);
            scales_bytes.extend_from_slice(&s_bf16.to_le_bytes());
            biases_bytes.extend_from_slice(&b_bf16.to_le_bytes());

            for (i, &val) in g_in.iter().enumerate() {
                let col = g * group_size + i;
                let q = ((val - b_f) / s_f).round().clamp(0.0, q_max) as u32;
                row_dq[col] = b_f + s_f * (q as f32);

                let bit_pos = col * b;
                let word_idx = bit_pos >> 5;
                let bit_off = bit_pos & 31;
                row_words[word_idx] |= q << bit_off;
                if bit_off + b > 32 {
                    row_words[word_idx + 1] |= q >> (32 - bit_off);
                }
            }
        }
        for w in row_words {
            packed_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    (packed_bytes, scales_bytes, biases_bytes, dequant)
}

struct SafetensorsBuilder {
    entries: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl SafetensorsBuilder {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn push_bf16(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) -> Vec<f32> {
        let bytes = f32_to_bf16_bytes(vals);
        self.entries
            .push((name.to_owned(), "BF16".to_owned(), shape, bytes));
        round_bf16(vals)
    }

    fn push_f32(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) -> Vec<f32> {
        let bytes = f32_to_le_bytes(vals);
        self.entries
            .push((name.to_owned(), "F32".to_owned(), shape, bytes));
        vals.to_vec()
    }

    fn push_linear(
        &mut self,
        base: &str,
        out_f: usize,
        in_f: usize,
        vals: &[f32],
        mode: LinearWeightMode,
    ) -> Vec<f32> {
        match mode {
            LinearWeightMode::Bf16 => {
                self.push_bf16(&format!("{base}.weight"), vec![out_f, in_f], vals)
            }
            LinearWeightMode::Affine { bits, group_size } => {
                let (packed, scales, biases, dq) =
                    quantize_affine(vals, out_f, in_f, bits, group_size);
                let words = bits.packed_words(in_f);
                let groups = in_f / group_size;
                self.entries.push((
                    format!("{base}.weight"),
                    "U32".to_owned(),
                    vec![out_f, words],
                    packed,
                ));
                self.entries.push((
                    format!("{base}.scales"),
                    "BF16".to_owned(),
                    vec![out_f, groups],
                    scales,
                ));
                self.entries.push((
                    format!("{base}.biases"),
                    "BF16".to_owned(),
                    vec![out_f, groups],
                    biases,
                ));
                dq
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_stacked_linear_with_scale_dtype(
        &mut self,
        base: &str,
        num_experts: usize,
        out_f: usize,
        in_f: usize,
        vals: &[f32],
        mode: LinearWeightMode,
        scale_dtype: &str,
    ) -> Vec<f32> {
        match mode {
            LinearWeightMode::Bf16 => self.push_bf16(
                &format!("{base}.weight"),
                vec![num_experts, out_f, in_f],
                vals,
            ),
            LinearWeightMode::Affine { bits, group_size } => {
                let (packed, scales_bf16, biases_bf16, dq) =
                    quantize_affine(vals, num_experts * out_f, in_f, bits, group_size);
                let scales = recast_bf16_meta(&scales_bf16, scale_dtype);
                let biases = recast_bf16_meta(&biases_bf16, scale_dtype);
                let words = bits.packed_words(in_f);
                let groups = in_f / group_size;
                self.entries.push((
                    format!("{base}.weight"),
                    "U32".to_owned(),
                    vec![num_experts, out_f, words],
                    packed,
                ));
                self.entries.push((
                    format!("{base}.scales"),
                    scale_dtype.to_owned(),
                    vec![num_experts, out_f, groups],
                    scales,
                ));
                self.entries.push((
                    format!("{base}.biases"),
                    scale_dtype.to_owned(),
                    vec![num_experts, out_f, groups],
                    biases,
                ));
                dq
            }
        }
    }

    fn push_linear_with_scale_dtype(
        &mut self,
        base: &str,
        out_f: usize,
        in_f: usize,
        vals: &[f32],
        mode: LinearWeightMode,
        scale_dtype: &str,
    ) -> Vec<f32> {
        match mode {
            LinearWeightMode::Bf16 => {
                self.push_bf16(&format!("{base}.weight"), vec![out_f, in_f], vals)
            }
            LinearWeightMode::Affine { bits, group_size } => {
                let (packed, scales_bf16, biases_bf16, dq) =
                    quantize_affine(vals, out_f, in_f, bits, group_size);
                let scales = recast_bf16_meta(&scales_bf16, scale_dtype);
                let biases = recast_bf16_meta(&biases_bf16, scale_dtype);
                let words = bits.packed_words(in_f);
                let groups = in_f / group_size;
                self.entries.push((
                    format!("{base}.weight"),
                    "U32".to_owned(),
                    vec![out_f, words],
                    packed,
                ));
                self.entries.push((
                    format!("{base}.scales"),
                    scale_dtype.to_owned(),
                    vec![out_f, groups],
                    scales,
                ));
                self.entries.push((
                    format!("{base}.biases"),
                    scale_dtype.to_owned(),
                    vec![out_f, groups],
                    biases,
                ));
                dq
            }
        }
    }

    fn write_with_layout(&self, path: &Path, data_base_mod16: usize, tensor_align: usize) {
        let mut header_map = Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in &self.entries {
            if tensor_align > 0 {
                while !data.len().is_multiple_of(tensor_align) {
                    data.push(0);
                }
            }
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header_map.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
        if data_base_mod16 == 0 {
            // Pad header with trailing spaces so data starts on a 64-byte boundary.
            while !(8 + header_bytes.len()).is_multiple_of(64) {
                header_bytes.push(b' ');
            }
        } else {
            // Pad header with trailing spaces so `8 + header_len` lands at
            // `data_base_mod16` (e.g. `8 mod 16`, matching real 8-byte aligned
            // safetensors headers).
            while (8 + header_bytes.len()) % 16 != data_base_mod16 {
                header_bytes.push(b' ');
            }
        }
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        fs::write(path, file_bytes).expect("write safetensors");
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn recast_bf16_meta(bf16_bytes: &[u8], scale_dtype: &str) -> Vec<u8> {
    match scale_dtype {
        "BF16" => bf16_bytes.to_vec(),
        "F16" => {
            let mut out = Vec::with_capacity(bf16_bytes.len());
            for pair in bf16_bytes.as_chunks::<2>().0 {
                let f = bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
                out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
            }
            out
        }
        "F32" => {
            let mut out = Vec::with_capacity(bf16_bytes.len() * 2);
            for pair in bf16_bytes.as_chunks::<2>().0 {
                let f = bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
                out.extend_from_slice(&f.to_le_bytes());
            }
            out
        }
        other => panic!("unsupported test scale_dtype {other}"),
    }
}

#[derive(Debug, Clone, Copy)]
enum LinearWeightMode {
    Bf16,
    Affine { bits: QuantBits, group_size: usize },
}

#[derive(Debug, Clone, Copy)]
enum MoeStorageKind {
    SwitchMlp,
    FusedGateUp,
    PerExpert,
}

struct SyntheticFixture {
    dir: TempDir,
    cpu_model: Qwen4CpuModel,
    vision_cfg: Option<qwen4::config::Qwen4VisionConfig>,
    vision_cpu: Option<Qwen4VisionCpuWeights>,
}

/// Build a deterministic synthetic 4-layer Qwen4 checkpoint on disk alongside
/// its exact dequantized [`Qwen4CpuModel`] oracle.
fn build_synthetic_checkpoint(
    tag: &str,
    mode: LinearWeightMode,
    moe_kind: MoeStorageKind,
    folded_hc: bool,
    with_vision: bool,
) -> SyntheticFixture {
    build_synthetic_checkpoint_with_layout(tag, mode, moe_kind, folded_hc, with_vision, 0, 16)
}

fn build_synthetic_checkpoint_with_layout(
    tag: &str,
    mode: LinearWeightMode,
    moe_kind: MoeStorageKind,
    folded_hc: bool,
    with_vision: bool,
    data_base_mod16: usize,
    tensor_align: usize,
) -> SyntheticFixture {
    build_synthetic_checkpoint_with_options(
        tag,
        mode,
        moe_kind,
        folded_hc,
        with_vision,
        data_base_mod16,
        tensor_align,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_checkpoint_with_options(
    tag: &str,
    mode: LinearWeightMode,
    moe_kind: MoeStorageKind,
    folded_hc: bool,
    with_vision: bool,
    data_base_mod16: usize,
    tensor_align: usize,
    mlx_one_centered: bool,
) -> SyntheticFixture {
    build_synthetic_checkpoint_full(
        tag,
        mode,
        moe_kind,
        folded_hc,
        with_vision,
        data_base_mod16,
        tensor_align,
        mlx_one_centered,
        &[2],
        128,
        false,
    )
}

#[derive(Default, Clone, Copy)]
struct SyntheticMlpOverrides {
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    routed_expert_mode: Option<LinearWeightMode>,
    router_and_shared_gate_mode: Option<LinearWeightMode>,
    shared_expert_gate_mode: Option<LinearWeightMode>,
    separate_hc_bf16_inject: bool,
    ple_affine_bits: Option<QuantBits>,
    bf16_trunk_large_geometry: bool,
    routed_scale_dtype: Option<&'static str>,
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_checkpoint_full(
    tag: &str,
    mode: LinearWeightMode,
    moe_kind: MoeStorageKind,
    folded_hc: bool,
    with_vision: bool,
    data_base_mod16: usize,
    tensor_align: usize,
    mlx_one_centered: bool,
    ple_layer_ids: &[usize],
    ple_embed_dim: usize,
    ple_quantized_q4g64: bool,
) -> SyntheticFixture {
    build_synthetic_checkpoint_inner(
        tag,
        mode,
        moe_kind,
        folded_hc,
        with_vision,
        data_base_mod16,
        tensor_align,
        mlx_one_centered,
        ple_layer_ids,
        ple_embed_dim,
        ple_quantized_q4g64,
        SyntheticMlpOverrides::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_checkpoint_inner(
    tag: &str,
    mode: LinearWeightMode,
    moe_kind: MoeStorageKind,
    folded_hc: bool,
    with_vision: bool,
    data_base_mod16: usize,
    tensor_align: usize,
    mlx_one_centered: bool,
    ple_layer_ids: &[usize],
    ple_embed_dim: usize,
    ple_quantized_q4g64: bool,
    mlp_overrides: SyntheticMlpOverrides,
) -> SyntheticFixture {
    let dir = TempDir::new(tag);

    let quant_json = match mode {
        LinearWeightMode::Bf16 => Value::Null,
        LinearWeightMode::Affine { bits, group_size } => json!({
            "group_size": group_size,
            "bits": bits.bits(),
            "mode": "affine"
        }),
    };

    let vision_json = if with_vision {
        json!({
            "model_type": "qwen4_moe_vision",
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 128,
            "num_position_embeddings": 16
        })
    } else {
        Value::Null
    };

    let mut cfg_obj: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": 120,
        "video_token_id": 121,
        "vision_start_token_id": 122,
        "vision_end_token_id": 123,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 128,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "norm_topk_prob": true,
            "hc_count": 4,
            "hc_lowrank": 128,
            "ple_layer_ids": [2],
            "ple_embed_dim": 128,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 11,
            "make_ngram_vocab_size_divisible_by": 4,
            "split_ngram_parts": 2,
            "seed": 42,
            "output_gate_type": "sigmoid",
            "eos_token_id": [15],
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [3, 3, 2],
                "mrope_interleaved": true
            }
        }
    }"#,
    )
    .unwrap();
    if !quant_json.is_null() {
        cfg_obj["quantization"] = quant_json;
    }
    cfg_obj["text_config"]["ple_layer_ids"] = json!(ple_layer_ids);
    cfg_obj["text_config"]["ple_embed_dim"] = json!(ple_embed_dim);
    if let Some(num_experts) = mlp_overrides.num_experts {
        cfg_obj["text_config"]["num_experts"] = json!(num_experts);
    }
    if let Some(top_k) = mlp_overrides.num_experts_per_tok {
        cfg_obj["text_config"]["num_experts_per_tok"] = json!(top_k);
    }
    if let Some(moe_inter) = mlp_overrides.moe_intermediate_size {
        cfg_obj["text_config"]["moe_intermediate_size"] = json!(moe_inter);
    }
    if let Some(shared_inter) = mlp_overrides.shared_expert_intermediate_size {
        cfg_obj["text_config"]["shared_expert_intermediate_size"] = json!(shared_inter);
    }
    if mlp_overrides.bf16_trunk_large_geometry {
        cfg_obj["text_config"]["hidden_size"] = json!(512);
        cfg_obj["text_config"]["num_attention_heads"] = json!(8);
        cfg_obj["text_config"]["num_key_value_heads"] = json!(2);
        cfg_obj["text_config"]["head_dim"] = json!(64);
        cfg_obj["text_config"]["linear_num_key_heads"] = json!(4);
        cfg_obj["text_config"]["linear_num_value_heads"] = json!(8);
        cfg_obj["text_config"]["linear_key_head_dim"] = json!(128);
        cfg_obj["text_config"]["linear_value_head_dim"] = json!(128);
        cfg_obj["text_config"]["hc_lowrank"] = json!(128);
    }
    if !vision_json.is_null() {
        cfg_obj["vision_config"] = vision_json;
    }
    let cfg_str = serde_json::to_string_pretty(&cfg_obj).unwrap();
    fs::write(dir.path().join("config.json"), &cfg_str).expect("write config.json");

    let cfg = Qwen4Config::from_json_str(&cfg_str).unwrap();
    let text = &cfg.text;
    let h = text.hidden_size;
    let hc_count = text.hc_count;
    let hc_hidden = text.hc_hidden_size();
    let hc_lowrank = text.hc_lowrank;
    let pfx = if mlx_one_centered {
        "model."
    } else {
        "model.language_model."
    };

    let mut sb = SafetensorsBuilder::new();

    // Helper: write a norm tensor in BF16 (as `1 + w` for MLX checkpoints or raw
    // zero-centered `w` for HF checkpoints) and return the exact zero-centered
    // `w_cpu` for the CPU reference (`1.0 + w_cpu == stored_one_centered`).
    let push_norm = |sb: &mut SafetensorsBuilder, name: &str, zero_centered: &[f32]| -> Vec<f32> {
        if mlx_one_centered {
            let stored: Vec<f32> = zero_centered.iter().map(|&v| 1.0 + v).collect();
            let dq = sb.push_bf16(name, vec![stored.len()], &stored);
            dq.into_iter().map(|v| v - 1.0).collect()
        } else {
            sb.push_bf16(name, vec![zero_centered.len()], zero_centered)
        }
    };

    // 1. Embeddings & LM head.
    let embed_tokens = sb.push_linear(
        &format!("{pfx}embed_tokens"),
        text.vocab_size,
        h,
        &det_vec(text.vocab_size * h, 10, 0.25),
        mode,
    );
    let lm_head = sb.push_linear(
        "lm_head",
        text.vocab_size,
        h,
        &det_vec(text.vocab_size * h, 20, 0.08),
        mode,
    );

    // 2. Final MixOnly HC mixer (no standalone final_norm).
    let final_hc_norm = push_norm(
        &mut sb,
        &format!("{pfx}hyper_connection_mixer.hc_norm.weight"),
        &det_vec(hc_hidden, 30, 0.1),
    );
    let final_hc_down = sb.push_linear(
        &format!("{pfx}hyper_connection_mixer.input_mix_weight_down"),
        hc_lowrank,
        hc_hidden,
        &det_vec(hc_lowrank * hc_hidden, 31, 0.06),
        mode,
    );
    let final_hc_up = sb.push_linear(
        &format!("{pfx}hyper_connection_mixer.input_mix_weight_up"),
        hc_hidden,
        hc_lowrank,
        &det_vec(hc_hidden * hc_lowrank, 32, 0.06),
        mode,
    );
    let hyper_connection_mixer = HcCpuWeights {
        hc_count,
        hidden_size: h,
        hc_lowrank,
        rms_norm_eps: text.rms_norm_eps,
        hc_norm: final_hc_norm,
        input_mix_up: final_hc_up,
        layout: HcCpuLayout::MixOnly {
            down: final_hc_down,
        },
    };

    // 3. Hybrid decoder layers.
    let mut layers = Vec::with_capacity(text.num_hidden_layers);
    for layer_idx in 0..text.num_hidden_layers {
        let base = 1000 + (layer_idx as u64) * 100;
        let lp = format!("{pfx}layers.{layer_idx}");

        // Optional PLE layer.
        let ple = if text.is_ple_layer(layer_idx) {
            let hash_spec = PleHashSpec::from_config(text, layer_idx).unwrap();
            let table_raw = det_vec(
                hash_spec.padded_vocab_size * hash_spec.ple_head_dim,
                base + 1,
                0.2,
            );
            let ple_quant_bits = mlp_overrides
                .ple_affine_bits
                .or(ple_quantized_q4g64.then_some(QuantBits::Q4));
            let table_dq = if let Some(bits) = ple_quant_bits {
                let ple_mode = LinearWeightMode::Affine {
                    bits,
                    group_size: 64,
                };
                if mlx_one_centered {
                    let mut flat_dq =
                        vec![0.0f32; hash_spec.padded_vocab_size * hash_spec.ple_head_dim];
                    for head_idx in 0..hash_spec.ngram_heads {
                        let rows = hash_spec.head_vocab_sizes[head_idx] as usize;
                        let start = hash_spec.head_offsets[head_idx] as usize;
                        let slice = &table_raw[start * hash_spec.ple_head_dim
                            ..(start + rows) * hash_spec.ple_head_dim];
                        let dq = sb.push_linear(
                            &format!("{lp}.ple.ple_embedding.ngram_embedding.{head_idx}"),
                            rows,
                            hash_spec.ple_head_dim,
                            slice,
                            ple_mode,
                        );
                        flat_dq[start * hash_spec.ple_head_dim
                            ..(start + rows) * hash_spec.ple_head_dim]
                            .copy_from_slice(&dq);
                    }
                    flat_dq
                } else {
                    sb.push_linear(
                        &format!("{lp}.ple.ple_embedding.ngram_embedding"),
                        hash_spec.padded_vocab_size,
                        hash_spec.ple_head_dim,
                        &table_raw,
                        ple_mode,
                    )
                }
            } else if mlx_one_centered {
                let mut flat_dq =
                    vec![0.0f32; hash_spec.padded_vocab_size * hash_spec.ple_head_dim];
                for head_idx in 0..hash_spec.ngram_heads {
                    let rows = hash_spec.head_vocab_sizes[head_idx] as usize;
                    let start = hash_spec.head_offsets[head_idx] as usize;
                    let slice = &table_raw
                        [start * hash_spec.ple_head_dim..(start + rows) * hash_spec.ple_head_dim];
                    let dq = sb.push_bf16(
                        &format!("{lp}.ple.ple_embedding.ngram_embedding.{head_idx}.weight"),
                        vec![rows, hash_spec.ple_head_dim],
                        slice,
                    );
                    flat_dq
                        [start * hash_spec.ple_head_dim..(start + rows) * hash_spec.ple_head_dim]
                        .copy_from_slice(&dq);
                }
                flat_dq
            } else {
                sb.push_bf16(
                    &format!("{lp}.ple.ple_embedding.ngram_embedding.weight"),
                    vec![hash_spec.padded_vocab_size, hash_spec.ple_head_dim],
                    &table_raw,
                )
            };
            let key_proj = sb.push_linear(
                &format!("{lp}.ple.key_proj"),
                hc_hidden,
                text.ple_embed_dim,
                &det_vec(hc_hidden * text.ple_embed_dim, base + 2, 0.06),
                mode,
            );
            let value_proj = sb.push_linear(
                &format!("{lp}.ple.value_proj"),
                h,
                text.ple_embed_dim,
                &det_vec(h * text.ple_embed_dim, base + 3, 0.06),
                mode,
            );
            let norm_key = push_norm(
                &mut sb,
                &format!("{lp}.ple.norm_key.weight"),
                &det_vec(hc_hidden, base + 4, 0.1),
            );
            let norm_query = push_norm(
                &mut sb,
                &format!("{lp}.ple.norm_query.weight"),
                &det_vec(hc_hidden, base + 5, 0.1),
            );
            let norm_conv = push_norm(
                &mut sb,
                &format!("{lp}.ple.norm_conv.weight"),
                &det_vec(hc_hidden, base + 6, 0.1),
            );
            let conv1d_weight = sb.push_bf16(
                &format!("{lp}.ple.conv1d.weight"),
                vec![hc_hidden, 1, text.ple_conv_kernel_size],
                &det_vec(hc_hidden * text.ple_conv_kernel_size, base + 7, 0.12),
            );
            Some(LayerPleCpuBundle {
                hash_spec: hash_spec.clone(),
                table: InMemoryPleTable::new(
                    hash_spec.padded_vocab_size,
                    hash_spec.ple_head_dim,
                    table_dq,
                )
                .unwrap(),
                weights: PleCpuWeights {
                    hc_count,
                    hidden_size: h,
                    ple_embed_dim: text.ple_embed_dim,
                    ple_conv_kernel_size: text.ple_conv_kernel_size,
                    ngram_size: text.ngram_size,
                    rms_norm_eps: text.rms_norm_eps,
                    key_proj,
                    value_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d_weight,
                },
            })
        } else {
            None
        };

        // Attention HC (mix folded/separate across layers or force folded/separate).
        let use_folded_attn = if mlp_overrides.separate_hc_bf16_inject {
            false
        } else {
            folded_hc || (layer_idx % 2 == 1)
        };
        let hc_inject_mode = if mlp_overrides.separate_hc_bf16_inject {
            LinearWeightMode::Bf16
        } else {
            mode
        };
        let attn_hc = push_hc(
            &mut sb,
            &format!("{lp}.attn_hyper_connection"),
            hc_count,
            h,
            hc_lowrank,
            text.rms_norm_eps,
            base + 10,
            use_folded_attn,
            mode,
            hc_inject_mode,
            mlx_one_centered,
        );

        // Attention weights (GDN or QSA).
        let attn = match text.layer_types[layer_idx] {
            qwen4::config::Qwen4LayerType::LinearAttention => {
                let ap = format!("{lp}.linear_attn");
                let conv_dim = text.gdn_conv_dim();
                let val_dim = text.gdn_value_dim();
                let hv = text.linear_num_value_heads;
                let dv = text.linear_value_head_dim;

                let in_proj_qkv = sb.push_linear(
                    &format!("{ap}.in_proj_qkv"),
                    conv_dim,
                    h,
                    &det_vec(conv_dim * h, base + 20, 0.06),
                    mode,
                );
                let in_proj_z = sb.push_linear(
                    &format!("{ap}.in_proj_z"),
                    val_dim,
                    h,
                    &det_vec(val_dim * h, base + 21, 0.06),
                    mode,
                );
                // Small 4-row projections (`in_proj_a`, `in_proj_b`) match real Qwen4 BF16/quantized layouts.
                let in_proj_a = sb.push_linear(
                    &format!("{ap}.in_proj_a"),
                    hv,
                    h,
                    &det_vec(hv * h, base + 22, 0.06),
                    mode,
                );
                let in_proj_b = sb.push_linear(
                    &format!("{ap}.in_proj_b"),
                    hv,
                    h,
                    &det_vec(hv * h, base + 23, 0.06),
                    mode,
                );
                let conv1d_weight = sb.push_bf16(
                    &format!("{ap}.conv1d.weight"),
                    vec![conv_dim, 1, text.linear_conv_kernel_dim],
                    &det_vec(conv_dim * text.linear_conv_kernel_dim, base + 24, 0.12),
                );
                let a_log = sb.push_f32(
                    &format!("{ap}.A_log"),
                    vec![hv],
                    &det_vec(hv, base + 25, 0.3)
                        .into_iter()
                        .map(|v| v - 1.0)
                        .collect::<Vec<_>>(),
                );
                let dt_bias = sb.push_f32(
                    &format!("{ap}.dt_bias"),
                    vec![hv],
                    &det_vec(hv, base + 26, 0.2),
                );
                let norm_weight = sb.push_bf16(
                    &format!("{ap}.norm.weight"),
                    vec![dv],
                    &det_vec(dv, base + 27, 0.15)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect::<Vec<_>>(),
                );
                let out_proj = sb.push_linear(
                    &format!("{ap}.out_proj"),
                    h,
                    val_dim,
                    &det_vec(h * val_dim, base + 28, 0.06),
                    mode,
                );

                LayerAttnCpuWeights::Gdn(GdnCpuWeights {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv1d_weight,
                    a_log,
                    dt_bias,
                    norm_weight,
                    out_proj,
                })
            }
            qwen4::config::Qwen4LayerType::QwenSparseAttention => {
                let ap = format!("{lp}.self_attn");
                let nq = text.num_attention_heads;
                let nkv = text.num_key_value_heads;
                let hd = text.head_dim;
                let idx_cfg = QsaIndexerConfig::from_text_config(text).unwrap();
                let idx_out = (idx_cfg.num_heads + idx_cfg.kv_heads) * idx_cfg.head_dim;

                let q_proj = sb.push_linear(
                    &format!("{ap}.q_proj"),
                    2 * nq * hd,
                    h,
                    &det_vec(2 * nq * hd * h, base + 30, 0.06),
                    mode,
                );
                let k_proj = sb.push_linear(
                    &format!("{ap}.k_proj"),
                    nkv * hd,
                    h,
                    &det_vec(nkv * hd * h, base + 31, 0.06),
                    mode,
                );
                let v_proj = sb.push_linear(
                    &format!("{ap}.v_proj"),
                    nkv * hd,
                    h,
                    &det_vec(nkv * hd * h, base + 32, 0.06),
                    mode,
                );
                let o_proj = sb.push_linear(
                    &format!("{ap}.o_proj"),
                    h,
                    nq * hd,
                    &det_vec(h * nq * hd, base + 33, 0.06),
                    mode,
                );
                let q_norm = push_norm(
                    &mut sb,
                    &format!("{ap}.q_norm.weight"),
                    &det_vec(hd, base + 34, 0.1),
                );
                let k_norm = push_norm(
                    &mut sb,
                    &format!("{ap}.k_norm.weight"),
                    &det_vec(hd, base + 35, 0.1),
                );
                let index_qk_proj = sb.push_linear(
                    &format!("{ap}.indexer.index_qk_proj"),
                    idx_out,
                    h,
                    &det_vec(idx_out * h, base + 36, 0.08),
                    mode,
                );
                let q_layernorm = push_norm(
                    &mut sb,
                    &format!("{ap}.indexer.q_layernorm.weight"),
                    &det_vec(idx_cfg.head_dim, base + 37, 0.1),
                );
                let k_layernorm = push_norm(
                    &mut sb,
                    &format!("{ap}.indexer.k_layernorm.weight"),
                    &det_vec(idx_cfg.head_dim, base + 38, 0.1),
                );

                LayerAttnCpuWeights::Qsa(QsaAttnCpuWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    indexer: QsaIndexerCpuWeights {
                        config: idx_cfg,
                        hidden_size: h,
                        index_qk_proj,
                        q_layernorm,
                        k_layernorm,
                    },
                })
            }
        };

        // MLP HC.
        let mlp_hc = push_hc(
            &mut sb,
            &format!("{lp}.mlp_hyper_connection"),
            hc_count,
            h,
            hc_lowrank,
            text.rms_norm_eps,
            base + 40,
            folded_hc,
            mode,
            hc_inject_mode,
            mlx_one_centered,
        );

        // MoE + shared expert.
        let mp = format!("{lp}.mlp");
        let e = text.num_experts;
        let inter = text.moe_intermediate_size;
        let shared_inter = text.shared_expert_intermediate_size;
        let expert_mode = mlp_overrides.routed_expert_mode.unwrap_or(mode);

        // Keep router logits cleanly separated in BF16 unless overridden to test Q8G64 router.
        let router_gate = match mlp_overrides.router_and_shared_gate_mode {
            Some(rg_mode) => sb.push_linear(
                &format!("{mp}.gate"),
                e,
                h,
                &det_vec(e * h, base + 50, 0.25),
                rg_mode,
            ),
            None => sb.push_bf16(
                &format!("{mp}.gate.weight"),
                vec![e, h],
                &det_vec(e * h, base + 50, 0.25),
            ),
        };

        let gate_raw = det_vec(e * inter * h, base + 51, 0.06);
        let up_raw = det_vec(e * inter * h, base + 52, 0.06);
        let down_raw = det_vec(e * h * inter, base + 53, 0.06);

        let scale_dtype = mlp_overrides.routed_scale_dtype.unwrap_or("BF16");
        let (gate_dq, up_dq, down_dq) = match moe_kind {
            MoeStorageKind::SwitchMlp => {
                let g = sb.push_stacked_linear_with_scale_dtype(
                    &format!("{mp}.switch_mlp.gate_proj"),
                    e,
                    inter,
                    h,
                    &gate_raw,
                    expert_mode,
                    scale_dtype,
                );
                let u = sb.push_stacked_linear_with_scale_dtype(
                    &format!("{mp}.switch_mlp.up_proj"),
                    e,
                    inter,
                    h,
                    &up_raw,
                    expert_mode,
                    scale_dtype,
                );
                let d = sb.push_stacked_linear_with_scale_dtype(
                    &format!("{mp}.switch_mlp.down_proj"),
                    e,
                    h,
                    inter,
                    &down_raw,
                    expert_mode,
                    scale_dtype,
                );
                (g, u, d)
            }
            MoeStorageKind::FusedGateUp => {
                let mut fused_raw = Vec::with_capacity(e * 2 * inter * h);
                for exp in 0..e {
                    fused_raw.extend_from_slice(&gate_raw[exp * inter * h..(exp + 1) * inter * h]);
                    fused_raw.extend_from_slice(&up_raw[exp * inter * h..(exp + 1) * inter * h]);
                }
                let fused_dq = sb.push_stacked_linear_with_scale_dtype(
                    &format!("{mp}.experts.gate_up_proj"),
                    e,
                    2 * inter,
                    h,
                    &fused_raw,
                    expert_mode,
                    scale_dtype,
                );
                let mut g = Vec::with_capacity(e * inter * h);
                let mut u = Vec::with_capacity(e * inter * h);
                for exp in 0..e {
                    let b_off = exp * 2 * inter * h;
                    g.extend_from_slice(&fused_dq[b_off..b_off + inter * h]);
                    u.extend_from_slice(&fused_dq[b_off + inter * h..b_off + 2 * inter * h]);
                }
                let d = sb.push_stacked_linear_with_scale_dtype(
                    &format!("{mp}.experts.down_proj"),
                    e,
                    h,
                    inter,
                    &down_raw,
                    expert_mode,
                    scale_dtype,
                );
                (g, u, d)
            }
            MoeStorageKind::PerExpert => {
                let mut g = Vec::with_capacity(e * inter * h);
                let mut u = Vec::with_capacity(e * inter * h);
                let mut d = Vec::with_capacity(e * h * inter);
                for exp in 0..e {
                    let g_exp = sb.push_linear_with_scale_dtype(
                        &format!("{mp}.experts.{exp}.gate_proj"),
                        inter,
                        h,
                        &gate_raw[exp * inter * h..(exp + 1) * inter * h],
                        expert_mode,
                        scale_dtype,
                    );
                    let u_exp = sb.push_linear_with_scale_dtype(
                        &format!("{mp}.experts.{exp}.up_proj"),
                        inter,
                        h,
                        &up_raw[exp * inter * h..(exp + 1) * inter * h],
                        expert_mode,
                        scale_dtype,
                    );
                    let d_exp = sb.push_linear_with_scale_dtype(
                        &format!("{mp}.experts.{exp}.down_proj"),
                        h,
                        inter,
                        &down_raw[exp * h * inter..(exp + 1) * h * inter],
                        expert_mode,
                        scale_dtype,
                    );
                    g.extend_from_slice(&g_exp);
                    u.extend_from_slice(&u_exp);
                    d.extend_from_slice(&d_exp);
                }
                (g, u, d)
            }
        };

        let mut experts = Vec::with_capacity(e);
        for exp in 0..e {
            experts.push(SwigluCpuWeights {
                gate_proj: gate_dq[exp * inter * h..(exp + 1) * inter * h].to_vec(),
                up_proj: up_dq[exp * inter * h..(exp + 1) * inter * h].to_vec(),
                down_proj: down_dq[exp * h * inter..(exp + 1) * h * inter].to_vec(),
            });
        }

        let shared_gate_proj = sb.push_linear(
            &format!("{mp}.shared_expert.gate_proj"),
            shared_inter,
            h,
            &det_vec(shared_inter * h, base + 54, 0.06),
            mode,
        );
        let shared_up_proj = sb.push_linear(
            &format!("{mp}.shared_expert.up_proj"),
            shared_inter,
            h,
            &det_vec(shared_inter * h, base + 55, 0.06),
            mode,
        );
        let shared_down_proj = sb.push_linear(
            &format!("{mp}.shared_expert.down_proj"),
            h,
            shared_inter,
            &det_vec(h * shared_inter, base + 56, 0.06),
            mode,
        );
        let shared_expert_gate = match mlp_overrides
            .shared_expert_gate_mode
            .or(mlp_overrides.router_and_shared_gate_mode)
        {
            Some(sg_mode) => sb.push_linear(
                &format!("{mp}.shared_expert_gate"),
                1,
                h,
                &det_vec(h, base + 57, 0.15),
                sg_mode,
            ),
            None => sb.push_bf16(
                &format!("{mp}.shared_expert_gate.weight"),
                vec![1, h],
                &det_vec(h, base + 57, 0.15),
            ),
        };

        layers.push(Qwen4LayerCpuWeights {
            ple,
            attn_hc,
            attn,
            mlp_hc,
            mlp: MoeCpuWeights {
                router_gate,
                experts,
                shared_expert: SwigluCpuWeights {
                    gate_proj: shared_gate_proj,
                    up_proj: shared_up_proj,
                    down_proj: shared_down_proj,
                },
                shared_expert_gate,
            },
        });
    }

    // 4. Optional synthetic ViT vision tower.
    let vision_cpu = if let Some(vcfg) = cfg.vision.clone() {
        let vp = "model.visual.";
        let vh = vcfg.hidden_size;
        let vi = vcfg.intermediate_size;
        let patch_dim = vcfg.patch_dim().unwrap();
        let merge_area = vcfg.spatial_merge_size * vcfg.spatial_merge_size;
        let merger_w = merge_area * vh;

        let patch_weight = sb.push_bf16(
            &format!("{vp}patch_embed.proj.weight"),
            vec![vh, patch_dim],
            &det_vec(vh * patch_dim, 9001, 0.08),
        );
        let patch_bias = sb.push_bf16(
            &format!("{vp}patch_embed.proj.bias"),
            vec![vh],
            &det_vec(vh, 9002, 0.05),
        );
        let pos_embed = sb.push_bf16(
            &format!("{vp}pos_embed.weight"),
            vec![vcfg.num_position_embeddings, vh],
            &det_vec(vcfg.num_position_embeddings * vh, 9003, 0.1),
        );

        let mut blocks = Vec::with_capacity(vcfg.depth);
        for b_idx in 0..vcfg.depth {
            let bp = format!("{vp}blocks.{b_idx}");
            let seed = 9100 + (b_idx as u64) * 30;
            let norm1_weight = sb.push_bf16(
                &format!("{bp}.norm1.weight"),
                vec![vh],
                &det_vec(vh, seed + 1, 0.1)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            );
            let norm1_bias = sb.push_bf16(
                &format!("{bp}.norm1.bias"),
                vec![vh],
                &det_vec(vh, seed + 2, 0.05),
            );
            let qkv_weight = sb.push_bf16(
                &format!("{bp}.attn.qkv.weight"),
                vec![3 * vh, vh],
                &det_vec(3 * vh * vh, seed + 3, 0.08),
            );
            let qkv_bias = sb.push_bf16(
                &format!("{bp}.attn.qkv.bias"),
                vec![3 * vh],
                &det_vec(3 * vh, seed + 4, 0.05),
            );
            let proj_weight = sb.push_bf16(
                &format!("{bp}.attn.proj.weight"),
                vec![vh, vh],
                &det_vec(vh * vh, seed + 5, 0.08),
            );
            let proj_bias = sb.push_bf16(
                &format!("{bp}.attn.proj.bias"),
                vec![vh],
                &det_vec(vh, seed + 6, 0.05),
            );
            let norm2_weight = sb.push_bf16(
                &format!("{bp}.norm2.weight"),
                vec![vh],
                &det_vec(vh, seed + 7, 0.1)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            );
            let norm2_bias = sb.push_bf16(
                &format!("{bp}.norm2.bias"),
                vec![vh],
                &det_vec(vh, seed + 8, 0.05),
            );
            let fc1_weight = sb.push_bf16(
                &format!("{bp}.mlp.linear_fc1.weight"),
                vec![vi, vh],
                &det_vec(vi * vh, seed + 9, 0.08),
            );
            let fc1_bias = sb.push_bf16(
                &format!("{bp}.mlp.linear_fc1.bias"),
                vec![vi],
                &det_vec(vi, seed + 10, 0.05),
            );
            let fc2_weight = sb.push_bf16(
                &format!("{bp}.mlp.linear_fc2.weight"),
                vec![vh, vi],
                &det_vec(vh * vi, seed + 11, 0.08),
            );
            let fc2_bias = sb.push_bf16(
                &format!("{bp}.mlp.linear_fc2.bias"),
                vec![vh],
                &det_vec(vh, seed + 12, 0.05),
            );
            blocks.push(VisionBlockCpuWeights {
                norm1_weight,
                norm1_bias,
                qkv_weight,
                qkv_bias,
                proj_weight,
                proj_bias,
                norm2_weight,
                norm2_bias,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
            });
        }

        let merger_norm_weight = sb.push_bf16(
            &format!("{vp}merger.norm.weight"),
            vec![vh],
            &det_vec(vh, 9501, 0.1)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        let merger_norm_bias = sb.push_bf16(
            &format!("{vp}merger.norm.bias"),
            vec![vh],
            &det_vec(vh, 9502, 0.05),
        );
        let merger_fc1_weight = sb.push_bf16(
            &format!("{vp}merger.linear_fc1.weight"),
            vec![merger_w, merger_w],
            &det_vec(merger_w * merger_w, 9503, 0.06),
        );
        let merger_fc1_bias = sb.push_bf16(
            &format!("{vp}merger.linear_fc1.bias"),
            vec![merger_w],
            &det_vec(merger_w, 9504, 0.05),
        );
        let merger_fc2_weight = sb.push_bf16(
            &format!("{vp}merger.linear_fc2.weight"),
            vec![vcfg.out_hidden_size, merger_w],
            &det_vec(vcfg.out_hidden_size * merger_w, 9505, 0.06),
        );
        let merger_fc2_bias = sb.push_bf16(
            &format!("{vp}merger.linear_fc2.bias"),
            vec![vcfg.out_hidden_size],
            &det_vec(vcfg.out_hidden_size, 9506, 0.05),
        );

        Some(Qwen4VisionCpuWeights {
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
    } else {
        None
    };

    sb.write_with_layout(
        &dir.path().join("model.safetensors"),
        data_base_mod16,
        tensor_align,
    );

    let cpu_model = Qwen4CpuModel {
        config: cfg.text,
        embed_tokens,
        layers,
        hyper_connection_mixer,
        lm_head,
    };

    SyntheticFixture {
        dir,
        cpu_model,
        vision_cfg: cfg.vision,
        vision_cpu,
    }
}

#[allow(clippy::too_many_arguments)]
fn push_hc(
    sb: &mut SafetensorsBuilder,
    prefix: &str,
    hc_count: usize,
    hidden_size: usize,
    hc_lowrank: usize,
    rms_norm_eps: f32,
    seed: u64,
    folded: bool,
    mode: LinearWeightMode,
    inject_mode: LinearWeightMode,
    mlx_one_centered: bool,
) -> HcCpuWeights {
    let hc_hidden = hc_count * hidden_size;
    let raw_hc_norm = det_vec(hc_hidden, seed + 1, 0.1);
    let hc_norm = if mlx_one_centered {
        let stored: Vec<f32> = raw_hc_norm.iter().map(|&v| 1.0 + v).collect();
        sb.push_bf16(
            &format!("{prefix}.hc_norm.weight"),
            vec![hc_hidden],
            &stored,
        )
        .into_iter()
        .map(|v| v - 1.0)
        .collect()
    } else {
        sb.push_bf16(
            &format!("{prefix}.hc_norm.weight"),
            vec![hc_hidden],
            &raw_hc_norm,
        )
    };
    let input_mix_up = sb.push_linear(
        &format!("{prefix}.input_mix_weight_up"),
        hc_hidden,
        hc_lowrank,
        &det_vec(hc_hidden * hc_lowrank, seed + 2, 0.06),
        mode,
    );
    let layout = if folded {
        let down_and_inject = sb.push_linear(
            &format!("{prefix}.input_mix_weight_down"),
            hc_lowrank + hc_count,
            hc_hidden,
            &det_vec((hc_lowrank + hc_count) * hc_hidden, seed + 3, 0.06),
            mode,
        );
        HcCpuLayout::Folded { down_and_inject }
    } else {
        let down = sb.push_linear(
            &format!("{prefix}.input_mix_weight_down"),
            hc_lowrank,
            hc_hidden,
            &det_vec(hc_lowrank * hc_hidden, seed + 3, 0.06),
            mode,
        );
        let inject = sb.push_linear(
            &format!("{prefix}.block_inject_weight"),
            hc_count,
            hc_hidden,
            &det_vec(hc_count * hc_hidden, seed + 4, 0.06),
            inject_mode,
        );
        HcCpuLayout::Separate { down, inject }
    };
    HcCpuWeights {
        hc_count,
        hidden_size,
        hc_lowrank,
        rms_norm_eps,
        hc_norm,
        input_mix_up,
        layout,
    }
}

#[cfg(feature = "device-tests")]
fn min_row_cosine(a: &[f32], b: &[f32], vocab_size: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_multiple_of(vocab_size));
    let mut min_cos = 1.0f64;
    for (ra, rb) in a.chunks_exact(vocab_size).zip(b.chunks_exact(vocab_size)) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        min_cos = min_cos.min(cos);
    }
    min_cos
}

// ---------------------------------------------------------------------------
// Device-free fixture smoke test (runs under `--no-default-features`)
// ---------------------------------------------------------------------------

#[test]
fn synthetic_checkpoint_builder_round_trips_cpu_oracle() {
    let fixture = build_synthetic_checkpoint(
        "cpu_smoke",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let weights = qwen4::Qwen4Weights::open(fixture.dir.path()).expect("open synthetic weights");
    assert_eq!(
        weights.norm_weight_centering(),
        qwen4::NormWeightCentering::ZeroCentered
    );
    assert!(weights.gpu_weight_bytes() > 0);
    assert!(weights.ple_disk_bytes() > 0);

    let mut cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let logits = fixture
        .cpu_model
        .forward(&[3, 15, 7, 22, 9, 41], None, &mut cache)
        .unwrap();
    assert_eq!(logits.len(), 6 * fixture.cpu_model.config.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// Metal GPU vs CPU FP64/FP32 Parity Tests
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn bf16_end_to_end_dense_sparse_and_kv_formats_parity() {
    let fixture = build_synthetic_checkpoint(
        "bf16_dense_sparse",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;

    // Dense (`seq_len = 6 <= budget 8`) followed by sparse 18-token prefill
    // (`seq_len = 24 > budget 8`, 6 complete blocks vs topk 2, AND `rows = 18 > 16`
    // exercising `conv1d_silu_prefill` + 3-bucket MoE GEMM).
    let tokens_dense: Vec<u32> = vec![3, 15, 7, 22, 9, 41];
    let tokens_sparse: Vec<u32> = vec![
        5, 11, 19, 27, 15, 4, 33, 61, 8, 12, 44, 52, 71, 90, 14, 29, 83, 101,
    ];

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_dense = fixture
        .cpu_model
        .forward(&tokens_dense, None, &mut cpu_cache)
        .unwrap();
    let cpu_sparse = fixture
        .cpu_model
        .forward(&tokens_sparse, None, &mut cpu_cache)
        .unwrap();

    for (kv_format, min_cos_req) in [
        (KvFormat::Fp32, 0.9999f64),
        (KvFormat::Bf16, 0.9999f64),
        (KvFormat::Int8, 0.9990f64),
    ] {
        let mut model = Qwen4Model::open(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(kv_format)
                .with_load_vision(false),
        )
        .expect("open BF16 Qwen4Model");

        let res = model.resident_bytes();
        assert!(res.gpu_weight_bytes > 0);
        assert!(res.ple_disk_bytes > 0);
        assert_eq!(res.gpu_total(), res.gpu_weight_bytes + res.scratch_bytes);

        let mut sess = model.create_session(64).unwrap();
        let gpu_dense = model
            .forward_prefill(&mut sess, &tokens_dense, None, None)
            .unwrap();
        let cos_dense = min_row_cosine(&cpu_dense, &gpu_dense, vocab);
        let (diff_dense, argmax_dense) = compare_logits(&cpu_dense, &gpu_dense, vocab);
        assert!(
            cos_dense >= min_cos_req,
            "BF16/{kv_format:?} dense cosine {cos_dense} < {min_cos_req} (max_diff={diff_dense})"
        );
        assert!(
            argmax_dense,
            "BF16/{kv_format:?} dense argmax mismatch (cos={cos_dense}, max_diff={diff_dense})"
        );

        let gpu_sparse = model
            .forward_prefill(&mut sess, &tokens_sparse, None, None)
            .unwrap();
        let cos_sparse = min_row_cosine(&cpu_sparse, &gpu_sparse, vocab);
        let (diff_sparse, argmax_sparse) = compare_logits(&cpu_sparse, &gpu_sparse, vocab);
        assert!(
            cos_sparse >= min_cos_req,
            "BF16/{kv_format:?} sparse cosine {cos_sparse} < {min_cos_req} (max_diff={diff_sparse})"
        );
        assert!(
            argmax_sparse,
            "BF16/{kv_format:?} sparse argmax mismatch (cos={cos_sparse}, max_diff={diff_sparse})"
        );

        // Verify `forward_prefill_last` matches the final row of `forward_prefill`.
        // Note `rows = 1` uses the decode GEMV schedule while `rows > 1` uses
        // the block/MMA schedule, so BF16/F16 staging rounds at ~1e-3.
        let mut sess_last = model.create_session(64).unwrap();
        let last_logits = model
            .forward_prefill_last(&mut sess_last, &tokens_dense, None, None)
            .unwrap();
        let expected_last = &gpu_dense[(tokens_dense.len() - 1) * vocab..];
        let last_cos = min_row_cosine(expected_last, &last_logits, vocab);
        let (last_diff, last_argmax) = compare_logits(expected_last, &last_logits, vocab);
        assert!(
            last_cos >= 0.9999 && last_diff < 5e-3 && last_argmax,
            "forward_prefill_last diverged: cos={last_cos}, max_diff={last_diff}, argmax={last_argmax}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn q4g64_stacked_weights_end_to_end_parity() {
    let fixture = build_synthetic_checkpoint(
        "q4g64_stacked",
        LinearWeightMode::Affine {
            bits: QuantBits::Q4,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;
    let prompt: Vec<u32> = vec![1, 9, 15, 24, 37, 48, 59, 63, 72, 85, 91, 102, 11, 29];

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_logits = fixture
        .cpu_model
        .forward(&prompt, None, &mut cpu_cache)
        .unwrap();

    for act_fmt in [ActivationFormat::Bf16, ActivationFormat::Auto] {
        let mut model = Qwen4Model::open(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(KvFormat::Fp32)
                .with_activation_format(act_fmt)
                .with_load_vision(false),
        )
        .expect("open Q4G64 Qwen4Model");
        let mut sess = model.create_session(64).unwrap();
        let gpu_logits = model
            .forward_prefill(&mut sess, &prompt, None, None)
            .unwrap();

        let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
        let (max_diff, argmax_ok) = compare_logits(&cpu_logits, &gpu_logits, vocab);
        assert!(
            cos >= 0.9999,
            "Q4G64/{act_fmt:?} cosine {cos} < 0.9999 (max_diff={max_diff})"
        );
        assert!(
            argmax_ok,
            "Q4G64/{act_fmt:?} argmax mismatch (cos={cos}, max_diff={max_diff})"
        );
        let mut cpu_step = cpu_cache.clone();
        let cpu_dec1 = fixture
            .cpu_model
            .forward(&[44], None, &mut cpu_step)
            .unwrap();
        let mut sess_b = model.create_session(64).unwrap();
        let _ = model
            .forward_prefill(&mut sess_b, &prompt[..8], None, None)
            .unwrap();
        let mut cpu_b = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
        let _ = fixture
            .cpu_model
            .forward(&prompt[..8], None, &mut cpu_b)
            .unwrap();
        let cpu_dec_b = fixture.cpu_model.forward(&[77], None, &mut cpu_b).unwrap();

        // Single-lane M=1 decode parity on Q4G64 (covers `hc_mxu_g64_r1`).
        let mut sess_single = model.create_session(64).unwrap();
        let _ = model
            .forward_prefill(&mut sess_single, &prompt, None, None)
            .unwrap();
        let gpu_dec1 = model.forward_decode(&mut sess_single, 44, None).unwrap();
        let cos_d1 = min_row_cosine(&cpu_dec1, &gpu_dec1, vocab);
        assert!(
            cos_d1 >= 0.9999,
            "Q4G64/{act_fmt:?} M=1 decode cos {cos_d1}"
        );

        // Multi-lane c=2 batched decode parity on Q4G64 (covers `Fast Path A2`).
        let mut batch_sessions = [&mut sess, &mut sess_b];
        let gpu_batch = model
            .forward_decode_batch(&mut batch_sessions, &[44, 77], None)
            .unwrap();
        let mut cpu_batch = Vec::with_capacity(2 * vocab);
        cpu_batch.extend_from_slice(&cpu_dec1);
        cpu_batch.extend_from_slice(&cpu_dec_b);
        let cos_b2 = min_row_cosine(&cpu_batch, &gpu_batch, vocab);
        assert!(
            cos_b2 >= 0.9999,
            "Q4G64/{act_fmt:?} c=2 batch decode cos {cos_b2}"
        );

        // Prefill > 16 rows (`24` tokens) to actually exercise W4A8 MXU / MoE paths when `act_fmt == Auto`.
        let prompt_24: Vec<u32> = (0..24).map(|i| ((i * 11 + 5) % vocab) as u32).collect();
        let mut cpu_24 = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
        let cpu_logits_24 = fixture
            .cpu_model
            .forward(&prompt_24, None, &mut cpu_24)
            .unwrap();
        let mut sess_24 = model.create_session(64).unwrap();
        let gpu_logits_24 = model
            .forward_prefill(&mut sess_24, &prompt_24, None, None)
            .unwrap();
        let cos_24 = min_row_cosine(&cpu_logits_24, &gpu_logits_24, vocab);
        let (max_diff_24, argmax_24) = compare_logits(&cpu_logits_24, &gpu_logits_24, vocab);
        let min_cos = if act_fmt == ActivationFormat::Auto {
            0.995
        } else {
            0.9999
        };
        assert!(
            cos_24 >= min_cos,
            "Q4G64/{act_fmt:?} 24-row prefill cosine {cos_24} < {min_cos} (max_diff={max_diff_24}, argmax_ok={argmax_24})"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn q8g128_expanded_to_g64_fused_moe_and_folded_hc_parity() {
    let fixture = build_synthetic_checkpoint(
        "q8g128_fused_folded",
        LinearWeightMode::Affine {
            bits: QuantBits::Q8,
            group_size: 128,
        },
        MoeStorageKind::FusedGateUp,
        true,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;
    let prompt: Vec<u32> = vec![4, 17, 15, 31, 46, 58, 69, 81, 93, 105, 114, 12, 25, 38];

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_logits = fixture
        .cpu_model
        .forward(&prompt, None, &mut cpu_cache)
        .unwrap();

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_load_vision(false),
    )
    .expect("open Q8G128 Qwen4Model");
    let mut sess = model.create_session(64).unwrap();
    let gpu_logits = model
        .forward_prefill(&mut sess, &prompt, None, None)
        .unwrap();

    let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
    let (max_diff, argmax_ok) = compare_logits(&cpu_logits, &gpu_logits, vocab);
    assert!(
        cos >= 0.9995,
        "Q8G128->G64 cosine {cos} < 0.9995 (max_diff={max_diff})"
    );
    assert!(
        argmax_ok,
        "Q8G128->G64 argmax mismatch (cos={cos}, max_diff={max_diff})"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn prefill_vs_step_decode_and_prefix_snapshot_restore_equivalence() {
    let fixture = build_synthetic_checkpoint(
        "snapshot_restore",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;
    // 14 tokens: prefix 9 (crosses 2 complete blocks) + 5 decode tokens (enters sparse regime at tok 12).
    let full_tokens: Vec<u32> = vec![2, 14, 15, 21, 35, 42, 53, 64, 75, 86, 97, 108, 19, 31];
    let split = 9;

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_full = fixture
        .cpu_model
        .forward(&full_tokens, None, &mut cpu_cache)
        .unwrap();

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_load_vision(false),
    )
    .expect("open Qwen4Model");

    // 1. Full prefill in one call.
    let mut sess_prefill = model.create_session(64).unwrap();
    let gpu_prefill = model
        .forward_prefill(&mut sess_prefill, &full_tokens, None, None)
        .unwrap();

    // 2. Step-by-step decode from scratch.
    let mut sess_step = model.create_session(64).unwrap();
    let mut gpu_step = Vec::with_capacity(full_tokens.len() * vocab);
    for &tok in &full_tokens {
        let row = model.forward_decode(&mut sess_step, tok, None).unwrap();
        gpu_step.extend_from_slice(&row);
    }
    let cos_pf_step = min_row_cosine(&gpu_prefill, &gpu_step, vocab);
    let (diff_pf_step, argmax_pf_step) = compare_logits(&gpu_prefill, &gpu_step, vocab);
    assert!(
        cos_pf_step >= 0.9999 && argmax_pf_step,
        "prefill vs step decode diverged: cos={cos_pf_step}, max_diff={diff_pf_step}"
    );

    // 3. Prefill prefix -> snapshot -> binary codec round-trip -> restore into fresh session -> decode tail.
    let mut sess_prefix = model.create_session(64).unwrap();
    let _ = model
        .forward_prefill(&mut sess_prefix, &full_tokens[..split], None, None)
        .unwrap();
    let snap = sess_prefix.snapshot().unwrap();
    assert_eq!(snap.seq_len, split);
    let raw_bytes = snap.to_bytes();
    let decoded_snap = Qwen4SessionSnapshot::from_bytes(&raw_bytes).unwrap();
    assert_eq!(decoded_snap, snap);

    // Continue original session directly.
    let mut direct_tail = Vec::new();
    for &tok in &full_tokens[split..] {
        direct_tail.extend_from_slice(&model.forward_decode(&mut sess_prefix, tok, None).unwrap());
    }

    // Restore into a brand-new session and continue.
    let mut sess_restored = model.create_session(64).unwrap();
    sess_restored.restore(&decoded_snap).unwrap();
    assert_eq!(sess_restored.seq_len(), split);
    let mut restored_tail = Vec::new();
    for &tok in &full_tokens[split..] {
        restored_tail
            .extend_from_slice(&model.forward_decode(&mut sess_restored, tok, None).unwrap());
    }

    let (restore_diff, restore_argmax) = compare_logits(&direct_tail, &restored_tail, vocab);
    assert!(
        restore_diff < 1e-4 && restore_argmax,
        "snapshot/restore continuation diverged: max_diff={restore_diff}"
    );
    let cos_cpu = min_row_cosine(&cpu_full[split * vocab..], &restored_tail, vocab);
    assert!(
        cos_cpu >= 0.9999,
        "restored tail vs CPU oracle cosine {cos_cpu} < 0.9999"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn batched_decode_c2_parity_vs_single_lane_cpu() {
    let fixture = build_synthetic_checkpoint(
        "batch_c2",
        LinearWeightMode::Affine {
            bits: QuantBits::Q4,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;

    // Lane 0 stays in dense QSA regime (len 5..8); Lane 1 runs in sparse QSA regime (len 13..16).
    let prefix0: Vec<u32> = vec![3, 15, 22, 41, 67];
    let prefix1: Vec<u32> = vec![9, 18, 27, 36, 45, 54, 15, 72, 81, 90, 99, 108, 117];
    let steps0: Vec<u32> = vec![12, 34, 56];
    let steps1: Vec<u32> = vec![78, 91, 23];

    // Independent CPU reference caches.
    let mut cpu0 = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let mut cpu1 = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let _ = fixture
        .cpu_model
        .forward(&prefix0, None, &mut cpu0)
        .unwrap();
    let _ = fixture
        .cpu_model
        .forward(&prefix1, None, &mut cpu1)
        .unwrap();

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_load_vision(false),
    )
    .expect("open Qwen4Model");
    let mut s0 = model.create_session(64).unwrap();
    let mut s1 = model.create_session(64).unwrap();
    let _ = model
        .forward_prefill(&mut s0, &prefix0, None, None)
        .unwrap();
    let _ = model
        .forward_prefill(&mut s1, &prefix1, None, None)
        .unwrap();

    for step in 0..steps0.len() {
        let ref0 = fixture
            .cpu_model
            .forward(&[steps0[step]], None, &mut cpu0)
            .unwrap();
        let ref1 = fixture
            .cpu_model
            .forward(&[steps1[step]], None, &mut cpu1)
            .unwrap();

        let batch_logits = model
            .forward_decode_batch(&mut [&mut s0, &mut s1], &[steps0[step], steps1[step]], None)
            .unwrap();
        assert_eq!(batch_logits.len(), 2 * vocab);

        let gpu0 = &batch_logits[0..vocab];
        let gpu1 = &batch_logits[vocab..2 * vocab];

        let cos0 = min_row_cosine(&ref0, gpu0, vocab);
        let cos1 = min_row_cosine(&ref1, gpu1, vocab);
        let (diff0, ok0) = compare_logits(&ref0, gpu0, vocab);
        let (diff1, ok1) = compare_logits(&ref1, gpu1, vocab);

        assert!(
            cos0 >= 0.9999 && ok0,
            "step {step} lane 0 parity failed: cos={cos0}, diff={diff0}, argmax={ok0}"
        );
        assert!(
            cos1 >= 0.9999 && ok1,
            "step {step} lane 1 parity failed: cos={cos1}, diff={diff1}, argmax={ok1}"
        );
    }
    assert_eq!(s0.seq_len(), prefix0.len() + steps0.len());
    assert_eq!(s1.seq_len(), prefix1.len() + steps1.len());
}

#[cfg(feature = "device-tests")]
#[test]
fn vision_token_injection_forward_smoke_and_parity() {
    let fixture = build_synthetic_checkpoint(
        "vision_inject",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        true,
    );
    let vocab = fixture.cpu_model.config.vocab_size;
    let vision_cpu = fixture.vision_cpu.as_ref().expect("vision CPU weights");
    let vcfg = fixture.vision_cfg.as_ref().expect("vision config");

    // 1 image grid: t=1, h=4, w=4 -> 16 patch rows -> 4 merged visual tokens (`out_hidden_size = 128`).
    let grid = VisionGrid::new(1, 4, 4, vcfg.spatial_merge_size).unwrap();
    let patch_dim = vcfg.patch_dim().unwrap();
    let patches = det_vec(grid.patch_rows() * patch_dim, 7777, 0.5);

    let cpu_vis_embs = vision_forward_cpu(vcfg, vision_cpu, &patches, &[grid]).unwrap();

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(true),
    )
    .expect("open multimodal Qwen4Model");
    assert!(model.vision().is_some());

    let gpu_vis_embs = model.encode_vision_patches(&patches, &[grid]).unwrap();
    let vis_cos = min_row_cosine(&cpu_vis_embs, &gpu_vis_embs, vcfg.out_hidden_size);
    assert!(vis_cos >= 0.9999, "vision tower cosine {vis_cos} < 0.9999");

    // Prompt: [BOS, <|vision_start|>, <img0>, <img1>, <img2>, <img3>, <|vision_end|>, text0, text1]
    let img_tok = model.config().image_token_id;
    let vs_tok = model.config().vision_start_token_id;
    let ve_tok = model.config().vision_end_token_id;
    let input_ids = vec![
        1, vs_tok, img_tok, img_tok, img_tok, img_tok, ve_tok, 17, 42,
    ];
    let positions: Vec<[i32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 3, 2],
        [2, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
        [6, 6, 6],
    ];
    let vis_indices = [2usize, 3, 4, 5];

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_logits = fixture
        .cpu_model
        .forward_with_vision_embeddings(
            &input_ids,
            Some(&positions),
            Some((&vis_indices, &cpu_vis_embs)),
            &mut cpu_cache,
        )
        .unwrap();

    let mut sess_isolated = model.create_session(64).unwrap();
    let gpu_logits_from_cpu_vis = model
        .forward_prefill(
            &mut sess_isolated,
            &input_ids,
            Some(&positions),
            Some(VisionInjection {
                token_indices: &vis_indices,
                embeddings: &cpu_vis_embs,
            }),
        )
        .unwrap();
    let cos_iso = min_row_cosine(&cpu_logits, &gpu_logits_from_cpu_vis, vocab);
    let (diff_iso, ok_iso) = compare_logits(&cpu_logits, &gpu_logits_from_cpu_vis, vocab);
    assert!(
        cos_iso >= 0.9999 && ok_iso,
        "isolated vision injection + 3D MRoPE parity failed: cos={cos_iso}, max_diff={diff_iso}, argmax={ok_iso}"
    );

    let mut sess = model.create_session(64).unwrap();
    let gpu_logits = model
        .forward_prefill(
            &mut sess,
            &input_ids,
            Some(&positions),
            Some(VisionInjection {
                token_indices: &vis_indices,
                embeddings: &gpu_vis_embs,
            }),
        )
        .unwrap();

    let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
    let (max_diff, argmax_ok) = compare_logits(&cpu_logits, &gpu_logits, vocab);
    assert!(
        cos >= 0.9995 && argmax_ok,
        "multimodal end-to-end ViT+LM parity failed: cos={cos}, max_diff={max_diff}, argmax={argmax_ok}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn negative_controls_reject_invalid_inputs_and_snapshots() {
    let fixture = build_synthetic_checkpoint(
        "neg_controls",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_load_vision(false),
    )
    .expect("open Qwen4Model");

    // 1. Out-of-bounds context size rejected.
    assert!(model.create_session(0).is_err());
    assert!(model.create_session(9999).is_err());

    let mut sess = model.create_session(8).unwrap();
    // 2. Empty input_ids, OOB token ID, context overflow, mismatched positions, OOB vision index.
    assert!(model.forward_prefill(&mut sess, &[], None, None).is_err());
    assert!(model
        .forward_prefill(&mut sess, &[999], None, None)
        .is_err());
    assert!(model
        .forward_prefill(&mut sess, &[1, 2, 3, 4, 5, 6, 7, 8, 9], None, None)
        .is_err());
    assert!(model
        .forward_prefill(&mut sess, &[1, 2], Some(&[[0, 0, 0]]), None)
        .is_err());
    assert!(model
        .forward_prefill(
            &mut sess,
            &[1, 2],
            None,
            Some(VisionInjection {
                token_indices: &[5],
                embeddings: &vec![0.0f32; 128],
            }),
        )
        .is_err());
    // Session must remain untouched after rejected calls.
    assert_eq!(sess.seq_len(), 0);

    // 3. Valid prefill -> snapshot -> reject restore into smaller max_context or wrong kv_format.
    let _ = model
        .forward_prefill(&mut sess, &[1, 2, 3, 4, 5], None, None)
        .unwrap();
    let mut snap = sess.snapshot().unwrap();
    let mut small_sess = model.create_session(4).unwrap();
    assert!(small_sess.restore(&snap).is_err());

    snap.kv_format = KvFormat::Fp32;
    let mut fresh_sess = model.create_session(8).unwrap();
    assert!(fresh_sess.restore(&snap).is_err());
}

#[cfg(feature = "device-tests")]
#[test]
fn end_to_end_gpu_parity_unaligned_safetensors_mod16_eq_8() {
    use metal::nn::Device;
    use qwen4::weights::Qwen4Weights;

    // Exercise both Q8G128 (the exact failure mode from `lm_head.weight` and
    // layers 16..39 on real Qwen4-35B-A3B shards with `data_base % 16 == 8`)
    // and Q4G64 (tight tensor packing without 16-byte padding between tensors).
    for (tag, mode, moe_kind, tensor_align) in [
        (
            "unaligned_q8g128",
            LinearWeightMode::Affine {
                bits: QuantBits::Q8,
                group_size: 128,
            },
            MoeStorageKind::FusedGateUp,
            16usize,
        ),
        (
            "unaligned_q4g64_tight",
            LinearWeightMode::Affine {
                bits: QuantBits::Q4,
                group_size: 64,
            },
            MoeStorageKind::SwitchMlp,
            0usize,
        ),
    ] {
        let fixture = build_synthetic_checkpoint_with_layout(
            tag,
            mode,
            moe_kind,
            false,
            false,
            8,
            tensor_align,
        );

        // Verify the test instrument genuinely produced `data_base % 16 == 8`
        // (unaligned weight offsets) and skipped zero-copy MTLBuffer wrapping.
        let weights = Qwen4Weights::open(fixture.dir.path()).expect("open unaligned weights");
        let lm_head_meta = weights
            .resolve_lm_head_linear()
            .expect("resolve lm_head")
            .weight;
        assert_eq!(
            lm_head_meta.file_offset % 16,
            8,
            "{tag}: expected lm_head.weight file_offset % 16 == 8, got {}",
            lm_head_meta.file_offset
        );
        let probe = Device::open(&[]).expect("open Metal probe");
        let upload_ctx = weights.upload_context(&probe);
        assert!(
            !upload_ctx.is_shard_zero_copy(0),
            "{tag}: unaligned shard must not retain a zero-copy MTLBuffer"
        );
        drop(upload_ctx);
        drop(weights);

        let mut model = Qwen4Model::open(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(KvFormat::Fp32)
                .with_load_vision(false),
        )
        .expect("open Qwen4Model on unaligned safetensors");

        let vocab = fixture.cpu_model.config.vocab_size;
        let prefill_tokens = [3u32, 11, 27, 42, 7, 19, 55, 64, 9, 14];
        let decode_tokens = [21u32, 8, 37];

        // CPU reference: prefill + 3 decode steps.
        let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).expect("CPU cache");
        let cpu_prefill = fixture
            .cpu_model
            .forward(&prefill_tokens, None, &mut cpu_cache)
            .expect("CPU prefill");
        let mut cpu_decodes = Vec::new();
        for &tok in &decode_tokens {
            cpu_decodes.push(
                fixture
                    .cpu_model
                    .forward(&[tok], None, &mut cpu_cache)
                    .expect("CPU decode"),
            );
        }

        // GPU runtime: prefill + 3 decode steps (exercises both multi-token
        // tensor/MMA/GEMM and single-token row/GEMV kernels on unaligned shards).
        let mut sess = model.create_session(32).expect("create session");
        let gpu_prefill = model
            .forward_prefill(&mut sess, &prefill_tokens, None, None)
            .expect("GPU prefill on unaligned safetensors");
        let prefill_cos = min_row_cosine(&cpu_prefill, &gpu_prefill, vocab);
        let (prefill_diff, prefill_argmax) = compare_logits(&cpu_prefill, &gpu_prefill, vocab);
        assert!(
            prefill_cos >= 0.9995 && prefill_argmax,
            "{tag}: prefill parity failed: cos={prefill_cos}, max_diff={prefill_diff}, argmax={prefill_argmax}"
        );

        for (step, &tok) in decode_tokens.iter().enumerate() {
            let gpu_step = model
                .forward_decode(&mut sess, tok, None)
                .expect("GPU decode on unaligned safetensors");
            let step_cos = min_row_cosine(&cpu_decodes[step], &gpu_step, vocab);
            let (step_diff, step_argmax) = compare_logits(&cpu_decodes[step], &gpu_step, vocab);
            assert!(
                step_cos >= 0.9995 && step_argmax,
                "{tag}: decode step {step} parity failed: cos={step_cos}, max_diff={step_diff}, argmax={step_argmax}"
            );
        }
    }
}

#[test]
#[cfg(feature = "device-tests")]
fn mlx_one_centered_checkpoint_gpu_matches_cpu_reference() {
    use qwen4::weights::Qwen4Weights;

    let fixture = build_synthetic_checkpoint_with_options(
        "mlx_one_centered_per_head",
        LinearWeightMode::Affine {
            bits: QuantBits::Q4,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        true,
        false,
        0,
        16,
        true,
    );

    let weights = Qwen4Weights::open(fixture.dir.path()).expect("open MLX checkpoint");
    assert_eq!(
        weights.norm_weight_centering(),
        qwen4::NormWeightCentering::OneCentered,
        "MLX checkpoint (`model.*` + per-head `ngram_embedding.{{0..H-1}}.*`) must not fold +1.0 onto norms"
    );
    drop(weights);

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false),
    )
    .expect("open Qwen4Model on MLX one-centered checkpoint");

    let vocab = fixture.cpu_model.config.vocab_size;
    let prefill_tokens = [1u32, 9, 15, 24, 37, 48, 59, 63, 72, 85, 91, 102, 11, 29];
    let decode_tokens = [22u32, 9, 38];

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).expect("CPU cache");
    let cpu_prefill = fixture
        .cpu_model
        .forward(&prefill_tokens, None, &mut cpu_cache)
        .expect("CPU prefill");
    let mut cpu_decodes = Vec::new();
    for &tok in &decode_tokens {
        cpu_decodes.push(
            fixture
                .cpu_model
                .forward(&[tok], None, &mut cpu_cache)
                .expect("CPU decode"),
        );
    }

    let mut sess = model.create_session(64).expect("create session");
    let gpu_prefill = model
        .forward_prefill(&mut sess, &prefill_tokens, None, None)
        .expect("GPU prefill on MLX one-centered checkpoint");
    let prefill_cos = min_row_cosine(&cpu_prefill, &gpu_prefill, vocab);
    let (prefill_diff, prefill_argmax) = compare_logits(&cpu_prefill, &gpu_prefill, vocab);
    assert!(
        prefill_cos >= 0.9999 && prefill_diff < 5e-3 && prefill_argmax,
        "MLX one-centered prefill parity failed: cos={prefill_cos}, max_diff={prefill_diff}, argmax={prefill_argmax}"
    );

    for (step, &tok) in decode_tokens.iter().enumerate() {
        let gpu_step = model
            .forward_decode(&mut sess, tok, None)
            .expect("GPU decode on MLX one-centered checkpoint");
        let step_cos = min_row_cosine(&cpu_decodes[step], &gpu_step, vocab);
        let (step_diff, step_argmax) = compare_logits(&cpu_decodes[step], &gpu_step, vocab);
        assert!(
            step_cos >= 0.9999 && step_diff < 5e-3 && step_argmax,
            "MLX one-centered decode step {step} parity failed: cos={step_cos}, max_diff={step_diff}, argmax={step_argmax}"
        );
    }

    // Negative control: double-folding `+1.0` onto the MLX one-centered norms
    // (the bug fixed by gating `one_centered_norm_weights`) must diverge sharply.
    let mut wrong_cpu = fixture.cpu_model.clone();
    for v in &mut wrong_cpu.hyper_connection_mixer.hc_norm {
        *v += 1.0;
    }
    for layer in &mut wrong_cpu.layers {
        for v in &mut layer.attn_hc.hc_norm {
            *v += 1.0;
        }
        for v in &mut layer.mlp_hc.hc_norm {
            *v += 1.0;
        }
        if let Some(ple) = &mut layer.ple {
            for v in &mut ple.weights.norm_key {
                *v += 1.0;
            }
            for v in &mut ple.weights.norm_query {
                *v += 1.0;
            }
            for v in &mut ple.weights.norm_conv {
                *v += 1.0;
            }
        }
        if let LayerAttnCpuWeights::Qsa(qsa) = &mut layer.attn {
            for v in &mut qsa.q_norm {
                *v += 1.0;
            }
            for v in &mut qsa.k_norm {
                *v += 1.0;
            }
            for v in &mut qsa.indexer.q_layernorm {
                *v += 1.0;
            }
            for v in &mut qsa.indexer.k_layernorm {
                *v += 1.0;
            }
        }
    }
    let mut wrong_cache = Qwen4CpuCache::new(&wrong_cpu.config).expect("wrong CPU cache");
    let wrong_prefill = wrong_cpu
        .forward(&prefill_tokens, None, &mut wrong_cache)
        .expect("wrong CPU prefill");
    let (wrong_diff, _) = compare_logits(&wrong_prefill, &gpu_prefill, vocab);
    assert!(
        wrong_diff > 0.1,
        "negative control failed: double-folded norms barely changed logits (max_diff={wrong_diff})"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn sparse_qsa_direct_kv_snapshot_restore_across_fp32_bf16_int8() {
    // End-to-end sparse QSA parity + mid-block prefix snapshot/restore with
    // incremental block-pool means across all three direct-KV formats
    // (`Fp32`, `Bf16`, `Int8`), exercising both prefill (`rows > 1`) and
    // single-token decode (`rows == 1`) past the sparse budget boundary.
    let fixture = build_synthetic_checkpoint(
        "sparse_qsa_direct_kv_snap",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;
    // Budget = 8 (2 blocks of 4). Split at 11 (2 complete blocks + 3 partial
    // tokens in `indexer_raw_keys`), then append a 5-token sparse prefill chunk
    // (completing blocks 2 & 3 -> 4 complete blocks > topk 2) plus 4 decode steps.
    let prefix: Vec<u32> = vec![4, 17, 29, 41, 53, 65, 77, 89, 101, 13, 25];
    let chunk2: Vec<u32> = vec![37, 49, 61, 73, 85];
    let decodes: Vec<u32> = vec![97, 109, 11, 23];

    let mut full_tokens = Vec::new();
    full_tokens.extend_from_slice(&prefix);
    full_tokens.extend_from_slice(&chunk2);
    full_tokens.extend_from_slice(&decodes);

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_all = fixture
        .cpu_model
        .forward(&full_tokens, None, &mut cpu_cache)
        .unwrap();

    for (kv_format, min_cos_req, max_restore_diff) in [
        (KvFormat::Fp32, 0.9999f64, 1e-4f32),
        (KvFormat::Bf16, 0.9999f64, 2e-4f32),
        (KvFormat::Int8, 0.9990f64, 5e-4f32),
    ] {
        let mut model = Qwen4Model::open(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(kv_format)
                .with_load_vision(false),
        )
        .expect("open Qwen4Model");

        // 1. Prefill prefix -> snapshot (with partial block + pooled blocks).
        let mut sess_orig = model.create_session(64).unwrap();
        let _ = model
            .forward_prefill(&mut sess_orig, &prefix, None, None)
            .unwrap();
        let snap = sess_orig.snapshot().unwrap();
        assert_eq!(snap.seq_len, prefix.len());
        let decoded = Qwen4SessionSnapshot::from_bytes(&snap.to_bytes()).unwrap();
        assert_eq!(decoded, snap);

        // 2. Continue original session through sparse prefill chunk + decode steps.
        let orig_chunk2 = model
            .forward_prefill(&mut sess_orig, &chunk2, None, None)
            .unwrap();
        let mut orig_decodes = Vec::with_capacity(decodes.len() * vocab);
        for &tok in &decodes {
            orig_decodes
                .extend_from_slice(&model.forward_decode(&mut sess_orig, tok, None).unwrap());
        }

        // 3. Restore snapshot into fresh session and replay identical sparse tail.
        let mut sess_restored = model.create_session(64).unwrap();
        sess_restored.restore(&decoded).unwrap();
        let rest_chunk2 = model
            .forward_prefill(&mut sess_restored, &chunk2, None, None)
            .unwrap();
        let mut rest_decodes = Vec::with_capacity(decodes.len() * vocab);
        for &tok in &decodes {
            rest_decodes
                .extend_from_slice(&model.forward_decode(&mut sess_restored, tok, None).unwrap());
        }

        // Restored session must match original session tightly on both prefill & decode.
        let (c2_diff, c2_argmax) = compare_logits(&orig_chunk2, &rest_chunk2, vocab);
        assert!(
            c2_diff < max_restore_diff && c2_argmax,
            "{kv_format:?} restored sparse chunk2 diverged: max_diff={c2_diff}"
        );
        let (dec_diff, dec_argmax) = compare_logits(&orig_decodes, &rest_decodes, vocab);
        assert!(
            dec_diff < max_restore_diff && dec_argmax,
            "{kv_format:?} restored sparse decode diverged: max_diff={dec_diff}"
        );

        // Both must match the FP32 CPU reference on sparse prefill & sparse decode.
        let cpu_c2 = &cpu_all[prefix.len() * vocab..(prefix.len() + chunk2.len()) * vocab];
        let cpu_dec = &cpu_all[(prefix.len() + chunk2.len()) * vocab..];
        let cos_c2 = min_row_cosine(cpu_c2, &rest_chunk2, vocab);
        let (_, argmax_c2) = compare_logits(cpu_c2, &rest_chunk2, vocab);
        assert!(
            cos_c2 >= min_cos_req && argmax_c2,
            "{kv_format:?} sparse chunk2 vs CPU failed: cos={cos_c2}, argmax={argmax_c2}"
        );
        let cos_dec = min_row_cosine(cpu_dec, &rest_decodes, vocab);
        let (_, argmax_dec) = compare_logits(cpu_dec, &rest_decodes, vocab);
        assert!(
            cos_dec >= min_cos_req && argmax_dec,
            "{kv_format:?} sparse decode vs CPU failed: cos={cos_dec}, argmax={argmax_dec}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn q8g64_fused_decode_and_batched_c2_parity_vs_cpu_reference() {
    // Native Q8G64 (`Separate` HC + `SwitchMlp` MoE + PLE) exercises all five
    // multi-projection Q8 decode/skinny fusion sites (`HC Separate` pair, `PLE`
    // pair, `GDN` quad, `QSA` quad, and `MoE` quad) on both `M = 1` decode and
    // `c = 2` (`M = 2`) skinny batched decode with zero duplicate weight copies.
    let fixture = build_synthetic_checkpoint(
        "q8g64_fused_decode_c2",
        LinearWeightMode::Affine {
            bits: QuantBits::Q8,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let q4_fixture = build_synthetic_checkpoint(
        "q4g64_size_ref",
        LinearWeightMode::Affine {
            bits: QuantBits::Q4,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );

    // Read non-planar baseline and Q4 reference weight sizes sequentially before
    // opening the active model so peak GPU memory never holds three resident models.
    let q8_base_bytes = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_activation_format(ActivationFormat::Fp32)
            .with_load_vision(false),
    )
    .expect("open baseline Q8G64 Qwen4Model")
    .resident_bytes()
    .gpu_weight_bytes;
    let q4_weight_bytes = Qwen4Model::open(
        q4_fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_activation_format(ActivationFormat::Fp32)
            .with_load_vision(false),
    )
    .expect("open Q4G64 Qwen4Model")
    .resident_bytes()
    .gpu_weight_bytes;
    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false),
    )
    .expect("open Q8G64 Qwen4Model");

    // Verify zero multi-projection weight duplication on the raw loaded weights:
    // Q8G64 packed weights are 2x Q4G64 packed weights with identical BF16
    // scales/biases/norms, so raw `gpu_weight_bytes` must be strictly < 2.0 * Q4G64.
    // Under default `Auto` on Apple10+, `model.resident_bytes().gpu_weight_bytes`
    // additionally includes the repacked GPU-private `PlanarQ8` buffers.
    let q8_weight_bytes = model.resident_bytes().gpu_weight_bytes;
    assert!(
        q8_base_bytes > q4_weight_bytes && q8_base_bytes < q4_weight_bytes * 2,
        "Q8G64 base gpu_weight_bytes ({q8_base_bytes}) indicates unexpected duplication vs Q4G64 ({q4_weight_bytes})"
    );
    if model.device().supports_w4a8_mxu() {
        assert!(
            q8_weight_bytes >= q8_base_bytes && q8_weight_bytes <= q8_base_bytes * 2,
            "Q8G64 planar-accounted gpu_weight_bytes ({q8_weight_bytes}) out of expected bounds relative to base ({q8_base_bytes})"
        );
    } else {
        assert_eq!(q8_weight_bytes, q8_base_bytes);
    }

    let vocab = fixture.cpu_model.config.vocab_size;

    // 1. Single-lane `M = 1` fused decode (`q8_matmul_row_{pair,quad}`) across
    //    dense (`seq_len <= 8`) and sparse (`seq_len > 8`) QSA regimes.
    let prefix0: Vec<u32> = vec![4, 13, 27, 38, 52];
    let decode_steps0: Vec<u32> = vec![9, 21, 33, 45, 57, 69, 81];
    let mut cpu0 = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_pre0 = fixture
        .cpu_model
        .forward(&prefix0, None, &mut cpu0)
        .unwrap();

    let mut sess_single = model.create_session(64).unwrap();
    let gpu_pre0 = model
        .forward_prefill(&mut sess_single, &prefix0, None, None)
        .unwrap();
    let pre_cos = min_row_cosine(&cpu_pre0, &gpu_pre0, vocab);
    let (pre_diff, pre_argmax) = compare_logits(&cpu_pre0, &gpu_pre0, vocab);
    assert!(
        pre_cos >= 0.9999 && pre_argmax,
        "Q8G64 prefill parity failed: cos={pre_cos}, diff={pre_diff}, argmax={pre_argmax}"
    );

    for (step, &tok) in decode_steps0.iter().enumerate() {
        let cpu_step = fixture.cpu_model.forward(&[tok], None, &mut cpu0).unwrap();
        let gpu_step = model.forward_decode(&mut sess_single, tok, None).unwrap();
        let cos = min_row_cosine(&cpu_step, &gpu_step, vocab);
        let (diff, ok) = compare_logits(&cpu_step, &gpu_step, vocab);
        assert!(
            cos >= 0.9999 && ok,
            "Q8G64 M=1 fused decode step {step} failed: cos={cos}, diff={diff}, argmax={ok}"
        );
    }

    // 2. Multi-lane `c = 2` batched decode (`q8_matmul_skinny_{pair,quad}`) with
    //    Lane A in dense QSA regime and Lane B in sparse QSA regime.
    let prefix_a: Vec<u32> = vec![2, 14, 28, 42, 56];
    let prefix_b: Vec<u32> = vec![7, 16, 25, 34, 43, 52, 61, 70, 79, 88, 97, 106, 115];
    let batch_a: Vec<u32> = vec![11, 29, 47];
    let batch_b: Vec<u32> = vec![65, 83, 101];

    let mut cpu_a = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let mut cpu_b = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let _ = fixture
        .cpu_model
        .forward(&prefix_a, None, &mut cpu_a)
        .unwrap();
    let _ = fixture
        .cpu_model
        .forward(&prefix_b, None, &mut cpu_b)
        .unwrap();

    let mut sess_a = model.create_session(64).unwrap();
    let mut sess_b = model.create_session(64).unwrap();
    let _ = model
        .forward_prefill(&mut sess_a, &prefix_a, None, None)
        .unwrap();
    let _ = model
        .forward_prefill(&mut sess_b, &prefix_b, None, None)
        .unwrap();

    for step in 0..batch_a.len() {
        let ref_a = fixture
            .cpu_model
            .forward(&[batch_a[step]], None, &mut cpu_a)
            .unwrap();
        let ref_b = fixture
            .cpu_model
            .forward(&[batch_b[step]], None, &mut cpu_b)
            .unwrap();

        let batch_out = model
            .forward_decode_batch(
                &mut [&mut sess_a, &mut sess_b],
                &[batch_a[step], batch_b[step]],
                None,
            )
            .unwrap();
        let gpu_a = &batch_out[0..vocab];
        let gpu_b = &batch_out[vocab..2 * vocab];

        let cos_a = min_row_cosine(&ref_a, gpu_a, vocab);
        let cos_b = min_row_cosine(&ref_b, gpu_b, vocab);
        let (diff_a, ok_a) = compare_logits(&ref_a, gpu_a, vocab);
        let (diff_b, ok_b) = compare_logits(&ref_b, gpu_b, vocab);
        assert!(
            cos_a >= 0.9999 && ok_a,
            "Q8G64 c=2 skinny fused step {step} lane A failed: cos={cos_a}, diff={diff_a}"
        );
        assert!(
            cos_b >= 0.9999 && ok_b,
            "Q8G64 c=2 skinny fused step {step} lane B failed: cos={cos_b}, diff={diff_b}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn speculative_verify_partial_accept_rollback_and_tap_capture_match_decode_and_cpu() {
    use qwen4::Qwen4SpecLaneInput;

    let fixture = build_synthetic_checkpoint(
        "spec_verify_rollback",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_load_vision(false),
    )
    .expect("open BF16 Qwen4Model");

    let text = model.text_config().clone();
    let vocab = text.vocab_size;
    let hidden = text.hidden_size;
    let num_layers = text.num_hidden_layers;
    let tap_layers = vec![0usize, num_layers / 2, num_layers - 1];
    let max_tap_rows = 32usize;
    let mut tap_slots = Vec::new();
    for _ in &tap_layers {
        tap_slots.push(model.device().buffer(max_tap_rows * hidden * 4).unwrap());
    }
    let mut shared_views = Vec::new();
    for s in &tap_slots {
        shared_views.push(model.device().buffer_view(s, 0, s.len()).unwrap());
    }
    model
        .configure_external_capture_slots(&tap_layers, max_tap_rows, shared_views)
        .unwrap();

    let prefix_a: Vec<u32> = vec![3, 11, 19, 27, 35];
    let prefix_b: Vec<u32> = vec![5, 13, 21, 29, 37, 45, 53, 61, 69, 77, 85, 93, 101];

    let mut sess_spec_a = model.create_session(64).unwrap();
    let mut sess_spec_b = model.create_session(64).unwrap();
    let mut sess_ref_a = model.create_session(64).unwrap();
    let mut sess_ref_b = model.create_session(64).unwrap();

    let _ = model
        .forward_prefill_last(&mut sess_spec_a, &prefix_a, None, None)
        .unwrap();
    let _ = model
        .forward_prefill_last(&mut sess_spec_b, &prefix_b, None, None)
        .unwrap();
    let _ = model
        .forward_prefill_last(&mut sess_ref_a, &prefix_a, None, None)
        .unwrap();
    let _ = model
        .forward_prefill_last(&mut sess_ref_b, &prefix_b, None, None)
        .unwrap();

    let rounds: &[(&[u32], usize, &[u32], usize)] = &[
        (&[7, 15, 23, 31, 39, 47], 2, &[9, 17, 25, 33, 41], 1),
        (&[55, 63, 71, 79, 87], 0, &[49, 57, 65, 73], 4),
        (
            &[12, 20, 28, 36, 44, 52, 60],
            5,
            &[14, 22, 30, 38, 46, 54],
            3,
        ),
    ];

    for (round_idx, &(cand_a, keep_a, cand_b, keep_b)) in rounds.iter().enumerate() {
        let spec_logits = {
            let mut inputs = [
                Qwen4SpecLaneInput {
                    session: &mut sess_spec_a,
                    token_ids: cand_a,
                    positions: None,
                    tree: None,
                },
                Qwen4SpecLaneInput {
                    session: &mut sess_spec_b,
                    token_ids: cand_b,
                    positions: None,
                    tree: None,
                },
            ];
            model.forward_speculative_lanes(&mut inputs).unwrap()
        };
        let taps_spec: Vec<Vec<f32>> = tap_slots.iter().map(|b| b.read_f32().unwrap()).collect();

        model
            .finish_speculative_lane(&mut sess_spec_a, keep_a)
            .unwrap();
        model
            .finish_speculative_lane(&mut sess_spec_b, keep_b)
            .unwrap();

        for (r, &tok) in cand_a[..keep_a].iter().enumerate() {
            let ref_row = model.forward_decode(&mut sess_ref_a, tok, None).unwrap();
            let spec_row = &spec_logits[r * vocab..(r + 1) * vocab];
            let cos = min_row_cosine(&ref_row, spec_row, vocab);
            let (diff, ok) = compare_logits(&ref_row, spec_row, vocab);
            assert!(
                cos >= 0.99995 && ok && diff <= 5e-3,
                "round {round_idx} lane A row {r} mismatch: cos={cos} diff={diff} argmax={ok}"
            );
            for (slot_i, slot) in tap_slots.iter().enumerate() {
                let ref_tap = &slot.read_f32().unwrap()[0..hidden];
                let spec_tap = &taps_spec[slot_i][r * hidden..(r + 1) * hidden];
                let tap_cos = min_row_cosine(ref_tap, spec_tap, hidden);
                assert!(
                    tap_cos >= 0.99999,
                    "round {round_idx} lane A row {r} tap {slot_i} cos={tap_cos}"
                );
            }
        }

        let b_off = cand_a.len();
        for (r, &tok) in cand_b[..keep_b].iter().enumerate() {
            let ref_row = model.forward_decode(&mut sess_ref_b, tok, None).unwrap();
            let spec_row = &spec_logits[(b_off + r) * vocab..(b_off + r + 1) * vocab];
            let cos = min_row_cosine(&ref_row, spec_row, vocab);
            let (diff, ok) = compare_logits(&ref_row, spec_row, vocab);
            assert!(
                cos >= 0.99995 && ok && diff <= 5e-3,
                "round {round_idx} lane B row {r} mismatch: cos={cos} diff={diff} argmax={ok}"
            );
            for (slot_i, slot) in tap_slots.iter().enumerate() {
                let ref_tap = &slot.read_f32().unwrap()[0..hidden];
                let spec_tap = &taps_spec[slot_i][(b_off + r) * hidden..(b_off + r + 1) * hidden];
                let tap_cos = min_row_cosine(ref_tap, spec_tap, hidden);
                assert!(
                    tap_cos >= 0.99999,
                    "round {round_idx} lane B row {r} tap {slot_i} cos={tap_cos}"
                );
            }
        }
    }

    // Snapshot before flush must be refused; after flush + snapshot + restore, plain decode matches!
    assert!(sess_spec_a.snapshot().is_err());
    model.flush_speculative_state(&mut sess_spec_a).unwrap();
    let snap_a = sess_spec_a.snapshot().unwrap();
    let mut restored_a = model.create_session(64).unwrap();
    restored_a.restore(&snap_a).unwrap();

    for &tok in &[68u32, 76, 84] {
        let ref_a = model.forward_decode(&mut sess_ref_a, tok, None).unwrap();
        let spec_a = model.forward_decode(&mut restored_a, tok, None).unwrap();
        let ref_b = model.forward_decode(&mut sess_ref_b, tok, None).unwrap();
        let spec_b = model.forward_decode(&mut sess_spec_b, tok, None).unwrap();

        let (diff_a, ok_a) = compare_logits(&ref_a, &spec_a, vocab);
        let (diff_b, ok_b) = compare_logits(&ref_b, &spec_b, vocab);
        assert!(
            ok_a && diff_a <= 2e-3,
            "post-snapshot decode lane A diverged: diff={diff_a}"
        );
        assert!(
            ok_b && diff_b <= 2e-3,
            "auto-flushed decode lane B diverged: diff={diff_b}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn q4g64_multi_lane_c4_speculative_verify_rollback_and_tap_parity() {
    use metal::nn::ActivationFormat;
    use qwen4::Qwen4SpecLaneInput;

    let fixture = build_synthetic_checkpoint(
        "q4g64_spec_c4_verify",
        LinearWeightMode::Affine {
            bits: QuantBits::Q4,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        true,
        true,
    );
    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_activation_format(ActivationFormat::Bf16)
            .with_load_vision(false),
    )
    .expect("open Q4G64 BF16 Qwen4Model");

    let text = model.text_config().clone();
    let vocab = text.vocab_size;
    let hidden = text.hidden_size;
    let num_layers = text.num_hidden_layers;
    let tap_layers = vec![0usize, num_layers / 2, num_layers - 1];
    let max_tap_rows = 32usize;
    let mut tap_slots = Vec::new();
    for _ in &tap_layers {
        tap_slots.push(model.device().buffer(max_tap_rows * hidden * 4).unwrap());
    }
    let mut shared_views = Vec::new();
    for s in &tap_slots {
        shared_views.push(model.device().buffer_view(s, 0, s.len()).unwrap());
    }
    model
        .configure_external_capture_slots(&tap_layers, max_tap_rows, shared_views)
        .unwrap();

    let prefixes: [&[u32]; 4] = [
        &[3, 11, 19, 27, 35],
        &[5, 13, 21, 29, 37, 45, 53, 61, 69],
        &[2, 10, 18],
        &[7, 15, 23, 31, 39, 47, 55, 63, 71, 79, 87],
    ];

    let mut sess_spec: Vec<_> = (0..4).map(|_| model.create_session(64).unwrap()).collect();
    let mut sess_ref: Vec<_> = (0..4).map(|_| model.create_session(64).unwrap()).collect();
    let mut cpu_caches: Vec<_> = (0..4)
        .map(|_| Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap())
        .collect();

    for l in 0..4 {
        let _ = model
            .forward_prefill_last(&mut sess_spec[l], prefixes[l], None, None)
            .unwrap();
        let _ = model
            .forward_prefill_last(&mut sess_ref[l], prefixes[l], None, None)
            .unwrap();
        let _ = fixture
            .cpu_model
            .forward(prefixes[l], None, &mut cpu_caches[l])
            .unwrap();
    }

    type C4Round<'a> = [(&'a [u32], usize); 4];
    let rounds: &[C4Round<'_>] = &[
        // 24 total rows across 4 lanes -> exercises `rows > 8` router + `only_m16` SK4_M16 MoE
        // + `qsa_multirow_prep_bf16_batched4` + `gdn_{deferred_prep_bf16,step_deferred}_batched8`.
        [
            (&[7, 15, 23, 31, 39, 47], 3),
            (&[9, 17, 25, 33, 41], 1),
            (&[12, 20, 28, 36, 44, 52, 60], 5),
            (&[14, 22, 30, 38, 46, 54], 0),
        ],
        // 6 total rows across 4 lanes -> exercises `rows <= 8` register-streaming router + partial rollback.
        [(&[51, 59], 2), (&[49], 1), (&[68, 76], 1), (&[26], 1)],
    ];

    for (round_idx, round) in rounds.iter().enumerate() {
        let spec_logits = {
            let (s01, s23) = sess_spec.split_at_mut(2);
            let (s0, s1) = s01.split_at_mut(1);
            let (s2, s3) = s23.split_at_mut(1);
            let mut inputs = [
                Qwen4SpecLaneInput {
                    session: &mut s0[0],
                    token_ids: round[0].0,
                    positions: None,
                    tree: None,
                },
                Qwen4SpecLaneInput {
                    session: &mut s1[0],
                    token_ids: round[1].0,
                    positions: None,
                    tree: None,
                },
                Qwen4SpecLaneInput {
                    session: &mut s2[0],
                    token_ids: round[2].0,
                    positions: None,
                    tree: None,
                },
                Qwen4SpecLaneInput {
                    session: &mut s3[0],
                    token_ids: round[3].0,
                    positions: None,
                    tree: None,
                },
            ];
            model.forward_speculative_lanes(&mut inputs).unwrap()
        };
        let taps_spec: Vec<Vec<f32>> = tap_slots.iter().map(|b| b.read_f32().unwrap()).collect();

        for l in 0..4 {
            model
                .finish_speculative_lane(&mut sess_spec[l], round[l].1)
                .unwrap();
        }

        let mut row_off = 0usize;
        for (l, &(cands, keep)) in round.iter().enumerate() {
            for (r, &tok) in cands[..keep].iter().enumerate() {
                let ref_row = model.forward_decode(&mut sess_ref[l], tok, None).unwrap();
                let cpu_row = fixture
                    .cpu_model
                    .forward(&[tok], None, &mut cpu_caches[l])
                    .unwrap();
                let spec_row = &spec_logits[(row_off + r) * vocab..(row_off + r + 1) * vocab];

                let cos_decode = min_row_cosine(&ref_row, spec_row, vocab);
                let cos_cpu = min_row_cosine(&cpu_row, spec_row, vocab);
                assert!(
                    cos_decode >= 0.9995 && cos_cpu >= 0.999,
                    "c=4 round {round_idx} lane {l} row {r} mismatch: cos_decode={cos_decode}, cos_cpu={cos_cpu}"
                );
                for (slot_i, slot) in tap_slots.iter().enumerate() {
                    let ref_tap = &slot.read_f32().unwrap()[0..hidden];
                    let spec_tap =
                        &taps_spec[slot_i][(row_off + r) * hidden..(row_off + r + 1) * hidden];
                    let tap_cos = min_row_cosine(ref_tap, spec_tap, hidden);
                    assert!(
                        tap_cos >= 0.9998,
                        "c=4 round {round_idx} lane {l} row {r} tap {slot_i} cos={tap_cos}"
                    );
                }
            }
            row_off += cands.len();
        }
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn speculative_tree_verify_matches_sequential_decode_across_all_branches_and_kv_formats() {
    use qwen4::{Qwen4SpecLaneInput, Qwen4SpecTreeSpec};

    let fixture = build_synthetic_checkpoint(
        "spec_tree_verify",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );

    // 8-node branching tree:
    //   0 (root) -> 1 -> 3 -> 6
    //            -> 2 -> 4
    //                 -> 5 -> 7
    let parents: [i32; 8] = [-1, 0, 0, 1, 2, 2, 3, 5];
    let depths: [usize; 8] = [0, 1, 1, 2, 2, 2, 3, 3];
    let anc_masks: [u32; 8] = [
        0b0000_0001, // 0
        0b0000_0011, // 1: {0,1}
        0b0000_0101, // 2: {0,2}
        0b0000_1011, // 3: {0,1,3}
        0b0001_0101, // 4: {0,2,4}
        0b0010_0101, // 5: {0,2,5}
        0b0100_1011, // 6: {0,1,3,6}
        0b1010_0101, // 7: {0,2,5,7}
    ];
    let build_gdn_conv_idx = |pars: &[i32]| -> Vec<i32> {
        let mut out = Vec::with_capacity(pars.len() * 4);
        for t in 0..pars.len() {
            let mut taps = [0i32; 4];
            let mut cur = t as i32;
            let mut past = 0i32;
            for back in 0..4 {
                taps[3 - back] = if cur >= 0 { 3 + cur } else { 3 - past };
                if cur >= 0 {
                    cur = pars[cur as usize];
                    if cur < 0 {
                        past = 1;
                    }
                } else {
                    past += 1;
                }
            }
            out.extend_from_slice(&taps);
        }
        out
    };
    let conv_indices = build_gdn_conv_idx(&parents);

    for kv_fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
        let mut model = Qwen4Model::open(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(kv_fmt)
                .with_load_vision(false),
        )
        .expect("open Qwen4Model");
        let vocab = model.text_config().vocab_size;
        // 4 tokens -> Round 1 accepts 4 (seq=8, both dense <= block_topk=2),
        // Round 2 accepts 3 (seq=11, both dense <= block_topk=2), follow-up decodes token 12 (sparse)!
        let prompt = [3u32, 7, 11, 15];

        let mut sess_tree = model.create_session(64).unwrap();
        let mut sess_ref = model.create_session(64).unwrap();
        model
            .forward_prefill(&mut sess_tree, &prompt, None, None)
            .unwrap();
        model
            .forward_prefill(&mut sess_ref, &prompt, None, None)
            .unwrap();

        // Round 1: verify 8-node tree, accept non-contiguous branch `[0, 2, 5, 7]`.
        let tree_tokens1 = [31u32, 35, 39, 43, 47, 51, 55, 59];
        let old_len1 = sess_tree.seq_len();
        let pos1: Vec<[i32; 3]> = depths
            .iter()
            .map(|&d| {
                let p = (old_len1 + d) as i32;
                [p, p, p]
            })
            .collect();
        let logits1 = {
            let mut inputs = [Qwen4SpecLaneInput {
                session: &mut sess_tree,
                token_ids: &tree_tokens1,
                positions: Some(&pos1),
                tree: Some(Qwen4SpecTreeSpec {
                    parents: &parents,
                    ancestor_masks: &anc_masks,
                    conv_indices: &conv_indices,
                }),
            }];
            model.forward_speculative_lanes(&mut inputs).unwrap()
        };
        let accept_nodes1 = [0usize, 2, 5, 7];
        let accept_toks1: Vec<u32> = accept_nodes1.iter().map(|&n| tree_tokens1[n]).collect();
        model
            .finish_speculative_tree_lane(&mut sess_tree, &accept_nodes1, &accept_toks1)
            .unwrap();

        for (&node, &tok) in accept_nodes1.iter().zip(&accept_toks1) {
            let ref_row = model.forward_decode(&mut sess_ref, tok, None).unwrap();
            let got_row = &logits1[node * vocab..(node + 1) * vocab];
            let cos = min_row_cosine(&ref_row, got_row, vocab);
            assert!(
                cos >= 0.999,
                "tree round 1 ({kv_fmt:?}) node {node} cos={cos}"
            );
        }

        // Round 2: verify a SECOND tree right after deferred compaction of Round 1
        // (without explicit flush!), accepting a DIFFERENT branch `[0, 1, 3]`!
        let tree_tokens2 = [4u32, 8, 12, 16, 20, 24, 28, 32];
        let old_len2 = sess_tree.seq_len();
        let pos2: Vec<[i32; 3]> = depths
            .iter()
            .map(|&d| {
                let p = (old_len2 + d) as i32;
                [p, p, p]
            })
            .collect();
        let logits2 = {
            let mut inputs = [Qwen4SpecLaneInput {
                session: &mut sess_tree,
                token_ids: &tree_tokens2,
                positions: Some(&pos2),
                tree: Some(Qwen4SpecTreeSpec {
                    parents: &parents,
                    ancestor_masks: &anc_masks,
                    conv_indices: &conv_indices,
                }),
            }];
            model.forward_speculative_lanes(&mut inputs).unwrap()
        };
        let accept_nodes2 = [0usize, 1, 3];
        let accept_toks2: Vec<u32> = accept_nodes2.iter().map(|&n| tree_tokens2[n]).collect();
        model
            .finish_speculative_tree_lane(&mut sess_tree, &accept_nodes2, &accept_toks2)
            .unwrap();

        for (&node, &tok) in accept_nodes2.iter().zip(&accept_toks2) {
            let ref_row = model.forward_decode(&mut sess_ref, tok, None).unwrap();
            let got_row = &logits2[node * vocab..(node + 1) * vocab];
            let cos = min_row_cosine(&ref_row, got_row, vocab);
            assert!(
                cos >= 0.999,
                "tree round 2 ({kv_fmt:?}) node {node} cos={cos}"
            );
        }

        // Follow-up plain decode after flushing deferred tree compaction (crosses into sparse!)
        let follow_tok = 41u32;
        let got_follow = model
            .forward_decode(&mut sess_tree, follow_tok, None)
            .unwrap();
        let ref_follow = model
            .forward_decode(&mut sess_ref, follow_tok, None)
            .unwrap();
        let cos_follow = min_row_cosine(&ref_follow, &got_follow, vocab);
        assert!(
            cos_follow >= 0.999,
            "post-tree follow-up decode ({kv_fmt:?}) cos={cos_follow}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn speculative_1sync_q4g64_matches_2sync_and_cpu_across_c1_c2_c4_full_and_partial_acceptance() {
    use metal::nn::encode_gdn_copy_f32;
    use qwen4::model::{Qwen4Spec1SyncLane, Qwen4SpecLaneInput};

    let fixture = build_synthetic_checkpoint_full(
        "spec_1sync_q4g64",
        LinearWeightMode::Affine {
            bits: QuantBits::Q4,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        false,
        false,
        0,
        64,
        true,
        &[2],
        512,
        true,
    );

    let mut model = Qwen4Model::open_with_kernels(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default().with_load_vision(false),
        &["gdn_copy_f32"],
    )
    .expect("open Qwen4Model with Q4G64 PLE");
    assert!(model.host_step_enabled());
    assert!(
        model.can_use_1sync_ple_gpu_gather(),
        "uniform Q4G64 PLE fixture must enable 1-sync GPU gather"
    );

    let vocab = model.text_config().vocab_size;
    let stride = 16usize;

    for lane_count in [1usize, 2, 4] {
        let mut sess_1sync: Vec<_> = (0..lane_count)
            .map(|_| model.create_session(64).unwrap())
            .collect();
        let mut sess_2sync: Vec<_> = (0..lane_count)
            .map(|_| model.create_session(64).unwrap())
            .collect();
        let mut sess_ref: Vec<_> = (0..lane_count)
            .map(|_| model.create_session(64).unwrap())
            .collect();

        for l in 0..lane_count {
            let prompt = [
                (3 + l * 7) as u32,
                (11 + l * 5) as u32,
                (19 + l * 3) as u32,
                (27 + l * 2) as u32,
                (35 + l) as u32,
            ];
            model
                .forward_prefill(&mut sess_1sync[l], &prompt, None, None)
                .unwrap();
            model
                .forward_prefill(&mut sess_2sync[l], &prompt, None, None)
                .unwrap();
            model
                .forward_prefill(&mut sess_ref[l], &prompt, None, None)
                .unwrap();
        }

        // 4 consecutive rounds mixing full acceptance (`keep == width`), partial rejection,
        // repeated tokens (PLE cache hits), cold tokens, and EOS token `15` context reset.
        let rounds: [Vec<(&[u32], usize)>; 4] = [
            vec![
                (&[5, 9, 13, 17][..], 4),  // FULL acceptance (`accepted == inflight`)
                (&[6, 15, 22, 29][..], 2), // partial + EOS reset
                (&[8, 12, 16, 20][..], 3), // partial
                (&[7, 14, 21, 28][..], 1), // reject at step 0
            ],
            vec![
                (&[17, 5, 9, 13][..], 2),   // PLE hits after FULL acceptance
                (&[15, 31, 33, 35][..], 4), // FULL acceptance across EOS reset
                (&[16, 24, 32, 40][..], 4), // FULL acceptance
                (&[7, 44, 48, 52][..], 3),  // partial
            ],
            vec![
                (&[9, 55, 60, 65][..], 4),
                (&[35, 70, 75, 80][..], 1),
                (&[40, 85, 90, 95][..], 2),
                (&[48, 100, 105, 110][..], 4),
            ],
            vec![
                (&[65, 5, 9, 13][..], 3),
                (&[70, 71, 72, 73][..], 3),
                (&[85, 86, 87, 88][..], 4),
                (&[110, 111, 112, 113][..], 2),
            ],
        ];

        let mut gpu_tokens = model.device().buffer(lane_count * stride * 4).unwrap();
        let captured_logits = model.device().buffer(lane_count * 4 * vocab * 4).unwrap();

        for (round_idx, round_all) in rounds.iter().enumerate() {
            let round = &round_all[..lane_count];
            let total_rows: usize = round.iter().map(|(toks, _)| toks.len()).sum();

            // Write strided verify tokens (matching `DraftSelectTreeWorkspace::verify_tokens`).
            let mut strided = vec![0u32; lane_count * stride];
            for (l, &(toks, _)) in round.iter().enumerate() {
                strided[l * stride..l * stride + toks.len()].copy_from_slice(toks);
            }
            let strided_bytes: Vec<u8> = strided.iter().flat_map(|t| t.to_le_bytes()).collect();
            gpu_tokens.write_range(0, &strided_bytes).unwrap();

            // Run 1-sync path.
            {
                let mut sync_lanes: Vec<Qwen4Spec1SyncLane<'_>> = sess_1sync
                    .iter_mut()
                    .enumerate()
                    .map(|(l, session)| Qwen4Spec1SyncLane {
                        session,
                        token_offset: l * stride,
                        width: round[l].0.len(),
                    })
                    .collect();
                model
                    .forward_speculative_lanes_1sync_with(
                        &mut sync_lanes,
                        &gpu_tokens,
                        |_model, _enc| Ok(()),
                        |enc, logits_buf| {
                            encode_gdn_copy_f32(
                                enc,
                                logits_buf,
                                &captured_logits,
                                total_rows * vocab,
                            )
                        },
                    )
                    .expect("1-sync speculative forward");
            }
            let logits_1sync = captured_logits.read_f32().unwrap();

            // Run 2-sync path on identical sessions.
            let logits_2sync = {
                let mut inputs: Vec<Qwen4SpecLaneInput<'_>> = sess_2sync
                    .iter_mut()
                    .enumerate()
                    .map(|(l, session)| Qwen4SpecLaneInput {
                        session,
                        token_ids: round[l].0,
                        positions: None,
                        tree: None,
                    })
                    .collect();
                model.forward_speculative_lanes(&mut inputs).unwrap()
            };

            // Finalize both paths (1-sync via `finish_speculative_lane_with_tokens`).
            for (l, &(toks, keep)) in round.iter().enumerate() {
                model
                    .finish_speculative_lane_with_tokens(&mut sess_1sync[l], &toks[..keep])
                    .unwrap();
                model
                    .finish_speculative_lane(&mut sess_2sync[l], keep)
                    .unwrap();
            }

            // Verify 1-sync matches 2-sync AND sequential decode on every accepted row.
            let mut row_off = 0usize;
            for (l, &(toks, keep)) in round.iter().enumerate() {
                for (r, &tok) in toks[..keep].iter().enumerate() {
                    let ref_row = model.forward_decode(&mut sess_ref[l], tok, None).unwrap();
                    let row_1 = &logits_1sync[(row_off + r) * vocab..(row_off + r + 1) * vocab];
                    let row_2 = &logits_2sync[(row_off + r) * vocab..(row_off + r + 1) * vocab];
                    let max_diff_12 = row_1
                        .iter()
                        .zip(row_2.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let cos_ref = min_row_cosine(&ref_row, row_1, vocab);
                    assert!(
                        max_diff_12 <= 1e-4,
                        "c={lane_count} round {round_idx} lane {l} row {r}: 1-sync vs 2-sync max_diff={max_diff_12}"
                    );
                    assert!(
                        cos_ref >= 0.9995,
                        "c={lane_count} round {round_idx} lane {l} row {r}: 1-sync vs decode cos={cos_ref}"
                    );
                }
                row_off += toks.len();
            }
        }
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn speculative_1sync_layer0_inline_and_multi_ple_layers_parity() {
    use metal::nn::encode_gdn_copy_f32;
    use qwen4::model::{Qwen4Spec1SyncLane, Qwen4SpecLaneInput};

    // `[1]` = Layer 0 PLE (HostStepMode::Inline); `[1, 3]` = multi-PLE (Layers 0 and 2).
    for (tag, ple_ids) in [
        ("spec_1sync_layer0_inline", &[1usize][..]),
        ("spec_1sync_multi_ple", &[1usize, 3][..]),
    ] {
        let fixture = build_synthetic_checkpoint_full(
            tag,
            LinearWeightMode::Affine {
                bits: QuantBits::Q4,
                group_size: 64,
            },
            MoeStorageKind::SwitchMlp,
            false,
            false,
            0,
            64,
            true,
            ple_ids,
            512,
            true,
        );
        let mut model = Qwen4Model::open_with_kernels(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default().with_load_vision(false),
            &["gdn_copy_f32"],
        )
        .expect("open Qwen4Model");
        assert!(model.can_use_1sync_ple_gpu_gather());

        let vocab = model.text_config().vocab_size;
        let mut s1 = model.create_session(64).unwrap();
        let mut s2 = model.create_session(64).unwrap();
        let prompt = [4u32, 9, 14, 21];
        model.forward_prefill(&mut s1, &prompt, None, None).unwrap();
        model.forward_prefill(&mut s2, &prompt, None, None).unwrap();

        let mut gpu_tokens = model.device().buffer(16 * 4).unwrap();
        let captured = model.device().buffer(4 * vocab * 4).unwrap();
        for (round_idx, &(toks, keep)) in [
            (&[7u32, 11, 15, 19][..], 4usize),
            (&[19u32, 23, 27, 31][..], 2usize),
            (&[23u32, 7, 11, 35][..], 3usize),
        ]
        .iter()
        .enumerate()
        {
            let bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            gpu_tokens.write_range(0, &bytes).unwrap();
            {
                let mut lanes = [Qwen4Spec1SyncLane {
                    session: &mut s1,
                    token_offset: 0,
                    width: toks.len(),
                }];
                model
                    .forward_speculative_lanes_1sync_with(
                        &mut lanes,
                        &gpu_tokens,
                        |_model, _enc| Ok(()),
                        |enc, logits_buf| {
                            encode_gdn_copy_f32(enc, logits_buf, &captured, toks.len() * vocab)
                        },
                    )
                    .unwrap();
            }
            let l1 = captured.read_f32().unwrap();
            let l2 = {
                let mut inp = [Qwen4SpecLaneInput {
                    session: &mut s2,
                    token_ids: toks,
                    positions: None,
                    tree: None,
                }];
                model.forward_speculative_lanes(&mut inp).unwrap()
            };
            model
                .finish_speculative_lane_with_tokens(&mut s1, &toks[..keep])
                .unwrap();
            model.finish_speculative_lane(&mut s2, keep).unwrap();

            for r in 0..keep {
                let a = &l1[r * vocab..(r + 1) * vocab];
                let b = &l2[r * vocab..(r + 1) * vocab];
                let max_diff = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= 1e-4,
                    "{tag} round {round_idx} row {r}: max_diff={max_diff}"
                );
            }
        }
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn bf16_indexer_prefill_decode_and_snapshot_round_trip_parity() {
    let fixture = build_synthetic_checkpoint(
        "bf16_indexer_e2e_parity",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;

    // Prefill > 16 tokens (19 tokens = 4 complete blocks + 3 trailing raw keys) so the
    // M > 16 BF16 prefill pipeline AND sparse indexer regime (4 > topk=2) both execute,
    // followed by a 5-token sparse chunk + 4 single-token decode steps.
    let prefix: Vec<u32> = (0..19u32).map(|i| 5 + ((i * 11) % 110)).collect();
    let chunk2: Vec<u32> = vec![42, 57, 73, 88, 103];
    let decodes: Vec<u32> = vec![19, 34, 61, 92];

    let mut full_tokens = Vec::new();
    full_tokens.extend_from_slice(&prefix);
    full_tokens.extend_from_slice(&chunk2);
    full_tokens.extend_from_slice(&decodes);

    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let cpu_all = fixture
        .cpu_model
        .forward(&full_tokens, None, &mut cpu_cache)
        .unwrap();

    // Forced FP32 activation mode must always select the FP32 QSA indexer fallback.
    let mut fp32_model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_activation_format(ActivationFormat::Fp32)
            .with_load_vision(false),
    )
    .expect("open FP32 Qwen4Model");
    assert_eq!(fp32_model.indexer_format(), QsaIndexerFormat::Fp32);
    let mut fp32_sess = fp32_model.create_session(64).unwrap();
    assert_eq!(fp32_sess.indexer_format(), QsaIndexerFormat::Fp32);

    let fp32_prefix = fp32_model
        .forward_prefill(&mut fp32_sess, &prefix, None, None)
        .unwrap();
    let fp32_snap = fp32_sess.snapshot().unwrap();
    assert_eq!(
        fp32_snap.qsa_layers[0].indexer.format(),
        QsaIndexerFormat::Fp32
    );
    let fp32_chunk2 = fp32_model
        .forward_prefill(&mut fp32_sess, &chunk2, None, None)
        .unwrap();
    let mut fp32_decodes = Vec::with_capacity(decodes.len() * vocab);
    for &tok in &decodes {
        fp32_decodes.extend_from_slice(
            &fp32_model
                .forward_decode(&mut fp32_sess, tok, None)
                .unwrap(),
        );
    }

    // Default / BF16 runtime enables `QsaIndexerBf16State` whenever Apple10+ Metal 4
    // block-sparse tensor kernels are supported.
    let mut bf16_model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_activation_format(ActivationFormat::Bf16)
            .with_load_vision(false),
    )
    .expect("open BF16 Qwen4Model");
    let mut bf16_sess = bf16_model.create_session(64).unwrap();
    assert_eq!(bf16_sess.indexer_format(), bf16_model.indexer_format());
    let device = metal::nn::Device::open(&[]).expect("open probe device");
    if device.supports_block_sparse_tensor() {
        assert_eq!(bf16_model.indexer_format(), QsaIndexerFormat::Bf16);
    }

    let bf16_prefix = bf16_model
        .forward_prefill(&mut bf16_sess, &prefix, None, None)
        .unwrap();

    // 1. Full snapshot (`QsaIndexerSnapshotState::Bf16` when active) round-trip + size check.
    let full_snap = bf16_sess.snapshot().unwrap();
    let full_snap_bytes = full_snap.to_bytes();
    let decoded_full = Qwen4SessionSnapshot::from_bytes(&full_snap_bytes).unwrap();
    assert_eq!(decoded_full, full_snap);
    if bf16_model.indexer_format() == QsaIndexerFormat::Bf16 {
        assert!(matches!(
            decoded_full.qsa_layers[0].indexer,
            QsaIndexerSnapshotState::Bf16(_)
        ));
        assert!(
            full_snap_bytes.len() < fp32_snap.to_bytes().len(),
            "BF16 indexer snapshot must serialize smaller than FP32 snapshot"
        );
        // Cross-format restore must be rejected cleanly.
        assert!(fp32_sess.restore(&decoded_full).is_err());
        let mut wrong_sess = bf16_model.create_session(64).unwrap();
        assert!(wrong_sess.restore(&fp32_snap).is_err());
    }

    // 2. Chunked snapshot round-trip (with 3 trailing unpooled raw keys: 19 % 4 == 3).
    let chunked_snap = bf16_sess.snapshot_chunked(&[], &[]).unwrap();
    let chunked_bytes = chunked_snap.to_bytes();
    let decoded_chunked = Qwen4ChunkedSnapshot::from_bytes(&chunked_bytes).unwrap();
    assert_eq!(decoded_chunked, chunked_snap);
    assert_eq!(decoded_chunked.indexer_format, bf16_model.indexer_format());
    if bf16_model.indexer_format() == QsaIndexerFormat::Bf16 {
        assert!(fp32_sess.restore_chunked(&decoded_chunked, None).is_err());
    }

    // 3. Continue uninterrupted BF16 session through sparse prefill chunk + decode steps.
    let bf16_chunk2 = bf16_model
        .forward_prefill(&mut bf16_sess, &chunk2, None, None)
        .unwrap();
    let mut bf16_decodes = Vec::with_capacity(decodes.len() * vocab);
    for &tok in &decodes {
        bf16_decodes.extend_from_slice(
            &bf16_model
                .forward_decode(&mut bf16_sess, tok, None)
                .unwrap(),
        );
    }

    // 4. Replay from full snapshot restore and chunked snapshot restore.
    let mut sess_from_full = bf16_model.create_session(64).unwrap();
    sess_from_full.restore(&decoded_full).unwrap();
    let full_rest_c2 = bf16_model
        .forward_prefill(&mut sess_from_full, &chunk2, None, None)
        .unwrap();
    let mut full_rest_dec = Vec::with_capacity(decodes.len() * vocab);
    for &tok in &decodes {
        full_rest_dec.extend_from_slice(
            &bf16_model
                .forward_decode(&mut sess_from_full, tok, None)
                .unwrap(),
        );
    }

    let mut sess_from_chunked = bf16_model.create_session(64).unwrap();
    sess_from_chunked
        .restore_chunked(&decoded_chunked, None)
        .unwrap();
    let chunked_rest_c2 = bf16_model
        .forward_prefill(&mut sess_from_chunked, &chunk2, None, None)
        .unwrap();
    let mut chunked_rest_dec = Vec::with_capacity(decodes.len() * vocab);
    for &tok in &decodes {
        chunked_rest_dec.extend_from_slice(
            &bf16_model
                .forward_decode(&mut sess_from_chunked, tok, None)
                .unwrap(),
        );
    }

    // Verify uninterrupted vs restored (both full & chunked) match tightly.
    for (tag, rest_c2, rest_dec) in [
        ("full_snapshot", &full_rest_c2, &full_rest_dec),
        ("chunked_snapshot", &chunked_rest_c2, &chunked_rest_dec),
    ] {
        let (c2_diff, c2_ok) = compare_logits(&bf16_chunk2, rest_c2, vocab);
        assert!(
            c2_diff < 2e-4 && c2_ok,
            "{tag} sparse chunk2 diverged: max_diff={c2_diff}, argmax={c2_ok}"
        );
        let (dec_diff, dec_ok) = compare_logits(&bf16_decodes, rest_dec, vocab);
        assert!(
            dec_diff < 2e-4 && dec_ok,
            "{tag} sparse decode diverged: max_diff={dec_diff}, argmax={dec_ok}"
        );
    }

    // Verify BF16 indexer matches BOTH FP32 GPU reference AND exact FP32 CPU reference.
    let cpu_prefix = &cpu_all[..prefix.len() * vocab];
    let cpu_chunk2 = &cpu_all[prefix.len() * vocab..(prefix.len() + chunk2.len()) * vocab];
    let cpu_decodes = &cpu_all[(prefix.len() + chunk2.len()) * vocab..];
    for (phase, bf16_out, fp32_out, cpu_out) in [
        ("prefix_m19", &bf16_prefix, &fp32_prefix, cpu_prefix),
        ("chunk2_sparse", &bf16_chunk2, &fp32_chunk2, cpu_chunk2),
        ("decode_sparse", &bf16_decodes, &fp32_decodes, cpu_decodes),
    ] {
        let cos_gpu = min_row_cosine(fp32_out, bf16_out, vocab);
        let (diff_gpu, argmax_gpu) = compare_logits(fp32_out, bf16_out, vocab);
        assert!(
            cos_gpu >= 0.9995 && argmax_gpu,
            "{phase}: BF16 vs FP32 GPU diverged: cos={cos_gpu}, max_diff={diff_gpu}, argmax={argmax_gpu}"
        );
        let cos_cpu = min_row_cosine(cpu_out, bf16_out, vocab);
        let (diff_cpu, argmax_cpu) = compare_logits(cpu_out, bf16_out, vocab);
        assert!(
            cos_cpu >= 0.9995 && argmax_cpu,
            "{phase}: BF16 GPU vs FP32 CPU diverged: cos={cos_cpu}, max_diff={diff_cpu}, argmax={argmax_cpu}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn q8g64_mlp_quad_r1_and_fused_shared_overlap_parity_vs_cpu() {
    // End-to-end Wave 1 Qwen4 MLP parity with:
    // - `num_experts = 128` (`use_only_m16` active on `tokens in 2..=32`)
    // - `router_gate`, `shared_gate_proj`, `shared_up_proj`, `shared_down_proj`, and
    //   `shared_expert_gate` all `Q8G64`
    // - routed experts (`switch_mlp.{gate,up,down}_proj`) all `Q4G64`
    // - `Separate { down: Q8G64, inject: Bf16 }` + `up: Q8G64` hyper-connections
    // Covers BOTH:
    // - `r = 1` decode: `encode_model_linear_siblings_raw_f16` -> `q8_matmul_row_quad` (4 Q8 legs)
    // - `r in {2, 8, 16, 24}`: `fused_q68_shared_overlap`
    //   (`q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` + `shared_down_proj` Q8 planar & row-major)
    let q8_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q8,
        group_size: 64,
    };
    let q4_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q4,
        group_size: 64,
    };
    let fixture = build_synthetic_checkpoint_inner(
        "wave1_q8_mlp_q4_moe_128e",
        q8_mode,
        MoeStorageKind::SwitchMlp,
        false,
        false,
        0,
        16,
        false,
        &[],
        128,
        false,
        SyntheticMlpOverrides {
            num_experts: Some(128),
            num_experts_per_tok: Some(4),
            moe_intermediate_size: Some(64),
            shared_expert_intermediate_size: Some(64),
            routed_expert_mode: Some(q4_mode),
            router_and_shared_gate_mode: Some(q8_mode),
            shared_expert_gate_mode: None,
            separate_hc_bf16_inject: true,
            ..SyntheticMlpOverrides::default()
        },
    );

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_activation_format(ActivationFormat::Auto)
            .with_load_vision(false)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
    )
    .expect("open Wave 1 Q8G64-MLP + Q4G64-MoE Qwen4Model");

    let vocab = fixture.cpu_model.config.vocab_size;
    let probe = metal::nn::Device::open(&[]).expect("open probe device");
    let is_tensor_ops =
        metal::nn::HardwareTier::from_device(&probe) == metal::nn::HardwareTier::TensorOps;
    drop(probe);

    for &tokens in &[1usize, 2, 8, 16, 24] {
        let prompt: Vec<u32> = (0..tokens).map(|i| ((i * 11 + 3) % vocab) as u32).collect();
        let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
        let cpu_logits = fixture
            .cpu_model
            .forward(&prompt, None, &mut cpu_cache)
            .unwrap();

        let mut sess = model.create_session(64).unwrap();
        let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
        let setting = metal::attribution::Setting {
            instrument: instrument.clone(),
            split: metal::attribution::Split::Off,
            wait_each: false,
        };
        let gpu_logits = metal::attribution::with_setting(setting, || {
            if tokens == 1 {
                model.forward_decode(&mut sess, prompt[0], None).unwrap()
            } else {
                model
                    .forward_prefill(&mut sess, &prompt, None, None)
                    .unwrap()
            }
        });
        let forwards = instrument.take_forwards();
        let mut total_dispatches: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for fwd in &forwards {
            for (k, &v) in &fwd.kernel_dispatches {
                *total_dispatches.entry(k.clone()).or_insert(0) += v;
            }
        }
        if tokens == 1 {
            // 4 layers: 4 attention quads (3 GDN + 1 QSA) + 4 MLP quads
            // (`router_gate`, `shared_gate_proj`, `shared_up_proj`, `shared_expert_gate`) = 8.
            assert!(
                total_dispatches
                    .get("q8_matmul_row_quad")
                    .copied()
                    .unwrap_or(0)
                    >= 8,
                "tokens=1 must dispatch q8_matmul_row_quad for all 4 attention + 4 MLP layers: {total_dispatches:?}"
            );
        } else if is_tensor_ops {
            // 4 layers: each layer hits `fused_q68_shared_overlap` -> Q8 fused gate+up+SwiGLU.
            assert_eq!(
                total_dispatches
                    .get(metal::nn::moe::Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL)
                    .copied()
                    .unwrap_or(0),
                4,
                "tokens={tokens} must dispatch Q8 fused shared gate+up+SwiGLU in all 4 layers: {total_dispatches:?}"
            );
        }

        let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
        let (max_diff, argmax_ok) = compare_logits(&cpu_logits, &gpu_logits, vocab);
        assert!(
            cos >= 0.9995 && argmax_ok,
            "Q8G64 MLP + Q4G64 128-expert MoE parity failed at tokens={tokens}: cos={cos}, max_diff={max_diff}, argmax_ok={argmax_ok}"
        );

        // Follow every multi-token prefill with `r = 1` decode steps to verify
        // `q8_matmul_row_quad` on populated state as well.
        if tokens == 8 {
            for (step, &tok) in [7u32, 19, 43].iter().enumerate() {
                let cpu_step = fixture
                    .cpu_model
                    .forward(&[tok], None, &mut cpu_cache)
                    .unwrap();
                let gpu_step = model.forward_decode(&mut sess, tok, None).unwrap();
                let step_cos = min_row_cosine(&cpu_step, &gpu_step, vocab);
                let (step_diff, step_ok) = compare_logits(&cpu_step, &gpu_step, vocab);
                assert!(
                    step_cos >= 0.9995 && step_ok,
                    "Q8G64 MLP r=1 decode step {step} after prefill failed: cos={step_cos}, max_diff={step_diff}, argmax_ok={step_ok}"
                );
            }
        }
    }
}

#[test]
fn tokenizer_parity_ignore_merges_combining_marks_and_pretokenize_regex() {
    use qwen4::chat::{Qwen4Tokenizer, DEFAULT_QWEN_SPLIT_PATTERN};

    fn encode_b64(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in input.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    let mut is_direct = [false; 256];
    for slot in &mut is_direct[33..=126] {
        *slot = true;
    }
    for slot in &mut is_direct[161..=172] {
        *slot = true;
    }
    for slot in &mut is_direct[174..=255] {
        *slot = true;
    }
    let mut byte_to_char = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0usize..256 {
        byte_to_char[b] = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
    }
    let to_bpe = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .map(|&b| byte_to_char[usize::from(b)])
            .collect()
    };

    let cjk = "网络安全"; // 4 CJK chars, 12 UTF-8 bytes, no 2-piece merge chain.
    let accent = "e\u{0301}";

    let mut tik_lines = Vec::new();
    for b in 0u8..=255 {
        tik_lines.push(format!("{} {b}", encode_b64(&[b])));
    }
    tik_lines.push(format!("{} 300", encode_b64(cjk.as_bytes())));
    tik_lines.push(format!("{} 301", encode_b64(accent.as_bytes())));
    let tik_dir = TempDir::new("tok_parity_tik");
    fs::write(tik_dir.path().join("tiktoken.model"), tik_lines.join("\n")).unwrap();
    fs::write(
        tik_dir.path().join("tokenizer_config.json"),
        json!({ "pretokenize_regex": DEFAULT_QWEN_SPLIT_PATTERN }).to_string(),
    )
    .unwrap();
    let tok_tik = Qwen4Tokenizer::open_dir(tik_dir.path()).unwrap();

    let mut vocab = Map::new();
    for b in 0u8..=255 {
        vocab.insert(byte_to_char[usize::from(b)].to_string(), json!(b as u32));
    }
    vocab.insert(to_bpe(cjk.as_bytes()), json!(300));
    vocab.insert(to_bpe(accent.as_bytes()), json!(301));
    let json_dir = TempDir::new("tok_parity_json");
    fs::write(
        json_dir.path().join("tokenizer.json"),
        json!({
            "version": "1.0",
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": DEFAULT_QWEN_SPLIT_PATTERN },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": vocab,
                "merges": []
            }
        })
        .to_string(),
    )
    .unwrap();
    let tok_json = Qwen4Tokenizer::open_dir(json_dir.path()).unwrap();

    for sample in [cjk, accent, "网络安全 e\u{0301}"] {
        let tik_ids = tok_tik.encode(sample).unwrap();
        let json_ids = tok_json.encode(sample).unwrap();
        assert_eq!(
            json_ids, tik_ids,
            "TokenizerJson(ignore_merges=true) must match Tiktoken bit-for-bit on {sample:?}"
        );
    }
    assert_eq!(tok_tik.encode(cjk).unwrap(), vec![300]);
    assert_eq!(tok_tik.encode(accent).unwrap(), vec![301]);
}

#[cfg(feature = "device-tests")]
#[test]
fn fused_router_and_quantized_shared_expert_gate_q5_q6_q8_gpu_parity_vs_cpu() {
    // Reference: Qwen4CpuModel FP32 oracle built from exact dequantized weights.
    // Tolerance: min row cosine >= 0.9995 and exact argmax parity across Q5/Q6/Q8
    // `shared_expert_gate` fused with BF16 `router_gate` at load time.
    let q4_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q4,
        group_size: 64,
    };

    for bits in [QuantBits::Q5, QuantBits::Q6, QuantBits::Q8] {
        let sg_mode = LinearWeightMode::Affine {
            bits,
            group_size: 64,
        };
        let tag = format!("fused_shared_gate_q{}", bits.bits());
        let fixture = build_synthetic_checkpoint_inner(
            &tag,
            q4_mode,
            MoeStorageKind::SwitchMlp,
            false,
            false,
            0,
            16,
            false,
            &[],
            128,
            false,
            SyntheticMlpOverrides {
                num_experts: Some(128),
                num_experts_per_tok: Some(4),
                moe_intermediate_size: Some(64),
                shared_expert_intermediate_size: Some(64),
                routed_expert_mode: Some(q4_mode),
                router_and_shared_gate_mode: None,
                shared_expert_gate_mode: Some(sg_mode),
                separate_hc_bf16_inject: false,
                ..SyntheticMlpOverrides::default()
            },
        );

        let mut model = Qwen4Model::open(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(KvFormat::Fp32)
                .with_activation_format(ActivationFormat::Auto)
                .with_load_vision(false)
                .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
        )
        .unwrap_or_else(|err| {
            panic!(
                "open fused Q{} shared_expert_gate model: {err}",
                bits.bits()
            )
        });

        let vocab = fixture.cpu_model.config.vocab_size;

        for &tokens in &[1usize, 4] {
            let prompt: Vec<u32> = (0..tokens).map(|i| ((i * 13 + 5) % vocab) as u32).collect();
            let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
            let cpu_logits = fixture
                .cpu_model
                .forward(&prompt, None, &mut cpu_cache)
                .unwrap();

            let mut sess = model.create_session(64).unwrap();
            let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
            let setting = metal::attribution::Setting {
                instrument: instrument.clone(),
                split: metal::attribution::Split::Off,
                wait_each: false,
            };
            let gpu_logits = metal::attribution::with_setting(setting, || {
                if tokens == 1 {
                    model.forward_decode(&mut sess, prompt[0], None).unwrap()
                } else {
                    model
                        .forward_prefill(&mut sess, &prompt, None, None)
                        .unwrap()
                }
            });
            let forwards = instrument.take_forwards();
            let mut total_dispatches: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            for fwd in &forwards {
                for (k, &v) in &fwd.kernel_dispatches {
                    *total_dispatches.entry(k.clone()).or_insert(0) += v;
                }
            }
            if tokens == 4 {
                let fused_dispatches = total_dispatches
                    .get(metal::nn::gated_hc::BF16_ROUTER_SHARED_GATE_F16X_KERNEL)
                    .copied()
                    .unwrap_or(0)
                    + total_dispatches
                        .get(metal::nn::gated_hc::BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL)
                        .copied()
                        .unwrap_or(0)
                    + total_dispatches
                        .get(metal::nn::gated_hc::BF16_ROUTER_SHARED_GATE_MMA_F32_KERNEL)
                        .copied()
                        .unwrap_or(0);
                assert_eq!(
                    fused_dispatches,
                    4,
                    "Q{} shared_expert_gate must fuse with BF16 router_gate and dispatch fused router+shared kernel in all 4 layers: {total_dispatches:?}",
                    bits.bits()
                );
                let prefix = format!("q{}_", bits.bits());
                let unfused_q_dispatches: usize = total_dispatches
                    .iter()
                    .filter(|(k, _)| k.starts_with(&prefix))
                    .map(|(_, &v)| v)
                    .sum();
                assert_eq!(
                    unfused_q_dispatches,
                    0,
                    "Q{} shared_expert_gate must not fall back to unfused {}* dispatch: {total_dispatches:?}",
                    bits.bits(),
                    prefix
                );
            }

            let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
            let (max_diff, argmax_ok) = compare_logits(&cpu_logits, &gpu_logits, vocab);
            assert!(
                cos >= 0.9995 && argmax_ok,
                "fused Q{} shared_expert_gate parity failed at tokens={tokens}: cos={cos}, max_diff={max_diff}, argmax_ok={argmax_ok}",
                bits.bits()
            );
        }
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn speculative_1sync_q5g64_and_q8g64_ple_matches_2sync_and_plain_decode_greedy_parity() {
    // Reference: 2-sync speculative verify and sequential plain decode on identical sessions.
    // Tolerance: 1-sync vs 2-sync max_diff <= 1e-4, 1-sync vs plain decode cos >= 0.9995,
    // and 100.0% exact greedy argmax parity across Q5G64 and Q8G64 PLE tables.
    use metal::nn::encode_gdn_copy_f32;
    use qwen4::model::{Qwen4Spec1SyncLane, Qwen4SpecLaneInput};

    let argmax = |row: &[f32]| -> usize {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .unwrap()
    };

    for ple_bits in [QuantBits::Q5, QuantBits::Q8] {
        let tag = format!("spec_1sync_ple_q{}", ple_bits.bits());
        let fixture = build_synthetic_checkpoint_inner(
            &tag,
            LinearWeightMode::Affine {
                bits: ple_bits,
                group_size: 64,
            },
            MoeStorageKind::SwitchMlp,
            false,
            false,
            0,
            64,
            true,
            &[2],
            512,
            false,
            SyntheticMlpOverrides {
                ple_affine_bits: Some(ple_bits),
                ..SyntheticMlpOverrides::default()
            },
        );

        let mut model = Qwen4Model::open_with_kernels(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_load_vision(false)
                .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
            &["gdn_copy_f32"],
        )
        .unwrap_or_else(|e| panic!("open Qwen4Model with Q{}G64 PLE: {e}", ple_bits.bits()));
        assert!(model.host_step_enabled());
        assert!(
            model.can_use_1sync_ple_gpu_gather(),
            "uniform Q{}G64 PLE fixture must enable 1-sync GPU gather",
            ple_bits.bits()
        );

        let vocab = model.text_config().vocab_size;
        let stride = 16usize;

        for lane_count in [1usize, 2] {
            let mut sess_1sync: Vec<_> = (0..lane_count)
                .map(|_| model.create_session(64).unwrap())
                .collect();
            let mut sess_2sync: Vec<_> = (0..lane_count)
                .map(|_| model.create_session(64).unwrap())
                .collect();
            let mut sess_ref: Vec<_> = (0..lane_count)
                .map(|_| model.create_session(64).unwrap())
                .collect();

            for l in 0..lane_count {
                let prompt = [
                    (3 + l * 7) as u32,
                    (11 + l * 5) as u32,
                    (19 + l * 3) as u32,
                    (27 + l * 2) as u32,
                ];
                model
                    .forward_prefill(&mut sess_1sync[l], &prompt, None, None)
                    .unwrap();
                model
                    .forward_prefill(&mut sess_2sync[l], &prompt, None, None)
                    .unwrap();
                model
                    .forward_prefill(&mut sess_ref[l], &prompt, None, None)
                    .unwrap();
            }

            let rounds: [Vec<(&[u32], usize)>; 3] = [
                vec![(&[5, 9, 13, 17][..], 4), (&[6, 15, 22, 29][..], 2)],
                vec![(&[17, 5, 9, 13][..], 2), (&[15, 31, 33, 35][..], 4)],
                vec![(&[9, 55, 60, 65][..], 4), (&[35, 70, 75, 80][..], 1)],
            ];

            let mut gpu_tokens = model.device().buffer(lane_count * stride * 4).unwrap();
            let captured_logits = model.device().buffer(lane_count * 4 * vocab * 4).unwrap();

            for (round_idx, round_all) in rounds.iter().enumerate() {
                let round = &round_all[..lane_count];
                let total_rows: usize = round.iter().map(|(toks, _)| toks.len()).sum();

                let mut strided = vec![0u32; lane_count * stride];
                for (l, &(toks, _)) in round.iter().enumerate() {
                    strided[l * stride..l * stride + toks.len()].copy_from_slice(toks);
                }
                let strided_bytes: Vec<u8> = strided.iter().flat_map(|t| t.to_le_bytes()).collect();
                gpu_tokens.write_range(0, &strided_bytes).unwrap();

                {
                    let mut sync_lanes: Vec<Qwen4Spec1SyncLane<'_>> = sess_1sync
                        .iter_mut()
                        .enumerate()
                        .map(|(l, session)| Qwen4Spec1SyncLane {
                            session,
                            token_offset: l * stride,
                            width: round[l].0.len(),
                        })
                        .collect();
                    model
                        .forward_speculative_lanes_1sync_tree_with(
                            &mut sync_lanes,
                            &gpu_tokens,
                            None,
                            |_model, _enc| Ok(()),
                            |enc, logits_buf| {
                                encode_gdn_copy_f32(
                                    enc,
                                    logits_buf,
                                    &captured_logits,
                                    total_rows * vocab,
                                )
                            },
                        )
                        .expect("1-sync tree speculative forward");
                }
                let logits_1sync = captured_logits.read_f32().unwrap();

                let logits_2sync = {
                    let mut inputs: Vec<Qwen4SpecLaneInput<'_>> = sess_2sync
                        .iter_mut()
                        .enumerate()
                        .map(|(l, session)| Qwen4SpecLaneInput {
                            session,
                            token_ids: round[l].0,
                            positions: None,
                            tree: None,
                        })
                        .collect();
                    model.forward_speculative_lanes(&mut inputs).unwrap()
                };

                for (l, &(toks, keep)) in round.iter().enumerate() {
                    model
                        .finish_speculative_lane_with_tokens(&mut sess_1sync[l], &toks[..keep])
                        .unwrap();
                    model
                        .finish_speculative_lane(&mut sess_2sync[l], keep)
                        .unwrap();
                }

                let mut row_off = 0usize;
                for (l, &(toks, keep)) in round.iter().enumerate() {
                    for (r, &tok) in toks[..keep].iter().enumerate() {
                        let ref_row = model.forward_decode(&mut sess_ref[l], tok, None).unwrap();
                        let row_1 = &logits_1sync[(row_off + r) * vocab..(row_off + r + 1) * vocab];
                        let row_2 = &logits_2sync[(row_off + r) * vocab..(row_off + r + 1) * vocab];
                        let max_diff_12 = row_1
                            .iter()
                            .zip(row_2.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let cos_ref = min_row_cosine(&ref_row, row_1, vocab);
                        assert!(
                            max_diff_12 <= 1e-4,
                            "Q{}G64 c={lane_count} round {round_idx} lane {l} row {r}: 1-sync vs 2-sync max_diff={max_diff_12}",
                            ple_bits.bits()
                        );
                        assert!(
                            cos_ref >= 0.9995,
                            "Q{}G64 c={lane_count} round {round_idx} lane {l} row {r}: 1-sync vs decode cos={cos_ref}",
                            ple_bits.bits()
                        );
                        assert_eq!(
                            argmax(row_1),
                            argmax(row_2),
                            "Q{}G64 greedy argmax mismatch vs 2-sync at round {round_idx} lane {l} row {r}",
                            ple_bits.bits()
                        );
                        assert_eq!(
                            argmax(row_1),
                            argmax(&ref_row),
                            "Q{}G64 greedy argmax mismatch vs plain decode at round {round_idx} lane {l} row {r}",
                            ple_bits.bits()
                        );
                    }
                    row_off += toks.len();
                }
            }
        }
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn bf16_trunk_and_q4g64_routed_experts_m1_and_m8_gpu_parity_vs_cpu() {
    // Reference: Qwen4CpuModel FP32 oracle built from exact dequantized weights in the
    // `4bit-dynamic-trunk` weight layout (BF16 GDN/QSA/MoE-shared/PLE-key-value trunk +
    // Q4G64 routed experts + Q4G64 PLE table).
    // Tolerance: min row cosine >= 0.9995 and 100.0% exact greedy argmax parity at M=1 and M=8.
    let q4_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q4,
        group_size: 64,
    };
    let fixture = build_synthetic_checkpoint_inner(
        "bf16_trunk_q4_routed",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
        0,
        64,
        true,
        &[2],
        512,
        false,
        SyntheticMlpOverrides {
            num_experts: Some(128),
            num_experts_per_tok: Some(4),
            moe_intermediate_size: Some(128),
            shared_expert_intermediate_size: Some(128),
            routed_expert_mode: Some(q4_mode),
            router_and_shared_gate_mode: None,
            shared_expert_gate_mode: None,
            separate_hc_bf16_inject: false,
            ple_affine_bits: Some(QuantBits::Q4),
            bf16_trunk_large_geometry: true,
            ..SyntheticMlpOverrides::default()
        },
    );

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_activation_format(ActivationFormat::Auto)
            .with_load_vision(false)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
    )
    .expect("open BF16-trunk + Q4G64-routed Qwen4Model");
    assert!(model.can_use_1sync_ple_gpu_gather());

    let vocab = fixture.cpu_model.config.vocab_size;
    let is_tensor_ops =
        metal::nn::HardwareTier::from_device(model.device()) == metal::nn::HardwareTier::TensorOps;

    for &tokens in &[1usize, 8] {
        let prompt: Vec<u32> = (0..tokens).map(|i| ((i * 11 + 3) % vocab) as u32).collect();
        let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
        let cpu_logits = fixture
            .cpu_model
            .forward(&prompt, None, &mut cpu_cache)
            .unwrap();

        let mut sess = model.create_session(64).unwrap();
        let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
        let setting = metal::attribution::Setting {
            instrument: instrument.clone(),
            split: metal::attribution::Split::Off,
            wait_each: false,
        };
        let gpu_logits = metal::attribution::with_setting(setting, || {
            if tokens == 1 {
                model.forward_decode(&mut sess, prompt[0], None).unwrap()
            } else {
                model
                    .forward_prefill(&mut sess, &prompt, None, None)
                    .unwrap()
            }
        });

        let forwards = instrument.take_forwards();
        let mut dispatches: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for fwd in &forwards {
            for (k, &v) in &fwd.kernel_dispatches {
                *dispatches.entry(k.clone()).or_insert(0) += v;
            }
        }
        if tokens == 1 {
            if is_tensor_ops {
                assert!(
                    dispatches
                        .get(metal::nn::quant_tensor::BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL)
                        .copied()
                        .unwrap_or(0)
                        >= 9,
                    "M=1 Apple10 PlanarBf16 trunk (GDN qkv|z|a|b, QSA q|k|v|ik, MoE shared gate|up, PLE key|value) must fuse via bf16_planar_sibling_gemv_r1_f32: {dispatches:?}"
                );
                assert!(
                    dispatches
                        .get(metal::nn::quant_tensor::BF16_PLANAR_GEMV_R1_F32_KERNEL)
                        .copied()
                        .unwrap_or(0)
                        >= 8,
                    "M=1 Apple10 PlanarBf16 single projections (GDN out_proj, QSA o_proj, MoE shared_down_proj) must dispatch bf16_planar_gemv_r1_f32: {dispatches:?}"
                );
            } else {
                assert!(
                    dispatches
                        .get(metal::nn::BF16_ROW_QUAD_KERNEL)
                        .copied()
                        .unwrap_or(0)
                        >= 4,
                    "M=1 BF16 trunk must fuse sibling quads via bf16_matmul_row_quad: {dispatches:?}"
                );
                assert!(
                    dispatches
                        .get(metal::nn::BF16_ROW_PAIR_KERNEL)
                        .copied()
                        .unwrap_or(0)
                        >= 1,
                    "M=1 BF16 PLE must fuse key/value pair via bf16_matmul_row_pair: {dispatches:?}"
                );
            }
        } else if is_tensor_ops {
            let planar_single = dispatches
                .get(metal::nn::quant_tensor::BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL)
                .copied()
                .unwrap_or(0)
                + dispatches
                    .get(metal::nn::quant_tensor::BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL)
                    .copied()
                    .unwrap_or(0);
            assert!(
                planar_single >= 8,
                "M=8 Apple10 BF16 trunk (GDN out_proj, QSA o_proj, MoE shared_down_proj) must dispatch bf16_planar_matmul_tensor_f16a_sk{{4,8}}_r8: {dispatches:?}"
            );
            assert!(
                dispatches
                    .get(
                        metal::nn::quant_tensor::BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                    )
                    .copied()
                    .unwrap_or(0)
                    >= 1,
                "M=8 Apple10 BF16 QSA q/k/v/idx_k must dispatch bf16_planar_sibling_matmul_tensor_f16a_sk4_r8: {dispatches:?}"
            );
            assert_eq!(
                dispatches
                    .get(metal::nn::GDN_NORM_SIGMOID_TO_F16_KERNEL)
                    .copied()
                    .unwrap_or(0),
                3,
                "M=8 Apple10 BF16 GDN out_proj must use gdn_norm_sigmoid_to_f16 in all 3 GDN layers: {dispatches:?}"
            );
            assert_eq!(
                dispatches
                    .get(metal::nn::MUL_SIGMOID_TO_F16_KERNEL)
                    .copied()
                    .unwrap_or(0),
                1,
                "M=8 Apple10 BF16 QSA o_proj must use mul_sigmoid_to_f16: {dispatches:?}"
            );
            assert_eq!(
                dispatches
                    .get(
                        metal::nn::quant_tensor::BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_M16_TO_F16_KERNEL,
                    )
                    .copied()
                    .unwrap_or(0),
                4,
                "M=8 Apple10 BF16 MoE must dispatch planar fused_bf16_shared_overlap in all 4 layers: {dispatches:?}"
            );
        }

        let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
        let (max_diff, argmax_ok) = compare_logits(&cpu_logits, &gpu_logits, vocab);
        assert!(
            cos >= 0.9995 && argmax_ok,
            "BF16-trunk + Q4G64-routed parity failed at M={tokens}: cos={cos}, max_diff={max_diff}, argmax_ok={argmax_ok}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn zero_split_multi_checkpoint_prefill_matches_split_passes_and_cpu() {
    // Reference: 3 separate split GPU prefill passes (`[0..64)`, `[64..96)`, `[96..115)`)
    // AND exact FP32 `Qwen4CpuModel` oracle across both `KvFormat::{Bf16, Int8}` and
    // both `Exact` FP32 and block-32 `Int8` GDN state capture.
    // Tolerance:
    //   - Unsplit vs split GPU logits & continuation logits: cosine >= 0.9999, exact argmax.
    //   - Unsplit vs CPU oracle: cosine >= 0.995, exact argmax.
    //   - Captured PLE conv_state / token_context, GDN conv_state, and QSA tail KV/indexer:
    //     unsplit vs split max abs diff <= 5e-4 (and exact PLE token_context).
    let fixture = build_synthetic_checkpoint(
        "zero_split_multi_ckpt",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
    );
    let vocab = fixture.cpu_model.config.vocab_size;
    let prompt_len = 115usize;
    let cont_len = 4usize;
    let all_tokens: Vec<u32> = (0..(prompt_len + cont_len))
        .map(|i| ((i * 17 + 5) % vocab) as u32)
        .collect();
    let prompt = &all_tokens[..prompt_len];
    let ckpt_depths = [64usize, 96, 115];

    // Precompute exact CPU reference logits at each checkpoint depth + 4-token continuations.
    let mut cpu_ckpt_logits: Vec<Vec<f32>> = Vec::new();
    let mut cpu_cont_logits: Vec<Vec<f32>> = Vec::new();
    let mut cpu_cache = Qwen4CpuCache::new(&fixture.cpu_model.config).unwrap();
    let mut prev = 0usize;
    for &d in &ckpt_depths {
        let seg_logits = fixture
            .cpu_model
            .forward(&prompt[prev..d], None, &mut cpu_cache)
            .unwrap();
        let last_start = (d - prev - 1) * vocab;
        cpu_ckpt_logits.push(seg_logits[last_start..last_start + vocab].to_vec());

        // Branch a continuation copy from this depth `d` on CPU.
        let mut branch_cache = cpu_cache.clone();
        let cont = fixture
            .cpu_model
            .forward(&all_tokens[d..d + cont_len], None, &mut branch_cache)
            .unwrap();
        let cont_last = (cont_len - 1) * vocab;
        cpu_cont_logits.push(cont[cont_last..cont_last + vocab].to_vec());
        prev = d;
    }

    for &kv_format in &[KvFormat::Bf16, KvFormat::Int8] {
        let mut model = Qwen4Model::open(
            fixture.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(kv_format)
                .with_activation_format(ActivationFormat::Auto)
                .with_load_vision(false),
        )
        .expect("open Qwen4Model for zero-split multi-checkpoint parity");

        for &gdn_i8 in &[false, true] {
            // Negative control: invalid checkpoint ordering / out-of-range row_end must be rejected.
            {
                let mut neg_sess = model.create_session(256).unwrap();
                let cap_a = model
                    .allocate_gpu_state_capture_with_gdn_i8(gdn_i8)
                    .unwrap();
                let cap_b = model
                    .allocate_gpu_state_capture_with_gdn_i8(gdn_i8)
                    .unwrap();
                let bad_order = [
                    Qwen4InLoopCheckpoint {
                        row_end: 96,
                        capture: &cap_a,
                    },
                    Qwen4InLoopCheckpoint {
                        row_end: 64,
                        capture: &cap_b,
                    },
                ];
                assert!(
                    model
                        .forward_prefill_with_checkpoints_graph(
                            &mut neg_sess,
                            prompt,
                            None,
                            None,
                            false,
                            &bad_order,
                            |_| Ok(()),
                        )
                        .is_err(),
                    "non-ascending row_end checkpoints must fail"
                );
                let bad_oob = [Qwen4InLoopCheckpoint {
                    row_end: prompt_len + 1,
                    capture: &cap_a,
                }];
                assert!(
                    model
                        .forward_prefill_with_checkpoints_graph(
                            &mut neg_sess,
                            prompt,
                            None,
                            None,
                            false,
                            &bad_oob,
                            |_| Ok(()),
                        )
                        .is_err(),
                    "row_end > input_ids.len() must fail"
                );
            }

            // 1. Reference: 3 separate split passes (`[0..64)`, `[64..96)`, `[96..115)`),
            //    capturing a checkpoint at each boundary and measuring continuation logits.
            let mut split_sess = model.create_session(256).unwrap();
            let mut split_caps: Vec<_> = (0..ckpt_depths.len())
                .map(|_| {
                    model
                        .allocate_gpu_state_capture_with_gdn_i8(gdn_i8)
                        .unwrap()
                })
                .collect();
            let mut split_snaps = Vec::with_capacity(ckpt_depths.len());
            let mut split_cont_logits = Vec::with_capacity(ckpt_depths.len());
            let mut split_final_logits = Vec::new();
            let mut split_prev = 0usize;
            for (idx, &d) in ckpt_depths.iter().enumerate() {
                split_caps[idx]
                    .prepare_qsa_capture(model.device(), &split_sess, 0, d)
                    .unwrap();
                let logits_opt = model
                    .forward_prefill_with_graph(
                        &mut split_sess,
                        &prompt[split_prev..d],
                        None,
                        None,
                        idx + 1 == ckpt_depths.len(),
                        Some(&split_caps[idx]),
                        |_| Ok(()),
                    )
                    .unwrap();
                if let Some(l) = logits_opt {
                    split_final_logits = l;
                }
                let meta = split_sess
                    .capture_gpu_host_meta(Vec::new(), Vec::new())
                    .unwrap();
                let (snap, i8_opt) = split_caps[idx].materialize_chunked(&meta).unwrap();

                // Restore into a clean session and run 4-token continuation.
                let mut cont_sess = model.create_session(256).unwrap();
                if let Some(ref i8_entries) = i8_opt {
                    cont_sess
                        .restore_chunked_i8_gdn(&snap, i8_entries, None)
                        .unwrap();
                } else {
                    cont_sess.restore_chunked(&snap, None).unwrap();
                }
                let cont_logits = model
                    .forward_prefill_last(&mut cont_sess, &all_tokens[d..d + cont_len], None, None)
                    .unwrap();
                split_snaps.push((snap, i8_opt));
                split_cont_logits.push(cont_logits);
                split_prev = d;
            }

            // 2. Zero-split single pass (`[0..115)`) capturing all 3 checkpoints `[64, 96, 115]` in-loop.
            let mut unsplit_sess = model.create_session(256).unwrap();
            let mut unsplit_caps: Vec<_> = (0..ckpt_depths.len())
                .map(|_| {
                    model
                        .allocate_gpu_state_capture_with_gdn_i8(gdn_i8)
                        .unwrap()
                })
                .collect();
            for (idx, &d) in ckpt_depths.iter().enumerate() {
                unsplit_caps[idx]
                    .prepare_qsa_capture(model.device(), &unsplit_sess, 0, d)
                    .unwrap();
            }
            let in_loop_ckpts: Vec<Qwen4InLoopCheckpoint<'_>> = ckpt_depths
                .iter()
                .enumerate()
                .map(|(idx, &d)| Qwen4InLoopCheckpoint {
                    row_end: d,
                    capture: &unsplit_caps[idx],
                })
                .collect();
            let unsplit_final_logits = model
                .forward_prefill_with_checkpoints_graph(
                    &mut unsplit_sess,
                    prompt,
                    None,
                    None,
                    true,
                    &in_loop_ckpts,
                    |_| Ok(()),
                )
                .unwrap()
                .expect("compute_last_logits = true");

            // Check final logits at token 114 vs split GPU AND CPU oracle.
            let cos_final_split = min_row_cosine(&split_final_logits, &unsplit_final_logits, vocab);
            let (diff_final_split, argmax_final_split) =
                compare_logits(&split_final_logits, &unsplit_final_logits, vocab);
            assert!(
                cos_final_split >= 0.9999 && argmax_final_split,
                "zero-split final logits vs 3-split failed (kv={}, gdn_i8={gdn_i8}): cos={cos_final_split}, max_diff={diff_final_split}",
                kv_format.as_str()
            );
            let cos_final_cpu = min_row_cosine(
                cpu_ckpt_logits.last().unwrap(),
                &unsplit_final_logits,
                vocab,
            );
            let (_, argmax_final_cpu) = compare_logits(
                cpu_ckpt_logits.last().unwrap(),
                &unsplit_final_logits,
                vocab,
            );
            assert!(
                cos_final_cpu >= 0.995 && argmax_final_cpu,
                "zero-split final logits vs CPU failed (kv={}, gdn_i8={gdn_i8}): cos={cos_final_cpu}",
                kv_format.as_str()
            );

            // Check every materialized interior & terminal checkpoint `[64, 96, 115]`.
            for (idx, &d) in ckpt_depths.iter().enumerate() {
                let meta = unsplit_sess
                    .capture_gpu_host_meta_at(d, prompt, Vec::new(), Vec::new())
                    .unwrap();
                let (u_snap, u_i8_opt) = unsplit_caps[idx].materialize_chunked(&meta).unwrap();
                let (ref s_snap, _) = split_snaps[idx];

                assert_eq!(u_snap.seq_len, d);
                assert_eq!(u_snap.positions, s_snap.positions);
                assert_eq!(u_snap.ple_layers.len(), s_snap.ple_layers.len());
                for (up, sp) in u_snap.ple_layers.iter().zip(&s_snap.ple_layers) {
                    assert_eq!(up.layer_idx, sp.layer_idx);
                    assert_eq!(
                        up.state.token_context, sp.state.token_context,
                        "PLE token_context mismatch at depth {d}"
                    );
                    let ple_diff = up
                        .state
                        .conv_state
                        .iter()
                        .zip(&sp.state.conv_state)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        ple_diff <= 5e-4,
                        "PLE conv_state diff={ple_diff} at depth {d} (kv={}, gdn_i8={gdn_i8})",
                        kv_format.as_str()
                    );
                }

                // Restore unsplit checkpoint into a clean session and run 4-token continuation.
                let mut cont_sess = model.create_session(256).unwrap();
                if let Some(ref i8_entries) = u_i8_opt {
                    cont_sess
                        .restore_chunked_i8_gdn(&u_snap, i8_entries, None)
                        .unwrap();
                } else {
                    cont_sess.restore_chunked(&u_snap, None).unwrap();
                }
                let u_cont_logits = model
                    .forward_prefill_last(&mut cont_sess, &all_tokens[d..d + cont_len], None, None)
                    .unwrap();

                let cos_cont_split = min_row_cosine(&split_cont_logits[idx], &u_cont_logits, vocab);
                let (diff_cont_split, argmax_cont_split) =
                    compare_logits(&split_cont_logits[idx], &u_cont_logits, vocab);
                assert!(
                    cos_cont_split >= 0.9999 && argmax_cont_split,
                    "zero-split ckpt depth {d} continuation vs split failed (kv={}, gdn_i8={gdn_i8}): cos={cos_cont_split}, max_diff={diff_cont_split}",
                    kv_format.as_str()
                );

                let cos_cont_cpu = min_row_cosine(&cpu_cont_logits[idx], &u_cont_logits, vocab);
                let (_, argmax_cont_cpu) =
                    compare_logits(&cpu_cont_logits[idx], &u_cont_logits, vocab);
                assert!(
                    cos_cont_cpu >= 0.995 && argmax_cont_cpu,
                    "zero-split ckpt depth {d} continuation vs CPU failed (kv={}, gdn_i8={gdn_i8}): cos={cos_cont_cpu}",
                    kv_format.as_str()
                );
            }
        }
    }
}

#[cfg(feature = "device-tests")]
fn read_buffer_f32(buf: &Buffer, count: usize) -> Result<Vec<f32>, GpuError> {
    buf.read_range_f32(0, count)
}

#[cfg(feature = "device-tests")]
fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[cfg(feature = "device-tests")]
fn cpu_matmul_nt(x: &[f32], w: &[f32], rows: usize, out_f: usize, in_f: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let mut acc = 0.0f64;
            for c in 0..in_f {
                acc += f64::from(xr[c]) * f64::from(wr[c]);
            }
            out[r * out_f + o] = acc as f32;
        }
    }
    out
}

#[cfg(feature = "device-tests")]
#[test]
fn skip_lm_head_repack_preserves_row_major_lm_head_and_saves_mxu_bytes() {
    let fx = build_synthetic_checkpoint(
        "skip_lm_head_repack_q4g64",
        LinearWeightMode::Affine {
            bits: QuantBits::Q4,
            group_size: 64,
        },
        MoeStorageKind::SwitchMlp,
        true,
        false,
    );
    let h = fx.cpu_model.config.hidden_size;
    let vocab = fx.cpu_model.config.vocab_size;

    let mut model_default =
        Qwen4Model::open(fx.dir.path(), Qwen4RuntimeOptions::default()).unwrap();
    let model_decision = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default().with_skip_lm_head_repack(true),
    )
    .unwrap();

    let supports_mxu = model_default.device().supports_w4a8_mxu();
    if supports_mxu {
        assert!(
            model_default.is_lm_head_repacked(),
            "default Q4G64 Qwen4Model must MXU-repack lm_head on Apple10"
        );
        assert!(
            !model_decision.is_lm_head_repacked(),
            "skip_lm_head_repack=true must keep lm_head in row-major storage"
        );
        assert!(
            model_default.is_hyper_connection_mixer_mxu(),
            "default model must MXU-repack hyper_connection_mixer"
        );
        assert!(
            model_decision.is_hyper_connection_mixer_mxu(),
            "skip_lm_head_repack=true must NOT skip hyper_connection_mixer MXU repacking"
        );
    } else {
        assert!(!model_default.is_lm_head_repacked());
        assert!(!model_decision.is_lm_head_repacked());
    }

    let gather_tokens: [u32; 4] = [0, (vocab - 1) as u32, 7, 42];
    let mut tok_buf_default = model_default
        .device()
        .buffer(gather_tokens.len() * std::mem::size_of::<u32>())
        .unwrap();
    tok_buf_default.write_u32(&gather_tokens).unwrap();
    let out_buf_default = model_default
        .device()
        .buffer(gather_tokens.len() * h * std::mem::size_of::<f32>())
        .unwrap();

    let default_gather_res = {
        let enc = model_default.device().encode().unwrap();
        let res = model_default.encode_lm_head_gather(
            &enc,
            &tok_buf_default,
            &out_buf_default,
            gather_tokens.len(),
        );
        if res.is_ok() {
            enc.finish().unwrap();
        }
        res
    };
    if supports_mxu {
        assert!(
            matches!(default_gather_res, Err(GpuError::Encode(_))),
            "encode_lm_head_gather on MXU-repacked lm_head must return Err(GpuError::Encode), got {default_gather_res:?}"
        );
    } else {
        assert!(default_gather_res.is_ok());
    }

    let mut tok_buf_dec = model_decision
        .device()
        .buffer(gather_tokens.len() * std::mem::size_of::<u32>())
        .unwrap();
    tok_buf_dec.write_u32(&gather_tokens).unwrap();
    let out_buf_dec = model_decision
        .device()
        .buffer(gather_tokens.len() * h * std::mem::size_of::<f32>())
        .unwrap();
    {
        let enc = model_decision.device().encode().unwrap();
        model_decision
            .encode_lm_head_gather(&enc, &tok_buf_dec, &out_buf_dec, gather_tokens.len())
            .expect("decision mode encode_lm_head_gather must succeed");
        enc.finish().unwrap();
    }
    let gathered = read_buffer_f32(&out_buf_dec, gather_tokens.len() * h).unwrap();
    let mut expected = Vec::with_capacity(gather_tokens.len() * h);
    for &t in &gather_tokens {
        let idx = t as usize;
        expected.extend_from_slice(&fx.cpu_model.lm_head[idx * h..(idx + 1) * h]);
    }
    let diff = max_abs_diff_f32(&gathered, &expected);
    assert!(
        diff <= 1e-6,
        "decision mode Q4G64 lm_head gather max_abs_diff={diff}"
    );

    // Generative backward compatibility check on model_default.
    let prompt: Vec<u32> = (0..12).map(|i| (i * 5 + 3) % vocab as u32).collect();
    let mut sess = model_default.create_session(64).unwrap();
    let gpu_logits = model_default
        .forward_prefill_last(&mut sess, &prompt, None, None)
        .unwrap();
    let mut cpu_cache = Qwen4CpuCache::new(&fx.cpu_model.config).unwrap();
    let cpu_logits = fx.cpu_model.forward(&prompt, None, &mut cpu_cache).unwrap();
    let cpu_last = &cpu_logits[(prompt.len() - 1) * vocab..];
    let (logit_diff, argmax_ok) = compare_logits(&gpu_logits, cpu_last, vocab);
    assert!(
        argmax_ok && logit_diff < 0.05,
        "default generative forward_prefill_last regression: max_diff={logit_diff}, argmax_ok={argmax_ok}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn encode_lm_head_gather_all_five_dtypes_exact_parity() {
    let cases: [(&str, LinearWeightMode); 6] = [
        ("bf16", LinearWeightMode::Bf16),
        (
            "q4g64",
            LinearWeightMode::Affine {
                bits: QuantBits::Q4,
                group_size: 64,
            },
        ),
        (
            "q5g64",
            LinearWeightMode::Affine {
                bits: QuantBits::Q5,
                group_size: 64,
            },
        ),
        (
            "q6g64",
            LinearWeightMode::Affine {
                bits: QuantBits::Q6,
                group_size: 64,
            },
        ),
        (
            "q8g64",
            LinearWeightMode::Affine {
                bits: QuantBits::Q8,
                group_size: 64,
            },
        ),
        (
            "q8g128",
            LinearWeightMode::Affine {
                bits: QuantBits::Q8,
                group_size: 128,
            },
        ),
    ];

    for (label, mode) in cases {
        let fx = build_synthetic_checkpoint(
            &format!("lm_head_gather_{label}"),
            mode,
            MoeStorageKind::SwitchMlp,
            true,
            false,
        );
        let h = fx.cpu_model.config.hidden_size;
        let vocab = fx.cpu_model.config.vocab_size;

        let model = Qwen4Model::open(
            fx.dir.path(),
            Qwen4RuntimeOptions::default().with_skip_lm_head_repack(true),
        )
        .unwrap();
        assert!(
            !model.is_lm_head_repacked(),
            "{label}: lm_head must stay row-major with skip_lm_head_repack=true"
        );

        let tokens: [u32; 6] = [0, (vocab - 1) as u32, 7, 7, 13, 42];
        let mut tok_buf = model
            .device()
            .buffer(tokens.len() * std::mem::size_of::<u32>())
            .unwrap();
        tok_buf.write_u32(&tokens).unwrap();
        let out_buf = model
            .device()
            .buffer(tokens.len() * h * std::mem::size_of::<f32>())
            .unwrap();

        {
            let enc = model.device().encode().unwrap();
            model
                .encode_lm_head_gather(&enc, &tok_buf, &out_buf, tokens.len())
                .unwrap_or_else(|e| panic!("{label}: encode_lm_head_gather failed: {e}"));
            enc.finish().unwrap();
        }
        let gathered = read_buffer_f32(&out_buf, tokens.len() * h).unwrap();

        let mut expected_lm_head = Vec::with_capacity(tokens.len() * h);
        let mut embed_rows = Vec::with_capacity(tokens.len() * h);
        for &tok in &tokens {
            let idx = tok as usize;
            expected_lm_head.extend_from_slice(&fx.cpu_model.lm_head[idx * h..(idx + 1) * h]);
            embed_rows.extend_from_slice(&fx.cpu_model.embed_tokens[idx * h..(idx + 1) * h]);
        }

        let diff_lm_head = max_abs_diff_f32(&gathered, &expected_lm_head);
        assert!(
            diff_lm_head <= 1e-6,
            "{label}: gathered lm_head max_abs_diff={diff_lm_head} (expected <= 1e-6)"
        );
        let diff_embed = max_abs_diff_f32(&gathered, &embed_rows);
        assert!(
            diff_embed > 0.05,
            "{label}: gathered rows too close to embed_tokens (diff={diff_embed}); expected distinct lm_head"
        );

        // Negative assertions: rows == 0 and undersized output buffer return Err(GpuError::Encode).
        let short_out = model
            .device()
            .buffer((tokens.len() * h - 1) * std::mem::size_of::<f32>())
            .unwrap();
        let enc = model.device().encode().unwrap();
        let err_zero = model.encode_lm_head_gather(&enc, &tok_buf, &out_buf, 0);
        assert!(
            matches!(err_zero, Err(GpuError::Encode(_))),
            "{label}: rows=0 must return Err(GpuError::Encode), got {err_zero:?}"
        );
        let err_short = model.encode_lm_head_gather(&enc, &tok_buf, &short_out, tokens.len());
        assert!(
            matches!(
                err_short,
                Err(GpuError::RangeOutOfBounds { .. } | GpuError::Encode(_))
            ),
            "{label}: short out buffer must return Err(RangeOutOfBounds|Encode), got {err_short:?}"
        );
        drop(enc);
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn forward_prefill_post_hc_with_tail_matches_cpu_and_full_forward_across_regimes() {
    assert_eq!(QWEN4_PREFILL_CHUNK_TOKENS, 2048);

    for (label, mode) in [
        ("bf16", LinearWeightMode::Bf16),
        (
            "q4g64",
            LinearWeightMode::Affine {
                bits: QuantBits::Q4,
                group_size: 64,
            },
        ),
    ] {
        let fx = build_synthetic_checkpoint(
            &format!("post_hc_regimes_{label}"),
            mode,
            MoeStorageKind::SwitchMlp,
            true,
            false,
        );
        let h = fx.cpu_model.config.hidden_size;
        let vocab = fx.cpu_model.config.vocab_size;

        let mut model_decision = Qwen4Model::open(
            fx.dir.path(),
            Qwen4RuntimeOptions::default().with_skip_lm_head_repack(true),
        )
        .unwrap();
        let mut model_full =
            Qwen4Model::open(fx.dir.path(), Qwen4RuntimeOptions::default()).unwrap();
        let initial_logit_rows = model_decision.scratch_logit_rows();
        assert_eq!(initial_logit_rows, 16);

        // Regime sweep covering M=1, M<=16, M<=64 W4A16 HC, and M>64 Apple10 RawBf16Act BF16 pipeline.
        for &rows in &[1usize, 7, 32, 64, 96] {
            let tokens: Vec<u32> = (0..rows).map(|i| ((i * 11 + 5) % vocab) as u32).collect();

            let mut cpu_cache = Qwen4CpuCache::new(&fx.cpu_model.config).unwrap();
            let cpu_hidden = fx
                .cpu_model
                .forward_post_hc_with_vision_embeddings(&tokens, None, None, &mut cpu_cache)
                .unwrap();

            let mut sess_dec = model_decision.create_session(256).unwrap();
            let dst_buf = model_decision
                .device()
                .buffer(rows * h * std::mem::size_of::<f32>())
                .unwrap();
            let tail_copy_buf = model_decision
                .device()
                .buffer(rows * h * std::mem::size_of::<f32>())
                .unwrap();

            model_decision
                .forward_prefill_post_hc_with_tail(
                    &mut sess_dec,
                    &tokens,
                    None,
                    None,
                    &dst_buf,
                    0,
                    None,
                    |enc, dst_view| {
                        encode_copy_f32(enc, dst_view, &tail_copy_buf, rows * h)?;
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(sess_dec.seq_len(), rows);
            assert_eq!(
                model_decision.scratch_logit_rows(),
                initial_logit_rows,
                "{label} rows={rows}: skip_lm_head must NOT grow logits_out scratch"
            );

            let gpu_hidden = read_buffer_f32(&dst_buf, rows * h).unwrap();
            let tail_copied = read_buffer_f32(&tail_copy_buf, rows * h).unwrap();
            assert_eq!(
                max_abs_diff_f32(&gpu_hidden, &tail_copied),
                0.0,
                "{label} rows={rows}: tail closure must see exact dst_view in same command buffer"
            );

            // Direct GPU-to-GPU post-HC hidden parity against full forward_prefill using external capture.
            let last_layer = model_full.text_config().num_hidden_layers - 1;
            let cap_buf = model_full
                .device()
                .buffer(rows * h * std::mem::size_of::<f32>())
                .unwrap();
            let cap_view = model_full
                .device()
                .buffer_view(&cap_buf, 0, cap_buf.len())
                .unwrap();
            model_full
                .configure_external_capture_slots(&[last_layer], rows, vec![cap_view])
                .unwrap();
            let mut sess_cap = model_full.create_session(256).unwrap();
            let full_logits = model_full
                .forward_prefill(&mut sess_cap, &tokens, None, None)
                .unwrap();
            let cap_hidden = read_buffer_f32(&cap_buf, rows * h).unwrap();
            model_full.set_external_capture_enabled(false);
            let gpu_vs_gpu_diff = max_abs_diff_f32(&gpu_hidden, &cap_hidden);
            assert!(
                gpu_vs_gpu_diff <= 1e-5,
                "{label} rows={rows}: post-HC dst_view vs full forward_prefill captured hidden diff={gpu_vs_gpu_diff}"
            );

            // Compare directly against CPU post-HC hidden states.
            let hidden_cpu_diff = max_abs_diff_f32(&gpu_hidden, &cpu_hidden);
            let hidden_cpu_cos = min_row_cosine(&gpu_hidden, &cpu_hidden, h);
            let projected_logits =
                cpu_matmul_nt(&gpu_hidden, &fx.cpu_model.lm_head, rows, vocab, h);
            let (proj_diff, proj_argmax) = compare_logits(&projected_logits, &full_logits, vocab);
            let proj_cos = min_row_cosine(&projected_logits, &full_logits, vocab);
            // Compute average per-row cosine against CPU to distinguish single-token
            // discrete MoE/QSA top-k tie-breaks on synthetic random weights from drift.
            let mean_cpu_cos: f64 = gpu_hidden
                .chunks_exact(h)
                .zip(cpu_hidden.chunks_exact(h))
                .map(|(a, b)| min_row_cosine(a, b, h))
                .sum::<f64>()
                / (rows as f64);
            eprintln!(
                "[T2 Test #4] {label} rows={rows}: gpu_vs_full_hidden={gpu_vs_gpu_diff:.3e}, gpu_vs_cpu_hidden={hidden_cpu_diff:.3e} (min_cos={hidden_cpu_cos:.6}, mean_cos={mean_cpu_cos:.6}), proj_vs_full_logits={proj_diff:.3e} (cos={proj_cos:.6}, argmax={proj_argmax})"
            );
            if matches!(mode, LinearWeightMode::Bf16) {
                if rows <= 32 {
                    assert!(
                        hidden_cpu_diff <= 1e-2 && hidden_cpu_cos >= 0.9999,
                        "{label} rows={rows}: GPU post-HC vs CPU post-HC max_abs_diff={hidden_cpu_diff}, min_cos={hidden_cpu_cos}"
                    );
                } else {
                    assert!(
                        hidden_cpu_cos >= 0.999 && mean_cpu_cos >= 0.9999,
                        "{label} rows={rows}: GPU post-HC vs CPU post-HC min_cos={hidden_cpu_cos}, mean_cos={mean_cpu_cos}"
                    );
                }
            } else if rows <= 64 {
                assert!(
                    hidden_cpu_diff <= 1e-2 && hidden_cpu_cos >= 0.9999,
                    "{label} rows={rows}: GPU post-HC vs CPU post-HC max_abs_diff={hidden_cpu_diff}, min_cos={hidden_cpu_cos}"
                );
            } else {
                assert!(
                    mean_cpu_cos >= 0.999 && hidden_cpu_cos >= 0.98,
                    "{label} rows={rows}: GPU post-HC vs CPU post-HC min_cos={hidden_cpu_cos}, mean_cos={mean_cpu_cos}"
                );
            }
            assert!(
                proj_argmax && proj_cos >= 0.9999 && proj_diff <= 5e-3,
                "{label} rows={rows}: projected post-HC logits vs forward_prefill diff={proj_diff} (cos={proj_cos}, argmax={proj_argmax})"
            );
        }

        // Negative bounds check: undersized dst buffer returns InvalidShape without mutating session.
        let mut sess_neg = model_decision.create_session(256).unwrap();
        let short_dst = model_decision
            .device()
            .buffer(3 * h * std::mem::size_of::<f32>())
            .unwrap();
        let err = model_decision.forward_prefill_post_hc_with_tail(
            &mut sess_neg,
            &[1, 2, 3, 4],
            None,
            None,
            &short_dst,
            0,
            None,
            |_, _| Ok(()),
        );
        assert!(matches!(err, Err(Qwen4ModelError::InvalidShape { .. })));
        assert_eq!(sess_neg.seq_len(), 0);

        // Multi-chunk [0..64] + [64..140] with PLE read-ahead + Qwen4GpuStateCapture -> restore_chunked parity.
        let total = 140usize;
        let split = 64usize;
        let all_tokens: Vec<u32> = (0..total).map(|i| ((i * 7 + 1) % vocab) as u32).collect();

        let mut sess_chunked = model_decision.create_session(256).unwrap();
        let mut cap = model_decision.allocate_gpu_state_capture().unwrap();
        cap.prepare_qsa_capture(model_decision.device(), &sess_chunked, 0, split)
            .unwrap();
        let combined_dst = model_decision
            .device()
            .buffer(total * h * std::mem::size_of::<f32>())
            .unwrap();

        model_decision.schedule_next_chunk_ple_readahead(&all_tokens[split..]);
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut sess_chunked,
                &all_tokens[..split],
                None,
                None,
                &combined_dst,
                0,
                Some(&cap),
                |_, _| Ok(()),
            )
            .unwrap();
        let meta = sess_chunked
            .capture_gpu_host_meta(Vec::new(), Vec::new())
            .unwrap();
        let (snap, i8_opt) = cap.materialize_chunked(&meta).unwrap();
        assert!(i8_opt.is_none(), "exact FP32 capture must not quantize GDN");

        model_decision.cancel_ple_chunk_readahead();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut sess_chunked,
                &all_tokens[split..],
                None,
                None,
                &combined_dst,
                split,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        let chunked_hidden = read_buffer_f32(&combined_dst, total * h).unwrap();

        // Restore snapshot into fresh session and run tail [64..140].
        let mut sess_restored = model_decision.create_session(256).unwrap();
        sess_restored.restore_chunked(&snap, None).unwrap();
        let tail_dst = model_decision
            .device()
            .buffer((total - split) * h * std::mem::size_of::<f32>())
            .unwrap();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut sess_restored,
                &all_tokens[split..],
                None,
                None,
                &tail_dst,
                0,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        let restored_tail = read_buffer_f32(&tail_dst, (total - split) * h).unwrap();
        let snap_diff = max_abs_diff_f32(&restored_tail, &chunked_hidden[split * h..]);
        assert!(
            snap_diff <= 1e-5,
            "{label}: restored snapshot tail vs continuous chunked tail max_abs_diff={snap_diff}"
        );

        // Also check M <= 64 vs M > 64 crossover (for T6 diagnostics):
        // Compare unsplit [0..96] (M=96 > 64) vs [0..32] + [32..96] (M=64 <= 64) and [0..32] + [32..100] (M=68 > 64).
        let tokens_100: Vec<u32> = (0..100).map(|i| ((i * 13 + 2) % vocab) as u32).collect();
        let mut s_unsplit_96 = model_decision.create_session(256).unwrap();
        let b_unsplit_96 = model_decision
            .device()
            .buffer(96 * h * std::mem::size_of::<f32>())
            .unwrap();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut s_unsplit_96,
                &tokens_100[..96],
                None,
                None,
                &b_unsplit_96,
                0,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        let h_unsplit_96 = read_buffer_f32(&b_unsplit_96, 96 * h).unwrap();

        let mut s_split_64 = model_decision.create_session(256).unwrap();
        let b_split_64 = model_decision
            .device()
            .buffer(96 * h * std::mem::size_of::<f32>())
            .unwrap();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut s_split_64,
                &tokens_100[..32],
                None,
                None,
                &b_split_64,
                0,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut s_split_64,
                &tokens_100[32..96],
                None,
                None,
                &b_split_64,
                32,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        let h_split_64 = read_buffer_f32(&b_split_64, 96 * h).unwrap();
        let cross_diff_64 = max_abs_diff_f32(&h_unsplit_96[32 * h..], &h_split_64[32 * h..]);

        let mut s_unsplit_100 = model_decision.create_session(256).unwrap();
        let b_unsplit_100 = model_decision
            .device()
            .buffer(100 * h * std::mem::size_of::<f32>())
            .unwrap();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut s_unsplit_100,
                &tokens_100,
                None,
                None,
                &b_unsplit_100,
                0,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        let h_unsplit_100 = read_buffer_f32(&b_unsplit_100, 100 * h).unwrap();

        let mut s_split_68 = model_decision.create_session(256).unwrap();
        let b_split_68 = model_decision
            .device()
            .buffer(100 * h * std::mem::size_of::<f32>())
            .unwrap();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut s_split_68,
                &tokens_100[..32],
                None,
                None,
                &b_split_68,
                0,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        model_decision
            .forward_prefill_post_hc_with_tail(
                &mut s_split_68,
                &tokens_100[32..100],
                None,
                None,
                &b_split_68,
                32,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
        let h_split_68 = read_buffer_f32(&b_split_68, 100 * h).unwrap();
        let same_regime_diff_68 = max_abs_diff_f32(&h_unsplit_100[32 * h..], &h_split_68[32 * h..]);
        eprintln!(
            "[T2 crossover observation] {label}: unsplit(96) vs 32+64(<=64) max_abs_diff={cross_diff_64:.6e}, unsplit(100) vs 32+68(>64) max_abs_diff={same_regime_diff_68:.6e}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn forward_prefill_post_hc_gpu_vision_spans_multi_image_parity() {
    let fx = build_synthetic_checkpoint(
        "post_hc_gpu_vision_spans",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        true,
        true,
    );
    let h = fx.cpu_model.config.hidden_size;
    let vis_cfg = fx.vision_cfg.as_ref().unwrap();
    let vis_cpu = fx.vision_cpu.as_ref().unwrap();
    let patch_dim = vis_cfg.patch_dim().unwrap();

    let mut model = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_skip_lm_head_repack(true)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    let mut arena = Qwen4VisionScratchArena::new();

    let g0 = VisionGrid::new(1, 4, 4, vis_cfg.spatial_merge_size).unwrap();
    let g1 = VisionGrid::new(1, 2, 4, vis_cfg.spatial_merge_size).unwrap();
    let p0 = det_vec(g0.patch_rows() * patch_dim, 4101, 0.5);
    let p1 = det_vec(g1.patch_rows() * patch_dim, 4102, 0.5);

    let (buf0, rows0) = model
        .encode_vision_patches_to_buffer_with_arena(&mut arena, &p0, &[g0])
        .unwrap();
    let (buf1, rows1) = model
        .encode_vision_patches_to_buffer_with_arena(&mut arena, &p1, &[g1])
        .unwrap();
    assert_eq!(rows0, 4);
    assert_eq!(rows1, 2);

    let host_vis0 = read_buffer_f32(&buf0, rows0 * h).unwrap();
    let host_vis1 = read_buffer_f32(&buf1, rows1 * h).unwrap();

    // Build a 14-token multimodal prompt: [text, text, img0(4), text, text, img1(2), text, text, text, text]
    let img_tok = model.config().image_token_id;
    let input_ids: Vec<u32> = vec![
        5, 6, img_tok, img_tok, img_tok, img_tok, 7, 8, img_tok, img_tok, 9, 10, 11, 12,
    ];
    let positions: Vec<[i32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 3, 2],
        [2, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
        [6, 6, 6],
        [6, 6, 7],
        [8, 8, 8],
        [9, 9, 9],
        [10, 10, 10],
        [11, 11, 11],
    ];

    let spans = [
        GpuVisionSpan {
            features: &buf0,
            feature_row_offset: 0,
            dst_token_offset: 2,
            rows: rows0,
        },
        GpuVisionSpan {
            features: &buf1,
            feature_row_offset: 0,
            dst_token_offset: 8,
            rows: rows1,
        },
    ];

    let mut sess_gpu_spans = model.create_session(64).unwrap();
    let dst_gpu_spans = model
        .device()
        .buffer(input_ids.len() * h * std::mem::size_of::<f32>())
        .unwrap();
    model
        .forward_prefill_post_hc_with_tail(
            &mut sess_gpu_spans,
            &input_ids,
            Some(&positions),
            Some(Qwen4VisionInput::GpuSpans(&spans)),
            &dst_gpu_spans,
            0,
            None,
            |_, _| Ok(()),
        )
        .unwrap();
    let hidden_gpu_spans = read_buffer_f32(&dst_gpu_spans, input_ids.len() * h).unwrap();

    // Host(VisionInjection) path with identical GPU vision features must be bit-for-bit identical.
    let mut host_indices = Vec::new();
    let mut host_embs = Vec::new();
    for i in 0..rows0 {
        host_indices.push(2 + i);
    }
    host_embs.extend_from_slice(&host_vis0);
    for i in 0..rows1 {
        host_indices.push(8 + i);
    }
    host_embs.extend_from_slice(&host_vis1);

    let mut sess_host_vis = model.create_session(64).unwrap();
    let dst_host_vis = model
        .device()
        .buffer(input_ids.len() * h * std::mem::size_of::<f32>())
        .unwrap();
    model
        .forward_prefill_post_hc_with_tail(
            &mut sess_host_vis,
            &input_ids,
            Some(&positions),
            Some(Qwen4VisionInput::Host(VisionInjection {
                token_indices: &host_indices,
                embeddings: &host_embs,
            })),
            &dst_host_vis,
            0,
            None,
            |_, _| Ok(()),
        )
        .unwrap();
    let hidden_host_vis = read_buffer_f32(&dst_host_vis, input_ids.len() * h).unwrap();

    assert_eq!(
        max_abs_diff_f32(&hidden_gpu_spans, &hidden_host_vis),
        0.0,
        "GpuSpans vs Host(VisionInjection) must be bit-for-bit identical"
    );

    // Compare against CPU reference using CPU vision tower features.
    let cpu_vis0 = vision_forward_cpu(vis_cfg, vis_cpu, &p0, &[g0]).unwrap();
    let cpu_vis1 = vision_forward_cpu(vis_cfg, vis_cpu, &p1, &[g1]).unwrap();
    let mut cpu_embs = Vec::new();
    cpu_embs.extend_from_slice(&cpu_vis0);
    cpu_embs.extend_from_slice(&cpu_vis1);
    let mut cpu_cache = Qwen4CpuCache::new(&fx.cpu_model.config).unwrap();
    let cpu_hidden = fx
        .cpu_model
        .forward_post_hc_with_vision_embeddings(
            &input_ids,
            Some(&positions),
            Some((&host_indices, &cpu_embs)),
            &mut cpu_cache,
        )
        .unwrap();
    let cpu_diff = max_abs_diff_f32(&hidden_gpu_spans, &cpu_hidden);
    assert!(
        cpu_diff < 2e-2,
        "multimodal GpuSpans GPU vs CPU post-HC max_abs_diff={cpu_diff}"
    );

    // Negative validations: zero rows, overlapping spans, out-of-bounds feature_row_offset, dst overflow.
    let bad_cases: [(&str, Vec<GpuVisionSpan<'_>>); 4] = [
        (
            "zero_rows",
            vec![GpuVisionSpan {
                features: &buf0,
                feature_row_offset: 0,
                dst_token_offset: 2,
                rows: 0,
            }],
        ),
        (
            "overlapping_spans",
            vec![
                GpuVisionSpan {
                    features: &buf0,
                    feature_row_offset: 0,
                    dst_token_offset: 2,
                    rows: 4,
                },
                GpuVisionSpan {
                    features: &buf1,
                    feature_row_offset: 0,
                    dst_token_offset: 5,
                    rows: 2,
                },
            ],
        ),
        (
            "oob_feature_offset",
            vec![GpuVisionSpan {
                features: &buf1,
                feature_row_offset: 1,
                dst_token_offset: 8,
                rows: 2,
            }],
        ),
        (
            "oob_dst_offset",
            vec![GpuVisionSpan {
                features: &buf0,
                feature_row_offset: 0,
                dst_token_offset: 12,
                rows: 4,
            }],
        ),
    ];

    for (name, bad_spans) in bad_cases {
        let mut s = model.create_session(64).unwrap();
        let res = model.forward_prefill_post_hc_with_tail(
            &mut s,
            &input_ids,
            Some(&positions),
            Some(Qwen4VisionInput::GpuSpans(&bad_spans)),
            &dst_gpu_spans,
            0,
            None,
            |_, _| Ok(()),
        );
        assert!(
            matches!(res, Err(Qwen4ModelError::InvalidShape { .. })),
            "{name}: expected Err(InvalidShape), got {res:?}"
        );
        assert_eq!(
            s.seq_len(),
            0,
            "{name}: validation failure must not mutate session.seq_len()"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn model_vision_scratch_arena_zero_alloc_reuse_and_isolation() {
    let fx = build_synthetic_checkpoint(
        "model_vision_arena_reuse",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        true,
        true,
    );
    let vis_cfg = fx.vision_cfg.as_ref().unwrap();
    let patch_dim = vis_cfg.patch_dim().unwrap();
    let out_hidden = vis_cfg.out_hidden_size;

    let model = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default().with_skip_lm_head_repack(true),
    )
    .unwrap();

    let g_large = VisionGrid::new(1, 4, 4, vis_cfg.spatial_merge_size).unwrap();
    let g_small = VisionGrid::new(1, 2, 2, vis_cfg.spatial_merge_size).unwrap();
    let g_med = VisionGrid::new(1, 2, 4, vis_cfg.spatial_merge_size).unwrap();

    let p0 = det_vec(g_large.patch_rows() * patch_dim, 5101, 0.4);
    let p1 = det_vec(g_small.patch_rows() * patch_dim, 5102, 0.4);
    let p2 = det_vec(g_med.patch_rows() * patch_dim, 5103, 0.4);
    let p3 = det_vec(g_large.patch_rows() * patch_dim, 5104, 0.4);

    let r0 = model.encode_vision_patches(&p0, &[g_large]).unwrap();
    let r1 = model.encode_vision_patches(&p1, &[g_small]).unwrap();
    let r2 = model.encode_vision_patches(&p2, &[g_med]).unwrap();
    let r3 = model.encode_vision_patches(&p3, &[g_large]).unwrap();

    let mut arena = Qwen4VisionScratchArena::new();
    let (b0, n0) = model
        .encode_vision_patches_to_buffer_with_arena(&mut arena, &p0, &[g_large])
        .unwrap();
    arena.reset_allocation_count();
    let (b1, n1) = model
        .encode_vision_patches_to_buffer_with_arena(&mut arena, &p1, &[g_small])
        .unwrap();
    let (b2, n2) = model
        .encode_vision_patches_to_buffer_with_arena(&mut arena, &p2, &[g_med])
        .unwrap();
    let (b3, n3) = model
        .encode_vision_patches_to_buffer_with_arena(&mut arena, &p3, &[g_large])
        .unwrap();

    assert_eq!(arena.allocation_count(), 0);
    assert_eq!(
        max_abs_diff_f32(&read_buffer_f32(&b0, n0 * out_hidden).unwrap(), &r0),
        0.0
    );
    assert_eq!(
        max_abs_diff_f32(&read_buffer_f32(&b1, n1 * out_hidden).unwrap(), &r1),
        0.0
    );
    assert_eq!(
        max_abs_diff_f32(&read_buffer_f32(&b2, n2 * out_hidden).unwrap(), &r2),
        0.0
    );
    assert_eq!(
        max_abs_diff_f32(&read_buffer_f32(&b3, n3 * out_hidden).unwrap(), &r3),
        0.0
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn qwen4_in_loop_gdn_wy_bf16_segmented_parity_and_host_meta_slicing() {
    let q4_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q4,
        group_size: 64,
    };
    let fixture = build_synthetic_checkpoint_inner(
        "in-loop-wy-bf16-parity",
        LinearWeightMode::Bf16,
        MoeStorageKind::SwitchMlp,
        false,
        false,
        0,
        64,
        true,
        &[2],
        512,
        false,
        SyntheticMlpOverrides {
            num_experts: Some(16),
            num_experts_per_tok: Some(4),
            moe_intermediate_size: Some(128),
            shared_expert_intermediate_size: Some(128),
            routed_expert_mode: Some(q4_mode),
            router_and_shared_gate_mode: None,
            shared_expert_gate_mode: None,
            separate_hc_bf16_inject: false,
            ple_affine_bits: Some(QuantBits::Q4),
            bf16_trunk_large_geometry: true,
            ..SyntheticMlpOverrides::default()
        },
    );

    let mut model = Qwen4Model::open(
        fixture.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_activation_format(ActivationFormat::Auto)
            .with_load_vision(false),
    )
    .expect("open large-geometry Qwen4Model for wy_bf16_out in-loop parity");

    let vocab = fixture.cpu_model.config.vocab_size;
    let hidden = model.config().text.hidden_size;
    let total_rows = 256usize;
    let split_depth = 128usize;
    let prompt: Vec<u32> = (0..total_rows)
        .map(|i| ((i * 19 + 7) % vocab) as u32)
        .collect();
    let hidden_bytes = total_rows * hidden * std::mem::size_of::<f32>();

    // 1. Unsplit reference `[0..256)` with zero in-loop checkpoints.
    let unsplit_dst = model.device().buffer(hidden_bytes).unwrap();
    let mut unsplit_sess = model.create_session(256).unwrap();
    model
        .forward_prefill_post_hc_with_checkpoints_and_tail(
            &mut unsplit_sess,
            &prompt,
            None,
            None,
            &unsplit_dst,
            0,
            &[],
            |_, _| Ok(()),
        )
        .unwrap();
    let unsplit_hidden = read_buffer_f32(&unsplit_dst, total_rows * hidden).unwrap();

    // 2. Single-pass segmented in-loop `[0..256)` capturing checkpoints at `64` and `128`
    //    (all segments `64, 64, 128 >= 64` -> enables `wy_bf16_out = true`).
    let seg_dst = model.device().buffer(hidden_bytes).unwrap();
    let mut seg_sess = model.create_session(256).unwrap();
    let mut cap_64 = model.allocate_gpu_state_capture().unwrap();
    let mut cap_128 = model.allocate_gpu_state_capture().unwrap();
    cap_64
        .prepare_qsa_capture(model.device(), &seg_sess, 0, 64)
        .unwrap();
    cap_128
        .prepare_qsa_capture(model.device(), &seg_sess, 0, split_depth)
        .unwrap();
    let in_loop_ckpts = [
        Qwen4InLoopCheckpoint {
            row_end: 64,
            capture: &cap_64,
        },
        Qwen4InLoopCheckpoint {
            row_end: split_depth,
            capture: &cap_128,
        },
    ];
    model
        .forward_prefill_post_hc_with_checkpoints_and_tail(
            &mut seg_sess,
            &prompt,
            None,
            None,
            &seg_dst,
            0,
            &in_loop_ckpts,
            |_, _| Ok(()),
        )
        .unwrap();
    let seg_hidden = read_buffer_f32(&seg_dst, total_rows * hidden).unwrap();

    let diff_seg_vs_unsplit = max_abs_diff_f32(&seg_hidden, &unsplit_hidden);
    assert!(
        diff_seg_vs_unsplit <= 1e-5,
        "segmented in-loop wy_bf16_out post-HC hidden diff vs unsplit = {diff_seg_vs_unsplit:.6e} > 1e-5"
    );

    // 3. Split reference `[0..128)` -> terminal capture -> compare `capture_gpu_host_meta_at(128)`
    //    and replay `[128..256)` from the interior checkpoint captured during step 2.
    let split_prefix_dst = model
        .device()
        .buffer(split_depth * hidden * std::mem::size_of::<f32>())
        .unwrap();
    let mut split_sess = model.create_session(256).unwrap();
    let mut split_cap = model.allocate_gpu_state_capture().unwrap();
    split_cap
        .prepare_qsa_capture(model.device(), &split_sess, 0, split_depth)
        .unwrap();
    model
        .forward_prefill_post_hc_with_tail(
            &mut split_sess,
            &prompt[..split_depth],
            None,
            None,
            &split_prefix_dst,
            0,
            Some(&split_cap),
            |_, _| Ok(()),
        )
        .unwrap();
    let split_meta = split_sess
        .capture_gpu_host_meta(Vec::new(), Vec::new())
        .unwrap();
    let (split_snap, _) = split_cap.materialize_chunked(&split_meta).unwrap();

    let interior_meta = seg_sess
        .capture_gpu_host_meta_at(split_depth, &prompt[..split_depth], Vec::new(), Vec::new())
        .unwrap();
    assert_eq!(interior_meta.seq_len, split_depth);
    assert_eq!(interior_meta.positions, split_meta.positions);
    assert_eq!(
        interior_meta.ple_token_contexts,
        split_meta.ple_token_contexts
    );
    let (interior_snap, _) = cap_128.materialize_chunked(&interior_meta).unwrap();
    assert_eq!(interior_snap.seq_len, split_snap.seq_len);
    assert_eq!(interior_snap.positions, split_snap.positions);

    let tail_rows = total_rows - split_depth;
    let tail_dst = model
        .device()
        .buffer(tail_rows * hidden * std::mem::size_of::<f32>())
        .unwrap();
    let mut replay_sess = model.create_session(256).unwrap();
    replay_sess.restore_chunked(&interior_snap, None).unwrap();
    model
        .forward_prefill_post_hc_with_tail(
            &mut replay_sess,
            &prompt[split_depth..],
            None,
            None,
            &tail_dst,
            0,
            None,
            |_, _| Ok(()),
        )
        .unwrap();
    let replay_tail_hidden = read_buffer_f32(&tail_dst, tail_rows * hidden).unwrap();
    let seg_tail_hidden = &seg_hidden[split_depth * hidden..];
    let diff_replay_vs_seg = max_abs_diff_f32(&replay_tail_hidden, seg_tail_hidden);
    let diff_replay_vs_unsplit =
        max_abs_diff_f32(&replay_tail_hidden, &unsplit_hidden[split_depth * hidden..]);
    assert!(
        diff_replay_vs_seg <= 1e-5 && diff_replay_vs_unsplit <= 1e-5,
        "replayed interior checkpoint tail diff: vs_seg={diff_replay_vs_seg:.6e}, vs_unsplit={diff_replay_vs_unsplit:.6e} (> 1e-5)"
    );
}

#[cfg(feature = "device-tests")]
fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty row")
        .0
}

#[cfg(feature = "device-tests")]
#[test]
fn streamed_all_layouts_zero_cold_open_g128_f16_f32_norm_and_piggybacked_tail_promotion() {
    // Reference: Qwen4CpuModel exact dequantized FP32 oracle across all 3 MoE storage layouts
    // (`SwitchMlp`, `FusedGateUp`, `PerExpert`) and precision/metadata combinations including
    // `G128 -> G64` + `F16`/`F32 -> BF16` lazy metadata normalization AND rare piggybacked
    // Identity-Slot tail promotion.
    // Tolerance: min row cosine >= 0.9995 and 100.0% exact greedy argmax parity before, on,
    // and after hardware promotion.
    let cases = [
        (
            "stream_switch_q4g64",
            LinearWeightMode::Affine {
                bits: QuantBits::Q4,
                group_size: 64,
            },
            MoeStorageKind::SwitchMlp,
            "BF16",
        ),
        (
            "stream_fused_q5g128_f16",
            LinearWeightMode::Affine {
                bits: QuantBits::Q5,
                group_size: 128,
            },
            MoeStorageKind::FusedGateUp,
            "F16",
        ),
        (
            "stream_per_expert_q8g128_f32",
            LinearWeightMode::Affine {
                bits: QuantBits::Q8,
                group_size: 128,
            },
            MoeStorageKind::PerExpert,
            "F32",
        ),
        (
            "stream_switch_bf16",
            LinearWeightMode::Bf16,
            MoeStorageKind::SwitchMlp,
            "BF16",
        ),
    ];

    for (tag, mode, moe_kind, scale_dtype) in cases {
        let fx = build_synthetic_checkpoint_inner(
            tag,
            mode,
            moe_kind,
            false,
            false,
            0,
            16,
            false,
            &[2],
            128,
            false,
            SyntheticMlpOverrides {
                num_experts: Some(8),
                num_experts_per_tok: Some(2),
                moe_intermediate_size: Some(128),
                shared_expert_intermediate_size: Some(128),
                routed_scale_dtype: Some(scale_dtype),
                ..SyntheticMlpOverrides::default()
            },
        );
        let vocab = fx.cpu_model.config.vocab_size;

        // Default `Auto` on a small checkpoint opens in Identity-Slot lazy mode with 0 cold reads!
        let mut model = Qwen4Model::open(
            fx.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(KvFormat::Fp32)
                .with_load_vision(false)
                .with_expert_residency(qwen4::ExpertResidencyPolicy::Auto),
        )
        .unwrap_or_else(|e| panic!("{tag}: open streamed model failed: {e}"));

        assert!(
            model.is_expert_streamed(),
            "{tag}: Auto must open in default-lazy Streamed mode"
        );
        assert!(
            !model.is_fully_promoted_resident(),
            "{tag}: must not be promoted before any forward"
        );
        assert_eq!(
            model.expert_io_total_bytes_read(),
            0,
            "{tag}: open() must read 0 cold expert payload bytes"
        );
        assert_eq!(
            model.expert_cache_resident_counts(),
            vec![0; 4],
            "{tag}: all layer caches must start empty at open()"
        );

        let mut cpu_cache = Qwen4CpuCache::new(&fx.cpu_model.config).unwrap();
        let mut gpu_sess = model.create_session(64).unwrap();

        // Step token-by-token so Identity-Slot caches fill organically, crossing the
        // piggybacked tail promotion threshold (`resident_count -> 8`) and continuing
        // past promotion into the zero-indirection `FullResident` GPU path!
        // Step 0 while unpromoted must use `device.encode_plain()` (0 attributed forwards).
        let unpromoted_inst = std::sync::Arc::new(metal::attribution::Instrument::new());
        let unpromoted_setting = metal::attribution::Setting {
            instrument: unpromoted_inst.clone(),
            split: metal::attribution::Split::Off,
            wait_each: false,
        };
        let mut saw_unpromoted = false;
        let mut saw_promoted = false;
        for step in 0..24usize {
            let tok = ((step * 7 + 3) % vocab) as u32;
            let cpu_logits = fx.cpu_model.forward(&[tok], None, &mut cpu_cache).unwrap();
            let gpu_logits = if step == 0 {
                metal::attribution::with_setting(unpromoted_setting.clone(), || {
                    model.forward_decode(&mut gpu_sess, tok, None).unwrap()
                })
            } else {
                model.forward_decode(&mut gpu_sess, tok, None).unwrap()
            };
            if step == 0 {
                assert!(
                    unpromoted_inst.take_forwards().is_empty(),
                    "{tag}: unpromoted forward must open plain encoder without attribution"
                );
            }
            assert_eq!(
                model.expert_cache_pinned_slot_count(),
                0,
                "{tag}: leaked pins at decode step {step}"
            );
            let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
            assert!(
                cos >= 0.9995,
                "{tag}: decode step {step} cosine={cos} < 0.9995 (promoted={})",
                model.is_fully_promoted_resident()
            );
            assert_eq!(
                argmax(&gpu_logits),
                argmax(&cpu_logits),
                "{tag}: decode step {step} greedy argmax mismatch (promoted={})",
                model.is_fully_promoted_resident()
            );
            if model.is_fully_promoted_resident() {
                saw_promoted = true;
            } else {
                saw_unpromoted = true;
            }
        }
        assert!(
            saw_unpromoted || model.expert_io_total_bytes_read() > 0,
            "{tag}: expected on-demand expert reads during warmup"
        );
        assert!(
            saw_promoted,
            "{tag}: Identity-Slot Auto model should promote all 4 layers within 24 decode steps (promoted_layers={}, counts={:?})",
            model.expert_promoted_layer_count(),
            model.expert_cache_resident_counts()
        );
        // Once fully promoted, subsequent decode must perform 0 additional NVMe bytes read
        // and restore full Metal attribution (`device.encode()`).
        let bytes_after_promo = model.expert_io_total_bytes_read();
        let promoted_inst = std::sync::Arc::new(metal::attribution::Instrument::new());
        let promoted_setting = metal::attribution::Setting {
            instrument: promoted_inst.clone(),
            split: metal::attribution::Split::Off,
            wait_each: false,
        };
        for step in 24..30usize {
            let tok = ((step * 11 + 5) % vocab) as u32;
            let cpu_logits = fx.cpu_model.forward(&[tok], None, &mut cpu_cache).unwrap();
            let gpu_logits = if step == 24 {
                metal::attribution::with_setting(promoted_setting.clone(), || {
                    model.forward_decode(&mut gpu_sess, tok, None).unwrap()
                })
            } else {
                model.forward_decode(&mut gpu_sess, tok, None).unwrap()
            };
            if step == 24 {
                let fwds = promoted_inst.take_forwards();
                assert_eq!(
                    fwds.len(),
                    1,
                    "{tag}: fully promoted forward must restore Metal attribution"
                );
                assert!(
                    !fwds[0].kernel_dispatches.is_empty(),
                    "{tag}: promoted attributed forward must record kernel dispatches"
                );
            }
            let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
            assert!(
                cos >= 0.9995 && argmax(&gpu_logits) == argmax(&cpu_logits),
                "{tag}: post-promotion step {step} parity failed (cos={cos})"
            );
        }
        assert_eq!(
            model.expert_io_total_bytes_read(),
            bytes_after_promo,
            "{tag}: promoted FullResident path must read 0 additional bytes from disk"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn streamed_vs_resident_cap_matrix_bf16_and_w4a8_and_hotset_v2_prewarm() {
    // Reference: ForceResident Qwen4Model GPU output (and Qwen4CpuModel).
    // Verifies 100% Auto promotion, 50%, 25%, and `slots == top_k` floor caps across
    // `ActivationFormat::Bf16` and `ActivationFormat::Auto` (including M=128 W4A8 prefill),
    // live `resident_bytes().gpu_total()` accounting, and v2 `ExpertHotsetProfile` (`sorted_mass`)
    // export + `prewarm_expert_hotset`.
    let q4_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q4,
        group_size: 64,
    };
    let fx = build_synthetic_checkpoint_inner(
        "stream_cap_matrix",
        q4_mode,
        MoeStorageKind::SwitchMlp,
        false,
        false,
        0,
        16,
        false,
        &[2],
        128,
        false,
        SyntheticMlpOverrides {
            num_experts: Some(16),
            num_experts_per_tok: Some(2),
            moe_intermediate_size: Some(64),
            shared_expert_intermediate_size: Some(64),
            ..SyntheticMlpOverrides::default()
        },
    );
    let weights = qwen4::Qwen4Weights::open(fx.dir.path()).unwrap();
    let disk_index = weights.build_expert_disk_index().unwrap();
    let bpe = disk_index[0].bytes_per_expert;
    let num_layers = 4usize;
    let vocab = fx.cpu_model.config.vocab_size;

    let mut ref_model = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_activation_format(ActivationFormat::Auto)
            .with_load_vision(false)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    assert!(!ref_model.is_expert_streamed());
    assert!(ref_model.is_fully_promoted_resident());
    let resident_gpu_bytes = ref_model.resident_bytes().gpu_total();

    let prefill_128: Vec<u32> = (0..128).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
    let decode_toks: [u32; 6] = [5, 11, 17, 23, 29, 35];

    let mut ref_sess = ref_model.create_session(192).unwrap();
    let ref_prefill = ref_model
        .forward_prefill(&mut ref_sess, &prefill_128, None, None)
        .unwrap();
    let mut ref_dec = Vec::new();
    for &tok in &decode_toks {
        ref_dec.push(ref_model.forward_decode(&mut ref_sess, tok, None).unwrap());
    }

    // Cap matrix: 100% (None -> Auto Identity-Slot), 50% (8 slots), 25% (4 slots), top_k floor (2 slots).
    let caps: [(&str, Option<usize>, ActivationFormat); 5] = [
        ("auto_100pct_auto_act", None, ActivationFormat::Auto),
        (
            "cap_50pct_auto_act",
            Some(num_layers * 8 * bpe),
            ActivationFormat::Auto,
        ),
        (
            "cap_25pct_bf16_act",
            Some(num_layers * 4 * bpe),
            ActivationFormat::Bf16,
        ),
        (
            "cap_topk_floor_auto_act",
            Some(num_layers * 2 * bpe),
            ActivationFormat::Auto,
        ),
        (
            "cap_topk_floor_bf16_act",
            Some(num_layers * 2 * bpe),
            ActivationFormat::Bf16,
        ),
    ];

    let mut gpu_totals = Vec::new();
    let mut exported_profile = None;
    for (label, cap_bytes, act_fmt) in caps {
        let mut model = Qwen4Model::open(
            fx.dir.path(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(KvFormat::Fp32)
                .with_activation_format(act_fmt)
                .with_load_vision(false)
                .with_expert_residency(qwen4::ExpertResidencyPolicy::Auto)
                .with_auto_expert_pool_cap_bytes(cap_bytes),
        )
        .unwrap_or_else(|e| panic!("{label}: open failed: {e}"));

        assert!(model.is_expert_streamed());
        assert_eq!(model.expert_io_total_bytes_read(), 0);
        let pool_ws_bytes = model.expert_stream_pool_and_workspace_bytes();
        assert!(pool_ws_bytes > 0);
        let total_gpu = model.resident_bytes().gpu_total();
        assert!(
            total_gpu >= pool_ws_bytes as u64,
            "{label}: resident_bytes().gpu_total()={total_gpu} must include stream pool+ws ({pool_ws_bytes})"
        );
        gpu_totals.push((label, total_gpu));

        let mut sess = model.create_session(192).unwrap();
        let got_prefill = model
            .forward_prefill(&mut sess, &prefill_128, None, None)
            .unwrap();
        assert_eq!(model.expert_cache_pinned_slot_count(), 0);
        let cos_pf = min_row_cosine(
            &ref_prefill[(prefill_128.len() - 1) * vocab..],
            &got_prefill[(prefill_128.len() - 1) * vocab..],
            vocab,
        );
        assert!(
            cos_pf >= 0.9995,
            "{label}: M=128 prefill last-row cos={cos_pf} < 0.9995"
        );
        assert_eq!(
            argmax(&got_prefill[(prefill_128.len() - 1) * vocab..]),
            argmax(&ref_prefill[(prefill_128.len() - 1) * vocab..]),
            "{label}: M=128 prefill argmax mismatch"
        );

        for (step, &tok) in decode_toks.iter().enumerate() {
            let got = model.forward_decode(&mut sess, tok, None).unwrap();
            assert_eq!(model.expert_cache_pinned_slot_count(), 0);
            let cos = min_row_cosine(&ref_dec[step], &got, vocab);
            assert!(
                cos >= 0.9995 && argmax(&got) == argmax(&ref_dec[step]),
                "{label}: decode step {step} parity failed (cos={cos})"
            );
        }

        if cap_bytes.is_none() {
            assert!(
                model.is_fully_promoted_resident(),
                "{label}: 100% Auto should promote after M=128 prefill + decode"
            );
        } else {
            assert!(
                !model.is_fully_promoted_resident(),
                "{label}: CappedBytes must not promote to FullResident"
            );
        }

        if label == "cap_50pct_auto_act" {
            assert!(model.expert_hotset_routed_tokens() > 0);
            let profile = model
                .export_expert_hotset("sha256:test_qwen4", 1)
                .expect("export v2 ExpertHotsetProfile");
            assert_eq!(profile.layers.len(), num_layers);
            for lh in &profile.layers {
                assert!(!lh.hot_experts.is_empty());
                assert_eq!(lh.sorted_mass.len(), 16);
                assert!(lh.hot_experts.len() <= lh.sorted_mass.len());
                assert!(lh.sorted_mass.windows(2).all(|w| w[0] >= w[1]));
            }
            exported_profile = Some(profile);
        }
    }

    // Verify `resident_bytes().gpu_total()` shrinks as pool cap decreases (`50% > 25% > top_k`).
    let gpu_50 = gpu_totals[1].1;
    let gpu_25 = gpu_totals[2].1;
    let gpu_topk = gpu_totals[3].1;
    assert!(
        gpu_50 > gpu_25 && gpu_25 > gpu_topk && resident_gpu_bytes > gpu_topk,
        "expected gpu_total to scale with cap: resident={resident_gpu_bytes}, 50%={gpu_50}, 25%={gpu_25}, top_k={gpu_topk}"
    );

    // Prewarm a fresh 50%-capped model from the exported v2 ExpertHotsetProfile.
    let profile = exported_profile.expect("captured hotset profile");
    let mut warmed = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::Auto)
            .with_auto_expert_pool_cap_bytes(Some(num_layers * 8 * bpe)),
    )
    .unwrap();
    assert_eq!(warmed.expert_cache_resident_counts(), vec![0; num_layers]);
    let loaded = warmed.prewarm_expert_hotset(&profile);
    assert!(loaded > 0, "prewarm_expert_hotset must load warm experts");
    assert!(
        warmed.expert_cache_resident_counts().iter().all(|&c| c > 0),
        "all layers must have prewarmed experts: {:?}",
        warmed.expert_cache_resident_counts()
    );
    assert_eq!(warmed.expert_cache_pinned_slot_count(), 0);
}

#[cfg(feature = "device-tests")]
#[test]
fn streamed_dflash2_1sync_linear_and_tree_verify_and_chunked_snapshot_restore() {
    // Reference: ForceResident Qwen4Model on identical 1-sync linear/tree speculative verify
    // rounds (including rejected tree branches) and `Qwen4ChunkedSnapshot` restore.
    let q4_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q4,
        group_size: 64,
    };
    let fx = build_synthetic_checkpoint_inner(
        "stream_dflash2_tree",
        q4_mode,
        MoeStorageKind::SwitchMlp,
        false,
        false,
        0,
        16,
        false,
        &[2],
        256,
        true,
        SyntheticMlpOverrides {
            num_experts: Some(8),
            num_experts_per_tok: Some(2),
            moe_intermediate_size: Some(64),
            shared_expert_intermediate_size: Some(64),
            ple_affine_bits: Some(QuantBits::Q4),
            ..SyntheticMlpOverrides::default()
        },
    );
    let weights = qwen4::Qwen4Weights::open(fx.dir.path()).unwrap();
    let bpe = weights.build_expert_disk_index().unwrap()[0].bytes_per_expert;
    let cap_bytes = 4 * 4 * bpe; // 50% cap (4 slots/layer)

    let mut ref_model = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_load_vision(false)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    let mut stream_model = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_load_vision(false)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::Auto)
            .with_auto_expert_pool_cap_bytes(Some(cap_bytes)),
    )
    .unwrap();
    assert!(stream_model.is_expert_streamed());
    assert!(stream_model.can_use_1sync_ple_gpu_gather());

    let vocab = ref_model.text_config().vocab_size;
    let prompt = [3u32, 9, 15, 21, 27, 33];

    // 1. DFlash2 1-sync linear verify (M = 4, partial accept = 2) + branching tree verify
    //    (M = 6 with rejected branch nodes 3, 4, 5).
    let mut ref_sess = ref_model.create_session(64).unwrap();
    let mut st_sess = stream_model.create_session(64).unwrap();
    ref_model
        .forward_prefill(&mut ref_sess, &prompt, None, None)
        .unwrap();
    stream_model
        .forward_prefill(&mut st_sess, &prompt, None, None)
        .unwrap();

    // 1a. Linear 1-sync round (width = 4, accept 2).
    let lin_toks: [u32; 4] = [7, 13, 19, 25];
    let mut ref_gpu_toks = ref_model.device().buffer(16 * 4).unwrap();
    let mut st_gpu_toks = stream_model.device().buffer(16 * 4).unwrap();
    let lin_bytes: Vec<u8> = lin_toks.iter().flat_map(|t| t.to_le_bytes()).collect();
    ref_gpu_toks.write_range(0, &lin_bytes).unwrap();
    st_gpu_toks.write_range(0, &lin_bytes).unwrap();
    let ref_cap_logits = ref_model.device().buffer(4 * vocab * 4).unwrap();
    let st_cap_logits = stream_model.device().buffer(4 * vocab * 4).unwrap();

    ref_model
        .forward_speculative_lanes_1sync_with(
            &mut [qwen4::Qwen4Spec1SyncLane {
                session: &mut ref_sess,
                width: 4,
                token_offset: 0,
            }],
            &ref_gpu_toks,
            |_, _| Ok(()),
            |enc, logits| encode_copy_f32(enc, logits, &ref_cap_logits, 4 * vocab),
        )
        .unwrap();
    stream_model
        .forward_speculative_lanes_1sync_with(
            &mut [qwen4::Qwen4Spec1SyncLane {
                session: &mut st_sess,
                width: 4,
                token_offset: 0,
            }],
            &st_gpu_toks,
            |_, _| Ok(()),
            |enc, logits| encode_copy_f32(enc, logits, &st_cap_logits, 4 * vocab),
        )
        .unwrap();
    assert_eq!(stream_model.expert_cache_pinned_slot_count(), 0);
    let r_lin = ref_cap_logits.read_f32().unwrap();
    let s_lin = st_cap_logits.read_f32().unwrap();
    for r in 0..4 {
        let rr = &r_lin[r * vocab..(r + 1) * vocab];
        let sr = &s_lin[r * vocab..(r + 1) * vocab];
        let cos = min_row_cosine(rr, sr, vocab);
        assert!(
            cos >= 0.9995 && argmax(sr) == argmax(rr),
            "1sync linear verify row {r} mismatch: cos={cos}"
        );
    }
    ref_model
        .finish_speculative_lane_with_tokens(&mut ref_sess, &lin_toks[..2])
        .unwrap();
    stream_model
        .finish_speculative_lane_with_tokens(&mut st_sess, &lin_toks[..2])
        .unwrap();

    // 1b. Branching 1-sync tree round (width = 6: root 0 -> children 1, 2; 1 -> 3; 2 -> 4 -> 5;
    //     accept non-contiguous path [0, 2, 4] and reject [1, 3, 5]!).
    let tree_toks: [u32; 6] = [13, 29, 31, 37, 41, 43];
    let parents: [i32; 6] = [-1, 0, 0, 1, 2, 4];
    let depths: [u32; 6] = [0, 1, 1, 2, 2, 3];
    let anc_masks: [u32; 6] = [
        0b000001, // 0
        0b000011, // 0,1
        0b000101, // 0,2
        0b001011, // 0,1,3
        0b010101, // 0,2,4
        0b110101, // 0,2,4,5
    ];
    let mk_tree_bufs = |dev: &metal::nn::Device| {
        let mut t = dev.buffer(16 * 4).unwrap();
        let mut p = dev.buffer(16 * 4).unwrap();
        let mut d = dev.buffer(16 * 4).unwrap();
        let mut m = dev.buffer(16 * 4).unwrap();
        t.write_range(
            0,
            &tree_toks
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        p.write_range(
            0,
            &parents
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        d.write_range(
            0,
            &depths
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        m.write_range(
            0,
            &anc_masks
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        (t, p, d, m)
    };
    let (rt, rp, rd, rm) = mk_tree_bufs(ref_model.device());
    let (st_t, st_p, st_d, st_m) = mk_tree_bufs(stream_model.device());
    let ref_tree_out = ref_model.device().buffer(6 * vocab * 4).unwrap();
    let st_tree_out = stream_model.device().buffer(6 * vocab * 4).unwrap();

    ref_model
        .forward_speculative_lanes_1sync_tree_with(
            &mut [qwen4::Qwen4Spec1SyncLane {
                session: &mut ref_sess,
                width: 6,
                token_offset: 0,
            }],
            &rt,
            Some(qwen4::Qwen4GpuTreeBuffers {
                parents_i32: &rp,
                depths_u32: &rd,
                anc_masks_u32: &rm,
            }),
            |_, _| Ok(()),
            |enc, logits| encode_copy_f32(enc, logits, &ref_tree_out, 6 * vocab),
        )
        .unwrap();
    stream_model
        .forward_speculative_lanes_1sync_tree_with(
            &mut [qwen4::Qwen4Spec1SyncLane {
                session: &mut st_sess,
                width: 6,
                token_offset: 0,
            }],
            &st_t,
            Some(qwen4::Qwen4GpuTreeBuffers {
                parents_i32: &st_p,
                depths_u32: &st_d,
                anc_masks_u32: &st_m,
            }),
            |_, _| Ok(()),
            |enc, logits| encode_copy_f32(enc, logits, &st_tree_out, 6 * vocab),
        )
        .unwrap();
    assert_eq!(stream_model.expert_cache_pinned_slot_count(), 0);
    let r_tree = ref_tree_out.read_f32().unwrap();
    let s_tree = st_tree_out.read_f32().unwrap();
    for r in 0..6 {
        let rr = &r_tree[r * vocab..(r + 1) * vocab];
        let sr = &s_tree[r * vocab..(r + 1) * vocab];
        let cos = min_row_cosine(rr, sr, vocab);
        assert!(
            cos >= 0.9995 && argmax(sr) == argmax(rr),
            "1sync tree verify node {r} mismatch: cos={cos}"
        );
    }
    let acc_nodes = [0usize, 2, 4];
    let acc_depths = [0u32, 1, 2];
    let acc_toks = [tree_toks[0], tree_toks[2], tree_toks[4]];
    ref_model
        .finish_speculative_tree_lane_with_depths(
            &mut ref_sess,
            &acc_nodes,
            Some(&acc_depths),
            &acc_toks,
            None,
        )
        .unwrap();
    stream_model
        .finish_speculative_tree_lane_with_depths(
            &mut st_sess,
            &acc_nodes,
            Some(&acc_depths),
            &acc_toks,
            None,
        )
        .unwrap();

    // 2. Qwen4ChunkedSnapshot capture & restore parity after tree commit under streamed cap!
    stream_model.flush_speculative_state(&mut st_sess).unwrap();
    let snap = st_sess.snapshot_chunked(&[], &[]).unwrap();
    let mut restored_sess = stream_model.create_session(64).unwrap();
    restored_sess.restore_chunked(&snap, None).unwrap();

    for &tok in &[5u32, 17, 29] {
        let r_log = ref_model.forward_decode(&mut ref_sess, tok, None).unwrap();
        let s_log = stream_model
            .forward_decode(&mut st_sess, tok, None)
            .unwrap();
        let c_log = stream_model
            .forward_decode(&mut restored_sess, tok, None)
            .unwrap();
        assert_eq!(stream_model.expert_cache_pinned_slot_count(), 0);
        assert!(
            min_row_cosine(&r_log, &s_log, vocab) >= 0.9995 && argmax(&s_log) == argmax(&r_log),
            "post-tree streamed decode mismatch vs ForceResident"
        );
        assert!(
            min_row_cosine(&s_log, &c_log, vocab) >= 0.9999 && argmax(&c_log) == argmax(&s_log),
            "chunked snapshot restored decode mismatch vs continuous streamed session"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn streamed_clef2_post_hc_checkpoints_and_gpu_vision_spans_parity() {
    // Reference: ForceResident Qwen4Model on identical Clef-2 `forward_prefill_post_hc_with_checkpoints_and_tail`
    // and multimodal `Qwen4VisionInput::GpuSpans` prefill.
    let q4_mode = LinearWeightMode::Affine {
        bits: QuantBits::Q4,
        group_size: 64,
    };
    let fx = build_synthetic_checkpoint(
        "stream_clef2_vis",
        q4_mode,
        MoeStorageKind::SwitchMlp,
        true,
        true,
    );
    let weights = qwen4::Qwen4Weights::open(fx.dir.path()).unwrap();
    let bpe = weights.build_expert_disk_index().unwrap()[0].bytes_per_expert;
    let cap_bytes = 4 * 4 * bpe; // 50% cap (4 slots/layer)

    let h = fx.cpu_model.config.hidden_size;
    let vis_cfg = fx.vision_cfg.as_ref().unwrap();
    let patch_dim = vis_cfg.patch_dim().unwrap();

    let mut ref_model = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_skip_lm_head_repack(true)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    let mut stream_model = Qwen4Model::open(
        fx.dir.path(),
        Qwen4RuntimeOptions::default()
            .with_skip_lm_head_repack(true)
            .with_expert_residency(qwen4::ExpertResidencyPolicy::Auto)
            .with_auto_expert_pool_cap_bytes(Some(cap_bytes)),
    )
    .unwrap();
    assert!(stream_model.is_expert_streamed());

    let mut ref_arena = Qwen4VisionScratchArena::new();
    let mut st_arena = Qwen4VisionScratchArena::new();
    let g0 = VisionGrid::new(1, 4, 4, vis_cfg.spatial_merge_size).unwrap();
    let p0 = det_vec(g0.patch_rows() * patch_dim, 9101, 0.5);
    let (ref_vis_buf, rows0) = ref_model
        .encode_vision_patches_to_buffer_with_arena(&mut ref_arena, &p0, &[g0])
        .unwrap();
    let (st_vis_buf, st_rows0) = stream_model
        .encode_vision_patches_to_buffer_with_arena(&mut st_arena, &p0, &[g0])
        .unwrap();
    assert_eq!(rows0, st_rows0);

    let img_tok = ref_model.config().image_token_id;
    let input_ids: Vec<u32> = vec![
        5, 6, img_tok, img_tok, img_tok, img_tok, 7, 8, 9, 10, 11, 12,
    ];
    let positions: Vec<[i32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 3, 2],
        [2, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
        [6, 6, 6],
        [7, 7, 7],
        [8, 8, 8],
        [9, 9, 9],
    ];
    let ref_spans = [GpuVisionSpan {
        features: &ref_vis_buf,
        feature_row_offset: 0,
        dst_token_offset: 2,
        rows: rows0,
    }];
    let st_spans = [GpuVisionSpan {
        features: &st_vis_buf,
        feature_row_offset: 0,
        dst_token_offset: 2,
        rows: st_rows0,
    }];

    let mut ref_sess = ref_model.create_session(64).unwrap();
    let mut st_sess = stream_model.create_session(64).unwrap();
    let ref_dst = ref_model.device().buffer(input_ids.len() * h * 4).unwrap();
    let st_dst = stream_model
        .device()
        .buffer(input_ids.len() * h * 4)
        .unwrap();

    let mut st_cap = stream_model.allocate_gpu_state_capture().unwrap();
    st_cap
        .prepare_qsa_capture(stream_model.device(), &st_sess, 0, 8)
        .unwrap();
    let ckpts = [Qwen4InLoopCheckpoint {
        row_end: 8,
        capture: &st_cap,
    }];

    ref_model
        .forward_prefill_post_hc_with_checkpoints_and_tail(
            &mut ref_sess,
            &input_ids,
            Some(&positions),
            Some(Qwen4VisionInput::GpuSpans(&ref_spans)),
            &ref_dst,
            0,
            &[],
            |_, _| Ok(()),
        )
        .unwrap();
    stream_model
        .forward_prefill_post_hc_with_checkpoints_and_tail(
            &mut st_sess,
            &input_ids,
            Some(&positions),
            Some(Qwen4VisionInput::GpuSpans(&st_spans)),
            &st_dst,
            0,
            &ckpts,
            |_, _| Ok(()),
        )
        .unwrap();
    assert_eq!(stream_model.expert_cache_pinned_slot_count(), 0);
    assert!(!stream_model.is_fully_promoted_resident());

    let ref_hidden = read_buffer_f32(&ref_dst, input_ids.len() * h).unwrap();
    let st_hidden = read_buffer_f32(&st_dst, input_ids.len() * h).unwrap();
    let cos = min_row_cosine(&ref_hidden, &st_hidden, h);
    assert!(
        cos >= 0.9995,
        "streamed Clef-2 post-HC + GpuVisionSpans min row cosine={cos} < 0.9995"
    );
}
