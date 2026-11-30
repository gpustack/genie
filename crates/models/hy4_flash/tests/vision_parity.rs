#![forbid(unsafe_code)]

//! Isolated CPU/GPU parity tests, 3D `(t, h, w)` interleaved MRoPE tests,
//! Engram vision-mask tests, and negative controls for `hy_v4_flash`'s
//! SigLIP2-400M + Perceive vision tower.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use hy4_flash::config::{Hy4Config, Hy4VisionConfig};
use hy4_flash::vision::{
    apply_hy4_engram_vision_mask, build_hy4_engram_valid_mask, build_hy4_mrope_positions,
    build_hy4_mrope_selector, interpolate_position_embedding, prepare_aligned_rgb_image,
    prepare_rgb_image, resolve_position_grid_layout, smart_resize, Hy4ImageGrid,
    Hy4VisionReference, Hy4VisionSpecialTokens, DEFAULT_IMAGE_END_TOKEN_ID,
    DEFAULT_IMAGE_NEWLINE_TOKEN_ID, DEFAULT_IMAGE_START_TOKEN_ID, DEFAULT_IMAGE_TOKEN_ID,
    DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS,
};
use hy4_flash::weights::{Hy4Weights, MappedHy4VisionWeights};
use serde_json::json;

#[cfg(feature = "device-tests")]
use hy4_flash::vision::{Hy4VisionEncoder, HY4_VISION_KERNELS};
#[cfg(feature = "device-tests")]
use metal::nn::Device;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "genie_hy4_vision_parity_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Deterministic SplitMix64 PRNG for reproducible synthetic checkpoints and images.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn encode_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn encode_u32_bytes(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Quantize a `[rows, cols]` matrix into affine Q8G64 (`packed U32 [rows, cols/4]`,
/// `scales BF16 [rows, cols/64]`, `biases BF16 [rows, cols/64]`).
fn quantize_q8g64(values: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(cols % 64, 0);
    assert_eq!(values.len(), rows * cols);
    let groups = cols / 64;
    let words_per_row = cols / 4;
    let mut packed = vec![0u32; rows * words_per_row];
    let mut scales = vec![0.0f32; rows * groups];
    let mut biases = vec![0.0f32; rows * groups];

    for r in 0..rows {
        for g in 0..groups {
            let slice = &values[r * cols + g * 64..r * cols + (g + 1) * 64];
            let vmin = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let vmax = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let raw_scale = ((vmax - vmin) / 255.0).max(1e-6);
            let s_bf16 = bf16_to_f32(f32_to_bf16(raw_scale));
            let b_bf16 = bf16_to_f32(f32_to_bf16(vmin));
            scales[r * groups + g] = s_bf16;
            biases[r * groups + g] = b_bf16;

            for w in 0..16 {
                let mut word = 0u32;
                for lane in 0..4 {
                    let x = slice[w * 4 + lane];
                    let q = ((x - b_bf16) / s_bf16).round().clamp(0.0, 255.0) as u32;
                    word |= (q & 0xFF) << (lane * 8);
                }
                packed[r * words_per_row + g * 16 + w] = word;
            }
        }
    }

    (
        encode_u32_bytes(&packed),
        encode_bf16_bytes(&scales),
        encode_bf16_bytes(&biases),
    )
}

struct SafetensorsBuilder {
    entries: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
}

impl SafetensorsBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    fn add_bf16(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        self.entries.insert(
            name.to_string(),
            (
                "BF16".to_string(),
                shape.to_vec(),
                encode_bf16_bytes(values),
            ),
        );
    }

    fn add_zero(&mut self, name: &str, dtype: &str, shape: &[usize], elem_bytes: usize) {
        let len = shape.iter().product::<usize>() * elem_bytes;
        self.entries.insert(
            name.to_string(),
            (dtype.to_string(), shape.to_vec(), vec![0u8; len]),
        );
    }

    fn add_q8g64(&mut self, prefix: &str, rows: usize, cols: usize, values: &[f32]) {
        let (packed, scales, biases) = quantize_q8g64(values, rows, cols);
        self.entries.insert(
            format!("{prefix}.weight"),
            ("U32".to_string(), vec![rows, cols / 4], packed),
        );
        self.entries.insert(
            format!("{prefix}.scales"),
            ("BF16".to_string(), vec![rows, cols / 64], scales),
        );
        self.entries.insert(
            format!("{prefix}.biases"),
            ("BF16".to_string(), vec![rows, cols / 64], biases),
        );
    }

    fn write_to(&self, path: &std::path::Path) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, (dtype, shape, bytes)) in &self.entries {
            while data.len() % 8 != 0 {
                data.push(0);
            }
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        fs::write(path, out).expect("write safetensors");
    }
}

struct SyntheticVisionFixture {
    dir: PathBuf,
    config: Hy4Config,
    vision_config: Hy4VisionConfig,
    weights: Hy4Weights,
    mapped_vision: MappedHy4VisionWeights,
}

impl Drop for SyntheticVisionFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[derive(Clone, Copy)]
struct MiniVisionSpec {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    patch_size: usize,
    merge: usize,
    out_hidden: usize,
    pos_edge: usize,
    mlx_layout: bool,
    poison_cls_row: bool,
    seed: u64,
}

fn build_synthetic_vision_fixture(spec: MiniVisionSpec) -> SyntheticVisionFixture {
    let dir = unique_temp_dir(if spec.mlx_layout { "mlx" } else { "hf" });
    let text_hidden = spec.out_hidden;
    let h = spec.hidden;
    let inter = spec.intermediate;
    let p = spec.patch_size;
    let c = 3usize;
    let merge = spec.merge;
    let merged_h = h * merge * merge;
    let pos_rows = spec.pos_edge * spec.pos_edge + 1;

    // Minimal 1-layer dense text_config matching `Hy4Weights::map_hy4` requirements so
    // the fixture loads end-to-end through the real `Hy4Config` + `Hy4Weights` parser.
    let vision_cfg = json!({
        "model_type": "hy_v4_flash",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": spec.layers,
        "num_attention_heads": spec.heads,
        "num_key_value_heads": spec.heads,
        "num_channels": c,
        "patch_size": p,
        "spatial_merge_size": merge,
        "out_hidden_size": text_hidden,
        "interpolate_mode": "bilinear",
        "rope_2d_theta": 10000.0,
        "perceive_pre_norm": true,
        "perceive_post_norm": false,
        "add_patchemb_bias": true,
        "min_image_size": p * merge,
        "max_image_size": spec.pos_edge * p,
        "rms_norm_eps": 1e-5,
        "hidden_act": "gelu",
        "projector_type": "rmsnorm_mlp_adapter"
    });
    let text_cfg = json!({
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForCausalLM"],
        "hidden_size": text_hidden,
        "intermediate_size": 64,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "sliding_window": 64,
        "max_position_embeddings": 1024,
        "vocab_size": 32,
        "rms_norm_eps": 1e-5,
        "swa_pattern": [0],
        "layer_types": ["full_attention"],
        "mlp_layer_types": ["dense"],
        "rope_parameters": {
            "full_attention": {
                "mrope_interleaved": true,
                "mrope_section": [12, 10, 10],
                "rope_theta": 10000.0,
                "rope_type": "default"
            }
        },
        "use_mla": true,
        "use_dsa": false,
        "gated_mla": false,
        "learnable_sink": false,
        "sandwich_norm": false,
        "qk_norm": false,
        "enable_ihc": false,
        "hc_mult": 1,
        "n_routed_experts": 1,
        "num_experts_per_tok": 1
    });
    let cfg_json = json!({
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "eos_token_id": 2,
        "image_start_token_id": DEFAULT_IMAGE_START_TOKEN_ID,
        "image_end_token_id": DEFAULT_IMAGE_END_TOKEN_ID,
        "image_token_id": DEFAULT_IMAGE_TOKEN_ID,
        "image_newline_token_id": DEFAULT_IMAGE_NEWLINE_TOKEN_ID,
        "spatial_merge_size": merge,
        "tie_word_embeddings": false,
        "vision_config": vision_cfg,
        "text_config": text_cfg
    });

    let config = Hy4Config::from_json(&cfg_json.to_string()).expect("valid mini Hy4Config");
    let vision_config = config.vision.clone().expect("vision config");

    let mut st = SafetensorsBuilder::new();
    // Minimal dummy text tensors so `map_hy4` succeeds cleanly.
    st.add_zero(
        "language_model.model.embed_tokens.weight",
        "BF16",
        &[32, text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.norm.weight",
        "BF16",
        &[text_hidden],
        2,
    );
    st.add_zero(
        "language_model.lm_head.weight",
        "BF16",
        &[32, text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.input_layernorm.weight",
        "BF16",
        &[text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.post_attention_layernorm.weight",
        "BF16",
        &[text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.q_a_proj.weight",
        "BF16",
        &[64, text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.q_a_layernorm.weight",
        "BF16",
        &[64],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.q_b_proj.weight",
        "BF16",
        &[256, 64],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "BF16",
        &[128, text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.kv_a_layernorm.weight",
        "BF16",
        &[64],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.embed_q.weight",
        "BF16",
        &[2, 64, 64],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.unembed_out.weight",
        "BF16",
        &[2, 64, 64],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.self_attn.o_proj.weight",
        "BF16",
        &[text_hidden, 128],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.mlp.gate_proj.weight",
        "BF16",
        &[64, text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.mlp.up_proj.weight",
        "BF16",
        &[64, text_hidden],
        2,
    );
    st.add_zero(
        "language_model.model.layers.0.mlp.down_proj.weight",
        "BF16",
        &[text_hidden, 64],
        2,
    );

    // Deterministic vision weights in canonical HF order first, then transposed if MLX layout.
    let mut rng = Rng::new(spec.seed);
    let patch_hf = rng.vec_f32(h * c * p * p, 0.15);
    if spec.mlx_layout {
        let mut patch_mlx = vec![0.0f32; h * p * p * c];
        for o in 0..h {
            for ch in 0..c {
                for dy in 0..p {
                    for dx in 0..p {
                        let src = (((o * c + ch) * p + dy) * p) + dx;
                        let dst = (((o * p + dy) * p + dx) * c) + ch;
                        patch_mlx[dst] = patch_hf[src];
                    }
                }
            }
        }
        st.add_bf16(
            "vision_tower.embeddings.patch_embedding.weight",
            &[h, p, p, c],
            &patch_mlx,
        );
    } else {
        st.add_bf16(
            "vision_tower.embeddings.patch_embedding.weight",
            &[h, c, p, p],
            &patch_hf,
        );
    }
    let patch_bias = rng.vec_f32(h, 0.05);
    st.add_bf16(
        "vision_tower.embeddings.patch_embedding.bias",
        &[h],
        &patch_bias,
    );

    let mut pos_vals = rng.vec_f32(pos_rows * h, 0.12);
    if spec.poison_cls_row {
        // Poison row 0 (CLS slot) with huge values: must never leak into interpolated patch embeddings!
        for v in &mut pos_vals[..h] {
            *v = 999.0;
        }
    }
    st.add_q8g64(
        "vision_tower.embeddings.position_embedding",
        pos_rows,
        h,
        &pos_vals,
    );

    for l in 0..spec.layers {
        let pfx = format!("vision_tower.layers.{l}");
        let ln1_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.08)).collect();
        let ln1_b = rng.vec_f32(h, 0.04);
        let ln2_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.08)).collect();
        let ln2_b = rng.vec_f32(h, 0.04);
        st.add_bf16(&format!("{pfx}.input_layernorm.weight"), &[h], &ln1_w);
        st.add_bf16(&format!("{pfx}.input_layernorm.bias"), &[h], &ln1_b);
        st.add_bf16(
            &format!("{pfx}.post_attention_layernorm.weight"),
            &[h],
            &ln2_w,
        );
        st.add_bf16(
            &format!("{pfx}.post_attention_layernorm.bias"),
            &[h],
            &ln2_b,
        );

        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            let w = rng.vec_f32(h * h, 0.12);
            let b = rng.vec_f32(h, 0.04);
            st.add_q8g64(&format!("{pfx}.self_attn.{proj}"), h, h, &w);
            st.add_bf16(&format!("{pfx}.self_attn.{proj}.bias"), &[h], &b);
        }

        // Mixed precision: dense_h_to_4h is Q8G64, dense_4h_to_h is unquantized BF16!
        let fc1_w = rng.vec_f32(inter * h, 0.12);
        let fc1_b = rng.vec_f32(inter, 0.04);
        st.add_q8g64(&format!("{pfx}.mlp.dense_h_to_4h"), inter, h, &fc1_w);
        st.add_bf16(&format!("{pfx}.mlp.dense_h_to_4h.bias"), &[inter], &fc1_b);

        let fc2_w = rng.vec_f32(h * inter, 0.10);
        let fc2_b = rng.vec_f32(h, 0.04);
        st.add_bf16(
            &format!("{pfx}.mlp.dense_4h_to_h.weight"),
            &[h, inter],
            &fc2_w,
        );
        st.add_bf16(&format!("{pfx}.mlp.dense_4h_to_h.bias"), &[h], &fc2_b);
    }

    let perceive_norm: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
    st.add_bf16("vision_tower.perceive.norm.weight", &[h], &perceive_norm);

    let proj0_mlx = rng.vec_f32(merged_h * merge * merge * h, 0.08);
    if spec.mlx_layout {
        st.add_bf16(
            "vision_tower.perceive.proj.layers.0.weight",
            &[merged_h, merge, merge, h],
            &proj0_mlx,
        );
    } else {
        let mut proj0_hf = vec![0.0f32; merged_h * h * merge * merge];
        for o in 0..merged_h {
            for dy in 0..merge {
                for dx in 0..merge {
                    for ch in 0..h {
                        let src = (((o * merge + dy) * merge + dx) * h) + ch;
                        let dst = (((o * h + ch) * merge + dy) * merge) + dx;
                        proj0_hf[dst] = proj0_mlx[src];
                    }
                }
            }
        }
        st.add_bf16(
            "vision_tower.perceive.proj.layers.0.weight",
            &[merged_h, h, merge, merge],
            &proj0_hf,
        );
    }
    let proj0_bias = rng.vec_f32(merged_h, 0.04);
    st.add_bf16(
        "vision_tower.perceive.proj.layers.0.bias",
        &[merged_h],
        &proj0_bias,
    );

    let proj2_w = rng.vec_f32(text_hidden * merged_h, 0.08);
    if spec.mlx_layout {
        st.add_bf16(
            "vision_tower.perceive.proj.layers.2.weight",
            &[text_hidden, 1, 1, merged_h],
            &proj2_w,
        );
    } else {
        st.add_bf16(
            "vision_tower.perceive.proj.layers.2.weight",
            &[text_hidden, merged_h, 1, 1],
            &proj2_w,
        );
    }
    let proj2_bias = rng.vec_f32(text_hidden, 0.04);
    st.add_bf16(
        "vision_tower.perceive.proj.layers.2.bias",
        &[text_hidden],
        &proj2_bias,
    );

    let newline_w = rng.vec_f32(text_hidden, 0.25);
    st.add_bf16(
        "vision_tower.perceive.image_newline",
        &[text_hidden],
        &newline_w,
    );

    st.write_to(&dir.join("model.safetensors"));
    let weights = Hy4Weights::open(&dir).expect("open synthetic safetensors");
    let mapped = weights
        .map_architecture(&config)
        .expect("map synthetic hy4 weights");
    let mapped_vision = mapped.vision.expect("mapped vision weights");

    SyntheticVisionFixture {
        dir,
        config,
        vision_config,
        weights,
        mapped_vision,
    }
}

fn synthetic_rgb(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            let jitter = (rng.next_u64() & 0x1F) as usize;
            rgb[idx] = ((x * 7 + y * 3 + jitter) % 256) as u8;
            rgb[idx + 1] = ((x * 5 + y * 11 + jitter) % 256) as u8;
            rgb[idx + 2] = ((x * 13 + y * 2 + jitter) % 256) as u8;
        }
    }
    rgb
}

fn cosine_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite output detected");
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
        max_abs = max_abs.max((x - y).abs());
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-18);
    (cos, max_abs)
}

#[test]
fn bilinear_position_embedding_skips_cls_row_and_matches_pytorch_formula() {
    let edge = 4usize;
    let hidden = 6usize;
    let pos_rows = edge * edge + 1;
    let mut table = vec![0.0f32; pos_rows * hidden];

    // Row 0 = CLS sentinel that must be ignored.
    for (d, slot) in table.iter_mut().enumerate().take(hidden) {
        *slot = 10_000.0 + d as f32;
    }
    for y in 0..edge {
        for x in 0..edge {
            let row = 1 + y * edge + x;
            for d in 0..hidden {
                table[row * hidden + d] = (y as f32) * 10.0 + (x as f32) + (d as f32) * 0.1;
            }
        }
    }

    let gh = 5usize;
    let gw = 7usize;
    let out = interpolate_position_embedding(&table, pos_rows, hidden, gh, gw)
        .expect("interpolate with CLS row");

    // Mutate row 0 and confirm output is bit-for-bit identical.
    let mut table_mut = table.clone();
    for v in &mut table_mut[..hidden] {
        *v = -77_777.0;
    }
    let out_mut = interpolate_position_embedding(&table_mut, pos_rows, hidden, gh, gw)
        .expect("interpolate with mutated CLS row");
    assert_eq!(
        out, out_mut,
        "CLS slot 0 must not influence patch embeddings"
    );

    // Independent FP64 check of PyTorch F.interpolate(scale_factor=(g+0.1)/edge, align_corners=False).
    let sy = (1.0f64 / ((gh as f64 + 0.1) / edge as f64)) as f32;
    let sx = (1.0f64 / ((gw as f64 + 0.1) / edge as f64)) as f32;
    for y in 0..gh {
        let fy = (sy * (y as f32 + 0.5) - 0.5).max(0.0);
        let y0 = (fy as usize).min(edge - 1);
        let y1 = (y0 + 1).min(edge - 1);
        let ly = fy - y0 as f32;
        for x in 0..gw {
            let fx = (sx * (x as f32 + 0.5) - 0.5).max(0.0);
            let x0 = (fx as usize).min(edge - 1);
            let x1 = (x0 + 1).min(edge - 1);
            let lx = fx - x0 as f32;
            for d in 0..hidden {
                let g = |yy: usize, xx: usize| table[(1 + yy * edge + xx) * hidden + d];
                let expected = (1.0 - ly) * ((1.0 - lx) * g(y0, x0) + lx * g(y0, x1))
                    + ly * ((1.0 - lx) * g(y1, x0) + lx * g(y1, x1));
                let got = out[(y * gw + x) * hidden + d];
                assert!(
                    (got - expected).abs() < 1e-6,
                    "mismatch at ({y},{x},{d}): got {got}, expected {expected}"
                );
            }
        }
    }

    // Square table without CLS slot (`edge^2`) also works identically.
    let no_cls = interpolate_position_embedding(&table[hidden..], edge * edge, hidden, gh, gw)
        .expect("interpolate without CLS row");
    assert_eq!(out, no_cls);
}

#[test]
fn mlx_nhwc_and_hf_nchw_vision_weights_produce_identical_reference_outputs() {
    let mlx_spec = MiniVisionSpec {
        hidden: 64,
        intermediate: 104,
        layers: 2,
        heads: 4,
        patch_size: 4,
        merge: 2,
        out_hidden: 96,
        pos_edge: 6,
        mlx_layout: true,
        poison_cls_row: true,
        seed: 0x42_1234,
    };
    let mut hf_spec = mlx_spec;
    hf_spec.mlx_layout = false;

    let mlx_fx = build_synthetic_vision_fixture(mlx_spec);
    let hf_fx = build_synthetic_vision_fixture(hf_spec);

    let mlx_ref = Hy4VisionReference::from_weights(
        mlx_fx.vision_config.clone(),
        &mlx_fx.weights,
        &mlx_fx.mapped_vision,
    )
    .expect("load mlx ref");
    let hf_ref = Hy4VisionReference::from_weights(
        hf_fx.vision_config.clone(),
        &hf_fx.weights,
        &hf_fx.mapped_vision,
    )
    .expect("load hf ref");

    // 16x24 pixels -> grid_h=4, grid_w=6 -> merged 2x3 -> 2*(3+1)=8 visual tokens.
    let rgb = synthetic_rgb(24, 16, 0xCAFE);
    let prepared = prepare_aligned_rgb_image(&mlx_fx.vision_config, &rgb, 24, 16, 3)
        .expect("prepare aligned image");
    assert_eq!(prepared.grid.grid_h, 4);
    assert_eq!(prepared.grid.grid_w, 6);
    assert_eq!(prepared.grid.visual_token_count(), 8);

    let out_mlx = mlx_ref.forward(&prepared).expect("mlx forward");
    let out_hf = hf_ref.forward(&prepared).expect("hf forward");
    assert_eq!(out_mlx.len(), 8 * 96);
    assert_eq!(
        out_mlx, out_hf,
        "MLX NHWC and HF NCHW must be bit-identical"
    );

    // Verify `image_newline` sits at the end of every merged row (rows 3 and 7).
    for r in 0..prepared.grid.merged_h {
        let nl_row = r * (prepared.grid.merged_w + 1) + prepared.grid.merged_w;
        assert_eq!(
            &out_mlx[nl_row * 96..(nl_row + 1) * 96],
            mlx_ref.image_newline.as_slice(),
            "merged row {r} must end with exact image_newline embedding"
        );
    }

    // Negative control: perturbing one pixel measurably changes output.
    let mut rgb_corrupt = rgb;
    rgb_corrupt[0] = rgb_corrupt[0].wrapping_add(120);
    let prepared_corrupt =
        prepare_aligned_rgb_image(&mlx_fx.vision_config, &rgb_corrupt, 24, 16, 3)
            .expect("prepare perturbed");
    let out_corrupt = mlx_ref.forward(&prepared_corrupt).expect("corrupt forward");
    let (_, max_diff) = cosine_and_max_abs(&out_mlx, &out_corrupt);
    assert!(
        max_diff > 1e-3,
        "perturbing input image must change visual embeddings, got max_diff={max_diff}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn gpu_vision_encoder_matches_fp64_reference_mixed_q8_bf16_non_square() {
    let spec = MiniVisionSpec {
        hidden: 64,
        intermediate: 104, // intentionally non-64-aligned BF16 like real 4304
        layers: 2,
        heads: 4,
        patch_size: 4,
        merge: 2,
        out_hidden: 96,
        pos_edge: 6,
        mlx_layout: true,
        poison_cls_row: true,
        seed: 0x51_6110,
    };
    let fx = build_synthetic_vision_fixture(spec);
    let cpu_ref =
        Hy4VisionReference::from_weights(fx.vision_config.clone(), &fx.weights, &fx.mapped_vision)
            .expect("cpu ref");

    let device = Device::open(HY4_VISION_KERNELS).expect("open Metal device for Hy4 vision");
    let gpu_enc = Hy4VisionEncoder::upload(
        &device,
        fx.vision_config.clone(),
        &fx.weights,
        &fx.mapped_vision,
    )
    .expect("upload Hy4VisionEncoder");
    assert!(gpu_enc.resident_weight_bytes() > 0);

    // Non-native rectangular image: 24x16 -> grid_h=4, grid_w=6 (24 patches), merged 2x3 -> 8 tokens.
    let rgb = synthetic_rgb(24, 16, 0xBEEF);
    let prepared = prepare_aligned_rgb_image(&fx.vision_config, &rgb, 24, 16, 3)
        .expect("prepare aligned image");

    let ref_out = cpu_ref.forward(&prepared).expect("cpu forward");
    let gpu_out = gpu_enc
        .encode_image_f32(&device, &prepared)
        .expect("gpu encode_image");

    let (cos_sim, max_abs) = cosine_and_max_abs(&ref_out, &gpu_out);
    eprintln!("[vision_parity] mixed Q8G64+BF16 non-square (24 patches, hidden=64, inter=104): cos_sim={cos_sim:.7}, max_abs={max_abs:.6e}");
    assert!(
        cos_sim >= 0.9999,
        "GPU vs FP64 CPU reference cosine similarity {cos_sim:.6} < 0.9999 (max_abs={max_abs:.6})"
    );
    assert!(
        max_abs < 5e-3,
        "GPU vs FP64 CPU reference max_abs {max_abs:.6} >= 5e-3 (cos_sim={cos_sim:.6})"
    );

    // Verify exact `image_newline` rows at end of each merged row.
    for r in 0..prepared.grid.merged_h {
        let nl_row = r * (prepared.grid.merged_w + 1) + prepared.grid.merged_w;
        assert_eq!(
            &gpu_out[nl_row * 96..(nl_row + 1) * 96],
            cpu_ref.image_newline.as_slice()
        );
    }

    // Negative control: corrupting one GPU output entry must fail the parity gate.
    let mut poisoned = gpu_out.clone();
    poisoned[0] += 10.0;
    let (_, bad_max_abs) = cosine_and_max_abs(&ref_out, &poisoned);
    assert!(bad_max_abs > 5.0, "parity check must detect corruption");
}

#[cfg(feature = "device-tests")]
#[test]
fn gpu_vision_encoder_matches_fp64_reference_at_head_dim_72_mma_path() {
    // Exercises exact `head_dim = 72` (`hidden = 576 = 8 * 72 = 9 * 64`) and `rows = 64`
    // (`8x8` patches -> triggers `vision_seg_attention_mma_d72`, `q8_matmul_mma`, and
    // `bf16_matmul_tile_f32` on non-64-aligned `intermediate = 592`).
    let spec = MiniVisionSpec {
        hidden: 576,
        intermediate: 592,
        layers: 2,
        heads: 8,
        patch_size: 4,
        merge: 2,
        out_hidden: 128,
        pos_edge: 10,
        mlx_layout: false, // also exercises HF NCHW transpose path on GPU upload
        poison_cls_row: true,
        seed: 0x72_0072,
    };
    let fx = build_synthetic_vision_fixture(spec);
    let cpu_ref =
        Hy4VisionReference::from_weights(fx.vision_config.clone(), &fx.weights, &fx.mapped_vision)
            .expect("cpu ref d72");

    let device = Device::open(HY4_VISION_KERNELS).expect("open Metal device for d72");
    let gpu_enc = Hy4VisionEncoder::upload(
        &device,
        fx.vision_config.clone(),
        &fx.weights,
        &fx.mapped_vision,
    )
    .expect("upload Hy4VisionEncoder d72");

    // 32x32 pixels with patch_size=4 -> 8x8 = 64 patches -> merged 4x4 -> 4*(4+1) = 20 visual tokens.
    let rgb = synthetic_rgb(32, 32, 0xD720);
    let prepared =
        prepare_aligned_rgb_image(&fx.vision_config, &rgb, 32, 32, 3).expect("prepare 32x32");
    assert_eq!(prepared.grid.num_patches(), 64);
    assert_eq!(prepared.grid.visual_token_count(), 20);

    let ref_out = cpu_ref.forward(&prepared).expect("cpu forward d72");
    let gpu_out = gpu_enc
        .encode_image_f32(&device, &prepared)
        .expect("gpu forward d72");

    let (cos_sim, max_abs) = cosine_and_max_abs(&ref_out, &gpu_out);
    let ref_amax = ref_out
        .iter()
        .fold(0.0f32, |m, &v| m.max(v.abs()))
        .max(1e-6);
    let rel_max = max_abs / ref_amax;
    eprintln!(
        "[vision_parity] head_dim=72 MMA (64 patches, hidden=576, inter=592): cos_sim={cos_sim:.7}, max_abs={max_abs:.6e}, rel_max={rel_max:.6e}"
    );
    assert!(
        cos_sim >= 0.9999,
        "head_dim=72 MMA GPU vs FP64 ref cos_sim {cos_sim:.6} < 0.9999 (max_abs={max_abs:.6}, rel_max={rel_max:.6})"
    );
    assert!(
        rel_max < 2e-3,
        "head_dim=72 MMA GPU vs FP64 ref rel_max {rel_max:.6} >= 2e-3 (max_abs={max_abs:.6}, ref_amax={ref_amax:.6})"
    );
}

#[test]
fn mrope_3d_positions_text_single_and_multi_image_match_contract() {
    let spec = MiniVisionSpec {
        hidden: 64,
        intermediate: 104,
        layers: 1,
        heads: 4,
        patch_size: 16,
        merge: 2,
        out_hidden: 96,
        pos_edge: 4,
        mlx_layout: true,
        poison_cls_row: false,
        seed: 1,
    };
    let fx = build_synthetic_vision_fixture(spec);

    // 1. Interleaved MRoPE selector for `[12, 10, 10]` over `qk_rope_head_dim = 64` (32 pairs).
    let selector = build_hy4_mrope_selector(&fx.config).expect("mrope selector");
    assert_eq!(selector.len(), 32);
    let mut expected_selector = vec![0u8; 32];
    for i in 0..10 {
        expected_selector[1 + i * 3] = 1;
        expected_selector[2 + i * 3] = 2;
    }
    assert_eq!(selector, expected_selector);

    // 2. Pure text sequence: t = h = w = token_index, delta = 0.
    let text_tokens = vec![10u32, 20, 30, 40];
    let text_pos = build_hy4_mrope_positions(
        &text_tokens,
        DEFAULT_IMAGE_TOKEN_ID,
        Some(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
        &[],
    )
    .expect("pure text mrope");
    assert!(!text_pos.has_images());
    assert_eq!(text_pos.rope_delta, 0);
    assert_eq!(
        text_pos.positions,
        vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]
    );
    assert_eq!(text_pos.position_at(10), [10, 10, 10]);

    // 3. Multi-image sequence with both placeholder conventions:
    //    Image 1: merged 2x3 (2*(3+1) = 8 tokens), encoded with explicit image_newline tokens.
    //    Image 2: merged 3x1 (3*(1+1) = 6 tokens), encoded with all image_token_id tokens.
    let g1 = Hy4ImageGrid::from_merged_size(2, 3, 16, 2).expect("grid 1");
    let g2 = Hy4ImageGrid::from_merged_size(3, 1, 16, 2).expect("grid 2");
    let mut tokens = vec![100u32, DEFAULT_IMAGE_START_TOKEN_ID];
    for _ in 0..g1.merged_h {
        tokens.extend(std::iter::repeat_n(DEFAULT_IMAGE_TOKEN_ID, g1.merged_w));
        tokens.push(DEFAULT_IMAGE_NEWLINE_TOKEN_ID);
    }
    tokens.push(DEFAULT_IMAGE_END_TOKEN_ID);
    tokens.push(200);
    tokens.push(DEFAULT_IMAGE_START_TOKEN_ID);
    tokens.extend(std::iter::repeat_n(
        DEFAULT_IMAGE_TOKEN_ID,
        g2.visual_token_count(),
    ));
    tokens.push(DEFAULT_IMAGE_END_TOKEN_ID);
    tokens.push(300);

    let mrope = build_hy4_mrope_positions(
        &tokens,
        DEFAULT_IMAGE_TOKEN_ID,
        Some(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
        &[g1, g2],
    )
    .expect("multi-image mrope");

    assert_eq!(mrope.spans.len(), 2);
    assert_eq!(mrope.spans[0].start, 2);
    assert_eq!(mrope.spans[0].len, 8);
    assert_eq!(mrope.spans[0].visual_row_offset, 0);
    assert_eq!(mrope.spans[1].start, 13);
    assert_eq!(mrope.spans[1].len, 6);
    assert_eq!(mrope.spans[1].visual_row_offset, 8);
    assert_eq!(mrope.total_visual_rows(), 14);

    // Prefix text + <image_start>: positions 0, 1.
    assert_eq!(mrope.positions[0], [0, 0, 0]);
    assert_eq!(mrope.positions[1], [1, 1, 1]);
    // Image 1 starts at cur = 2, merged_h = 2, stride = 4 -> advances cur by max(2, 4) = 4 -> cur = 6.
    for r in 0..2 {
        for c in 0..4 {
            assert_eq!(
                mrope.positions[2 + r * 4 + c],
                [2, 2 + r as i32, 2 + c as i32]
            );
        }
    }
    // <image_end> (idx 10) -> 6, text 200 (idx 11) -> 7, <image_start> (idx 12) -> 8.
    assert_eq!(mrope.positions[10], [6, 6, 6]);
    assert_eq!(mrope.positions[11], [7, 7, 7]);
    assert_eq!(mrope.positions[12], [8, 8, 8]);
    // Image 2 starts at cur = 9, merged_h = 3, stride = 2 -> advances cur by max(3, 2) = 3 -> cur = 12.
    for r in 0..3 {
        for c in 0..2 {
            assert_eq!(
                mrope.positions[13 + r * 2 + c],
                [9, 9 + r as i32, 9 + c as i32]
            );
        }
    }
    // <image_end> (idx 19) -> 12, trailing text 300 (idx 20) -> 13. Next cur = 14.
    assert_eq!(mrope.positions[19], [12, 12, 12]);
    assert_eq!(mrope.positions[20], [13, 13, 13]);
    assert_eq!(mrope.len(), 21);
    assert_eq!(mrope.rope_delta, 14 - 21); // -7
    assert_eq!(mrope.position_at(21), [14, 14, 14]);
    assert_eq!(mrope.position_at(25), [18, 18, 18]);

    // Check serialized flat i32 and visual_row_map.
    let flat = mrope.to_flat_i32();
    assert_eq!(flat.len(), 21 * 3);
    assert_eq!(&flat[2 * 3..3 * 3], &[2, 2, 2]);
    assert_eq!(mrope.to_le_bytes().len(), 21 * 12);
    let row_map = mrope.visual_row_map();
    assert_eq!(row_map[1], None);
    assert_eq!(row_map[2], Some(0));
    assert_eq!(row_map[9], Some(7));
    assert_eq!(row_map[10], None);
    assert_eq!(row_map[13], Some(8));
    assert_eq!(row_map[18], Some(13));
    assert_eq!(row_map[19], None);
}

#[test]
fn engram_vision_mask_zeros_all_image_and_video_special_tokens() {
    let special = Hy4VisionSpecialTokens {
        image_start: Some(DEFAULT_IMAGE_START_TOKEN_ID),
        image_pad: Some(DEFAULT_IMAGE_TOKEN_ID),
        image_newline: Some(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
        image_end: Some(DEFAULT_IMAGE_END_TOKEN_ID),
        video_start: Some(120_122),
        video_pad: Some(120_123),
        video_end: Some(120_124),
    };
    let tokens = vec![
        42,
        DEFAULT_IMAGE_START_TOKEN_ID,
        DEFAULT_IMAGE_TOKEN_ID,
        DEFAULT_IMAGE_NEWLINE_TOKEN_ID,
        DEFAULT_IMAGE_END_TOKEN_ID,
        77,
        120_122,
        120_123,
        120_124,
        88,
    ];
    let mask = build_hy4_engram_valid_mask(&tokens, &special);
    assert_eq!(
        mask,
        vec![false, true, true, true, true, false, true, true, true, false]
    );

    let num_heads = 16usize;
    let mut valid = vec![1u8; tokens.len() * num_heads];
    apply_hy4_engram_vision_mask(&mut valid, num_heads, &tokens, &special)
        .expect("apply engram vision mask");

    for (t, &is_vision) in mask.iter().enumerate() {
        let expected = if is_vision { 0u8 } else { 1u8 };
        assert!(
            valid[t * num_heads..(t + 1) * num_heads]
                .iter()
                .all(|&v| v == expected),
            "token {t} expected all {expected}"
        );
    }
}

#[test]
fn smart_resize_and_preprocessing_negative_controls_reject_invalid_inputs() {
    // Valid smart_resize sanity checks.
    assert_eq!(
        smart_resize(512, 512, 32, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS).unwrap(),
        (512, 512)
    );
    let (oh, ow) = smart_resize(4000, 3000, 32, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS).unwrap();
    assert_eq!(oh % 32, 0);
    assert_eq!(ow % 32, 0);
    assert!(oh * ow <= DEFAULT_MAX_PIXELS);
    let (uh, uw) = smart_resize(16, 16, 32, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS).unwrap();
    assert_eq!(uh % 32, 0);
    assert_eq!(uw % 32, 0);
    assert!(uh * uw >= DEFAULT_MIN_PIXELS);

    // Reject zero dimensions, zero factor, invalid bounds, and aspect ratio > 200.
    assert!(smart_resize(0, 64, 32, 4096, 4_194_304).is_err());
    assert!(smart_resize(64, 0, 32, 4096, 4_194_304).is_err());
    assert!(smart_resize(64, 64, 0, 4096, 4_194_304).is_err());
    assert!(smart_resize(64, 64, 32, 4096, 1024).is_err());
    assert!(smart_resize(10, 2001, 32, 4096, 4_194_304).is_err());

    let mut vc = Hy4VisionConfig {
        model_type: "hy_v4_flash".to_string(),
        hidden_size: 64,
        intermediate_size: 104,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: Some(4),
        num_channels: 3,
        patch_size: 16,
        spatial_merge_size: 2,
        out_hidden_size: 96,
        interpolate_mode: "bilinear".to_string(),
        rope_2d_theta: 10_000.0,
        rope_2d_percent: 1.0,
        perceive_pre_norm: true,
        perceive_post_norm: false,
        add_patchemb_bias: true,
        min_image_size: 32,
        max_image_size: 2048,
        max_vit_seq_len: Some(16),
        img_max_token_num: Some(10),
        rms_norm_eps: 1e-5,
        hidden_act: "gelu".to_string(),
        projector_type: Some("rmsnorm_mlp_adapter".to_string()),
    };

    // Wrong channel count (1 and 4 when expecting 3).
    assert!(prepare_rgb_image(&vc, &vec![0u8; 32 * 32], 32, 32, 1, 1024, 4096).is_err());
    assert!(prepare_rgb_image(&vc, &vec![0u8; 32 * 32 * 4], 32, 32, 4, 1024, 4096).is_err());
    assert!(prepare_aligned_rgb_image(&vc, &vec![0u8; 32 * 32 * 4], 32, 32, 4).is_err());

    // Wrong pixel buffer length.
    assert!(prepare_rgb_image(&vc, &[0u8; 100], 32, 32, 3, 1024, 4096).is_err());
    assert!(prepare_aligned_rgb_image(&vc, &[0u8; 100], 32, 32, 3).is_err());

    // Non-multiple-of-32 aligned dimensions.
    assert!(prepare_aligned_rgb_image(&vc, &vec![0u8; 30 * 32 * 3], 30, 32, 3).is_err());
    assert!(prepare_aligned_rgb_image(&vc, &vec![0u8; 32 * 34 * 3], 32, 34, 3).is_err());

    // Oversized grid exceeding `max_vit_seq_len = 16` (96x96 = 6x6 = 36 patches > 16).
    assert!(prepare_aligned_rgb_image(&vc, &vec![0u8; 96 * 96 * 3], 96, 96, 3).is_err());
    // Oversized visual token count exceeding `img_max_token_num = 10` (64x128 = 2*(4+1)=10 OK, 96x64 = 3*(2+1)=9 OK; raise max_vit_seq_len to isolate img_max_token_num).
    vc.max_vit_seq_len = Some(1024);
    assert!(prepare_aligned_rgb_image(&vc, &vec![0u8; 128 * 96 * 3], 128, 96, 3).is_err());

    // Corrupt `position_embedding` row count (neither edge^2 nor edge^2 + 1; note 10 == 3^2 + 1 is valid, 11 and 12 are not).
    assert!(resolve_position_grid_layout(0).is_err());
    assert!(resolve_position_grid_layout(11).is_err());
    assert!(resolve_position_grid_layout(12).is_err());
    assert!(interpolate_position_embedding(&vec![0.0; 11 * 8], 11, 8, 2, 2).is_err());
    assert!(interpolate_position_embedding(&[0.0; 5], 17, 8, 2, 2).is_err());

    // Malformed 3D MRoPE sequences.
    let g = Hy4ImageGrid::from_merged_size(2, 2, 16, 2).unwrap(); // expects 2*(2+1)=6 tokens
    assert!(build_hy4_mrope_positions(
        &[1, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_IMAGE_TOKEN_ID, 2],
        DEFAULT_IMAGE_TOKEN_ID,
        Some(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
        &[g]
    )
    .is_err());
    // Prompt ending in image token is rejected.
    assert!(build_hy4_mrope_positions(
        &[
            1,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_NEWLINE_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_NEWLINE_TOKEN_ID
        ],
        DEFAULT_IMAGE_TOKEN_ID,
        Some(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
        &[g]
    )
    .is_err());
    // Misplaced `image_newline_token_id` inside image span is rejected.
    assert!(build_hy4_mrope_positions(
        &[
            1,
            DEFAULT_IMAGE_NEWLINE_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_IMAGE_NEWLINE_TOKEN_ID,
            2
        ],
        DEFAULT_IMAGE_TOKEN_ID,
        Some(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
        &[g]
    )
    .is_err());
    // Missing grid for extra image span is rejected.
    assert!(build_hy4_mrope_positions(
        &[1, DEFAULT_IMAGE_TOKEN_ID, 2],
        DEFAULT_IMAGE_TOKEN_ID,
        None,
        &[]
    )
    .is_err());

    // Malformed Engram validity mask buffer length or zero heads.
    let special = Hy4VisionSpecialTokens {
        image_start: Some(DEFAULT_IMAGE_START_TOKEN_ID),
        image_pad: Some(DEFAULT_IMAGE_TOKEN_ID),
        image_newline: Some(DEFAULT_IMAGE_NEWLINE_TOKEN_ID),
        image_end: Some(DEFAULT_IMAGE_END_TOKEN_ID),
        video_start: None,
        video_pad: None,
        video_end: None,
    };
    let mut bad_valid = vec![1u8; 10];
    assert!(apply_hy4_engram_vision_mask(&mut bad_valid, 16, &[1, 2], &special).is_err());
    assert!(apply_hy4_engram_vision_mask(&mut [], 0, &[1], &special).is_err());
}
