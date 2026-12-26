#![forbid(unsafe_code)]
#![cfg(feature = "device-tests")]

//! End-to-end synthetic parity and failure-path verification suite for
//! `crates/models/mistral_large5`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use blocks::moe_cache::ExpertResidencyPolicy;
use blocks::NormWeightCentering;
use metal::kv_pool::KvFormat;
use metal::nn::WeightFormat;
use mistral_large5::config::{is_mistral_large5_dir, MistralLarge5Config, QUANT_GROUP_64};
use mistral_large5::model::{
    compare_logits, LogitMode, MistralLarge5BlockReadoutPlan, MistralLarge5CpuModel,
    MistralLarge5GpuTapTarget, MistralLarge5Model, MistralLarge5RuntimeOptions,
    MistralLarge5SessionSnapshot, VisionInjection,
};
use mistral_large5::vision::{
    pixtral_merged_token_layout, prepare_pixtral_image, vision_forward_cpu, PixtralImageInput,
    PixtralVisionBlockCpuWeights, PixtralVisionCpuWeights,
};
use mistral_large5::weights::{
    check_norm_centering_by_family, f32_to_bf16_rne, MistralLarge5Weights,
    MistralLarge5WeightsError, QuantBits,
};
use serde_json::{json, Value as JsonValue};
use tempfile::TempDir;
use vision::ImageTokenIds;

// ---------------------------------------------------------------------------
// Synthetic Deterministic Fixture Builder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FixtureSpec {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    moe_latent_size: usize,
    moe_intermediate_size: usize,
    n_routed_experts: usize,
    top_k: usize,
    linear_heads: usize,
    linear_dk: usize,
    linear_dv: usize,
    linear_steps: usize,
    conv_kernel: usize,
    attn_heads: usize,
    head_dim: usize,
    index_topk: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    mxfp4_u8_layout: bool,
    affine_trunk: bool,
    unaligned_mod16_8: bool,
    poison_mxfp4_scale: bool,
    include_mtp: bool,
    include_vision: bool,
}

impl Default for FixtureSpec {
    fn default() -> Self {
        Self {
            vocab_size: 64,
            hidden_size: 128,
            intermediate_size: 128,
            moe_latent_size: 64,
            moe_intermediate_size: 128,
            n_routed_experts: 16,
            top_k: 4,
            linear_heads: 2,
            linear_dk: 128,
            linear_dv: 64,
            linear_steps: 3,
            conv_kernel: 4,
            attn_heads: 2,
            head_dim: 256,
            index_topk: 12,
            index_n_heads: 4,
            index_head_dim: 128,
            mxfp4_u8_layout: false,
            affine_trunk: false,
            unaligned_mod16_8: false,
            poison_mxfp4_scale: false,
            include_mtp: true,
            include_vision: true,
        }
    }
}

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn bf16_bytes_from_f32(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Quantize FP32 `[rows, cols]` into MLX affine G64 `(packed_u32_bytes, bf16_scales, bf16_biases)`.
fn quantize_affine_g64(
    vals: &[f32],
    rows: usize,
    cols: usize,
    bits: QuantBits,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(cols % QUANT_GROUP_64, 0);
    let groups = cols / QUANT_GROUP_64;
    let b = bits.bits() as usize;
    let qmax = ((1u32 << b) - 1) as f32;
    let words_per_row = bits.packed_words_per_row(cols);
    let mut packed = vec![0u8; rows * words_per_row * 4];
    let mut scales_f32 = vec![0.0f32; rows * groups];
    let mut biases_f32 = vec![0.0f32; rows * groups];

    for r in 0..rows {
        let row_dst = &mut packed[r * words_per_row * 4..(r + 1) * words_per_row * 4];
        for g in 0..groups {
            let c0 = g * QUANT_GROUP_64;
            let slice = &vals[r * cols + c0..r * cols + c0 + QUANT_GROUP_64];
            let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let scale = ((max_v - min_v) / qmax).max(1e-6);
            scales_f32[r * groups + g] = scale;
            biases_f32[r * groups + g] = min_v;
            for (i, &v) in slice.iter().enumerate() {
                let q = (((v - min_v) / scale).round().clamp(0.0, qmax)) as u64;
                let bit_pos = (c0 + i) * b;
                let byte_idx = bit_pos / 8;
                let bit_shift = bit_pos % 8;
                let shifted = q << bit_shift;
                for k in 0..3 {
                    let b_byte = ((shifted >> (k * 8)) & 0xFF) as u8;
                    if b_byte != 0 {
                        assert!(
                            byte_idx + k < row_dst.len(),
                            "quantized bit packing overflows row buffer (byte {}/{})",
                            byte_idx + k,
                            row_dst.len()
                        );
                        row_dst[byte_idx + k] |= b_byte;
                    }
                }
            }
        }
    }
    (
        packed,
        bf16_bytes_from_f32(&scales_f32),
        bf16_bytes_from_f32(&biases_f32),
    )
}

struct TensorEntry {
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_safetensors_file(
    path: &Path,
    tensors: &BTreeMap<String, TensorEntry>,
    force_mod16_8: bool,
) -> u64 {
    let mut header_map = serde_json::Map::new();
    let mut offset = 0usize;
    let mut payload = Vec::new();
    for (name, entry) in tensors {
        let start = offset;
        let end = start + entry.bytes.len();
        header_map.insert(
            name.clone(),
            json!({
                "dtype": entry.dtype,
                "shape": entry.shape,
                "data_offsets": [start, end],
            }),
        );
        payload.extend_from_slice(&entry.bytes);
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&JsonValue::Object(header_map)).unwrap();
    // Adjust trailing ASCII spaces inside JSON header so `data_base = 8 + header_bytes.len()`
    // satisfies either `data_base % 16 == 0` (aligned) or `data_base % 16 == 8` (unaligned test).
    let target_rem = if force_mod16_8 { 8 } else { 0 };
    while (8 + header_bytes.len()) % 16 != target_rem {
        header_bytes.push(b' ');
    }
    let data_base = (8 + header_bytes.len()) as u64;
    let mut file_bytes = Vec::with_capacity(data_base as usize + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(path, &file_bytes).expect("write safetensors");
    data_base
}

struct FixtureBuilder {
    rng: DetRng,
    tensors: BTreeMap<String, TensorEntry>,
    mxfp4_u8_layout: bool,
}

impl FixtureBuilder {
    fn new(seed: u64, mxfp4_u8_layout: bool) -> Self {
        Self {
            rng: DetRng::new(seed),
            tensors: BTreeMap::new(),
            mxfp4_u8_layout,
        }
    }

    fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| bias + self.rng.next_f32(scale)).collect();
        self.tensors.insert(
            name,
            TensorEntry {
                dtype: "BF16",
                shape,
                bytes: bf16_bytes_from_f32(&vals),
            },
        );
    }

    fn add_f32(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| bias + self.rng.next_f32(scale)).collect();
        self.tensors.insert(
            name,
            TensorEntry {
                dtype: "F32",
                shape,
                bytes: f32_bytes(&vals),
            },
        );
    }

    fn add_linear(
        &mut self,
        stem: String,
        out_f: usize,
        in_f: usize,
        scale: f32,
        bits_opt: Option<QuantBits>,
    ) {
        let vals: Vec<f32> = (0..out_f * in_f)
            .map(|_| self.rng.next_f32(scale))
            .collect();
        if let Some(bits) = bits_opt {
            if in_f.is_multiple_of(QUANT_GROUP_64) {
                let (p, s, b) = quantize_affine_g64(&vals, out_f, in_f, bits);
                let words = bits.packed_words_per_row(in_f);
                let groups = in_f / QUANT_GROUP_64;
                self.tensors.insert(
                    format!("{stem}.weight"),
                    TensorEntry {
                        dtype: "U32",
                        shape: vec![out_f, words],
                        bytes: p,
                    },
                );
                self.tensors.insert(
                    format!("{stem}.scales"),
                    TensorEntry {
                        dtype: "BF16",
                        shape: vec![out_f, groups],
                        bytes: s,
                    },
                );
                self.tensors.insert(
                    format!("{stem}.biases"),
                    TensorEntry {
                        dtype: "BF16",
                        shape: vec![out_f, groups],
                        bytes: b,
                    },
                );
                return;
            }
        }
        self.tensors.insert(
            format!("{stem}.weight"),
            TensorEntry {
                dtype: "BF16",
                shape: vec![out_f, in_f],
                bytes: bf16_bytes_from_f32(&vals),
            },
        );
    }

    fn add_mxfp4_bank(
        &mut self,
        stem: String,
        experts: usize,
        out_f: usize,
        in_f: usize,
        poison: bool,
    ) {
        let w_bytes_len = experts * out_f * (in_f / 2);
        let s_bytes_len = experts * out_f * (in_f / 32);
        let mut w_bytes = vec![0u8; w_bytes_len];
        let mut s_bytes = vec![0u8; s_bytes_len];
        for b in &mut w_bytes {
            let lo = (self.rng.next_u64() & 0x0F) as u8;
            let hi = (self.rng.next_u64() & 0x0F) as u8;
            *b = lo | (hi << 4);
        }
        for s in &mut s_bytes {
            // Exponents around 2^-5 .. 2^-3 (UE8M0 122..124) keep activations well-scaled.
            *s = 122 + (self.rng.next_u64() % 3) as u8;
        }
        if poison && !s_bytes.is_empty() {
            s_bytes[0] = 0xFF;
        }
        let (w_dtype, w_shape) = if self.mxfp4_u8_layout {
            ("U8", vec![experts, out_f, in_f / 2])
        } else {
            ("U32", vec![experts, out_f, in_f / 8])
        };
        self.tensors.insert(
            format!("{stem}.weight"),
            TensorEntry {
                dtype: w_dtype,
                shape: w_shape,
                bytes: w_bytes,
            },
        );
        self.tensors.insert(
            format!("{stem}.scales"),
            TensorEntry {
                dtype: "U8",
                shape: vec![experts, out_f, in_f / 32],
                bytes: s_bytes,
            },
        );
    }
}

fn build_synthetic_checkpoint(spec: FixtureSpec) -> (TempDir, u64) {
    let dir = TempDir::new().expect("tempdir");
    let mut b = FixtureBuilder::new(0x51A7_E505_u64, spec.mxfp4_u8_layout);

    // 4-layer hybrid schedule covering all combinations:
    // L0: Linear + Dense, L1: Linear + None, L2: Full + Moe, L3: Linear + Moe
    let layer_types = [
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    ];
    let ffn_types = ["dense", "none", "moe", "moe"];

    let h = spec.hidden_size;
    let q_ch = spec.linear_heads * spec.linear_dk;
    let k_ch = spec.linear_heads * spec.linear_steps * spec.linear_dk;
    let v_ch = spec.linear_heads * spec.linear_steps * spec.linear_dv;
    let channels = q_ch + k_ch + v_ch;
    let gate_ch = spec.linear_heads * spec.linear_dv;
    let db_dim = spec.linear_heads * (1 + spec.linear_steps);
    let mqa_q_dim = spec.attn_heads * spec.head_dim;
    let mqa_qkv_dim = (spec.attn_heads + 2) * spec.head_dim;

    let q4 = if spec.affine_trunk {
        Some(QuantBits::Q4)
    } else {
        None
    };
    let q8 = if spec.affine_trunk {
        Some(QuantBits::Q8)
    } else {
        None
    };

    // Embeddings, readout, final norm, lm_head
    b.add_linear(
        "language_model.model.embed_tokens".to_string(),
        spec.vocab_size,
        h,
        0.15,
        q8,
    );
    b.add_f32(
        "language_model.model.wide_residual_readout.read_logit".to_string(),
        vec![3],
        0.2,
        0.0,
    );
    b.add_bf16(
        "language_model.model.norm.weight".to_string(),
        vec![h],
        0.05,
        1.0,
    );
    b.add_linear(
        "language_model.lm_head".to_string(),
        spec.vocab_size,
        h,
        0.1,
        q8,
    );

    for l in 0..4 {
        let p = format!("language_model.model.layers.{l}");
        b.add_f32(
            format!("{p}.attention_wide_residual.read_logit"),
            vec![3],
            0.2,
            0.0,
        );
        b.add_f32(
            format!("{p}.attention_wide_residual.write_logit"),
            vec![3],
            0.2,
            -2.0,
        );
        b.add_f32(
            format!("{p}.attention_wide_residual.retention_logit"),
            vec![3],
            0.2,
            2.0,
        );
        b.add_bf16(format!("{p}.input_layernorm.weight"), vec![h], 0.05, 1.0);

        if layer_types[l] == "linear_attention" {
            b.add_linear(
                format!("{p}.self_attn.wqkv_gate"),
                channels + gate_ch,
                h,
                0.06,
                q4,
            );
            b.add_linear(format!("{p}.self_attn.w_decay_beta"), db_dim, h, 0.06, None);
            b.add_bf16(
                format!("{p}.self_attn.conv1d.weight"),
                vec![channels, spec.conv_kernel, 1],
                0.08,
                0.0,
            );
            b.add_f32(
                format!("{p}.self_attn.A_log"),
                vec![spec.linear_heads],
                0.2,
                -1.5,
            );
            b.add_f32(
                format!("{p}.self_attn.dt_bias"),
                vec![spec.linear_heads],
                0.2,
                -1.0,
            );
            b.add_bf16(
                format!("{p}.self_attn.o_norm.weight"),
                vec![gate_ch],
                0.05,
                1.0,
            );
            b.add_linear(format!("{p}.self_attn.o_proj"), h, gate_ch, 0.06, q8);
        } else {
            b.add_linear(format!("{p}.self_attn.qkv_proj"), mqa_qkv_dim, h, 0.06, q8);
            b.add_linear(format!("{p}.self_attn.o_proj"), h, mqa_q_dim, 0.06, q8);
            b.add_linear(
                format!("{p}.self_attn.indexer.wq_b"),
                spec.index_n_heads * spec.index_head_dim,
                h,
                0.08,
                q8,
            );
            b.add_linear(
                format!("{p}.self_attn.indexer.wk"),
                spec.index_head_dim,
                h,
                0.08,
                None,
            );
            b.add_linear(
                format!("{p}.self_attn.indexer.weights_proj"),
                spec.index_n_heads,
                h,
                0.1,
                None,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.q_input_norm.weight"),
                vec![h],
                0.05,
                1.0,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.q_input_norm.bias"),
                vec![h],
                0.02,
                0.0,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.k_norm.weight"),
                vec![spec.index_head_dim],
                0.05,
                1.0,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.k_norm.bias"),
                vec![spec.index_head_dim],
                0.02,
                0.0,
            );
        }

        if ffn_types[l] != "none" {
            b.add_f32(
                format!("{p}.ffn_wide_residual.read_logit"),
                vec![3],
                0.2,
                0.0,
            );
            b.add_f32(
                format!("{p}.ffn_wide_residual.write_logit"),
                vec![3],
                0.2,
                -2.0,
            );
            b.add_f32(
                format!("{p}.ffn_wide_residual.retention_logit"),
                vec![3],
                0.2,
                2.0,
            );
            b.add_bf16(
                format!("{p}.post_attention_layernorm.weight"),
                vec![h],
                0.05,
                1.0,
            );
        }
        if ffn_types[l] == "dense" {
            b.add_linear(format!("{p}.mlp.w1"), spec.intermediate_size, h, 0.06, q4);
            b.add_linear(format!("{p}.mlp.w2"), h, spec.intermediate_size, 0.06, q8);
        } else if ffn_types[l] == "moe" {
            b.add_f32(
                format!("{p}.mlp.shortcut_wide_residual.read_logit"),
                vec![3],
                0.2,
                0.0,
            );
            b.add_bf16(format!("{p}.mlp.shortcut_norm.weight"), vec![h], 0.05, 1.0);
            b.add_linear(format!("{p}.mlp.gate"), spec.n_routed_experts, h, 0.1, None);
            b.add_f32(
                format!("{p}.mlp.router_biases"),
                vec![spec.n_routed_experts],
                0.05,
                0.0,
            );
            b.add_linear(
                format!("{p}.mlp.routed_expert_down_proj"),
                spec.moe_latent_size,
                h,
                0.06,
                q8,
            );
            b.add_bf16(
                format!("{p}.mlp.routed_expert_norm.weight"),
                vec![spec.moe_latent_size],
                0.05,
                1.0,
            );
            b.add_linear(
                format!("{p}.mlp.routed_expert_up_proj"),
                h,
                spec.moe_latent_size,
                0.06,
                q8,
            );
            b.add_linear(
                format!("{p}.mlp.shared_experts.w1"),
                spec.intermediate_size,
                h,
                0.06,
                q4,
            );
            b.add_linear(
                format!("{p}.mlp.shared_experts.w2"),
                h,
                spec.intermediate_size,
                0.06,
                q8,
            );
            b.add_mxfp4_bank(
                format!("{p}.mlp.switch_mlp.w1"),
                spec.n_routed_experts,
                spec.moe_intermediate_size,
                spec.moe_latent_size,
                spec.poison_mxfp4_scale && l == 2,
            );
            b.add_mxfp4_bank(
                format!("{p}.mlp.switch_mlp.w2"),
                spec.n_routed_experts,
                spec.moe_latent_size,
                spec.moe_intermediate_size,
                false,
            );
        }
    }

    if spec.include_mtp {
        let mp = "language_model.mtp";
        let l0 = "language_model.mtp.layers.0";
        b.add_bf16(format!("{mp}.norm_e.weight"), vec![h], 0.05, 1.0);
        b.add_bf16(format!("{mp}.norm_h.weight"), vec![h], 0.05, 1.0);
        b.add_linear(format!("{mp}.eagle_linear"), h, 2 * h, 0.05, None);
        b.add_bf16(format!("{mp}.norm.weight"), vec![h], 0.05, 1.0);
        b.add_bf16(format!("{l0}.input_layernorm.weight"), vec![h], 0.05, 1.0);
        b.add_bf16(
            format!("{l0}.post_attention_layernorm.weight"),
            vec![h],
            0.05,
            1.0,
        );
        b.add_linear(format!("{l0}.self_attn.qkv_proj"), mqa_qkv_dim, h, 0.06, q8);
        b.add_linear(format!("{l0}.self_attn.o_proj"), h, mqa_q_dim, 0.06, q8);
        b.add_linear(
            format!("{l0}.self_attn.indexer.wq_b"),
            spec.index_n_heads * spec.index_head_dim,
            h,
            0.08,
            q8,
        );
        b.add_linear(
            format!("{l0}.self_attn.indexer.wk"),
            spec.index_head_dim,
            h,
            0.08,
            None,
        );
        b.add_linear(
            format!("{l0}.self_attn.indexer.weights_proj"),
            spec.index_n_heads,
            h,
            0.1,
            None,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.q_input_norm.weight"),
            vec![h],
            0.05,
            1.0,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.q_input_norm.bias"),
            vec![h],
            0.02,
            0.0,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.k_norm.weight"),
            vec![spec.index_head_dim],
            0.05,
            1.0,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.k_norm.bias"),
            vec![spec.index_head_dim],
            0.02,
            0.0,
        );
        b.add_bf16(format!("{l0}.mlp.shortcut_norm.weight"), vec![h], 0.05, 1.0);
        b.add_linear(
            format!("{l0}.mlp.gate"),
            spec.n_routed_experts,
            h,
            0.1,
            None,
        );
        b.add_f32(
            format!("{l0}.mlp.router_biases"),
            vec![spec.n_routed_experts],
            0.05,
            0.0,
        );
        b.add_linear(
            format!("{l0}.mlp.routed_expert_down_proj"),
            spec.moe_latent_size,
            h,
            0.06,
            q8,
        );
        b.add_bf16(
            format!("{l0}.mlp.routed_expert_norm.weight"),
            vec![spec.moe_latent_size],
            0.05,
            1.0,
        );
        b.add_linear(
            format!("{l0}.mlp.routed_expert_up_proj"),
            h,
            spec.moe_latent_size,
            0.06,
            q8,
        );
        b.add_linear(
            format!("{l0}.mlp.shared_experts.w1"),
            spec.intermediate_size,
            h,
            0.06,
            q4,
        );
        b.add_linear(
            format!("{l0}.mlp.shared_experts.w2"),
            h,
            spec.intermediate_size,
            0.06,
            q8,
        );
        b.add_mxfp4_bank(
            format!("{l0}.mlp.switch_mlp.w1"),
            spec.n_routed_experts,
            spec.moe_intermediate_size,
            spec.moe_latent_size,
            false,
        );
        b.add_mxfp4_bank(
            format!("{l0}.mlp.switch_mlp.w2"),
            spec.n_routed_experts,
            spec.moe_latent_size,
            spec.moe_intermediate_size,
            false,
        );
    }

    let v_hidden = 256usize; // 2 heads * head_dim=128 (exercises BIDIR_ATTN_*_D128_BF16_KERNEL!)
    let v_inter = 512usize;
    let v_layers = 2usize;
    if spec.include_vision {
        b.add_bf16(
            "vision_tower.patch_conv.weight".to_string(),
            vec![v_hidden, 3, 14, 14],
            0.04,
            0.0,
        );
        b.add_bf16(
            "vision_tower.ln_pre.weight".to_string(),
            vec![v_hidden],
            0.05,
            1.0,
        );
        for l in 0..v_layers {
            let vp = format!("vision_tower.transformer.layers.{l}");
            // Intentionally near-zero learned scale (~0.05) matching Phase 0 upstream Pixtral observation!
            b.add_bf16(
                format!("{vp}.attention_norm.weight"),
                vec![v_hidden],
                0.01,
                0.05,
            );
            b.add_bf16(
                format!("{vp}.attention.q_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.attention.k_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.attention.v_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.attention.o_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(format!("{vp}.ffn_norm.weight"), vec![v_hidden], 0.05, 1.0);
            b.add_bf16(
                format!("{vp}.feed_forward.gate_proj.weight"),
                vec![v_inter, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.feed_forward.up_proj.weight"),
                vec![v_inter, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.feed_forward.down_proj.weight"),
                vec![v_hidden, v_inter],
                0.06,
                0.0,
            );
        }
        b.add_bf16(
            "multi_modal_projector.norm.weight".to_string(),
            vec![v_hidden],
            0.05,
            1.0,
        );
        b.add_bf16(
            "multi_modal_projector.patch_merger.merging_layer.weight".to_string(),
            vec![v_hidden, v_hidden * 4],
            0.05,
            0.0,
        );
        b.add_bf16(
            "multi_modal_projector.linear_1.weight".to_string(),
            vec![h, v_hidden],
            0.06,
            0.0,
        );
        b.add_bf16(
            "multi_modal_projector.linear_2.weight".to_string(),
            vec![h, h],
            0.06,
            0.0,
        );
    }

    let mut text_map = serde_json::Map::new();
    text_map.insert("model_type".into(), json!("mistral_large5"));
    text_map.insert("vocab_size".into(), json!(spec.vocab_size));
    text_map.insert("hidden_size".into(), json!(h));
    text_map.insert("num_hidden_layers".into(), json!(4));
    text_map.insert("layer_types".into(), json!(layer_types));
    text_map.insert("ffn_layer_types".into(), json!(ffn_types));
    text_map.insert("num_residual_streams".into(), json!(3));
    text_map.insert("wide_residual_max_forget".into(), json!(0.1));
    text_map.insert("linear_num_key_heads".into(), json!(spec.linear_heads));
    text_map.insert("linear_num_value_heads".into(), json!(spec.linear_heads));
    text_map.insert("linear_key_head_dim".into(), json!(spec.linear_dk));
    text_map.insert("linear_value_head_dim".into(), json!(spec.linear_dv));
    text_map.insert("linear_num_householder".into(), json!(spec.linear_steps));
    text_map.insert("linear_conv_kernel_dim".into(), json!(spec.conv_kernel));
    text_map.insert("num_attention_heads".into(), json!(spec.attn_heads));
    text_map.insert("num_key_value_heads".into(), json!(1));
    text_map.insert("head_dim".into(), json!(spec.head_dim));
    text_map.insert("v_head_dim".into(), json!(spec.head_dim));
    text_map.insert("index_topk".into(), json!(spec.index_topk));
    text_map.insert("index_n_heads".into(), json!(spec.index_n_heads));
    text_map.insert("index_head_dim".into(), json!(spec.index_head_dim));
    text_map.insert("indexer_norm_eps".into(), json!(1e-6));
    text_map.insert("n_routed_experts".into(), json!(spec.n_routed_experts));
    text_map.insert("num_experts_per_tok".into(), json!(spec.top_k));
    text_map.insert("n_shared_experts".into(), json!(1));
    text_map.insert("moe_latent_size".into(), json!(spec.moe_latent_size));
    text_map.insert(
        "moe_intermediate_size".into(),
        json!(spec.moe_intermediate_size),
    );
    text_map.insert("intermediate_size".into(), json!(spec.intermediate_size));
    text_map.insert("routed_scaling_factor".into(), json!(3.16));
    text_map.insert("activation_tanh_clamp_scale".into(), json!(16.0));
    text_map.insert("scoring_func".into(), json!("sigmoid"));
    text_map.insert("router_bias_space".into(), json!("score"));
    text_map.insert("norm_topk_prob".into(), json!(true));
    text_map.insert("use_load_balancing_bias".into(), json!(true));
    text_map.insert("shortcut_moe_pos1".into(), json!(true));
    text_map.insert("rms_norm_eps".into(), json!(1e-5));
    text_map.insert("tie_word_embeddings".into(), json!(false));
    text_map.insert("unemb_logits_in_fp32".into(), json!(true));
    text_map.insert("bos_token_id".into(), json!(1));
    text_map.insert("eos_token_id".into(), json!(2));
    text_map.insert("pad_token_id".into(), json!(11));
    if spec.include_mtp {
        text_map.insert(
            "mtp_config".into(),
            json!({
                "num_nextn_predict_layers": 1,
                "depth": 3,
                "shortcut_moe": true,
                "index_topk": spec.index_topk
            }),
        );
    }

    let mut cfg_doc = json!({
        "architectures": ["MistralLarge5ForConditionalGeneration"],
        "model_type": "mistral_large5",
        "image_token_index": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "text_config": JsonValue::Object(text_map)
    });
    if spec.include_vision {
        cfg_doc["vision_config"] = json!({
            "model_type": "pixtral",
            "hidden_size": v_hidden,
            "intermediate_size": v_inter,
            "num_hidden_layers": v_layers,
            "num_attention_heads": 2,
            "head_dim": 128,
            "patch_size": 14,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
            "rope_theta": 10000.0
        });
    }
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg_doc).unwrap(),
    )
    .expect("write config.json");

    let data_base = write_safetensors_file(
        &dir.path().join("model.safetensors"),
        &b.tensors,
        spec.unaligned_mod16_8,
    );
    (dir, data_base)
}

fn load_cpu_vision_weights(dir: &Path) -> PixtralVisionCpuWeights {
    let cfg = MistralLarge5Config::from_dir(dir).unwrap();
    let weights = MistralLarge5Weights::open_dir(dir).unwrap();
    let vcfg = cfg.vision_config.clone().unwrap();
    let mut layers = Vec::new();
    for l in 0..vcfg.num_hidden_layers {
        let p = format!("vision_tower.transformer.layers.{l}");
        layers.push(PixtralVisionBlockCpuWeights {
            attention_norm: weights
                .read_tensor_f32(&format!("{p}.attention_norm.weight"))
                .unwrap(),
            q_proj: weights
                .read_tensor_f32(&format!("{p}.attention.q_proj.weight"))
                .unwrap(),
            k_proj: weights
                .read_tensor_f32(&format!("{p}.attention.k_proj.weight"))
                .unwrap(),
            v_proj: weights
                .read_tensor_f32(&format!("{p}.attention.v_proj.weight"))
                .unwrap(),
            o_proj: weights
                .read_tensor_f32(&format!("{p}.attention.o_proj.weight"))
                .unwrap(),
            ffn_norm: weights
                .read_tensor_f32(&format!("{p}.ffn_norm.weight"))
                .unwrap(),
            gate_proj: weights
                .read_tensor_f32(&format!("{p}.feed_forward.gate_proj.weight"))
                .unwrap(),
            up_proj: weights
                .read_tensor_f32(&format!("{p}.feed_forward.up_proj.weight"))
                .unwrap(),
            down_proj: weights
                .read_tensor_f32(&format!("{p}.feed_forward.down_proj.weight"))
                .unwrap(),
        });
    }
    PixtralVisionCpuWeights {
        vcfg,
        text_hidden_size: cfg.text_config.hidden_size,
        patch_conv: weights
            .read_tensor_f32("vision_tower.patch_conv.weight")
            .unwrap(),
        ln_pre: weights
            .read_tensor_f32("vision_tower.ln_pre.weight")
            .unwrap(),
        layers,
        pre_mm_projector_norm: weights
            .read_tensor_f32("multi_modal_projector.norm.weight")
            .unwrap(),
        patch_merger: weights
            .read_tensor_f32("multi_modal_projector.patch_merger.merging_layer.weight")
            .unwrap(),
        linear_1: weights
            .read_tensor_f32("multi_modal_projector.linear_1.weight")
            .unwrap(),
        linear_2: weights
            .read_tensor_f32("multi_modal_projector.linear_2.weight")
            .unwrap(),
    }
}

// ---------------------------------------------------------------------------
// Parity & Failure-Path Tests
// ---------------------------------------------------------------------------

#[test]
fn single_token_vs_chunked_prefill_and_cpu_reference_parity_u32_and_u8_mxfp4() {
    for (mxfp4_u8, affine_trunk) in [(false, false), (true, true)] {
        let (dir, data_base) = build_synthetic_checkpoint(FixtureSpec {
            mxfp4_u8_layout: mxfp4_u8,
            affine_trunk,
            ..FixtureSpec::default()
        });
        assert_eq!(data_base % 16, 0);
        assert!(is_mistral_large5_dir(dir.path()));

        let cpu = MistralLarge5CpuModel::load(dir.path()).expect("load CPU oracle");
        let mut cpu_cache = cpu.new_cache();

        let mut model = MistralLarge5Model::open(
            dir.path(),
            MistralLarge5RuntimeOptions {
                max_context: 64,
                max_batch_tokens: 32,
                kv_format: KvFormat::Bf16,
                expert_residency: ExpertResidencyPolicy::ForceResident,
                ..MistralLarge5RuntimeOptions::default()
            },
        )
        .expect("open GPU model");

        let prompt: Vec<u32> = (0..18u32).map(|i| (i * 5 + 3) % 64).collect();
        let cpu_out = cpu.forward_tokens(&mut cpu_cache, &prompt, None);

        // 1. Step-by-step single-token decode on GPU
        let mut s_r1 = model.new_session().expect("session r1");
        let mut last_r1_logits = Vec::new();
        for &tok in &prompt {
            let out = model
                .forward_tokens(&mut s_r1, &[tok], LogitMode::LastRow, &[], None, false)
                .expect("r1 step");
            last_r1_logits = out.logits;
        }
        let cmp_r1 = compare_logits(&cpu_out.logits, &last_r1_logits);
        assert!(
            cmp_r1.cosine_similarity > 0.9995,
            "mxfp4_u8={mxfp4_u8} affine={affine_trunk} r1 vs CPU cosine={} max_abs={}",
            cmp_r1.cosine_similarity,
            cmp_r1.max_abs_diff
        );
        assert_eq!(
            cmp_r1.argmax_a, cmp_r1.argmax_b,
            "single-token greedy token must match CPU oracle"
        );

        // 2. Chunked prefill (M = 18 > 16, hitting WY GDP + bucketed MXFP4 MoE + sparse DSA!)
        let mut s_chunk = model.new_session().expect("session chunk");
        let chunk_out = model
            .forward_tokens(&mut s_chunk, &prompt, LogitMode::LastRow, &[], None, false)
            .expect("chunked prefill");
        let cmp_chunk = compare_logits(&last_r1_logits, &chunk_out.logits);
        assert!(
            cmp_chunk.cosine_similarity > 0.9995,
            "mxfp4_u8={mxfp4_u8} affine={affine_trunk} chunk vs r1 cosine={} max_abs={}",
            cmp_chunk.cosine_similarity,
            cmp_chunk.max_abs_diff
        );
        assert_eq!(cmp_chunk.argmax_a, cmp_chunk.argmax_b);
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn dsa_sparse_transition_bf16_and_int8_parity() {
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec {
        index_topk: 8,
        ..FixtureSpec::default()
    });
    let cpu = MistralLarge5CpuModel::load(dir.path()).expect("cpu");
    let tokens: Vec<u32> = (0..20u32).map(|i| (i * 7 + 1) % 64).collect();

    let mut cpu_cache = cpu.new_cache();
    let cpu_pre = cpu.forward_tokens(&mut cpu_cache, &tokens[..8], None);
    let cpu_post = cpu.forward_tokens(&mut cpu_cache, &tokens[8..], None);

    for kv_fmt in [KvFormat::Bf16, KvFormat::Int8] {
        let mut model = MistralLarge5Model::open(
            dir.path(),
            MistralLarge5RuntimeOptions {
                max_context: 64,
                max_batch_tokens: 16,
                kv_format: kv_fmt,
                expert_residency: ExpertResidencyPolicy::ForceResident,
                ..MistralLarge5RuntimeOptions::default()
            },
        )
        .expect("open model");
        let mut sess = model.new_session().expect("session");
        let pre = model
            .forward_tokens(
                &mut sess,
                &tokens[..8],
                LogitMode::LastRow,
                &[],
                None,
                false,
            )
            .expect("pre-topk");
        let c_pre = compare_logits(&cpu_pre.logits, &pre.logits);
        assert!(
            c_pre.cosine_similarity > 0.999,
            "kv_fmt={kv_fmt:?} pre-topk cos={}",
            c_pre.cosine_similarity
        );
        assert_eq!(c_pre.argmax_a, c_pre.argmax_b);

        // Cross `index_topk = 8` -> `20` (sparse DSA active!)
        let post = model
            .forward_tokens(
                &mut sess,
                &tokens[8..],
                LogitMode::LastRow,
                &[],
                None,
                false,
            )
            .expect("post-topk");
        let c_post = compare_logits(&cpu_post.logits, &post.logits);
        assert!(
            c_post.cosine_similarity > 0.998,
            "kv_fmt={kv_fmt:?} post-topk cos={} max_abs={}",
            c_post.cosine_similarity,
            c_post.max_abs_diff
        );
        assert_eq!(c_post.argmax_a, c_post.argmax_b);
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn streamed_moe_zero_open_reads_slots_eq_topk_and_promotion_parity() {
    let spec = FixtureSpec::default();
    let (dir, _) = build_synthetic_checkpoint(spec);
    let prompt: Vec<u32> = (0..18u32).map(|i| (i * 3 + 2) % 64).collect();

    // 1. FullResident reference
    let mut full_model = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            max_context: 64,
            max_batch_tokens: 32,
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open full");
    let mut s_full = full_model.new_session().unwrap();
    let out_full = full_model
        .forward_tokens(&mut s_full, &prompt, LogitMode::LastRow, &[], None, false)
        .unwrap();

    // 2. Context-First Default-Lazy Streamed at minimum `slots == top_k` (4 slots for 16 experts!)
    let mut min_streamed = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            max_context: 64,
            max_batch_tokens: 32,
            expert_residency: ExpertResidencyPolicy::Auto,
            streamed_slots_per_layer: Some(spec.top_k),
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open min streamed");
    assert_eq!(
        min_streamed.weights().cold_expert_bytes_read(),
        0,
        "Default-Lazy Streamed open() MUST read 0 cold routed-expert bytes"
    );
    assert!(!min_streamed.all_moe_layers_promoted());

    let mut s_min = min_streamed.new_session().unwrap();
    let out_min = min_streamed
        .forward_tokens(&mut s_min, &prompt, LogitMode::LastRow, &[], None, false)
        .unwrap();
    assert!(
        min_streamed.weights().cold_expert_bytes_read() > 0,
        "forward must stream routed experts on demand"
    );
    let cmp_min = compare_logits(&out_full.logits, &out_min.logits);
    assert!(
        cmp_min.max_abs_diff < 1e-4,
        "slots == top_k streamed MoE must match FullResident (max_abs={})",
        cmp_min.max_abs_diff
    );
    assert_eq!(cmp_min.argmax_a, cmp_min.argmax_b);

    // 3. Promote `Streamed -> FullResident` in place and verify next decode token matches!
    min_streamed
        .promote_all_moe_to_full_resident()
        .expect("promote in place");
    assert!(min_streamed.all_moe_layers_promoted());
    let next_tok = cmp_min.argmax_a as u32;
    let out_full_next = full_model
        .forward_tokens(
            &mut s_full,
            &[next_tok],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let out_promo_next = min_streamed
        .forward_tokens(
            &mut s_min,
            &[next_tok],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let cmp_promo = compare_logits(&out_full_next.logits, &out_promo_next.logits);
    assert!(
        cmp_promo.max_abs_diff < 1e-4,
        "promoted FullResident must match eager FullResident (max_abs={})",
        cmp_promo.max_abs_diff
    );
    assert_eq!(cmp_promo.argmax_a, cmp_promo.argmax_b);
}

#[cfg(feature = "device-tests")]
#[test]
fn unaligned_shard_mod16_8_and_poisoned_mxfp4_rejection() {
    // 1. Synthetic shard with `data_base % 16 == 8` (under MTL_DEBUG_LAYER=1!)
    let (dir_aligned, db_aligned) = build_synthetic_checkpoint(FixtureSpec {
        unaligned_mod16_8: false,
        ..FixtureSpec::default()
    });
    let (dir_unaligned, db_unaligned) = build_synthetic_checkpoint(FixtureSpec {
        unaligned_mod16_8: true,
        ..FixtureSpec::default()
    });
    assert_eq!(db_aligned % 16, 0);
    assert_eq!(db_unaligned % 16, 8);

    let mut m_aligned =
        MistralLarge5Model::open(dir_aligned.path(), MistralLarge5RuntimeOptions::default())
            .expect("open aligned");
    let mut m_unaligned =
        MistralLarge5Model::open(dir_unaligned.path(), MistralLarge5RuntimeOptions::default())
            .expect("open unaligned via PreadTransport");
    assert!(
        m_unaligned
            .weights()
            .alignment_warnings()
            .iter()
            .any(|w| w.starts_with("genie: warning:") && w.contains("mod 16 = 8")),
        "unaligned shard must emit genie: warning: naming mod 16 = 8"
    );

    let mut s1 = m_aligned.new_session().unwrap();
    let mut s2 = m_unaligned.new_session().unwrap();
    let o1 = m_aligned
        .forward_tokens(&mut s1, &[1, 4, 7], LogitMode::LastRow, &[], None, false)
        .unwrap();
    let o2 = m_unaligned
        .forward_tokens(&mut s2, &[1, 4, 7], LogitMode::LastRow, &[], None, false)
        .unwrap();
    let cmp = compare_logits(&o1.logits, &o2.logits);
    assert!(
        cmp.max_abs_diff < 1e-4,
        "unaligned shard PreadTransport fallback must match aligned shard (max_abs={})",
        cmp.max_abs_diff
    );
    assert_eq!(cmp.argmax_a, cmp.argmax_b);

    // 2. Poisoned UE8M0 == 0xFF scale byte MUST fail closed!
    let (dir_poison, _) = build_synthetic_checkpoint(FixtureSpec {
        poison_mxfp4_scale: true,
        ..FixtureSpec::default()
    });
    let err = MistralLarge5Model::open(
        dir_poison.path(),
        MistralLarge5RuntimeOptions {
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .err()
    .expect("poisoned 0xFF UE8M0 scale must fail closed");
    assert!(
        matches!(
            err,
            mistral_large5::MistralLarge5ModelError::Weights(
                MistralLarge5WeightsError::InvalidMxfp4Scale { .. }
            )
        ),
        "unexpected error variant: {err}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn lazy_pixtral_vision_zero_text_uma_norm_families_and_embedding_parity() {
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec {
        include_vision: true,
        ..FixtureSpec::default()
    });

    // Per-family norm centering separates one-centered text norms from near-zero Pixtral attention_norm.
    let cfg = MistralLarge5Config::from_dir(dir.path()).unwrap();
    let w = MistralLarge5Weights::open_dir(dir.path()).unwrap();
    let report = check_norm_centering_by_family(&w, &cfg).expect("norm report");
    assert_eq!(report.text_centering, NormWeightCentering::OneCentered);
    assert_eq!(
        report.vision_attention_centering,
        Some(NormWeightCentering::OneCentered)
    );
    assert!(report.text_sample_means.iter().all(|&m| m > 0.8));
    assert!(report
        .vision_attention_sample_means
        .iter()
        .all(|&m| m < 0.2));
    assert!(
        report.warnings.is_empty(),
        "near-zero Pixtral attention_norm must not trigger false text-norm warnings: {:?}",
        report.warnings
    );

    // Text-only run allocates 0 B of vision UMA!
    let mut model =
        MistralLarge5Model::open(dir.path(), MistralLarge5RuntimeOptions::default()).unwrap();
    assert!(!model.has_loaded_vision_encoder());
    assert_eq!(model.vision_gpu_bytes(), 0);

    let mut sess = model.new_session().unwrap();
    let _ = model
        .forward_tokens(&mut sess, &[1, 5, 9], LogitMode::LastRow, &[], None, false)
        .unwrap();
    assert_eq!(
        model.vision_gpu_bytes(),
        0,
        "text-only forward must keep vision_gpu_bytes == 0"
    );

    // Lazily load Pixtral encoder on demand and verify GPU vs CPU FP64 reference!
    let img_w = 56u32;
    let img_h = 28u32;
    let mut rgb = vec![0u8; (img_w * img_h * 3) as usize];
    for (i, b) in rgb.iter_mut().enumerate() {
        *b = ((i * 37 + 13) % 256) as u8;
    }
    let input = PixtralImageInput {
        rgb,
        width: img_w,
        height: img_h,
    };
    let (prepared, gpu_emb) = model.encode_image(&input).expect("encode image");
    assert!(model.has_loaded_vision_encoder());
    assert!(model.vision_gpu_bytes() > 0);

    // Verify exact merged layout (`28x56` with patch 14, merge 2 -> 1x2 merged grid: [IMG, IMG, IMG_END]).
    let layout_ids = pixtral_merged_token_layout(&prepared, ImageTokenIds::pixtral_default());
    assert_eq!(layout_ids, vec![10, 10, 13]);

    let cpu_w = load_cpu_vision_weights(dir.path());
    let prepared_ref = prepare_pixtral_image(&cpu_w.vcfg, &input).unwrap();
    let cpu_emb = vision_forward_cpu(&cpu_w, &prepared_ref).expect("cpu vision");
    let cmp = compare_logits(&cpu_emb, &gpu_emb);
    assert!(
        cmp.cosine_similarity > 0.999,
        "Pixtral GPU vs CPU vision cosine={} max_abs={}",
        cmp.cosine_similarity,
        cmp.max_abs_diff
    );

    // Verify VisionInjection cleanly injects projected embeddings into forward_tokens.
    let mut v_sess = model.new_session().unwrap();
    let prompt_with_img = vec![1, 10, 10, 13, 5];
    let out_v = model
        .forward_tokens(
            &mut v_sess,
            &prompt_with_img,
            LogitMode::LastRow,
            &[VisionInjection {
                token_offset: 1,
                embeddings: &gpu_emb,
            }],
            None,
            false,
        )
        .expect("multimodal forward");
    assert!(out_v.logits.iter().all(|v| v.is_finite()));
}

#[cfg(feature = "device-tests")]
#[test]
fn native_mtp_3_token_draft_verify_and_partial_rejection_rollback_parity() {
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec {
        include_mtp: true,
        ..FixtureSpec::default()
    });
    let mut model =
        MistralLarge5Model::open(dir.path(), MistralLarge5RuntimeOptions::default()).unwrap();
    assert!(!model.has_loaded_mtp());
    assert_eq!(model.mtp_gpu_bytes(), 0);

    let prompt = vec![1u32, 4, 9, 12, 17];
    // Baseline non-speculative M = 1 greedy decode for 7 tokens after prompt
    let mut s_base = model.new_session().unwrap();
    let p_out = model
        .forward_tokens(&mut s_base, &prompt, LogitMode::LastRow, &[], None, false)
        .unwrap();
    let first_tok = p_out
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let mut base_tokens = vec![first_tok];
    let mut cur = first_tok;
    for _ in 0..6 {
        let o = model
            .forward_tokens(&mut s_base, &[cur], LogitMode::LastRow, &[], None, false)
            .unwrap();
        cur = o
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        base_tokens.push(cur);
    }

    // Speculative session with lazy native MTP + forced partial rejection!
    let mut s_mtp = model.new_session().unwrap();
    model.enable_session_mtp(&mut s_mtp).expect("lazy load mtp");
    assert!(model.has_loaded_mtp());
    assert!(model.mtp_gpu_bytes() > 0);

    let p_mtp = model
        .forward_tokens(&mut s_mtp, &prompt, LogitMode::LastRow, &[], None, true)
        .unwrap();
    let anchor = p_mtp
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(anchor, first_tok);

    let drafts = model
        .propose_mtp(&mut s_mtp, anchor, 3)
        .expect("propose 3 drafts");
    assert_eq!(drafts.draft_tokens.len(), 3);

    // Construct a verify window where draft #1 is correct (`base_tokens[1]`) and draft #2 is
    // deliberately poisoned to force partial rejection (`accepted_drafts == 1 < 3`).
    let poisoned = (base_tokens[2] + 1) % 64;
    let verify_window = vec![anchor, base_tokens[1], poisoned, drafts.draft_tokens[2]];
    let ver = model
        .verify_mtp(&mut s_mtp, &verify_window)
        .expect("verify with partial rejection");
    assert_eq!(ver.accepted_drafts, 1);
    assert_eq!(ver.emitted_tokens, vec![base_tokens[1], base_tokens[2]]);

    // Continue decoding 4 more tokens from rolled-back state — MUST match baseline 100.0%!
    let mut spec_tokens = vec![anchor];
    spec_tokens.extend_from_slice(&ver.emitted_tokens);
    let mut cur_s = *spec_tokens.last().unwrap();
    for _ in 0..4 {
        let o = model
            .forward_tokens(&mut s_mtp, &[cur_s], LogitMode::LastRow, &[], None, false)
            .unwrap();
        cur_s = o
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        spec_tokens.push(cur_s);
    }
    assert_eq!(
        spec_tokens, base_tokens,
        "partial MTP rejection rollback must preserve 100.0% greedy parity on future tokens"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn dflash2_block_readout_taps_snapshot_codec_and_eval_nll_parity() {
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec::default());
    let cpu = MistralLarge5CpuModel::load(dir.path()).unwrap();
    let mut model =
        MistralLarge5Model::open(dir.path(), MistralLarge5RuntimeOptions::default()).unwrap();

    let tokens = vec![1u32, 6, 11, 22, 33, 44];
    let plan = MistralLarge5BlockReadoutPlan {
        target_layer_ids: vec![0, 2, 3],
    };

    // 1. DFlash2 `block_readout` tap parity vs CPU reference
    let mut cpu_cache = cpu.new_cache();
    let cpu_out = cpu.forward_tokens(&mut cpu_cache, &tokens, Some(&plan));

    let mut sess = model.new_session().unwrap();
    let gpu_out = model
        .forward_tokens(
            &mut sess,
            &tokens,
            LogitMode::LastRow,
            &[],
            Some(&plan),
            false,
        )
        .unwrap();
    assert_eq!(gpu_out.block_readout_taps.len(), 3);
    for (idx, (c_tap, g_tap)) in cpu_out
        .block_readout_taps
        .iter()
        .zip(gpu_out.block_readout_taps.iter())
        .enumerate()
    {
        let cmp = compare_logits(c_tap, g_tap);
        assert!(
            cmp.cosine_similarity > 0.9995,
            "block_readout tap {idx} cosine={} max_abs={}",
            cmp.cosine_similarity,
            cmp.max_abs_diff
        );
    }

    // 2. State snapshot codec round-trip + corrupt-payload rejection
    let snap = model.snapshot_session(&sess).expect("snapshot");
    let encoded = snap.non_page_state_to_bytes();
    let decoded = MistralLarge5SessionSnapshot::from_non_page_bytes(
        &encoded,
        snap.kv_pages.clone(),
        Vec::new(),
    )
    .expect("decode snapshot");
    // Corrupt/truncated bytes must fail closed
    assert!(MistralLarge5SessionSnapshot::from_non_page_bytes(
        &encoded[..encoded.len() - 5],
        Vec::new(),
        Vec::new()
    )
    .is_err());

    let mut restored_sess = model.new_session().unwrap();
    model
        .restore_session(&mut restored_sess, &decoded)
        .expect("restore");
    let next_orig = model
        .forward_tokens(&mut sess, &[7, 15], LogitMode::LastRow, &[], None, false)
        .unwrap();
    let next_rest = model
        .forward_tokens(
            &mut restored_sess,
            &[7, 15],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let cmp_snap = compare_logits(&next_orig.logits, &next_rest.logits);
    assert!(
        cmp_snap.max_abs_diff < 1e-4,
        "snapshot restore must match uninterrupted session (max_abs={})",
        cmp_snap.max_abs_diff
    );
    assert_eq!(cmp_snap.argmax_a, cmp_snap.argmax_b);

    // 3. Teacher-forced NLL (`eval-ppl`) parity vs CPU reference
    let gpu_ppl = model.eval_nll(&tokens).expect("eval_nll");
    assert!(gpu_ppl.total_nll.is_finite() && gpu_ppl.perplexity.is_finite());
    assert_eq!(gpu_ppl.token_count, tokens.len() - 1);

    let mut cpu_cache2 = cpu.new_cache();
    let mut cpu_total_nll = 0.0f64;
    for i in 0..tokens.len() - 1 {
        let o = cpu.forward_tokens(&mut cpu_cache2, &[tokens[i]], None);
        let max_l = o.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f64 = o
            .logits
            .iter()
            .map(|&v| (f64::from(v) - f64::from(max_l)).exp())
            .sum();
        let target = tokens[i + 1] as usize;
        cpu_total_nll += -(f64::from(o.logits[target]) - f64::from(max_l) - sum_e.ln());
    }
    let cpu_mean_nll = cpu_total_nll / (tokens.len() - 1) as f64;
    assert!(
        (gpu_ppl.mean_nll - cpu_mean_nll).abs() < 5e-3,
        "eval_nll mean_nll={} vs cpu={cpu_mean_nll}",
        gpu_ppl.mean_nll
    );
}

#[test]
fn demand_grown_dsa_chunked_cold_tier_codec_and_chunked_eval_nll() {
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec {
        index_topk: 8,
        ..FixtureSpec::default()
    });
    let cpu = MistralLarge5CpuModel::load(dir.path()).expect("cpu");
    let mut cpu_cache = cpu.new_cache();

    let mut model = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            max_context: 4096,
            max_batch_tokens: 4, // Force multi-chunk `eval_nll` and prefill!
            page_size: 8,
            kv_pool_pages: Some(32),
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open model");

    // 1. Fresh session must allocate 0 B of demand-grown `dsa_k_caches` (never eager 4096 rows).
    let mut sess = model.new_session().expect("session");
    assert_eq!(sess.dsa_k_capacity_tokens(), 0);
    assert_eq!(sess.dsa_k_cache_bytes(), 0);

    // 2. Grow incrementally across multiple doublings (5 -> 13 -> 22) and verify exact CPU parity.
    let tokens: Vec<u32> = (0..22u32).map(|i| (i * 11 + 5) % 64).collect();
    let _ = model
        .forward_tokens(&mut sess, &tokens[..5], LogitMode::None, &[], None, false)
        .unwrap();
    assert!(sess.dsa_k_capacity_tokens() >= 5 && sess.dsa_k_capacity_tokens() <= 16);

    let _ = model
        .forward_tokens(&mut sess, &tokens[5..13], LogitMode::None, &[], None, false)
        .unwrap();
    assert!(sess.dsa_k_capacity_tokens() >= 13 && sess.dsa_k_capacity_tokens() <= 32);

    let gpu_final = model
        .forward_tokens(
            &mut sess,
            &tokens[13..],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    assert!(sess.dsa_k_capacity_tokens() >= 22 && sess.dsa_k_capacity_tokens() < 4096);

    let cpu_final = cpu.forward_tokens(&mut cpu_cache, &tokens, None);
    let cmp = compare_logits(&cpu_final.logits, &gpu_final.logits);
    assert!(
        cmp.cosine_similarity > 0.9995,
        "demand-grown DSA cosine={} max_abs={}",
        cmp.cosine_similarity,
        cmp.max_abs_diff
    );
    assert_eq!(cmp.argmax_a, cmp.argmax_b);

    // 3. Chunked `ColdTier` snapshot codec (`meta_and_gdp_to_bytes` + per-page `dsa_page_chunk_bytes`).
    let snap = model.snapshot_session(&sess).expect("snapshot");
    let meta_bytes = snap.meta_and_gdp_to_bytes();
    let page_size = 8usize;
    let idim = model.config().text_config.index_head_dim;
    let num_pages = snap.position.div_ceil(page_size);
    let mut dsa_chunks = Vec::with_capacity(num_pages);
    for p in 0..num_pages {
        dsa_chunks.push(
            snap.dsa_page_chunk_bytes(p, page_size, idim)
                .expect("extract dsa page chunk"),
        );
    }
    // Meta blob must exclude unbounded DSA arrays.
    let full_non_page = snap.non_page_state_to_bytes();
    assert!(meta_bytes.len() < full_non_page.len());

    let restored_snap = MistralLarge5SessionSnapshot::from_meta_and_page_chunks(
        &meta_bytes,
        snap.kv_pages.clone(),
        &dsa_chunks,
        Vec::new(),
        &[],
        page_size,
        idim,
    )
    .expect("reconstruct chunked snapshot");
    // Truncated meta and mismatched chunk counts must fail closed.
    assert!(MistralLarge5SessionSnapshot::from_meta_and_page_chunks(
        &meta_bytes[..meta_bytes.len() - 4],
        snap.kv_pages.clone(),
        &dsa_chunks,
        Vec::new(),
        &[],
        page_size,
        idim,
    )
    .is_err());
    assert!(MistralLarge5SessionSnapshot::from_meta_and_page_chunks(
        &meta_bytes,
        snap.kv_pages.clone(),
        &dsa_chunks[..num_pages - 1],
        Vec::new(),
        &[],
        page_size,
        idim,
    )
    .is_err());

    let mut sess_restored = model.new_session().unwrap();
    model
        .restore_session(&mut sess_restored, &restored_snap)
        .expect("restore chunked snapshot");
    let next_orig = model
        .forward_tokens(&mut sess, &[9, 21], LogitMode::LastRow, &[], None, false)
        .unwrap();
    let next_rest = model
        .forward_tokens(
            &mut sess_restored,
            &[9, 21],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let cmp_chunk_snap = compare_logits(&next_orig.logits, &next_rest.logits);
    assert!(
        cmp_chunk_snap.max_abs_diff < 1e-4,
        "chunked ColdTier restore mismatch max_abs={}",
        cmp_chunk_snap.max_abs_diff
    );
    assert_eq!(cmp_chunk_snap.argmax_a, cmp_chunk_snap.argmax_b);

    // 4. Chunked `eval_nll` over 14 tokens (> 3 * max_batch_tokens = 4) matches CPU oracle.
    let eval_toks = &tokens[..14];
    let ppl = model.eval_nll(eval_toks).expect("chunked eval_nll");
    assert_eq!(ppl.token_count, eval_toks.len() - 1);
    let mut cpu_eval_cache = cpu.new_cache();
    let mut cpu_nll = 0.0f64;
    for i in 0..eval_toks.len() - 1 {
        let o = cpu.forward_tokens(&mut cpu_eval_cache, &[eval_toks[i]], None);
        let max_l = o.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f64 = o
            .logits
            .iter()
            .map(|&v| (f64::from(v) - f64::from(max_l)).exp())
            .sum();
        cpu_nll +=
            -(f64::from(o.logits[eval_toks[i + 1] as usize]) - f64::from(max_l) - sum_e.ln());
    }
    let cpu_mean = cpu_nll / (eval_toks.len() - 1) as f64;
    assert!(
        (ppl.mean_nll - cpu_mean).abs() < 5e-3,
        "chunked eval_nll={} vs cpu={cpu_mean}",
        ppl.mean_nll
    );
}

#[test]
fn t8_hotset_prewarm_capped_bytes_gpu_taps_and_tree_verify_commit() {
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec::default());

    // 1. `CappedBytes` computes per-layer slot count directly from byte budget (clamped to >= top_k).
    let mut capped = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            max_context: 64,
            max_batch_tokens: 16,
            expert_residency: ExpertResidencyPolicy::CappedBytes(1), // forces clamp to top_k = 2
            streamed_slots_per_layer: None,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open capped");
    assert_eq!(capped.weights().cold_expert_bytes_read(), 0);
    assert_eq!(capped.routed_tokens_total(), 0);

    let prompt = [3u32, 8, 12, 19, 25];
    let mut s_cap = capped.new_session().unwrap();
    let out_cap = capped
        .forward_tokens(&mut s_cap, &prompt, LogitMode::LastRow, &[], None, false)
        .unwrap();
    assert_eq!(capped.routed_tokens_total(), prompt.len() as u64);
    let profile = capped.export_hotset_profile();

    // 2. Prewarm a fresh streamed model from exported `ExpertHotsetProfile`.
    let mut warm = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            max_context: 64,
            max_batch_tokens: 16,
            expert_residency: ExpertResidencyPolicy::Auto,
            streamed_slots_per_layer: None,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open warm");
    let prewarmed = warm
        .prewarm_expert_hotset(&profile)
        .expect("prewarm hotset");
    assert!(prewarmed > 0, "expected hotset prewarm to load hot experts");

    let mut s_warm = warm.new_session().unwrap();
    let out_warm = warm
        .forward_tokens(&mut s_warm, &prompt, LogitMode::LastRow, &[], None, false)
        .unwrap();
    let cmp_warm = compare_logits(&out_cap.logits, &out_warm.logits);
    assert!(
        cmp_warm.max_abs_diff < 1e-4,
        "CappedBytes vs prewarmed mismatch max_abs={}",
        cmp_warm.max_abs_diff
    );
    assert_eq!(cmp_warm.argmax_a, cmp_warm.argmax_b);

    // 3. GPU-direct DFlash2 `block_readout` taps match host `capture_plan` taps bit-for-bit.
    let tap_layers = [0usize, 2, 3];
    let hidden = warm.config().text_config.hidden_size;
    let tap_bufs: Vec<_> = tap_layers
        .iter()
        .map(|_| warm.device().buffer(prompt.len() * hidden * 4).unwrap())
        .collect();
    let tap_refs: Vec<_> = tap_bufs.iter().collect();

    let mut s_host_tap = warm.new_session().unwrap();
    let host_tap_out = warm
        .forward_tokens(
            &mut s_host_tap,
            &prompt,
            LogitMode::LastRow,
            &[],
            Some(&MistralLarge5BlockReadoutPlan {
                target_layer_ids: tap_layers.to_vec(),
            }),
            false,
        )
        .unwrap();
    let mut s_gpu_tap = warm.new_session().unwrap();
    let _gpu_tap_out = warm
        .forward_tokens_gpu_taps(
            &mut s_gpu_tap,
            &prompt,
            LogitMode::LastRow,
            &[],
            MistralLarge5GpuTapTarget {
                target_layer_ids: &tap_layers,
                dst_buffers: &tap_refs,
            },
            false,
        )
        .unwrap();
    for (idx, buf) in tap_bufs.iter().enumerate() {
        let raw = buf.read_range(0, prompt.len() * hidden * 4).unwrap();
        let gpu_vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let cmp = compare_logits(&host_tap_out.block_readout_taps[idx], &gpu_vals);
        assert!(
            cmp.max_abs_diff < 1e-5,
            "GPU-direct tap {idx} mismatch max_abs={}",
            cmp.max_abs_diff
        );
    }

    // 4. Non-destructive `verify_tree_tokens` + `O(1)` GPU `commit_tree_state` parity.
    let tree_tokens = [4u32, 9, 14, 20];
    let tree_parents = [-1i32, 0, 1, 2];
    let tree_tap_bufs: Vec<_> = tap_layers
        .iter()
        .map(|_| {
            warm.device()
                .buffer(tree_tokens.len() * hidden * 4)
                .unwrap()
        })
        .collect();
    let tree_tap_refs: Vec<_> = tree_tap_bufs.iter().collect();

    // Branching parent DAG rejected fail-closed until tree-masked MQA exists.
    assert!(warm
        .verify_tree_tokens(&mut s_gpu_tap, &[4, 9, 14], &[-1, 0, 0], None)
        .is_err());

    let pre_pos = s_gpu_tap.position();
    let verify_out = warm
        .verify_tree_tokens(
            &mut s_gpu_tap,
            &tree_tokens,
            &tree_parents,
            Some(MistralLarge5GpuTapTarget {
                target_layer_ids: &tap_layers,
                dst_buffers: &tree_tap_refs,
            }),
        )
        .expect("verify_tree_tokens");
    // Non-destructive: `session.position()` stays at `pre_pos` until commit.
    assert_eq!(s_gpu_tap.position(), pre_pos);

    // Commit ONLY first 2 tokens (`accepted_len = 2`), then run follow-up tokens and compare
    // against a clean uninterrupted session that only saw `prompt + tree_tokens[..2]`.
    warm.commit_tree_state(&mut s_gpu_tap, &verify_out, 2)
        .expect("commit_tree_state");
    assert_eq!(s_gpu_tap.position(), pre_pos + 2);

    let _ = warm
        .forward_tokens(
            &mut s_host_tap,
            &tree_tokens[..2],
            LogitMode::None,
            &[],
            None,
            false,
        )
        .unwrap();
    let follow_tree = warm
        .forward_tokens(
            &mut s_gpu_tap,
            &[31, 7],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let follow_clean = warm
        .forward_tokens(
            &mut s_host_tap,
            &[31, 7],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let cmp_tree = compare_logits(&follow_clean.logits, &follow_tree.logits);
    assert!(
        cmp_tree.cosine_similarity > 0.9999,
        "tree verify + commit mismatch cosine={} max_abs={}",
        cmp_tree.cosine_similarity,
        cmp_tree.max_abs_diff
    );
    assert_eq!(cmp_tree.argmax_a, cmp_tree.argmax_b);
}

#[test]
fn mtp_indexer_format_collection_and_transposed_conv1d_rejection() {
    // 1. MTP DSA indexer format is collected when `include_mtp == true` even if distinct from trunk.
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec {
        include_mtp: true,
        affine_trunk: false, // Trunk is BF16; we rewrite MTP indexer `wk` to Q8G64!
        ..FixtureSpec::default()
    });
    // Rewrite shard so `language_model.mtp.layers.0.self_attn.indexer.wk` uses Q8G64 while trunk is BF16.
    let weights_orig = MistralLarge5Weights::open_dir(dir.path()).unwrap();
    let cfg = MistralLarge5Config::from_dir(dir.path()).unwrap();
    let mut rebuilt: BTreeMap<String, TensorEntry> = BTreeMap::new();
    let target_stem = "language_model.mtp.layers.0.self_attn.indexer.wk";
    for (name, meta) in &weights_orig.tensors {
        if name == &format!("{target_stem}.weight") {
            let vals = weights_orig.read_tensor_f32(name).unwrap();
            let (p, s, b) = quantize_affine_g64(&vals, meta.shape[0], meta.shape[1], QuantBits::Q8);
            let words = QuantBits::Q8.packed_words_per_row(meta.shape[1]);
            let groups = meta.shape[1] / QUANT_GROUP_64;
            rebuilt.insert(
                format!("{target_stem}.weight"),
                TensorEntry {
                    dtype: "U32",
                    shape: vec![meta.shape[0], words],
                    bytes: p,
                },
            );
            rebuilt.insert(
                format!("{target_stem}.scales"),
                TensorEntry {
                    dtype: "BF16",
                    shape: vec![meta.shape[0], groups],
                    bytes: s,
                },
            );
            rebuilt.insert(
                format!("{target_stem}.biases"),
                TensorEntry {
                    dtype: "BF16",
                    shape: vec![meta.shape[0], groups],
                    bytes: b,
                },
            );
        } else {
            let raw = weights_orig.read_tensor_bytes(name).unwrap();
            rebuilt.insert(
                name.clone(),
                TensorEntry {
                    dtype: match meta.dtype {
                        mistral_large5::weights::Dtype::F32 => "F32",
                        mistral_large5::weights::Dtype::Bf16 => "BF16",
                        mistral_large5::weights::Dtype::F16 => "F16",
                        mistral_large5::weights::Dtype::U32 => "U32",
                        mistral_large5::weights::Dtype::U8 => "U8",
                        mistral_large5::weights::Dtype::I32 => "I32",
                        mistral_large5::weights::Dtype::I64 => "I64",
                    },
                    shape: meta.shape.clone(),
                    bytes: raw,
                },
            );
        }
    }
    write_safetensors_file(&dir.path().join("model.safetensors"), &rebuilt, false);
    let weights_q8 = MistralLarge5Weights::open_dir(dir.path()).unwrap();
    let (fmts_without_mtp, _) = weights_q8
        .collect_weight_formats(&cfg, false, false)
        .unwrap();
    let (fmts_with_mtp, _) = weights_q8
        .collect_weight_formats(&cfg, true, false)
        .unwrap();
    assert!(!fmts_without_mtp.contains(&WeightFormat::Q8G64));
    assert!(
        fmts_with_mtp.contains(&WeightFormat::Q8G64),
        "expected Q8G64 from mtp.layers.0.self_attn.indexer.wk in {fmts_with_mtp:?}"
    );

    // 2. Transposed `conv1d.weight` shape `[kernel, channels, 1]` must fail closed on both GPU and CPU.
    let conv_name = "language_model.model.layers.0.self_attn.conv1d.weight";
    let channels = cfg.text_config.gdp_conv_channels();
    let kernel = cfg.text_config.linear_conv_kernel_dim;
    rebuilt.get_mut(conv_name).unwrap().shape = vec![kernel, channels, 1];
    write_safetensors_file(&dir.path().join("model.safetensors"), &rebuilt, false);
    assert!(
        MistralLarge5Model::open(dir.path(), MistralLarge5RuntimeOptions::default()).is_err(),
        "GPU open must reject transposed [kernel, channels, 1] conv1d.weight"
    );
    assert!(
        MistralLarge5CpuModel::load(dir.path()).is_err(),
        "CPU load must reject transposed [kernel, channels, 1] conv1d.weight"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn unified_mtp_budget_kv_only_prefix_gpu_pending_and_deferred_gdp_rollback_parity() {
    let (dir, _) = build_synthetic_checkpoint(FixtureSpec {
        include_mtp: true,
        ..FixtureSpec::default()
    });
    let mut model = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            reserve_native_mtp: true,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open model with unified upfront MTP budget");

    assert!(
        model.planned_mtp_slots() > 0,
        "reserve_native_mtp must budget MTP slots in the unified residency plan"
    );
    assert!(
        model.planned_gdp_snap_slots() >= 5,
        "reserve_native_mtp must pre-account upfront GDP verify snapshot slots"
    );
    assert!(model.embed_tokens_gpu_bytes() > 0);
    assert!(model.lm_head_gpu_bytes() > 0);

    // Baseline greedy rollout of 10 tokens.
    let prompt = vec![2u32, 7, 13, 19, 25];
    let mut s_base = model.new_session().unwrap();
    let p_base = model
        .forward_tokens(&mut s_base, &prompt, LogitMode::LastRow, &[], None, false)
        .unwrap();
    let first_tok = p_base
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let mut base_tokens = vec![first_tok];
    let mut cur = first_tok;
    for _ in 0..9 {
        let o = model
            .forward_tokens(&mut s_base, &[cur], LogitMode::LastRow, &[], None, false)
            .unwrap();
        cur = o
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        base_tokens.push(cur);
    }

    // Multi-round Native MTP exercising:
    // 1. KV-only prefix fast path on `flush_mtp_pending` + accepted decode prefixes,
    // 2. GPU-resident `pending_h_gpu` across `verify_mtp -> propose_mtp`,
    // 3. Deferred GDP rollback prepended onto the NEXT `verify_mtp` CB AND read directly
    //    inside `snapshot_session` -> `restore_session`!
    let mut s_mtp = model.new_session().unwrap();
    model.enable_session_mtp(&mut s_mtp).expect("ensure_mtp");
    let p_mtp = model
        .forward_tokens(&mut s_mtp, &prompt, LogitMode::LastRow, &[], None, false)
        .unwrap();
    let anchor0 = p_mtp
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(anchor0, base_tokens[0]);

    // Flush prefill MTP pending via KV-only prefix fast path before round 1.
    model.flush_mtp_pending(&mut s_mtp).expect("flush kv-only");

    // Round 1: propose, then verify with 2 accepted + 1 poisoned draft -> deferred GDP rollback!
    let d1 = model
        .propose_mtp(&mut s_mtp, anchor0, 3)
        .expect("propose 1");
    assert_eq!(d1.draft_tokens.len(), 3);
    let poison1 = (base_tokens[3] + 1) % 64;
    let win1 = vec![anchor0, base_tokens[1], base_tokens[2], poison1];
    let v1 = model.verify_mtp(&mut s_mtp, &win1).expect("verify 1");
    assert_eq!(v1.accepted_drafts, 2);
    assert_eq!(v1.emitted_tokens, base_tokens[1..=3]);

    // Snapshot while BOTH `pending_gdp_rollback` and GPU-resident `pending_h_gpu` are live!
    let snap_mid = model
        .snapshot_session(&s_mtp)
        .expect("snapshot with live deferred rollback + gpu pending hiddens");

    // Round 2 on live session: exercises KV-only prefix on 2 accepted rows from `pending_h_gpu`,
    // then prepends Round 1's deferred GDP rollback onto Round 2's `verify_mtp` CB!
    let anchor1 = *v1.emitted_tokens.last().unwrap();
    let d2 = model
        .propose_mtp(&mut s_mtp, anchor1, 3)
        .expect("propose 2");
    assert_eq!(d2.draft_tokens.len(), 3);
    let poison2 = (base_tokens[5] + 1) % 64;
    let win2 = vec![anchor1, base_tokens[4], poison2, d2.draft_tokens[2]];
    let v2 = model.verify_mtp(&mut s_mtp, &win2).expect("verify 2");
    assert_eq!(v2.accepted_drafts, 1);
    assert_eq!(v2.emitted_tokens, base_tokens[4..=5]);

    // Continue greedy decode to token 9 on live session.
    let mut live_tokens = vec![anchor0];
    live_tokens.extend_from_slice(&v1.emitted_tokens);
    live_tokens.extend_from_slice(&v2.emitted_tokens);
    let mut cur_live = *live_tokens.last().unwrap();
    while live_tokens.len() < base_tokens.len() {
        let o = model
            .forward_tokens(
                &mut s_mtp,
                &[cur_live],
                LogitMode::LastRow,
                &[],
                None,
                false,
            )
            .unwrap();
        cur_live = o
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        live_tokens.push(cur_live);
    }
    assert_eq!(
        live_tokens, base_tokens,
        "multi-round KV-only prefix + GPU pending + deferred GDP rollback must match baseline 100%"
    );

    // Restore `snap_mid` into a fresh session and verify it ALSO reproduces `base_tokens[4..]` 100%!
    let mut s_restored = model.new_session().unwrap();
    model
        .restore_session(&mut s_restored, &snap_mid)
        .expect("restore mid-round snapshot");
    let mut restored_tokens = vec![anchor0];
    restored_tokens.extend_from_slice(&v1.emitted_tokens);
    let mut cur_res = *restored_tokens.last().unwrap();
    while restored_tokens.len() < base_tokens.len() {
        let o = model
            .forward_tokens(
                &mut s_restored,
                &[cur_res],
                LogitMode::LastRow,
                &[],
                None,
                false,
            )
            .unwrap();
        cur_res = o
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        restored_tokens.push(cur_res);
    }
    assert_eq!(
        restored_tokens, base_tokens,
        "snapshot taken during live deferred GDP rollback must restore bit-exact future tokens"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn optimistic_1cb_abort_miss_recovery_and_q2_draft_lm_head_parity() {
    use blocks::moe_cache::{ExpertHotsetProfile, LayerHotset, EXPERT_HOTSET_VERSION};

    let (dir, _) = build_synthetic_checkpoint(FixtureSpec {
        vocab_size: 256,
        n_routed_experts: 32,
        top_k: 4,
        affine_trunk: true,
        include_mtp: true,
        include_vision: false,
        ..FixtureSpec::default()
    });

    // 1. Reference `ForceResident` model (runs FullResident 1-CB + fused w2_combine).
    let mut full_model = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            expert_residency: ExpertResidencyPolicy::ForceResident,
            include_vision_kernels: false,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open ForceResident model");

    let prompt = vec![3u32, 17, 41, 89, 137, 211];
    let mut full_sess = full_model.new_session().unwrap();
    let p_full = full_model
        .forward_tokens(
            &mut full_sess,
            &prompt,
            LogitMode::GreedyLastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let mut full_tokens = vec![p_full.greedy_tokens[0]];
    for _ in 0..11 {
        let cur = *full_tokens.last().unwrap();
        let o = full_model
            .forward_tokens(
                &mut full_sess,
                &[cur],
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .unwrap();
        full_tokens.push(o.greedy_tokens[0]);
    }

    // 2. Bounded `Streamed` model (`12` slots out of `32` experts) with partial hotset
    //    prewarm (`warm_hit_streak >= 1`), guaranteeing repeated mid-decode `abort_layer`
    //    trips and transactional miss recovery across M=1, M=4 Native MTP, and TreeNonDestructive!
    let mut streamed = MistralLarge5Model::open(
        dir.path(),
        MistralLarge5RuntimeOptions {
            expert_residency: ExpertResidencyPolicy::Auto,
            streamed_slots_per_layer: Some(12),
            reserve_native_mtp: true,
            include_vision_kernels: false,
            ..MistralLarge5RuntimeOptions::default()
        },
    )
    .expect("open bounded streamed model");
    assert!(!streamed.all_moe_layers_promoted());

    // Prewarm a subset (6 of 32 experts) so `warm_hit_streak >= 1` immediately activates
    // optimistic 1-CB while leaving 26 experts absent to force real `abort_layer` misses!
    let moe_layers = streamed.config().text_config.moe_layer_count();
    let partial_profile = ExpertHotsetProfile {
        version: EXPERT_HOTSET_VERSION,
        weights_digest: "synthetic-abort-test".to_string(),
        num_layers: moe_layers,
        num_experts: 32,
        layers: (0..moe_layers)
            .map(|layer| LayerHotset {
                layer,
                hot_experts: vec![0, 1, 2, 3, 4, 5],
                sorted_mass: Vec::new(),
            })
            .collect(),
    };
    let prewarmed = streamed
        .prewarm_expert_hotset(&partial_profile)
        .expect("partial hotset prewarm");
    assert!(prewarmed > 0);
    assert!(streamed.warm_hit_streak() >= 1);

    // 2a. Streamed M=1 decode parity (with mid-decode `abort_layer` miss recovery).
    let mut s_dec = streamed.new_session().unwrap();
    let p_dec = streamed
        .forward_tokens(
            &mut s_dec,
            &prompt,
            LogitMode::GreedyLastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let mut dec_tokens = vec![p_dec.greedy_tokens[0]];
    for _ in 0..11 {
        let cur = *dec_tokens.last().unwrap();
        let o = streamed
            .forward_tokens(
                &mut s_dec,
                &[cur],
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .unwrap();
        dec_tokens.push(o.greedy_tokens[0]);
    }
    assert_eq!(
        dec_tokens, full_tokens,
        "streamed optimistic 1-CB decode with abort_layer miss recovery must match ForceResident bit-for-bit"
    );

    // 2b. Streamed 1-CB 3-step Native MTP (`Q2DraftLmHead` + `encode_embed_gather_copy_hidden_r1`
    //     + M=4 verify with abort_layer miss recovery + deferred GDP rollback).
    let mut s_mtp = streamed.new_session().unwrap();
    streamed.enable_session_mtp(&mut s_mtp).expect("ensure_mtp");
    assert!(
        streamed.q2_draft_lm_head_bytes() > 0,
        "ensure_mtp must lazily build Q2DraftLmHead on Q8G64 lm_head"
    );
    let p_mtp = streamed
        .forward_tokens(
            &mut s_mtp,
            &prompt,
            LogitMode::GreedyLastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    let mut mtp_tokens = vec![p_mtp.greedy_tokens[0]];
    while mtp_tokens.len() < full_tokens.len() {
        let anchor = *mtp_tokens.last().unwrap();
        let rem = full_tokens.len() - mtp_tokens.len();
        let draft_count = rem.min(3);
        let d = streamed
            .propose_mtp(&mut s_mtp, anchor, draft_count)
            .expect("1-CB propose_mtp");
        assert_eq!(d.draft_tokens.len(), draft_count);
        let mut win = Vec::with_capacity(1 + draft_count);
        win.push(anchor);
        win.extend_from_slice(&d.draft_tokens);
        let ver = streamed
            .verify_mtp(&mut s_mtp, &win)
            .expect("streamed optimistic 1-CB verify_mtp");
        for &tok in &ver.emitted_tokens {
            if mtp_tokens.len() < full_tokens.len() {
                mtp_tokens.push(tok);
            }
        }
    }
    assert_eq!(
        mtp_tokens, full_tokens,
        "streamed 1-CB Native MTP + Q2DraftLmHead + abort_layer recovery must match ForceResident bit-for-bit"
    );

    // 2c. Streamed `TreeNonDestructive` verify (`DFlash2` verify path) with abort_layer recovery!
    let mut s_tree = streamed.new_session().unwrap();
    let p_tree = streamed
        .forward_tokens(
            &mut s_tree,
            &prompt,
            LogitMode::GreedyLastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    assert_eq!(p_tree.greedy_tokens[0], full_tokens[0]);
    let tree_chain = vec![
        full_tokens[0],
        full_tokens[1],
        (full_tokens[2] + 7) % 256, // poisoned draft to verify partial tree commit
        full_tokens[3],
    ];
    let parents = vec![-1, 0, 1, 2];
    let tree_out = streamed
        .verify_tree_tokens(&mut s_tree, &tree_chain, &parents, None)
        .expect("streamed optimistic 1-CB verify_tree_tokens");
    assert_eq!(tree_out.greedy_tokens[0], full_tokens[1]);
    assert_eq!(tree_out.greedy_tokens[1], full_tokens[2]);
    streamed
        .commit_tree_state(&mut s_tree, &tree_out, 2)
        .expect("commit_tree_state");
    let next_tree = streamed
        .forward_tokens(
            &mut s_tree,
            &[full_tokens[2]],
            LogitMode::GreedyLastRow,
            &[],
            None,
            false,
        )
        .unwrap();
    assert_eq!(
        next_tree.greedy_tokens[0], full_tokens[3],
        "streamed TreeNonDestructive 1-CB commit must match ForceResident bit-for-bit"
    );
}
