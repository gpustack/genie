//! End-to-end numerical parity, greedy-token parity, and speculative `rewind_keep`
//! verification of Metal GPU [`Inkling2Model`] against CPU [`Inkling2Reference`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use inkling2::{
    Inkling2Config, Inkling2Model, Inkling2Reference, Inkling2Weights, ModelError, QuantBits,
};
use metal::nn::loop_ops::required_loop_ops_kernels;
use metal::nn::{Device, GpuError};
use serde_json::json;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform_f32(&mut self, scale: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (unit * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform_f32(scale)).collect()
    }
}

fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes_from_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
        .collect()
}

fn pack_affine_bytes(codes: &[u8], bits: QuantBits) -> Vec<u8> {
    match bits {
        QuantBits::Q4 => codes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[c0, c1]| (c0 & 0x0f) | ((c1 & 0x0f) << 4))
            .collect(),
        QuantBits::Q5 => {
            let mut out = Vec::with_capacity(codes.len() * 5 / 8);
            for &[c0, c1, c2, c3, c4, c5, c6, c7] in codes.as_chunks::<8>().0 {
                out.push(c0 | ((c1 & 0x07) << 5));
                out.push((c1 >> 3) | (c2 << 2) | ((c3 & 0x01) << 7));
                out.push((c3 >> 1) | ((c4 & 0x0f) << 4));
                out.push((c4 >> 4) | (c5 << 1) | ((c6 & 0x03) << 6));
                out.push((c6 >> 2) | (c7 << 3));
            }
            out
        }
        QuantBits::Q6 => {
            let mut out = Vec::with_capacity(codes.len() * 3 / 4);
            for &[c0, c1, c2, c3] in codes.as_chunks::<4>().0 {
                out.push(c0 | ((c1 & 0x03) << 6));
                out.push((c1 >> 2) | ((c2 & 0x0f) << 4));
                out.push((c2 >> 4) | (c3 << 2));
            }
            out
        }
        QuantBits::Q8 => codes.to_vec(),
    }
}

struct CheckpointBuilder {
    entries: BTreeMap<String, serde_json::Value>,
    payload: Vec<u8>,
}

impl CheckpointBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            payload: Vec::new(),
        }
    }

    fn add_bytes(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let start = self.payload.len();
        self.payload.extend_from_slice(bytes);
        let end = self.payload.len();
        self.entries.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    fn add_f32(&mut self, name: &str, shape: &[usize], rng: &mut SplitMix64, scale: f32) {
        let elems = shape.iter().product();
        self.add_bytes(name, "F32", shape, &f32_bytes(&rng.vec_f32(elems, scale)));
    }

    fn add_norm(&mut self, name: &str, len: usize, rng: &mut SplitMix64) {
        let vals: Vec<f32> = (0..len).map(|_| 1.0 + rng.uniform_f32(0.25)).collect();
        self.add_bytes(name, "BF16", &[len], &bf16_bytes_from_f32(&vals));
    }

    fn add_bf16(&mut self, name: &str, shape: &[usize], rng: &mut SplitMix64, scale: f32) {
        let elems = shape.iter().product();
        self.add_bytes(
            name,
            "BF16",
            shape,
            &bf16_bytes_from_f32(&rng.vec_f32(elems, scale)),
        );
    }

    fn add_affine_2d(
        &mut self,
        base: &str,
        out_f: usize,
        in_f: usize,
        bits: QuantBits,
        rng: &mut SplitMix64,
        w_scale: f32,
    ) {
        assert_eq!(in_f % 64, 0);
        let groups = in_f / 64;
        let qmax = (1u64 << bits.bits()) - 1;
        let mut codes = Vec::with_capacity(out_f * in_f);
        let mut scales = Vec::with_capacity(out_f * groups * 2);
        let mut biases = Vec::with_capacity(out_f * groups * 2);
        for _r in 0..out_f {
            for _g in 0..groups {
                let s = f32_to_bf16_rne(
                    (0.5 + (rng.uniform_f32(0.4)).abs()) * w_scale / (qmax as f32 * 0.5),
                );
                let b = f32_to_bf16_rne(rng.uniform_f32(0.3) * w_scale);
                scales.extend_from_slice(&s.to_le_bytes());
                biases.extend_from_slice(&b.to_le_bytes());
                for _k in 0..64 {
                    codes.push(((rng.next_u64() >> 16) & qmax) as u8);
                }
            }
        }
        let packed = pack_affine_bytes(&codes, bits);
        let words = bits.packed_words(in_f);
        self.add_bytes(&format!("{base}.weight"), "U32", &[out_f, words], &packed);
        self.add_bytes(&format!("{base}.scales"), "BF16", &[out_f, groups], &scales);
        self.add_bytes(&format!("{base}.biases"), "BF16", &[out_f, groups], &biases);
    }

    #[allow(clippy::too_many_arguments)]
    fn add_affine_3d(
        &mut self,
        base: &str,
        num_exp: usize,
        out_f: usize,
        in_f: usize,
        bits: QuantBits,
        rng: &mut SplitMix64,
        w_scale: f32,
    ) {
        assert_eq!(in_f % 64, 0);
        let groups = in_f / 64;
        let total_rows = num_exp * out_f;
        let qmax = (1u64 << bits.bits()) - 1;
        let mut codes = Vec::with_capacity(total_rows * in_f);
        let mut scales = Vec::with_capacity(total_rows * groups * 2);
        let mut biases = Vec::with_capacity(total_rows * groups * 2);
        for _r in 0..total_rows {
            for _g in 0..groups {
                let s = f32_to_bf16_rne(
                    (0.5 + (rng.uniform_f32(0.4)).abs()) * w_scale / (qmax as f32 * 0.5),
                );
                let b = f32_to_bf16_rne(rng.uniform_f32(0.3) * w_scale);
                scales.extend_from_slice(&s.to_le_bytes());
                biases.extend_from_slice(&b.to_le_bytes());
                for _k in 0..64 {
                    codes.push(((rng.next_u64() >> 16) & qmax) as u8);
                }
            }
        }
        let packed = pack_affine_bytes(&codes, bits);
        let words = bits.packed_words(in_f);
        self.add_bytes(
            &format!("{base}.weight"),
            "U32",
            &[num_exp, out_f, words],
            &packed,
        );
        self.add_bytes(
            &format!("{base}.scales"),
            "BF16",
            &[num_exp, out_f, groups],
            &scales,
        );
        self.add_bytes(
            &format!("{base}.biases"),
            "BF16",
            &[num_exp, out_f, groups],
            &biases,
        );
    }

    fn write_safetensors(&self, path: &Path) {
        let hdr = serde_json::to_vec(&self.entries).unwrap();
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(&hdr);
        buf.extend_from_slice(&self.payload);
        std::fs::write(path, buf).unwrap();
    }
}

/// Write a synthetic 6-physical -> 10-virtual-layer looped `Inkling2Loop` checkpoint
/// (`[2..4) x 3` passes, local SWA-4 layers `[0, 2, 3, 4]` + global log-scaled
/// dynamic-ShortConv layers `[1, 5]`, `n_layers_per_attn_res_block = 2`,
/// 6 experts top-2 `SITU(4.0, 25.0)` MoE, `30.0` logit softcap).
fn write_synthetic_looped_checkpoint(
    tag: &str,
    bits_opt: Option<QuantBits>,
    use_f32_unaligned: bool,
    seed: u64,
) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "genie-inkling2-gpu-test-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (d, inter, h_q, h_kv, hd, d_rel, gate_rank) = if use_f32_unaligned {
        (20usize, 14usize, 4usize, 2usize, 5usize, 3usize, 7usize)
    } else {
        (64usize, 64usize, 4usize, 2usize, 16usize, 8usize, 16usize)
    };
    let num_layers = 6usize;
    let vocab_pad = 32usize;
    let vocab_eff = 26usize;
    let num_experts = 6usize;
    let top_k = 2usize;

    let mut cfg_doc = json!({
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 25,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 512,
            "hidden_size": d,
            "num_hidden_layers": num_layers,
            "vocab_size": vocab_pad,
            "unpadded_vocab_size": vocab_eff,
            "num_attention_heads": h_q,
            "num_key_value_heads": h_kv,
            "head_dim": hd,
            "d_rel": d_rel,
            "rel_extent": 8,
            "log_scaling_n_floor": 2,
            "log_scaling_alpha": 0.12,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 2, 3, 4],
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": 4,
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": true,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": top_k,
            "intermediate_size": inter,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "loop_config": {
                "core_start": 2,
                "core_end": 4,
                "num_passes": 3,
                "gate_rank": gate_rank,
                "is_varloop": false
            }
        }
    });
    if let Some(b) = bits_opt {
        cfg_doc["quantization"] = json!({"mode": "affine", "bits": b.bits(), "group_size": 64});
    }
    let cfg_str = cfg_doc.to_string();
    std::fs::write(dir.join("config.json"), &cfg_str).unwrap();
    let cfg = Inkling2Config::from_json(&cfg_str).unwrap();

    let mut rng = SplitMix64::new(seed);
    let mut cb = CheckpointBuilder::new();
    let w_scale = 1.0 / (d as f32).sqrt();
    let q_dim = h_q * hd;
    let kv_dim = h_kv * hd;
    let r_dim = h_q * d_rel;

    let add_lin2d = |cb: &mut CheckpointBuilder,
                     base: &str,
                     out_f: usize,
                     in_f: usize,
                     rng: &mut SplitMix64,
                     sc: f32| {
        if let Some(bits) = bits_opt {
            if in_f.is_multiple_of(64) {
                cb.add_affine_2d(base, out_f, in_f, bits, rng, sc);
                return;
            }
        }
        if use_f32_unaligned {
            cb.add_f32(&format!("{base}.weight"), &[out_f, in_f], rng, sc);
        } else {
            cb.add_bf16(&format!("{base}.weight"), &[out_f, in_f], rng, sc);
        }
    };

    add_lin2d(
        &mut cb,
        "model.language_model.embed_tokens",
        vocab_pad,
        d,
        &mut rng,
        0.4,
    );
    cb.add_norm("model.language_model.embed_norm.weight", d, &mut rng);
    cb.add_norm("model.language_model.norm.weight", d, &mut rng);
    add_lin2d(&mut cb, "lm_head", vocab_pad, d, &mut rng, w_scale);
    cb.add_f32(
        "model.language_model.final_input.query",
        &[d],
        &mut rng,
        0.4,
    );
    cb.add_f32(
        "model.language_model.message_input.query",
        &[2, 4, d],
        &mut rng,
        0.4,
    );

    for l in 0..num_layers {
        let local = cfg.is_local_layer(l);
        let p = format!("model.language_model.layers.{l}");
        if local {
            cb.add_norm(&format!("{p}.input_layernorm.weight"), d, &mut rng);
            if l > 0 {
                cb.add_f32(&format!("{p}.attention_input.query"), &[d], &mut rng, 0.4);
            }
            cb.add_bf16(
                &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                &[kv_dim, 4, 1],
                &mut rng,
                0.45,
            );
            cb.add_bf16(
                &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                &[kv_dim, 4, 1],
                &mut rng,
                0.45,
            );
        } else {
            cb.add_norm(&format!("{p}.q_input_layernorm.weight"), d, &mut rng);
            cb.add_norm(&format!("{p}.k_input_layernorm.weight"), d, &mut rng);
            cb.add_norm(&format!("{p}.v_input_layernorm.weight"), d, &mut rng);
            cb.add_f32(
                &format!("{p}.attention_input.query"),
                &[3, d],
                &mut rng,
                0.4,
            );
            cb.add_bf16(
                &format!("{p}.self_attn.k_sconv.static_weight"),
                &[4, kv_dim],
                &mut rng,
                0.45,
            );
            add_lin2d(
                &mut cb,
                &format!("{p}.self_attn.k_sconv.weight_proj"),
                h_kv * 4,
                d,
                &mut rng,
                w_scale,
            );
            cb.add_bf16(
                &format!("{p}.self_attn.v_sconv.static_weight"),
                &[4, kv_dim],
                &mut rng,
                0.45,
            );
            add_lin2d(
                &mut cb,
                &format!("{p}.self_attn.v_sconv.weight_proj"),
                h_kv * 4,
                d,
                &mut rng,
                w_scale,
            );
        }

        cb.add_f32(&format!("{p}.mlp_input.query"), &[d], &mut rng, 0.4);
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.q_proj"),
            q_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.k_proj"),
            kv_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.v_proj"),
            kv_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.r_proj"),
            r_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.sink_proj"),
            h_q,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.gate_proj"),
            q_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.o_proj"),
            d,
            q_dim,
            &mut rng,
            w_scale,
        );

        cb.add_norm(&format!("{p}.self_attn.q_l2_clip.scale"), q_dim, &mut rng);
        cb.add_norm(&format!("{p}.self_attn.rel_l2_clip.scale"), r_dim, &mut rng);
        cb.add_bf16(
            &format!("{p}.self_attn.rel_logits_proj.proj"),
            &[d_rel, 8],
            &mut rng,
            0.3,
        );
        cb.add_bf16(
            &format!("{p}.post_attention_convolution.conv1d.weight"),
            &[d, 4, 1],
            &mut rng,
            0.45,
        );
        cb.add_bf16(
            &format!("{p}.post_mlp_convolution.conv1d.weight"),
            &[d, 4, 1],
            &mut rng,
            0.45,
        );
        cb.add_norm(&format!("{p}.post_attention_layernorm.weight"), d, &mut rng);
        // MLX keeps router gate unquantized F32/BF16:
        cb.add_f32(
            &format!("{p}.mlp.gate.weight"),
            &[num_experts, d],
            &mut rng,
            w_scale,
        );
        cb.add_f32(
            &format!("{p}.mlp.gate.e_score_correction_bias"),
            &[num_experts],
            &mut rng,
            0.12,
        );

        if let Some(bits) = bits_opt {
            cb.add_affine_3d(
                &format!("{p}.mlp.experts.gate_up_proj"),
                num_experts,
                2 * inter,
                d,
                bits,
                &mut rng,
                w_scale,
            );
            cb.add_affine_3d(
                &format!("{p}.mlp.experts.down_proj"),
                num_experts,
                d,
                inter,
                bits,
                &mut rng,
                1.0 / (inter as f32).sqrt(),
            );
        } else if use_f32_unaligned {
            cb.add_f32(
                &format!("{p}.mlp.experts.gate_up_proj.weight"),
                &[num_experts, 2 * inter, d],
                &mut rng,
                w_scale,
            );
            cb.add_f32(
                &format!("{p}.mlp.experts.down_proj.weight"),
                &[num_experts, d, inter],
                &mut rng,
                1.0 / (inter as f32).sqrt(),
            );
        } else {
            cb.add_bf16(
                &format!("{p}.mlp.experts.gate_up_proj.weight"),
                &[num_experts, 2 * inter, d],
                &mut rng,
                w_scale,
            );
            cb.add_bf16(
                &format!("{p}.mlp.experts.down_proj.weight"),
                &[num_experts, d, inter],
                &mut rng,
                1.0 / (inter as f32).sqrt(),
            );
        }

        if (2..4).contains(&l) {
            for role in [
                "q_message_gate",
                "k_message_gate",
                "v_message_gate",
                "mlp_message_gate",
            ] {
                add_lin2d(
                    &mut cb,
                    &format!("{p}.{role}.down_proj"),
                    gate_rank,
                    2 * d,
                    &mut rng,
                    w_scale,
                );
                if use_f32_unaligned {
                    cb.add_f32(
                        &format!("{p}.{role}.forget_gate_proj.weight"),
                        &[d, gate_rank],
                        &mut rng,
                        0.3,
                    );
                    cb.add_f32(
                        &format!("{p}.{role}.message_gate_proj.weight"),
                        &[d, gate_rank],
                        &mut rng,
                        0.3,
                    );
                } else {
                    cb.add_bf16(
                        &format!("{p}.{role}.forget_gate_proj.weight"),
                        &[d, gate_rank],
                        &mut rng,
                        0.3,
                    );
                    cb.add_bf16(
                        &format!("{p}.{role}.message_gate_proj.weight"),
                        &[d, gate_rank],
                        &mut rng,
                        0.3,
                    );
                }
            }
        }
    }

    cb.write_safetensors(&dir.join("model.safetensors"));
    dir
}

fn open_gpu_or_skip() -> Option<Device> {
    let kernels = required_loop_ops_kernels();
    match Device::open(&kernels) {
        Ok(device) => Some(device),
        Err(GpuError::NoDevice) => {
            eprintln!("skipping Inkling2 GPU test: no default Metal device on this machine");
            None
        }
        Err(err) => panic!("failed to open Metal device for Inkling2 GPU test: {err}"),
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx as u32)
        .unwrap()
}

#[test]
fn gpu_matches_cpu_reference_across_q4_q5_q6_q8_bf16_f32_prefill_decode_and_rewind_keep() {
    if open_gpu_or_skip().is_none() {
        return;
    }

    // Exercise ALL supported checkpoint precisions:
    // - Q4G64, Q5G64, Q6G64, Q8G64 affine group-64
    // - Dense BF16 (`D = 64`, exercises both `_row` and `_mma` BF16 + MoE paths)
    // - Unaligned F32 (`D = 20, inter = 14, hd = 5, d_rel = 3, gate_rank = 7`)
    let cases = [
        ("q4", Some(QuantBits::Q4), false, 3.5e-2f32, 2.5e-3f32),
        ("q5", Some(QuantBits::Q5), false, 3.5e-2f32, 2.5e-3f32),
        ("q6", Some(QuantBits::Q6), false, 3.5e-2f32, 2.5e-3f32),
        ("q8", Some(QuantBits::Q8), false, 3.5e-2f32, 2.5e-3f32),
        // BF16 prefill (T > 16) uses native BF16 x BF16 TensorOps (7-bit mantissa activations),
        // and GPU KV caches store BF16 history (2 B/elem, 7-bit mantissa) with FP32 accumulation.
        ("bf16", None, false, 3.5e-2f32, 8.0e-3f32),
        ("f32_tail", None, true, 5.0e-4f32, 8.0e-3f32),
    ];

    for (idx, (tag, bits_opt, unaligned_f32, prefill_tol, decode_tol)) in
        cases.into_iter().enumerate()
    {
        let dir = write_synthetic_looped_checkpoint(
            tag,
            bits_opt,
            unaligned_f32,
            0x2026_1125 + idx as u64,
        );
        let cfg = Inkling2Config::from_path(&dir.join("config.json")).unwrap();
        let weights = Inkling2Weights::open(&dir).unwrap();
        let cpu_ref = Inkling2Reference::from_weights(cfg, &weights).unwrap();
        let mut gpu_model = Inkling2Model::open(&dir).unwrap();
        assert_eq!(gpu_model.schedule().total_virtual_layers().unwrap(), 10);

        let v_eff = gpu_model.config().text.effective_vocab_size();

        // 1. Virtual-Layer-First Prefill (`T = 21 > 16` -> triggers 3-Bucket Grouped MoE GEMM
        //    AND wraps SWA-4 ring >5x AND wraps ShortConv ring!).
        let prompt: Vec<u32> = (0..21).map(|i| ((i * 7 + 3) % v_eff) as u32).collect();
        let mut sess_cpu = cpu_ref.new_session().unwrap();
        let mut sess_gpu = gpu_model.new_session().unwrap();

        let logits_cpu = cpu_ref.prefill(&mut sess_cpu, &prompt).unwrap();
        let logits_gpu = gpu_model.prefill(&mut sess_gpu, &prompt).unwrap();
        assert_eq!(logits_gpu.len(), prompt.len() * v_eff);
        assert!(logits_gpu.iter().all(|v| v.is_finite() && v.abs() <= 30.0));

        // Reference: `Inkling2Reference` FP64-accumulated CPU oracle; FP16 HMMA prefill tolerance `3.5e-2`
        // (`5e-4` for pure FP32 unaligned tail).
        let diff_pre = max_abs_diff(&logits_gpu, &logits_cpu);
        assert!(
            diff_pre <= prefill_tol,
            "[{tag}] prefill T=21 max_abs={diff_pre} > {prefill_tol}"
        );

        // Greedy next-token parity on the final prefill position + 4 autoregressive decode steps (`M = 1` Indirect GEMV):
        let last_off = (prompt.len() - 1) * v_eff;
        assert_eq!(
            argmax(&logits_gpu[last_off..]),
            argmax(&logits_cpu[last_off..]),
            "[{tag}] prefill final greedy token mismatch"
        );

        let mut next_tok = argmax(&logits_cpu[last_off..]);
        for step in 0..4 {
            let dec_cpu = cpu_ref.decode_step(&mut sess_cpu, next_tok).unwrap();
            let dec_gpu = gpu_model.decode_step(&mut sess_gpu, next_tok).unwrap();
            let diff_dec = max_abs_diff(&dec_gpu, &dec_cpu);
            assert!(
                diff_dec <= decode_tol,
                "[{tag}] decode step {step} max_abs={diff_dec} > {decode_tol}"
            );
            assert_eq!(
                argmax(&dec_gpu),
                argmax(&dec_cpu),
                "[{tag}] greedy decode token diverged at step {step}"
            );
            next_tok = argmax(&dec_cpu);
        }

        // For dense BF16, also verify pure decode-only parity from a fresh session (BF16 KV
        // history + FP32 accumulation in `bf16_matmul_row_f32`, unaffected by BF16-activation
        // prefill) AND `M = 4` verify (exercising `bf16_matmul_bfloat_mma` on Apple10).
        if tag == "bf16" {
            let mut fresh_cpu = cpu_ref.new_session().unwrap();
            let mut fresh_gpu = gpu_model.new_session().unwrap();
            for &tok in &[3u32, 11, 7, 19] {
                let d_cpu = cpu_ref.decode_step(&mut fresh_cpu, tok).unwrap();
                let d_gpu = gpu_model.decode_step(&mut fresh_gpu, tok).unwrap();
                let diff = max_abs_diff(&d_gpu, &d_cpu);
                assert!(
                    diff <= 3.5e-3,
                    "[bf16] pure decode tok={tok} max_abs={diff} > 3.5e-3"
                );
                assert_eq!(argmax(&d_gpu), argmax(&d_cpu));
            }
            let draft = [2u32, 9, 14, 5];
            let (_, ver_gpu) = gpu_model
                .verify_draft_tokens(&mut fresh_gpu, &draft)
                .unwrap();
            let ver_cpu = cpu_ref.prefill(&mut fresh_cpu, &draft).unwrap();
            let diff_ver = max_abs_diff(&ver_gpu, &ver_cpu);
            assert!(
                diff_ver <= 2.5e-2,
                "[bf16] verify M=4 (bf16_matmul_bfloat_mma) max_abs={diff_ver} > 2.5e-2"
            );
        }

        // 2. Speculative `verify_draft_tokens` (`W = 4` -> Indirect Grouped MoE GEMV) +
        //    zero-replay `rewind_keep` across `accept_k = 0..=4` on Q5G64 and F32!
        if matches!(tag, "q5" | "f32_tail") {
            let prefix = [2u32, 9, 4, 15, 7, 1]; // 6 > sliding_window_size 4
            let draft = [11u32, 5, 19, 8];

            for accept_k in 0..=draft.len() {
                let mut spec_gpu = gpu_model.new_session().unwrap();
                let mut oracle_cpu = cpu_ref.new_session().unwrap();
                let _ = gpu_model.prefill(&mut spec_gpu, &prefix).unwrap();
                let _ = cpu_ref.prefill(&mut oracle_cpu, &prefix).unwrap();

                let (snap_gpu, ver_gpu) = gpu_model
                    .verify_draft_tokens(&mut spec_gpu, &draft)
                    .unwrap();
                spec_gpu.rewind_keep(&snap_gpu, accept_k).unwrap();
                assert_eq!(spec_gpu.seq_len(), prefix.len() + accept_k);

                for &accepted in &draft[..accept_k] {
                    let _ = cpu_ref.decode_step(&mut oracle_cpu, accepted).unwrap();
                }
                assert_eq!(ver_gpu.len(), draft.len() * v_eff);

                for &cont_tok in &[14u32, 3, 22] {
                    let got = gpu_model.decode_step(&mut spec_gpu, cont_tok).unwrap();
                    let want = cpu_ref.decode_step(&mut oracle_cpu, cont_tok).unwrap();
                    let diff = max_abs_diff(&got, &want);
                    assert!(
                        diff <= decode_tol,
                        "[{tag}] accept_k={accept_k} cont_tok={cont_tok} max_abs={diff} > {decode_tol}"
                    );
                }
            }

            // 3. Negative controls: un-rewound draft state MUST diverge, and invalid inputs MUST error!
            let mut clean_gpu = gpu_model.new_session().unwrap();
            let mut stale_gpu = gpu_model.new_session().unwrap();
            let _ = gpu_model
                .prefill(&mut clean_gpu, &[1, 6, 10, 3, 8, 2])
                .unwrap();
            let _ = gpu_model
                .prefill(&mut stale_gpu, &[1, 6, 10, 3, 8, 2])
                .unwrap();
            let _ = gpu_model
                .verify_draft_tokens(&mut stale_gpu, &[17, 18, 19])
                .unwrap();

            let clean_out = gpu_model.decode_step(&mut clean_gpu, 5).unwrap();
            let stale_out = gpu_model.decode_step(&mut stale_gpu, 5).unwrap();
            assert!(
                max_abs_diff(&clean_out, &stale_out) > 1e-3,
                "[{tag}] negative control failed: un-rewound GPU session did not diverge"
            );

            assert!(matches!(
                gpu_model.prefill(&mut clean_gpu, &[]),
                Err(ModelError::EmptyInput)
            ));
            assert!(matches!(
                gpu_model.decode_step(&mut clean_gpu, 99),
                Err(ModelError::TokenOutOfVocabulary { token: 99, .. })
            ));
            let (snap, _) = gpu_model
                .verify_draft_tokens(&mut clean_gpu, &[2, 4])
                .unwrap();
            assert!(matches!(
                clean_gpu.rewind_keep(&snap, 3),
                Err(ModelError::InvalidRollback(_))
            ));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn state_only_prefill_full_snapshot_and_hidden_capture_match_oracle() {
    let dir =
        write_synthetic_looped_checkpoint("snap_cap", Some(QuantBits::Q4), false, 0xCAFE_1234);
    let (mut model, identity) =
        Inkling2Model::open_with_kernels(&dir, &[], true).expect("opens synthetic Q4 model");
    assert!(
        identity
            .as_deref()
            .is_some_and(|s| s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit())),
        "expected valid 64-hex weight_identity digest, got {identity:?}"
    );
    assert!(model.resident_weight_bytes() > 0);

    let total_visits = model.schedule().total_virtual_layers().unwrap();
    assert_eq!(total_visits, 10);

    // Negative gate: out-of-range and duplicate capture IDs must be rejected.
    assert!(model.configure_capture(&[total_visits + 1], 16).is_err());
    assert!(model.configure_capture(&[2, 2], 16).is_err());

    // Arm capture across prelude (1), looped core (5), coda (9), and post-final-norm (10 == total_visits).
    model
        .configure_capture(&[1, 5, 9, total_visits], 8)
        .expect("valid capture visits including post-final-norm");

    let prompt = [3u32, 14, 7, 21, 5, 19, 11, 2, 18, 6]; // 10 > capture initial 8 (tests auto-grow) and > SWA-4
    let mut full_sess = model.new_session().unwrap();
    let full_logits = model.prefill(&mut full_sess, &prompt).unwrap();
    let v_eff = model.config().text.effective_vocab_size();
    let want_last = &full_logits[(prompt.len() - 1) * v_eff..];

    let cap = model.capture_plan().expect("capture armed");
    assert!(cap.max_rows() >= prompt.len());
    for slot in cap.slots() {
        let vals = slot
            .f32_rows(0, prompt.len(), cap.width())
            .unwrap()
            .read_f32()
            .unwrap();
        assert_eq!(vals.len(), prompt.len() * cap.width());
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v.abs() > 1e-5));
    }

    // State-only chunked prefill + full_snapshot / restore_full into a fresh session:
    let mut chunk_sess = model.new_session().unwrap();
    model
        .prefill_state_only(&mut chunk_sess, &prompt[..6])
        .unwrap();
    let snap = chunk_sess.full_snapshot().unwrap();
    assert_eq!(snap.seq_len(), 6);
    assert!(snap.byte_footprint() > 0);

    let mut restored_sess = model.new_session().unwrap();
    restored_sess.restore_full(&model, &snap).unwrap();
    assert_eq!(restored_sess.seq_len(), 6);

    model
        .prefill_state_only(&mut restored_sess, &prompt[6..9])
        .unwrap();
    let got_last = model.decode_step(&mut restored_sess, prompt[9]).unwrap();
    let diff = max_abs_diff(&got_last, want_last);
    assert!(
        diff <= 2e-2,
        "restored state-only prefill + decode drifted from monolithic prefill: max_abs={diff}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// End-to-end `HD = 128` (`GQA = 3:1`, `d_rel = 16`, `W = 64`) checkpoint test exercising:
/// - Multi-chunk prefill (`64` + `64`, `start_pos = 64`, plus SWA wraparound `start_pos = 128 > W = 64`)
///   through FlashAttention-2 (`tensor_hd128` on Apple10 / `mma_hd128` elsewhere) reading BF16 KV history,
/// - `M = 1` decode (`attn_relpos_bf16_kv_gqa_split` + `reduce`),
/// - `M = 8` speculative verify (`attn_relpos_bf16_kv_gqa_split` + `reduce`) + partial `rewind_keep`,
/// - `full_snapshot` / `restore_full` with exact 2 B/elem BF16 KV byte accounting.
fn write_synthetic_hd128_looped_checkpoint(tag: &str) -> (std::path::PathBuf, Inkling2Config) {
    let dir = std::env::temp_dir().join(format!("genie-inkling2-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let d = 128usize;
    let inter = 64usize;
    let h_q = 3usize;
    let h_kv = 1usize;
    let hd = 128usize;
    let d_rel = 16usize;
    let rel_extent = 128usize;
    let gate_rank = 16usize;
    let win = 64usize;
    let num_layers = 4usize;
    let vocab_pad = 32usize;
    let vocab_eff = 26usize;
    let num_experts = 4usize;
    let top_k = 2usize;

    let cfg_doc = json!({
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 25,
        "quantization": {"mode": "affine", "bits": 4, "group_size": 64},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 512,
            "hidden_size": d,
            "num_hidden_layers": num_layers,
            "vocab_size": vocab_pad,
            "unpadded_vocab_size": vocab_eff,
            "num_attention_heads": h_q,
            "num_key_value_heads": h_kv,
            "head_dim": hd,
            "d_rel": d_rel,
            "rel_extent": rel_extent,
            "log_scaling_n_floor": 32,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 1, 2],
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": win,
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": true,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": top_k,
            "intermediate_size": inter,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "loop_config": {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 2,
                "gate_rank": gate_rank,
                "is_varloop": false
            }
        }
    });
    let cfg_str = cfg_doc.to_string();
    std::fs::write(dir.join("config.json"), &cfg_str).unwrap();
    let cfg = Inkling2Config::from_json(&cfg_str).unwrap();

    let mut rng = SplitMix64::new(0x2026_BF16);
    let mut cb = CheckpointBuilder::new();
    let w_scale = 1.0 / (d as f32).sqrt();
    let q_dim = h_q * hd;
    let kv_dim = h_kv * hd;
    let r_dim = h_q * d_rel;

    let add_lin2d = |cb: &mut CheckpointBuilder,
                     base: &str,
                     out_f: usize,
                     in_f: usize,
                     rng: &mut SplitMix64,
                     sc: f32| {
        if in_f.is_multiple_of(64) {
            cb.add_affine_2d(base, out_f, in_f, QuantBits::Q4, rng, sc);
        } else {
            cb.add_bf16(&format!("{base}.weight"), &[out_f, in_f], rng, sc);
        }
    };

    add_lin2d(
        &mut cb,
        "model.language_model.embed_tokens",
        vocab_pad,
        d,
        &mut rng,
        0.35,
    );
    cb.add_norm("model.language_model.embed_norm.weight", d, &mut rng);
    cb.add_norm("model.language_model.norm.weight", d, &mut rng);
    add_lin2d(&mut cb, "lm_head", vocab_pad, d, &mut rng, w_scale);
    cb.add_f32(
        "model.language_model.final_input.query",
        &[d],
        &mut rng,
        0.35,
    );
    cb.add_f32(
        "model.language_model.message_input.query",
        &[2, 4, d],
        &mut rng,
        0.35,
    );

    for l in 0..num_layers {
        let local = cfg.is_local_layer(l);
        let p = format!("model.language_model.layers.{l}");
        if local {
            cb.add_norm(&format!("{p}.input_layernorm.weight"), d, &mut rng);
            if l > 0 {
                cb.add_f32(&format!("{p}.attention_input.query"), &[d], &mut rng, 0.35);
            }
            cb.add_bf16(
                &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                &[kv_dim, 4, 1],
                &mut rng,
                0.4,
            );
            cb.add_bf16(
                &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                &[kv_dim, 4, 1],
                &mut rng,
                0.4,
            );
        } else {
            cb.add_norm(&format!("{p}.q_input_layernorm.weight"), d, &mut rng);
            cb.add_norm(&format!("{p}.k_input_layernorm.weight"), d, &mut rng);
            cb.add_norm(&format!("{p}.v_input_layernorm.weight"), d, &mut rng);
            cb.add_f32(
                &format!("{p}.attention_input.query"),
                &[3, d],
                &mut rng,
                0.35,
            );
            cb.add_bf16(
                &format!("{p}.self_attn.k_sconv.static_weight"),
                &[4, kv_dim],
                &mut rng,
                0.4,
            );
            add_lin2d(
                &mut cb,
                &format!("{p}.self_attn.k_sconv.weight_proj"),
                h_kv * 4,
                d,
                &mut rng,
                w_scale,
            );
            cb.add_bf16(
                &format!("{p}.self_attn.v_sconv.static_weight"),
                &[4, kv_dim],
                &mut rng,
                0.4,
            );
            add_lin2d(
                &mut cb,
                &format!("{p}.self_attn.v_sconv.weight_proj"),
                h_kv * 4,
                d,
                &mut rng,
                w_scale,
            );
        }
        cb.add_f32(&format!("{p}.mlp_input.query"), &[d], &mut rng, 0.35);
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.q_proj"),
            q_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.k_proj"),
            kv_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.v_proj"),
            kv_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.r_proj"),
            r_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.sink_proj"),
            h_q,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.gate_proj"),
            q_dim,
            d,
            &mut rng,
            w_scale,
        );
        add_lin2d(
            &mut cb,
            &format!("{p}.self_attn.o_proj"),
            d,
            q_dim,
            &mut rng,
            w_scale,
        );
        cb.add_norm(&format!("{p}.self_attn.q_l2_clip.scale"), q_dim, &mut rng);
        cb.add_norm(&format!("{p}.self_attn.rel_l2_clip.scale"), r_dim, &mut rng);
        cb.add_bf16(
            &format!("{p}.self_attn.rel_logits_proj.proj"),
            &[d_rel, rel_extent],
            &mut rng,
            0.25,
        );
        cb.add_bf16(
            &format!("{p}.post_attention_convolution.conv1d.weight"),
            &[d, 4, 1],
            &mut rng,
            0.4,
        );
        cb.add_bf16(
            &format!("{p}.post_mlp_convolution.conv1d.weight"),
            &[d, 4, 1],
            &mut rng,
            0.4,
        );
        cb.add_norm(&format!("{p}.post_attention_layernorm.weight"), d, &mut rng);
        cb.add_f32(
            &format!("{p}.mlp.gate.weight"),
            &[num_experts, d],
            &mut rng,
            w_scale,
        );
        cb.add_f32(
            &format!("{p}.mlp.gate.e_score_correction_bias"),
            &[num_experts],
            &mut rng,
            0.1,
        );
        cb.add_affine_3d(
            &format!("{p}.mlp.experts.gate_up_proj"),
            num_experts,
            2 * inter,
            d,
            QuantBits::Q4,
            &mut rng,
            w_scale,
        );
        cb.add_affine_3d(
            &format!("{p}.mlp.experts.down_proj"),
            num_experts,
            d,
            inter,
            QuantBits::Q4,
            &mut rng,
            1.0 / (inter as f32).sqrt(),
        );
        if (1..3).contains(&l) {
            for role in [
                "q_message_gate",
                "k_message_gate",
                "v_message_gate",
                "mlp_message_gate",
            ] {
                add_lin2d(
                    &mut cb,
                    &format!("{p}.{role}.down_proj"),
                    gate_rank,
                    2 * d,
                    &mut rng,
                    w_scale,
                );
                cb.add_bf16(
                    &format!("{p}.{role}.forget_gate_proj.weight"),
                    &[d, gate_rank],
                    &mut rng,
                    0.25,
                );
                cb.add_bf16(
                    &format!("{p}.{role}.message_gate_proj.weight"),
                    &[d, gate_rank],
                    &mut rng,
                    0.25,
                );
            }
        }
    }
    cb.write_safetensors(&dir.join("model.safetensors"));
    (dir, cfg)
}

#[test]
fn hd128_multichunk_prefill_bf16_kv_decode_verify_and_snapshot_match_reference() {
    if open_gpu_or_skip().is_none() {
        return;
    }

    let (dir, cfg) = write_synthetic_hd128_looped_checkpoint("hd128-bf16kv");
    let d = 128usize;
    let kv_dim = 128usize;
    let win = 64usize;
    let vocab_eff = 26usize;

    let weights = Inkling2Weights::open(&dir).unwrap();
    let cpu_ref = Inkling2Reference::from_weights(cfg, &weights).unwrap();
    let mut gpu_model = Inkling2Model::open(&dir).unwrap();
    let mut sess_cpu = cpu_ref.new_session().unwrap();
    let mut sess_gpu = gpu_model.new_session().unwrap();

    // Multi-chunk prefill: chunk0 (64) + chunk1 (64, start_pos=64) + chunk2 (32, start_pos=128 > W=64)!
    let tokens: Vec<u32> = (0..160)
        .map(|i| ((i * 11 + 5) % vocab_eff) as u32)
        .collect();
    for (ci, chunk) in [&tokens[0..64], &tokens[64..128], &tokens[128..160]]
        .into_iter()
        .enumerate()
    {
        let l_cpu = cpu_ref.prefill(&mut sess_cpu, chunk).unwrap();
        let l_gpu = gpu_model.prefill(&mut sess_gpu, chunk).unwrap();
        let diff = max_abs_diff(&l_gpu, &l_cpu);
        eprintln!(
            "[PARITY] HD=128 multi-chunk prefill chunk {ci} (len={}): max_abs={diff:.6e}",
            chunk.len()
        );
        // Reference: FP64 CPU oracle; FP16 TensorOps/HMMA FlashAttention-2 + BF16 KV tolerance <= 4.5e-2.
        assert!(
            diff <= 4.5e-2,
            "HD=128 chunk {ci} prefill max_abs={diff} > 4.5e-2"
        );
        let last_off = (chunk.len() - 1) * vocab_eff;
        assert_eq!(argmax(&l_gpu[last_off..]), argmax(&l_cpu[last_off..]));
    }

    // Full snapshot & restore (verifying exact BF16 2 B/elem KV byte accounting!):
    // 5 local visits x 64 slots x 128 kv_dim x 2 B x 2 (K+V) = 163,840 B
    // 1 global visit x 160 slots x 128 kv_dim x 2 B x 2 (K+V) = 81,920 B
    // 6 visits x 36 ShortConv ring slots (`DEFAULT_SPEC_CAPACITY + k`) x (2*kv_dim + 2*d) x 4 B = 442,368 B
    let full_snap = sess_gpu.full_snapshot().unwrap();
    let expected_kv_bytes = (5 * win * kv_dim * 2 * 2) + (160 * kv_dim * 2 * 2);
    let expected_sconv_bytes =
        6 * (blocks::shortconv::DEFAULT_SPEC_CAPACITY + 4) * (2 * kv_dim + 2 * d) * 4;
    assert_eq!(
        full_snap.byte_footprint(),
        expected_kv_bytes + expected_sconv_bytes,
        "full_snapshot footprint must match exact 2 B/elem BF16 KV + FP32 ShortConv bytes"
    );
    let mut restored_gpu = gpu_model.new_session().unwrap();
    restored_gpu.restore_full(&gpu_model, &full_snap).unwrap();

    // Decode M=1 (hits `attn_relpos_bf16_kv_gqa_split` + `reduce`, visible=161 > 128):
    for step in 0..3 {
        let tok = ((step * 7 + 13) % vocab_eff) as u32;
        let d_cpu = cpu_ref.decode_step(&mut sess_cpu, tok).unwrap();
        let d_gpu = gpu_model.decode_step(&mut restored_gpu, tok).unwrap();
        let diff = max_abs_diff(&d_gpu, &d_cpu);
        eprintln!(
            "[PARITY] HD=128 M=1 decode step {step} (pos={}): max_abs={diff:.6e}",
            restored_gpu.seq_len() - 1
        );
        assert!(
            diff <= 1.2e-2,
            "HD=128 decode step {step} max_abs={diff} > 1.2e-2"
        );
        assert_eq!(argmax(&d_gpu), argmax(&d_cpu));
    }

    // Speculative verify M=8 (hits `attn_relpos_bf16_kv_gqa_split` + `reduce`) + partial rewind_keep(3):
    let draft = [4u32, 17, 2, 9, 21, 6, 15, 1];
    let (snap_v, ver_gpu) = gpu_model
        .verify_draft_tokens(&mut restored_gpu, &draft)
        .unwrap();
    let mut cpu_ver_sess = sess_cpu.clone();
    let ver_cpu = cpu_ref.prefill(&mut cpu_ver_sess, &draft).unwrap();
    let diff_ver = max_abs_diff(&ver_gpu, &ver_cpu);
    eprintln!("[PARITY] HD=128 M=8 verify: max_abs={diff_ver:.6e}");
    assert!(
        diff_ver <= 2.5e-2,
        "HD=128 M=8 verify max_abs={diff_ver} > 2.5e-2"
    );
    for qi in 0..draft.len() {
        let off = qi * vocab_eff;
        assert_eq!(
            argmax(&ver_gpu[off..off + vocab_eff]),
            argmax(&ver_cpu[off..off + vocab_eff]),
            "HD=128 M=8 verify greedy mismatch at qi={qi}"
        );
    }

    restored_gpu.rewind_keep(&snap_v, 3).unwrap();
    for &tok in &draft[..3] {
        let _ = cpu_ref.decode_step(&mut sess_cpu, tok).unwrap();
    }
    let post_cpu = cpu_ref.decode_step(&mut sess_cpu, 12).unwrap();
    let post_gpu = gpu_model.decode_step(&mut restored_gpu, 12).unwrap();
    let diff_post = max_abs_diff(&post_gpu, &post_cpu);
    eprintln!("[PARITY] HD=128 post-rewind_keep(3) decode: max_abs={diff_post:.6e}");
    assert!(
        diff_post <= 1.2e-2,
        "HD=128 post-rewind decode max_abs={diff_post} > 1.2e-2"
    );
    assert_eq!(argmax(&post_gpu), argmax(&post_cpu));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "device-tests")]
#[test]
fn gpu_batched_multi_lane_decode_and_mixed_verify_match_serial_sessions() {
    use inkling2::Inkling2BatchLane;

    let dir = write_synthetic_looped_checkpoint("batched-lanes", Some(QuantBits::Q4), false, 991);
    let mut model = Inkling2Model::open(&dir).unwrap();
    model.configure_capture(&[0, 5, 10], 8).unwrap();
    let vocab_eff = model.config().text.effective_vocab_size();

    let prompts: [&[u32]; 8] = [
        &[1, 5, 9, 13, 17],
        &[2, 6, 10],
        &[3, 7, 11, 15, 19, 23, 4],
        &[0, 8, 16, 24],
        &[12, 14, 18, 20, 22, 1],
        &[9, 3],
        &[21, 11, 7, 13, 5, 17, 2, 10],
        &[6, 4, 2, 0, 8],
    ];

    // Serial 1x oracle per lane on GPU: prefill prompt + 6 greedy decode steps.
    let mut serial_sessions = Vec::with_capacity(8);
    let mut serial_tokens: Vec<Vec<u32>> = Vec::with_capacity(8);
    let mut serial_step0_logits: Vec<Vec<f32>> = Vec::with_capacity(8);
    for prompt in prompts {
        let mut s = model.new_session().unwrap();
        let pref = model.prefill(&mut s, prompt).unwrap();
        let mut next = argmax(&pref[(prompt.len() - 1) * vocab_eff..]);
        let mut gen = vec![next];
        for step in 0..5 {
            let l = model.decode_step(&mut s, next).unwrap();
            if step == 0 {
                serial_step0_logits.push(l.clone());
            }
            next = argmax(&l);
            gen.push(next);
        }
        serial_sessions.push(s);
        serial_tokens.push(gen);
    }

    // Batched B = 2, 4, 8 concurrent decode (`forward_batch_tokens`) must match serial 1x
    // within tight FP16/FP32 matmul tolerance and produce 100% identical greedy tokens.
    for batch_b in [2usize, 4, 8] {
        let mut lanes: Vec<_> = (0..batch_b).map(|_| model.new_session().unwrap()).collect();
        let mut anchors = Vec::with_capacity(batch_b);
        for i in 0..batch_b {
            let pref = model.prefill(&mut lanes[i], prompts[i]).unwrap();
            anchors.push(argmax(&pref[(prompts[i].len() - 1) * vocab_eff..]));
        }
        let mut batched_gen: Vec<Vec<u32>> = anchors.iter().map(|&a| vec![a]).collect();
        for step in 0..5 {
            let mut refs: Vec<_> = lanes.iter_mut().collect();
            let buf = model.forward_batch_tokens(&mut refs, &anchors).unwrap();
            let flat = buf.read_f32().unwrap();
            for i in 0..batch_b {
                let row = &flat[i * vocab_eff..(i + 1) * vocab_eff];
                if step == 0 {
                    let diff = max_abs_diff(row, &serial_step0_logits[i]);
                    // Reference: 1x GPU row; Q4G64 GEMV vs register-tiled/MMA matmul tolerance <= 1.5e-2.
                    assert!(
                        diff <= 1.5e-2,
                        "B={batch_b} lane {i} step 0 logit diff={diff} > 1.5e-2"
                    );
                }
                let next = argmax(row);
                anchors[i] = next;
                batched_gen[i].push(next);
            }
        }
        for i in 0..batch_b {
            assert_eq!(
                batched_gen[i], serial_tokens[i],
                "B={batch_b} lane {i} greedy token trajectory diverged from 1x serial"
            );
        }
    }

    // Mixed-width multi-lane verify (`w = [4, 1, 3, 2]`, `total_rows = 10`) + partial rewind_keep:
    let widths = [4usize, 1, 3, 2];
    let mut mix_sessions: Vec<_> = (0..4).map(|_| model.new_session().unwrap()).collect();
    for i in 0..4 {
        model
            .prefill_state_only(&mut mix_sessions[i], &prompts[i][..prompts[i].len() - 1])
            .unwrap();
    }
    let lane_slices: [&[u32]; 4] = [
        &[
            prompts[0][prompts[0].len() - 1],
            serial_tokens[0][0],
            serial_tokens[0][1],
            7,
        ],
        &[prompts[1][prompts[1].len() - 1]],
        &[prompts[2][prompts[2].len() - 1], serial_tokens[2][0], 19],
        &[prompts[3][prompts[3].len() - 1], serial_tokens[3][0]],
    ];
    let snaps: Vec<_> = (0..4)
        .map(|i| mix_sessions[i].snapshot_for_draft(widths[i]))
        .collect();
    {
        let mut batch_lanes: Vec<Inkling2BatchLane<'_>> = mix_sessions
            .iter_mut()
            .zip(lane_slices.iter())
            .map(|(session, tokens)| Inkling2BatchLane { session, tokens })
            .collect();
        model
            .forward_lanes_with(&mut batch_lanes, |_, logits| {
                assert_eq!(logits.len(), 10 * vocab_eff * 4);
                Ok(())
            })
            .unwrap();
    }
    let cap = model.capture_plan().unwrap();
    assert!(cap.max_rows() >= 10);

    // Rewind rejected tail on lane 0 (keep 3 of 4) and lane 2 (keep 2 of 3), then verify
    // subsequent 1-token decode matches serial_tokens!
    mix_sessions[0].rewind_keep(&snaps[0], 3).unwrap();
    mix_sessions[2].rewind_keep(&snaps[2], 2).unwrap();
    let d0 = model
        .decode_step(&mut mix_sessions[0], serial_tokens[0][2])
        .unwrap();
    assert_eq!(argmax(&d0), serial_tokens[0][3]);
    let d1 = model
        .decode_step(&mut mix_sessions[1], serial_tokens[1][0])
        .unwrap();
    assert_eq!(argmax(&d1), serial_tokens[1][1]);
    let d2 = model
        .decode_step(&mut mix_sessions[2], serial_tokens[2][1])
        .unwrap();
    assert_eq!(argmax(&d2), serial_tokens[2][2]);

    // Verify `reset_and_shrink` shrinks grown global KV caches (> 128) cleanly back to 0 seq_len.
    let long_tokens: Vec<u32> = (0..160).map(|i| (i % vocab_eff) as u32).collect();
    model
        .prefill_state_only(&mut mix_sessions[0], &long_tokens)
        .unwrap();
    assert!(mix_sessions[0].seq_len() > 128);
    mix_sessions[0].reset_and_shrink(&model).unwrap();
    assert_eq!(mix_sessions[0].seq_len(), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn zero_copy_paged_kv_sharing_cow_and_swa_window_reclamation_match_cold_prefill() {
    use inkling2::Inkling2KvConfig;

    if open_gpu_or_skip().is_none() {
        return;
    }

    // `write_synthetic_looped_checkpoint` configures `sliding_window_size = 4` across local visits.
    let dir =
        write_synthetic_looped_checkpoint("paged-swa-cow", Some(QuantBits::Q4), false, 0x8812);
    let kv_cfg = Inkling2KvConfig {
        kv_format: metal::kv_pool::KvFormat::Bf16,
        page_size: 4,
        context_limit: 256,
        max_concurrency: 4,
        global_pages: Some(64),
        local_pages: Some(32),
        prefix_hot_bytes: 0,
    };
    let (mut model, _) = Inkling2Model::open_with_kv_and_kernels(&dir, kv_cfg, &[], false)
        .expect("opens Q4 model with page_size=4 dual KvPagePools");
    assert_eq!(model.page_size(), 4);
    assert!(model.num_global_visits() > 0 && model.num_local_visits() > 0);
    assert_eq!(model.global_kv_pool().used_pages(), 0);
    assert_eq!(model.local_kv_pool().used_pages(), 0);

    let vocab_eff = model.config().text.effective_vocab_size();

    // 1. O(1) SWA window reclamation across a 160-token (`40`-page) multi-chunk sequence:
    // Global KV must hold all `40` pages (`[0..160)`), whereas Local SWA (`W = 4`, `spec_capacity = 8`,
    // `retain = 12` tokens = `3` pages) must automatically release all `37` expired prefix pages back
    // to `local_kv_pool`'s free list after every chunk!
    {
        let mut long_sess = model.new_session_with_spec_capacity(8).unwrap();
        let seq160: Vec<u32> = (0..160).map(|i| ((i * 7 + 3) % vocab_eff) as u32).collect();
        for chunk in [&seq160[..64], &seq160[64..128], &seq160[128..160]] {
            model.prefill_state_only(&mut long_sess, chunk).unwrap();
            assert!(
                model.local_kv_pool().used_pages() <= 4,
                "SWA local_kv_pool leaked prefix pages: used_pages={} (expected <= 4)",
                model.local_kv_pool().used_pages()
            );
        }
        assert_eq!(model.global_kv_pool().used_pages(), 40);
        assert_eq!(model.local_kv_pool().used_pages(), 3);
        assert_eq!(long_sess.local_base_page(), 37);
    }
    // Dropping `long_sess` must return every Global and Local physical page cleanly.
    assert_eq!(model.global_kv_pool().used_pages(), 0);
    assert_eq!(model.local_kv_pool().used_pages(), 0);

    // 2. Unsplit intra-chunk `ShortConv` checkpoint capture (`[16, 32]` inside a `36`-token chunk),
    // zero-copy dual-pool `Arc<PhysicalPage>` sharing across 2 concurrent sessions, Copy-on-Write
    // isolation on divergent suffixes, and exact cold-prefill logit parity:
    let base_prompt: Vec<u32> = (0..36).map(|i| ((i * 5 + 1) % vocab_eff) as u32).collect();
    let (global_32, local_base_32, local_32, ckpt_32) = {
        let mut writer = model.new_session().unwrap();
        writer.set_checkpoint_holdback_tokens(36 - 16);
        let ckpts = model
            .prefill_state_only_with_checkpoints(&mut writer, &base_prompt, &[], &[16, 32])
            .unwrap();
        assert_eq!(ckpts.len(), 2);
        assert_eq!(ckpts[0].seq_len(), 16);
        assert_eq!(ckpts[1].seq_len(), 32);

        // Round-trip `Inkling2ShortConvCheckpoint` binary codec + negative header check.
        let encoded = ckpts[1].to_bytes();
        let decoded = inkling2::Inkling2ShortConvCheckpoint::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, ckpts[1]);
        assert!(inkling2::Inkling2ShortConvCheckpoint::from_bytes(b"BAD!").is_err());

        let gp = writer.export_global_pages(8).unwrap(); // 32 / 4 = 8 pages
        let (lb, lp) = writer.export_local_window_pages(32).unwrap(); // W = 4 -> base_page = 7, 1 live page!
        assert_eq!(lb, 7);
        assert_eq!(lp.len(), 1);
        writer.reclaim_expired_swa_pages();
        (gp, lb, lp, decoded)
    };

    // Source `writer` dropped: ONLY the 8 cached Global pages and the 1 trailing SWA window page live!
    assert_eq!(model.global_kv_pool().used_pages(), 8);
    assert_eq!(model.local_kv_pool().used_pages(), 1);

    let mut branch_a = model.new_session().unwrap();
    let mut branch_b = model.new_session().unwrap();

    // Negative validation gates on `restore_paged_prefix`:
    assert!(branch_a
        .restore_paged_prefix(&model, 28, &global_32, local_base_32, &local_32, &ckpt_32)
        .is_err());
    assert!(branch_a
        .restore_paged_prefix(
            &model,
            32,
            &global_32[..7],
            local_base_32,
            &local_32,
            &ckpt_32
        )
        .is_err());
    assert!(branch_a
        .restore_paged_prefix(&model, 32, &global_32, 8, &[], &ckpt_32)
        .is_err());

    // Zero-copy restore into BOTH `branch_a` and `branch_b` must allocate ZERO new physical pages!
    branch_a
        .restore_paged_prefix(&model, 32, &global_32, local_base_32, &local_32, &ckpt_32)
        .unwrap();
    branch_b
        .restore_paged_prefix(&model, 32, &global_32, local_base_32, &local_32, &ckpt_32)
        .unwrap();
    assert_eq!(model.global_kv_pool().used_pages(), 8);
    assert_eq!(model.local_kv_pool().used_pages(), 1);

    // Divergent suffixes on `branch_a` and `branch_b` (including rewinding 2 tokens into shared page 7
    // via a `rewind_keep` to force in-page Copy-on-Write on `Arc::strong_count > 1`!):
    let suffix_a = [2u32, 9, 14, 7, 19];
    let suffix_b = [18u32, 4, 11, 22, 3];

    let logits_a = {
        model
            .prefill_state_only(&mut branch_a, &suffix_a[..4])
            .unwrap();
        model.decode_step(&mut branch_a, suffix_a[4]).unwrap()
    };
    let logits_b = {
        model
            .prefill_state_only(&mut branch_b, &suffix_b[..4])
            .unwrap();
        model.decode_step(&mut branch_b, suffix_b[4]).unwrap()
    };

    // Cold monolithic oracles for `[base[..32] + suffix_a]` and `[base[..32] + suffix_b]`:
    let mut cold_a_toks = base_prompt[..32].to_vec();
    cold_a_toks.extend_from_slice(&suffix_a);
    let mut cold_b_toks = base_prompt[..32].to_vec();
    cold_b_toks.extend_from_slice(&suffix_b);

    let mut cold_sess_a = model.new_session().unwrap();
    let cold_all_a = model.prefill(&mut cold_sess_a, &cold_a_toks).unwrap();
    let want_a = &cold_all_a[(cold_a_toks.len() - 1) * vocab_eff..];

    let mut cold_sess_b = model.new_session().unwrap();
    let cold_all_b = model.prefill(&mut cold_sess_b, &cold_b_toks).unwrap();
    let want_b = &cold_all_b[(cold_b_toks.len() - 1) * vocab_eff..];

    // Reference: cold monolithic GPU prefill; Q4 GEMM vs GEMV tolerance <= 1.5e-2 and exact argmax.
    let diff_a = max_abs_diff(&logits_a, want_a);
    let diff_b = max_abs_diff(&logits_b, want_b);
    assert!(
        diff_a <= 1.5e-2,
        "branch_a zero-copy prefix restore drifted: {diff_a}"
    );
    assert!(
        diff_b <= 1.5e-2,
        "branch_b zero-copy prefix restore drifted: {diff_b}"
    );
    assert_eq!(argmax(&logits_a), argmax(want_a));
    assert_eq!(argmax(&logits_b), argmax(want_b));

    drop(cold_sess_a);
    drop(cold_sess_b);
    drop(branch_a);
    drop(branch_b);
    drop(global_32);
    drop(local_32);
    assert_eq!(model.global_kv_pool().used_pages(), 0);
    assert_eq!(model.local_kv_pool().used_pages(), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn causal_tree_verify_compaction_and_splash_int8_formats_match_sequential_decode() {
    use inkling2::{Inkling2KvConfig, Inkling2TreeLane, SCONV_TREE_SPEC_CAPACITY};
    use metal::kv_pool::KvFormat;
    use metal::nn::ActivationFormat;

    if open_gpu_or_skip().is_none() {
        return;
    }

    let (dir, _) = write_synthetic_hd128_looped_checkpoint("tree-and-int8-kv");

    for kv_fmt in [KvFormat::Bf16, KvFormat::Int8, KvFormat::Fp32] {
        let kv_cfg = Inkling2KvConfig {
            kv_format: kv_fmt,
            page_size: 8,
            context_limit: 256,
            max_concurrency: 2,
            global_pages: Some(32),
            local_pages: Some(24),
            prefix_hot_bytes: 0,
        };
        let (mut model, _) = Inkling2Model::open_with_kv_and_kernels(&dir, kv_cfg, &[], false)
            .expect("opens Q4 model with format-parameterized KvPagePools");
        assert!(model.supports_tree_verify());
        assert_eq!(model.kv_format(), kv_fmt);
        assert_eq!(model.activation_format(), ActivationFormat::Bf16);
        model.set_activation_format(ActivationFormat::Int8);
        assert_eq!(model.activation_format(), ActivationFormat::Int8);
        model.configure_capture(&[0, 3, 6], 16).unwrap();

        let vocab_eff = model.config().text.effective_vocab_size();
        let prompt: Vec<u32> = (0..40).map(|i| ((i * 3 + 2) % vocab_eff) as u32).collect();

        // Branching tree of width 6:
        //   0 (anchor=4)
        //   ├── 1 (tok=7) -> 2 (tok=11)
        //   └── 3 (tok=9) -> 4 (tok=13), 5 (tok=15)
        // Accepted side branch: `[0, 3, 5]` (`[4, 9, 15]`), followed by bonus `18`.
        let tree_tokens = [4u32, 7, 11, 9, 13, 15];
        let tree_parent = [-1i32, 0, 1, 0, 3, 3];
        let accepted_rows = [0usize, 3, 5];
        let bonus_tok = 18u32;

        let mut tree_sess = model
            .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
            .unwrap();
        let mut seq_sess = model
            .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
            .unwrap();

        model.prefill_state_only(&mut tree_sess, &prompt).unwrap();
        model.prefill_state_only(&mut seq_sess, &prompt).unwrap();

        // Negative validation gate: invalid parent[0] must fail immediately without mutating seq_len.
        {
            let bad_parent = [0i32, 0, 1, 0, 3, 3];
            let mut bad_lanes = [Inkling2TreeLane {
                session: &mut tree_sess,
                tokens: &tree_tokens,
                parent: &bad_parent,
            }];
            assert!(model
                .forward_trees_with(&mut bad_lanes, |_, _| Ok(()))
                .is_err());
            assert_eq!(tree_sess.seq_len(), prompt.len());
        }

        // Sequential ground-truth along `[4, 9, 15]` (run before `tree_sess` so `model.capture`
        // retains `tree_sess`'s captured tree rows for `compact_accepted_tree` verification!):
        let seq_r0 = model.decode_step(&mut seq_sess, 4).unwrap();
        let seq_r3 = model.decode_step(&mut seq_sess, 9).unwrap();
        let seq_r5 = model.decode_step(&mut seq_sess, 15).unwrap();

        let snap = tree_sess.snapshot_for_draft(tree_tokens.len());
        let tree_logits = {
            let mut lanes = [Inkling2TreeLane {
                session: &mut tree_sess,
                tokens: &tree_tokens,
                parent: &tree_parent,
            }];
            model
                .forward_trees_with(&mut lanes, |_, logits_buf| {
                    let _ = logits_buf;
                    Ok(())
                })
                .unwrap();
            model
                .logits_buffer_rows(tree_tokens.len())
                .unwrap()
                .read_f32()
                .unwrap()
        };
        let d_hid = model.config().text.hidden_size;
        let pre_compact_slot = model.capture_plan().unwrap().slots()[2]
            .f32_rows(0, 6, d_hid)
            .unwrap()
            .read_f32()
            .unwrap();

        // Reference: sequential decode on identical `KvFormat`; tolerance <= 1e-4 (`Bf16`/`Fp32`) or 5e-4 (`Int8`).
        let tol = 5.0e-4f32;
        for (tree_row, want) in [(0usize, &seq_r0), (3, &seq_r3), (5, &seq_r5)] {
            let got = &tree_logits[tree_row * vocab_eff..(tree_row + 1) * vocab_eff];
            let diff = max_abs_diff(got, want);
            assert!(
                diff <= tol,
                "{kv_fmt:?} tree row {tree_row} drifted vs sequential decode: {diff} > {tol}"
            );
            assert_eq!(argmax(got), argmax(want));
        }

        // Negative gate: out-of-order accepted_rows must be rejected before mutating state.
        assert!(model
            .compact_accepted_tree(&mut tree_sess, &snap, &[0, 5, 3])
            .is_err());

        // Compact accepted branch `[0, 3, 5]` and verify capture-slot + KV + ShortConv compaction!
        model
            .compact_accepted_tree(&mut tree_sess, &snap, &accepted_rows)
            .unwrap();
        assert_eq!(tree_sess.seq_len(), prompt.len() + 3);
        let post_compact_slot = model.capture_plan().unwrap().slots()[2]
            .f32_rows(0, 3, d_hid)
            .unwrap()
            .read_f32()
            .unwrap();
        assert_eq!(&post_compact_slot[0..d_hid], &pre_compact_slot[0..d_hid]);
        assert_eq!(
            &post_compact_slot[d_hid..2 * d_hid],
            &pre_compact_slot[3 * d_hid..4 * d_hid]
        );
        assert_eq!(
            &post_compact_slot[2 * d_hid..3 * d_hid],
            &pre_compact_slot[5 * d_hid..6 * d_hid]
        );

        let after_tree = model.decode_step(&mut tree_sess, bonus_tok).unwrap();
        let after_seq = model.decode_step(&mut seq_sess, bonus_tok).unwrap();
        let post_diff = max_abs_diff(&after_tree, &after_seq);
        assert!(
            post_diff <= tol,
            "{kv_fmt:?} post-compaction decode drifted vs sequential: {post_diff} > {tol}"
        );
        assert_eq!(argmax(&after_tree), argmax(&after_seq));

        // Verify `full_snapshot` + `restore_full` round-trip preserves `Int8`/`Bf16`/`Fp32` KV state!
        let full_snap = tree_sess.full_snapshot().unwrap();
        let mut restored = model
            .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
            .unwrap();
        restored.restore_full(&model, &full_snap).unwrap();
        let next_tree = model.decode_step(&mut tree_sess, 6).unwrap();
        let next_restored = model.decode_step(&mut restored, 6).unwrap();
        assert!(
            max_abs_diff(&next_tree, &next_restored) <= 1.0e-5,
            "{kv_fmt:?} full_snapshot restore drifted"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
