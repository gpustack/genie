#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use cohere_asr_v2::f32_to_bf16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardLayout {
    /// `data_base % 16 == 0`, every tensor 16B-aligned.
    AlignedBf16,
    /// `data_base % 16 == 8` (mimics upstream Nano BF16).
    UnalignedModeA,
    /// `data_base % 16 == 0`, interior tensors shifted to `abs_off % 16 == 14`
    /// by preceding `[2]` + `[33]` BF16 biases (mimics upstream 2.0 2B BF16).
    UnalignedModeB,
    /// `data_base % 16 == 0`, 2D `Q4G64`/`Q6G64`/`Q8G64` weights 16B-aligned
    /// (including `pointwise_conv{1,2}` with coexisting `.bias` + `.biases`),
    /// with a single 1D `aux_ctc.heads.0.net.1.bias` placed at `abs_off % 16 == 4`.
    MixedQuantized,
}

struct RawTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn deterministic_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

/// Pack deterministic affine `bits`-bit (`4`, `6`, or `8`) group-64 weights into `(U32 packed, BF16 scales, BF16 biases)`.
fn quantize_affine_g64(
    vals: &[f32],
    out_features: usize,
    in_features: usize,
    bits: u32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, usize) {
    assert_eq!(in_features % 64, 0);
    let groups = in_features / 64;
    let qmax = ((1u32 << bits) - 1) as f32;
    let packed_words = (in_features * (bits as usize)) / 32;

    let mut packed_u32 = vec![0u32; out_features * packed_words];
    let mut scales_f32 = vec![0.0_f32; out_features * groups];
    let mut biases_f32 = vec![0.0_f32; out_features * groups];

    for r in 0..out_features {
        for g in 0..groups {
            let row_base = r * in_features + g * 64;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for k in 0..64 {
                let v = vals[row_base + k];
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let scale = ((mx - mn) / qmax).max(1e-6);
            scales_f32[r * groups + g] = scale;
            biases_f32[r * groups + g] = mn;

            for k in 0..64 {
                let q = (((vals[row_base + k] - mn) / scale).round().clamp(0.0, qmax)) as u32;
                let bit_pos = (g * 64 + k) * (bits as usize);
                let word_idx = r * packed_words + (bit_pos / 32);
                let bit_off = bit_pos % 32;
                packed_u32[word_idx] |= q << bit_off;
                if bit_off + (bits as usize) > 32 {
                    let spill = 32 - bit_off;
                    packed_u32[word_idx + 1] |= q >> spill;
                }
            }
        }
    }

    let mut packed_bytes = Vec::with_capacity(packed_u32.len() * 4);
    for w in packed_u32 {
        packed_bytes.extend_from_slice(&w.to_le_bytes());
    }
    (
        packed_bytes,
        bf16_bytes(&scales_f32),
        bf16_bytes(&biases_f32),
        packed_words,
    )
}

/// Write a complete tiny 2-layer `cohere_asr_v2` checkpoint directory to `dir`,
/// including sibling `fp8_scales.safetensors` to test shard exclusion.
pub fn write_synthetic_checkpoint(dir: &Path, layout: ShardLayout) {
    fs::create_dir_all(dir.join("alignment_tokenizer")).unwrap();

    let enc_d = 192usize;
    let enc_i = 256usize;
    let enc_heads = 2usize;
    let enc_hd = 96usize;
    let sub_c = 64usize;
    let dec_d = 256usize;
    let dec_i = 512usize;
    let dec_kv = 128usize; // 2 kv_heads * 64 head_dim
    let dec_hd = 64usize;
    let vocab = 512usize;
    let ctc_vocab = 33usize; // odd!
    let aln_h = 64usize;
    let aln_k = 5usize;

    let mut config = serde_json::json!({
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "dtype": "bfloat16",
        "encoder_config": {
            "hidden_size": enc_d,
            "num_hidden_layers": 2,
            "num_attention_heads": enc_heads,
            "intermediate_size": enc_i,
            "hidden_act": "silu",
            "attention_bias": false,
            "mlp_bias": true,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": { "rope_type": "default", "rope_theta": 10000.0 },
            "convolution_bias": true,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": sub_c,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 128,
            "attention_output_bias": true,
            "feed_forward_residual_scale": 0.5,
            "qk_norm": true,
            "subsampling_act": "silu"
        },
        "decoder_config": {
            "vocab_size": vocab,
            "hidden_size": dec_d,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": dec_hd,
            "intermediate_size": dec_i,
            "hidden_act": "silu",
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": { "rope_type": "default", "rope_theta": 10000.0 },
            "attention_bias": false,
            "mlp_bias": false,
            "max_position_embeddings": 256,
            "pad_token_id": 2,
            "bos_token_id": 4,
            "eos_token_id": 3,
            "encoder_hidden_size": enc_d
        },
        "vocab_size": vocab,
        "tie_word_embeddings": true,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "decoder_start_token_id": 100,
        "alignment_head_config": {
            "word_timestamp_layer": 0,
            "vocab_size": ctc_vocab,
            "word_boundary_layer": 1,
            "hidden_size": aln_h,
            "kernel_size": aln_k,
            "word_boundary_dilations": [1, 2]
        }
    });

    if layout == ShardLayout::MixedQuantized {
        config["quantization"] = serde_json::json!({
            "bits": 4,
            "group_size": 64,
            "encoder.layers.0.conv.pointwise_conv1": { "bits": 6, "group_size": 64 },
            "encoder.layers.0.conv.pointwise_conv2": { "bits": 6, "group_size": 64 },
            "transf_decoder._decoder.layers.0.ffn.down_proj": { "bits": 8, "group_size": 64 }
        });
    }
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    fs::write(
        dir.join("generation_config.json"),
        r#"{ "max_length": 32, "eos_token_id": 3, "bos_token_id": 4, "pad_token_id": 2, "decoder_start_token_id": 100 }"#,
    )
    .unwrap();

    fs::write(
        dir.join("processor_config.json"),
        r#"{
            "feature_extractor": {
                "feature_size": 128, "sampling_rate": 16000, "n_fft": 512,
                "win_length": 400, "hop_length": 160, "preemphasis": 0.97,
                "dither": 0.0, "max_audio_clip_s": 35, "overlap_chunk_second": 5
            },
            "subsampling_factor": 8,
            "word_boundary_window_frames": 48,
            "word_boundary_penalty": 0.05,
            "word_boundary_min_duration_frames": 6
        }"#,
    )
    .unwrap();

    write_tiny_tokenizers(dir, vocab, ctc_vocab);

    // Build all tensors deterministically.
    let mut tensors: Vec<RawTensor> = Vec::new();
    let seed_counter = std::cell::Cell::new(1u64);
    let next_seed = || {
        let s = seed_counter.get() + 1;
        seed_counter.set(s);
        s
    };

    let push_bf16 = |list: &mut Vec<RawTensor>, name: String, shape: Vec<usize>, vals: &[f32]| {
        list.push(RawTensor {
            name,
            dtype: "BF16",
            shape,
            bytes: bf16_bytes(vals),
        });
    };

    let push_linear = |list: &mut Vec<RawTensor>,
                       prefix: &str,
                       out_f: usize,
                       in_f: usize,
                       shape_3d_bf16: bool,
                       has_bias: bool,
                       quant_bits: Option<u32>| {
        let w_vals = deterministic_f32(next_seed(), out_f * in_f, 0.05);
        if let Some(bits) = quant_bits {
            let (pb, sb, zb, pw) = quantize_affine_g64(&w_vals, out_f, in_f, bits);
            list.push(RawTensor {
                name: format!("{prefix}.weight"),
                dtype: "U32",
                shape: vec![out_f, pw],
                bytes: pb,
            });
            list.push(RawTensor {
                name: format!("{prefix}.scales"),
                dtype: "BF16",
                shape: vec![out_f, in_f / 64],
                bytes: sb,
            });
            list.push(RawTensor {
                name: format!("{prefix}.biases"),
                dtype: "BF16",
                shape: vec![out_f, in_f / 64],
                bytes: zb,
            });
        } else {
            let shape = if shape_3d_bf16 {
                vec![out_f, in_f, 1]
            } else {
                vec![out_f, in_f]
            };
            push_bf16(list, format!("{prefix}.weight"), shape, &w_vals);
        }
        if has_bias {
            let b_vals = deterministic_f32(next_seed(), out_f, 0.02);
            push_bf16(list, format!("{prefix}.bias"), vec![out_f], &b_vals);
        }
    };

    // Place boundary out.bias ([2]) and ctc bias ([33]) at the front for Mode B!
    let bnd_out_w = deterministic_f32(next_seed(), 2 * aln_h, 0.05);
    let bnd_out_b = deterministic_f32(next_seed(), 2, 0.02);
    let ctc_w = deterministic_f32(next_seed(), ctc_vocab * enc_d, 0.05);
    let ctc_b = deterministic_f32(next_seed(), ctc_vocab, 0.02);

    if layout == ShardLayout::UnalignedModeB {
        push_bf16(
            &mut tensors,
            "aux_ctc.boundary_head.out.bias".to_owned(),
            vec![2],
            &bnd_out_b,
        );
        push_bf16(
            &mut tensors,
            "aux_ctc.heads.0.net.1.bias".to_owned(),
            vec![ctc_vocab],
            &ctc_b,
        );
    }

    // Pre-encode Conv2d + out
    for (idx, shape) in [
        (0, vec![sub_c, 1, 3, 3]),
        (2, vec![sub_c, 1, 3, 3]),
        (3, vec![sub_c, sub_c, 1, 1]),
        (5, vec![sub_c, 1, 3, 3]),
        (6, vec![sub_c, sub_c, 1, 1]),
    ] {
        let elems: usize = shape.iter().product();
        let w = deterministic_f32(next_seed(), elems, 0.04);
        let b = deterministic_f32(next_seed(), sub_c, 0.01);
        push_bf16(
            &mut tensors,
            format!("encoder.pre_encode.conv.{idx}.weight"),
            shape,
            &w,
        );
        push_bf16(
            &mut tensors,
            format!("encoder.pre_encode.conv.{idx}.bias"),
            vec![sub_c],
            &b,
        );
    }
    push_linear(
        &mut tensors,
        "encoder.pre_encode.out",
        enc_d,
        sub_c * 16,
        false,
        true,
        None,
    );

    // 2 Encoder layers
    let is_q = layout == ShardLayout::MixedQuantized;
    for l in 0..2 {
        let p = format!("encoder.layers.{l}");
        let ones_d = vec![1.0_f32; enc_d];
        let ones_hd = vec![1.0_f32; enc_hd];
        push_bf16(
            &mut tensors,
            format!("{p}.norm_feed_forward1.weight"),
            vec![enc_d],
            &ones_d,
        );
        push_linear(
            &mut tensors,
            &format!("{p}.feed_forward1.gate_proj"),
            enc_i,
            enc_d,
            false,
            true,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.feed_forward1.up_proj"),
            enc_i,
            enc_d,
            false,
            true,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.feed_forward1.down_proj"),
            enc_d,
            enc_i,
            false,
            true,
            is_q.then_some(4),
        );

        push_bf16(
            &mut tensors,
            format!("{p}.norm_self_att.weight"),
            vec![enc_d],
            &ones_d,
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attn.linear_q"),
            enc_d,
            enc_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attn.linear_k"),
            enc_d,
            enc_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attn.linear_v"),
            enc_d,
            enc_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_bf16(
            &mut tensors,
            format!("{p}.self_attn.q_norm.weight"),
            vec![enc_hd],
            &ones_hd,
        );
        push_bf16(
            &mut tensors,
            format!("{p}.self_attn.k_norm.weight"),
            vec![enc_hd],
            &ones_hd,
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attn.linear_out"),
            enc_d,
            enc_d,
            false,
            true,
            is_q.then_some(4),
        );

        push_bf16(
            &mut tensors,
            format!("{p}.norm_conv.weight"),
            vec![enc_d],
            &ones_d,
        );
        let pw_bits = if is_q {
            Some(if l == 0 { 6 } else { 4 })
        } else {
            None
        };
        push_linear(
            &mut tensors,
            &format!("{p}.conv.pointwise_conv1"),
            2 * enc_d,
            enc_d,
            true,
            true,
            pw_bits,
        );
        let dw_w = deterministic_f32(next_seed(), enc_d * 9, 0.05);
        let dw_b = deterministic_f32(next_seed(), enc_d, 0.01);
        push_bf16(
            &mut tensors,
            format!("{p}.conv.depthwise_conv.weight"),
            vec![enc_d, 1, 9],
            &dw_w,
        );
        push_bf16(
            &mut tensors,
            format!("{p}.conv.depthwise_conv.bias"),
            vec![enc_d],
            &dw_b,
        );
        let bn_w = vec![1.0_f32; enc_d];
        let bn_b = vec![0.0_f32; enc_d];
        let bn_m = vec![0.0_f32; enc_d];
        let bn_v = vec![1.0_f32; enc_d];
        push_bf16(
            &mut tensors,
            format!("{p}.conv.batch_norm.weight"),
            vec![enc_d],
            &bn_w,
        );
        push_bf16(
            &mut tensors,
            format!("{p}.conv.batch_norm.bias"),
            vec![enc_d],
            &bn_b,
        );
        push_bf16(
            &mut tensors,
            format!("{p}.conv.batch_norm.running_mean"),
            vec![enc_d],
            &bn_m,
        );
        push_bf16(
            &mut tensors,
            format!("{p}.conv.batch_norm.running_var"),
            vec![enc_d],
            &bn_v,
        );
        tensors.push(RawTensor {
            name: format!("{p}.conv.batch_norm.num_batches_tracked"),
            dtype: "I64",
            shape: vec![],
            bytes: 42i64.to_le_bytes().to_vec(),
        });
        push_linear(
            &mut tensors,
            &format!("{p}.conv.pointwise_conv2"),
            enc_d,
            enc_d,
            true,
            true,
            pw_bits,
        );

        push_bf16(
            &mut tensors,
            format!("{p}.norm_feed_forward2.weight"),
            vec![enc_d],
            &ones_d,
        );
        push_linear(
            &mut tensors,
            &format!("{p}.feed_forward2.gate_proj"),
            enc_i,
            enc_d,
            false,
            true,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.feed_forward2.up_proj"),
            enc_i,
            enc_d,
            false,
            true,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.feed_forward2.down_proj"),
            enc_d,
            enc_i,
            false,
            true,
            is_q.then_some(4),
        );
    }
    push_bf16(
        &mut tensors,
        "encoder.final_norm.weight".to_owned(),
        vec![enc_d],
        &vec![1.0_f32; enc_d],
    );

    // Decoder
    let dp = "transf_decoder._decoder";
    push_linear(
        &mut tensors,
        &format!("{dp}.embedding.token_embedding"),
        vocab,
        dec_d,
        false,
        false,
        None,
    );
    push_linear(
        &mut tensors,
        &format!("{dp}.encoder_bridge"),
        dec_d,
        enc_d,
        false,
        false,
        None,
    );
    for l in 0..2 {
        let p = format!("{dp}.layers.{l}");
        let ones_d = vec![1.0_f32; dec_d];
        let ones_hd = vec![1.0_f32; dec_hd];
        push_bf16(
            &mut tensors,
            format!("{p}.self_norm.weight"),
            vec![dec_d],
            &ones_d,
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attention.q_proj"),
            dec_d,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attention.k_proj"),
            dec_kv,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attention.v_proj"),
            dec_kv,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.self_attention.o_proj"),
            dec_d,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_bf16(
            &mut tensors,
            format!("{p}.self_attention.q_norm.weight"),
            vec![dec_hd],
            &ones_hd,
        );
        push_bf16(
            &mut tensors,
            format!("{p}.self_attention.k_norm.weight"),
            vec![dec_hd],
            &ones_hd,
        );

        push_bf16(
            &mut tensors,
            format!("{p}.cross_norm.weight"),
            vec![dec_d],
            &ones_d,
        );
        push_linear(
            &mut tensors,
            &format!("{p}.cross_attention.q_proj"),
            dec_d,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.cross_attention.k_proj"),
            dec_d,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.cross_attention.v_proj"),
            dec_d,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.cross_attention.o_proj"),
            dec_d,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_bf16(
            &mut tensors,
            format!("{p}.cross_attention.q_norm.weight"),
            vec![dec_hd],
            &ones_hd,
        );
        push_bf16(
            &mut tensors,
            format!("{p}.cross_attention.k_norm.weight"),
            vec![dec_hd],
            &ones_hd,
        );

        push_bf16(
            &mut tensors,
            format!("{p}.ffn_norm.weight"),
            vec![dec_d],
            &ones_d,
        );
        push_linear(
            &mut tensors,
            &format!("{p}.ffn.gate_proj"),
            dec_i,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        push_linear(
            &mut tensors,
            &format!("{p}.ffn.up_proj"),
            dec_i,
            dec_d,
            false,
            false,
            is_q.then_some(4),
        );
        let down_bits = if is_q {
            Some(if l == 0 { 8 } else { 4 })
        } else {
            None
        };
        push_linear(
            &mut tensors,
            &format!("{p}.ffn.down_proj"),
            dec_d,
            dec_i,
            false,
            false,
            down_bits,
        );
    }
    push_bf16(
        &mut tensors,
        format!("{dp}.final_norm.weight"),
        vec![dec_d],
        &vec![1.0_f32; dec_d],
    );

    // Alignment heads
    push_bf16(
        &mut tensors,
        "aux_ctc.heads.0.net.1.weight".to_owned(),
        vec![ctc_vocab, enc_d, 1],
        &ctc_w,
    );
    let ep_w = deterministic_f32(next_seed(), aln_h * enc_d, 0.04);
    let ep_b = deterministic_f32(next_seed(), aln_h, 0.01);
    let sub_w = deterministic_f32(next_seed(), 8 * aln_h, 0.01);
    push_bf16(
        &mut tensors,
        "aux_ctc.boundary_head.enc_proj.weight".to_owned(),
        vec![aln_h, enc_d],
        &ep_w,
    );
    push_bf16(
        &mut tensors,
        "aux_ctc.boundary_head.enc_proj.bias".to_owned(),
        vec![aln_h],
        &ep_b,
    );
    push_bf16(
        &mut tensors,
        "aux_ctc.boundary_head.sub".to_owned(),
        vec![8, aln_h],
        &sub_w,
    );
    let mp_w = deterministic_f32(next_seed(), aln_h * 128 * aln_k, 0.03);
    let mp_b = deterministic_f32(next_seed(), aln_h, 0.01);
    push_bf16(
        &mut tensors,
        "aux_ctc.boundary_head.mel_proj.weight".to_owned(),
        vec![aln_h, 128, aln_k],
        &mp_w,
    );
    push_bf16(
        &mut tensors,
        "aux_ctc.boundary_head.mel_proj.bias".to_owned(),
        vec![aln_h],
        &mp_b,
    );
    for b in 0..2 {
        let bp = format!("aux_ctc.boundary_head.blocks.{b}");
        push_bf16(
            &mut tensors,
            format!("{bp}.norm.weight"),
            vec![aln_h],
            &vec![1.0_f32; aln_h],
        );
        push_bf16(
            &mut tensors,
            format!("{bp}.norm.bias"),
            vec![aln_h],
            &vec![0.0_f32; aln_h],
        );
        let cw = deterministic_f32(next_seed(), aln_h * aln_h * aln_k, 0.03);
        let cb = deterministic_f32(next_seed(), aln_h, 0.01);
        push_bf16(
            &mut tensors,
            format!("{bp}.conv.weight"),
            vec![aln_h, aln_h, aln_k],
            &cw,
        );
        push_bf16(&mut tensors, format!("{bp}.conv.bias"), vec![aln_h], &cb);
        push_linear(
            &mut tensors,
            &format!("{bp}.pw"),
            aln_h,
            aln_h,
            true,
            true,
            None,
        );
    }
    push_bf16(
        &mut tensors,
        "aux_ctc.boundary_head.out.weight".to_owned(),
        vec![2, aln_h, 1],
        &bnd_out_w,
    );

    if layout != ShardLayout::UnalignedModeB {
        push_bf16(
            &mut tensors,
            "aux_ctc.boundary_head.out.bias".to_owned(),
            vec![2],
            &bnd_out_b,
        );
        // For MixedQuantized, put `out.bias` (4 bytes) right before `heads.0.net.1.bias` so
        // `heads.0.net.1.bias` lands at `% 16 == 4` (exactly mimicking real quantized checkpoints!).
        push_bf16(
            &mut tensors,
            "aux_ctc.heads.0.net.1.bias".to_owned(),
            vec![ctc_vocab],
            &ctc_b,
        );
    }

    // Also include a sibling `fp8_scales.safetensors` that MUST be ignored!
    write_safetensors_file(
        &dir.join("fp8_scales.safetensors"),
        &[RawTensor {
            name: "0.conv.pointwise_conv1".to_owned(),
            dtype: "F32",
            shape: vec![],
            bytes: 1.0_f32.to_le_bytes().to_vec(),
        }],
        0,
        false,
    );

    let shard_name = if layout == ShardLayout::MixedQuantized {
        "model-mixed-g64.safetensors"
    } else {
        "model.safetensors"
    };
    let (target_mod16, align_each_16) = match layout {
        ShardLayout::AlignedBf16 => (0, true),
        ShardLayout::UnalignedModeA => (8, false),
        ShardLayout::UnalignedModeB => (0, false),
        ShardLayout::MixedQuantized => (0, true),
    };
    write_safetensors_file(&dir.join(shard_name), &tensors, target_mod16, align_each_16);
}

fn write_safetensors_file(
    path: &Path,
    tensors: &[RawTensor],
    target_data_base_mod16: usize,
    align_gpu_tensors_16: bool,
) {
    let mut header_map = serde_json::Map::new();
    let mut data = Vec::new();
    let mut pad_idx = 0usize;

    for t in tensors {
        // In MixedQuantized, leave `aux_ctc.heads.0.net.1.bias` intentionally at `% 16 == 4`!
        let force_odd_4 = align_gpu_tensors_16 && t.name == "aux_ctc.heads.0.net.1.bias";
        if align_gpu_tensors_16 && !force_odd_4 {
            let rem = data.len() % 16;
            if rem != 0 {
                let pad = 16 - rem;
                let s = data.len();
                data.resize(s + pad, 0);
                header_map.insert(
                    format!("__genie_align_{pad_idx}"),
                    serde_json::json!({
                        "dtype": "U8",
                        "shape": [pad],
                        "data_offsets": [s, s + pad]
                    }),
                );
                pad_idx += 1;
            }
        } else if force_odd_4 {
            let rem = data.len() % 16;
            let pad = (16 + 4 - rem) % 16;
            if pad != 0 {
                let s = data.len();
                data.resize(s + pad, 0);
                header_map.insert(
                    format!("__genie_align_{pad_idx}"),
                    serde_json::json!({
                        "dtype": "U8",
                        "shape": [pad],
                        "data_offsets": [s, s + pad]
                    }),
                );
                pad_idx += 1;
            }
        }
        let start = data.len();
        data.extend_from_slice(&t.bytes);
        let end = data.len();
        header_map.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    // Pad JSON header with trailing spaces so `(8 + header_bytes.len()) % 16 == target_data_base_mod16`.
    while (8 + header_bytes.len()) % 16 != target_data_base_mod16 {
        header_bytes.push(b' ');
    }

    let mut full = Vec::with_capacity(8 + header_bytes.len() + data.len());
    full.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    full.extend_from_slice(&header_bytes);
    full.extend_from_slice(&data);
    fs::write(path, full).unwrap();
}

fn write_tiny_tokenizers(dir: &Path, vocab: usize, ctc_vocab: usize) {
    let mut m_vocab: BTreeMap<String, u32> = BTreeMap::new();
    let mut added = Vec::new();
    let specials: &[(&str, u32)] = &[
        ("<unk>", 0),
        ("<|nospeech|>", 1),
        ("<pad>", 2),
        ("<|endoftext|>", 3),
        ("<|startoftranscript|>", 4),
        ("<|pnc|>", 5),
        ("<|nopnc|>", 6),
        ("<|startofcontext|>", 7),
        ("<|unklang|>", 21),
        ("<|ar|>", 28),
        ("<|zh|>", 50),
        ("<|nl|>", 60),
        ("<|en|>", 62),
        ("<|fr|>", 69),
        ("<|de|>", 76),
        ("<|el|>", 77),
        ("<|it|>", 97),
        ("<|ja|>", 98),
        ("<|ko|>", 110),
        ("<|pl|>", 148),
        ("<|pt|>", 149),
        ("<|es|>", 169),
        ("<|vi|>", 194),
        ("<|verbatim|>", 221),
        ("<|clean|>", 222),
    ];
    for &(tok, id) in specials {
        m_vocab.insert(tok.to_owned(), id);
        added.push(serde_json::json!({ "id": id, "content": tok, "special": true }));
    }
    m_vocab.insert("▁".to_owned(), 100);
    for b in 0u32..256 {
        m_vocab.insert(format!("<0x{b:02X}>"), 256 + b);
    }
    for i in 0..vocab as u32 {
        if !m_vocab.values().any(|&v| v == i) {
            m_vocab.insert(format!("▁w{i}"), i);
        }
    }
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::json!({
            "added_tokens": added,
            "normalizer": { "type": "Sequence", "normalizers": [] },
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "unk_token": "<unk>",
                "vocab": m_vocab,
                "merges": []
            }
        })
        .to_string(),
    )
    .unwrap();

    let mut a_vocab: BTreeMap<String, u32> = BTreeMap::new();
    a_vocab.insert("<unk>".to_owned(), 0);
    for (idx, ch) in "abcdefghijklmnopqrstuvwxyz012345".chars().enumerate() {
        let id = (idx + 1) as u32;
        if (id as usize) < ctc_vocab - 1 {
            a_vocab.insert(ch.to_string(), id);
        }
    }
    a_vocab.insert("▁".to_owned(), (ctc_vocab - 1) as u32);
    fs::write(
        dir.join("alignment_tokenizer").join("tokenizer.json"),
        serde_json::json!({
            "added_tokens": [{ "id": 0, "content": "<unk>", "special": true }],
            "normalizer": { "type": "Sequence", "normalizers": [] },
            "model": {
                "type": "BPE",
                "byte_fallback": false,
                "unk_token": "<unk>",
                "vocab": a_vocab,
                "merges": []
            }
        })
        .to_string(),
    )
    .unwrap();
}

/// Generate a deterministic speech-like 16 kHz mono waveform of `duration_secs` seconds.
pub fn synthetic_waveform(duration_secs: f64, seed: u32) -> Vec<f32> {
    let n = (duration_secs * 16_000.0).round() as usize;
    let mut out = Vec::with_capacity(n);
    let base_f = 220.0 + f64::from(seed % 7) * 37.0;
    for i in 0..n {
        let t = (i as f64) / 16_000.0;
        let env = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * 1.5 * t).sin();
        let s = env
            * (0.3 * (2.0 * std::f64::consts::PI * base_f * t).sin()
                + 0.2 * (2.0 * std::f64::consts::PI * (base_f * 2.3) * t).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * (base_f * 4.1) * t).cos());
        out.push(s as f32);
    }
    out
}
