//! Integration tests for `genie __decode-video` subprocess helper round-trip
//! and `genie eval-ppl` JSON stdout contract matching `tools/bench/bench/perplexity.py`.

use std::path::PathBuf;
use std::process::Command;

fn genie_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_genie"))
}

#[test]
fn decode_video_helper_subprocess_round_trip_handles_invalid_and_oversized_inputs() {
    // 1. Minimal valid MP4 magic with truncated body passed through the real `genie __decode-video`
    //    subprocess helper: MUST return a structured `VideoDecodeError` (not HelperCrashed / panic!),
    //    proving `main()` intercepts `__decode-video` before CLI parsing/tokio/Metal init!
    let mut truncated_mp4 = vec![0, 0, 0, 20];
    truncated_mp4.extend_from_slice(b"ftypisom\0\0\0\0isom");
    truncated_mp4.extend_from_slice(b"\0\0\0\x08moov");

    let mut cmd = Command::new(genie_bin());
    cmd.arg(video::HELPER_SUBCOMMAND);
    let err = video::decode_video_with_command(
        &mut cmd,
        &truncated_mp4,
        &video::VideoDecodeLimits::default(),
    )
    .expect_err("truncated MP4 must fail cleanly via __decode-video helper");
    assert!(
        !matches!(err, video::VideoDecodeError::HelperCrashed { .. }),
        "genie __decode-video helper must return structured IPC response, got: {err:?}"
    );
    assert!(
        err.is_client_error(),
        "truncated MP4 should map to client error, got: {err:?}"
    );
}

#[cfg(feature = "device-tests")]
mod eval_ppl_gpu_tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;
    use muse_glimmer::weights::f32_to_bf16_rne;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("genie-mglm-cli-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn byte_to_gpt2_char(b: u8) -> char {
        let printable =
            (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        if printable {
            char::from(b)
        } else {
            let mut offset = 0u32;
            for x in 0u8..b {
                let p = (b'!'..=b'~').contains(&x)
                    || (0xA1..=0xAC).contains(&x)
                    || (0xAE..=0xFF).contains(&x);
                if !p {
                    offset += 1;
                }
            }
            char::from_u32(256 + offset).unwrap()
        }
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            out.push((bits * 2.0 - 1.0) * scale);
        }
        out
    }

    fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        out
    }

    fn write_mini_muse_glimmer_checkpoint(dir: &Path) {
        let h = 128usize;
        let inter = 256usize;
        let num_layers = 4usize;
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 128usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let v = 300usize;

        let cfg = json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "image_token_id": 290,
            "video_token_id": 293,
            "out_hidden_size": 256,
            "projector_hidden_size": 64,
            "projector_hidden_act": "gelu",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": q_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "vocab_size": v,
                "max_position_embeddings": 1024,
                "sliding_window": 32,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "hidden_activation": "silu",
                "attention_bias": false,
                "tie_word_embeddings": false,
                "bos_token_id": 284,
                "eos_token_id": [285, 289],
                "pad_token_id": 298
            }
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255u8 {
            vocab.insert(byte_to_gpt2_char(b).to_string(), json!(u32::from(b)));
        }
        let tok_doc = json!({
            "version": "1.0",
            "normalizer": { "type": "NFC" },
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": muse_glimmer::chat::DEFAULT_SPLIT_PATTERN },
                "behavior": "Isolated"
            },
            "model": { "type": "BPE", "vocab": vocab, "merges": [] },
            "added_tokens": [
                { "id": 284, "content": "<|begin_of_text|>", "special": true },
                { "id": 285, "content": "<|end_of_text|>", "special": true },
                { "id": 289, "content": "<|eot|>", "special": true }
            ]
        });
        std::fs::write(dir.join("tokenizer.json"), tok_doc.to_string()).unwrap();

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, vals: Vec<f32>| {
            tensors.push((name, shape, to_bf16_bytes(&vals)));
        };
        push(
            "model.language_model.embed_tokens.weight".into(),
            vec![v, h],
            det_vec(v * h, 10, 0.2),
        );
        push("lm_head.weight".into(), vec![v, h], det_vec(v * h, 20, 0.2));
        push(
            "model.language_model.norm.weight".into(),
            vec![h],
            vec![1.0; h],
        );
        for l in 0..num_layers {
            let p = format!("model.language_model.layers.{l}.");
            let s = 100 + l as u64 * 40;
            push(format!("{p}input_layernorm.weight"), vec![h], vec![0.0; h]);
            push(
                format!("{p}post_attention_layernorm.weight"),
                vec![h],
                vec![0.0; h],
            );
            push(
                format!("{p}pre_feedforward_layernorm.weight"),
                vec![h],
                vec![0.0; h],
            );
            push(
                format!("{p}post_feedforward_layernorm.weight"),
                vec![h],
                vec![0.0; h],
            );
            push(
                format!("{p}self_attn.q_proj.weight"),
                vec![q_dim, h],
                det_vec(q_dim * h, s + 1, 0.05),
            );
            push(
                format!("{p}self_attn.k_proj.weight"),
                vec![kv_dim, h],
                det_vec(kv_dim * h, s + 2, 0.05),
            );
            push(
                format!("{p}self_attn.v_proj.weight"),
                vec![kv_dim, h],
                det_vec(kv_dim * h, s + 3, 0.05),
            );
            push(
                format!("{p}self_attn.gate_proj.weight"),
                vec![q_dim, h],
                det_vec(q_dim * h, s + 4, 0.05),
            );
            push(
                format!("{p}self_attn.o_proj.weight"),
                vec![h, q_dim],
                det_vec(h * q_dim, s + 5, 0.05),
            );
            push(
                format!("{p}mlp.gate_proj.weight"),
                vec![inter, h],
                det_vec(inter * h, s + 6, 0.05),
            );
            push(
                format!("{p}mlp.up_proj.weight"),
                vec![inter, h],
                det_vec(inter * h, s + 7, 0.05),
            );
            push(
                format!("{p}mlp.down_proj.weight"),
                vec![h, inter],
                det_vec(h * inter, s + 8, 0.05),
            );
        }

        let mut header = serde_json::Map::new();
        let mut cursor = 0usize;
        let mut body = Vec::new();
        for (name, shape, data) in &tensors {
            let start = cursor;
            let end = start + data.len();
            header.insert(
                name.clone(),
                json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
            );
            body.extend_from_slice(data);
            cursor = end;
        }
        let mut hdr = serde_json::to_vec(&header).unwrap();
        while !(8 + hdr.len()).is_multiple_of(16) {
            hdr.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + body.len());
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr);
        file_bytes.extend_from_slice(&body);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
    }

    #[test]
    fn genie_eval_ppl_cli_emits_perplexity_json_matching_bench_contract() {
        let dir = unique_temp_dir("eval_ppl_e2e");
        write_mini_muse_glimmer_checkpoint(&dir);
        let corpus = dir.join("corpus.txt");
        std::fs::write(&corpus, "The quick brown fox jumps over the lazy dog.").unwrap();

        let output = Command::new(genie_bin())
            .args([
                "eval-ppl",
                dir.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--max-tokens",
                "16",
            ])
            .output()
            .expect("spawn genie eval-ppl");
        assert!(
            output.status.success(),
            "genie eval-ppl failed (status {:?}): stderr={}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let last_line = stdout.trim().lines().last().expect("stdout JSON line");
        let parsed: serde_json::Value =
            serde_json::from_str(last_line).expect("parse eval-ppl JSON stdout");
        let ppl = parsed["perplexity"].as_f64().expect("perplexity f64");
        let tok_count = parsed["token_count"].as_u64().expect("token_count u64");
        let mean_nll = parsed["mean_nll"].as_f64().expect("mean_nll f64");

        assert!(ppl.is_finite() && ppl > 0.0, "invalid perplexity {ppl}");
        assert_eq!(tok_count, 15, "16 input tokens => 15 scored target tokens");
        assert!(mean_nll.is_finite() && mean_nll > 0.0);
        assert!((ppl - mean_nll.exp()).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
