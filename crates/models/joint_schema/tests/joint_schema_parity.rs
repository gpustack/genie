//! Unit, odd-offset torture, live PyTorch BF16 oracle parity, and `qwen3_5`
//! integration tests for `joint_schema`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use joint_schema::{
    collect_option_token_ids, detect_joint_head, encode_record, f32_to_bf16_rne,
    joint_head_weights_size_bytes, logits_to_probabilities, pool_lexical_option_embeddings,
    pool_lexical_option_embeddings_into, render, required_joint_schema_kernels, AssetPlaceholder,
    DispatchMode, EncodedQuestion, HeadScratchBytes, JointHeadArena, JointHeadConfig,
    JointHeadDetection, JointSchemaError, JointSchemaHead, NoulCriteria, QuestionSpec,
    QuestionType, RecordInput, VisualPlaceholder, VisualSpan, JOINT_HEAD_CONFIG_FILE,
    JOINT_HEAD_WEIGHTS_FILE,
};
use metal::nn::{Device, HardwareTier};
use serde_json::{json, Value};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-joint-schema-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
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

/// Deterministic LCG pseudo-random weight generator (small values to avoid saturating LayerNorm/GELU).
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
        (bits * 2.0 - 1.0) * scale
    }
}

/// Synthesize a valid `joint_head_config.json` and `joint_head.safetensors` with
/// an explicit `force_odd_offsets` torture mode (`data_base % 16 == 8` and 0-D
/// 2-byte scalar first so subsequent 2-D BF16 matrices sit at `offset % 4 == 2`).
fn write_synthetic_joint_head(
    dir: &Path,
    config: &JointHeadConfig,
    seed: u64,
    force_odd_offsets: bool,
) -> (u64, Vec<(String, u64)>) {
    let config_json = serde_json::to_string_pretty(config).expect("serialize config");
    fs::write(dir.join(JOINT_HEAD_CONFIG_FILE), config_json).expect("write config");

    let mut tensors = config.expected_tensors();
    if force_odd_offsets {
        // Place the 0-D 2-byte BF16 scalar `prior_logit_scale` FIRST at offset 0..2
        // so EVERY subsequent 1-D/2-D matrix lands at `offset % 4 == 2`!
        let pos = tensors
            .iter()
            .position(|(name, _)| name == "prior_logit_scale")
            .expect("prior_logit_scale exists");
        let scalar = tensors.remove(pos);
        tensors.insert(0, scalar);
    }

    let mut rng = DetRng::new(seed);
    let mut payload = Vec::<u8>::new();
    let mut header_map = serde_json::Map::new();
    let mut offsets_out = Vec::with_capacity(tensors.len());

    for (name, shape) in tensors {
        let count: usize = shape.iter().product::<usize>().max(1);
        let start = payload.len() as u64;
        let is_norm_weight = name.ends_with("norm.weight")
            || name.ends_with("norm1.weight")
            || name.ends_with("norm2.weight")
            || name.ends_with("norm3.weight");
        let is_bias = name.ends_with(".bias") || name.ends_with("_bias");
        let is_scalar = shape.is_empty();

        for _ in 0..count {
            let val = if is_norm_weight {
                1.0 + rng.next_f32(0.05)
            } else if is_bias {
                rng.next_f32(0.02)
            } else if is_scalar {
                rng.next_f32(0.4)
            } else {
                rng.next_f32(0.05)
            };
            payload.extend_from_slice(&f32_to_bf16_rne(val).to_le_bytes());
        }
        let end = payload.len() as u64;
        offsets_out.push((name.clone(), start));
        header_map.insert(
            name,
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map)).expect("header json");
    if force_odd_offsets {
        // Pad JSON header with trailing ASCII spaces so `(8 + header_len) % 16 == 8`,
        // matching Cloudflare/clef-flash's `data_base = 12376` (`12376 % 16 == 8`).
        while ((8 + header_bytes.len()) % 16) != 8 {
            header_bytes.push(b' ');
        }
    }
    let header_len = header_bytes.len() as u64;
    let data_base = 8 + header_len;

    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&header_len.to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(dir.join(JOINT_HEAD_WEIGHTS_FILE), file_bytes).expect("write safetensors");

    (data_base, offsets_out)
}

fn small_config() -> JointHeadConfig {
    JointHeadConfig {
        hidden_size: 64,
        width: 32,
        routing_layers: 1,
        layers: 1,
        heads: 4,
        feedforward: 64,
    }
}

#[test]
fn config_validation_and_fast_structural_detection() {
    // Absent directory.
    let absent = TempDir::new("detect-absent");
    assert_eq!(
        detect_joint_head(absent.path()).unwrap(),
        JointHeadDetection::Absent
    );
    assert_eq!(joint_head_weights_size_bytes(absent.path()), None);

    // Incomplete: config only.
    let cfg_only = TempDir::new("detect-cfg-only");
    let cfg = small_config();
    fs::write(
        cfg_only.path().join(JOINT_HEAD_CONFIG_FILE),
        serde_json::to_string(&cfg).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        detect_joint_head(cfg_only.path()).unwrap(),
        JointHeadDetection::Incomplete(_)
    ));

    // Incomplete: weights only.
    let weights_only = TempDir::new("detect-weights-only");
    write_synthetic_joint_head(weights_only.path(), &cfg, 1, false);
    fs::remove_file(weights_only.path().join(JOINT_HEAD_CONFIG_FILE)).unwrap();
    assert!(matches!(
        detect_joint_head(weights_only.path()).unwrap(),
        JointHeadDetection::Incomplete(_)
    ));
    assert!(joint_head_weights_size_bytes(weights_only.path()).is_some_and(|n| n > 0));

    // Valid full Clef geometry (routing_layers = 2, layers = 4 -> 122 tensors).
    let full_cfg = JointHeadConfig {
        hidden_size: 4096,
        width: 1024,
        routing_layers: 2,
        layers: 4,
        heads: 16,
        feedforward: 4096,
    };
    assert_eq!(full_cfg.expected_tensors().len(), 122);
    assert!(full_cfg.validate().is_ok());
    assert!(full_cfg.validate_hidden_size(4096).is_ok());
    assert!(matches!(
        full_cfg.validate_hidden_size(5120),
        Err(JointSchemaError::InvalidConfig(_))
    ));

    // Valid synthetic directory detection.
    let valid = TempDir::new("detect-valid");
    write_synthetic_joint_head(valid.path(), &cfg, 2, false);
    assert_eq!(
        detect_joint_head(valid.path()).unwrap(),
        JointHeadDetection::Present(cfg)
    );

    // Corrupt config (non-divisible width/heads).
    let bad_cfg = JointHeadConfig { heads: 3, ..cfg };
    assert!(matches!(
        bad_cfg.validate(),
        Err(JointSchemaError::InvalidConfig(_))
    ));

    // Corrupt safetensors (truncated file).
    let corrupt = TempDir::new("detect-corrupt");
    write_synthetic_joint_head(corrupt.path(), &cfg, 3, false);
    let weights_path = corrupt.path().join(JOINT_HEAD_WEIGHTS_FILE);
    let mut bytes = fs::read(&weights_path).unwrap();
    bytes.truncate(bytes.len() - 10);
    fs::write(&weights_path, bytes).unwrap();
    assert!(matches!(
        detect_joint_head(corrupt.path()),
        Err(JointSchemaError::InvalidWeights(_))
    ));

    // Wrong dtype (F32 instead of BF16).
    let wrong_dtype = TempDir::new("detect-wrong-dtype");
    write_synthetic_joint_head(wrong_dtype.path(), &cfg, 4, false);
    let wd_path = wrong_dtype.path().join(JOINT_HEAD_WEIGHTS_FILE);
    let raw = fs::read(&wd_path).unwrap();
    let hdr_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    let mut hdr: Value = serde_json::from_slice(&raw[8..8 + hdr_len]).unwrap();
    hdr.as_object_mut()
        .unwrap()
        .get_mut("prior_logit_scale")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert("dtype".to_owned(), Value::String("F32".to_owned()));
    let new_hdr = serde_json::to_vec(&hdr).unwrap();
    let mut rebuilt = Vec::new();
    rebuilt.extend_from_slice(&(new_hdr.len() as u64).to_le_bytes());
    rebuilt.extend_from_slice(&new_hdr);
    rebuilt.extend_from_slice(&raw[8 + hdr_len..]);
    fs::write(&wd_path, rebuilt).unwrap();
    assert!(matches!(
        detect_joint_head(wrong_dtype.path()),
        Err(JointSchemaError::InvalidWeights(_))
    ));
}

#[test]
fn odd_offset_safetensors_torture_load_and_gpu_forward() {
    let dir = TempDir::new("odd-offset-torture");
    let cfg = small_config();
    let (data_base, offsets) = write_synthetic_joint_head(dir.path(), &cfg, 42, true);

    assert_eq!(
        data_base % 16,
        8,
        "torture test must place data_base % 16 == 8 (got {data_base})"
    );
    let mem_proj_off = offsets
        .iter()
        .find(|(name, _)| name == "memory_projection.weight")
        .expect("memory_projection.weight present")
        .1;
    assert_eq!(
        mem_proj_off % 4,
        2,
        "torture test must place 2-D BF16 matrix at offset % 4 == 2 (got {mem_proj_off})"
    );
    assert_eq!(
        (data_base + mem_proj_off) % 4,
        2,
        "absolute file offset must also be % 4 == 2"
    );

    assert_eq!(
        detect_joint_head(dir.path()).unwrap(),
        JointHeadDetection::Present(cfg)
    );

    let kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let Ok(device) = Device::open(&kernels) else {
        return;
    };

    let head = JointSchemaHead::open(&device, dir.path()).expect("aligned load from odd offsets");
    assert!(head.resident_bytes() > 0);

    // Run GPU forward on a short sequence to verify clean Metal execution with zero alignment faults.
    let seq_len = 24usize;
    let mut rng = DetRng::new(77);
    let hidden: Vec<f32> = (0..seq_len * cfg.hidden_size)
        .map(|_| rng.next_f32(0.5))
        .collect();
    let lexical: Vec<f32> = (0..5 * cfg.hidden_size)
        .map(|_| rng.next_f32(0.5))
        .collect();
    let mut hidden_buf = device.buffer(hidden.len() * 4).unwrap();
    hidden_buf.write_f32(&hidden).unwrap();
    let mut lexical_buf = device.buffer(lexical.len() * 4).unwrap();
    lexical_buf.write_f32(&lexical).unwrap();

    let questions = vec![
        EncodedQuestion {
            question_id: "q_noul".to_owned(),
            question_type: QuestionType::Noul,
            question_span: (10, 12),
            option_spans: vec![(12, 14), (14, 16)],
            option_ids: vec!["true".to_owned(), "false".to_owned()],
        },
        EncodedQuestion {
            question_id: "q_choice".to_owned(),
            question_type: QuestionType::Choice,
            question_span: (16, 18),
            option_spans: vec![(18, 19), (19, 20), (20, 22)],
            option_ids: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
        },
    ];

    let logits = head
        .forward_full(&device, &hidden_buf, seq_len, &lexical_buf, &questions)
        .expect("GPU forward after odd-offset aligned load");
    assert_eq!(logits.len(), 2);
    assert_eq!(logits[0].len(), 2);
    assert_eq!(logits[1].len(), 3);
    for q_logits in &logits {
        for &v in q_logits {
            assert!(v.is_finite(), "non-finite logit {v}");
        }
        let probs = logits_to_probabilities(q_logits);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "probabilities sum to {sum}");
    }
}

#[test]
fn render_encode_record_assets_truncation_and_question_edge_cases() {
    // 1. `render()` verbatim strings + nested recursive key sorting + UTF-8 (`ensure_ascii=False`).
    assert_eq!(
        render(&json!("plain \"quoted\"\nline")),
        "plain \"quoted\"\nline"
    );
    let nested = json!({
        "z": 1,
        "a": {
            "beta": [true, null, {"d": "你好", "c": "🚀"}],
            "alpha": 2.5
        }
    });
    assert_eq!(
        render(&nested),
        r#"{"a":{"alpha":2.5,"beta":[true,null,{"c":"🚀","d":"你好"}]},"z":1}"#
    );

    // Byte-level synthetic tokenizer: one token per UTF-8 byte (deterministic, reversible).
    let byte_tok = |s: &str| -> Result<Vec<u32>, &'static str> {
        Ok(s.as_bytes().iter().map(|&b| u32::from(b)).collect())
    };

    // 2. Single-pass longest-key-first `assets` substitution (`img10` before `img1`),
    // unreferenced assets prepended in sorted key order after positional `images`.
    let state = json!("Compare img10 vs img1 and img10!");
    let questions = vec![
        (
            "flag".to_owned(),
            QuestionSpec::Noul {
                instructions: None, // falls back to question_id "flag"
                criteria: Some(NoulCriteria {
                    when_true: Some(json!("Matches")),
                    when_false: None, // keeps default false description
                }),
            },
        ),
        (
            "route".to_owned(),
            QuestionSpec::Choice {
                instructions: Some(json!("Pick route")),
                criteria: vec![
                    ("zeta".to_owned(), json!("Last")),
                    ("alpha".to_owned(), json!("First")),
                    ("mid".to_owned(), Value::Null), // omits description key
                ],
            },
        ),
        (
            "quality".to_owned(),
            QuestionSpec::Score {
                instructions: Some(json!({"task": "rate", "scale": 3})),
                criteria: vec![json!("bad"), json!("ok"), json!("great")],
            },
        ),
    ];
    let images = vec![VisualPlaceholder {
        image_index: 0,
        tokens: vec![9000, 9001, 9002],
    }];
    let assets = vec![
        AssetPlaceholder {
            key: "img1".to_owned(),
            placeholder: VisualPlaceholder {
                image_index: 1,
                tokens: vec![1001, 1002],
            },
        },
        AssetPlaceholder {
            key: "img10".to_owned(),
            placeholder: VisualPlaceholder {
                image_index: 2,
                tokens: vec![2001, 2002, 2003, 2004],
            },
        },
        AssetPlaceholder {
            key: "unused_z".to_owned(),
            placeholder: VisualPlaceholder {
                image_index: 3,
                tokens: vec![3001, 3002],
            },
        },
        AssetPlaceholder {
            key: "unused_a".to_owned(),
            placeholder: VisualPlaceholder {
                image_index: 4,
                tokens: vec![4001, 4002],
            },
        },
    ];

    let encoded = encode_record(
        &RecordInput {
            state: &state,
            questions: &questions,
            assets: &assets,
            images: &images,
            max_length: 4096,
            max_state_tokens: None,
        },
        byte_tok,
    )
    .expect("encode_record succeeds");

    // Verify visual spans order:
    // prefix media: image 0 (positional), then image 4 ("unused_a"), then image 3 ("unused_z")
    // inline state: image 2 ("img10"), image 1 ("img1"), image 2 ("img10")
    let span_images: Vec<usize> = encoded.visual_spans.iter().map(|s| s.image_index).collect();
    assert_eq!(span_images, vec![0, 4, 3, 2, 1, 2]);
    for span in &encoded.visual_spans {
        assert!(
            span.end <= encoded.schema_offset,
            "visual span {span:?} must end at or before schema_offset {}",
            encoded.schema_offset
        );
    }
    // Verify `img10` did NOT leave a stray `'0'` byte after `img1`.
    let state_tokens = &encoded.input_ids[encoded.visual_spans[2].end + 1..encoded.schema_offset];
    assert_eq!(
        state_tokens,
        &[
            b'C' as u32,
            b'o' as u32,
            b'm' as u32,
            b'p' as u32,
            b'a' as u32,
            b'r' as u32,
            b'e' as u32,
            b' ' as u32,
            2001,
            2002,
            2003,
            2004,
            b' ' as u32,
            b'v' as u32,
            b's' as u32,
            b' ' as u32,
            1001,
            1002,
            b' ' as u32,
            b'a' as u32,
            b'n' as u32,
            b'd' as u32,
            b' ' as u32,
            2001,
            2002,
            2003,
            2004,
            b'!' as u32,
        ]
    );

    // Verify question ordering & choice lexicographical sorting & score `"0".."2"`.
    assert_eq!(encoded.questions[0].option_ids, vec!["true", "false"]);
    assert_eq!(
        encoded.questions[1].option_ids,
        vec!["alpha", "mid", "zeta"]
    );
    assert_eq!(encoded.questions[2].option_ids, vec!["0", "1", "2"]);

    // Verify `mid` option omitted `"description"` because its criteria was `Value::Null`.
    let mid_span = encoded.questions[1].option_spans[1];
    let mid_text: String = encoded.input_ids[mid_span.0..mid_span.1]
        .iter()
        .map(|&b| b as u8 as char)
        .collect();
    assert_eq!(mid_text, r#"{"option_id":"mid"}"#);

    // 3. Atomic visual-span truncation: cutting inside the first inline `img10` drops it cleanly!
    // "Compare " = 8 bytes; `img10` occupies state indices [8..12). Budget = 10 cuts inside [8..12) -> must drop to 8!
    let truncated = encode_record(
        &RecordInput {
            state: &state,
            questions: &questions,
            assets: &assets,
            images: &images,
            max_length: 4096,
            max_state_tokens: Some(10),
        },
        byte_tok,
    )
    .expect("atomic truncation succeeds");
    // Only the 3 prefix visual spans survive; the partially-cut inline `img10` is dropped completely.
    assert_eq!(
        truncated
            .visual_spans
            .iter()
            .map(|s| s.image_index)
            .collect::<Vec<_>>(),
        vec![0, 4, 3]
    );
    let prefix_media_end = truncated.visual_spans[2].end + 1; // +1 for "\n"
    let truncated_state = &truncated.input_ids[prefix_media_end..truncated.schema_offset];
    assert_eq!(truncated_state.len(), 8);
    assert!(!truncated_state.contains(&2001));

    // 4. Fixed prompt exceeding `max_length` returns `PromptTooLong`.
    let too_short = encode_record(
        &RecordInput {
            state: &state,
            questions: &questions,
            assets: &assets,
            images: &images,
            max_length: 10,
            max_state_tokens: None,
        },
        byte_tok,
    );
    assert!(matches!(
        too_short,
        Err(JointSchemaError::PromptTooLong { .. })
    ));

    // 5. Choice & score cardinality validation.
    let empty_choice = vec![(
        "c".to_owned(),
        QuestionSpec::Choice {
            instructions: None,
            criteria: vec![],
        },
    )];
    assert!(matches!(
        encode_record(
            &RecordInput {
                state: &json!("x"),
                questions: &empty_choice,
                assets: &[],
                images: &[],
                max_length: 4096,
                max_state_tokens: None,
            },
            byte_tok
        ),
        Err(JointSchemaError::InvalidRequest(_))
    ));

    let too_many_choice = vec![(
        "c".to_owned(),
        QuestionSpec::Choice {
            instructions: None,
            criteria: (0..256).map(|i| (format!("k{i:03}"), json!(i))).collect(),
        },
    )];
    assert!(matches!(
        encode_record(
            &RecordInput {
                state: &json!("x"),
                questions: &too_many_choice,
                assets: &[],
                images: &[],
                max_length: 4096,
                max_state_tokens: None,
            },
            byte_tok
        ),
        Err(JointSchemaError::InvalidRequest(_))
    ));

    let bad_score = vec![(
        "s".to_owned(),
        QuestionSpec::Score {
            instructions: None,
            criteria: vec![json!("only_one")],
        },
    )];
    assert!(matches!(
        encode_record(
            &RecordInput {
                state: &json!("x"),
                questions: &bad_score,
                assets: &[],
                images: &[],
                max_length: 4096,
                max_state_tokens: None,
            },
            byte_tok
        ),
        Err(JointSchemaError::InvalidRequest(_))
    ));

    // 6. Softmax numerical stability on extreme logits.
    let probs = logits_to_probabilities(&[1000.0, 999.0, -1000.0]);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
    assert!(probs[0] > 0.73 && probs[0] < 0.74);

    // Verify `VisualSpan` invariants explicitly.
    let _: VisualSpan = encoded.visual_spans[0];
}

/// Live PyTorch BF16 oracle parity test running the exact upstream
/// `JointSchemaHead` architecture (`joint_schema_model.py`) in `torch.bfloat16`
/// across `T = 1280 > 1024`, mixed `noul`/`choice`/`score` questions (`total_options = 36`
/// exercising both `rows >= 32` TensorOps and `rows < 32` paths), verifying:
/// - `100.0%` argmax agreement
/// - `max_abs_prob_err <= 1e-3`
/// - `max_abs_logit_err <= 1e-2`
/// - cold (`forward_full`) vs cached-prefix (`project_hidden_slice_to_memory` + `forward_with_memory`) `<= 1e-4`
/// - Apple10 (`Auto`) vs forced Apple8 (`ForceTileFallback`) parity `<= 1e-3`
#[test]
fn live_pytorch_bf16_oracle_parity_cold_warm_and_apple8_fallback() {
    let dir = TempDir::new("pytorch-bf16-oracle");
    let script_path = dir.path().join("oracle.py");
    let oracle_script = r#"
import json
import math
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional


def save_bf16_safetensors(state_dict: dict[str, torch.Tensor], path: Path) -> None:
    header = {}
    chunks = []
    offset = 0
    for name, tensor in state_dict.items():
        t = tensor.detach().contiguous().cpu().to(torch.bfloat16)
        raw = bytes(t.untyped_storage())[: t.numel() * 2]
        end = offset + len(raw)
        header[name] = {
            "dtype": "BF16",
            "shape": list(t.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


class EvidenceRoutingLayer(torch.nn.Module):
    def __init__(self, width: int, heads: int, feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.query_norm = torch.nn.LayerNorm(width)
        self.memory_norm = torch.nn.LayerNorm(width)
        self.attention = torch.nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_dropout = torch.nn.Dropout(dropout)
        self.feedforward_norm = torch.nn.LayerNorm(width)
        self.feedforward = torch.nn.Sequential(
            torch.nn.Linear(width, feedforward),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(feedforward, width),
            torch.nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        normalized_queries = self.query_norm(queries)
        routed, _ = self.attention(
            normalized_queries,
            self.memory_norm(memory),
            self.memory_norm(memory),
            need_weights=False,
        )
        queries = queries + self.attention_dropout(routed)
        return queries + self.feedforward(self.feedforward_norm(queries))


class JointSchemaHead(torch.nn.Module):
    def __init__(self, hidden_size: int, width: int, routing_layers: int, layers: int, heads: int, feedforward: int) -> None:
        super().__init__()
        self.hidden_norm = torch.nn.LayerNorm(hidden_size)
        self.memory_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.question_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.option_question_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.global_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.option_context_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.option_lexical_projection = torch.nn.Linear(hidden_size, width, bias=False)
        self.type_embedding = torch.nn.Embedding(3, width)
        self.evidence_layers = torch.nn.ModuleList(
            [EvidenceRoutingLayer(width=width, heads=heads, feedforward=feedforward, dropout=0.0) for _ in range(routing_layers)]
        )
        self.option_summary_norm = torch.nn.LayerNorm(width)
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.TransformerDecoderLayer(
                    d_model=width,
                    nhead=heads,
                    dim_feedforward=feedforward,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.field_norm = torch.nn.LayerNorm(width)
        self.option_norm = torch.nn.LayerNorm(width)
        self.residual_scorer = torch.nn.Sequential(
            torch.nn.Linear(width * 4, width),
            torch.nn.GELU(),
            torch.nn.Dropout(0.0),
            torch.nn.Linear(width, 1),
        )
        self.prior_logit_scale = torch.nn.Parameter(torch.zeros(()))
        self.joint_logit_scale = torch.nn.Parameter(torch.zeros(()))
        self.residual_gate = torch.nn.Parameter(torch.zeros(()))

    @staticmethod
    def _mean_span(values: torch.Tensor, span: tuple[int, int]) -> torch.Tensor:
        start, end = span
        return values[start:end].mean(dim=0)

    def forward(self, hidden_states, questions, lexical_options):
        normalized_hidden = self.hidden_norm(hidden_states)
        sequence_hidden = normalized_hidden[0]
        memory = self.memory_projection(sequence_hidden).unsqueeze(0)
        global_vector = sequence_hidden[-1]
        question_vectors = torch.stack([self._mean_span(sequence_hidden, q["question_span"]) for q in questions])
        type_ids = torch.tensor([q["question_type"] for q in questions], device=hidden_states.device)
        option_contexts = []
        option_counts = []
        for q in questions:
            option_contexts.append(torch.stack([self._mean_span(sequence_hidden, span) for span in q["option_spans"]]))
            option_counts.append(len(q["option_spans"]))

        option_queries = []
        for qi, (ctx, lex) in enumerate(zip(option_contexts, lexical_options)):
            option_queries.append(
                self.option_context_projection(ctx)
                + self.option_lexical_projection(lex)
                + self.option_question_projection(question_vectors[qi]).unsqueeze(0)
            )
        routed_options = torch.cat(option_queries, dim=0).unsqueeze(0)
        for layer in self.evidence_layers:
            routed_options = layer(routed_options, memory)
        routed_options = routed_options[0]
        split_options = list(torch.split(routed_options, option_counts, dim=0))

        base_fields = self.question_projection(question_vectors)
        option_summaries = []
        for field, options in zip(base_fields, split_options):
            routing_weights = torch.softmax(
                torch.matmul(options, field) / math.sqrt(options.shape[-1]),
                dim=0,
            )
            option_summaries.append(torch.sum(routing_weights.unsqueeze(-1) * options, dim=0))
        fields = (
            base_fields
            + self.option_summary_norm(torch.stack(option_summaries))
            + self.global_projection(global_vector).unsqueeze(0)
            + self.type_embedding(type_ids)
        ).unsqueeze(0)
        for layer in self.layers:
            fields = layer(fields, memory)
        fields = self.field_norm(fields[0])

        record_logits = []
        for qi, (field, lex, routed) in enumerate(zip(fields, lexical_options, split_options)):
            anchor = functional.normalize(question_vectors[qi] + global_vector, dim=-1)
            lexical_anchor = functional.normalize(lex, dim=-1)
            prior_scale = self.prior_logit_scale.clamp(max=math.log(100.0)).exp()
            prior = prior_scale * torch.matmul(lexical_anchor, anchor)
            options = self.option_norm(routed)
            repeated_field = field.unsqueeze(0).expand_as(options)
            cosine = functional.cosine_similarity(repeated_field, options, dim=-1)
            features = torch.cat(
                [repeated_field, options, repeated_field * options, torch.abs(repeated_field - options)],
                dim=-1,
            )
            residual = self.residual_scorer(features).squeeze(-1)
            joint_scale = self.joint_logit_scale.clamp(max=math.log(100.0)).exp()
            joint = joint_scale * cosine + residual
            record_logits.append(prior + torch.sigmoid(self.residual_gate) * joint)
        return record_logits


out_dir = Path(sys.argv[1])
torch.manual_seed(20261217)

config = {
    "hidden_size": 512,
    "width": 256,
    "routing_layers": 2,
    "layers": 4,
    "heads": 4,
    "feedforward": 512,
}
(out_dir / "joint_head_config.json").write_text(json.dumps(config, indent=2))

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
head = JointSchemaHead(**config).eval()
head_bf16 = head.to(device=dev, dtype=torch.bfloat16)
save_bf16_safetensors(head_bf16.state_dict(), out_dir / "joint_head.safetensors")

seq_len = 1280
schema_offset = 1088
# 8 mixed questions with 36 total options (>= 32 so Apple10 TensorOps engages on options AND memory!).
question_specs = [
    ("q0_noul", 0, 2),
    ("q1_choice", 1, 6),
    ("q2_score", 2, 5),
    ("q3_choice", 1, 7),
    ("q4_noul", 0, 2),
    ("q5_score", 2, 4),
    ("q6_choice", 1, 6),
    ("q7_score", 2, 4),
]
questions = []
cursor = schema_offset
for qid, qtype, n_opts in question_specs:
    q_span = (cursor, cursor + 3)
    cursor += 3
    opt_spans = []
    for _ in range(n_opts):
        opt_spans.append((cursor, cursor + 4))
        cursor += 4
    questions.append({"question_id": qid, "question_type": qtype, "question_span": q_span, "option_spans": opt_spans})
assert cursor < seq_len - 1, f"cursor {cursor} >= {seq_len - 1}"

hidden_bf16 = (torch.randn(1, seq_len, config["hidden_size"]) * 0.5).to(torch.bfloat16)
total_options = sum(n for _, _, n in question_specs)
lexical_flat_bf16 = (torch.randn(total_options, config["hidden_size"]) * 0.5).to(torch.bfloat16)

# Also cross-check Python `render()` semantics for Rust parity verification.
render_probe = {
    "z": 1,
    "a": {"beta": [True, None, {"d": "你好", "c": "🚀"}], "alpha": 2.5},
}
python_rendered = json.dumps(render_probe, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

lexical_split = []
offset = 0
for _, _, n_opts in question_specs:
    lexical_split.append(lexical_flat_bf16[offset : offset + n_opts])
    offset += n_opts

with torch.inference_mode():
    logits_list = head_bf16(
        hidden_bf16.to(dev),
        questions,
        [t.to(dev) for t in lexical_split],
    )
    head_f32_from_bf16 = JointSchemaHead(**config).eval().to(dev)
    head_f32_from_bf16.load_state_dict({k: v.float() for k, v in head_bf16.state_dict().items()}, strict=True)
    logits_f32_ref = head_f32_from_bf16(
        hidden_bf16.to(dev).float(),
        questions,
        [t.to(dev).float() for t in lexical_split],
    )

# Save exact inputs as raw FP32 little-endian binaries so Rust reads identical BF16-rounded values.
hidden_f32_bytes = bytes(hidden_bf16[0].float().contiguous().untyped_storage())
lexical_f32_bytes = bytes(lexical_flat_bf16.float().contiguous().untyped_storage())
(out_dir / "hidden_f32.bin").write_bytes(hidden_f32_bytes)
(out_dir / "lexical_f32.bin").write_bytes(lexical_f32_bytes)

oracle_logits = [t.float().cpu().tolist() for t in logits_list]
oracle_probs = [t.float().softmax(-1).cpu().tolist() for t in logits_list]
oracle_f32_logits = [t.float().cpu().tolist() for t in logits_f32_ref]
oracle_f32_probs = [t.float().softmax(-1).cpu().tolist() for t in logits_f32_ref]

meta = {
    "seq_len": seq_len,
    "schema_offset": schema_offset,
    "questions": questions,
    "oracle_logits": oracle_logits,
    "oracle_probs": oracle_probs,
    "oracle_f32_logits": oracle_f32_logits,
    "oracle_f32_probs": oracle_f32_probs,
    "python_rendered": python_rendered,
}
(out_dir / "oracle.json").write_text(json.dumps(meta))
"#;
    fs::write(&script_path, oracle_script).expect("write oracle script");

    let output = match Command::new("uv")
        .args([
            "run",
            "--with",
            "torch",
            "python",
            script_path.to_str().unwrap(),
            dir.path().to_str().unwrap(),
        ])
        .output()
    {
        Ok(output) => output,
        Err(err) => {
            eprintln!("skipping live PyTorch BF16 oracle parity test: uv unavailable ({err})");
            return;
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let lower = stderr.to_ascii_lowercase();
        let has_python_traceback = stderr.contains("Traceback (most recent call last):");
        let uv_bootstrap_unavailable = !has_python_traceback
            && (lower.contains("error: failed to fetch")
                || lower.contains("error: failed to download")
                || lower.contains("error: no interpreter found")
                || lower.contains("failed to resolve")
                || lower.contains("dns error")
                || lower.contains("failed to connect")
                || lower.contains("offline mode"));
        let torch_missing = lower.contains("modulenotfounderror: no module named 'torch'");
        if uv_bootstrap_unavailable || torch_missing {
            eprintln!(
                "skipping live PyTorch BF16 oracle parity test: uv/torch environment unavailable:\n{stderr}"
            );
            return;
        }
        panic!(
            "PyTorch BF16 oracle script failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            stderr
        );
    }

    let meta: Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join("oracle.json")).unwrap()).unwrap();
    // Cross-check Rust `render()` byte-for-byte against Python `json.dumps(..., sort_keys=True)`.
    let rust_rendered = render(&json!({
        "z": 1,
        "a": {"beta": [true, null, {"d": "你好", "c": "🚀"}], "alpha": 2.5}
    }));
    assert_eq!(
        rust_rendered,
        meta["python_rendered"].as_str().unwrap(),
        "Rust render() must match Python json.dumps(..., ensure_ascii=False, separators=(',',':'), sort_keys=True) byte-for-byte"
    );
    let seq_len = meta["seq_len"].as_u64().unwrap() as usize;
    let schema_offset = meta["schema_offset"].as_u64().unwrap() as usize;
    let questions: Vec<EncodedQuestion> = meta["questions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| {
            let qtype = match q["question_type"].as_u64().unwrap() {
                0 => QuestionType::Noul,
                1 => QuestionType::Choice,
                2 => QuestionType::Score,
                other => panic!("unexpected type {other}"),
            };
            let qspan = q["question_span"].as_array().unwrap();
            let opt_spans: Vec<(usize, usize)> = q["option_spans"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    let a = s.as_array().unwrap();
                    (
                        a[0].as_u64().unwrap() as usize,
                        a[1].as_u64().unwrap() as usize,
                    )
                })
                .collect();
            let opt_ids = (0..opt_spans.len()).map(|i| i.to_string()).collect();
            EncodedQuestion {
                question_id: q["question_id"].as_str().unwrap().to_owned(),
                question_type: qtype,
                question_span: (
                    qspan[0].as_u64().unwrap() as usize,
                    qspan[1].as_u64().unwrap() as usize,
                ),
                option_spans: opt_spans,
                option_ids: opt_ids,
            }
        })
        .collect();

    let oracle_logits: Vec<Vec<f32>> = meta["oracle_logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    let oracle_probs: Vec<Vec<f64>> = meta["oracle_probs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect();

    let kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let device = match Device::open(&kernels) {
        Ok(device) => device,
        Err(err) => {
            eprintln!(
                "skipping live PyTorch BF16 oracle parity test: Metal device unavailable ({err})"
            );
            return;
        }
    };
    let mut head = JointSchemaHead::open(&device, dir.path()).expect("load JointSchemaHead");
    let cfg = *head.config();

    let hidden_bytes = fs::read(dir.path().join("hidden_f32.bin")).unwrap();
    let lexical_bytes = fs::read(dir.path().join("lexical_f32.bin")).unwrap();
    let hidden_buf = device.buffer_from_bytes(&hidden_bytes).unwrap();
    let lexical_buf = device.buffer_from_bytes(&lexical_bytes).unwrap();

    // 1. Cold full forward (Apple10 Auto).
    let cold_logits = head
        .forward_full(&device, &hidden_buf, seq_len, &lexical_buf, &questions)
        .expect("cold forward_full");
    let cold_logits_repeat = head
        .forward_full(&device, &hidden_buf, seq_len, &lexical_buf, &questions)
        .expect("cold forward_full repeat");
    let cold_repeat_diff = max_nested_diff(&cold_logits, &cold_logits_repeat);
    let cold_mem = device.buffer(seq_len * head.memory_row_bytes()).unwrap();
    head.project_hidden_to_memory(&device, &hidden_buf, seq_len, &cold_mem, 0)
        .unwrap();

    let mut max_abs_logit_err = 0.0_f32;
    let mut max_abs_prob_err = 0.0_f64;
    let mut argmax_matches = 0usize;

    for (qi, (got, expected)) in cold_logits.iter().zip(oracle_logits.iter()).enumerate() {
        assert_eq!(got.len(), expected.len());
        let got_probs = logits_to_probabilities(got);
        let exp_probs = &oracle_probs[qi];
        for (&g, &e) in got.iter().zip(expected.iter()) {
            max_abs_logit_err = max_abs_logit_err.max((g - e).abs());
        }
        for (&gp, &ep) in got_probs.iter().zip(exp_probs.iter()) {
            max_abs_prob_err = max_abs_prob_err.max((gp - ep).abs());
        }
        let got_arg = argmax(got);
        let exp_arg = argmax(expected);
        if got_arg == exp_arg {
            argmax_matches += 1;
        }
    }

    // 2. Warm cached-prefix forward: project [0..1024] + [1024..1280] separately,
    // pass only [schema_offset..1280] tail to `forward_with_memory`.
    let memory_bf16 = device.buffer(seq_len * head.memory_row_bytes()).unwrap();
    let prefix_split = 1024usize;
    head.project_hidden_slice_to_memory(&device, &hidden_buf, 0, prefix_split, &memory_bf16, 0)
        .expect("project cached prefix");
    head.project_hidden_slice_to_memory(
        &device,
        &hidden_buf,
        prefix_split,
        seq_len - prefix_split,
        &memory_bf16,
        prefix_split,
    )
    .expect("project suffix chunk");

    let tail_rows = seq_len - schema_offset;
    let tail_view = device
        .buffer_view(
            &hidden_buf,
            schema_offset * cfg.hidden_size * 4,
            tail_rows * cfg.hidden_size * 4,
        )
        .unwrap();
    let warm_logits = head
        .forward_with_memory(
            &device,
            &memory_bf16,
            seq_len,
            &tail_view,
            schema_offset,
            tail_rows,
            &lexical_buf,
            &questions,
        )
        .expect("warm forward_with_memory");

    let cold_vs_warm_logit_diff = max_nested_diff(&cold_logits, &warm_logits);
    let mem_byte_diffs = cold_mem
        .read_bytes()
        .iter()
        .zip(memory_bf16.read_bytes().iter())
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("DETERMINISM CHECK: cold_repeat_diff={cold_repeat_diff:.6e}, mem_byte_diffs={mem_byte_diffs}");

    // 3. Forced Apple8 (Metal 3.1 portable MMA/tile) parity vs Apple10 Auto AND vs PyTorch oracle.
    head.set_dispatch_mode(DispatchMode::ForceTileFallback);
    let apple8_logits = head
        .forward_full(&device, &hidden_buf, seq_len, &lexical_buf, &questions)
        .expect("Apple8 fallback forward_full");
    let apple10_vs_apple8_diff = max_nested_diff(&cold_logits, &apple8_logits);
    let apple8_vs_oracle_logit_err = max_nested_diff(&apple8_logits, &oracle_logits);

    let oracle_f32_logits: Vec<Vec<f32>> = meta["oracle_f32_logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    let bf16_vs_f32_oracle_diff = max_nested_diff(&oracle_logits, &oracle_f32_logits);
    let genie_vs_f32_oracle_diff = max_nested_diff(&cold_logits, &oracle_f32_logits);
    let mut genie_vs_f32_prob_err = 0.0_f64;
    for (qi, got) in cold_logits.iter().enumerate() {
        let gp = logits_to_probabilities(got);
        let ep = logits_to_probabilities(&oracle_f32_logits[qi]);
        for (a, b) in gp.iter().zip(ep.iter()) {
            genie_vs_f32_prob_err = genie_vs_f32_prob_err.max((a - b).abs());
        }
    }

    eprintln!(
        "PyTorch oracle diagnostics: genie_vs_f32_logit={genie_vs_f32_oracle_diff:.6e}, \
         genie_vs_f32_prob={genie_vs_f32_prob_err:.6e}, \
         pytorch_bf16_vs_pytorch_f32_logit={bf16_vs_f32_oracle_diff:.6e}"
    );
    eprintln!(
        "PyTorch BF16 oracle parity (T={seq_len}, Q={}, O=36): argmax={argmax_matches}/{}, \
         max_abs_prob_err={max_abs_prob_err:.6e}, max_abs_logit_err={max_abs_logit_err:.6e}, \
         cold_vs_warm_logit_diff={cold_vs_warm_logit_diff:.6e}, \
         apple10_vs_apple8_diff={apple10_vs_apple8_diff:.6e}, \
         apple8_vs_oracle_logit_err={apple8_vs_oracle_logit_err:.6e}",
        questions.len(),
        questions.len()
    );

    assert_eq!(
        mem_byte_diffs, 0,
        "cold and warm chunked memory_bf16 must be bit-identical (got {mem_byte_diffs} differing bytes)"
    );
    assert_eq!(
        cold_repeat_diff, 0.0,
        "repeated cold forward_full must be bit-deterministic (got {cold_repeat_diff})"
    );
    assert_eq!(
        argmax_matches,
        questions.len(),
        "expected 100.0% argmax agreement against PyTorch BF16 oracle"
    );
    assert!(
        max_abs_prob_err <= 1e-3,
        "max_abs_prob_err {max_abs_prob_err} > 1e-3"
    );
    assert!(
        max_abs_logit_err <= 1e-2,
        "max_abs_logit_err {max_abs_logit_err} > 1e-2"
    );
    assert!(
        cold_vs_warm_logit_diff <= 1e-4,
        "cold_vs_warm_logit_diff {cold_vs_warm_logit_diff} > 1e-4"
    );
    assert!(
        apple10_vs_apple8_diff <= 1e-3,
        "apple10_vs_apple8_diff {apple10_vs_apple8_diff} > 1e-3"
    );
    assert!(
        genie_vs_f32_oracle_diff <= 1e-3,
        "genie_vs_f32_oracle_diff {genie_vs_f32_oracle_diff} > 1e-3"
    );
    assert!(
        genie_vs_f32_prob_err <= 2e-4,
        "genie_vs_f32_prob_err {genie_vs_f32_prob_err} > 2e-4"
    );
    let mut apple8_max_prob_err = 0.0_f64;
    for (qi, got) in apple8_logits.iter().enumerate() {
        assert_eq!(
            argmax(got),
            argmax(&oracle_logits[qi]),
            "Apple8 fallback argmax mismatch on question {qi}"
        );
        let gp = logits_to_probabilities(got);
        for (&a, &b) in gp.iter().zip(oracle_probs[qi].iter()) {
            apple8_max_prob_err = apple8_max_prob_err.max((a - b).abs());
        }
    }
    assert!(
        apple8_max_prob_err <= 1e-3,
        "apple8_max_prob_err {apple8_max_prob_err} > 1e-3"
    );
    assert!(
        apple8_vs_oracle_logit_err <= 1e-2,
        "apple8_vs_oracle_logit_err {apple8_vs_oracle_logit_err} > 1e-2"
    );
}

#[test]
fn end_to_end_qwen3_5_fixture_q4_post_norm_lm_head_gather_and_joint_head() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qwen3_5/tests/data/fixture-q4");
    if !fixture.join("config.json").exists() {
        return;
    }

    let extra_kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let options = qwen3_5::model::OpenOptions::new(256)
        .with_extra_kernels(&extra_kernels)
        .with_skip_lm_head_repack(true);
    let Ok(mut model) = qwen3_5::Model::open_with_options(&fixture, options) else {
        return;
    };

    let hidden_size = model.config().hidden_size;
    let vocab_size = model.config().vocab_size;

    let head_dir = TempDir::new("qwen35-fixture-head");
    let head_cfg = JointHeadConfig {
        hidden_size,
        width: 64,
        routing_layers: 2,
        layers: 2,
        heads: 4,
        feedforward: 128,
    };
    write_synthetic_joint_head(head_dir.path(), &head_cfg, 99, true);
    let head =
        JointSchemaHead::open(model.device(), head_dir.path()).expect("open head on model device");
    head.config().validate_hidden_size(hidden_size).unwrap();

    // Encode a synthetic decision record using deterministic token IDs in fixture's vocab range.
    let state = json!({"status": "ok", "count": 42});
    let questions = vec![
        (
            "is_ok".to_owned(),
            QuestionSpec::Noul {
                instructions: Some(json!("Is status ok?")),
                criteria: None,
            },
        ),
        (
            "bucket".to_owned(),
            QuestionSpec::Choice {
                instructions: Some(json!("Pick bucket")),
                criteria: vec![
                    ("high".to_owned(), json!("High")),
                    ("low".to_owned(), json!("Low")),
                ],
            },
        ),
    ];
    let fixture_tok = |text: &str| -> Result<Vec<u32>, &'static str> {
        let mut out = Vec::new();
        for chunk in text.as_bytes().chunks(8) {
            let sum: usize = chunk.iter().map(|&b| usize::from(b)).sum();
            out.push(((sum % (vocab_size.saturating_sub(2).max(1))) + 1) as u32);
        }
        if out.is_empty() && !text.is_empty() {
            out.push(1);
        }
        Ok(out)
    };

    let encoded = encode_record(
        &RecordInput {
            state: &state,
            questions: &questions,
            assets: &[],
            images: &[],
            max_length: 256,
            max_state_tokens: None,
        },
        fixture_tok,
    )
    .expect("encode_record");
    let total_seq_len = encoded.input_ids.len();
    assert!(total_seq_len <= 256);

    // 1. Run `forward_block_post_norm` (zero lm_head matmul!).
    let hidden_buf = model
        .device()
        .buffer(total_seq_len * hidden_size * 4)
        .unwrap();
    model
        .forward_block_post_norm(&encoded.input_ids, &hidden_buf, 0)
        .expect("forward_block_post_norm");

    // 2. Gather lexical option embeddings via `encode_lm_head_gather` (zero lm_head matmul!).
    let (opt_token_ids, opt_counts) =
        collect_option_token_ids(&encoded.input_ids, &encoded.questions).unwrap();
    let mut tok_buf = model.device().buffer(opt_token_ids.len() * 4).unwrap();
    tok_buf.write_u32(&opt_token_ids).unwrap();
    let gathered_buf = model
        .device()
        .buffer(opt_token_ids.len() * hidden_size * 4)
        .unwrap();
    {
        let encoder = model.device().encode().unwrap();
        model
            .encode_lm_head_gather(&encoder, &tok_buf, &gathered_buf, opt_token_ids.len())
            .expect("encode_lm_head_gather");
        encoder.finish().unwrap();
    }
    let lexical_buf =
        pool_lexical_option_embeddings(model.device(), &gathered_buf, &opt_counts, hidden_size)
            .expect("pool_lexical_option_embeddings");

    // 3. Compare cold `forward_full` vs 3-track split `project_hidden_slice_to_memory` + `forward_with_memory`.
    let cold_logits = head
        .forward_full(
            model.device(),
            &hidden_buf,
            total_seq_len,
            &lexical_buf,
            &encoded.questions,
        )
        .expect("cold forward_full");

    let memory_bf16 = model
        .device()
        .buffer(total_seq_len * head.memory_row_bytes())
        .unwrap();
    let split = encoded.schema_offset;
    head.project_hidden_slice_to_memory(model.device(), &hidden_buf, 0, split, &memory_bf16, 0)
        .unwrap();
    head.project_hidden_slice_to_memory(
        model.device(),
        &hidden_buf,
        split,
        total_seq_len - split,
        &memory_bf16,
        split,
    )
    .unwrap();
    let tail_rows = total_seq_len - split;
    let tail_view = model
        .device()
        .buffer_view(
            &hidden_buf,
            split * hidden_size * 4,
            tail_rows * hidden_size * 4,
        )
        .unwrap();
    let warm_logits = head
        .forward_with_memory(
            model.device(),
            &memory_bf16,
            total_seq_len,
            &tail_view,
            split,
            tail_rows,
            &lexical_buf,
            &encoded.questions,
        )
        .expect("warm forward_with_memory");

    let diff = max_nested_diff(&cold_logits, &warm_logits);
    assert!(
        diff <= 1e-4,
        "fixture-q4 cold vs warm memory logit diff {diff} > 1e-4"
    );
    for q_logits in &cold_logits {
        let probs = logits_to_probabilities(q_logits);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
}

/// Real-checkpoint full-model PyTorch BF16 oracle parity gate (`#[ignore]` unless
/// `CLEF_FLASH_MODEL_DIR` points at a `Cloudflare/clef-flash` checkpoint).
///
/// Compares full Genie `qwen3_5::Model` + `JointSchemaHead` against upstream
/// `joint_schema_model.py:load_release_model` across text, `T > 1024` multi-chunk
/// JSON, and mixed `noul`/`choice`/`score` primitives (asserting `100.0%` argmax,
/// `max_abs_prob_err <= 1e-3`, `max_abs_logit_err <= 1e-2`).
#[test]
#[ignore = "requires CLEF_FLASH_MODEL_DIR pointing to a Cloudflare/clef-flash checkpoint"]
fn real_checkpoint_full_model_pytorch_bf16_oracle_parity() {
    let model_dir = PathBuf::from(
        std::env::var("CLEF_FLASH_MODEL_DIR")
            .expect("set CLEF_FLASH_MODEL_DIR to run real-checkpoint parity"),
    );
    assert!(
        matches!(
            detect_joint_head(&model_dir).unwrap(),
            JointHeadDetection::Present(_)
        ),
        "{} does not contain a valid JointSchemaHead",
        model_dir.display()
    );

    let extra_kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let options = qwen3_5::model::OpenOptions::new(4096)
        .with_extra_kernels(&extra_kernels)
        .with_skip_lm_head_repack(true);
    let mut model =
        qwen3_5::Model::open_with_options(&model_dir, options).expect("open Clef backbone");
    let tokenizer_json =
        fs::read_to_string(model_dir.join("tokenizer.json")).expect("read Clef tokenizer.json");
    let tokenizer = qwen3_5::Tokenizer::from_json(&tokenizer_json).expect("open Clef tokenizer");
    let head =
        JointSchemaHead::open(model.device(), &model_dir).expect("open Clef JointSchemaHead");
    let hidden_size = model.config().hidden_size;
    head.config().validate_hidden_size(hidden_size).unwrap();

    // Build two deterministic test cases: short text + `T > 1024` multi-chunk JSON.
    let long_items: Vec<Value> = (0..120)
        .map(|i| {
            json!({
                "event_id": i,
                "service": format!("gateway-shard-{}", i % 7),
                "latency_ms": 12 + (i * 19) % 450,
                "status": if i % 11 == 0 { "timeout" } else { "ok" }
            })
        })
        .collect();
    let cases = vec![
        (
            "short_text",
            json!("User asks to refund order #9912 because the parcel arrived damaged."),
        ),
        (
            "long_json_t_gt_1024",
            json!({"incident": "elevated_timeouts", "events": long_items}),
        ),
    ];

    let questions_spec = vec![
        (
            "urgent".to_owned(),
            QuestionSpec::Noul {
                instructions: Some(json!("Does this require immediate escalation?")),
                criteria: None,
            },
        ),
        (
            "queue".to_owned(),
            QuestionSpec::Choice {
                instructions: Some(json!("Select the handling queue.")),
                criteria: vec![
                    ("billing".to_owned(), json!("Billing and refunds")),
                    ("infra".to_owned(), json!("Infrastructure reliability")),
                    ("general".to_owned(), json!("General support")),
                ],
            },
        ),
        (
            "severity".to_owned(),
            QuestionSpec::Score {
                instructions: Some(json!("Rate severity from 0 to 3.")),
                criteria: vec![
                    json!("Low"),
                    json!("Moderate"),
                    json!("High"),
                    json!("Critical"),
                ],
            },
        ),
    ];

    let mut genie_results: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
    let mut encoded_lengths: BTreeMap<String, usize> = BTreeMap::new();
    for (case_name, state) in &cases {
        model.reset();
        let encoded = encode_record(
            &RecordInput {
                state,
                questions: &questions_spec,
                assets: &[],
                images: &[],
                max_length: 4096,
                max_state_tokens: None,
            },
            |s| tokenizer.encode(s),
        )
        .expect("encode_record");
        let seq_len = encoded.input_ids.len();
        if *case_name == "long_json_t_gt_1024" {
            assert!(seq_len > 1024, "expected T > 1024, got {seq_len}");
        }
        encoded_lengths.insert((*case_name).to_owned(), seq_len);

        let hidden_buf = model.device().buffer(seq_len * hidden_size * 4).unwrap();
        model
            .forward_block_post_norm(&encoded.input_ids, &hidden_buf, 0)
            .expect("forward_block_post_norm");

        let (opt_ids, opt_counts) =
            collect_option_token_ids(&encoded.input_ids, &encoded.questions).unwrap();
        let mut tok_buf = model.device().buffer(opt_ids.len() * 4).unwrap();
        tok_buf.write_u32(&opt_ids).unwrap();
        let gathered = model
            .device()
            .buffer(opt_ids.len() * hidden_size * 4)
            .unwrap();
        {
            let encoder = model.device().encode().unwrap();
            model
                .encode_lm_head_gather(&encoder, &tok_buf, &gathered, opt_ids.len())
                .unwrap();
            encoder.finish().unwrap();
        }
        let lexical =
            pool_lexical_option_embeddings(model.device(), &gathered, &opt_counts, hidden_size)
                .unwrap();
        let logits = head
            .forward_full(
                model.device(),
                &hidden_buf,
                seq_len,
                &lexical,
                &encoded.questions,
            )
            .unwrap();
        genie_results.insert((*case_name).to_owned(), logits);
    }

    // Run upstream `joint_schema_model.py:load_release_model` oracle.
    let oracle_dir = TempDir::new("real-ckpt-oracle");
    let req_path = oracle_dir.path().join("cases.json");
    let py_cases: Value = json!({
        "cases": cases.iter().map(|(name, state)| json!({
            "name": name,
            "state": state,
            "questions": {
                "urgent": {"type": "noul", "instructions": "Does this require immediate escalation?"},
                "queue": {"type": "choice", "instructions": "Select the handling queue.", "criteria": {"billing": "Billing and refunds", "infra": "Infrastructure reliability", "general": "General support"}},
                "severity": {"type": "score", "instructions": "Rate severity from 0 to 3.", "criteria": ["Low", "Moderate", "High", "Critical"]},
            }
        })).collect::<Vec<_>>()
    });
    fs::write(&req_path, serde_json::to_string(&py_cases).unwrap()).unwrap();

    let script = r#"
import importlib.util, json, sys
from pathlib import Path
import torch

model_dir = Path(sys.argv[1])
cases_doc = json.loads(Path(sys.argv[2]).read_text())
spec = importlib.util.spec_from_file_location("joint_schema_model", model_dir / "joint_schema_model.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

device = "mps" if torch.backends.mps.is_available() else "cpu"
clef, processor = mod.load_release_model(model_dir, device=device, dtype=torch.bfloat16)
out = {}
with torch.inference_mode():
    for case in cases_doc["cases"]:
        enc = mod.encode_record(processor.tokenizer, case, max_length=4096, processor=processor)
        batch = mod.collate_records([enc], processor.tokenizer.pad_token_id, torch.device(device))
        logits = clef(batch)[0]
        out[case["name"]] = {
            "input_len": len(enc.input_ids),
            "logits": [t.float().cpu().tolist() for t in logits],
            "probs": [t.float().softmax(-1).cpu().tolist() for t in logits],
        }
print(json.dumps(out))
"#;
    let output = Command::new("uv")
        .args([
            "run",
            "--with",
            "torch",
            "--with",
            "transformers",
            "--with",
            "safetensors",
            "python",
            "-c",
            script,
            model_dir.to_str().unwrap(),
            req_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn PyTorch real-checkpoint oracle");
    assert!(
        output.status.success(),
        "real-checkpoint PyTorch oracle failed:\nstderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let oracle: Value = serde_json::from_slice(&output.stdout).expect("parse oracle JSON");
    for (case_name, _) in &cases {
        let got_all = &genie_results[*case_name];
        let exp_len = oracle[*case_name]["input_len"].as_u64().unwrap() as usize;
        assert_eq!(
            encoded_lengths[*case_name], exp_len,
            "token-for-token encode_record length mismatch on {case_name}"
        );
        let exp_logits: Vec<Vec<f32>> = oracle[*case_name]["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect()
            })
            .collect();
        let exp_probs: Vec<Vec<f64>> = oracle[*case_name]["probs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect()
            })
            .collect();
        for (got, (exp_l, exp_p)) in got_all.iter().zip(exp_logits.iter().zip(exp_probs.iter())) {
            assert_eq!(argmax(got), argmax(exp_l), "argmax mismatch on {case_name}");
            let got_p = logits_to_probabilities(got);
            for (&g, &e) in got.iter().zip(exp_l.iter()) {
                assert!(
                    (g - e).abs() <= 1e-2,
                    "logit diff {} > 1e-2 on {case_name}",
                    (g - e).abs()
                );
            }
            for (&gp, &ep) in got_p.iter().zip(exp_p.iter()) {
                assert!(
                    (gp - ep).abs() <= 1e-3,
                    "prob diff {} > 1e-3 on {case_name}",
                    (gp - ep).abs()
                );
            }
        }
    }
}

#[test]
fn joint_head_arena_reuses_buffers_and_matches_zero_ulp() {
    let Ok(device) = Device::open(&required_joint_schema_kernels(HardwareTier::TensorOps)) else {
        return;
    };

    let dir = TempDir::new("arena-zero-ulp");
    let cfg = JointHeadConfig {
        hidden_size: 128,
        width: 64,
        routing_layers: 2,
        layers: 2,
        heads: 4,
        feedforward: 128,
    };
    write_synthetic_joint_head(dir.path(), &cfg, 777, true);
    let mut head = JointSchemaHead::open(&device, dir.path()).expect("open head");

    // Exercise growing, shrinking, and steady-state shapes across both TensorOps
    // and portable ForceTileFallback modes.
    let shapes: &[(usize, usize, &[usize])] = &[
        // (total_seq_len, tail_start_row, option_counts_per_question)
        (64, 32, &[2, 4]),     // warm-up medium
        (40, 20, &[2]),        // shrink
        (160, 96, &[2, 5, 3]), // grow
        (64, 32, &[2, 4]),     // shrink back
        (160, 96, &[2, 5, 3]), // steady-state repeat at peak
    ];

    for mode in [DispatchMode::Auto, DispatchMode::ForceTileFallback] {
        head.set_dispatch_mode(mode);
        let mut arena = JointHeadArena::new();
        let mut alloc_history = Vec::with_capacity(shapes.len());
        let mut max_diff_all = 0.0_f32;

        for (step, &(total_seq_len, tail_start_row, opt_counts)) in shapes.iter().enumerate() {
            let tail_rows = total_seq_len - tail_start_row;
            let mut rng = DetRng::new(9001 + step as u64);

            let mut hidden_vals = vec![0.0_f32; total_seq_len * cfg.hidden_size];
            for v in &mut hidden_vals {
                *v = rng.next_f32(0.5);
            }
            let mut hidden_buf = device.buffer(hidden_vals.len() * 4).unwrap();
            hidden_buf.write_f32(&hidden_vals).unwrap();

            // Build valid EncodedQuestions inside `[tail_start_row..total_seq_len)`.
            let mut cursor = tail_start_row + 1;
            let mut questions = Vec::with_capacity(opt_counts.len());
            let mut gather_token_counts = Vec::new();
            for (qi, &n_opts) in opt_counts.iter().enumerate() {
                let q_span = (cursor, cursor + 2);
                cursor += 2;
                let mut option_spans = Vec::with_capacity(n_opts);
                let mut option_ids = Vec::with_capacity(n_opts);
                for oi in 0..n_opts {
                    let os = cursor;
                    let oe = cursor + 1 + (oi % 2);
                    cursor = oe;
                    option_spans.push((os, oe));
                    option_ids.push(format!("opt_{oi}"));
                    gather_token_counts.push(oe - os);
                }
                assert!(
                    cursor < total_seq_len,
                    "test shape spans must stay before final token"
                );
                questions.push(EncodedQuestion {
                    question_id: format!("q_{qi}"),
                    question_type: match qi % 3 {
                        0 => QuestionType::Noul,
                        1 => QuestionType::Choice,
                        _ => QuestionType::Score,
                    },
                    question_span: q_span,
                    option_ids,
                    option_spans,
                });
            }

            let total_gathered_tokens: usize = gather_token_counts.iter().sum();
            let mut gathered_vals = vec![0.0_f32; total_gathered_tokens * cfg.hidden_size];
            for v in &mut gathered_vals {
                *v = rng.next_f32(0.4);
            }
            let mut gathered_buf = device.buffer(gathered_vals.len() * 4).unwrap();
            gathered_buf.write_f32(&gathered_vals).unwrap();

            // Baseline: non-arena path (`project_hidden_slice_to_memory` + `pool_lexical_option_embeddings` + `forward_with_memory`).
            let baseline_mem_bf16 = device
                .buffer(total_seq_len * head.memory_row_bytes())
                .unwrap();
            head.project_hidden_slice_to_memory(
                &device,
                &hidden_buf,
                0,
                tail_start_row,
                &baseline_mem_bf16,
                0,
            )
            .unwrap();
            head.project_hidden_slice_to_memory(
                &device,
                &hidden_buf,
                tail_start_row,
                tail_rows,
                &baseline_mem_bf16,
                tail_start_row,
            )
            .unwrap();
            let baseline_lex = pool_lexical_option_embeddings(
                &device,
                &gathered_buf,
                &gather_token_counts,
                cfg.hidden_size,
            )
            .unwrap();
            let tail_view = device
                .buffer_view(
                    &hidden_buf,
                    tail_start_row * cfg.hidden_size * 4,
                    tail_rows * cfg.hidden_size * 4,
                )
                .unwrap();
            let baseline_logits = head
                .forward_with_memory(
                    &device,
                    &baseline_mem_bf16,
                    total_seq_len,
                    &tail_view,
                    tail_start_row,
                    tail_rows,
                    &baseline_lex,
                    &questions,
                )
                .unwrap();

            // Arena path 1: pure `forward_with_memory_into(..., None, None)` reusing `arena`.
            let arena_logits = head
                .forward_with_memory_into(
                    &device,
                    &mut arena,
                    &baseline_mem_bf16,
                    total_seq_len,
                    &tail_view,
                    tail_start_row,
                    tail_rows,
                    &baseline_lex,
                    &questions,
                    None,
                    None,
                )
                .unwrap();
            assert_zero_ulp(&baseline_logits, &arena_logits, &mut max_diff_all);

            // Arena path 2: pure `&Encoder` prefix projection + coalesced `encode_tail_setup`
            // + `pool_lexical_option_embeddings_into` + `forward_with_memory_into` with precomputed buffers.
            let coalesced_mem_bf16 = device
                .buffer(total_seq_len * head.memory_row_bytes())
                .unwrap();
            {
                let encoder = device.encode().unwrap();
                head.encode_project_hidden_slice_to_memory(
                    &encoder,
                    &mut arena,
                    &hidden_buf,
                    0,
                    tail_start_row,
                    &coalesced_mem_bf16,
                    0,
                )
                .unwrap();
                encoder.finish().unwrap();
            }
            let (gpu_encoded, gpu_decoded) = {
                let encoder = device.encode().unwrap();
                let flags = head
                    .encode_tail_setup(
                        &encoder,
                        &mut arena,
                        &tail_view,
                        tail_start_row,
                        tail_rows,
                        &coalesced_mem_bf16,
                        total_seq_len,
                    )
                    .unwrap();
                encoder.finish().unwrap();
                flags
            };
            assert!(gpu_encoded && gpu_decoded);
            pool_lexical_option_embeddings_into(
                &mut arena,
                &device,
                &gathered_buf,
                &gather_token_counts,
                cfg.hidden_size,
            )
            .unwrap();
            let lex_ref = arena.lexical_options_buf().unwrap().clone();
            let norm_tail_ref = arena.norm_tail().unwrap().clone();
            let mem_f32_ref = arena.memory_f32().unwrap().clone();
            let coalesced_logits = head
                .forward_with_memory_into(
                    &device,
                    &mut arena,
                    &coalesced_mem_bf16,
                    total_seq_len,
                    &tail_view,
                    tail_start_row,
                    tail_rows,
                    &lex_ref,
                    &questions,
                    Some(&norm_tail_ref),
                    Some(&mem_f32_ref),
                )
                .unwrap();
            assert_zero_ulp(&baseline_logits, &coalesced_logits, &mut max_diff_all);

            alloc_history.push(arena.allocation_count());
        }

        // Verify allocation count grows only on new peak shapes and stabilizes at 0 deltas
        // on shrink and steady-state calls (`alloc_history = [warm, shrink==warm, grow>warm, shrink2==grow, steady==grow]`).
        assert!(alloc_history[0] > 0);
        assert_eq!(
            alloc_history[1], alloc_history[0],
            "{mode:?}: shrink step must perform 0 new buffer allocations: {alloc_history:?}"
        );
        assert!(
            alloc_history[2] > alloc_history[1],
            "{mode:?}: grow step should expand arena buffers: {alloc_history:?}"
        );
        assert_eq!(
            alloc_history[3], alloc_history[2],
            "{mode:?}: shrink-back step must perform 0 new buffer allocations: {alloc_history:?}"
        );
        assert_eq!(
            alloc_history[4], alloc_history[2],
            "{mode:?}: steady-state step must perform 0 new buffer allocations: {alloc_history:?}"
        );
        assert_eq!(
            max_diff_all, 0.0,
            "{mode:?}: expected 0.0-ULP bit-identical logits, got max_abs_diff={max_diff_all}"
        );
    }
}

fn assert_zero_ulp(expected: &[Vec<f32>], actual: &[Vec<f32>], max_diff: &mut f32) {
    assert_eq!(expected.len(), actual.len());
    for (qi, (e_vec, a_vec)) in expected.iter().zip(actual.iter()).enumerate() {
        assert_eq!(e_vec.len(), a_vec.len(), "question {qi} length mismatch");
        for (oi, (&e, &a)) in e_vec.iter().zip(a_vec.iter()).enumerate() {
            *max_diff = max_diff.max((e - a).abs());
            assert_eq!(
                e.to_bits(),
                a.to_bits(),
                "0.0-ULP mismatch at question {qi} option {oi}: expected {e} ({:#010x}), got {a} ({:#010x})",
                e.to_bits(),
                a.to_bits()
            );
        }
    }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

fn max_nested_diff(lhs: &[Vec<f32>], rhs: &[Vec<f32>]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    let mut max_diff = 0.0_f32;
    for (a, b) in lhs.iter().zip(rhs.iter()) {
        assert_eq!(a.len(), b.len());
        for (&x, &y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
    }
    max_diff
}

#[test]
fn duplicate_asset_key_is_rejected_by_encoder() {
    use joint_schema::{
        encode_record, AssetPlaceholder, JointSchemaError, QuestionSpec, RecordInput,
        VisualPlaceholder,
    };

    let state = json!({"a": "hello", "b": "world"});
    let questions = vec![(
        "q1".to_string(),
        QuestionSpec::Noul {
            instructions: Some(json!("ok?")),
            criteria: None,
        },
    )];
    let assets = vec![
        AssetPlaceholder {
            key: "img_0".to_string(),
            placeholder: VisualPlaceholder {
                tokens: vec![101, 102],
                image_index: 0,
            },
        },
        AssetPlaceholder {
            key: "img_0".to_string(),
            placeholder: VisualPlaceholder {
                tokens: vec![101, 102],
                image_index: 1,
            },
        },
    ];
    let err = encode_record(
        &RecordInput {
            state: &state,
            questions: &questions,
            assets: &assets,
            images: &[],
            max_length: 4096,
            max_state_tokens: None,
        },
        |text: &str| {
            Ok::<_, std::convert::Infallible>(
                text.bytes()
                    .map(|b| u32::from(b) + 10)
                    .collect::<Vec<u32>>(),
            )
        },
    )
    .expect_err("duplicate asset key must be rejected");
    assert!(
        matches!(err, JointSchemaError::InvalidRequest(ref msg) if msg.contains("duplicate asset key")),
        "expected InvalidRequest mentioning duplicate asset key, got {err:?}"
    );
}

#[test]
fn joint_head_config_validate_against_backbone_config_checks_hidden_size() {
    use joint_schema::{JointHeadConfig, JointSchemaError};

    let cfg = JointHeadConfig {
        hidden_size: 4096,
        width: 1024,
        routing_layers: 2,
        layers: 4,
        heads: 16,
        feedforward: 4096,
    };

    // Nested text_config.hidden_size matches.
    cfg.validate_against_backbone_config(&json!({
        "text_config": { "hidden_size": 4096 }
    }))
    .expect("matching text_config.hidden_size succeeds");

    // Top-level hidden_size matches.
    cfg.validate_against_backbone_config(&json!({
        "hidden_size": 4096
    }))
    .expect("matching top-level hidden_size succeeds");

    // Mismatch is rejected.
    let mismatch = cfg
        .validate_against_backbone_config(&json!({
            "text_config": { "hidden_size": 3072 }
        }))
        .expect_err("mismatched hidden_size must be rejected");
    assert!(
        matches!(mismatch, JointSchemaError::InvalidConfig(ref msg) if msg.contains("hidden_size")),
        "expected InvalidConfig for hidden_size mismatch, got {mismatch:?}"
    );

    // Missing hidden_size is rejected with missing message.
    let missing = cfg
        .validate_against_backbone_config(&json!({ "model_type": "qwen3_5" }))
        .expect_err("missing hidden_size must be rejected");
    assert!(
        matches!(missing, JointSchemaError::InvalidConfig(ref msg) if msg.contains("missing")),
        "expected InvalidConfig mentioning missing hidden_size, got {missing:?}"
    );

    // Non-integer hidden_size is rejected with distinct type message naming the value.
    let non_int = cfg
        .validate_against_backbone_config(&json!({ "hidden_size": 4096.0 }))
        .expect_err("float hidden_size must be rejected");
    assert!(
        matches!(non_int, JointSchemaError::InvalidConfig(ref msg) if msg.contains("non-negative integer") && msg.contains("4096.0")),
        "expected InvalidConfig naming non-integer value, got {non_int:?}"
    );
}

#[test]
fn clef_2_config_parses_with_dropout_and_loads_odd_offset_safetensors() {
    let clef2_json = r#"{
        "hidden_size": 2048,
        "width": 1024,
        "routing_layers": 2,
        "layers": 4,
        "heads": 16,
        "feedforward": 4096,
        "dropout": 0.1
    }"#;
    let clef2_cfg = JointHeadConfig::from_json_str(clef2_json).expect("parse clef-2 config");
    assert_eq!(clef2_cfg.hidden_size, 2048);
    assert_eq!(clef2_cfg.width, 1024);
    assert_eq!(clef2_cfg.routing_layers, 2);
    assert_eq!(clef2_cfg.layers, 4);
    assert_eq!(clef2_cfg.heads, 16);
    assert_eq!(clef2_cfg.feedforward, 4096);
    assert_eq!(clef2_cfg.head_dim(), 64);
    assert_eq!(clef2_cfg.expected_tensors().len(), 122);

    clef2_cfg
        .validate_against_backbone_config(&json!({
            "text_config": { "hidden_size": 2048 }
        }))
        .expect("clef-2 hidden_size 2048 matches");
    assert!(clef2_cfg
        .validate_against_backbone_config(&json!({
            "text_config": { "hidden_size": 4096 }
        }))
        .is_err());

    // Verify odd `offset % 4 == 2` safetensors loading with clef-2's hidden_size = 2048.
    let odd_cfg = JointHeadConfig {
        hidden_size: 2048,
        width: 128,
        routing_layers: 1,
        layers: 1,
        heads: 4,
        feedforward: 256,
    };
    let dir = TempDir::new("clef2-odd-offset");
    let (data_base, offsets) = write_synthetic_joint_head(dir.path(), &odd_cfg, 2026, true);
    assert_eq!(data_base % 16, 8);
    assert!(offsets
        .iter()
        .any(|(name, off)| name == "memory_projection.weight" && off % 4 == 2));
    assert_eq!(
        detect_joint_head(dir.path()).expect("detect clef-2 head"),
        JointHeadDetection::Present(odd_cfg)
    );

    let kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let device = Device::open(&kernels).expect("open Metal device");
    let mut head = JointSchemaHead::open(&device, dir.path()).expect("load clef-2 odd head");

    let seq_len = 40usize;
    let mut rng = DetRng::new(77);
    let hidden_data: Vec<f32> = (0..seq_len * odd_cfg.hidden_size)
        .map(|_| rng.next_f32(0.4))
        .collect();
    let lex_data: Vec<f32> = (0..3 * odd_cfg.hidden_size)
        .map(|_| rng.next_f32(0.4))
        .collect();
    let mut hidden_buf = device
        .buffer_untracked(hidden_data.len() * std::mem::size_of::<f32>())
        .expect("hidden buf");
    hidden_buf.write_f32(&hidden_data).expect("write hidden");
    let mut lex_buf = device
        .buffer_untracked(lex_data.len() * std::mem::size_of::<f32>())
        .expect("lex buf");
    lex_buf.write_f32(&lex_data).expect("write lex");

    let questions = vec![EncodedQuestion {
        question_id: "q0".to_owned(),
        question_type: QuestionType::Choice,
        question_span: (20, 24),
        option_ids: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
        option_spans: vec![(24, 28), (28, 32), (32, 36)],
    }];

    let auto_logits = head
        .forward_full(&device, &hidden_buf, seq_len, &lex_buf, &questions)
        .expect("auto forward");
    head.set_dispatch_mode(DispatchMode::ForceTileFallback);
    let fallback_logits = head
        .forward_full(&device, &hidden_buf, seq_len, &lex_buf, &questions)
        .expect("fallback forward");

    assert_eq!(auto_logits.len(), 1);
    assert_eq!(auto_logits[0].len(), 3);
    assert!(auto_logits[0].iter().all(|v| v.is_finite()));
    let diff = max_nested_diff(&auto_logits, &fallback_logits);
    assert!(
        diff <= 2e-3,
        "clef-2 hidden_size=2048 Auto vs ForceTileFallback diff {diff} > 2e-3"
    );
}

#[test]
fn head_scratch_decoupled_memory_bound_at_64k_context() {
    let clef2_cfg = JointHeadConfig {
        hidden_size: 2048,
        width: 1024,
        routing_layers: 2,
        layers: 4,
        heads: 16,
        feedforward: 4096,
    };
    let kv_rows = 65_536usize;
    let mib = 1024usize * 1024;
    let max_total_bytes = 560 * mib;
    let max_non_kv_bytes = 48 * mib;
    let expected_kv_bytes = 2 * kv_rows * clef2_cfg.width * std::mem::size_of::<f32>();
    assert_eq!(expected_kv_bytes, 512 * mib);

    let kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let device = Device::open(&kernels).expect("open Metal device");

    for query_rows in [64usize, 256usize] {
        let planned: HeadScratchBytes =
            JointHeadArena::planned_scratch_bytes(&clef2_cfg, kv_rows, query_rows)
                .expect("planned scratch bytes");
        let mut arena = JointHeadArena::new();
        let actual: HeadScratchBytes = arena
            .ensure_scratch(&device, &clef2_cfg, kv_rows, query_rows)
            .expect("ensure scratch on GPU");
        assert_eq!(actual, planned);
        assert_eq!(arena.scratch_bytes(), actual);
        assert_eq!(actual.kv_bytes, expected_kv_bytes);
        assert!(
            actual.non_kv_bytes <= max_non_kv_bytes,
            "query_rows={query_rows}: non-KV scratch {} MiB exceeds 48 MiB",
            actual.non_kv_bytes as f64 / mib as f64
        );
        assert!(
            actual.total_bytes() <= max_total_bytes,
            "query_rows={query_rows}: total HeadScratch {} MiB exceeds 560 MiB",
            actual.total_bytes() as f64 / mib as f64
        );
    }
}

#[test]
fn head_scratch_chunked_kv_and_query_gt_kv_edge_cases() {
    let cfg = JointHeadConfig {
        hidden_size: 64,
        width: 32,
        routing_layers: 1,
        layers: 1,
        heads: 4,
        feedforward: 128,
    };
    let dir = TempDir::new("head-scratch-edge");
    write_synthetic_joint_head(dir.path(), &cfg, 999, false);

    let kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let device = Device::open(&kernels).expect("open Metal device");
    let mut head = JointSchemaHead::open(&device, dir.path()).expect("open head");
    let mut arena = JointHeadArena::new();

    // Case 1: kv_rows > KV_PROJ_CHUNK_ROWS (4096) with a small tail chunk (5 rows < 32),
    // exercising multi-chunk memory_norm + K/V projection on both Auto and ForceTileFallback.
    let kv_rows_long = 4101usize;
    let tail_rows_long = 16usize;
    let tail_start_long = kv_rows_long - tail_rows_long;
    let mut rng = DetRng::new(4101);
    let mem_bf16_long: Vec<u8> = (0..kv_rows_long * cfg.width)
        .flat_map(|_| f32_to_bf16_rne(rng.next_f32(0.3)).to_le_bytes())
        .collect();
    let tail_long: Vec<f32> = (0..tail_rows_long * cfg.hidden_size)
        .map(|_| rng.next_f32(0.3))
        .collect();
    let lex_long: Vec<f32> = (0..4 * cfg.hidden_size)
        .map(|_| rng.next_f32(0.3))
        .collect();
    let mem_buf_long = device
        .buffer_from_bytes(&mem_bf16_long)
        .expect("mem buf long");
    let mut tail_buf_long = device
        .buffer_untracked(tail_long.len() * std::mem::size_of::<f32>())
        .expect("tail buf long");
    tail_buf_long.write_f32(&tail_long).expect("write tail");
    let mut lex_buf_long = device
        .buffer_untracked(lex_long.len() * std::mem::size_of::<f32>())
        .expect("lex buf long");
    lex_buf_long.write_f32(&lex_long).expect("write lex");

    let q_long = vec![
        EncodedQuestion {
            question_id: "q0".to_owned(),
            question_type: QuestionType::Noul,
            question_span: (tail_start_long, tail_start_long + 3),
            option_ids: vec!["false".to_owned(), "true".to_owned()],
            option_spans: vec![
                (tail_start_long + 3, tail_start_long + 5),
                (tail_start_long + 5, tail_start_long + 7),
            ],
        },
        EncodedQuestion {
            question_id: "q1".to_owned(),
            question_type: QuestionType::Choice,
            question_span: (tail_start_long + 7, tail_start_long + 10),
            option_ids: vec!["x".to_owned(), "y".to_owned()],
            option_spans: vec![
                (tail_start_long + 10, tail_start_long + 12),
                (tail_start_long + 12, tail_start_long + 14),
            ],
        },
    ];

    head.set_dispatch_mode(DispatchMode::Auto);
    let long_auto = head
        .forward_with_memory_into(
            &device,
            &mut arena,
            &mem_buf_long,
            kv_rows_long,
            &tail_buf_long,
            tail_start_long,
            tail_rows_long,
            &lex_buf_long,
            &q_long,
            None,
            None,
        )
        .expect("long kv auto");
    head.set_dispatch_mode(DispatchMode::ForceTileFallback);
    let long_fallback = head
        .forward_with_memory_into(
            &device,
            &mut arena,
            &mem_buf_long,
            kv_rows_long,
            &tail_buf_long,
            tail_start_long,
            tail_rows_long,
            &lex_buf_long,
            &q_long,
            None,
            None,
        )
        .expect("long kv fallback");
    assert!(long_auto.iter().flatten().all(|v| v.is_finite()));
    let long_diff = max_nested_diff(&long_auto, &long_fallback);
    assert!(
        long_diff <= 2e-3,
        "chunked kv_rows={kv_rows_long} Auto vs ForceTileFallback diff {long_diff} > 2e-3"
    );

    // Case 2: query_rows > kv_rows (num_questions = 20, total_options = 64, kv_rows = 16).
    let kv_rows_short = 16usize;
    let num_questions_big = 20usize;
    let total_options_big = 64usize;
    let mem_bf16_short: Vec<u8> = (0..kv_rows_short * cfg.width)
        .flat_map(|_| f32_to_bf16_rne(rng.next_f32(0.3)).to_le_bytes())
        .collect();
    let tail_short: Vec<f32> = (0..kv_rows_short * cfg.hidden_size)
        .map(|_| rng.next_f32(0.3))
        .collect();
    let lex_big: Vec<f32> = (0..total_options_big * cfg.hidden_size)
        .map(|_| rng.next_f32(0.3))
        .collect();
    let mem_buf_short = device
        .buffer_from_bytes(&mem_bf16_short)
        .expect("mem buf short");
    let mut tail_buf_short = device
        .buffer_untracked(tail_short.len() * std::mem::size_of::<f32>())
        .expect("tail buf short");
    tail_buf_short.write_f32(&tail_short).expect("write tail");
    let mut lex_buf_big = device
        .buffer_untracked(lex_big.len() * std::mem::size_of::<f32>())
        .expect("lex buf big");
    lex_buf_big.write_f32(&lex_big).expect("write lex big");

    // 20 questions totaling 64 options (first 4 questions have 4 options, next 16 have 3 options: 16 + 48 = 64).
    let mut q_big = Vec::with_capacity(num_questions_big);
    for qi in 0..num_questions_big {
        let n_opts = if qi < 4 { 4 } else { 3 };
        let opt_ids: Vec<String> = (0..n_opts).map(|oi| format!("o{oi}")).collect();
        let opt_spans: Vec<(usize, usize)> = (0..n_opts)
            .map(|oi| {
                let s = (qi + oi) % (kv_rows_short - 2);
                (s, s + 2)
            })
            .collect();
        q_big.push(EncodedQuestion {
            question_id: format!("q{qi}"),
            question_type: QuestionType::Choice,
            question_span: (0, 3),
            option_ids: opt_ids,
            option_spans: opt_spans,
        });
    }
    assert_eq!(
        q_big.iter().map(|q| q.option_spans.len()).sum::<usize>(),
        total_options_big
    );

    head.set_dispatch_mode(DispatchMode::Auto);
    let big_auto = head
        .forward_with_memory_into(
            &device,
            &mut arena,
            &mem_buf_short,
            kv_rows_short,
            &tail_buf_short,
            0,
            kv_rows_short,
            &lex_buf_big,
            &q_big,
            None,
            None,
        )
        .expect("query_rows > kv_rows auto");
    head.set_dispatch_mode(DispatchMode::ForceTileFallback);
    let big_fallback = head
        .forward_with_memory_into(
            &device,
            &mut arena,
            &mem_buf_short,
            kv_rows_short,
            &tail_buf_short,
            0,
            kv_rows_short,
            &lex_buf_big,
            &q_big,
            None,
            None,
        )
        .expect("query_rows > kv_rows fallback");
    assert_eq!(big_auto.len(), num_questions_big);
    assert!(big_auto.iter().flatten().all(|v| v.is_finite()));
    let big_diff = max_nested_diff(&big_auto, &big_fallback);
    assert!(
        big_diff <= 2e-3,
        "query_rows > kv_rows Auto vs ForceTileFallback diff {big_diff} > 2e-3"
    );

    // Case 3: steady-state reuse after arena has seen both max kv_rows and max query_rows -> 0 allocations.
    arena.reset_allocation_count();
    let _repeat = head
        .forward_with_memory_into(
            &device,
            &mut arena,
            &mem_buf_long,
            kv_rows_long,
            &tail_buf_long,
            tail_start_long,
            tail_rows_long,
            &lex_buf_long,
            &q_long,
            None,
            None,
        )
        .expect("steady-state repeat");
    assert_eq!(
        arena.allocation_count(),
        0,
        "steady-state repeat must perform zero MTLBuffer allocations"
    );
}
