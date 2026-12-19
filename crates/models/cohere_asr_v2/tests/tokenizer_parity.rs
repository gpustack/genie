#![forbid(unsafe_code)]

use std::path::Path;

use cohere_asr_v2::{
    nfkc_casefold, CohereAsrV2AlignmentTokenizer, CohereAsrV2Tokenizer, CohereAsrV2TokenizerConfig,
    PrecompiledNormalizer, TranscriptMode, SUPPORTED_LANGUAGES,
};

fn build_synthetic_main_tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    let special_list: &[(&str, u32)] = &[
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
    for &(tok, id) in special_list {
        vocab.insert(tok.to_owned(), serde_json::json!(id));
        added.push(serde_json::json!({
            "id": id,
            "content": tok,
            "special": true
        }));
    }
    for b in 0u32..256 {
        vocab.insert(format!("<0x{b:02X}>"), serde_json::json!(255 + b));
    }
    for &(piece, id) in &[
        ("▁", 13764u32),
        ("h", 600),
        ("e", 601),
        ("l", 602),
        ("o", 603),
        ("w", 604),
        ("r", 605),
        ("d", 606),
        ("▁h", 607),
        ("he", 608),
        ("ll", 609),
        ("▁hello", 610),
        ("▁world", 611),
        ("你", 612),
        ("好", 613),
        ("▁你", 614),
        ("S", 615),
        ("t", 616),
        ("a", 617),
        ("ß", 618),
        ("!", 619),
        (".", 620),
    ] {
        vocab.insert(piece.to_owned(), serde_json::json!(id));
    }
    serde_json::json!({
        "added_tokens": added,
        "normalizer": { "type": "Sequence", "normalizers": [] },
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "unk_token": "<unk>",
            "vocab": vocab,
            "merges": [
                ["▁", "h"],
                ["▁h", "e"],
                ["▁he", "l"],
                ["▁hel", "l"],
                ["▁hell", "o"],
                ["▁", "你"]
            ]
        }
    })
    .to_string()
}

fn build_synthetic_alignment_tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_owned(), serde_json::json!(0));
    for b in 0u32..256 {
        vocab.insert(format!("<0x{b:02X}>"), serde_json::json!(1 + b));
    }
    // Sparse non-contiguous IDs with blank `"▁"` at `14964`.
    for &(piece, id) in &[
        ("s", 500u32),
        ("t", 501),
        ("r", 502),
        ("a", 503),
        ("e", 504),
        ("h", 505),
        ("l", 506),
        ("o", 507),
        ("w", 508),
        ("d", 509),
        ("1", 510),
        ("2", 511),
        ("3", 512),
        (".", 513),
        ("你", 514),
        ("好", 515),
        ("▁s", 520),
        ("ss", 521),
        ("▁", 14964),
    ] {
        vocab.insert(piece.to_owned(), serde_json::json!(id));
    }
    serde_json::json!({
        "added_tokens": [{ "id": 0, "content": "<unk>", "special": true }],
        "normalizer": { "type": "Sequence", "normalizers": [] },
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "unk_token": "<unk>",
            "vocab": vocab,
            "merges": [
                ["▁", "s"],
                ["s", "s"]
            ]
        }
    })
    .to_string()
}

#[test]
fn synthetic_prompt_ids_all_30_combinations_and_no_double_metaspace() {
    let tok = CohereAsrV2Tokenizer::from_json_str(&build_synthetic_main_tokenizer_json(), "synth")
        .unwrap();
    assert_eq!(tok.word_start_id(), 13764);

    // Explicit 14 languages × 2 modes = 28 combinations + auto × 2 modes = 30.
    for lang in SUPPORTED_LANGUAGES {
        for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
            let ids = tok.prompt_ids(Some(lang), mode, true).unwrap();
            assert_eq!(ids[0], 13764);
            assert_eq!(ids[1], 7);
            assert_eq!(ids[2], 4);
            assert_eq!(ids[3], 5);
            assert_eq!(
                ids[4],
                if mode == TranscriptMode::Verbatim {
                    221
                } else {
                    222
                }
            );
            assert_ne!(ids[5], 21);
        }
    }
    for auto in [None, Some(""), Some("auto"), Some("AUTO")] {
        let ids = tok
            .prompt_ids(auto, TranscriptMode::Verbatim, true)
            .unwrap();
        assert_eq!(ids, [13764, 7, 4, 5, 221, 21]);
    }
    assert!(tok
        .prompt_ids(Some("xx"), TranscriptMode::Verbatim, true)
        .is_err());
}

#[test]
fn synthetic_byte_fallback_emoji_roundtrip_and_invalid_utf8_lossy() {
    let tok = CohereAsrV2Tokenizer::from_json_str(&build_synthetic_main_tokenizer_json(), "synth")
        .unwrap();
    let ids = tok.encode("🚀").unwrap();
    // "▁" (13764) + 4 UTF-8 bytes of 🚀 (F0 9F 9A 80 -> 255 + byte).
    assert_eq!(
        ids,
        vec![13764, 255 + 0xF0, 255 + 0x9F, 255 + 0x9A, 255 + 0x80]
    );
    assert_eq!(tok.decode_transcript(&ids).unwrap(), "🚀");

    // Invalid isolated continuation byte decodes to U+FFFD cleanly without panic.
    let bad = tok.decode(&[13764, 255 + 0xFF], true).unwrap();
    assert_eq!(bad, "\u{FFFD}");

    // Empty string produces empty IDs (no stray Prepend("▁")).
    assert!(tok.encode("").unwrap().is_empty());
}

#[test]
fn synthetic_alignment_normalizer_arabic_decimal_german_casefold_and_sparse_blank() {
    let main = CohereAsrV2Tokenizer::from_json_str(&build_synthetic_main_tokenizer_json(), "main")
        .unwrap();
    let aln = CohereAsrV2AlignmentTokenizer::from_json_str(
        &build_synthetic_alignment_tokenizer_json(),
        "aln",
    )
    .unwrap();
    assert_eq!(aln.blank_id(), 14964);

    // Arabic decimal separator `\u{066B}` between digits becomes `.`, trailing stripped.
    assert_eq!(aln.normalize_alignment("١٢٣\u{066B}٤٥").unwrap(), "▁١٢٣.٤٥");
    assert_eq!(aln.normalize_alignment("١٢\u{066B}").unwrap(), "▁١٢");
    assert_eq!(aln.normalize_alignment("3.14").unwrap(), "▁3.14");
    assert_eq!(aln.normalize_alignment("3..4").unwrap(), "▁34");
    assert_eq!(aln.normalize_alignment("...!!!").unwrap(), "");
    assert_eq!(aln.normalize_alignment("  a\u{001E}b  ").unwrap(), "▁a▁b");

    // German `"ß" -> "ss"` casefold + sparse blank `14964` stripped.
    assert_eq!(nfkc_casefold("Straße"), "strasse");
    let mapped = aln
        .map_to_ctc_labels(&main, "Straße ...", Some("de"))
        .unwrap();
    assert_eq!(mapped.words, vec!["Straße", "..."]);
    assert!(!mapped.word_labels[0].is_empty());
    assert!(mapped.word_labels[1].is_empty());
    assert!(!mapped.labels.contains(&14964));

    // CJK auto-detect splits token-by-token (`no_space = true`).
    let zh = aln.map_to_ctc_labels(&main, "你好", None).unwrap();
    assert_eq!(zh.words, vec!["你", "好"]);
}

#[test]
fn darts_clone_precompiled_normalizer_handles_prefix_and_empty_replacement() {
    // Construct a minimal valid Darts-clone double-array trie:
    // root (pos 0): offset = 0 (no XOR shift)
    // edge 'a' (0x61) at pos 0x61: label=0x61, has_leaf=1, offset=(0x100 ^ 0x61) -> leaf at pos 0x100 with value=0 -> "XY\0"
    // edge 'z' (0x7A) at pos 0x7A: label=0x7A, has_leaf=1, offset=(0x101 ^ 0x7A) -> leaf at pos 0x101 with value=3 -> "\0" (deletion!)
    let mut units = vec![0u32; 0x102];
    units[0] = 0; // offset = 0
    let off_a = (0x100usize ^ 0x61usize) as u32;
    units[0x61] = (off_a << 10) | (1 << 8) | 0x61;
    units[0x100] = 0; // pool offset 0 -> "XY\0"

    let off_z = (0x101usize ^ 0x7Ausize) as u32;
    units[0x7A] = (off_z << 10) | (1 << 8) | 0x7A;
    units[0x101] = 3; // pool offset 3 -> "\0"

    let mut blob = Vec::new();
    blob.extend_from_slice(&((units.len() * 4) as u32).to_le_bytes());
    for u in units {
        blob.extend_from_slice(&u.to_le_bytes());
    }
    blob.extend_from_slice(b"XY\0\0");

    let norm = PrecompiledNormalizer::from_bytes(&blob).unwrap();
    assert_eq!(norm.transform("abzc").unwrap(), "XYbc");
}

#[test]
fn darts_clone_precompiled_normalizer_rejects_mid_utf8_char_boundary_match() {
    // Corrupt trie matching ONLY byte 0xC3 (first byte of UTF-8 `"ß"` = [0xC3, 0x9F]).
    let mut units = vec![0u32; 0x101];
    units[0] = 0;
    let off = (0x100usize ^ 0xC3usize) as u32;
    units[0xC3] = (off << 10) | (1 << 8) | 0xC3;
    units[0x100] = 0; // pool offset 0 -> "X\0"

    let mut blob = Vec::new();
    blob.extend_from_slice(&((units.len() * 4) as u32).to_le_bytes());
    for u in units {
        blob.extend_from_slice(&u.to_le_bytes());
    }
    blob.extend_from_slice(b"X\0");

    let norm = PrecompiledNormalizer::from_bytes(&blob).unwrap();
    let err = norm.transform("ß").unwrap_err();
    assert!(
        err.to_string().contains("non-UTF-8 char boundary"),
        "unexpected error: {err}"
    );
}

#[test]
fn real_checkpoint_tokenizers_and_configs_when_hf_root_env_set() {
    let Ok(hf_root) = std::env::var("COHERE_ASR_V2_HF_ROOT") else {
        return;
    };
    let dir = Path::new(&hf_root).join("CohereLabs/cohere-transcribe-2.0-nano");
    if !dir.join("tokenizer.json").exists() {
        return;
    }

    // Both tokenizer_config.json files contain model_max_length ~ 10^30 > u64::MAX.
    let tc1 = CohereAsrV2TokenizerConfig::from_file(&dir.join("tokenizer_config.json")).unwrap();
    let tc2 = CohereAsrV2TokenizerConfig::from_file(
        &dir.join("alignment_tokenizer")
            .join("tokenizer_config.json"),
    )
    .unwrap();
    assert_eq!(tc1.model_max_length, Some(usize::MAX));
    assert_eq!(tc2.model_max_length, Some(usize::MAX));

    let main = CohereAsrV2Tokenizer::from_dir(&dir).unwrap();
    let aln = CohereAsrV2AlignmentTokenizer::from_dir(&dir).unwrap();
    assert_eq!(main.vocab_size(), 16384);
    assert_eq!(main.word_start_id(), 13764);
    assert_eq!(aln.blank_id(), 14964);

    // Verify all 28 sample prompts in `tests/samples.json` match our prompt_ids 100%.
    let samples_path = dir.join("tests").join("samples.json");
    if samples_path.exists() {
        let raw = std::fs::read_to_string(&samples_path).unwrap();
        let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let samples = json["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 28);
        for sample in samples {
            let lang = sample["language"].as_str().unwrap();
            for (mode_str, mode) in [
                ("verbatim", TranscriptMode::Verbatim),
                ("clean", TranscriptMode::Clean),
            ] {
                let expected: Vec<u32> = sample["outputs"][mode_str]["decoder_prompt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let actual = main.prompt_ids(Some(lang), mode, true).unwrap();
                assert_eq!(
                    actual.as_slice(),
                    expected.as_slice(),
                    "prompt_ids mismatch for {lang}/{mode_str}"
                );

                // Round-trip encode -> decode_transcript on every official transcript across all 14 languages.
                let transcript = sample["outputs"][mode_str]["nemo_transcript"]
                    .as_str()
                    .unwrap();
                let ids = main.encode(transcript).unwrap();
                let decoded = main.decode_transcript(&ids).unwrap();
                assert_eq!(
                    decoded, transcript,
                    "encode/decode roundtrip mismatch for {lang}/{mode_str}"
                );

                // Alignment label mapping succeeds and never retains blank_id 14964.
                let mapped = aln
                    .map_to_ctc_labels(&main, transcript, Some(lang))
                    .unwrap();
                assert!(!mapped.labels.contains(&14964));
                if !transcript.is_empty() {
                    assert!(!mapped.labels.is_empty());
                }
            }
        }
    }
}
