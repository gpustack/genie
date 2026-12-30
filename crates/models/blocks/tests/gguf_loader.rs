use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use blocks::gguf::{
    discover_compatible_mmproj, discover_gguf_shards, discover_gguf_shards_with_auxiliary,
    inspect_dfly_gguf, inspect_mmproj_gguf, is_dfly_filename_hint, is_ple_only_shard,
    DflyHeaderMetadata, GgmlType, GgufError, GgufFile, GgufMetadataArray, GgufMetadataValue,
    GgufShardSet, MmprojDiscovery, MmprojPrecision, DEFAULT_GGUF_ALIGNMENT, GGUF_MAGIC,
    GGUF_VERSION_3, PLE_TENSOR_NAME,
};
use blocks::gguf_tokenizer::{
    EncodeOptions, GgufPreTokenizer, GgufStreamingDecoder, GgufTokenType, GgufTokenizer,
    GgufTokenizerError,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("genie-blocks-{prefix}-{pid}-{nanos}"));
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

struct TensorDraft {
    name: String,
    dims: Vec<u64>,
    raw_type: u32,
    payload: Vec<u8>,
    override_offset: Option<u64>,
}

struct GgufBuilder {
    magic: [u8; 4],
    version: u32,
    alignment: Option<u32>,
    kvs: Vec<(String, GgufMetadataValue)>,
    tensors: Vec<TensorDraft>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            magic: GGUF_MAGIC,
            version: GGUF_VERSION_3,
            alignment: None,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn alignment(mut self, align: u32) -> Self {
        self.alignment = Some(align);
        self.kv("general.alignment", GgufMetadataValue::U32(align))
    }

    fn kv(mut self, key: impl Into<String>, value: GgufMetadataValue) -> Self {
        self.kvs.push((key.into(), value));
        self
    }

    fn tensor(mut self, name: impl Into<String>, dims: Vec<u64>, ty: GgmlType) -> Self {
        let byte_len = ty.tensor_bytes(&dims).expect("valid synthetic tensor size");
        let payload = vec![0xA5u8; usize::try_from(byte_len).expect("payload fits usize")];
        self.tensors.push(TensorDraft {
            name: name.into(),
            dims,
            raw_type: ty.as_u32(),
            payload,
            override_offset: None,
        });
        self
    }

    fn tensor_raw(
        mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        raw_type: u32,
        payload: Vec<u8>,
        override_offset: Option<u64>,
    ) -> Self {
        self.tensors.push(TensorDraft {
            name: name.into(),
            dims,
            raw_type,
            payload,
            override_offset,
        });
        self
    }

    fn build(self) -> Vec<u8> {
        let align = u64::from(self.alignment.unwrap_or(DEFAULT_GGUF_ALIGNMENT as u32)).max(1);
        let mut out = Vec::new();
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (key, value) in &self.kvs {
            write_str(&mut out, key);
            write_value(&mut out, value);
        }

        let mut next_offset = 0u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let offset = t.override_offset.unwrap_or(next_offset);
            offsets.push(offset);
            if t.override_offset.is_none() {
                let padded = align_up(t.payload.len() as u64, align);
                next_offset = next_offset.saturating_add(padded);
            }
        }

        for (t, offset) in self.tensors.iter().zip(offsets.iter()) {
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.raw_type.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }

        if !self.tensors.is_empty() {
            let data_start = align_up(out.len() as u64, align) as usize;
            out.resize(data_start, 0);
            for (t, &offset) in self.tensors.iter().zip(offsets.iter()) {
                if t.override_offset.is_none() {
                    let target = data_start + (offset as usize);
                    if out.len() < target {
                        out.resize(target, 0);
                    }
                    out.extend_from_slice(&t.payload);
                } else {
                    out.extend_from_slice(&t.payload);
                }
            }
        }

        out
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_value(out: &mut Vec<u8>, value: &GgufMetadataValue) {
    out.extend_from_slice(&value.value_type().as_u32().to_le_bytes());
    write_value_payload(out, value);
}

fn write_value_payload(out: &mut Vec<u8>, value: &GgufMetadataValue) {
    match value {
        GgufMetadataValue::U8(v) => out.push(*v),
        GgufMetadataValue::I8(v) => out.push(*v as u8),
        GgufMetadataValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Bool(v) => out.push(u8::from(*v)),
        GgufMetadataValue::String(s) => write_str(out, s),
        GgufMetadataValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Array(arr) => write_array_payload(out, arr),
    }
}

fn write_array_payload(out: &mut Vec<u8>, arr: &GgufMetadataArray) {
    out.extend_from_slice(&arr.element_type().as_u32().to_le_bytes());
    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    match arr {
        GgufMetadataArray::U8(vs) => out.extend_from_slice(vs),
        GgufMetadataArray::I8(vs) => out.extend(vs.iter().map(|&v| v as u8)),
        GgufMetadataArray::U16(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::I16(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::U32(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::I32(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::F32(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::Bool(vs) => out.extend(vs.iter().map(|&v| u8::from(v))),
        GgufMetadataArray::String(vs) => {
            for s in vs {
                write_str(out, s);
            }
        }
        GgufMetadataArray::U64(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::I64(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::F64(vs) => {
            for v in vs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufMetadataArray::Array(vs) => {
            for inner in vs {
                write_array_payload(out, inner);
            }
        }
    }
}

fn gpt2_byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut assigned = [false; 256];
    for b in 0x21..=0x7Eu8 {
        table[b as usize] = b as char;
        assigned[b as usize] = true;
    }
    for b in 0xA1..=0xACu8 {
        table[b as usize] = b as char;
        assigned[b as usize] = true;
    }
    for b in 0xAE..=0xFFu8 {
        table[b as usize] = b as char;
        assigned[b as usize] = true;
    }
    let mut next = 256u32;
    for b in 0..256usize {
        if !assigned[b] {
            table[b] = char::from_u32(next).expect("valid unicode scalar");
            next += 1;
        }
    }
    table
}

fn byte_encode(s: &str) -> String {
    let table = gpt2_byte_to_char_table();
    s.bytes().map(|b| table[b as usize]).collect()
}

fn build_synthetic_deepseek_tokenizer(
    pre: &str,
    add_bos: bool,
    include_hex_bytes: bool,
) -> GgufFile {
    let table = gpt2_byte_to_char_table();
    let mut tokens: Vec<String> = Vec::new();
    let mut token_types: Vec<i32> = Vec::new();

    // 0..3: control / special tokens
    let bos_id = 0u32;
    tokens.push("<｜begin▁of▁sentence｜>".to_string());
    token_types.push(GgufTokenType::Control.as_i32());

    let eos_id = 1u32;
    tokens.push("<｜end▁of▁sentence｜>".to_string());
    token_types.push(GgufTokenType::Control.as_i32());

    let pad_id = 2u32;
    tokens.push("<｜pad｜>".to_string());
    token_types.push(GgufTokenType::Control.as_i32());

    // Prefix overlap test: shorter special token vs longer special token
    tokens.push("<｜begin｜>".to_string());
    token_types.push(GgufTokenType::Control.as_i32());

    // User-defined token (matched even when parse_special == false)
    tokens.push("<user_tag>".to_string());
    token_types.push(GgufTokenType::UserDefined.as_i32());

    // Add single-byte GPT-2 tokens (skipping 0x00 when testing <0x00> hex byte fallback)
    for b in 0u16..256 {
        if include_hex_bytes && b == 0x00 {
            continue;
        }
        tokens.push(table[b as usize].to_string());
        token_types.push(GgufTokenType::Normal.as_i32());
    }

    if include_hex_bytes {
        tokens.push("<0x00>".to_string());
        token_types.push(GgufTokenType::Byte.as_i32());
    }

    // Merged BPE tokens
    let mut merges: Vec<String> = Vec::new();
    let mut add_merge = |left: &str, right: &str| {
        merges.push(format!("{left} {right}"));
        let merged = format!("{left}{right}");
        if !tokens.contains(&merged) {
            tokens.push(merged);
            token_types.push(GgufTokenType::Normal.as_i32());
        }
    };

    // Rank 0..: "ab" -> "abc", "he" -> "hel" -> "hell" -> "hello", "Ġw" -> "Ġwo" -> "Ġwor" -> "Ġworl" -> "Ġworld"
    // Also test merge priority: for "cab", if "ab" has lower rank than "ca", "ab" must merge first!
    add_merge("a", "b"); // rank 0
    add_merge("c", "a"); // rank 1
    add_merge("c", "ab"); // rank 2
    add_merge("h", "e");
    add_merge("he", "l");
    add_merge("hel", "l");
    add_merge("hell", "o");
    add_merge(&byte_encode(" "), "w");
    add_merge(&byte_encode(" w"), "o");
    add_merge(&byte_encode(" wo"), "r");
    add_merge(&byte_encode(" wor"), "l");
    add_merge(&byte_encode(" worl"), "d");

    // Multi-byte UTF-8 CJK token ("世" + "界" -> "世界")
    let shi = byte_encode("世");
    let jie = byte_encode("界");
    let shi_chars: Vec<String> = shi.chars().map(|c| c.to_string()).collect();
    add_merge(&shi_chars[0], &shi_chars[1]);
    add_merge(&format!("{}{}", shi_chars[0], shi_chars[1]), &shi_chars[2]);
    let jie_chars: Vec<String> = jie.chars().map(|c| c.to_string()).collect();
    add_merge(&jie_chars[0], &jie_chars[1]);
    add_merge(&format!("{}{}", jie_chars[0], jie_chars[1]), &jie_chars[2]);
    add_merge(&shi, &jie);

    // Digits "12" -> "123"
    add_merge("1", "2");
    add_merge("12", "3");

    let bytes = GgufBuilder::new()
        .kv(
            "tokenizer.ggml.model",
            GgufMetadataValue::String("gpt2".into()),
        )
        .kv("tokenizer.ggml.pre", GgufMetadataValue::String(pre.into()))
        .kv(
            "tokenizer.ggml.tokens",
            GgufMetadataValue::Array(GgufMetadataArray::String(tokens)),
        )
        .kv(
            "tokenizer.ggml.merges",
            GgufMetadataValue::Array(GgufMetadataArray::String(merges)),
        )
        .kv(
            "tokenizer.ggml.token_type",
            GgufMetadataValue::Array(GgufMetadataArray::I32(token_types)),
        )
        .kv(
            "tokenizer.ggml.bos_token_id",
            GgufMetadataValue::U32(bos_id),
        )
        .kv(
            "tokenizer.ggml.eos_token_id",
            GgufMetadataValue::U32(eos_id),
        )
        .kv(
            "tokenizer.ggml.padding_token_id",
            GgufMetadataValue::U32(pad_id),
        )
        .kv(
            "tokenizer.ggml.add_bos_token",
            GgufMetadataValue::Bool(add_bos),
        )
        .kv(
            "tokenizer.ggml.add_eos_token",
            GgufMetadataValue::Bool(false),
        )
        .build();

    GgufFile::from_bytes(&bytes).expect("synthetic tokenizer GGUF parses")
}

#[test]
fn ggml_type_table_matches_llama_cpp_4d2408eae() {
    // Reference: llama.cpp 4d2408eae ggml/include/ggml.h + ggml/src/ggml.c + ggml/src/ggml-common.h
    let expected: &[(u32, GgmlType, &str, usize, usize, bool)] = &[
        (0, GgmlType::F32, "f32", 1, 4, false),
        (1, GgmlType::F16, "f16", 1, 2, false),
        (2, GgmlType::Q4_0, "q4_0", 32, 18, true),
        (3, GgmlType::Q4_1, "q4_1", 32, 20, true),
        (6, GgmlType::Q5_0, "q5_0", 32, 22, true),
        (7, GgmlType::Q5_1, "q5_1", 32, 24, true),
        (8, GgmlType::Q8_0, "q8_0", 32, 34, true),
        (9, GgmlType::Q8_1, "q8_1", 32, 36, true),
        (10, GgmlType::Q2_K, "q2_K", 256, 84, true),
        (11, GgmlType::Q3_K, "q3_K", 256, 110, true),
        (12, GgmlType::Q4_K, "q4_K", 256, 144, true),
        (13, GgmlType::Q5_K, "q5_K", 256, 176, true),
        (14, GgmlType::Q6_K, "q6_K", 256, 210, true),
        (15, GgmlType::Q8_K, "q8_K", 256, 292, true),
        (16, GgmlType::Iq2Xxs, "iq2_xxs", 256, 66, true),
        (17, GgmlType::Iq2Xs, "iq2_xs", 256, 74, true),
        (18, GgmlType::Iq3Xxs, "iq3_xxs", 256, 98, true),
        (19, GgmlType::Iq1S, "iq1_s", 256, 50, true),
        (20, GgmlType::Iq4Nl, "iq4_nl", 32, 18, true),
        (21, GgmlType::Iq3S, "iq3_s", 256, 110, true),
        (22, GgmlType::Iq2S, "iq2_s", 256, 82, true),
        (23, GgmlType::Iq4Xs, "iq4_xs", 256, 136, true),
        (24, GgmlType::I8, "i8", 1, 1, false),
        (25, GgmlType::I16, "i16", 1, 2, false),
        (26, GgmlType::I32, "i32", 1, 4, false),
        (27, GgmlType::I64, "i64", 1, 8, false),
        (28, GgmlType::F64, "f64", 1, 8, false),
        (29, GgmlType::Iq1M, "iq1_m", 256, 56, true),
        (30, GgmlType::Bf16, "bf16", 1, 2, false),
        (34, GgmlType::Tq1_0, "tq1_0", 256, 54, true),
        (35, GgmlType::Tq2_0, "tq2_0", 256, 66, true),
        (39, GgmlType::Mxfp4, "mxfp4", 32, 17, true),
        (40, GgmlType::Nvfp4, "nvfp4", 64, 36, true),
        (41, GgmlType::Q1_0, "q1_0", 128, 18, true),
        (42, GgmlType::Q2_0, "q2_0", 64, 18, true),
        (43, GgmlType::F8E4m3, "f8_e4m3", 1, 1, false),
        (143, GgmlType::Ptq1_0, "ptq1_0", 128, 28, true),
    ];

    assert_eq!(GgmlType::ALL.len(), expected.len());
    for &(id, ty, name, blk_el, blk_bytes, quant) in expected {
        assert_eq!(GgmlType::from_u32(id), Ok(ty), "id {id}");
        assert_eq!(ty.as_u32(), id, "as_u32 for {name}");
        assert_eq!(ty.name(), name);
        assert_eq!(ty.block_elements(), blk_el, "block_elements for {name}");
        assert_eq!(ty.block_bytes(), blk_bytes, "block_bytes for {name}");
        assert_eq!(ty.is_quantized(), quant, "is_quantized for {name}");
    }

    // Removed legacy IDs and out-of-range IDs must fail with UnknownGgmlType.
    for removed_or_unknown in [4u32, 5, 31, 32, 33, 36, 37, 38, 44, 100, 142, 144, u32::MAX] {
        assert_eq!(
            GgmlType::from_u32(removed_or_unknown),
            Err(GgufError::UnknownGgmlType(removed_or_unknown))
        );
    }
}

#[test]
fn ggml_row_bytes_for_k2304_and_engram_256() {
    // K = 2304 = 9 * 256 = 72 * 32: critical 2-byte-aligned (% 4 == 2) stride check.
    let k = 2304u64;
    assert_eq!(GgmlType::Iq1S.row_bytes(k), Ok(450));
    assert_eq!(450 % 4, 2);
    assert_eq!(GgmlType::Iq1M.row_bytes(k), Ok(504));
    assert_eq!(GgmlType::Iq2Xxs.row_bytes(k), Ok(594));
    assert_eq!(594 % 4, 2);
    assert_eq!(GgmlType::Iq2Xs.row_bytes(k), Ok(666));
    assert_eq!(666 % 4, 2);
    assert_eq!(GgmlType::Iq2S.row_bytes(k), Ok(738));
    assert_eq!(738 % 4, 2);
    assert_eq!(GgmlType::Q8_0.row_bytes(k), Ok(2448));
    assert_eq!(GgmlType::Iq4Nl.row_bytes(k), Ok(1296));

    // Odd 32-element block counts also produce % 4 == 2 strides for Q8_0 and IQ4_NL.
    assert_eq!(GgmlType::Q8_0.row_bytes(96), Ok(102));
    assert_eq!(102 % 4, 2);
    assert_eq!(GgmlType::Iq4Nl.row_bytes(96), Ok(54));
    assert_eq!(54 % 4, 2);

    // Engram IQ4_NL row width for head_dim = 256 -> 8 * 18 = 144 B.
    assert_eq!(GgmlType::Iq4Nl.row_bytes(256), Ok(144));

    // Non-divisible row width must be refused.
    assert!(matches!(
        GgmlType::Iq1M.row_bytes(255),
        Err(GgufError::RowNotDivisibleByBlock { .. })
    ));
}

#[test]
fn single_shard_parses_all_metadata_types_and_alignments() {
    let bytes = GgufBuilder::new()
        .kv("k.u8", GgufMetadataValue::U8(7))
        .kv("k.i8", GgufMetadataValue::I8(-5))
        .kv("k.u16", GgufMetadataValue::U16(1024))
        .kv("k.i16", GgufMetadataValue::I16(-2048))
        .kv("k.u32", GgufMetadataValue::U32(99_092))
        .kv("k.i32", GgufMetadataValue::I32(-123_456))
        .kv("k.f32", GgufMetadataValue::F32(1.25))
        .kv("k.bool", GgufMetadataValue::Bool(true))
        .kv("k.str", GgufMetadataValue::String("deepseek41".into()))
        .kv("k.u64", GgufMetadataValue::U64(1u64 << 40))
        .kv("k.i64", GgufMetadataValue::I64(-(1i64 << 40)))
        .kv("k.f64", GgufMetadataValue::F64(3.5))
        .kv(
            "k.arr_u32",
            GgufMetadataValue::Array(GgufMetadataArray::U32(vec![2, 8, 14, 20])),
        )
        .kv(
            "k.arr_str",
            GgufMetadataValue::Array(GgufMetadataArray::String(vec!["a".into(), "bb".into()])),
        )
        .kv(
            "k.arr_bool",
            GgufMetadataValue::Array(GgufMetadataArray::Bool(vec![true, false, true])),
        )
        .tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![2304, 16, 4],
            GgmlType::Iq1M,
        )
        .tensor("output_norm.weight", vec![5120], GgmlType::F32)
        .build();

    let file = GgufFile::from_bytes(&bytes).expect("single shard parses");
    assert_eq!(file.version, GGUF_VERSION_3);
    assert_eq!(file.alignment, DEFAULT_GGUF_ALIGNMENT);
    assert_eq!(file.data_offset % DEFAULT_GGUF_ALIGNMENT, 0);
    assert_eq!(file.metadata("k.u8").and_then(|v| v.as_u8()), Some(7));
    assert_eq!(file.metadata("k.i8").and_then(|v| v.as_i8()), Some(-5));
    assert_eq!(file.metadata_u16("k.u16"), Some(1024));
    assert_eq!(file.metadata("k.i16").and_then(|v| v.as_i16()), Some(-2048));
    assert_eq!(file.metadata_u32("k.u32"), Some(99_092));
    assert_eq!(file.metadata_i32("k.i32"), Some(-123_456));
    assert_eq!(file.metadata_f32("k.f32"), Some(1.25));
    assert_eq!(file.metadata_bool("k.bool"), Some(true));
    assert_eq!(file.metadata_str("k.str"), Some("deepseek41"));
    assert_eq!(file.metadata_u64("k.u64"), Some(1u64 << 40));
    assert_eq!(
        file.metadata("k.i64").and_then(|v| v.as_i64()),
        Some(-(1i64 << 40))
    );
    assert_eq!(file.metadata("k.f64").and_then(|v| v.as_f64()), Some(3.5));
    assert_eq!(
        file.metadata("k.arr_u32").and_then(|v| v.as_u32_array()),
        Some(&[2u32, 8, 14, 20][..])
    );
    assert_eq!(
        file.metadata("k.arr_str").and_then(|v| v.as_string_array()),
        Some(&["a".to_string(), "bb".to_string()][..])
    );

    let t0 = file.tensor("blk.0.ffn_gate_exps.weight").expect("t0");
    assert_eq!(t0.ggml_type, GgmlType::Iq1M);
    assert_eq!(t0.dims, vec![2304, 16, 4]);
    assert_eq!(t0.byte_len, 504 * 16 * 4);
    assert_eq!(t0.relative_offset, 0);
    assert_eq!(t0.data_offset, file.data_offset);

    let t1 = file.tensor("output_norm.weight").expect("t1");
    assert_eq!(t1.byte_len, 5120 * 4);
    assert_eq!(t1.relative_offset, align_up(t0.byte_len, 32));
    assert_eq!(t1.data_offset, file.data_offset + t1.relative_offset);

    // Verify valid explicit alignments 16, 32, 64.
    for align in [16u32, 32, 64] {
        let aligned_bytes = GgufBuilder::new()
            .alignment(align)
            .tensor("w", vec![32, 2], GgmlType::Q8_0)
            .tensor("b", vec![16], GgmlType::F32)
            .build();
        let parsed = GgufFile::from_bytes(&aligned_bytes).expect("valid alignment parses");
        assert_eq!(parsed.alignment, u64::from(align));
        assert_eq!(parsed.data_offset % u64::from(align), 0);
        let b = parsed.tensor("b").expect("tensor b");
        assert_eq!(b.relative_offset % u64::from(align), 0);
        assert_eq!(b.data_offset, parsed.data_offset + b.relative_offset);
    }

    // Verify invalid alignments (< 16 or non-power-of-two) are rejected.
    for bad_align in [0u32, 1, 2, 4, 8, 15, 24, 48, 96] {
        let bad_bytes = GgufBuilder::new()
            .kv("general.alignment", GgufMetadataValue::U32(bad_align))
            .tensor("w", vec![4], GgmlType::F32)
            .build();
        assert_eq!(
            GgufFile::from_bytes(&bad_bytes).expect_err("bad alignment rejected"),
            GgufError::InvalidAlignment(u64::from(bad_align))
        );
    }
}

#[test]
fn negative_controls_reject_corrupt_single_shard_inputs() {
    // 1. Corrupt magic
    let mut bad_magic = GgufBuilder::new().build();
    bad_magic[0..4].copy_from_slice(b"GGML");
    assert_eq!(
        GgufFile::from_bytes(&bad_magic).expect_err("bad magic"),
        GgufError::InvalidMagic(*b"GGML")
    );

    // 2. Unsupported version 2
    let mut ver2 = GgufBuilder::new().build();
    ver2[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        GgufFile::from_bytes(&ver2).expect_err("version 2"),
        GgufError::UnsupportedVersion(2)
    );

    // 3. Truncated header (valid version 3, cut off mid-tensor_count)
    let valid_empty = GgufBuilder::new().build();
    assert!(matches!(
        GgufFile::from_bytes(&valid_empty[..10]),
        Err(GgufError::Truncated { .. })
    ));

    // 4. Truncated KV section
    let with_kv = GgufBuilder::new()
        .kv(
            "general.name",
            GgufMetadataValue::String("demo-model".into()),
        )
        .build();
    assert!(matches!(
        GgufFile::from_bytes(&with_kv[..with_kv.len() - 3]),
        Err(GgufError::Truncated { .. })
    ));

    // 5. Truncated tensor descriptor
    let with_tensor = GgufBuilder::new()
        .tensor("blk.0.attn_q.weight", vec![256, 2], GgmlType::Q5_K)
        .build();
    // Slice inside the tensor info block before data_offset.
    let parsed_ok = GgufFile::from_bytes(&with_tensor).expect("valid reference");
    let mid_header = (parsed_ok.data_offset as usize) - 20;
    assert!(matches!(
        GgufFile::from_bytes(&with_tensor[..mid_header]),
        Err(GgufError::Truncated { .. })
    ));

    // 6. Tensor payload extending past EOF
    assert!(matches!(
        GgufFile::from_bytes(&with_tensor[..with_tensor.len() - 1]),
        Err(GgufError::TensorOutOfBounds { .. })
    ));

    // 7. Unknown ggml_type
    let unknown_type = GgufBuilder::new()
        .tensor_raw("bad.weight", vec![32], 999, vec![0u8; 64], None)
        .build();
    assert_eq!(
        GgufFile::from_bytes(&unknown_type).expect_err("unknown ggml type"),
        GgufError::UnknownGgmlType(999)
    );

    // 8. u64 offset overflow
    let offset_overflow = GgufBuilder::new()
        .tensor_raw(
            "overflow.weight",
            vec![32],
            GgmlType::F32.as_u32(),
            vec![0u8; 128],
            Some(u64::MAX - 31),
        )
        .build();
    assert!(matches!(
        GgufFile::from_bytes(&offset_overflow),
        Err(GgufError::SizeOverflow { .. })
    ));

    // 9. Shape / byte-size overflow
    let shape_overflow = GgufBuilder::new()
        .tensor_raw(
            "huge.weight",
            vec![1u64 << 32, 1u64 << 32],
            GgmlType::F32.as_u32(),
            vec![],
            Some(0),
        )
        .build();
    assert!(matches!(
        GgufFile::from_bytes(&shape_overflow),
        Err(GgufError::SizeOverflow { .. })
    ));

    // 10. Duplicate tensor name inside one shard
    let dup_in_shard = GgufBuilder::new()
        .tensor("dup.weight", vec![32], GgmlType::F32)
        .tensor("dup.weight", vec![32], GgmlType::F32)
        .build();
    assert_eq!(
        GgufFile::from_bytes(&dup_in_shard).expect_err("duplicate tensor"),
        GgufError::DuplicateTensor("dup.weight".into())
    );
}

#[test]
fn multi_shard_open_discovery_ple_and_negative_controls() {
    let dir = TempDir::new("gguf-shards");
    let subdir = dir.path().join("IQ1_M");
    fs::create_dir_all(&subdir).expect("create subdir");

    let s1_path = subdir.join("model-00001-of-00003.gguf");
    let s2_path = subdir.join("model-00002-of-00003.gguf");
    let s3_path = subdir.join("model-00003-of-00003.gguf");
    let ple_path = dir.path().join("Engram-IQ4_NL.gguf");

    let s1 = GgufBuilder::new()
        .kv(
            "general.architecture",
            GgufMetadataValue::String("deepseek41".into()),
        )
        .kv("split.no", GgufMetadataValue::U16(0))
        .kv("split.count", GgufMetadataValue::U16(3))
        .kv("split.tensors.count", GgufMetadataValue::I32(6))
        .tensor("token_embd.weight", vec![256, 4], GgmlType::Q8_0)
        .tensor("blk.0.attn_norm.weight", vec![256], GgmlType::F32)
        .build();
    let s2 = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(1))
        .kv("split.count", GgufMetadataValue::U16(3))
        .kv("split.tensors.count", GgufMetadataValue::I32(6))
        .tensor(
            "blk.1.ffn_gate_exps.weight",
            vec![2304, 4, 2],
            GgmlType::Iq1M,
        )
        .tensor("blk.1.attn_norm.weight", vec![256], GgmlType::F32)
        .build();
    let s3 = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(2))
        .kv("split.count", GgufMetadataValue::U16(3))
        .kv("split.tensors.count", GgufMetadataValue::I32(6))
        .tensor("output_norm.weight", vec![256], GgmlType::F32)
        .tensor("output.weight", vec![256, 4], GgmlType::Q5_K)
        .build();
    let ple = GgufBuilder::new()
        .tensor(PLE_TENSOR_NAME, vec![256, 8], GgmlType::Iq4Nl)
        .build();

    fs::write(&s1_path, &s1).expect("write shard 1");
    fs::write(&s2_path, &s2).expect("write shard 2");
    fs::write(&s3_path, &s3).expect("write shard 3");
    fs::write(&ple_path, &ple).expect("write ple shard");

    assert!(!is_ple_only_shard(&s1_path).expect("probe shard 1"));
    assert!(is_ple_only_shard(&ple_path).expect("probe ple shard"));

    // Auto-discovery from shard 1 finds all 3 shards + parent-root PLE shard.
    let discovered = discover_gguf_shards(&s1_path).expect("discover from shard 1");
    assert_eq!(
        discovered.backbone_shards,
        vec![s1_path.clone(), s2_path.clone(), s3_path.clone()]
    );
    assert_eq!(discovered.ple_shard, Some(ple_path.clone()));

    // Auto-discovery from directory resolves the single build + parent PLE shard.
    let discovered_dir = discover_gguf_shards(&subdir).expect("discover from dir");
    assert_eq!(discovered_dir.backbone_shards, discovered.backbone_shards);
    assert_eq!(discovered_dir.ple_shard, Some(ple_path.clone()));

    // Open shard set + auxiliary PLE shard.
    let set = GgufShardSet::open_with_auxiliary(&s1_path, std::slice::from_ref(&ple_path))
        .expect("open 3 shards + PLE");
    assert_eq!(set.backbone_shards().len(), 3);
    assert_eq!(set.auxiliary_shards().len(), 1);
    assert_eq!(set.tensor_count(), 7);
    let t_moe = set
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("moe tensor");
    assert_eq!(t_moe.shard_index, 1);
    assert!(!t_moe.is_auxiliary);
    let t_ple = set.tensor(PLE_TENSOR_NAME).expect("ple tensor");
    assert_eq!(t_ple.shard_index, 3);
    assert!(t_ple.is_auxiliary);
    assert_eq!(t_ple.info.byte_len, 144 * 8);
    assert_eq!(
        set.total_tensor_bytes(),
        set.backbone_tensor_bytes() + t_ple.info.byte_len
    );

    // Negative control: opening shard 2 directly must fail with InvalidSplitIndex.
    assert!(matches!(
        GgufShardSet::open(&s2_path),
        Err(GgufError::InvalidSplitIndex {
            expected: 0,
            actual: Some(1),
            ..
        })
    ));

    // Negative control: duplicate tensor across shards.
    let dup_s2 = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(1))
        .kv("split.count", GgufMetadataValue::U16(3))
        .kv("split.tensors.count", GgufMetadataValue::I32(6))
        .tensor("token_embd.weight", vec![256, 4], GgmlType::Q8_0)
        .tensor("blk.1.attn_norm.weight", vec![256], GgmlType::F32)
        .build();
    let dup_err = GgufShardSet::from_files(
        vec![
            GgufFile::from_bytes(&s1).unwrap(),
            GgufFile::from_bytes(&dup_s2).unwrap(),
            GgufFile::from_bytes(&s3).unwrap(),
        ],
        vec![],
    )
    .expect_err("duplicate tensor across shards rejected");
    assert_eq!(
        dup_err,
        GgufError::DuplicateTensor("token_embd.weight".into())
    );

    // Negative control: mismatched split.tensors.count.
    let bad_count_s1 = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(0))
        .kv("split.count", GgufMetadataValue::U16(3))
        .kv("split.tensors.count", GgufMetadataValue::I32(99))
        .tensor("token_embd.weight", vec![256, 4], GgmlType::Q8_0)
        .tensor("blk.0.attn_norm.weight", vec![256], GgmlType::F32)
        .build();
    let count_err = GgufShardSet::from_files(
        vec![
            GgufFile::from_bytes(&bad_count_s1).unwrap(),
            GgufFile::from_bytes(&s2).unwrap(),
            GgufFile::from_bytes(&s3).unwrap(),
        ],
        vec![],
    )
    .expect_err("tensor count mismatch rejected");
    assert_eq!(
        count_err,
        GgufError::TensorCountMismatch {
            expected: 99,
            actual: 6,
        }
    );

    // Negative control: missing split shard on disk.
    fs::remove_file(&s2_path).expect("remove shard 2");
    assert!(matches!(
        GgufShardSet::open(&s1_path),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 3,
            ..
        })
    ));

    // Negative control: ambiguous directory with two backbone builds.
    let other_backbone = subdir.join("other-model.gguf");
    let other_bytes = GgufBuilder::new()
        .tensor("output_norm.weight", vec![64], GgmlType::F32)
        .build();
    fs::write(&other_backbone, &other_bytes).expect("write second backbone");
    assert!(matches!(
        discover_gguf_shards(&subdir),
        Err(GgufError::AmbiguousBackbone { candidates, .. }) if candidates.len() == 2
    ));
}

#[test]
fn tokenizer_deepseek_pretokenizer_split_matches_llama_vocab() {
    for pre in ["deepseek-v3", "deepseek-v4"] {
        let pre_tok = GgufPreTokenizer::from_name(pre).expect("pre-tokenizer resolves");

        // Digit runs grouped by 1..3 from the left.
        assert_eq!(
            pre_tok.split("1234567").expect("split digits"),
            vec!["123", "456", "7"]
        );
        assert_eq!(
            pre_tok.split("abc1234def").expect("split mixed digits"),
            vec!["abc", "123", "4", "def"]
        );

        // CJK runs (Unified + Hiragana + Katakana) isolated from English, digits, and punctuation.
        assert_eq!(
            pre_tok.split("Hello世界1234你好!").expect("split cjk"),
            vec!["Hello", "世界", "123", "4", "你好", "!"]
        );
        assert_eq!(
            pre_tok.split("testひらがなカタカナok").expect("split kana"),
            vec!["test", "ひらがなカタカナ", "ok"]
        );

        // ASCII punctuation + ASCII letters rule: `[!"#$%&'...][A-Za-z]+`.
        assert_eq!(
            pre_tok.split("/usr/bin/env").expect("split path"),
            vec!["/usr", "/bin", "/env"]
        );
        assert_eq!(
            pre_tok.split("foo.bar_baz").expect("split ident"),
            vec!["foo", ".bar", "_baz"]
        );
        assert_eq!(
            pre_tok.split("don't").expect("split contraction"),
            vec!["don", "'t"]
        );

        // Whitespace and newline handling: `\s*[\r\n]+|\s+(?!\S)|\s+`.
        assert_eq!(
            pre_tok.split("hello   world").expect("split spaces"),
            vec!["hello", "  ", " world"]
        );
        assert_eq!(
            pre_tok.split("line1  \n\n  line2").expect("split newlines"),
            vec!["line", "1", "  \n\n", " ", " line", "2"]
        );
        assert_eq!(
            pre_tok.split(" !!!\r\n").expect("split punct crlf"),
            vec![" !!!\r\n"]
        );
    }
}

#[test]
fn tokenizer_bpe_merges_specials_byte_fallback_streaming_and_no_double_bos() {
    let gguf = build_synthetic_deepseek_tokenizer("deepseek-v3", true, true);
    let tok = GgufTokenizer::from_gguf(&gguf).expect("construct GGUF tokenizer");

    assert_eq!(tok.bos_token_id(), Some(0));
    assert_eq!(tok.eos_token_id(), Some(1));
    assert_eq!(tok.padding_token_id(), Some(2));
    assert!(tok.add_bos_token());
    assert!(!tok.add_eos_token());

    // Merge priority: "cab" must merge "ab" (rank 0) then "c"+"ab" (rank 2) -> single "cab" token.
    let cab_ids = tok.encode("cab", false).expect("encode cab");
    assert_eq!(cab_ids.len(), 1);
    assert_eq!(tok.token_text(cab_ids[0]), Some("cab"));

    // Longest-match special token splitting: `<｜begin▁of▁sentence｜>` vs `<｜begin｜>`.
    let spec_ids = tok
        .encode(
            "<｜begin▁of▁sentence｜>hello world<｜begin｜><｜end▁of▁sentence｜>",
            false,
        )
        .expect("encode specials");
    assert_eq!(spec_ids[0], 0);
    assert_eq!(spec_ids[1], tok.token_id("hello").expect("hello token"));
    assert_eq!(
        spec_ids[2],
        tok.token_id(&byte_encode(" world")).expect(" world token")
    );
    assert_eq!(spec_ids[3], 3); // <｜begin｜>
    assert_eq!(spec_ids[4], 1); // <｜end▁of▁sentence｜>

    // No double-BOS when input already starts with BOS!
    let with_bos_once = tok
        .encode("<｜begin▁of▁sentence｜>hello", true)
        .expect("encode with leading BOS");
    assert_eq!(
        with_bos_once,
        vec![0, tok.token_id("hello").expect("hello")]
    );

    // When input does NOT start with BOS, add_special = true prepends exactly one BOS.
    let auto_bos = tok.encode("hello", true).expect("encode with auto BOS");
    assert_eq!(auto_bos, vec![0, tok.token_id("hello").expect("hello")]);

    // parse_special = false ignores CONTROL tokens but still matches USER_DEFINED tokens.
    let no_parse_special = tok
        .encode_with_options(
            "<user_tag><｜end▁of▁sentence｜>",
            EncodeOptions {
                add_bos: false,
                add_eos: false,
                parse_special: false,
            },
        )
        .expect("encode with parse_special=false");
    assert_eq!(no_parse_special[0], 4); // <user_tag> is UserDefined
    assert!(!no_parse_special.contains(&1)); // CONTROL token split into ordinary bytes

    // Byte fallback via `<0x00>` TokenType::Byte token for NUL byte.
    let nul_ids = tok
        .encode("a\0b", false)
        .expect("encode NUL via byte fallback");
    assert_eq!(tok.decode(&nul_ids).expect("decode NUL"), "a\0b");

    // Round-trip encode/decode across ASCII, CJK, digits, emoji, punctuation, newlines.
    let sample = "Hello world! 世界123456\n🚀 tab\there";
    let ids = tok.encode(sample, false).expect("encode sample");
    assert_eq!(tok.decode(&ids).expect("decode sample"), sample);

    // Incremental streaming UTF-8 decoder reassembles split multi-byte UTF-8 (emoji 🚀 = 4 bytes).
    let emoji = "🚀";
    let emoji_ids = tok.encode(emoji, false).expect("encode emoji");
    assert_eq!(emoji_ids.len(), 4, "emoji splits into 4 single-byte tokens");
    let mut stream = GgufStreamingDecoder::new(true);
    assert_eq!(stream.push(&tok, emoji_ids[0]).expect("b0"), "");
    assert_eq!(stream.push(&tok, emoji_ids[1]).expect("b1"), "");
    assert_eq!(stream.push(&tok, emoji_ids[2]).expect("b2"), "");
    assert!(stream.has_pending());
    assert_eq!(stream.push(&tok, emoji_ids[3]).expect("b3"), "🚀");
    assert!(!stream.has_pending());
    assert_eq!(stream.finish(), "");

    // Unknown token id on decode must return typed error.
    assert!(matches!(
        tok.decode(&[999_999]),
        Err(GgufTokenizerError::UnknownTokenId(999_999))
    ));
}

#[test]
fn auxiliary_ple_override_and_tokenizer_error_paths() {
    // Auxiliary PLE shard overrides an in-backbone per_layer_token_embd.weight,
    // but a second auxiliary PLE shard must be rejected as DuplicateTensor.
    let backbone = GgufFile::from_bytes(
        &GgufBuilder::new()
            .tensor("output_norm.weight", vec![64], GgmlType::F32)
            .tensor(PLE_TENSOR_NAME, vec![256, 4], GgmlType::Bf16)
            .build(),
    )
    .expect("backbone parses");
    let ple_aux_1 = GgufFile::from_bytes(
        &GgufBuilder::new()
            .tensor(PLE_TENSOR_NAME, vec![256, 4], GgmlType::Iq4Nl)
            .build(),
    )
    .expect("ple aux 1 parses");
    let ple_aux_2 = ple_aux_1.clone();

    let overridden = GgufShardSet::from_files(vec![backbone.clone()], vec![ple_aux_1.clone()])
        .expect("auxiliary PLE overrides backbone PLE");
    let ple_entry = overridden.tensor(PLE_TENSOR_NAME).expect("ple registered");
    assert!(ple_entry.is_auxiliary);
    assert_eq!(ple_entry.info.ggml_type, GgmlType::Iq4Nl);
    assert_eq!(overridden.backbone_tensor_bytes(), 64 * 4);

    assert_eq!(
        GgufShardSet::from_files(vec![backbone], vec![ple_aux_1, ple_aux_2])
            .expect_err("duplicate auxiliary PLE rejected"),
        GgufError::DuplicateTensor(PLE_TENSOR_NAME.into())
    );

    // Tokenizer negative controls: unsupported model, unsupported pre, out-of-range BOS id.
    let spm_gguf = GgufFile::from_bytes(
        &GgufBuilder::new()
            .kv(
                "tokenizer.ggml.model",
                GgufMetadataValue::String("llama".into()),
            )
            .build(),
    )
    .expect("spm header parses");
    assert_eq!(
        GgufTokenizer::from_gguf(&spm_gguf).err(),
        Some(GgufTokenizerError::UnsupportedModel("llama".into()))
    );

    let bad_pre_gguf = GgufFile::from_bytes(
        &GgufBuilder::new()
            .kv(
                "tokenizer.ggml.model",
                GgufMetadataValue::String("gpt2".into()),
            )
            .kv(
                "tokenizer.ggml.pre",
                GgufMetadataValue::String("nonexistent".into()),
            )
            .build(),
    )
    .expect("bad pre header parses");
    assert_eq!(
        GgufTokenizer::from_gguf(&bad_pre_gguf).err(),
        Some(GgufTokenizerError::UnsupportedPreTokenizer(
            "nonexistent".into()
        ))
    );

    let bad_bos_gguf = GgufFile::from_bytes(
        &GgufBuilder::new()
            .kv(
                "tokenizer.ggml.model",
                GgufMetadataValue::String("gpt2".into()),
            )
            .kv(
                "tokenizer.ggml.pre",
                GgufMetadataValue::String("deepseek-v4".into()),
            )
            .kv(
                "tokenizer.ggml.tokens",
                GgufMetadataValue::Array(GgufMetadataArray::String(vec!["a".into()])),
            )
            .kv(
                "tokenizer.ggml.merges",
                GgufMetadataValue::Array(GgufMetadataArray::String(vec![])),
            )
            .kv("tokenizer.ggml.bos_token_id", GgufMetadataValue::U32(99))
            .build(),
    )
    .expect("bad bos header parses");
    assert_eq!(
        GgufTokenizer::from_gguf(&bad_bos_gguf).err(),
        Some(GgufTokenizerError::TokenIdOutOfRange {
            key: "tokenizer.ggml.bos_token_id",
            id: 99,
            vocab_size: 1,
        })
    );

    // Streaming decoder flushes incomplete trailing multi-byte UTF-8 as U+FFFD on finish().
    let ds4_gguf = build_synthetic_deepseek_tokenizer("deepseek-v4", false, false);
    let ds4_tok = GgufTokenizer::from_gguf(&ds4_gguf).expect("deepseek-v4 tokenizer parses");
    let emoji_ids = ds4_tok.encode("🚀", false).expect("encode emoji");
    let mut stream = GgufStreamingDecoder::new(true);
    assert_eq!(stream.push(&ds4_tok, emoji_ids[0]).expect("b0"), "");
    assert_eq!(stream.push(&ds4_tok, emoji_ids[1]).expect("b1"), "");
    assert!(stream.has_pending());
    assert_eq!(stream.finish(), "\u{FFFD}");
    assert!(!stream.has_pending());

    // All supported pre-tokenizer profiles compile and split non-empty input cleanly.
    for profile in [
        "deepseek-v3",
        "deepseek-v4",
        "llama3",
        "qwen2",
        "qwen35",
        "qwen4",
        "gpt-2",
        "gpt-4o",
        "default",
    ] {
        let pt = GgufPreTokenizer::from_name(profile).expect("profile compiles");
        let pieces = pt.split("Hello, world! 12345").expect("profile splits");
        assert_eq!(
            pieces.concat(),
            "Hello, world! 12345",
            "roundtrip for {profile}"
        );
    }
}

struct SyntheticQwen4ExpSplit {
    shard1_path: PathBuf,
    shard2_path: PathBuf,
    shard1_bytes: Vec<u8>,
    backbone_tensor_bytes: u64,
    ple_tensor_bytes: u64,
}

fn build_synthetic_qwen4exp_split_ple(dir: &Path, write_shard2: bool) -> SyntheticQwen4ExpSplit {
    let shard1_path = dir.join("Qwen3.8-Flash-Next-IQ1_M-00001-of-00002.gguf");
    let shard2_path = dir.join("Qwen3.8-Flash-Next-IQ1_M-00002-of-00002.gguf");

    let shard1_bytes = GgufBuilder::new()
        .kv(
            "general.architecture",
            GgufMetadataValue::String("qwen4exp".into()),
        )
        .kv("split.no", GgufMetadataValue::U16(0))
        .kv("split.count", GgufMetadataValue::U16(2))
        .kv("split.tensors.count", GgufMetadataValue::I32(6))
        .tensor("token_embd.weight", vec![256, 4], GgmlType::Q8_0)
        .tensor("blk.0.ssm_a", vec![32], GgmlType::F32)
        .tensor("blk.1.ple_conv1d.weight", vec![4, 64], GgmlType::F16)
        .tensor("output_norm.weight", vec![256], GgmlType::F32)
        .tensor("output.weight", vec![256, 4], GgmlType::Q6_K)
        .build();

    // IQ4_NL row width for ple_head_dim = 160 is 5 * 18 = 90 B (% 4 == 2).
    let shard2_bytes = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(1))
        .kv("split.count", GgufMetadataValue::U16(2))
        .kv("split.tensors.count", GgufMetadataValue::I32(6))
        .tensor(PLE_TENSOR_NAME, vec![160, 16], GgmlType::Iq4Nl)
        .build();

    fs::write(&shard1_path, &shard1_bytes).expect("write qwen4exp shard 1");
    if write_shard2 {
        fs::write(&shard2_path, &shard2_bytes).expect("write qwen4exp shard 2");
    }

    let s1 = GgufFile::from_bytes(&shard1_bytes).expect("parse shard 1");
    let s2 = GgufFile::from_bytes(&shard2_bytes).expect("parse shard 2");
    let backbone_tensor_bytes: u64 = s1.tensors.iter().map(|t| t.byte_len).sum();
    let ple_tensor_bytes = s2.tensor(PLE_TENSOR_NAME).expect("ple tensor").byte_len;
    assert_eq!(ple_tensor_bytes, 90 * 16);

    SyntheticQwen4ExpSplit {
        shard1_path,
        shard2_path,
        shard1_bytes,
        backbone_tensor_bytes,
        ple_tensor_bytes,
    }
}

fn build_synthetic_qwen3vl_merger_mmproj(
    matrix_ty: GgmlType,
    pos_embd_ty: GgmlType,
    use_spatial_merge_size: bool,
) -> GgufBuilder {
    let mut b = GgufBuilder::new()
        .kv(
            "general.architecture",
            GgufMetadataValue::String("clip".into()),
        )
        .kv("general.type", GgufMetadataValue::String("mmproj".into()))
        .kv(
            "clip.projector_type",
            GgufMetadataValue::String("qwen3vl_merger".into()),
        )
        .kv("clip.has_vision_encoder", GgufMetadataValue::Bool(true))
        .kv("clip.vision.embedding_length", GgufMetadataValue::U32(1152))
        .kv("clip.vision.block_count", GgufMetadataValue::U32(27))
        .kv(
            "clip.vision.attention.head_count",
            GgufMetadataValue::U32(16),
        )
        .kv(
            "clip.vision.feed_forward_length",
            GgufMetadataValue::U32(4304),
        )
        .kv("clip.vision.patch_size", GgufMetadataValue::U32(16))
        .kv("clip.vision.image_size", GgufMetadataValue::U32(768))
        .kv(
            "clip.vision.image_mean",
            GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
        )
        .kv(
            "clip.vision.image_std",
            GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
        )
        .kv(
            "clip.vision.attention.layer_norm_epsilon",
            GgufMetadataValue::F32(1e-6),
        )
        .kv("clip.vision.projection_dim", GgufMetadataValue::U32(2560))
        .tensor("v.patch_embd.weight", vec![16, 16, 3, 4], GgmlType::F32)
        .tensor("v.patch_embd.weight.1", vec![16, 16, 3, 4], GgmlType::F32)
        .tensor("v.position_embd.weight", vec![256, 16], pos_embd_ty)
        .tensor("v.blk.0.ln1.weight", vec![32], GgmlType::F32)
        .tensor("v.blk.0.attn_qkv.weight", vec![32, 96], matrix_ty)
        .tensor("v.blk.0.attn_out.weight", vec![32, 32], matrix_ty)
        .tensor("mm.0.weight", vec![32, 32], matrix_ty)
        .tensor("mm.2.weight", vec![32, 32], matrix_ty);

    if use_spatial_merge_size {
        b = b.kv("clip.vision.spatial_merge_size", GgufMetadataValue::U32(2));
    }
    b
}

fn build_synthetic_qwen4_tokenizer(pre: &str, add_bos: bool) -> GgufFile {
    let table = gpt2_byte_to_char_table();
    let mut tokens: Vec<String> = Vec::new();
    let mut token_types: Vec<i32> = Vec::new();

    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|image_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    for s in specials {
        tokens.push(s.to_string());
        token_types.push(GgufTokenType::Control.as_i32());
    }

    for b in 0u16..256 {
        tokens.push(table[b as usize].to_string());
        token_types.push(GgufTokenType::Normal.as_i32());
    }

    // Add a direct whole-word token WITHOUT a BPE merge ("fn") to distinguish
    // `ignore_merges = true` ("qwen4") from `ignore_merges = false` ("qwen35").
    tokens.push("fn".to_string());
    token_types.push(GgufTokenType::Normal.as_i32());

    let mut merges: Vec<String> = Vec::new();
    let mut add_merge = |left: &str, right: &str| {
        merges.push(format!("{left} {right}"));
        let merged = format!("{left}{right}");
        if !tokens.contains(&merged) {
            tokens.push(merged);
            token_types.push(GgufTokenType::Normal.as_i32());
        }
    };

    // Normal merges for English/code/CJK.
    add_merge("d", "e");
    add_merge("de", "f");
    add_merge(&byte_encode(" "), "m");
    add_merge(&byte_encode(" m"), "a");
    add_merge(&byte_encode(" ma"), "i");
    add_merge(&byte_encode(" mai"), "n");
    let zhong = byte_encode("中");
    let zc: Vec<String> = zhong.chars().map(|c| c.to_string()).collect();
    add_merge(&zc[0], &zc[1]);
    add_merge(&format!("{}{}", zc[0], zc[1]), &zc[2]);
    let wen = byte_encode("文");
    let wc: Vec<String> = wen.chars().map(|c| c.to_string()).collect();
    add_merge(&wc[0], &wc[1]);
    add_merge(&format!("{}{}", wc[0], wc[1]), &wc[2]);
    add_merge(&zhong, &wen);

    let bytes = GgufBuilder::new()
        .kv(
            "tokenizer.ggml.model",
            GgufMetadataValue::String("gpt2".into()),
        )
        .kv("tokenizer.ggml.pre", GgufMetadataValue::String(pre.into()))
        .kv(
            "tokenizer.ggml.tokens",
            GgufMetadataValue::Array(GgufMetadataArray::String(tokens)),
        )
        .kv(
            "tokenizer.ggml.merges",
            GgufMetadataValue::Array(GgufMetadataArray::String(merges)),
        )
        .kv(
            "tokenizer.ggml.token_type",
            GgufMetadataValue::Array(GgufMetadataArray::I32(token_types)),
        )
        .kv("tokenizer.ggml.bos_token_id", GgufMetadataValue::U32(1))
        .kv("tokenizer.ggml.eos_token_id", GgufMetadataValue::U32(2))
        .kv("tokenizer.ggml.padding_token_id", GgufMetadataValue::U32(0))
        .kv(
            "tokenizer.ggml.add_bos_token",
            GgufMetadataValue::Bool(add_bos),
        )
        .kv(
            "tokenizer.ggml.add_eos_token",
            GgufMetadataValue::Bool(false),
        )
        .build();

    GgufFile::from_bytes(&bytes).expect("synthetic qwen4 tokenizer GGUF parses")
}

#[test]
fn split_ple_partitioning_explicit_override_and_missing_shard_controls() {
    let dir = TempDir::new("split-ple");
    let quant_dir = dir.path().join("IQ1_M");
    fs::create_dir_all(&quant_dir).expect("create quant dir");
    let split = build_synthetic_qwen4exp_split_ple(&quant_dir, true);

    // 1. Standard 2-shard split-PLE open partitions Shard 2 out of backbone_shards().
    let discovered = discover_gguf_shards(&quant_dir).expect("discover 2-shard split-PLE");
    assert_eq!(
        discovered.backbone_shards,
        vec![split.shard1_path.clone(), split.shard2_path.clone()]
    );
    assert_eq!(discovered.ple_shard, None);

    let set = GgufShardSet::open(&split.shard1_path).expect("open 2-shard split-PLE");
    assert_eq!(set.backbone_shards().len(), 1);
    assert_eq!(set.auxiliary_shards().len(), 1);
    assert_eq!(set.tensor_count(), 6);
    assert_eq!(set.backbone_tensor_bytes(), split.backbone_tensor_bytes);
    assert_eq!(
        set.total_tensor_bytes(),
        split.backbone_tensor_bytes + split.ple_tensor_bytes
    );

    let t_emb = set.tensor("token_embd.weight").expect("token_embd");
    assert_eq!(t_emb.shard_index, 0);
    assert!(!t_emb.is_auxiliary);
    let t_ple = set.tensor(PLE_TENSOR_NAME).expect("split PLE tensor");
    assert_eq!(t_ple.shard_index, 1);
    assert!(t_ple.is_auxiliary);
    assert_eq!(t_ple.info.ggml_type, GgmlType::Iq4Nl);
    assert_eq!(t_ple.info.byte_len, split.ple_tensor_bytes);

    // 2. Explicit --ple overrides discovered Shard 2 cleanly without DuplicateTensor.
    let explicit_ple_path = dir.path().join("explicit-ple-bf16.gguf");
    let explicit_ple_bytes = GgufBuilder::new()
        .tensor(PLE_TENSOR_NAME, vec![160, 16], GgmlType::Bf16)
        .build();
    fs::write(&explicit_ple_path, &explicit_ple_bytes).expect("write explicit ple");
    assert_eq!(
        discover_gguf_shards(&quant_dir)
            .expect("discover with parent ple present")
            .ple_shard,
        None
    );

    let overridden = GgufShardSet::open_with_auxiliary(
        &split.shard1_path,
        std::slice::from_ref(&explicit_ple_path),
    )
    .expect("explicit --ple overrides Shard 2");
    assert_eq!(overridden.backbone_shards().len(), 1);
    assert_eq!(overridden.auxiliary_shards().len(), 1);
    assert_eq!(
        overridden.backbone_tensor_bytes(),
        split.backbone_tensor_bytes
    );
    let overridden_ple = overridden.tensor(PLE_TENSOR_NAME).expect("overridden ple");
    assert_eq!(overridden_ple.shard_index, 1);
    assert!(overridden_ple.is_auxiliary);
    assert_eq!(overridden_ple.info.ggml_type, GgmlType::Bf16);
    assert_eq!(overridden_ple.info.byte_len, 160 * 16 * 2);

    // Negative control: two explicit --ple shards still rejected as DuplicateTensor.
    assert_eq!(
        GgufShardSet::open_with_auxiliary(
            &split.shard1_path,
            &[explicit_ple_path.clone(), explicit_ple_path.clone()],
        )
        .expect_err("duplicate explicit --ple rejected"),
        GgufError::DuplicateTensor(PLE_TENSOR_NAME.into())
    );

    // 3. 3-shard split where middle shard (split.no = 1) is PLE-only and Shard 3 (split.no = 2)
    // is backbone: remaining backbone shards reindex contiguously to 0..2.
    let s3_1 = GgufFile::from_bytes(
        &GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(0))
            .kv("split.count", GgufMetadataValue::U16(3))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor("token_embd.weight", vec![256, 2], GgmlType::Q8_0)
            .build(),
    )
    .expect("s3_1");
    let s3_2 = GgufFile::from_bytes(
        &GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(1))
            .kv("split.count", GgufMetadataValue::U16(3))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor(PLE_TENSOR_NAME, vec![160, 8], GgmlType::Iq4Nl)
            .build(),
    )
    .expect("s3_2");
    let s3_3 = GgufFile::from_bytes(
        &GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(2))
            .kv("split.count", GgufMetadataValue::U16(3))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor("output_norm.weight", vec![256], GgmlType::F32)
            .build(),
    )
    .expect("s3_3");
    let reindexed = GgufShardSet::from_files(vec![s3_1, s3_2, s3_3], vec![])
        .expect("3-shard middle-PLE partitions cleanly");
    assert_eq!(reindexed.backbone_shards().len(), 2);
    assert_eq!(reindexed.auxiliary_shards().len(), 1);
    assert_eq!(
        reindexed
            .tensor("token_embd.weight")
            .expect("s0")
            .shard_index,
        0
    );
    assert_eq!(
        reindexed
            .tensor("output_norm.weight")
            .expect("s2 reindexed to 1")
            .shard_index,
        1
    );
    assert!(!reindexed.tensor("output_norm.weight").unwrap().is_auxiliary);
    assert_eq!(
        reindexed.tensor(PLE_TENSOR_NAME).expect("ple").shard_index,
        2
    );
    assert!(reindexed.tensor(PLE_TENSOR_NAME).unwrap().is_auxiliary);

    // 4. Validation of split.no / split.count / split.tensors.count runs BEFORE partitioning.
    let bad_s2_no = GgufFile::from_bytes(
        &GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(2))
            .kv("split.count", GgufMetadataValue::U16(2))
            .kv("split.tensors.count", GgufMetadataValue::I32(6))
            .tensor(PLE_TENSOR_NAME, vec![160, 16], GgmlType::Iq4Nl)
            .build(),
    )
    .expect("bad_s2_no");
    assert!(matches!(
        GgufShardSet::from_files(
            vec![
                GgufFile::from_bytes(&split.shard1_bytes).unwrap(),
                bad_s2_no
            ],
            vec![],
        ),
        Err(GgufError::InvalidSplitIndex {
            shard_position: 1,
            expected: 1,
            actual: Some(2),
        })
    ));

    // 5. Shard 1 + explicit --ple loads cleanly when Shard 2 is ABSENT on disk,
    // provided split.tensors.count == shard1.tensor_count() + 1.
    let absent_dir = TempDir::new("split-ple-absent");
    let absent_split = build_synthetic_qwen4exp_split_ple(absent_dir.path(), false);
    assert!(!absent_split.shard2_path.exists());

    // Without explicit --ple: MUST fail with MissingShard.
    assert!(matches!(
        GgufShardSet::open(&absent_split.shard1_path),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 2,
            ..
        })
    ));

    // With explicit --ple: succeeds cleanly!
    let absent_ok = GgufShardSet::open_with_auxiliary(
        &absent_split.shard1_path,
        std::slice::from_ref(&explicit_ple_path),
    )
    .expect("Shard 1 + explicit --ple loads with Shard 2 absent");
    assert_eq!(absent_ok.backbone_shards().len(), 1);
    assert_eq!(absent_ok.auxiliary_shards().len(), 1);
    assert_eq!(
        absent_ok.backbone_tensor_bytes(),
        absent_split.backbone_tensor_bytes
    );
    let absent_ple = absent_ok.tensor(PLE_TENSOR_NAME).expect("explicit ple");
    assert!(absent_ple.is_auxiliary);
    assert_eq!(absent_ple.info.ggml_type, GgmlType::Bf16);

    // Negative control: Shard 2 absent + explicit --ple when split.tensors.count != shard1 + 1
    // (genuine missing multi-tensor backbone shard) MUST be rejected.
    let genuine_missing_path = absent_dir.path().join("genuine-00001-of-00002.gguf");
    let genuine_missing_bytes = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(0))
        .kv("split.count", GgufMetadataValue::U16(2))
        .kv("split.tensors.count", GgufMetadataValue::I32(10))
        .tensor("token_embd.weight", vec![256, 4], GgmlType::Q8_0)
        .build();
    fs::write(&genuine_missing_path, &genuine_missing_bytes).expect("write genuine missing");
    assert!(matches!(
        GgufShardSet::open_with_auxiliary(
            &genuine_missing_path,
            std::slice::from_ref(&explicit_ple_path),
        ),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 2,
            ..
        })
    ));

    // Negative control: Shard 2 absent + explicit --ple when split.tensors.count is absent.
    let no_count_path = absent_dir.path().join("nocount-00001-of-00002.gguf");
    let no_count_bytes = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(0))
        .kv("split.count", GgufMetadataValue::U16(2))
        .tensor("token_embd.weight", vec![256, 4], GgmlType::Q8_0)
        .build();
    fs::write(&no_count_path, &no_count_bytes).expect("write no count");
    assert!(matches!(
        GgufShardSet::open_with_auxiliary(&no_count_path, std::slice::from_ref(&explicit_ple_path)),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 2,
            ..
        })
    ));

    // Negative control: 3-shard split missing middle shard 2 (with shard 3 present) + explicit --ple
    // MUST still be rejected as MissingShard.
    let mid_s1 = absent_dir.path().join("mid-00001-of-00003.gguf");
    let mid_s3 = absent_dir.path().join("mid-00003-of-00003.gguf");
    fs::write(
        &mid_s1,
        GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(0))
            .kv("split.count", GgufMetadataValue::U16(3))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor("token_embd.weight", vec![256, 2], GgmlType::Q8_0)
            .build(),
    )
    .expect("write mid_s1");
    fs::write(
        &mid_s3,
        GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(2))
            .kv("split.count", GgufMetadataValue::U16(3))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor("output_norm.weight", vec![256], GgmlType::F32)
            .build(),
    )
    .expect("write mid_s3");
    assert!(matches!(
        GgufShardSet::open_with_auxiliary(&mid_s1, std::slice::from_ref(&explicit_ple_path)),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 3,
            ..
        })
    ));

    // Negative control (a): 3-shard split where Shard 2 (split.no = 1) is PLE-only and
    // Shard 3 (split.no = 2, 1 backbone tensor `output.weight`) is absent on disk, opened with
    // explicit --ple -> MUST fail with MissingShard (and SplitCountMismatch in from_files).
    let ple_mid_s1_path = absent_dir.path().join("plemid-00001-of-00003.gguf");
    let ple_mid_s2_path = absent_dir.path().join("plemid-00002-of-00003.gguf");
    let ple_mid_s1_bytes = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(0))
        .kv("split.count", GgufMetadataValue::U16(3))
        .kv("split.tensors.count", GgufMetadataValue::I32(3))
        .tensor("token_embd.weight", vec![256, 2], GgmlType::Q8_0)
        .build();
    let ple_mid_s2_bytes = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(1))
        .kv("split.count", GgufMetadataValue::U16(3))
        .kv("split.tensors.count", GgufMetadataValue::I32(3))
        .tensor(PLE_TENSOR_NAME, vec![160, 8], GgmlType::Iq4Nl)
        .build();
    fs::write(&ple_mid_s1_path, &ple_mid_s1_bytes).expect("write ple_mid_s1");
    fs::write(&ple_mid_s2_path, &ple_mid_s2_bytes).expect("write ple_mid_s2");
    assert!(matches!(
        GgufShardSet::open_with_auxiliary(
            &ple_mid_s1_path,
            std::slice::from_ref(&explicit_ple_path),
        ),
        Err(GgufError::MissingShard {
            expected_index: 2,
            expected_count: 3,
            ..
        })
    ));
    assert_eq!(
        GgufShardSet::from_files(
            vec![
                GgufFile::from_bytes(&ple_mid_s1_bytes).expect("parse ple_mid_s1"),
                GgufFile::from_bytes(&ple_mid_s2_bytes).expect("parse ple_mid_s2"),
            ],
            vec![GgufFile::from_bytes(&explicit_ple_bytes).expect("parse explicit ple")],
        )
        .expect_err("from_files must reject missing shard 3 when shard 2 already has PLE"),
        GgufError::SplitCountMismatch {
            expected: 3,
            actual: 2,
        }
    );

    // Negative control (b): 2-shard split where Shard 1 embeds PLE alongside backbone tensors
    // and Shard 2 (1 backbone tensor) is absent on disk, opened with explicit --ple -> MUST fail
    // with MissingShard (and SplitCountMismatch in from_files).
    let embed_ple_s1_path = absent_dir.path().join("embedple-00001-of-00002.gguf");
    let embed_ple_s1_bytes = GgufBuilder::new()
        .kv("split.no", GgufMetadataValue::U16(0))
        .kv("split.count", GgufMetadataValue::U16(2))
        .kv("split.tensors.count", GgufMetadataValue::I32(6))
        .tensor("token_embd.weight", vec![256, 2], GgmlType::Q8_0)
        .tensor("blk.0.attn_norm.weight", vec![256], GgmlType::F32)
        .tensor("blk.0.ffn_norm.weight", vec![256], GgmlType::F32)
        .tensor("output_norm.weight", vec![256], GgmlType::F32)
        .tensor(PLE_TENSOR_NAME, vec![160, 8], GgmlType::Iq4Nl)
        .build();
    fs::write(&embed_ple_s1_path, &embed_ple_s1_bytes).expect("write embed_ple_s1");
    assert!(matches!(
        GgufShardSet::open_with_auxiliary(
            &embed_ple_s1_path,
            std::slice::from_ref(&explicit_ple_path),
        ),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 2,
            ..
        })
    ));
    assert_eq!(
        GgufShardSet::from_files(
            vec![GgufFile::from_bytes(&embed_ple_s1_bytes).expect("parse embed_ple_s1")],
            vec![GgufFile::from_bytes(&explicit_ple_bytes).expect("parse explicit ple")],
        )
        .expect_err("from_files must reject missing shard 2 when shard 1 already embeds PLE"),
        GgufError::SplitCountMismatch {
            expected: 2,
            actual: 1,
        }
    );
}

#[test]
fn discover_gguf_shards_with_auxiliary_handles_absent_trailing_ple_and_negative_controls() {
    let dir = TempDir::new("discover-aux");
    let quant_dir = dir.path().join("IQ1_M");
    fs::create_dir_all(&quant_dir).expect("create quant dir");
    let split = build_synthetic_qwen4exp_split_ple(&quant_dir, false);
    assert!(!split.shard2_path.exists());

    // Place an explicit PLE shard in the parent directory (would be auto-discovered if not
    // suppressed by explicit auxiliary_shards).
    let explicit_ple_path = dir.path().join("explicit-ple-bf16.gguf");
    let explicit_ple_bytes = GgufBuilder::new()
        .tensor(PLE_TENSOR_NAME, vec![160, 16], GgmlType::Bf16)
        .build();
    fs::write(&explicit_ple_path, &explicit_ple_bytes).expect("write explicit ple");

    // 1. Without explicit --ple: both directory and file discovery reject absent Shard 2.
    assert!(matches!(
        discover_gguf_shards(&quant_dir),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 2,
            ..
        })
    ));
    assert!(matches!(
        discover_gguf_shards(&split.shard1_path),
        Err(GgufError::MissingShard {
            expected_index: 1,
            expected_count: 2,
            ..
        })
    ));

    // 2. With explicit --ple: both directory and Shard 1 file discovery succeed,
    // returning only the present split shard in backbone_shards and ple_shard: None.
    let from_dir =
        discover_gguf_shards_with_auxiliary(&quant_dir, std::slice::from_ref(&explicit_ple_path))
            .expect("discover dir with explicit --ple and absent Shard 2");
    assert_eq!(from_dir.backbone_shards, vec![split.shard1_path.clone()]);
    assert_eq!(from_dir.ple_shard, None);

    let from_file = discover_gguf_shards_with_auxiliary(
        &split.shard1_path,
        std::slice::from_ref(&explicit_ple_path),
    )
    .expect("discover file with explicit --ple and absent Shard 2");
    assert_eq!(from_file.backbone_shards, vec![split.shard1_path.clone()]);
    assert_eq!(from_file.ple_shard, None);

    // 3. Negative control: genuine missing multi-tensor backbone shard still fails with MissingShard
    // on both directory and file inputs even with explicit --ple.
    let genuine_dir = dir.path().join("genuine_missing");
    fs::create_dir_all(&genuine_dir).expect("create genuine_dir");
    let genuine_s1 = genuine_dir.join("genuine-00001-of-00002.gguf");
    fs::write(
        &genuine_s1,
        GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(0))
            .kv("split.count", GgufMetadataValue::U16(2))
            .kv("split.tensors.count", GgufMetadataValue::I32(10))
            .tensor("token_embd.weight", vec![256, 4], GgmlType::Q8_0)
            .build(),
    )
    .expect("write genuine_s1");
    for input in [&genuine_dir, &genuine_s1] {
        assert!(matches!(
            discover_gguf_shards_with_auxiliary(input, std::slice::from_ref(&explicit_ple_path)),
            Err(GgufError::MissingShard {
                expected_index: 1,
                expected_count: 2,
                ..
            })
        ));
    }

    // 4. Negative control: 3-shard split where Shard 2 already defines PLE and Shard 3 (1 tensor)
    // is absent -> MUST fail with MissingShard on both directory and file inputs.
    let ple_mid_dir = dir.path().join("ple_mid");
    fs::create_dir_all(&ple_mid_dir).expect("create ple_mid_dir");
    let ple_mid_s1 = ple_mid_dir.join("plemid-00001-of-00003.gguf");
    let ple_mid_s2 = ple_mid_dir.join("plemid-00002-of-00003.gguf");
    fs::write(
        &ple_mid_s1,
        GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(0))
            .kv("split.count", GgufMetadataValue::U16(3))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor("token_embd.weight", vec![256, 2], GgmlType::Q8_0)
            .build(),
    )
    .expect("write ple_mid_s1");
    fs::write(
        &ple_mid_s2,
        GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(1))
            .kv("split.count", GgufMetadataValue::U16(3))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor(PLE_TENSOR_NAME, vec![160, 8], GgmlType::Iq4Nl)
            .build(),
    )
    .expect("write ple_mid_s2");
    for input in [&ple_mid_dir, &ple_mid_s1] {
        assert!(matches!(
            discover_gguf_shards_with_auxiliary(input, std::slice::from_ref(&explicit_ple_path)),
            Err(GgufError::MissingShard {
                expected_index: 2,
                expected_count: 3,
                ..
            })
        ));
    }

    // 5. Negative control: 2-shard split where Shard 1 embeds PLE alongside backbone tensors and
    // Shard 2 (1 backbone tensor) is absent -> MUST fail with MissingShard on dir and file inputs.
    let embed_dir = dir.path().join("embed_ple");
    fs::create_dir_all(&embed_dir).expect("create embed_dir");
    let embed_s1 = embed_dir.join("embed-00001-of-00002.gguf");
    fs::write(
        &embed_s1,
        GgufBuilder::new()
            .kv("split.no", GgufMetadataValue::U16(0))
            .kv("split.count", GgufMetadataValue::U16(2))
            .kv("split.tensors.count", GgufMetadataValue::I32(3))
            .tensor("token_embd.weight", vec![256, 2], GgmlType::Q8_0)
            .tensor(PLE_TENSOR_NAME, vec![160, 8], GgmlType::Iq4Nl)
            .build(),
    )
    .expect("write embed_s1");
    for input in [&embed_dir, &embed_s1] {
        assert!(matches!(
            discover_gguf_shards_with_auxiliary(input, std::slice::from_ref(&explicit_ple_path)),
            Err(GgufError::MissingShard {
                expected_index: 1,
                expected_count: 2,
                ..
            })
        ));
    }
}

#[test]
fn qwen3vl_merger_mmproj_inspection_discovery_and_negative_controls() {
    let dir = TempDir::new("qwen3vl-mmproj");
    let quant_dir = dir.path().join("IQ1_M");
    fs::create_dir_all(&quant_dir).expect("create quant dir");
    let split = build_synthetic_qwen4exp_split_ple(&quant_dir, true);

    // 1. Valid qwen3vl_merger mmproj with spatial_merge_size fallback and F32 v.position_embd.weight.
    let bf16_path = dir.path().join("mmproj-Qwen3.8-Flash-Next-BF16.gguf");
    let bf16_bytes =
        build_synthetic_qwen3vl_merger_mmproj(GgmlType::Bf16, GgmlType::F32, true).build();
    fs::write(&bf16_path, &bf16_bytes).expect("write bf16 mmproj");

    let meta = inspect_mmproj_gguf(&bf16_path).expect("inspect qwen3vl_merger BF16");
    assert_eq!(meta.projector_type, "qwen3vl_merger");
    assert_eq!(meta.embedding_length, 1152);
    assert_eq!(meta.block_count, 27);
    assert_eq!(meta.head_count, 16);
    assert_eq!(meta.feed_forward_length, 4304);
    assert_eq!(meta.patch_size, 16);
    assert_eq!(meta.projector_scale_factor, 2);
    assert_eq!(meta.projection_dim, 2560);
    assert_eq!(meta.precision, MmprojPrecision::Bf16);

    // 2. Also accepts F16 v.position_embd.weight alongside Q8_0 matrices.
    let q8_path = dir.path().join("mmproj-Qwen3.8-Flash-Next-Q8_0.gguf");
    let q8_bytes =
        build_synthetic_qwen3vl_merger_mmproj(GgmlType::Q8_0, GgmlType::F16, true).build();
    fs::write(&q8_path, &q8_bytes).expect("write q8 mmproj");

    let q8_meta = inspect_mmproj_gguf(&q8_path).expect("inspect qwen3vl_merger Q8_0");
    assert_eq!(q8_meta.precision, MmprojPrecision::Q8_0);
    assert_eq!(q8_meta.projector_scale_factor, 2);

    // 3. discover_compatible_mmproj finds parent-dir mmproj and prefers BF16 over Q8_0.
    let discovered = discover_compatible_mmproj(&split.shard1_path, "qwen3vl_merger", 2560)
        .expect("discover qwen3vl_merger mmproj");
    assert_eq!(
        discovered,
        MmprojDiscovery::Selected {
            path: bf16_path.clone(),
            precision: MmprojPrecision::Bf16,
            auto_selected_from: 2,
        }
    );
    assert_eq!(
        discover_compatible_mmproj(&split.shard1_path, "deepseek41v", 5120)
            .expect("wrong projector ignored"),
        MmprojDiscovery::Disabled
    );

    // 4. Negative controls:
    // (a) Missing both projector.scale_factor and spatial_merge_size -> MissingMetadataKey.
    let no_scale_path = dir.path().join("mmproj-no-scale.gguf");
    fs::write(
        &no_scale_path,
        build_synthetic_qwen3vl_merger_mmproj(GgmlType::Bf16, GgmlType::F32, false).build(),
    )
    .expect("write no-scale");
    assert_eq!(
        inspect_mmproj_gguf(&no_scale_path),
        Err(GgufError::MissingMetadataKey(
            "clip.vision.projector.scale_factor".to_string()
        ))
    );

    // (b) spatial_merge_size == 0 -> InvalidMetadataValue.
    let zero_scale_path = dir.path().join("mmproj-zero-scale.gguf");
    fs::write(
        &zero_scale_path,
        build_synthetic_qwen3vl_merger_mmproj(GgmlType::Bf16, GgmlType::F32, false)
            .kv("clip.vision.spatial_merge_size", GgufMetadataValue::U32(0))
            .build(),
    )
    .expect("write zero-scale");
    assert!(matches!(
        inspect_mmproj_gguf(&zero_scale_path),
        Err(GgufError::InvalidMetadataValue { ref key, .. })
            if key == "clip.vision.spatial_merge_size"
    ));

    // (c) F32 2D linear matrix weight is STILL rejected even in qwen3vl_merger.
    let bad_linear_path = dir.path().join("mmproj-bad-linear.gguf");
    fs::write(
        &bad_linear_path,
        build_synthetic_qwen3vl_merger_mmproj(GgmlType::Bf16, GgmlType::F32, true)
            .tensor("v.blk.1.ffn_down.weight", vec![32, 32], GgmlType::F32)
            .build(),
    )
    .expect("write bad-linear");
    assert_eq!(
        inspect_mmproj_gguf(&bad_linear_path),
        Err(GgufError::UnsupportedKernelType {
            tensor: "v.blk.1.ffn_down.weight".to_string(),
            ggml_type: GgmlType::F32,
        })
    );

    // (d) Unsupported dtype (Q4_K) on v.position_embd.weight is rejected.
    let bad_pos_path = dir.path().join("mmproj-bad-pos.gguf");
    fs::write(
        &bad_pos_path,
        build_synthetic_qwen3vl_merger_mmproj(GgmlType::Bf16, GgmlType::Q4_K, true).build(),
    )
    .expect("write bad-pos");
    assert_eq!(
        inspect_mmproj_gguf(&bad_pos_path),
        Err(GgufError::UnsupportedKernelType {
            tensor: "v.position_embd.weight".to_string(),
            ggml_type: GgmlType::Q4_K,
        })
    );

    // (e) File with ONLY v.position_embd.weight (no 2D linear matrices) -> MissingMmprojMatrixTensors.
    let pos_only_path = dir.path().join("mmproj-pos-only.gguf");
    let pos_only_bytes = GgufBuilder::new()
        .kv(
            "general.architecture",
            GgufMetadataValue::String("clip".into()),
        )
        .kv("general.type", GgufMetadataValue::String("mmproj".into()))
        .kv(
            "clip.projector_type",
            GgufMetadataValue::String("qwen3vl_merger".into()),
        )
        .kv("clip.has_vision_encoder", GgufMetadataValue::Bool(true))
        .kv("clip.vision.embedding_length", GgufMetadataValue::U32(1152))
        .kv("clip.vision.block_count", GgufMetadataValue::U32(27))
        .kv(
            "clip.vision.attention.head_count",
            GgufMetadataValue::U32(16),
        )
        .kv(
            "clip.vision.feed_forward_length",
            GgufMetadataValue::U32(4304),
        )
        .kv("clip.vision.patch_size", GgufMetadataValue::U32(16))
        .kv("clip.vision.image_size", GgufMetadataValue::U32(768))
        .kv(
            "clip.vision.image_mean",
            GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
        )
        .kv(
            "clip.vision.image_std",
            GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
        )
        .kv(
            "clip.vision.attention.layer_norm_epsilon",
            GgufMetadataValue::F32(1e-6),
        )
        .kv("clip.vision.spatial_merge_size", GgufMetadataValue::U32(2))
        .kv("clip.vision.projection_dim", GgufMetadataValue::U32(2560))
        .tensor("v.position_embd.weight", vec![32, 16], GgmlType::F32)
        .build();
    fs::write(&pos_only_path, &pos_only_bytes).expect("write pos-only");
    assert_eq!(
        inspect_mmproj_gguf(&pos_only_path),
        Err(GgufError::MissingMmprojMatrixTensors {
            path: pos_only_path
        })
    );
}

#[test]
fn tokenizer_qwen35_and_qwen4_bpe_parity_matches_llama_cpp() {
    let pt35 = GgufPreTokenizer::from_name("qwen35").expect("qwen35 pre-tokenizer");
    let pt4 = GgufPreTokenizer::from_name("qwen4").expect("qwen4 pre-tokenizer");
    assert_eq!(pt35.name(), "qwen35");
    assert_eq!(pt4.name(), "qwen35");
    assert!(!pt35.ignore_merges());
    assert!(pt4.ignore_merges());

    // Pre-tokenizer regex splits matching llama.cpp `unicode_split_qwen35`:
    // 1. Single-digit \p{N} splitting (unlike deepseek-v3's 1..3 grouping).
    assert_eq!(pt4.split("2026").expect("digits"), vec!["2", "0", "2", "6"]);
    // 2. Combining marks [\p{L}\p{M}]+ stay attached to base letters.
    assert_eq!(
        pt4.split("cafe\u{0301} world").expect("combining mark"),
        vec!["cafe\u{0301}", " world"]
    );
    // 3. Case-insensitive English contractions.
    assert_eq!(
        pt4.split("Don't I'LL they're").expect("contractions"),
        vec!["Don", "'t", " I", "'LL", " they", "'re"]
    );
    // 4. CJK + digits + punctuation.
    assert_eq!(
        pt4.split("你好世界42！").expect("cjk"),
        vec!["你好世界", "4", "2", "！"]
    );
    // 5. Rust & Python code + indentation/newlines.
    assert_eq!(
        pt4.split("fn main() {\n    let x = 10;\n}\n")
            .expect("rust code"),
        vec!["fn", " main", "()", " {\n", "   ", " let", " x", " =", " ", "1", "0", ";\n", "}\n"]
    );
    assert_eq!(
        pt4.split("def foo(a: int) -> None:\n    pass\n")
            .expect("python code"),
        vec!["def", " foo", "(a", ":", " int", ")", " ->", " None", ":\n", "   ", " pass", "\n"]
    );
    // 6. JSON & XML <tool_call> payloads.
    assert_eq!(
        pt4.split("{\"k\": [1, 2]}\n").expect("json"),
        vec!["{\"", "k", "\":", " [", "1", ",", " ", "2", "]}\n"]
    );
    assert_eq!(
        pt4.split("  \n\n  x").expect("whitespace newlines"),
        vec!["  \n\n", " ", " x"]
    );

    // Full tokenizer behavior: qwen4 (ignore_merges = true) vs qwen35 (ignore_merges = false).
    let gguf_qwen4 = build_synthetic_qwen4_tokenizer("qwen4", false);
    let tok4 = GgufTokenizer::from_gguf(&gguf_qwen4).expect("qwen4 tokenizer");
    let gguf_qwen35 = build_synthetic_qwen4_tokenizer("qwen35", false);
    let tok35 = GgufTokenizer::from_gguf(&gguf_qwen35).expect("qwen35 tokenizer");

    // "fn" is in vocab without a "f n" merge: qwen4 emits the single "fn" token, qwen35 splits "f","n".
    let fn_id = tok4.token_id("fn").expect("fn token id");
    assert_eq!(tok4.encode("fn", false).expect("qwen4 fn"), vec![fn_id]);
    assert_eq!(tok35.encode("fn", false).expect("qwen35 fn").len(), 2);

    // Special/control tokens (<|im_start|>, <|im_end|>, <|endoftext|>, <|image_pad|>, <tool_call>).
    let prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>中文\n<tool_call>{\"name\":\"fn\"}</tool_call><|im_end|><|endoftext|>";
    let ids = tok4.encode(prompt, false).expect("encode special prompt");
    assert_eq!(ids[0], tok4.token_id("<|im_start|>").unwrap());
    assert!(ids.contains(&tok4.token_id("<|image_pad|>").unwrap()));
    assert!(ids.contains(&tok4.token_id("<tool_call>").unwrap()));
    assert!(ids.contains(&tok4.token_id("</tool_call>").unwrap()));
    assert_eq!(ids[ids.len() - 2], tok4.token_id("<|im_end|>").unwrap());
    assert_eq!(ids[ids.len() - 1], tok4.token_id("<|endoftext|>").unwrap());
    // clean_spaces = false: decode preserves exact spaces and newlines byte-for-byte.
    assert_eq!(tok4.decode(&ids).expect("decode roundtrip"), prompt);

    // No double-BOS when add_bos_token = true and prompt already starts with BOS (<|im_start|>).
    let gguf_qwen4_bos = build_synthetic_qwen4_tokenizer("qwen4", true);
    let tok4_bos = GgufTokenizer::from_gguf(&gguf_qwen4_bos).expect("qwen4 bos tokenizer");
    let bos_id = tok4_bos.bos_token_id().expect("bos");
    let with_leading_bos = tok4_bos
        .encode("<|im_start|>def main", true)
        .expect("no double bos");
    assert_eq!(with_leading_bos[0], bos_id);
    assert_ne!(with_leading_bos.get(1).copied(), Some(bos_id));

    let without_leading_bos = tok4_bos.encode("def main", true).expect("auto bos");
    assert_eq!(without_leading_bos[0], bos_id);
    assert_eq!(
        tok4_bos
            .decode_with_special(&without_leading_bos, false)
            .expect("decode without special"),
        "def main"
    );
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_arch_mmproj(
    projector_key: Option<&str>,
    projector_type: &str,
    embedding_length: u32,
    feed_forward_length: u32,
    projection_dim: u32,
    image_size: u32,
    image_min_pixels: Option<u32>,
    spatial_merge_size: Option<u32>,
    matrix_ty: GgmlType,
    extra_tensors: &[(&str, Vec<u64>, GgmlType)],
) -> GgufBuilder {
    let mut b = GgufBuilder::new()
        .kv(
            "general.architecture",
            GgufMetadataValue::String("clip".into()),
        )
        .kv("general.type", GgufMetadataValue::String("mmproj".into()))
        .kv("clip.has_vision_encoder", GgufMetadataValue::Bool(true))
        .kv(
            "clip.vision.embedding_length",
            GgufMetadataValue::U32(embedding_length),
        )
        .kv("clip.vision.block_count", GgufMetadataValue::U32(2))
        .kv(
            "clip.vision.attention.head_count",
            GgufMetadataValue::U32(16),
        )
        .kv(
            "clip.vision.feed_forward_length",
            GgufMetadataValue::U32(feed_forward_length),
        )
        .kv("clip.vision.patch_size", GgufMetadataValue::U32(14))
        .kv("clip.vision.image_size", GgufMetadataValue::U32(image_size))
        .kv(
            "clip.vision.image_mean",
            GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
        )
        .kv(
            "clip.vision.image_std",
            GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
        )
        .kv(
            "clip.vision.attention.layer_norm_epsilon",
            GgufMetadataValue::F32(1e-5),
        )
        .kv(
            "clip.vision.projection_dim",
            GgufMetadataValue::U32(projection_dim),
        )
        .tensor("v.patch_embd.weight", vec![14, 14, 3, 4], GgmlType::F32)
        .tensor("v.blk.0.attn_q.weight", vec![64, 64], matrix_ty)
        .tensor("mm.0.weight", vec![64, 64], matrix_ty);

    if let Some(key) = projector_key {
        b = b.kv(key, GgufMetadataValue::String(projector_type.into()));
    }
    if let Some(min_px) = image_min_pixels {
        b = b.kv(
            "clip.vision.image_min_pixels",
            GgufMetadataValue::U32(min_px),
        );
    }
    if let Some(merge) = spatial_merge_size {
        b = b.kv(
            "clip.vision.spatial_merge_size",
            GgufMetadataValue::U32(merge),
        );
    }
    for (name, dims, ty) in extra_tensors {
        b = b.tensor(*name, dims.clone(), *ty);
    }
    b
}

#[test]
fn mmproj_multi_arch_dual_key_discovery_and_negative_controls() {
    let dir = TempDir::new("mmproj-multi-arch");
    let backbone = dir.path().join("backbone.gguf");
    fs::write(&backbone, b"placeholder").expect("write backbone placeholder");

    // 1. Hy4.1-flash (clip.projector_type = "hy_v4_flash", explicit image_min_pixels = 4096,
    //    spatial_merge_size = 2; Q8_0 build carries F16 fallback on 4304-wide ffn_down.weight
    //    because 4304 % 32 != 0).
    let hy_bf16 = dir.path().join("mmproj-Hy4.1-flash-BF16.gguf");
    fs::write(
        &hy_bf16,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "hy_v4_flash",
            1152,
            4304,
            3072,
            2048,
            Some(4096),
            Some(2),
            GgmlType::Bf16,
            &[("v.position_embd.weight", vec![1152, 16], GgmlType::F32)],
        )
        .build(),
    )
    .expect("write hy4 bf16 mmproj");
    let hy_q8 = dir.path().join("mmproj-Hy4.1-flash-Q8_0.gguf");
    fs::write(
        &hy_q8,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "hy_v4_flash",
            1152,
            4304,
            3072,
            2048,
            Some(4096),
            Some(2),
            GgmlType::Q8_0,
            &[
                ("v.position_embd.weight", vec![1152, 16], GgmlType::F32),
                // 4304 % 32 == 16 != 0 -> llama-quantize falls back to F16.
                ("v.blk.0.ffn_down.weight", vec![4304, 16], GgmlType::F16),
            ],
        )
        .build(),
    )
    .expect("write hy4 q8 mmproj");

    let hy_bf16_meta = inspect_mmproj_gguf(&hy_bf16).expect("inspect hy_v4_flash BF16");
    assert_eq!(hy_bf16_meta.projector_type, "hy_v4_flash");
    assert_eq!(hy_bf16_meta.image_min_pixels, Some(4096));
    assert_eq!(hy_bf16_meta.effective_image_min_pixels(), 4096);
    assert_eq!(hy_bf16_meta.spatial_merge_size, Some(2));
    assert_eq!(hy_bf16_meta.projector_scale_factor, 2);
    assert_eq!(hy_bf16_meta.projection_dim, 3072);
    assert_eq!(hy_bf16_meta.precision, MmprojPrecision::Bf16);

    let hy_q8_meta =
        inspect_mmproj_gguf(&hy_q8).expect("inspect hy_v4_flash Q8_0 with F16 ffn_down");
    assert_eq!(hy_q8_meta.precision, MmprojPrecision::Q8_0);
    assert_eq!(hy_q8_meta.projector_type, "hy_v4_flash");

    assert_eq!(
        discover_compatible_mmproj(&backbone, "hy_v4_flash", 3072).expect("discover hy_v4_flash"),
        MmprojDiscovery::Selected {
            path: hy_bf16.clone(),
            precision: MmprojPrecision::Bf16,
            auto_selected_from: 2,
        }
    );

    // 2. NemoChonk Pixtral (clip.projector_type = "pixtral", image_min_pixels absent -> None,
    //    spatial_merge_size = 2, and F32 2D mm.patch_merger.weight).
    let pix_bf16 = dir.path().join("mmproj-NemoChonk-BF16.gguf");
    fs::write(
        &pix_bf16,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "pixtral",
            2048,
            6144,
            3072,
            1540,
            None,
            Some(2),
            GgmlType::Bf16,
            &[("mm.patch_merger.weight", vec![128, 32], GgmlType::F32)],
        )
        .build(),
    )
    .expect("write pixtral bf16 mmproj");
    let pix_q8 = dir.path().join("mmproj-NemoChonk-Q8_0.gguf");
    fs::write(
        &pix_q8,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "pixtral",
            2048,
            6144,
            3072,
            1540,
            None,
            Some(2),
            GgmlType::Q8_0,
            &[("mm.patch_merger.weight", vec![128, 32], GgmlType::F32)],
        )
        .build(),
    )
    .expect("write pixtral q8 mmproj");

    let pix_meta = inspect_mmproj_gguf(&pix_bf16).expect("inspect pixtral BF16");
    assert_eq!(pix_meta.projector_type, "pixtral");
    assert_eq!(pix_meta.image_min_pixels, None);
    assert_eq!(pix_meta.effective_image_min_pixels(), 1540 * 1540);
    assert_eq!(pix_meta.spatial_merge_size, Some(2));
    assert_eq!(pix_meta.projector_scale_factor, 2);
    assert_eq!(pix_meta.precision, MmprojPrecision::Bf16);

    let pix_q8_meta = inspect_mmproj_gguf(&pix_q8).expect("inspect pixtral Q8_0");
    assert_eq!(pix_q8_meta.precision, MmprojPrecision::Q8_0);

    assert_eq!(
        discover_compatible_mmproj(&backbone, "pixtral", 3072).expect("discover pixtral"),
        MmprojDiscovery::Selected {
            path: pix_bf16.clone(),
            precision: MmprojPrecision::Bf16,
            auto_selected_from: 2,
        }
    );

    // 3. Muse-Glimmer-1.5 (clip.projector_type ABSENT; falls back to clip.vision.projector_type =
    //    "muse-glimmer-1.5", image_min_pixels absent -> None, spatial_merge_size = 2).
    let mg_bf16 = dir.path().join("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf");
    fs::write(
        &mg_bf16,
        build_synthetic_arch_mmproj(
            Some("clip.vision.projector_type"),
            "muse-glimmer-1.5",
            1536,
            8960,
            6656,
            896,
            None,
            Some(2),
            GgmlType::Bf16,
            &[("v.position_embd.weight", vec![1536, 16], GgmlType::F32)],
        )
        .build(),
    )
    .expect("write muse-glimmer bf16 mmproj");
    let mg_q8 = dir.path().join("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf");
    fs::write(
        &mg_q8,
        build_synthetic_arch_mmproj(
            Some("clip.vision.projector_type"),
            "muse-glimmer-1.5",
            1536,
            8960,
            6656,
            896,
            None,
            Some(2),
            GgmlType::Q8_0,
            &[("v.position_embd.weight", vec![1536, 16], GgmlType::F32)],
        )
        .build(),
    )
    .expect("write muse-glimmer q8 mmproj");

    let mg_meta = inspect_mmproj_gguf(&mg_bf16).expect("inspect muse-glimmer-1.5 BF16");
    assert_eq!(mg_meta.projector_type, "muse-glimmer-1.5");
    assert_eq!(mg_meta.image_min_pixels, None);
    assert_eq!(mg_meta.spatial_merge_size, Some(2));
    assert_eq!(mg_meta.projector_scale_factor, 2);
    assert_eq!(mg_meta.projection_dim, 6656);
    assert_eq!(mg_meta.precision, MmprojPrecision::Bf16);

    assert_eq!(
        discover_compatible_mmproj(&backbone, "muse-glimmer-1.5", 6656)
            .expect("discover muse-glimmer-1.5"),
        MmprojDiscovery::Selected {
            path: mg_bf16.clone(),
            precision: MmprojPrecision::Bf16,
            auto_selected_from: 2,
        }
    );

    // Mismatched projector_type or projection_dim must be rejected (Disabled).
    assert_eq!(
        discover_compatible_mmproj(&backbone, "muse-glimmer-1.5", 3072)
            .expect("mismatched dim rejected"),
        MmprojDiscovery::Disabled
    );
    assert_eq!(
        discover_compatible_mmproj(&backbone, "unknown_projector", 3072)
            .expect("mismatched projector rejected"),
        MmprojDiscovery::Disabled
    );

    // 4. Negative controls:
    // (a) Both clip.projector_type and clip.vision.projector_type absent -> MissingMetadataKey.
    let no_proj = dir.path().join("mmproj-no-proj.gguf");
    fs::write(
        &no_proj,
        build_synthetic_arch_mmproj(
            None,
            "",
            1536,
            8960,
            6656,
            896,
            None,
            Some(2),
            GgmlType::Bf16,
            &[],
        )
        .build(),
    )
    .expect("write no-proj");
    assert_eq!(
        inspect_mmproj_gguf(&no_proj),
        Err(GgufError::MissingMetadataKey(
            "clip.projector_type".to_string()
        ))
    );

    // (b) Both keys present with conflicting values -> InvalidMetadataValue.
    let conflict_proj = dir.path().join("mmproj-conflict-proj.gguf");
    fs::write(
        &conflict_proj,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "pixtral",
            2048,
            6144,
            3072,
            1540,
            None,
            Some(2),
            GgmlType::Bf16,
            &[],
        )
        .kv(
            "clip.vision.projector_type",
            GgufMetadataValue::String("muse-glimmer-1.5".into()),
        )
        .build(),
    )
    .expect("write conflict-proj");
    assert!(matches!(
        inspect_mmproj_gguf(&conflict_proj),
        Err(GgufError::InvalidMetadataValue { ref key, .. })
            if key == "clip.vision.projector_type"
    ));

    // (c) 32-aligned F16 matrix inside Q8_0 mmproj is STILL rejected.
    let aligned_f16_q8 = dir.path().join("mmproj-aligned-f16-q8.gguf");
    fs::write(
        &aligned_f16_q8,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "hy_v4_flash",
            1152,
            4304,
            3072,
            2048,
            Some(4096),
            Some(2),
            GgmlType::Q8_0,
            &[("v.blk.0.ffn_down.weight", vec![256, 16], GgmlType::F16)],
        )
        .build(),
    )
    .expect("write aligned-f16-q8");
    assert_eq!(
        inspect_mmproj_gguf(&aligned_f16_q8),
        Err(GgufError::UnsupportedKernelType {
            tensor: "v.blk.0.ffn_down.weight".to_string(),
            ggml_type: GgmlType::F16,
        })
    );

    // (d) Unaligned F16 matrix inside BF16 mmproj (no Q8_0) is rejected.
    let unaligned_f16_bf16 = dir.path().join("mmproj-unaligned-f16-bf16.gguf");
    fs::write(
        &unaligned_f16_bf16,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "hy_v4_flash",
            1152,
            4304,
            3072,
            2048,
            Some(4096),
            Some(2),
            GgmlType::Bf16,
            &[("v.blk.0.ffn_down.weight", vec![4304, 16], GgmlType::F16)],
        )
        .build(),
    )
    .expect("write unaligned-f16-bf16");
    assert_eq!(
        inspect_mmproj_gguf(&unaligned_f16_bf16),
        Err(GgufError::UnsupportedKernelType {
            tensor: "v.blk.0.ffn_down.weight".to_string(),
            ggml_type: GgmlType::F16,
        })
    );

    // (e) F32 on ordinary transformer block weight in pixtral is still rejected.
    let bad_pix_f32 = dir.path().join("mmproj-pixtral-bad-f32.gguf");
    fs::write(
        &bad_pix_f32,
        build_synthetic_arch_mmproj(
            Some("clip.projector_type"),
            "pixtral",
            2048,
            6144,
            3072,
            1540,
            None,
            Some(2),
            GgmlType::Bf16,
            &[("v.blk.0.ffn_down.weight", vec![64, 64], GgmlType::F32)],
        )
        .build(),
    )
    .expect("write bad-pix-f32");
    assert_eq!(
        inspect_mmproj_gguf(&bad_pix_f32),
        Err(GgufError::UnsupportedKernelType {
            tensor: "v.blk.0.ffn_down.weight".to_string(),
            ggml_type: GgmlType::F32,
        })
    );
}

fn build_synthetic_dfly_gguf(
    arch: &str,
    schema_version: u32,
    block_count: u32,
    block_size: u32,
    target_kv_layers: Vec<u32>,
    mtp_fusion: &str,
    matrix_ty: GgmlType,
) -> GgufBuilder {
    GgufBuilder::new()
        .kv(
            "general.architecture",
            GgufMetadataValue::String(arch.into()),
        )
        .kv("general.type", GgufMetadataValue::String("model".into()))
        .kv(
            "hy_v4_next_dfly.schema_version",
            GgufMetadataValue::U32(schema_version),
        )
        .kv(
            "hy_v4_next_dfly.embedding_length",
            GgufMetadataValue::U32(3072),
        )
        .kv(
            "hy_v4_next_dfly.block_count",
            GgufMetadataValue::U32(block_count),
        )
        .kv(
            "hy_v4_next_dfly.block_size",
            GgufMetadataValue::U32(block_size),
        )
        .kv(
            "hy_v4_next_dfly.target_kv_layers",
            GgufMetadataValue::Array(GgufMetadataArray::U32(target_kv_layers.clone())),
        )
        .kv(
            "hy_v4_next_dfly.target_index_layers",
            GgufMetadataValue::Array(GgufMetadataArray::U32(target_kv_layers)),
        )
        .kv(
            "hy_v4_next_dfly.mtp_fusion",
            GgufMetadataValue::String(mtp_fusion.into()),
        )
        .kv(
            "hy_v4_next_dfly.logit_correction_rank",
            GgufMetadataValue::U32(128),
        )
        .kv(
            "hy_v4_next_dfly.has_confidence_head",
            GgufMetadataValue::Bool(true),
        )
        .tensor("blk.0.attn_q_a.weight", vec![64, 32], matrix_ty)
        .tensor("dfly_confidence.weight", vec![64, 1], GgmlType::F32)
        .tensor("blk.0.attn_norm.weight", vec![64], GgmlType::F32)
}

#[test]
fn dfly_filename_hint_header_inspection_and_shard_discovery_exclusion() {
    // 1. Filename hint matching.
    assert!(is_dfly_filename_hint("dfly-Hy4.1-flash-BF16.gguf"));
    assert!(is_dfly_filename_hint("dfly-Hy4.1-flash-Q8_0.gguf"));
    assert!(is_dfly_filename_hint("DFLY_Q8_0.gguf"));
    assert!(is_dfly_filename_hint("Hy4.1-dfly-v2.gguf"));
    assert!(!is_dfly_filename_hint("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf"));
    assert!(!is_dfly_filename_hint("model-xdflyy.gguf"));
    assert!(!is_dfly_filename_hint(
        "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
    ));

    let dir = TempDir::new("dfly-inspect");

    // 2. Valid BF16 & Q8_0 hy_v4_next_dfly headers.
    let bf16_path = dir.path().join("dfly-Hy4.1-flash-BF16.gguf");
    let bf16_bytes = build_synthetic_dfly_gguf(
        "hy_v4_next_dfly",
        2,
        5,
        8,
        vec![25, 29, 33, 37, 41],
        "fuse012",
        GgmlType::Bf16,
    )
    .build();
    fs::write(&bf16_path, &bf16_bytes).expect("write dfly bf16");
    let bf16_meta: DflyHeaderMetadata = inspect_dfly_gguf(&bf16_path).expect("inspect dfly bf16");
    assert_eq!(bf16_meta.general_architecture, "hy_v4_next_dfly");
    assert_eq!(bf16_meta.schema_version, 2);
    assert_eq!(bf16_meta.embedding_length, 3072);
    assert_eq!(bf16_meta.block_count, 5);
    assert_eq!(bf16_meta.block_size, 8);
    assert_eq!(bf16_meta.target_kv_layers, vec![25, 29, 33, 37, 41]);
    assert_eq!(bf16_meta.target_index_layers, vec![25, 29, 33, 37, 41]);
    assert_eq!(bf16_meta.mtp_fusion, "fuse012");
    assert_eq!(bf16_meta.logit_correction_rank, 128);
    assert!(bf16_meta.has_confidence_head);
    assert_eq!(bf16_meta.weight_type, GgmlType::Bf16);
    assert_eq!(bf16_meta.file_size_bytes, bf16_bytes.len() as u64);
    assert_eq!(bf16_meta.tensor_count, 3);

    let q8_path = dir.path().join("dfly-Hy4.1-flash-Q8_0.gguf");
    fs::write(
        &q8_path,
        build_synthetic_dfly_gguf(
            "hy_v4_next_dfly",
            2,
            5,
            8,
            vec![25, 29, 33, 37, 41],
            "fuse012",
            GgmlType::Q8_0,
        )
        .build(),
    )
    .expect("write dfly q8_0");
    let q8_meta = inspect_dfly_gguf(&q8_path).expect("inspect dfly q8_0");
    assert_eq!(q8_meta.weight_type, GgmlType::Q8_0);

    // GgufFile::is_speculator_draft recognizes hy_v4_next_dfly.
    let parsed_dfly = GgufFile::open(&bf16_path).expect("open dfly gguf");
    assert!(parsed_dfly.is_speculator_draft());

    // 3. Negative controls:
    let wrong_arch = dir.path().join("dfly-wrong-arch.gguf");
    fs::write(
        &wrong_arch,
        build_synthetic_dfly_gguf(
            "hy_v4_flash",
            2,
            5,
            8,
            vec![25, 29, 33, 37, 41],
            "fuse012",
            GgmlType::Bf16,
        )
        .build(),
    )
    .expect("write wrong arch");
    assert!(matches!(
        inspect_dfly_gguf(&wrong_arch),
        Err(GgufError::InvalidMetadataValue { ref key, .. }) if key == "general.architecture"
    ));

    let zero_schema = dir.path().join("dfly-zero-schema.gguf");
    fs::write(
        &zero_schema,
        build_synthetic_dfly_gguf(
            "hy_v4_next_dfly",
            0,
            5,
            8,
            vec![25, 29, 33, 37, 41],
            "fuse012",
            GgmlType::Bf16,
        )
        .build(),
    )
    .expect("write zero schema");
    assert!(matches!(
        inspect_dfly_gguf(&zero_schema),
        Err(GgufError::InvalidMetadataValue { ref key, .. })
            if key == "hy_v4_next_dfly.schema_version"
    ));

    let dup_layers = dir.path().join("dfly-dup-layers.gguf");
    fs::write(
        &dup_layers,
        build_synthetic_dfly_gguf(
            "hy_v4_next_dfly",
            2,
            5,
            8,
            vec![25, 29, 29, 37, 41],
            "fuse012",
            GgmlType::Bf16,
        )
        .build(),
    )
    .expect("write dup layers");
    assert!(inspect_dfly_gguf(&dup_layers).is_err());

    let mismatched_len = dir.path().join("dfly-len-mismatch.gguf");
    fs::write(
        &mismatched_len,
        build_synthetic_dfly_gguf(
            "hy_v4_next_dfly",
            2,
            5,
            8,
            vec![25, 29, 33],
            "fuse012",
            GgmlType::Bf16,
        )
        .build(),
    )
    .expect("write len mismatch");
    assert!(inspect_dfly_gguf(&mismatched_len).is_err());

    let bad_block_size = dir.path().join("dfly-huge-block.gguf");
    fs::write(
        &bad_block_size,
        build_synthetic_dfly_gguf(
            "hy_v4_next_dfly",
            2,
            5,
            32,
            vec![25, 29, 33, 37, 41],
            "fuse012",
            GgmlType::Bf16,
        )
        .build(),
    )
    .expect("write huge block");
    assert!(inspect_dfly_gguf(&bad_block_size).is_err());

    let bad_dtype = dir.path().join("dfly-bad-dtype.gguf");
    fs::write(
        &bad_dtype,
        build_synthetic_dfly_gguf(
            "hy_v4_next_dfly",
            2,
            5,
            8,
            vec![25, 29, 33, 37, 41],
            "fuse012",
            GgmlType::Q4_0,
        )
        .build(),
    )
    .expect("write bad dtype");
    assert!(matches!(
        inspect_dfly_gguf(&bad_dtype),
        Err(GgufError::UnsupportedKernelType {
            ggml_type: GgmlType::Q4_0,
            ..
        })
    ));

    // 4. discover_gguf_shards ignores both valid and truncated dfly sidecars.
    let model_dir = dir.path().join("hy4-dir");
    fs::create_dir_all(&model_dir).expect("create model_dir");
    let backbone_path = model_dir.join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    fs::write(
        &backbone_path,
        GgufBuilder::new()
            .kv(
                "general.architecture",
                GgufMetadataValue::String("hy_v4_flash".into()),
            )
            .kv("general.type", GgufMetadataValue::String("model".into()))
            .tensor("token_embd.weight", vec![64, 32], GgmlType::Bf16)
            .build(),
    )
    .expect("write backbone");
    fs::write(model_dir.join("dfly-Hy4.1-flash-BF16.gguf"), &bf16_bytes)
        .expect("write sibling dfly");
    fs::write(model_dir.join("dfly-partial.gguf"), b"TRUNCATED").expect("write partial dfly");

    let discovered = discover_gguf_shards(&model_dir).expect("discover ignores dfly sidecars");
    assert_eq!(discovered.backbone_shards, vec![backbone_path]);
    assert_eq!(discovered.ple_shard, None);
}

fn build_synthetic_tekken_num3_tokenizer() -> GgufFile {
    let mut tokens: Vec<String> = vec![
        "<unk>".into(),
        "<s>".into(),
        "</s>".into(),
        "[INST]".into(),
        "[/INST]".into(),
        "[TOOL_CALLS]".into(),
        "[THINK]".into(),
        "[/THINK]".into(),
        "[TOOL_RESULTS]".into(),
        "[/TOOL_RESULTS]".into(),
    ];
    let mut token_types: Vec<i32> = vec![
        GgufTokenType::Unknown.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
        GgufTokenType::Control.as_i32(),
    ];

    let table = gpt2_byte_to_char_table();
    for b in 0u16..256 {
        tokens.push(table[b as usize].to_string());
        token_types.push(GgufTokenType::Normal.as_i32());
    }

    // Whole-word token without BPE merge to test tekken-num3 ignore_merges = true.
    tokens.push("fn".into());
    token_types.push(GgufTokenType::Normal.as_i32());
    // 3-digit group token to verify right-aligned num3 piece matching.
    tokens.push("234".into());
    token_types.push(GgufTokenType::Normal.as_i32());

    let mut merges: Vec<String> = Vec::new();
    let mut add_merge = |l: &str, r: &str| {
        merges.push(format!("{l} {r}"));
        let merged = format!("{l}{r}");
        if !tokens.contains(&merged) {
            tokens.push(merged);
            token_types.push(GgufTokenType::Normal.as_i32());
        }
    };
    add_merge("h", "i");

    let bytes = GgufBuilder::new()
        .kv(
            "tokenizer.ggml.model",
            GgufMetadataValue::String("gpt2".into()),
        )
        .kv(
            "tokenizer.ggml.pre",
            GgufMetadataValue::String("tekken-num3".into()),
        )
        .kv(
            "tokenizer.ggml.tokens",
            GgufMetadataValue::Array(GgufMetadataArray::String(tokens)),
        )
        .kv(
            "tokenizer.ggml.merges",
            GgufMetadataValue::Array(GgufMetadataArray::String(merges)),
        )
        .kv(
            "tokenizer.ggml.token_type",
            GgufMetadataValue::Array(GgufMetadataArray::I32(token_types)),
        )
        .kv("tokenizer.ggml.bos_token_id", GgufMetadataValue::U32(1))
        .kv("tokenizer.ggml.eos_token_id", GgufMetadataValue::U32(2))
        .kv("tokenizer.ggml.unknown_token_id", GgufMetadataValue::U32(0))
        .build();

    GgufFile::from_bytes(&bytes).expect("synthetic tekken-num3 tokenizer GGUF parses")
}

#[test]
fn tokenizer_tekken_num3_parity_and_mistral_control_tokens() {
    let pt = GgufPreTokenizer::from_name("tekken-num3").expect("tekken-num3 resolves");
    assert_eq!(pt.name(), "tekken-num3");
    assert!(pt.ignore_merges());

    // Also verify tekken / pixtral single-digit profile alongside tekken-num3.
    let pt_tekken = GgufPreTokenizer::from_name("tekken").expect("tekken resolves");
    assert_eq!(pt_tekken.name(), "tekken");
    assert!(pt_tekken.ignore_merges());
    assert_eq!(
        pt_tekken.split("1234").expect("tekken digits"),
        vec!["1", "2", "3", "4"]
    );

    // 1. Right-aligned 3-digit grouping (exact llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3).
    assert_eq!(pt.split("1").expect("1 digit"), vec!["1"]);
    assert_eq!(pt.split("12").expect("2 digits"), vec!["12"]);
    assert_eq!(pt.split("123").expect("3 digits"), vec!["123"]);
    assert_eq!(pt.split("1234").expect("4 digits"), vec!["1", "234"]);
    assert_eq!(pt.split("12345").expect("5 digits"), vec!["12", "345"]);
    assert_eq!(pt.split("123456").expect("6 digits"), vec!["123", "456"]);
    assert_eq!(
        pt.split("1234567").expect("7 digits"),
        vec!["1", "234", "567"]
    );

    // 2. Code, slash-trailing punctuation, camelCase, combining marks, CJK, and JSON.
    assert_eq!(
        pt.split("fn main() {\n    let n = 10240;\n}\n")
            .expect("rust code"),
        vec![
            "fn", " main", "()", " {\n", "   ", " let", " n", " =", " ", "10", "240", ";\n", "}\n"
        ]
    );
    assert_eq!(
        pt.split("https://example.com/v1/chat")
            .expect("url slashes"),
        vec!["https", "://", "example", ".com", "/v", "1", "/chat"]
    );
    assert_eq!(
        pt.split("cafe\u{0301} 世界4096").expect("unicode + cjk"),
        vec!["cafe\u{0301}", " 世界", "4", "096"]
    );
    assert_eq!(
        pt.split("{\"count\": 12345, \"ok\": true}").expect("json"),
        vec!["{\"", "count", "\":", " ", "12", "345", ",", " \"", "ok", "\":", " true", "}"]
    );

    // 3. Full GgufTokenizer end-to-end: default_add_bos = true (no double-BOS), ignore_merges,
    //    and atomic Mistral [THINK] / [TOOL_CALLS] / [INST] control tokens.
    let gguf = build_synthetic_tekken_num3_tokenizer();
    let tok = GgufTokenizer::from_gguf(&gguf).expect("construct tekken-num3 tokenizer");
    assert!(tok.add_bos_token());

    let fn_id = tok.token_id("fn").expect("fn token");
    assert_eq!(
        tok.encode("fn", false).expect("ignore_merges fn"),
        vec![fn_id]
    );

    let num_ids = tok.encode("1234", false).expect("encode 1234");
    assert_eq!(
        num_ids,
        vec![
            tok.token_id("1").expect("1"),
            tok.token_id("234").expect("234"),
        ]
    );

    let prompt = "<s>[INST]hi[/INST][THINK]1234[/THINK][TOOL_CALLS]fn</s>";
    let ids = tok
        .encode(prompt, true)
        .expect("encode mistral control prompt");
    assert_eq!(ids[0], tok.token_id("<s>").unwrap());
    assert_ne!(ids.get(1).copied(), tok.token_id("<s>"));
    assert_eq!(ids[1], tok.token_id("[INST]").unwrap());
    assert!(ids.contains(&tok.token_id("[THINK]").unwrap()));
    assert!(ids.contains(&tok.token_id("[/THINK]").unwrap()));
    assert!(ids.contains(&tok.token_id("[TOOL_CALLS]").unwrap()));
    assert_eq!(*ids.last().unwrap(), tok.token_id("</s>").unwrap());
    assert_eq!(tok.decode(&ids).expect("decode roundtrip"), prompt);

    // parse_special = false must NOT emit atomic [THINK] control token.
    let raw_ids = tok
        .encode_with_options(
            "[THINK]hi",
            EncodeOptions {
                add_bos: false,
                add_eos: false,
                parse_special: false,
            },
        )
        .expect("encode with parse_special=false");
    assert!(!raw_ids.contains(&tok.token_id("[THINK]").unwrap()));

    // 4. Negative control: unknown pre-tokenizer profile returns UnsupportedPreTokenizer.
    assert_eq!(
        GgufPreTokenizer::from_name("tekken-num99").err(),
        Some(GgufTokenizerError::UnsupportedPreTokenizer(
            "tekken-num99".into()
        ))
    );
}

#[test]
fn ggml_type_q1_0_roundtrip_and_unknown_type_errors() {
    // 1. GgmlType::Q1_0 invariants and binary GGUF v3 round-trip.
    assert_eq!(GgmlType::Q1_0.as_u32(), 41);
    assert_eq!(GgmlType::from_u32(41), Ok(GgmlType::Q1_0));
    assert_eq!(GgmlType::Q1_0.name(), "q1_0");
    assert_eq!(GgmlType::Q1_0.block_elements(), 128);
    assert_eq!(GgmlType::Q1_0.block_bytes(), 18);
    assert!(GgmlType::Q1_0.is_quantized());

    let dims = vec![256u64, 4, 2]; // 2 blocks/row * 18 B * 4 * 2 = 288 B
    assert_eq!(GgmlType::Q1_0.tensor_bytes(&dims), Ok(288));
    let bytes = GgufBuilder::new()
        .kv(
            "general.architecture",
            GgufMetadataValue::String("hy_v4_flash".into()),
        )
        .tensor("blk.0.ffn_gate_exps.weight", dims.clone(), GgmlType::Q1_0)
        .build();
    let file = GgufFile::from_bytes(&bytes).expect("Q1_0 GGUF round-trip parses");
    let t = file
        .tensor("blk.0.ffn_gate_exps.weight")
        .expect("Q1_0 tensor present");
    assert_eq!(t.ggml_type, GgmlType::Q1_0);
    assert_eq!(t.dims, dims);
    assert_eq!(t.byte_len, 288);

    // 2. Negative control: row width not divisible by 128 -> RowNotDivisibleByBlock.
    assert_eq!(
        GgmlType::Q1_0.row_bytes(64),
        Err(GgufError::RowNotDivisibleByBlock {
            name: String::new(),
            ggml_type: GgmlType::Q1_0,
            ne0: 64,
            block_elements: 128,
        })
    );

    // 3. Negative control: unknown/removed ggml_type IDs return typed UnknownGgmlType.
    for raw in [4u32, 5, 31, 33, 44, 999] {
        assert_eq!(
            GgmlType::from_u32(raw),
            Err(GgufError::UnknownGgmlType(raw))
        );
        let bad_bytes = GgufBuilder::new()
            .tensor_raw("bad.weight", vec![128, 2], raw, vec![0u8; 64], None)
            .build();
        assert_eq!(
            GgufFile::from_bytes(&bad_bytes).err(),
            Some(GgufError::UnknownGgmlType(raw))
        );
    }
}
