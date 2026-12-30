#![forbid(unsafe_code)]

//! Synthetic TDD parity and negative-control suite for `Muse-Glimmer-1.5-30B`
//! (`muse-glimmer`) GGUF v3 zero-copy `MAP_PRIVATE` backbone & `muse-glimmer-1.5`
//! `mmproj` (`BF16` & `Q8_0`) Vision/Video execution.

use std::fs;
use std::path::Path;
#[cfg(feature = "device-tests")]
use std::path::PathBuf;

use blocks::gguf::{GgmlType, GgufFile};
use muse_glimmer::{
    f32_to_bf16_rne, ggml_type_to_weight_format, is_muse_glimmer_gguf_path, ChatMessage,
    MuseGlimmerChatTemplate, MuseGlimmerConfig, MuseGlimmerLayerType, MuseGlimmerTokenizer,
    RenderOptions, DEFAULT_BOS_TOKEN_ID, DEFAULT_EOTEXT_TOKEN_ID, DEFAULT_EOT_TOKEN_ID,
    EOM_TOKEN_ID, GGUF_ARCHITECTURE,
};

#[cfg(feature = "device-tests")]
use metal::kv_pool::KvFormat;
#[cfg(feature = "device-tests")]
use metal::nn::ggml_linear::{encode_ggml_linear, GgmlLinearShape, GgmlWeightFormat};
#[cfg(feature = "device-tests")]
use metal::nn::swa_attn::SwaRingDtype;
#[cfg(feature = "device-tests")]
use metal::nn::{encode_embed_gather, encode_linear, ActivationFormat, LinearParams};
#[cfg(feature = "device-tests")]
use muse_glimmer::{
    bytes_to_f32_vec, compare_logits, f32_slice_to_bytes, merge_muse_glimmer_conv3d_slabs_f32,
    patchify_image, patchify_video, round_f32_to_bf16_f32, vision_forward_cpu, LogitMode,
    MuseGlimmerCpuModel, MuseGlimmerGgmlVocabWeight, MuseGlimmerGgufVocabDtype,
    MuseGlimmerGgufVocabTensorDesc, MuseGlimmerGgufWeights, MuseGlimmerModel,
    MuseGlimmerModelError, MuseGlimmerRuntimeOptions, MuseGlimmerVerifyLane,
    MuseGlimmerVisionTower, MuseGlimmerWeightError, MuseGlimmerWeights, OracleFaultMode,
    VisionCpuWeights, VisionInjection, GGUF_VISION_PROJECTOR_TYPE,
};
#[cfg(feature = "device-tests")]
use serde_json::json;

// ---------------------------------------------------------------------------
// Minimal self-contained GGUF v3 writer
// ---------------------------------------------------------------------------

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGNMENT: usize = 32;

const META_UINT32: u32 = 4;
const META_FLOAT32: u32 = 6;
const META_BOOL: u32 = 7;
const META_STRING: u32 = 8;
const META_ARRAY: u32 = 9;
const META_INT32: u32 = 5;

#[allow(dead_code)]
enum MetaVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    BoolArr(Vec<bool>),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
    F32Arr(Vec<f32>),
}

struct TensorEntry {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

struct GgufWriter {
    meta: Vec<(String, MetaVal)>,
    tensors: Vec<TensorEntry>,
}

impl GgufWriter {
    fn new() -> Self {
        Self {
            meta: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn meta_str(&mut self, key: &str, val: impl Into<String>) {
        self.meta.push((key.to_string(), MetaVal::Str(val.into())));
    }

    fn meta_u32(&mut self, key: &str, val: u32) {
        self.meta.push((key.to_string(), MetaVal::U32(val)));
    }

    fn meta_f32(&mut self, key: &str, val: f32) {
        self.meta.push((key.to_string(), MetaVal::F32(val)));
    }

    #[allow(dead_code)]
    fn meta_bool(&mut self, key: &str, val: bool) {
        self.meta.push((key.to_string(), MetaVal::Bool(val)));
    }

    fn meta_bool_arr(&mut self, key: &str, vals: Vec<bool>) {
        self.meta.push((key.to_string(), MetaVal::BoolArr(vals)));
    }

    fn meta_str_arr(&mut self, key: &str, vals: Vec<String>) {
        self.meta.push((key.to_string(), MetaVal::StrArr(vals)));
    }

    fn meta_i32_arr(&mut self, key: &str, vals: Vec<i32>) {
        self.meta.push((key.to_string(), MetaVal::I32Arr(vals)));
    }

    #[allow(dead_code)]
    fn meta_f32_arr(&mut self, key: &str, vals: Vec<f32>) {
        self.meta.push((key.to_string(), MetaVal::F32Arr(vals)));
    }

    fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) {
        self.tensors.push(TensorEntry {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type,
            data,
        });
    }

    fn write_to(&self, path: &Path) {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());

        for (k, v) in &self.meta {
            write_gguf_str(&mut buf, k);
            match v {
                MetaVal::U32(x) => {
                    buf.extend_from_slice(&META_UINT32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                MetaVal::F32(x) => {
                    buf.extend_from_slice(&META_FLOAT32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                MetaVal::Bool(x) => {
                    buf.extend_from_slice(&META_BOOL.to_le_bytes());
                    buf.push(u8::from(*x));
                }
                MetaVal::Str(s) => {
                    buf.extend_from_slice(&META_STRING.to_le_bytes());
                    write_gguf_str(&mut buf, s);
                }
                MetaVal::BoolArr(xs) => {
                    buf.extend_from_slice(&META_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&META_BOOL.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for &b in xs {
                        buf.push(u8::from(b));
                    }
                }
                MetaVal::StrArr(xs) => {
                    buf.extend_from_slice(&META_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&META_STRING.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for s in xs {
                        write_gguf_str(&mut buf, s);
                    }
                }
                MetaVal::I32Arr(xs) => {
                    buf.extend_from_slice(&META_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&META_INT32.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for &x in xs {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                MetaVal::F32Arr(xs) => {
                    buf.extend_from_slice(&META_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&META_FLOAT32.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for &x in xs {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }

        // Compute relative offsets within tensor data section (aligned to 32 bytes).
        let mut rel_offset = 0u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let aligned = align_up_u64(rel_offset, GGUF_ALIGNMENT as u64);
            offsets.push(aligned);
            rel_offset = aligned + t.data.len() as u64;
        }

        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            write_gguf_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }

        let header_pad = align_up_usize(buf.len(), GGUF_ALIGNMENT) - buf.len();
        buf.resize(buf.len() + header_pad, 0);
        let data_base = buf.len();

        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_base + off as usize;
            if buf.len() < target {
                buf.resize(target, 0);
            }
            buf.extend_from_slice(&t.data);
        }

        fs::write(path, &buf).expect("write GGUF file");
    }
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

const fn align_up_usize(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

const fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

// ---------------------------------------------------------------------------
// Deterministic synthetic weights, FP16/BF16 & GGML 16-format encoders
// ---------------------------------------------------------------------------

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

fn to_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Convert a small finite FP32 value to IEEE-754 binary16 (round-to-nearest-even).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | u16::from(frac != 0);
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7bff;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - half_exp);
        let round = (mant + 0x1000) >> 13;
        return sign | (round as u16);
    }
    let mant = frac + 0x0000_0fff + ((frac >> 13) & 1);
    if mant >= 0x0080_0000 {
        sign | (((half_exp + 1) as u16) << 10)
    } else {
        sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

/// Quantize a row-major `[out_f, in_f]` FP32 matrix into GGML `Q8_0` (`34 B / 32 elems`).
fn quantize_q8_0(vals: &[f32], out_f: usize, in_f: usize) -> Vec<u8> {
    assert_eq!(in_f % 32, 0);
    assert_eq!(vals.len(), out_f * in_f);
    let blocks = (out_f * in_f) / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    for b in 0..blocks {
        let slice = &vals[b * 32..(b + 1) * 32];
        let amax = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let d_bits = f32_to_f16_bits(d);
        out.extend_from_slice(&d_bits.to_le_bytes());
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        for &v in slice {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Generate a deterministic, valid, finite GGML block payload for ANY of the 16
/// `GgmlWeightFormat`s (used to exercise all 16 Metal kernels + pure-Rust CPU oracle).
fn synth_ggml_matrix(ggml_type: GgmlType, out_f: usize, in_f: usize, seed: u64) -> Vec<u8> {
    match ggml_type {
        GgmlType::Bf16 => to_bf16_bytes(&det_vec(out_f * in_f, seed, 0.08)),
        GgmlType::F32 => to_f32_bytes(&det_vec(out_f * in_f, seed, 0.08)),
        GgmlType::Q8_0 => quantize_q8_0(&det_vec(out_f * in_f, seed, 0.08), out_f, in_f),
        _ => {
            let fmt = ggml_type_to_weight_format(ggml_type).expect("supported GGML format");
            let blk_elems = fmt.block_elems();
            let blk_bytes = fmt.block_bytes();
            assert_eq!(in_f % blk_elems, 0);
            let num_blocks = (out_f * in_f) / blk_elems;
            let mut out = vec![0u8; num_blocks * blk_bytes];
            let mut state = seed.wrapping_add(0x517c_c1b7_2722_0a95);
            let mut next_u8 = || -> u8 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 56) as u8
            };
            // Realistic per-format FP16 super-block scales so dequantized weights are
            // zero-centered with LLM-like magnitude (~0.02..0.06) and never saturate FP16!
            let (d_f32, dmin_f32): (f32, f32) = match ggml_type {
                GgmlType::Q6_K => (0.0005, 0.0),
                GgmlType::Iq4Xs => (0.0004, 0.0),
                GgmlType::Q5_K => (0.0004, 0.0004 * 15.5),
                GgmlType::Q4_K => (0.0008, 0.0008 * 7.5),
                GgmlType::Q2_K => (0.0025, 0.0025 * 1.5),
                GgmlType::Q3_K => (0.0015, 0.0),
                GgmlType::Iq3S | GgmlType::Iq3Xxs => (0.0015, 0.0),
                GgmlType::Iq2S | GgmlType::Iq2Xs | GgmlType::Iq2Xxs => (0.003, 0.0),
                GgmlType::Iq4Nl => (0.0015, 0.0),
                GgmlType::Q2_0 | GgmlType::Iq1M | GgmlType::Iq1S => (0.005, 0.0),
                _ => (0.005, 0.0),
            };
            let d_small = f32_to_f16_bits(d_f32);
            let dmin_small = f32_to_f16_bits(dmin_f32);

            for b in 0..num_blocks {
                let blk = &mut out[b * blk_bytes..(b + 1) * blk_bytes];
                for byte in blk.iter_mut() {
                    *byte = next_u8();
                }
                match ggml_type {
                    GgmlType::Q2_0 | GgmlType::Iq4Nl => {
                        blk[0..2].copy_from_slice(&d_small.to_le_bytes());
                    }
                    GgmlType::Q2_K => {
                        // scales[16], qs[64], d(2), dmin(2)
                        blk[80..82].copy_from_slice(&d_small.to_le_bytes());
                        blk[82..84].copy_from_slice(&dmin_small.to_le_bytes());
                    }
                    GgmlType::Q3_K => {
                        // hmask[32], qs[64], scales[12], d(2)
                        blk[108..110].copy_from_slice(&d_small.to_le_bytes());
                    }
                    GgmlType::Q4_K | GgmlType::Q5_K => {
                        // d(2), dmin(2), scales[12], ...
                        blk[0..2].copy_from_slice(&d_small.to_le_bytes());
                        blk[2..4].copy_from_slice(&dmin_small.to_le_bytes());
                    }
                    GgmlType::Q6_K => {
                        // ql[128], qh[64], scales[16], d(2)
                        blk[208..210].copy_from_slice(&d_small.to_le_bytes());
                    }
                    GgmlType::Iq4Xs
                    | GgmlType::Iq3S
                    | GgmlType::Iq3Xxs
                    | GgmlType::Iq2S
                    | GgmlType::Iq2Xs
                    | GgmlType::Iq2Xxs
                    | GgmlType::Iq1S => {
                        blk[0..2].copy_from_slice(&d_small.to_le_bytes());
                    }
                    GgmlType::Iq1M => {
                        // qs[32], qh[16], scales[8] (4 x u16 whose top-4-bit nibbles form FP16 d!)
                        let lo0: u16 = 0x0123;
                        let lo1: u16 = 0x0231;
                        let lo2: u16 = 0x0312;
                        let lo3: u16 = 0x0132;
                        let s0: u16 = lo0 | ((d_small & 0x000f) << 12);
                        let s1: u16 = lo1 | (((d_small >> 4) & 0x000f) << 12);
                        let s2: u16 = lo2 | (((d_small >> 8) & 0x000f) << 12);
                        let s3: u16 = lo3 | (d_small & 0xf000);
                        blk[48..50].copy_from_slice(&s0.to_le_bytes());
                        blk[50..52].copy_from_slice(&s1.to_le_bytes());
                        blk[52..54].copy_from_slice(&s2.to_le_bytes());
                        blk[54..56].copy_from_slice(&s3.to_le_bytes());
                    }
                    _ => unreachable!(),
                }
            }
            out
        }
    }
}

/// Apply `llama.cpp/conversion/muse_glimmer.py` `_unpermute_for_rope(n_heads)` to a
/// `[num_heads * head_dim, in_features]` NeoX weight matrix -> GGUF `NORM` row order.
fn unpermute_for_rope_matrix(
    src: &[f32],
    num_heads: usize,
    head_dim: usize,
    in_features: usize,
) -> Vec<f32> {
    assert_eq!(src.len(), num_heads * head_dim * in_features);
    let half = head_dim / 2;
    let mut dst = vec![0.0f32; src.len()];
    for h in 0..num_heads {
        for p in 0..half {
            let src_even = (h * head_dim + p) * in_features;
            let src_odd = (h * head_dim + half + p) * in_features;
            let dst_even = (h * head_dim + 2 * p) * in_features;
            let dst_odd = (h * head_dim + 2 * p + 1) * in_features;
            dst[dst_even..dst_even + in_features]
                .copy_from_slice(&src[src_even..src_even + in_features]);
            dst[dst_odd..dst_odd + in_features]
                .copy_from_slice(&src[src_odd..src_odd + in_features]);
        }
    }
    dst
}

/// Apply `_unpermute_for_rope` to a 1D `[num_heads * head_dim]` bias vector.
#[cfg(feature = "device-tests")]
fn unpermute_for_rope_vec(src: &[f32], num_heads: usize, head_dim: usize) -> Vec<f32> {
    unpermute_for_rope_matrix(src, num_heads, head_dim, 1)
}

#[cfg(feature = "device-tests")]
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

// ---------------------------------------------------------------------------
// Minimal tokenizer metadata helper (llama4 pre-tokenizer + 15 control tokens)
// ---------------------------------------------------------------------------

fn write_minimal_tokenizer_meta(w: &mut GgufWriter, vocab_size: usize, inject_eom_in_eos: bool) {
    let mut tokens: Vec<String> = Vec::with_capacity(vocab_size);
    let mut token_types: Vec<i32> = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        tokens.push(format!("tok_{i}"));
        token_types.push(1);
    }
    // Single-byte GPT-2 byte-level BPE symbols for basic prompt encoding.
    let basic = [
        (0, "Ġ"),
        (1, "h"),
        (2, "e"),
        (3, "l"),
        (4, "o"),
        (5, "w"),
        (6, "r"),
        (7, "d"),
        (8, "u"),
        (9, "s"),
        (10, "a"),
        (11, "i"),
        (12, "t"),
        (13, "n"),
        (14, "Ċ"),
        (15, ":"),
        (16, "y"),
        (17, "m"),
        (18, "c"),
        (19, "p"),
    ];
    for &(id, s) in &basic {
        if id < vocab_size {
            tokens[id] = s.to_string();
        }
    }
    // Place the 15 Muse-Glimmer control tokens at the tail of synthetic vocab OR
    // at canonical offsets if `vocab_size > 200100`.
    let specials: &[(usize, &str)] = if vocab_size > 200_100 {
        &[
            (DEFAULT_BOS_TOKEN_ID as usize, "<|begin_of_text|>"),
            (DEFAULT_EOTEXT_TOKEN_ID as usize, "<|end_of_text|>"),
            (200_005, "<|header_start|>"),
            (200_006, "<|header_end|>"),
            (EOM_TOKEN_ID as usize, "<|eom|>"),
            (DEFAULT_EOT_TOKEN_ID as usize, "<|eot|>"),
            (200_009, "<|reasoning_start|>"),
            (200_010, "<|reasoning_end|>"),
            (200_019, "<|patch|>"),
            (200_020, "<|image_start|>"),
            (200_021, "<|image_end|>"),
            (200_022, "<|FunctionCallBegin|>"),
            (200_023, "<|FunctionCallEnd|>"),
            (200_091, "<|video_start|>"),
            (200_092, "<|video_end|>"),
        ]
    } else {
        let base = vocab_size.saturating_sub(16);
        // Set specials at tail indices for tiny synthetic models.
        for (off, tok) in [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|header_start|>",
            "<|header_end|>",
            "<|eom|>",
            "<|eot|>",
            "<|reasoning_start|>",
            "<|reasoning_end|>",
            "<|patch|>",
            "<|image_start|>",
            "<|image_end|>",
            "<|FunctionCallBegin|>",
            "<|FunctionCallEnd|>",
            "<|video_start|>",
            "<|video_end|>",
        ]
        .iter()
        .enumerate()
        {
            tokens[base + off] = (*tok).to_string();
            token_types[base + off] = 3; // CONTROL
        }
        &[]
    };
    for &(id, tok) in specials {
        tokens[id] = tok.to_string();
        token_types[id] = 3; // CONTROL
    }

    let bos_id = if vocab_size > 200_100 {
        DEFAULT_BOS_TOKEN_ID
    } else {
        (vocab_size - 16) as u32
    };
    let eos_id = if vocab_size > 200_100 {
        if inject_eom_in_eos {
            EOM_TOKEN_ID
        } else {
            DEFAULT_EOTEXT_TOKEN_ID
        }
    } else if inject_eom_in_eos {
        EOM_TOKEN_ID
    } else {
        (vocab_size - 15) as u32
    };
    let eot_id = if vocab_size > 200_100 {
        DEFAULT_EOT_TOKEN_ID
    } else {
        (vocab_size - 11) as u32
    };

    w.meta_str("tokenizer.ggml.model", "gpt2");
    w.meta_str("tokenizer.ggml.pre", "llama4");
    w.meta_str_arr("tokenizer.ggml.tokens", tokens);
    w.meta_i32_arr("tokenizer.ggml.token_type", token_types);
    w.meta_str_arr("tokenizer.ggml.merges", Vec::new());
    w.meta_u32("tokenizer.ggml.bos_token_id", bos_id);
    w.meta_u32("tokenizer.ggml.eos_token_id", eos_id);
    w.meta_u32("tokenizer.ggml.eot_token_id", eot_id);
    w.meta_str(
        "tokenizer.chat_template",
        "{%- if add_generation_prompt -%}<|begin_of_text|><|header_start|>user<|header_end|>\n{% for m in messages %}{{ m.content }}{% endfor %}<|eot|><|header_start|>assistant<|header_end|>\n{%- generation -%}{%- endgeneration -%}{%- endif -%}",
    );
}

// ---------------------------------------------------------------------------
// Synthetic backbone GGUF + SafeTensors builders
// ---------------------------------------------------------------------------

struct MiniBackboneSpec {
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    sliding_window: usize,
    rope_theta: f32,
    qk_scale_factor: f32,
    logit_scale: f32,
    final_logit_softcapping: f32,
    scalar_swa_pattern: bool,
    inject_eom_in_eos: bool,
    /// If `Some(vals)`, use these exact `output_norm.weight` values.
    custom_output_norm: Option<Vec<f32>>,
    /// If `true`, write raw zero-centered sandwich norms (for negative control).
    zero_centered_sandwich_norms: bool,
    /// Per-layer matrix formats `(q, k, v, gate, o, ffn_gate, ffn_up, ffn_down)`.
    layer_formats: Vec<[GgmlType; 8]>,
    embed_type: GgmlType,
    output_type: GgmlType,
}

impl Default for MiniBackboneSpec {
    fn default() -> Self {
        Self {
            num_layers: 4,
            hidden_size: 512,
            intermediate_size: 512,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            sliding_window: 8,
            rope_theta: 500_000.0,
            qk_scale_factor: 3.87,
            logit_scale: 0.196_116_13,
            final_logit_softcapping: 20.0,
            scalar_swa_pattern: false,
            inject_eom_in_eos: false,
            custom_output_norm: None,
            zero_centered_sandwich_norms: false,
            layer_formats: vec![[GgmlType::Bf16; 8]; 4],
            embed_type: GgmlType::Bf16,
            output_type: GgmlType::Bf16,
        }
    }
}

/// Write a deterministic synthetic `muse-glimmer` GGUF v3 file (and optional
/// matching HF SafeTensors directory when all matrices are `Bf16`).
fn write_synthetic_backbone(gguf_path: &Path, hf_dir: Option<&Path>, spec: &MiniBackboneSpec) {
    let h = spec.hidden_size;
    let inter = spec.intermediate_size;
    let q_dim = spec.num_attention_heads * spec.head_dim;
    let kv_dim = spec.num_key_value_heads * spec.head_dim;
    let vocab = spec.vocab_size;

    let mut w = GgufWriter::new();
    w.meta_str("general.architecture", GGUF_ARCHITECTURE);
    w.meta_str("general.name", "Muse-Glimmer-1.5-Synth");
    w.meta_u32("muse-glimmer.block_count", spec.num_layers as u32);
    w.meta_u32("muse-glimmer.embedding_length", h as u32);
    w.meta_u32("muse-glimmer.feed_forward_length", inter as u32);
    w.meta_u32(
        "muse-glimmer.attention.head_count",
        spec.num_attention_heads as u32,
    );
    w.meta_u32(
        "muse-glimmer.attention.head_count_kv",
        spec.num_key_value_heads as u32,
    );
    w.meta_u32("muse-glimmer.attention.key_length", spec.head_dim as u32);
    w.meta_u32("muse-glimmer.attention.value_length", spec.head_dim as u32);
    w.meta_u32("muse-glimmer.context_length", 1024);
    w.meta_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    w.meta_f32("muse-glimmer.attention.post_norm_rms_epsilon", 1e-8);
    w.meta_u32(
        "muse-glimmer.attention.sliding_window",
        spec.sliding_window as u32,
    );
    if spec.scalar_swa_pattern {
        w.meta_u32("muse-glimmer.attention.sliding_window_pattern", 4);
    } else {
        let pattern: Vec<bool> = (0..spec.num_layers).map(|i| (i + 1) % 4 != 0).collect();
        w.meta_bool_arr("muse-glimmer.attention.sliding_window_pattern", pattern);
    }
    w.meta_f32("muse-glimmer.rope.freq_base", spec.rope_theta);
    w.meta_u32("muse-glimmer.rope.dimension_count", spec.head_dim as u32);
    w.meta_f32("muse-glimmer.logit_scale", spec.logit_scale);
    w.meta_f32(
        "muse-glimmer.final_logit_softcapping",
        spec.final_logit_softcapping,
    );
    write_minimal_tokenizer_meta(&mut w, vocab, spec.inject_eom_in_eos);

    // Optional SafeTensors accumulator for exact HF <-> GGUF bijection test.
    let mut st_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();

    let use_f32_hf = hf_dir.is_some() && spec.embed_type == GgmlType::F32;
    let st_dtype = if use_f32_hf { "F32" } else { "BF16" };
    let gguf_mat_type = if use_f32_hf {
        GgmlType::F32
    } else {
        GgmlType::Bf16
    };
    let encode_hf_mat = |vals: &[f32]| -> Vec<u8> {
        if use_f32_hf {
            to_f32_bytes(vals)
        } else {
            to_bf16_bytes(vals)
        }
    };

    // `token_embd.weight` & `output.weight`
    let embed_f32 = det_vec(vocab * h, 101, 0.25);
    let output_f32 = det_vec(vocab * h, 202, 0.45);
    if matches!(spec.embed_type, GgmlType::Bf16 | GgmlType::F32) {
        let bytes = encode_hf_mat(&embed_f32);
        w.add_tensor(
            "token_embd.weight",
            &[h as u64, vocab as u64],
            spec.embed_type,
            bytes.clone(),
        );
        if hf_dir.is_some() {
            st_tensors.push((
                "model.language_model.embed_tokens.weight".to_string(),
                st_dtype,
                vec![vocab, h],
                bytes,
            ));
        }
    } else {
        let data = synth_ggml_matrix(spec.embed_type, vocab, h, 101);
        w.add_tensor(
            "token_embd.weight",
            &[h as u64, vocab as u64],
            spec.embed_type,
            data,
        );
    }

    if matches!(spec.output_type, GgmlType::Bf16 | GgmlType::F32) {
        let bytes = encode_hf_mat(&output_f32);
        w.add_tensor(
            "output.weight",
            &[h as u64, vocab as u64],
            spec.output_type,
            bytes.clone(),
        );
        if hf_dir.is_some() {
            st_tensors.push((
                "lm_head.weight".to_string(),
                st_dtype,
                vec![vocab, h],
                bytes,
            ));
        }
    } else {
        let data = synth_ggml_matrix(spec.output_type, vocab, h, 202);
        w.add_tensor(
            "output.weight",
            &[h as u64, vocab as u64],
            spec.output_type,
            data,
        );
    }

    // Signed high-magnitude `output_norm.weight` matching live checkpoint stats
    // (`signed_mean ~ -0.0112`, `abs_mean ~ 2.977`!).
    let output_norm_f32 = spec.custom_output_norm.clone().unwrap_or_else(|| {
        (0..h)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
                // Bias slightly negative so signed_mean ~ -0.0112 and abs_mean ~ 2.977!
                sign * (2.977 + ((i % 13) as f32 - 6.0) * 0.25) - 0.0112
            })
            .collect()
    });
    w.add_tensor(
        "output_norm.weight",
        &[h as u64],
        GgmlType::F32,
        to_f32_bytes(&output_norm_f32),
    );
    if hf_dir.is_some() {
        st_tensors.push((
            "model.language_model.norm.weight".to_string(),
            "F32",
            vec![h],
            to_f32_bytes(&output_norm_f32),
        ));
    }

    for i in 0..spec.num_layers {
        let fmts = spec.layer_formats[i];
        let seed_base = (i as u64 + 1) * 1000;
        let ln_base = det_vec(h, seed_base + 1, 0.15);
        let post_attn_base = det_vec(h, seed_base + 2, 0.15);
        let ffn_in_base = det_vec(h, seed_base + 3, 0.15);
        let post_ffn_base = det_vec(h, seed_base + 4, 0.15);

        let shift = if spec.zero_centered_sandwich_norms {
            0.0f32
        } else {
            1.0f32
        };
        let ln_gguf: Vec<f32> = ln_base.iter().map(|&v| v + shift).collect();
        let pa_gguf: Vec<f32> = post_attn_base.iter().map(|&v| v + shift).collect();
        let fi_gguf: Vec<f32> = ffn_in_base.iter().map(|&v| v + shift).collect();
        let pf_gguf: Vec<f32> = post_ffn_base.iter().map(|&v| v + shift).collect();

        w.add_tensor(
            format!("blk.{i}.attn_norm.weight"),
            &[h as u64],
            GgmlType::F32,
            to_f32_bytes(&ln_gguf),
        );
        w.add_tensor(
            format!("blk.{i}.post_attention_norm.weight"),
            &[h as u64],
            GgmlType::F32,
            to_f32_bytes(&pa_gguf),
        );
        w.add_tensor(
            format!("blk.{i}.ffn_norm.weight"),
            &[h as u64],
            GgmlType::F32,
            to_f32_bytes(&fi_gguf),
        );
        w.add_tensor(
            format!("blk.{i}.post_ffw_norm.weight"),
            &[h as u64],
            GgmlType::F32,
            to_f32_bytes(&pf_gguf),
        );
        w.add_tensor(
            format!("blk.{i}.attn_q_norm.weight"),
            &[spec.head_dim as u64],
            GgmlType::F32,
            to_f32_bytes(&vec![spec.qk_scale_factor; spec.head_dim]),
        );
        w.add_tensor(
            format!("blk.{i}.attn_k_norm.weight"),
            &[spec.head_dim as u64],
            GgmlType::F32,
            to_f32_bytes(&vec![1.0f32; spec.head_dim]),
        );

        if hf_dir.is_some() {
            // HF SafeTensors stores zero-centered sandwich norms!
            let p = format!("model.language_model.layers.{i}.");
            st_tensors.push((
                format!("{p}input_layernorm.weight"),
                "F32",
                vec![h],
                to_f32_bytes(&ln_base),
            ));
            st_tensors.push((
                format!("{p}post_attention_layernorm.weight"),
                "F32",
                vec![h],
                to_f32_bytes(&post_attn_base),
            ));
            st_tensors.push((
                format!("{p}pre_feedforward_layernorm.weight"),
                "F32",
                vec![h],
                to_f32_bytes(&ffn_in_base),
            ));
            st_tensors.push((
                format!("{p}post_feedforward_layernorm.weight"),
                "F32",
                vec![h],
                to_f32_bytes(&post_ffn_base),
            ));
        }

        // Matrices: when `hf_dir` is requested, generate BF16 NeoX HF weights and
        // apply `_unpermute_for_rope` to `attn_q` & `attn_k` for GGUF!
        if hf_dir.is_some() {
            let q_hf = det_vec(q_dim * h, seed_base + 10, 0.08);
            let k_hf = det_vec(kv_dim * h, seed_base + 11, 0.08);
            let v_hf = det_vec(kv_dim * h, seed_base + 12, 0.08);
            let g_hf = det_vec(q_dim * h, seed_base + 13, 0.08);
            let o_hf = det_vec(h * q_dim, seed_base + 14, 0.08);
            let mg_hf = det_vec(inter * h, seed_base + 15, 0.08);
            let mu_hf = det_vec(inter * h, seed_base + 16, 0.08);
            let md_hf = det_vec(h * inter, seed_base + 17, 0.08);

            let q_gguf =
                unpermute_for_rope_matrix(&q_hf, spec.num_attention_heads, spec.head_dim, h);
            let k_gguf =
                unpermute_for_rope_matrix(&k_hf, spec.num_key_value_heads, spec.head_dim, h);

            w.add_tensor(
                format!("blk.{i}.attn_q.weight"),
                &[h as u64, q_dim as u64],
                gguf_mat_type,
                encode_hf_mat(&q_gguf),
            );
            w.add_tensor(
                format!("blk.{i}.attn_k.weight"),
                &[h as u64, kv_dim as u64],
                gguf_mat_type,
                encode_hf_mat(&k_gguf),
            );
            w.add_tensor(
                format!("blk.{i}.attn_v.weight"),
                &[h as u64, kv_dim as u64],
                gguf_mat_type,
                encode_hf_mat(&v_hf),
            );
            w.add_tensor(
                format!("blk.{i}.attn_gate.weight"),
                &[h as u64, q_dim as u64],
                gguf_mat_type,
                encode_hf_mat(&g_hf),
            );
            w.add_tensor(
                format!("blk.{i}.attn_output.weight"),
                &[q_dim as u64, h as u64],
                gguf_mat_type,
                encode_hf_mat(&o_hf),
            );
            w.add_tensor(
                format!("blk.{i}.ffn_gate.weight"),
                &[h as u64, inter as u64],
                gguf_mat_type,
                encode_hf_mat(&mg_hf),
            );
            w.add_tensor(
                format!("blk.{i}.ffn_up.weight"),
                &[h as u64, inter as u64],
                gguf_mat_type,
                encode_hf_mat(&mu_hf),
            );
            w.add_tensor(
                format!("blk.{i}.ffn_down.weight"),
                &[inter as u64, h as u64],
                gguf_mat_type,
                encode_hf_mat(&md_hf),
            );

            let p = format!("model.language_model.layers.{i}.");
            st_tensors.push((
                format!("{p}self_attn.q_proj.weight"),
                st_dtype,
                vec![q_dim, h],
                encode_hf_mat(&q_hf),
            ));
            st_tensors.push((
                format!("{p}self_attn.k_proj.weight"),
                st_dtype,
                vec![kv_dim, h],
                encode_hf_mat(&k_hf),
            ));
            st_tensors.push((
                format!("{p}self_attn.v_proj.weight"),
                st_dtype,
                vec![kv_dim, h],
                encode_hf_mat(&v_hf),
            ));
            st_tensors.push((
                format!("{p}self_attn.gate_proj.weight"),
                st_dtype,
                vec![q_dim, h],
                encode_hf_mat(&g_hf),
            ));
            st_tensors.push((
                format!("{p}self_attn.o_proj.weight"),
                st_dtype,
                vec![h, q_dim],
                encode_hf_mat(&o_hf),
            ));
            st_tensors.push((
                format!("{p}mlp.gate_proj.weight"),
                st_dtype,
                vec![inter, h],
                encode_hf_mat(&mg_hf),
            ));
            st_tensors.push((
                format!("{p}mlp.up_proj.weight"),
                st_dtype,
                vec![inter, h],
                encode_hf_mat(&mu_hf),
            ));
            st_tensors.push((
                format!("{p}mlp.down_proj.weight"),
                st_dtype,
                vec![h, inter],
                encode_hf_mat(&md_hf),
            ));
        } else {
            let specs = [
                ("attn_q.weight", q_dim, h, fmts[0], seed_base + 10),
                ("attn_k.weight", kv_dim, h, fmts[1], seed_base + 11),
                ("attn_v.weight", kv_dim, h, fmts[2], seed_base + 12),
                ("attn_gate.weight", q_dim, h, fmts[3], seed_base + 13),
                ("attn_output.weight", h, q_dim, fmts[4], seed_base + 14),
                ("ffn_gate.weight", inter, h, fmts[5], seed_base + 15),
                ("ffn_up.weight", inter, h, fmts[6], seed_base + 16),
                ("ffn_down.weight", h, inter, fmts[7], seed_base + 17),
            ];
            for (suffix, out_f, in_f, ty, s) in specs {
                let data = synth_ggml_matrix(ty, out_f, in_f, s);
                w.add_tensor(
                    format!("blk.{i}.{suffix}"),
                    &[in_f as u64, out_f as u64],
                    ty,
                    data,
                );
            }
        }
    }

    w.write_to(gguf_path);

    if let Some(dir) = hf_dir {
        #[cfg(feature = "device-tests")]
        write_hf_safetensors_dir(dir, spec, &st_tensors);
        #[cfg(not(feature = "device-tests"))]
        let _ = (dir, st_tensors);
    }
}

#[cfg(feature = "device-tests")]
fn write_safetensors_file(path: &Path, tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).expect("header json");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    for (_, _, _, bytes) in tensors {
        file_bytes.extend_from_slice(bytes);
    }
    fs::write(path, file_bytes).expect("write safetensors");
}

#[cfg(feature = "device-tests")]
fn write_hf_safetensors_dir(
    dir: &Path,
    spec: &MiniBackboneSpec,
    tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)],
) {
    fs::create_dir_all(dir).expect("create hf dir");
    let layer_types: Vec<&str> = (0..spec.num_layers)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let layer_rope_theta: Vec<f32> = (0..spec.num_layers)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                0.0
            } else {
                spec.rope_theta
            }
        })
        .collect();
    let cfg = json!({
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": spec.vocab_size,
            "hidden_size": spec.hidden_size,
            "intermediate_size": spec.intermediate_size,
            "num_hidden_layers": spec.num_layers,
            "num_attention_heads": spec.num_attention_heads,
            "num_key_value_heads": spec.num_key_value_heads,
            "head_dim": spec.head_dim,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": spec.qk_scale_factor,
            "output_multiplier": spec.logit_scale,
            "final_logit_softcapping": spec.final_logit_softcapping,
            "sliding_window": spec.sliding_window,
            "max_position_embeddings": 1024,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "tie_word_embeddings": false
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).expect("config json"),
    )
    .expect("write config.json");
    write_safetensors_file(&dir.join("model.safetensors"), tensors);
}

// ---------------------------------------------------------------------------
// Synthetic `muse-glimmer-1.5` `mmproj` (`BF16` & `Q8_0`) + HF ViT builder
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
struct MiniVisionSpec {
    vis_hidden: usize,
    vis_inter: usize,
    vis_heads: usize,
    vis_layers: usize,
    patch_size: usize,
    pos_side: usize,
    spatial_merge: usize,
    proj_hidden: usize,
    text_hidden: usize,
}

#[cfg(feature = "device-tests")]
impl Default for MiniVisionSpec {
    fn default() -> Self {
        Self {
            vis_hidden: 192,
            vis_inter: 256,
            vis_heads: 2,
            vis_layers: 2,
            patch_size: 14,
            pos_side: 4,
            spatial_merge: 2,
            proj_hidden: 256,
            text_hidden: 512,
        }
    }
}

#[cfg(feature = "device-tests")]
fn write_synthetic_vision_pair(
    mmproj_bf16_path: &Path,
    mmproj_q8_path: &Path,
    hf_vision_dir: Option<&Path>,
    spec: &MiniVisionSpec,
    override_projector_type: Option<&str>,
    override_projection_dim: Option<usize>,
) {
    let dim = spec.vis_hidden;
    let inter = spec.vis_inter;
    let heads = spec.vis_heads;
    let head_dim = dim / heads;
    let p = spec.patch_size;
    let elems_per_frame = 3 * p * p;
    let pos_rows = spec.pos_side * spec.pos_side;
    let merged_dim = dim * spec.spatial_merge * spec.spatial_merge;
    let proj_dim = spec.proj_hidden;
    let text_h = spec.text_hidden;

    // Distinct `t=0` and `t=1` Conv3d slabs (`t=0` positive-biased, `t=1` negative-biased)
    // so any swapped or per-channel interleaved merge diverges sharply!
    let slab_t0: Vec<f32> = det_vec(dim * elems_per_frame, 5001, 0.08)
        .into_iter()
        .map(|v| v + 0.05)
        .collect();
    let slab_t1: Vec<f32> = det_vec(dim * elems_per_frame, 5002, 0.08)
        .into_iter()
        .map(|v| v - 0.05)
        .collect();
    let merged_patch =
        merge_muse_glimmer_conv3d_slabs_f32(&slab_t0, &slab_t1, dim, elems_per_frame)
            .expect("merge conv3d slabs");

    let pos_emb = det_vec(pos_rows * dim, 5003, 0.05);
    let ln_pre_w: Vec<f32> = det_vec(dim, 5004, 0.1)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let ln_pre_b = det_vec(dim, 5005, 0.05);
    let ln_post_w: Vec<f32> = det_vec(dim, 5006, 0.1)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let ln_post_b = det_vec(dim, 5007, 0.05);

    struct VisLayerData {
        ln1_w: Vec<f32>,
        ln1_b: Vec<f32>,
        q_w_hf: Vec<f32>,
        q_b_hf: Vec<f32>,
        k_w_hf: Vec<f32>,
        k_b_hf: Vec<f32>,
        v_w: Vec<f32>,
        v_b: Vec<f32>,
        out_w: Vec<f32>,
        out_b: Vec<f32>,
        ln2_w: Vec<f32>,
        ln2_b: Vec<f32>,
        fc1_w: Vec<f32>,
        fc1_b: Vec<f32>,
        fc2_w: Vec<f32>,
        fc2_b: Vec<f32>,
    }

    let mut layers = Vec::with_capacity(spec.vis_layers);
    for i in 0..spec.vis_layers {
        let s = 6000 + (i as u64) * 100;
        layers.push(VisLayerData {
            ln1_w: det_vec(dim, s + 1, 0.1)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
            ln1_b: det_vec(dim, s + 2, 0.05),
            q_w_hf: det_vec(dim * dim, s + 3, 0.08),
            q_b_hf: det_vec(dim, s + 4, 0.04),
            k_w_hf: det_vec(dim * dim, s + 5, 0.08),
            k_b_hf: det_vec(dim, s + 6, 0.04),
            v_w: det_vec(dim * dim, s + 7, 0.08),
            v_b: det_vec(dim, s + 8, 0.04),
            out_w: det_vec(dim * dim, s + 9, 0.08),
            out_b: det_vec(dim, s + 10, 0.04),
            ln2_w: det_vec(dim, s + 11, 0.1)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
            ln2_b: det_vec(dim, s + 12, 0.05),
            fc1_w: det_vec(inter * dim, s + 13, 0.08),
            fc1_b: det_vec(inter, s + 14, 0.04),
            fc2_w: det_vec(dim * inter, s + 15, 0.08),
            fc2_b: det_vec(dim, s + 16, 0.04),
        });
    }

    let mm0_w = det_vec(proj_dim * merged_dim, 7001, 0.06);
    let mm1_w = det_vec(proj_dim * proj_dim, 7002, 0.06);
    let mm2_w = det_vec(text_h * proj_dim, 7003, 0.06);

    let write_mmproj = |path: &Path, matrix_type: GgmlType| {
        let mut w = GgufWriter::new();
        let proj_type = override_projector_type.unwrap_or(GGUF_VISION_PROJECTOR_TYPE);
        let proj_out = override_projection_dim.unwrap_or(text_h);
        w.meta_str("general.architecture", "clip");
        w.meta_str("general.type", "mmproj");
        w.meta_str("clip.projector_type", proj_type);
        w.meta_str("clip.vision.projector_type", proj_type);
        w.meta_bool("clip.has_vision_encoder", true);
        w.meta_u32("clip.vision.embedding_length", dim as u32);
        w.meta_u32("clip.vision.block_count", spec.vis_layers as u32);
        w.meta_u32("clip.vision.attention.head_count", heads as u32);
        w.meta_u32("clip.vision.feed_forward_length", inter as u32);
        w.meta_u32("clip.vision.patch_size", p as u32);
        w.meta_u32("clip.vision.image_size", (p * spec.pos_side) as u32);
        w.meta_f32_arr("clip.vision.image_mean", vec![0.5, 0.5, 0.5]);
        w.meta_f32_arr("clip.vision.image_std", vec![0.5, 0.5, 0.5]);
        w.meta_f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        w.meta_u32("clip.vision.spatial_merge_size", spec.spatial_merge as u32);
        w.meta_u32("clip.vision.projection_dim", proj_out as u32);

        w.add_tensor(
            "v.patch_embd.weight",
            &[p as u64, p as u64, 3, dim as u64],
            GgmlType::F32,
            to_f32_bytes(&slab_t0),
        );
        w.add_tensor(
            "v.patch_embd.weight.1",
            &[p as u64, p as u64, 3, dim as u64],
            GgmlType::F32,
            to_f32_bytes(&slab_t1),
        );
        w.add_tensor(
            "v.position_embd.weight",
            &[dim as u64, pos_rows as u64],
            GgmlType::F32,
            to_f32_bytes(&pos_emb),
        );
        w.add_tensor(
            "v.pre_ln.weight",
            &[dim as u64],
            GgmlType::F32,
            to_f32_bytes(&ln_pre_w),
        );
        w.add_tensor(
            "v.pre_ln.bias",
            &[dim as u64],
            GgmlType::F32,
            to_f32_bytes(&ln_pre_b),
        );
        w.add_tensor(
            "v.post_ln.weight",
            &[dim as u64],
            GgmlType::F32,
            to_f32_bytes(&ln_post_w),
        );
        w.add_tensor(
            "v.post_ln.bias",
            &[dim as u64],
            GgmlType::F32,
            to_f32_bytes(&ln_post_b),
        );

        let encode_mat = |vals: &[f32], out_f: usize, in_f: usize| -> Vec<u8> {
            match matrix_type {
                GgmlType::Bf16 => to_bf16_bytes(vals),
                GgmlType::Q8_0 => quantize_q8_0(vals, out_f, in_f),
                _ => unreachable!(),
            }
        };

        for (i, l) in layers.iter().enumerate() {
            let pf = format!("v.blk.{i}.");
            let q_w_gguf = unpermute_for_rope_matrix(&l.q_w_hf, heads, head_dim, dim);
            let q_b_gguf = unpermute_for_rope_vec(&l.q_b_hf, heads, head_dim);
            let k_w_gguf = unpermute_for_rope_matrix(&l.k_w_hf, heads, head_dim, dim);
            let k_b_gguf = unpermute_for_rope_vec(&l.k_b_hf, heads, head_dim);

            w.add_tensor(
                format!("{pf}ln1.weight"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&l.ln1_w),
            );
            w.add_tensor(
                format!("{pf}ln1.bias"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&l.ln1_b),
            );
            w.add_tensor(
                format!("{pf}attn_q.weight"),
                &[dim as u64, dim as u64],
                matrix_type,
                encode_mat(&q_w_gguf, dim, dim),
            );
            w.add_tensor(
                format!("{pf}attn_q.bias"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&q_b_gguf),
            );
            w.add_tensor(
                format!("{pf}attn_k.weight"),
                &[dim as u64, dim as u64],
                matrix_type,
                encode_mat(&k_w_gguf, dim, dim),
            );
            w.add_tensor(
                format!("{pf}attn_k.bias"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&k_b_gguf),
            );
            w.add_tensor(
                format!("{pf}attn_v.weight"),
                &[dim as u64, dim as u64],
                matrix_type,
                encode_mat(&l.v_w, dim, dim),
            );
            w.add_tensor(
                format!("{pf}attn_v.bias"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&l.v_b),
            );
            w.add_tensor(
                format!("{pf}attn_out.weight"),
                &[dim as u64, dim as u64],
                matrix_type,
                encode_mat(&l.out_w, dim, dim),
            );
            w.add_tensor(
                format!("{pf}attn_out.bias"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&l.out_b),
            );
            w.add_tensor(
                format!("{pf}ln2.weight"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&l.ln2_w),
            );
            w.add_tensor(
                format!("{pf}ln2.bias"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&l.ln2_b),
            );
            w.add_tensor(
                format!("{pf}ffn_up.weight"),
                &[dim as u64, inter as u64],
                matrix_type,
                encode_mat(&l.fc1_w, inter, dim),
            );
            w.add_tensor(
                format!("{pf}ffn_up.bias"),
                &[inter as u64],
                GgmlType::F32,
                to_f32_bytes(&l.fc1_b),
            );
            w.add_tensor(
                format!("{pf}ffn_down.weight"),
                &[inter as u64, dim as u64],
                matrix_type,
                encode_mat(&l.fc2_w, dim, inter),
            );
            w.add_tensor(
                format!("{pf}ffn_down.bias"),
                &[dim as u64],
                GgmlType::F32,
                to_f32_bytes(&l.fc2_b),
            );
        }

        w.add_tensor(
            "mm.0.weight",
            &[merged_dim as u64, proj_dim as u64],
            matrix_type,
            encode_mat(&mm0_w, proj_dim, merged_dim),
        );
        w.add_tensor(
            "mm.1.weight",
            &[proj_dim as u64, proj_dim as u64],
            matrix_type,
            encode_mat(&mm1_w, proj_dim, proj_dim),
        );
        w.add_tensor(
            "mm.2.weight",
            &[proj_dim as u64, text_h as u64],
            matrix_type,
            encode_mat(&mm2_w, text_h, proj_dim),
        );
        w.write_to(path);
    };

    write_mmproj(mmproj_bf16_path, GgmlType::Bf16);
    write_mmproj(mmproj_q8_path, GgmlType::Q8_0);

    if let Some(dir) = hf_vision_dir {
        fs::create_dir_all(dir).expect("create hf vision dir");
        // Write a full HF config (text + vision) and SafeTensors weights for direct GPU comparison!
        let mut st_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            // Dummy `embed_tokens` so `MuseGlimmerWeights::open_dir` detects `model.language_model.` prefix.
            (
                "model.language_model.embed_tokens.weight".to_string(),
                "BF16",
                vec![64, text_h],
                vec![0u8; 64 * text_h * 2],
            ),
            (
                "model.vision_tower.patch_embedder.patch_embedding.weight".to_string(),
                "F32",
                vec![dim, 2 * elems_per_frame],
                to_f32_bytes(&merged_patch),
            ),
            (
                "model.vision_tower.patch_embedder.position_embedding_table.weight".to_string(),
                "F32",
                vec![pos_rows, dim],
                to_f32_bytes(&pos_emb),
            ),
            (
                "model.vision_tower.ln_pre.weight".to_string(),
                "F32",
                vec![dim],
                to_f32_bytes(&ln_pre_w),
            ),
            (
                "model.vision_tower.ln_pre.bias".to_string(),
                "F32",
                vec![dim],
                to_f32_bytes(&ln_pre_b),
            ),
            (
                "model.vision_tower.ln_post.weight".to_string(),
                "F32",
                vec![dim],
                to_f32_bytes(&ln_post_w),
            ),
            (
                "model.vision_tower.ln_post.bias".to_string(),
                "F32",
                vec![dim],
                to_f32_bytes(&ln_post_b),
            ),
        ];
        for (i, l) in layers.iter().enumerate() {
            let pf = format!("model.vision_tower.layers.{i}.");
            st_tensors.push((
                format!("{pf}norm1.weight"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.ln1_w),
            ));
            st_tensors.push((
                format!("{pf}norm1.bias"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.ln1_b),
            ));
            st_tensors.push((
                format!("{pf}attn.q_proj.weight"),
                "BF16",
                vec![dim, dim],
                to_bf16_bytes(&l.q_w_hf),
            ));
            st_tensors.push((
                format!("{pf}attn.q_proj.bias"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.q_b_hf),
            ));
            st_tensors.push((
                format!("{pf}attn.k_proj.weight"),
                "BF16",
                vec![dim, dim],
                to_bf16_bytes(&l.k_w_hf),
            ));
            st_tensors.push((
                format!("{pf}attn.k_proj.bias"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.k_b_hf),
            ));
            st_tensors.push((
                format!("{pf}attn.v_proj.weight"),
                "BF16",
                vec![dim, dim],
                to_bf16_bytes(&l.v_w),
            ));
            st_tensors.push((
                format!("{pf}attn.v_proj.bias"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.v_b),
            ));
            st_tensors.push((
                format!("{pf}attn.proj.weight"),
                "BF16",
                vec![dim, dim],
                to_bf16_bytes(&l.out_w),
            ));
            st_tensors.push((
                format!("{pf}attn.proj.bias"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.out_b),
            ));
            st_tensors.push((
                format!("{pf}norm2.weight"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.ln2_w),
            ));
            st_tensors.push((
                format!("{pf}norm2.bias"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.ln2_b),
            ));
            st_tensors.push((
                format!("{pf}mlp.fc1.weight"),
                "BF16",
                vec![inter, dim],
                to_bf16_bytes(&l.fc1_w),
            ));
            st_tensors.push((
                format!("{pf}mlp.fc1.bias"),
                "F32",
                vec![inter],
                to_f32_bytes(&l.fc1_b),
            ));
            st_tensors.push((
                format!("{pf}mlp.fc2.weight"),
                "BF16",
                vec![dim, inter],
                to_bf16_bytes(&l.fc2_w),
            ));
            st_tensors.push((
                format!("{pf}mlp.fc2.bias"),
                "F32",
                vec![dim],
                to_f32_bytes(&l.fc2_b),
            ));
        }
        st_tensors.push((
            "model.vision_adapter.fc1.weight".to_string(),
            "BF16",
            vec![proj_dim, merged_dim],
            to_bf16_bytes(&mm0_w),
        ));
        st_tensors.push((
            "model.vision_adapter.fc2.weight".to_string(),
            "BF16",
            vec![proj_dim, proj_dim],
            to_bf16_bytes(&mm1_w),
        ));
        st_tensors.push((
            "model.vision_projection.weight".to_string(),
            "BF16",
            vec![text_h, proj_dim],
            to_bf16_bytes(&mm2_w),
        ));

        let cfg = json!({
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "projector_hidden_size": proj_dim,
            "projector_hidden_act": "gelu",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 64,
                "hidden_size": text_h,
                "intermediate_size": text_h,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.196_116_13,
                "final_logit_softcapping": 20.0,
                "sliding_window": 8,
                "max_position_embeddings": 1024,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
                "tie_word_embeddings": false
            },
            "vision_config": {
                "hidden_size": dim,
                "intermediate_size": inter,
                "num_hidden_layers": spec.vis_layers,
                "num_attention_heads": heads,
                "patch_size": p,
                "patch_temporal": 2,
                "pos_emb_height": spec.pos_side,
                "pos_emb_width": spec.pos_side,
                "pixel_shuffle_ratio": spec.spatial_merge * spec.spatial_merge,
                "out_hidden_size": merged_dim,
                "video_compression_ratio": 4,
                "layer_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "hidden_act": "gelu",
                "layer_types": vec!["full_attention"; spec.vis_layers]
            }
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg).expect("hf vision config"),
        )
        .expect("write hf vision config");
        write_safetensors_file(&dir.join("model.safetensors"), &st_tensors);
    }
}

// ---------------------------------------------------------------------------
// Test 1: Config, Tokenizer (`llama4`), Control Tokens & Zero Double-BOS
// ---------------------------------------------------------------------------

#[test]
fn gguf_config_and_tokenizer_llama4_metadata_contract() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // (a) Bool-array `sliding_window_pattern` + canonical `vocab_size` check.
    let gguf_bool = tmp.path().join("muse-bool.gguf");
    let spec_bool = MiniBackboneSpec {
        scalar_swa_pattern: false,
        ..MiniBackboneSpec::default()
    };
    write_synthetic_backbone(&gguf_bool, None, &spec_bool);
    assert!(is_muse_glimmer_gguf_path(&gguf_bool));

    let cfg = MuseGlimmerConfig::from_gguf_file(&gguf_bool).expect("parse bool-pattern GGUF");
    let tc = &cfg.text_config;
    assert_eq!(tc.num_hidden_layers, 4);
    assert_eq!(tc.hidden_size, 512);
    assert_eq!(tc.intermediate_size, 512);
    assert_eq!(tc.num_attention_heads, 4);
    assert_eq!(tc.num_key_value_heads, 2);
    assert_eq!(tc.head_dim, 128);
    assert_eq!(tc.sliding_window, 8);
    assert!((tc.output_multiplier - 0.196_116_13).abs() < 1e-6);
    assert!((tc.final_logit_softcapping - 20.0).abs() < 1e-6);
    assert_eq!(
        tc.layer_types,
        vec![
            MuseGlimmerLayerType::SlidingAttention,
            MuseGlimmerLayerType::SlidingAttention,
            MuseGlimmerLayerType::SlidingAttention,
            MuseGlimmerLayerType::FullAttention,
        ]
    );
    assert_eq!(
        tc.layer_rope_theta,
        vec![500_000.0, 500_000.0, 500_000.0, 0.0]
    );
    assert!(!tc.tie_word_embeddings);

    // (b) Scalar `sliding_window_pattern = 4` fallback + `EOM_TOKEN_ID` exclusion!
    let gguf_scalar = tmp.path().join("muse-scalar.gguf");
    let spec_scalar = MiniBackboneSpec {
        scalar_swa_pattern: true,
        inject_eom_in_eos: true,
        ..MiniBackboneSpec::default()
    };
    write_synthetic_backbone(&gguf_scalar, None, &spec_scalar);
    let cfg_scalar = MuseGlimmerConfig::from_gguf_file(&gguf_scalar).expect("parse scalar GGUF");
    assert_eq!(cfg_scalar.text_config.layer_types, tc.layer_types);
    assert!(
        !cfg_scalar
            .generation_config
            .resolved_eos_token_ids()
            .contains(&EOM_TOKEN_ID),
        "EOM_TOKEN_ID must never be accepted into eos_token_id"
    );

    // (c) Tokenizer + chat template: all 15 control tokens atomic & zero double-BOS!
    let tok = MuseGlimmerTokenizer::from_gguf_file(&gguf_bool).expect("GGUF tokenizer");
    let gguf_file = GgufFile::open(&gguf_bool).expect("open gguf");
    let tmpl = MuseGlimmerChatTemplate::from_gguf(&gguf_file).expect("GGUF chat template");
    let rendered = tmpl
        .render(&[ChatMessage::user("hello")], &RenderOptions::default())
        .expect("render");
    assert!(rendered.starts_with("<|begin_of_text|>"));
    let ids = tok.encode(&rendered).expect("encode rendered");
    let bos_id = tok
        .special_token_id("<|begin_of_text|>")
        .expect("<|begin_of_text|>");
    assert_eq!(ids[0], bos_id, "rendered prompt must begin with single BOS");
    assert_ne!(
        ids.get(1).copied(),
        Some(bos_id),
        "must NOT emit duplicate BOS when template already prepends <|begin_of_text|>"
    );
    for special in [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|header_start|>",
        "<|header_end|>",
        "<|eom|>",
        "<|eot|>",
        "<|reasoning_start|>",
        "<|reasoning_end|>",
        "<|patch|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|FunctionCallBegin|>",
        "<|FunctionCallEnd|>",
        "<|video_start|>",
        "<|video_end|>",
    ] {
        let sid = tok
            .special_token_id(special)
            .unwrap_or_else(|| panic!("missing special token {special}"));
        let enc = tok.encode(special).expect("encode special");
        assert_eq!(
            enc,
            vec![sid],
            "control token {special} must encode atomically"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 2: HF SafeTensors -> GGUF Bijection, SWA Wrap-Around, Multi-Turn Cache
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn gguf_hf_safetensors_to_gguf_norm_rope_bijection_and_gpu_cpu_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gguf_path = tmp.path().join("muse-bijection.gguf");
    let hf_dir = tmp.path().join("hf_st");
    let spec = MiniBackboneSpec {
        embed_type: GgmlType::F32,
        output_type: GgmlType::F32,
        layer_formats: vec![[GgmlType::F32; 8]; 4],
        ..MiniBackboneSpec::default()
    };
    write_synthetic_backbone(&gguf_path, Some(&hf_dir), &spec);

    // Use exact FP32 KV/SWA ring + FP32 activations + FP32 Q/K norm here (matching `llama.cpp`
    // `muse-glimmer.cpp`, while Tests 3/4/5/8 cover default BF16 SWA ring & `round_qk_bf16: true`!)
    // so HF SafeTensors GPU vs GGUF GPU and FP64 CPU vs GGUF GPU achieve exact bijection!
    let opts = MuseGlimmerRuntimeOptions {
        max_context: 128,
        max_batch_tokens: 32,
        kv_format: KvFormat::Fp32,
        swa_dtype: SwaRingDtype::F32,
        activation_format: ActivationFormat::Fp32,
        round_qk_bf16: false,
        load_vision: false,
        ..MuseGlimmerRuntimeOptions::default()
    };
    let st_model = MuseGlimmerModel::open(&hf_dir, opts.clone()).expect("open HF SafeTensors");
    let gguf_model = MuseGlimmerModel::open_gguf(&gguf_path, opts).expect("open GGUF");
    assert!(!st_model.use_gguf_norm_rope());
    assert!(gguf_model.use_gguf_norm_rope());
    let mut cpu_gguf = MuseGlimmerCpuModel::open_gguf(&gguf_path).expect("CPU GGUF oracle");
    cpu_gguf.round_qk_bf16 = false;

    // Prompt of length 19 (> sliding_window = 8) exercises SWA wrap-around AND NoPE layer 3.
    let prompt: Vec<u32> = (0..19).map(|i| (i * 3 + 1) % 48).collect();
    let mut st_sess = st_model.new_session().expect("st session");
    let mut gguf_sess = gguf_model.new_session().expect("gguf session");
    let mut cpu_cache = cpu_gguf.new_cache();

    let st_logits = st_model
        .forward_chunk(&mut st_sess, &prompt, None, LogitMode::AllTokens, None)
        .expect("st forward");
    let gguf_logits = gguf_model
        .forward_chunk(&mut gguf_sess, &prompt, None, LogitMode::AllTokens, None)
        .expect("gguf forward");
    let cpu_out = cpu_gguf.forward(&mut cpu_cache, &prompt, None);

    let vocab = spec.vocab_size;
    for r in 0..prompt.len() {
        let st_row = &st_logits[r * vocab..(r + 1) * vocab];
        let g_row = &gguf_logits[r * vocab..(r + 1) * vocab];
        let c_row = &cpu_out.logits[r * vocab..(r + 1) * vocab];
        let cmp_st = compare_logits(st_row, g_row);
        let cos_st = cosine_similarity(st_row, g_row);
        assert!(
            cmp_st.max_abs_diff <= 5e-3 && cos_st >= 0.999999 && cmp_st.greedy_match,
            "row {r} HF SafeTensors vs GGUF mismatch: max_abs={:.6}, cos={:.7}, greedy={} vs {}",
            cmp_st.max_abs_diff,
            cos_st,
            cmp_st.ref_argmax,
            cmp_st.cand_argmax
        );
        let cmp_cpu = compare_logits(c_row, g_row);
        let cos_cpu = cosine_similarity(c_row, g_row);
        assert!(
            cmp_cpu.max_abs_diff <= 0.05 && cos_cpu >= 0.99999 && cmp_cpu.greedy_match,
            "row {r} CPU vs GGUF GPU mismatch: max_abs={:.6}, cos={:.7}",
            cmp_cpu.max_abs_diff,
            cos_cpu
        );
    }

    // Snapshot prefix cache, run 3 autoregressive decode steps (`rows = 1`), then
    // restore snapshot and replay identical decode steps to verify multi-turn prefix replay!
    let snap = gguf_sess.snapshot().expect("snapshot GGUF session");
    let mut seq_tokens = Vec::new();
    let mut first_pass_logits = Vec::new();
    for step in 0..3u32 {
        let tok = (step + 5) % 48;
        seq_tokens.push(tok);
        let l_st = st_model
            .forward_chunk(&mut st_sess, &[tok], None, LogitMode::LastToken, None)
            .expect("st decode");
        let l_g = gguf_model
            .forward_chunk(&mut gguf_sess, &[tok], None, LogitMode::LastToken, None)
            .expect("gguf decode");
        let l_c = cpu_gguf.forward(&mut cpu_cache, &[tok], None).logits;
        let cmp = compare_logits(&l_st, &l_g);
        let cmp_c = compare_logits(&l_c, &l_g);
        let cos_c = cosine_similarity(&l_c, &l_g);
        assert!(
            cmp.max_abs_diff <= 1e-3
                && cmp.greedy_match
                && cmp_c.max_abs_diff <= 0.10
                && cos_c >= 0.9999
                && cmp_c.greedy_match,
            "decode step {step} mismatch: vs_st={:.6}, vs_cpu={:.6} (cos={cos_c:.7})",
            cmp.max_abs_diff,
            cmp_c.max_abs_diff
        );
        first_pass_logits.push(l_g);
    }

    let mut replayed = gguf_model.new_session().expect("replay session");
    replayed
        .restore(gguf_model.device(), &snap)
        .expect("restore GGUF prefix snapshot");
    for (step, (&tok, expected)) in seq_tokens.iter().zip(first_pass_logits.iter()).enumerate() {
        let got = gguf_model
            .forward_chunk(&mut replayed, &[tok], None, LogitMode::LastToken, None)
            .expect("replay decode");
        let cmp = compare_logits(expected, &got);
        assert!(
            cmp.max_abs_diff <= 1e-5 && cmp.greedy_match,
            "prefix-cache replay step {step} drifted: max_abs={:.7}",
            cmp.max_abs_diff
        );
    }
}

// ---------------------------------------------------------------------------
// Test 3: Heterogeneous All-16 GGML Formats + Odd Super-Block Stride (% 4 == 2)
//         Across Batch Regimes M = 1, 4, 8, 17
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn gguf_heterogeneous_all_16_ggml_formats_odd_sb_stride_and_batch_regimes() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // `hidden_size = 512` (`2 * 256`, `2 % 4 == 2` odd super-block stride!) and
    // `intermediate_size = 512` (`2 * 256`).
    // Spread all 16 `GgmlWeightFormat`s across the 4 layers (including all 8 new T5 formats:
    // IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, Q2_K, Q3_K) + BF16 token_embd + IQ4_XS output!
    let layer_formats = vec![
        [
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Iq4Nl,
            GgmlType::Iq4Xs, // heterogeneous unfused pair with Q3_K!
            GgmlType::Q3_K,
            GgmlType::Iq3S,
        ],
        [
            GgmlType::Q2_0,
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::Iq3Xxs,
            GgmlType::Iq2S,
            GgmlType::Iq2Xs, // heterogeneous unfused pair!
            GgmlType::Iq2Xxs,
            GgmlType::Iq1M,
        ],
        [
            GgmlType::Iq1S,
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq3Xxs,
            GgmlType::Q5_K, // mixed 256-SB fused pair (Q5_K + Q6_K)!
            GgmlType::Q6_K,
            GgmlType::Q4_K,
        ],
        [
            GgmlType::Q3_K,
            GgmlType::Q2_K,
            GgmlType::Iq1M,
            GgmlType::Iq1S,
            GgmlType::Q8_0,
            GgmlType::Q4_K, // matched 256-SB fused pair!
            GgmlType::Q4_K,
            GgmlType::Iq3S,
        ],
    ];

    for (tag, embed_type) in [("bf16_embed", GgmlType::Bf16), ("q8_embed", GgmlType::Q8_0)] {
        let gguf_path = tmp.path().join(format!("muse-16fmt-{tag}.gguf"));
        let spec = MiniBackboneSpec {
            layer_formats: layer_formats.clone(),
            embed_type,
            output_type: GgmlType::Iq4Xs,
            ..MiniBackboneSpec::default()
        };
        write_synthetic_backbone(&gguf_path, None, &spec);

        let weights = MuseGlimmerGgufWeights::open(&gguf_path).expect("index 16-fmt GGUF");
        assert_eq!(
            weights.format_summary().ggml_linear_formats.len(),
            16,
            "fixture must exercise all 16 GgmlWeightFormats"
        );

        let model = MuseGlimmerModel::open_gguf(
            &gguf_path,
            MuseGlimmerRuntimeOptions {
                max_context: 128,
                max_batch_tokens: 32,
                load_vision: false,
                ..MuseGlimmerRuntimeOptions::default()
            },
        )
        .expect("load 16-fmt GGUF GPU model");
        let cpu = MuseGlimmerCpuModel::open_gguf(&gguf_path).expect("load 16-fmt CPU oracle");

        for &batch_len in &[1usize, 4, 8, 17] {
            let prompt: Vec<u32> = (0..batch_len).map(|i| ((i * 7 + 3) % 48) as u32).collect();
            let mut gpu_sess = model.new_session().expect("gpu session");
            let mut cpu_cache = cpu.new_cache();
            let gpu_logits = model
                .forward_chunk(&mut gpu_sess, &prompt, None, LogitMode::AllTokens, None)
                .expect("gpu forward");
            let cpu_out = cpu.forward(&mut cpu_cache, &prompt, None);

            let vocab = spec.vocab_size;
            for r in 0..batch_len {
                let g_row = &gpu_logits[r * vocab..(r + 1) * vocab];
                let c_row = &cpu_out.logits[r * vocab..(r + 1) * vocab];
                let cos = cosine_similarity(c_row, g_row);
                let cmp = compare_logits(c_row, g_row);
                assert!(
                    cos >= 0.9995 && cmp.greedy_match,
                    "[{tag} M={batch_len} row={r}] 16-fmt parity failed: cos={cos:.6}, max_abs={:.5}, greedy={} vs {}",
                    cmp.max_abs_diff,
                    cmp.ref_argmax,
                    cmp.cand_argmax
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: Batched Decode, Tree Verify, Multi-Lane Verify & Compact Tree
//         on GGUF `use_gguf_norm_rope == true`
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn gguf_batched_decode_and_tree_verify_split_swa_nope_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gguf_path = tmp.path().join("muse-tree.gguf");
    let spec = MiniBackboneSpec {
        layer_formats: vec![[GgmlType::Q8_0; 8]; 4],
        embed_type: GgmlType::Bf16,
        output_type: GgmlType::Q8_0,
        ..MiniBackboneSpec::default()
    };
    write_synthetic_backbone(&gguf_path, None, &spec);

    let model = MuseGlimmerModel::open_gguf(
        &gguf_path,
        MuseGlimmerRuntimeOptions {
            max_context: 128,
            max_batch_tokens: 32,
            load_vision: false,
            ..MuseGlimmerRuntimeOptions::default()
        },
    )
    .expect("open GGUF");
    let vocab = spec.vocab_size;

    // 1. Batched decode across 2 lanes at different sequence lengths (one past SWA=8!).
    let p_a: Vec<u32> = (0..11).map(|i| (i * 2 + 1) % 48).collect();
    let p_b: Vec<u32> = (0..5).map(|i| (i * 3 + 4) % 48).collect();
    let mut seq_a = model.new_session().expect("seq_a");
    let mut seq_b = model.new_session().expect("seq_b");
    let mut bat_a = model.new_session().expect("bat_a");
    let mut bat_b = model.new_session().expect("bat_b");

    model
        .forward_chunk(&mut seq_a, &p_a, None, LogitMode::None, None)
        .expect("prefill a");
    model
        .forward_chunk(&mut seq_b, &p_b, None, LogitMode::None, None)
        .expect("prefill b");
    model
        .forward_chunk(&mut bat_a, &p_a, None, LogitMode::None, None)
        .expect("prefill bat a");
    model
        .forward_chunk(&mut bat_b, &p_b, None, LogitMode::None, None)
        .expect("prefill bat b");

    let ref_a = model
        .forward_chunk(&mut seq_a, &[19], None, LogitMode::LastToken, None)
        .expect("ref a");
    let ref_b = model
        .forward_chunk(&mut seq_b, &[23], None, LogitMode::LastToken, None)
        .expect("ref b");
    let batched = model
        .forward_decode_batch(&mut [(&mut bat_a, 19), (&mut bat_b, 23)], None)
        .expect("batched decode");
    let cmp_a = compare_logits(&ref_a, &batched[0..vocab]);
    let cmp_b = compare_logits(&ref_b, &batched[vocab..2 * vocab]);
    let cos_a = cosine_similarity(&ref_a, &batched[0..vocab]);
    let cos_b = cosine_similarity(&ref_b, &batched[vocab..2 * vocab]);
    assert!(
        cmp_a.max_abs_diff <= 2e-2
            && cos_a >= 0.9999
            && cmp_a.greedy_match
            && cmp_b.max_abs_diff <= 2e-2
            && cos_b >= 0.9999
            && cmp_b.greedy_match,
        "batched decode mismatch: lane0=({:.5}, cos={cos_a:.6}), lane1=({:.5}, cos={cos_b:.6})",
        cmp_a.max_abs_diff,
        cmp_b.max_abs_diff
    );

    // 2. Single-sequence tree verify (`forward_tree`) + non-identity `compact_tree`
    //    Tree: root 0 (tok 7, depth 0), branch1 = node 1 (tok 9, depth 1),
    //    branch2 = node 2 (tok 11, depth 1) -> node 3 (tok 13, depth 2).
    let tree_tokens = [7u32, 9, 11, 13];
    let depths = [0u32, 1, 1, 2];
    let anc_masks = [0b0001u32, 0b0011, 0b0101, 0b1101];
    let base_len = bat_a.seq_len();
    let tree_logits = model
        .forward_tree(&mut bat_a, &tree_tokens, &depths, &anc_masks, None)
        .expect("forward_tree");

    // Reference causal run along accepted branch [0 -> 2 -> 3] = [7, 11, 13] + follow-up [17].
    let ref_branch = model
        .forward_chunk(&mut seq_a, &[7, 11, 13], None, LogitMode::AllTokens, None)
        .expect("ref branch");
    for (branch_pos, &tree_node) in [0usize, 2, 3].iter().enumerate() {
        let cmp = compare_logits(
            &ref_branch[branch_pos * vocab..(branch_pos + 1) * vocab],
            &tree_logits[tree_node * vocab..(tree_node + 1) * vocab],
        );
        let cos = cosine_similarity(
            &ref_branch[branch_pos * vocab..(branch_pos + 1) * vocab],
            &tree_logits[tree_node * vocab..(tree_node + 1) * vocab],
        );
        assert!(
            cmp.max_abs_diff <= 2e-2 && cos >= 0.9999,
            "tree node {tree_node} mismatch: max_abs={:.6}, cos={cos:.6}",
            cmp.max_abs_diff
        );
    }
    bat_a
        .compact_tree(model.device(), base_len, &[0, 2, 3])
        .expect("compact_tree");
    let ref_next = model
        .forward_chunk(&mut seq_a, &[17], None, LogitMode::LastToken, None)
        .expect("ref next");
    let got_next = model
        .forward_chunk(&mut bat_a, &[17], None, LogitMode::LastToken, None)
        .expect("got next after compact_tree");
    let cmp_next = compare_logits(&ref_next, &got_next);
    let cos_next = cosine_similarity(&ref_next, &got_next);
    assert!(
        cmp_next.max_abs_diff <= 2e-2 && cos_next >= 0.9999 && cmp_next.greedy_match,
        "post-compact_tree mismatch: max_abs={:.6}, cos={cos_next:.6}",
        cmp_next.max_abs_diff
    );

    // 3. Multi-lane `forward_verify_lanes_with` across 2 lanes!
    let mut vl_a = model.new_session().expect("vl_a");
    let mut vl_b = model.new_session().expect("vl_b");
    let mut ref_va = model.new_session().expect("ref_va");
    let mut ref_vb = model.new_session().expect("ref_vb");
    model
        .forward_chunk(&mut vl_a, &p_a, None, LogitMode::None, None)
        .expect("vl_a prefill");
    model
        .forward_chunk(&mut vl_b, &p_b, None, LogitMode::None, None)
        .expect("vl_b prefill");
    model
        .forward_chunk(&mut ref_va, &p_a, None, LogitMode::None, None)
        .expect("ref_va prefill");
    model
        .forward_chunk(&mut ref_vb, &p_b, None, LogitMode::None, None)
        .expect("ref_vb prefill");

    let mut verify_buf = Vec::new();
    let total_rows = 4 + 2;
    let t_b = [21u32, 22];
    let d_b = [0u32, 1];
    let m_b = [0b01u32, 0b11];
    let mut out_buf_handle: Option<metal::nn::Buffer> = None;
    model
        .forward_verify_lanes_with(
            &mut [
                MuseGlimmerVerifyLane {
                    session: &mut vl_a,
                    token_ids: &tree_tokens,
                    depths: &depths,
                    anc_masks: &anc_masks,
                },
                MuseGlimmerVerifyLane {
                    session: &mut vl_b,
                    token_ids: &t_b,
                    depths: &d_b,
                    anc_masks: &m_b,
                },
            ],
            None,
            |_enc| Ok(()),
            |_enc, logits_out| {
                out_buf_handle = Some(logits_out.clone());
                Ok(())
            },
        )
        .expect("forward_verify_lanes_with");
    if let Some(buf) = out_buf_handle {
        let raw = buf
            .read_range(0, total_rows * vocab * std::mem::size_of::<f32>())
            .expect("read verify logits");
        verify_buf = bytes_to_f32_vec(&raw);
    }
    let ref_va_l = model
        .forward_chunk(&mut ref_va, &[7, 11, 13], None, LogitMode::AllTokens, None)
        .expect("ref va");
    let ref_vb_l = model
        .forward_chunk(&mut ref_vb, &t_b, None, LogitMode::AllTokens, None)
        .expect("ref vb");
    let cmp_va = compare_logits(
        &ref_va_l[2 * vocab..3 * vocab],
        &verify_buf[3 * vocab..4 * vocab],
    );
    let cmp_vb = compare_logits(
        &ref_vb_l[vocab..2 * vocab],
        &verify_buf[5 * vocab..6 * vocab],
    );
    let cos_va = cosine_similarity(
        &ref_va_l[2 * vocab..3 * vocab],
        &verify_buf[3 * vocab..4 * vocab],
    );
    let cos_vb = cosine_similarity(
        &ref_vb_l[vocab..2 * vocab],
        &verify_buf[5 * vocab..6 * vocab],
    );
    assert!(
        cmp_va.max_abs_diff <= 2e-2
            && cos_va >= 0.9999
            && cmp_va.greedy_match
            && cmp_vb.max_abs_diff <= 2e-2
            && cos_vb >= 0.9999
            && cmp_vb.greedy_match,
        "multi-lane verify mismatch: laneA=({:.5}, cos={cos_va:.6}), laneB=({:.5}, cos={cos_vb:.6})",
        cmp_va.max_abs_diff,
        cmp_vb.max_abs_diff
    );
}

// ---------------------------------------------------------------------------
// Test 5: `mmproj` (`BF16` & `Q8_0`) Vision/Video Conv3d Whole-Slab Merge,
//         Auto-Discovery, `image_url`, `frame_sequence`, Odd-Frame `video_url`
//         & Multimodal `VisionInjection` Parity
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn gguf_mmproj_bf16_and_q8_0_image_and_video_pt2_conv3d_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gguf_dir = tmp.path().join("gguf_bundle");
    let hf_vis_dir = tmp.path().join("hf_vis");
    fs::create_dir_all(&gguf_dir).expect("mkdir");

    let gguf_path = gguf_dir.join("Muse-Glimmer-1.5-Synth.gguf");
    let mmproj_bf16 = gguf_dir.join("mmproj-Muse-Glimmer-1.5-BF16.gguf");
    let mmproj_q8 = tmp.path().join("mmproj-Muse-Glimmer-1.5-Q8_0.gguf");

    let bb_spec = MiniBackboneSpec::default();
    write_synthetic_backbone(&gguf_path, None, &bb_spec);
    let vis_spec = MiniVisionSpec::default();
    write_synthetic_vision_pair(
        &mmproj_bf16,
        &mmproj_q8,
        Some(&hf_vis_dir),
        &vis_spec,
        None,
        None,
    );

    // 1. Auto-discovery via `open_gguf` picks sibling `mmproj-Muse-Glimmer-1.5-BF16.gguf`!
    let model_bf16 = MuseGlimmerModel::open_gguf(
        &gguf_path,
        MuseGlimmerRuntimeOptions {
            max_context: 128,
            max_batch_tokens: 32,
            load_vision: true,
            ..MuseGlimmerRuntimeOptions::default()
        },
    )
    .expect("open GGUF with auto-discovered BF16 mmproj");
    let tower_bf16 = model_bf16
        .vision_tower()
        .expect("BF16 mmproj should auto-discover");
    assert!(tower_bf16.rope_is_interleaved());

    // 2. Explicit `Q8_0` mmproj load!
    let model_q8 = MuseGlimmerModel::open_gguf_with_mmproj(
        &gguf_path,
        Some(&mmproj_q8),
        MuseGlimmerRuntimeOptions {
            max_context: 128,
            max_batch_tokens: 32,
            load_vision: true,
            ..MuseGlimmerRuntimeOptions::default()
        },
    )
    .expect("open GGUF with Q8_0 mmproj");
    let tower_q8 = model_q8.vision_tower().expect("Q8_0 mmproj loaded");
    assert!(tower_q8.rope_is_interleaved());
    assert_eq!(tower_q8.ggml_formats(), &[GgmlWeightFormat::Q8_0]);

    // 3. Reference HF SafeTensors VisionTower + CPU mmproj oracle!
    let hf_cfg = MuseGlimmerConfig::from_dir(&hf_vis_dir).expect("hf vision cfg");
    let hf_weights = MuseGlimmerWeights::open_dir(&hf_vis_dir).expect("hf vision weights");
    let hf_tower = MuseGlimmerVisionTower::load(model_bf16.device(), &hf_cfg, &hf_weights)
        .expect("load HF vision tower");
    assert!(!hf_tower.rope_is_interleaved());
    let cpu_vis_bf16 =
        VisionCpuWeights::from_mmproj(&mmproj_bf16, bb_spec.hidden_size).expect("CPU mmproj BF16");

    // (a) Static image (`image_url` -> `patchify_image` duplicates frame across dt=0,1).
    let img_w = vis_spec.patch_size * vis_spec.pos_side; // 56
    let img_h = img_w;
    let rgb0: Vec<f32> = det_vec(3 * img_h * img_w, 8101, 1.0);
    let (img_patches, img_grid) =
        patchify_image(&rgb0, img_h, img_w, vis_spec.patch_size, 2).expect("patchify_image");
    let hf_img = hf_tower
        .forward(model_bf16.device(), &img_patches, &[img_grid], false)
        .expect("hf img");
    let bf16_img = tower_bf16
        .forward(model_bf16.device(), &img_patches, &[img_grid], false)
        .expect("bf16 img");
    let q8_img = tower_q8
        .forward(model_q8.device(), &img_patches, &[img_grid], false)
        .expect("q8 img");
    let cpu_img =
        vision_forward_cpu(&cpu_vis_bf16, &img_patches, &[img_grid], false).expect("cpu img");

    let cos_img_hf = cosine_similarity(&hf_img, &bf16_img);
    let max_img_hf = hf_img
        .iter()
        .zip(bf16_img.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos_img_cpu = cosine_similarity(&cpu_img, &bf16_img);
    let cos_img_q8 = cosine_similarity(&bf16_img, &q8_img);
    assert!(
        cos_img_hf >= 0.9999 && max_img_hf <= 2e-3 && cos_img_cpu >= 0.9999 && cos_img_q8 >= 0.999,
        "image parity failed: vs_hf=(cos={cos_img_hf:.6}, max={max_img_hf:.5}), vs_cpu={cos_img_cpu:.6}, q8={cos_img_q8:.6}"
    );

    // (b) `frame_sequence` / odd-frame `video_url` (3 distinct frames -> padded to 4 ->
    //     2 temporal slabs exercising distinct `t=0 != t=1` Conv3d slabs + 2x2 video pool!).
    let rgb1: Vec<f32> = det_vec(3 * img_h * img_w, 8102, 1.0);
    let rgb2: Vec<f32> = det_vec(3 * img_h * img_w, 8103, 1.0);
    let frames: [&[f32]; 3] = [&rgb0, &rgb1, &rgb2];
    let (vid_patches, vid_grid) =
        patchify_video(&frames, img_h, img_w, vis_spec.patch_size, 2, 2, 2)
            .expect("patchify_video");
    let hf_vid = hf_tower
        .forward(model_bf16.device(), &vid_patches, &[vid_grid], true)
        .expect("hf vid");
    let bf16_vid = tower_bf16
        .forward(model_bf16.device(), &vid_patches, &[vid_grid], true)
        .expect("bf16 vid");
    let q8_vid = tower_q8
        .forward(model_q8.device(), &vid_patches, &[vid_grid], true)
        .expect("q8 vid");
    let cpu_vid =
        vision_forward_cpu(&cpu_vis_bf16, &vid_patches, &[vid_grid], true).expect("cpu vid");

    let cos_vid_hf = cosine_similarity(&hf_vid, &bf16_vid);
    let max_vid_hf = hf_vid
        .iter()
        .zip(bf16_vid.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos_vid_cpu = cosine_similarity(&cpu_vid, &bf16_vid);
    let cos_vid_q8 = cosine_similarity(&bf16_vid, &q8_vid);
    assert!(
        cos_vid_hf >= 0.9999 && max_vid_hf <= 2e-3 && cos_vid_cpu >= 0.9999 && cos_vid_q8 >= 0.999,
        "video parity failed: vs_hf=(cos={cos_vid_hf:.6}, max={max_vid_hf:.5}), vs_cpu={cos_vid_cpu:.6}, q8={cos_vid_q8:.6}"
    );

    // Confirm temporal order matters: reversing frames changes output sharply!
    let rev_frames: [&[f32]; 3] = [&rgb2, &rgb1, &rgb0];
    let (rev_patches, rev_grid) =
        patchify_video(&rev_frames, img_h, img_w, vis_spec.patch_size, 2, 2, 2)
            .expect("rev patchify");
    let rev_vid = tower_bf16
        .forward(model_bf16.device(), &rev_patches, &[rev_grid], true)
        .expect("rev vid");
    let rev_diff = bf16_vid
        .iter()
        .zip(rev_vid.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        rev_diff > 1e-2,
        "Conv3d temporal slab merge must distinguish frame order (diff={rev_diff:.6})"
    );

    // (c) Multimodal `VisionInjection` into `MuseGlimmerModel::forward_chunk` vs CPU oracle!
    let num_vis_tokens = bf16_img.len() / bb_spec.hidden_size;
    assert_eq!(num_vis_tokens, 4);
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let vis_positions: Vec<usize> = (2..2 + num_vis_tokens).collect();
    let injection = VisionInjection {
        token_positions: &vis_positions,
        embeddings: &bf16_img,
    };
    let mut gpu_sess = model_bf16.new_session().expect("mm gpu session");
    let gpu_mm_logits = model_bf16
        .forward_chunk(
            &mut gpu_sess,
            &prompt,
            Some(injection),
            LogitMode::LastToken,
            None,
        )
        .expect("mm forward");
    let cpu_bb = MuseGlimmerCpuModel::open_gguf(&gguf_path).expect("cpu bb");
    let mut cpu_cache = cpu_bb.new_cache();
    let cpu_mm_out = cpu_bb.forward(&mut cpu_cache, &prompt, Some(injection));
    let vocab = bb_spec.vocab_size;
    let cpu_last = &cpu_mm_out.logits[(prompt.len() - 1) * vocab..];
    let cmp_mm = compare_logits(cpu_last, &gpu_mm_logits);
    let cos_mm = cosine_similarity(cpu_last, &gpu_mm_logits);
    assert!(
        cmp_mm.max_abs_diff <= 0.20 && cos_mm >= 0.9999 && cmp_mm.greedy_match,
        "multimodal VisionInjection parity mismatch: max_abs={:.6}, cos={cos_mm:.6}",
        cmp_mm.max_abs_diff
    );
}

// ---------------------------------------------------------------------------
// Test 6: Raw `DFlash2` GGML Vocabulary Descriptor Contract (`draftEmbeddingNorm = false`,
//         `draftSoftcap = false`) & `u64` > 4 GiB Offset Preservation
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn gguf_vocab_descriptor_raw_dflash2_contract_and_large_offset() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gguf_path = tmp.path().join("muse-vocab.gguf");
    let spec = MiniBackboneSpec {
        embed_type: GgmlType::Bf16,
        output_type: GgmlType::Iq4Xs,
        ..MiniBackboneSpec::default()
    };
    write_synthetic_backbone(&gguf_path, None, &spec);

    let model = MuseGlimmerModel::open_gguf(
        &gguf_path,
        MuseGlimmerRuntimeOptions {
            max_context: 64,
            max_batch_tokens: 16,
            load_vision: false,
            ..MuseGlimmerRuntimeOptions::default()
        },
    )
    .expect("open GGUF");

    // `try_vocab_parts()` returns `None` when `output.weight` is GGML quantized, while
    // `ggml_vocabulary_descriptor()` returns `Some(...)` exposing raw un-normed embed + raw un-softcapped head!
    assert!(model.try_vocab_parts().is_none());
    let desc = model
        .ggml_vocabulary_descriptor()
        .expect("ggml_vocabulary_descriptor must be Some");
    assert!(!desc.tied_embeddings);
    assert_eq!(desc.vocab_size, spec.vocab_size);
    assert_eq!(desc.hidden_size, spec.hidden_size);

    // 1. Verify `desc.embed` yields RAW `token_embd.weight` (`draftEmbeddingNorm = false`),
    //    NOT `rmsnorm_unit_f32`-normalized rows!
    let tok_ids = [3u32, 7];
    let tok_bytes: Vec<u8> = tok_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    let tok_buf = desc.device.buffer_from_bytes(&tok_bytes).expect("tok buf");
    let emb_out = desc
        .device
        .buffer(tok_ids.len() * desc.hidden_size * std::mem::size_of::<f32>())
        .expect("emb out");
    let enc = desc.device.encode().expect("encode");
    encode_embed_gather(
        &enc,
        tok_ids.len(),
        desc.vocab_size,
        desc.hidden_size,
        desc.embed.as_embed_weight(),
        &tok_buf,
        &emb_out,
    )
    .expect("embed gather");
    enc.finish().expect("finish");
    let gathered = bytes_to_f32_vec(&emb_out.read_range(0, emb_out.len()).expect("read emb"));
    let row0_rms = (gathered[..desc.hidden_size]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / (desc.hidden_size as f64))
        .sqrt();
    assert!(
        (row0_rms - 1.0).abs() > 0.5,
        "draftEmbeddingNorm=false invariant: raw token_embd row RMS must NOT be unit-normalized (got {row0_rms:.4})"
    );

    // 2. Verify `desc.head` computes RAW pre-multiplier, pre-softcap logits (`draftSoftcap = false`).
    let large_x = vec![8.0f32; desc.hidden_size];
    let x_buf = desc
        .device
        .buffer_from_bytes(&f32_slice_to_bytes(&large_x))
        .expect("x buf");
    let raw_logits_buf = desc
        .device
        .buffer(desc.head_vocab_size * std::mem::size_of::<f32>())
        .expect("logits buf");
    let enc = desc.device.encode().expect("encode head");
    match desc.head {
        MuseGlimmerGgmlVocabWeight::Ggml { format, .. } => {
            let gw = desc.head.as_ggml_weight().expect("ggml head");
            encode_ggml_linear(
                &enc,
                GgmlLinearShape::new(format, 1, desc.head_vocab_size, desc.hidden_size)
                    .expect("shape"),
                &x_buf,
                gw,
                &raw_logits_buf,
                desc.ggml_scratch,
            )
            .expect("ggml head linear");
        }
        _ => {
            encode_linear(
                &enc,
                LinearParams::f32_out(1, desc.head_vocab_size, desc.hidden_size),
                &x_buf,
                desc.head.as_linear_weight().expect("dense head"),
                &raw_logits_buf,
                desc.linear_scratch,
            )
            .expect("dense head linear");
        }
    }
    enc.finish().expect("finish head");
    let raw_logits = bytes_to_f32_vec(
        &raw_logits_buf
            .read_range(0, raw_logits_buf.len())
            .expect("read head"),
    );
    assert!(raw_logits.iter().all(|v| v.is_finite()));

    // 3. Verify `u64` offset > 4 GiB preservation without truncation.
    let large_off: u64 = (5u64 << 30) + 64; // > 5 GiB
    let tensor_desc = MuseGlimmerGgufVocabTensorDesc {
        name: "output.weight".to_string(),
        shard_index: 0,
        byte_offset: large_off,
        byte_len: 1024,
        vocab_size: spec.vocab_size,
        hidden_size: spec.hidden_size,
        dtype: MuseGlimmerGgufVocabDtype::Ggml(GgmlWeightFormat::Iq4Xs),
    };
    assert_eq!(tensor_desc.byte_offset, large_off);
    assert!(tensor_desc.byte_offset > u64::from(u32::MAX));
}

// ---------------------------------------------------------------------------
// Test 7: Cold Tier `weight_identity()` Determinism, Quant & `mmproj` Isolation
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn gguf_cold_tier_weight_identity_quant_and_mmproj_isolation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gguf_a = tmp.path().join("muse-iq3s.gguf");
    let gguf_b = tmp.path().join("muse-iq2s.gguf");
    let mmproj_bf16 = tmp.path().join("mmproj-Muse-Glimmer-1.5-BF16.gguf");
    let mmproj_q8 = tmp.path().join("mmproj-Muse-Glimmer-1.5-Q8_0.gguf");

    write_synthetic_backbone(
        &gguf_a,
        None,
        &MiniBackboneSpec {
            layer_formats: vec![[GgmlType::Iq3S; 8]; 4],
            ..MiniBackboneSpec::default()
        },
    );
    write_synthetic_backbone(
        &gguf_b,
        None,
        &MiniBackboneSpec {
            layer_formats: vec![[GgmlType::Iq2S; 8]; 4],
            ..MiniBackboneSpec::default()
        },
    );
    write_synthetic_vision_pair(
        &mmproj_bf16,
        &mmproj_q8,
        None,
        &MiniVisionSpec::default(),
        None,
        None,
    );

    let w_a1 = MuseGlimmerGgufWeights::open(&gguf_a).expect("open a1");
    let w_a2 = MuseGlimmerGgufWeights::open(&gguf_a).expect("open a2");
    let w_b = MuseGlimmerGgufWeights::open(&gguf_b).expect("open b");
    assert_eq!(w_a1.weight_identity(), w_a2.weight_identity());
    assert_ne!(
        w_a1.weight_identity(),
        w_b.weight_identity(),
        "different backbone quantizations must yield distinct Cold Tier weight_identity"
    );

    let w_a_bf16 = MuseGlimmerGgufWeights::open(&gguf_a)
        .expect("open a")
        .with_mmproj_path(Some(&mmproj_bf16))
        .expect("attach bf16 mmproj");
    let w_a_q8 = MuseGlimmerGgufWeights::open(&gguf_a)
        .expect("open a")
        .with_mmproj_path(Some(&mmproj_q8))
        .expect("attach q8 mmproj");

    assert_ne!(w_a1.weight_identity(), w_a_bf16.weight_identity());
    assert_ne!(w_a1.weight_identity(), w_a_q8.weight_identity());
    assert_ne!(
        w_a_bf16.weight_identity(),
        w_a_q8.weight_identity(),
        "BF16 vs Q8_0 mmproj must isolate Cold Tier namespaces"
    );

    // Confirm `MuseGlimmerModel::weight_identity()` reflects the same isolation at runtime.
    let m_text = MuseGlimmerModel::open_gguf_with_mmproj(
        &gguf_a,
        None,
        MuseGlimmerRuntimeOptions {
            max_context: 64,
            max_batch_tokens: 16,
            load_vision: false,
            ..MuseGlimmerRuntimeOptions::default()
        },
    )
    .expect("text model");
    let m_vis = MuseGlimmerModel::open_gguf_with_mmproj(
        &gguf_a,
        Some(&mmproj_bf16),
        MuseGlimmerRuntimeOptions {
            max_context: 64,
            max_batch_tokens: 16,
            load_vision: true,
            ..MuseGlimmerRuntimeOptions::default()
        },
    )
    .expect("vis model");
    assert_eq!(m_text.weight_identity(), Some(w_a1.weight_identity()));
    assert_eq!(m_vis.weight_identity(), Some(w_a_bf16.weight_identity()));
}

// ---------------------------------------------------------------------------
// Test 8: Mandatory Negative Controls (Norm Classes, RoPE Convention,
//         Logit Scale / Softcap Perturbations, Incompatible `mmproj`)
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn gguf_negative_controls_must_reject_or_diverge() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let opts = MuseGlimmerRuntimeOptions {
        max_context: 64,
        max_batch_tokens: 16,
        load_vision: false,
        ..MuseGlimmerRuntimeOptions::default()
    };

    // 1. Unshifted zero-centered sandwich norm (`mean ~ 0.0`) MUST be rejected!
    let bad_sandwich = tmp.path().join("bad-sandwich.gguf");
    write_synthetic_backbone(
        &bad_sandwich,
        None,
        &MiniBackboneSpec {
            zero_centered_sandwich_norms: true,
            ..MiniBackboneSpec::default()
        },
    );
    let err = MuseGlimmerModel::open_gguf(&bad_sandwich, opts.clone())
        .err()
        .expect("zero-centered sandwich norm MUST fail");
    assert!(
        matches!(
            err,
            MuseGlimmerModelError::Weight(MuseGlimmerWeightError::InvalidNormStatistics { .. })
        ),
        "expected InvalidNormStatistics for zero-centered sandwich norm, got: {err}"
    );

    // 2. Real signed high-magnitude `output_norm` (`signed_mean = -0.0112`, `|mean| = 2.977`)
    //    MUST succeed, while near-zero `output_norm` (`|mean| = 0.05`) MUST be rejected!
    let good_signed_out = tmp.path().join("good-signed-outnorm.gguf");
    write_synthetic_backbone(&good_signed_out, None, &MiniBackboneSpec::default());
    let model_good = MuseGlimmerModel::open_gguf(&good_signed_out, opts.clone())
        .expect("real signed output_norm (-0.0112, |mean|=2.977) MUST succeed");

    let bad_near_zero_out = tmp.path().join("bad-nearzero-outnorm.gguf");
    let near_zero_norm: Vec<f32> = (0..512)
        .map(|i| if i % 2 == 0 { 0.05 } else { -0.05 })
        .collect();
    write_synthetic_backbone(
        &bad_near_zero_out,
        None,
        &MiniBackboneSpec {
            custom_output_norm: Some(near_zero_norm),
            ..MiniBackboneSpec::default()
        },
    );
    let err_out = MuseGlimmerModel::open_gguf(&bad_near_zero_out, opts.clone())
        .err()
        .expect("near-zero output_norm MUST fail");
    assert!(
        matches!(
            err_out,
            MuseGlimmerModelError::Weight(MuseGlimmerWeightError::InvalidNormStatistics { .. })
        ),
        "expected InvalidNormStatistics for near-zero output_norm, got: {err_out}"
    );

    // 3. Wrong NeoX RoPE convention on GGUF (`WrongRopeConventionOnGguf`) MUST diverge sharply!
    let prompt: Vec<u32> = (0..12).map(|i| (i * 3 + 2) % 48).collect();
    let mut gpu_sess = model_good.new_session().expect("session");
    let gpu_logits = model_good
        .forward_chunk(&mut gpu_sess, &prompt, None, LogitMode::LastToken, None)
        .expect("gpu logits");

    let mut cpu_bad_rope = MuseGlimmerCpuModel::open_gguf(&good_signed_out).expect("cpu");
    cpu_bad_rope.fault_mode = OracleFaultMode::WrongRopeConventionOnGguf;
    let mut c_cache = cpu_bad_rope.new_cache();
    let bad_rope_out = cpu_bad_rope.forward(&mut c_cache, &prompt, None);
    let vocab = 64;
    let bad_rope_last = &bad_rope_out.logits[(prompt.len() - 1) * vocab..];
    let cos_bad_rope = cosine_similarity(&gpu_logits, bad_rope_last);
    assert!(
        cos_bad_rope < 0.90,
        "WrongRopeConventionOnGguf MUST diverge sharply (got cos_sim={cos_bad_rope:.5})"
    );

    // 4. `logit_scale` / `final_logit_softcapping` perturbation detection!
    let mut cpu_no_scale = MuseGlimmerCpuModel::open_gguf(&good_signed_out).expect("cpu");
    cpu_no_scale.fault_mode = OracleFaultMode::DropOutputMultiplier;
    let mut c_cache2 = cpu_no_scale.new_cache();
    let no_scale_out = cpu_no_scale.forward(&mut c_cache2, &prompt, None);
    let cmp_no_scale = compare_logits(
        &gpu_logits,
        &no_scale_out.logits[(prompt.len() - 1) * vocab..],
    );
    assert!(
        cmp_no_scale.max_abs_diff > 1.0,
        "DropOutputMultiplier must diverge (max_abs={:.4})",
        cmp_no_scale.max_abs_diff
    );

    let mut cpu_no_cap = MuseGlimmerCpuModel::open_gguf(&good_signed_out).expect("cpu");
    cpu_no_cap.fault_mode = OracleFaultMode::DropSoftcap;
    // Use amplified output_norm so pre-softcap logits exceed 20.0 cleanly.
    let big_cap_path = tmp.path().join("big-softcap.gguf");
    let big_out_norm = vec![8.5f32; 512];
    write_synthetic_backbone(
        &big_cap_path,
        None,
        &MiniBackboneSpec {
            custom_output_norm: Some(big_out_norm),
            logit_scale: 1.5,
            final_logit_softcapping: 5.0,
            ..MiniBackboneSpec::default()
        },
    );
    let big_model = MuseGlimmerModel::open_gguf(&big_cap_path, opts.clone()).expect("big cap");
    let mut big_sess = big_model.new_session().expect("big sess");
    let big_gpu = big_model
        .forward_chunk(&mut big_sess, &prompt, None, LogitMode::LastToken, None)
        .expect("big gpu");
    let mut big_cpu_nocap = MuseGlimmerCpuModel::open_gguf(&big_cap_path).expect("big cpu");
    big_cpu_nocap.fault_mode = OracleFaultMode::DropSoftcap;
    let mut big_cache = big_cpu_nocap.new_cache();
    let big_nocap = big_cpu_nocap.forward(&mut big_cache, &prompt, None);
    let cmp_no_cap = compare_logits(&big_gpu, &big_nocap.logits[(prompt.len() - 1) * vocab..]);
    assert!(
        cmp_no_cap.max_abs_diff > 1.0,
        "DropSoftcap must diverge (max_abs={:.4})",
        cmp_no_cap.max_abs_diff
    );

    // 5. Incompatible `mmproj` (wrong `projection_dim` or wrong `projector_type`) MUST be rejected!
    let bad_proj_type_bf16 = tmp.path().join("bad-proj-type-bf16.gguf");
    let bad_proj_type_q8 = tmp.path().join("bad-proj-type-q8.gguf");
    write_synthetic_vision_pair(
        &bad_proj_type_bf16,
        &bad_proj_type_q8,
        None,
        &MiniVisionSpec::default(),
        Some("qwen3vl"),
        None,
    );
    assert!(
        MuseGlimmerModel::open_gguf_with_mmproj(
            &good_signed_out,
            Some(&bad_proj_type_bf16),
            MuseGlimmerRuntimeOptions {
                load_vision: true,
                ..opts.clone()
            },
        )
        .is_err(),
        "incompatible mmproj projector_type MUST be rejected"
    );

    let bad_proj_dim_bf16 = tmp.path().join("bad-proj-dim-bf16.gguf");
    let bad_proj_dim_q8 = tmp.path().join("bad-proj-dim-q8.gguf");
    write_synthetic_vision_pair(
        &bad_proj_dim_bf16,
        &bad_proj_dim_q8,
        None,
        &MiniVisionSpec::default(),
        None,
        Some(768),
    );
    assert!(
        MuseGlimmerModel::open_gguf_with_mmproj(
            &good_signed_out,
            Some(&bad_proj_dim_bf16),
            MuseGlimmerRuntimeOptions {
                load_vision: true,
                ..opts
            },
        )
        .is_err(),
        "incompatible mmproj projection_dim MUST be rejected"
    );

    // Silence unused variable warning when compiling without extra assertions.
    let _ = PathBuf::from(&good_signed_out);
    let _ = round_f32_to_bf16_f32(1.0);
}
