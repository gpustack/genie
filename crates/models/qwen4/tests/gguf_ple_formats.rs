#![forbid(unsafe_code)]

//! Multi-format GGUF PLE streaming (`BF16`, `Q8_0`, `IQ4_NL`), byte-budgeted
//! Clock-LRU eviction, negative controls, Cold Tier namespace identity, and
//! GGML vocabulary descriptor tests for [`qwen4`].

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blocks::engram::KVALUES_IQ4_NL;
use blocks::gguf::{GgmlType, GgufFile, GGUF_MAGIC, GGUF_VERSION_3, PLE_TENSOR_NAME};
use metal::nn::ggml_linear::GgmlWeightFormat;
use qwen4::ple::{
    bf16_row_bytes, dequant_bf16_row_f64, dequant_iq4_nl_row_f64, dequant_q8_0_row_f64,
    iq4_nl_row_bytes, q8_0_row_bytes, GgufPleFormat, GgufPleTensor, PleError, PleHashSpec,
    PleHeadLookup, PleTableBackend, PleTableSource, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES,
};
use qwen4::weights::{
    bf16_to_f32, f16_to_f32, f32_to_bf16_rne, Qwen4GgufVocabDtype, Qwen4GgufWeights,
    Qwen4WeightError,
};

#[cfg(feature = "device-tests")]
use metal::kv_pool::KvFormat;
#[cfg(feature = "device-tests")]
use qwen4::model::{Qwen4GgmlVocabWeight, Qwen4Model, Qwen4RuntimeOptions};
#[cfg(feature = "device-tests")]
use qwen4::ExpertResidencyPolicy;

// ---------------------------------------------------------------------------
// Deterministic Temp Dir, PRNG & Minimal GGUF v3 Writer
// ---------------------------------------------------------------------------

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie_qwen4_ple_formats_{tag}_{}_{id}",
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

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if abs >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        return sign;
    }
    let exp16 = (((abs >> 23) as i32) - 112) as u32;
    let mant23 = abs & 0x007F_FFFF;
    let rem = mant23 & 0x1FFF;
    let mut out = (exp16 << 10) | (mant23 >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out += 1;
    }
    sign | (out as u16)
}

enum KvVal {
    U16(u16),
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrU32(Vec<u32>),
    ArrU64(Vec<u64>),
    ArrI64(Vec<i64>),
    ArrBool(Vec<bool>),
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_kv(buf: &mut Vec<u8>, key: &str, val: &KvVal) {
    write_gguf_str(buf, key);
    match val {
        KvVal::U16(v) => {
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        KvVal::U32(v) => {
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        KvVal::F32(v) => {
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        KvVal::Bool(v) => {
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(u8::from(*v));
        }
        KvVal::Str(s) => {
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(buf, s);
        }
        KvVal::ArrU32(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        KvVal::ArrU64(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        KvVal::ArrI64(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&11u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        KvVal::ArrBool(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.push(u8::from(x));
            }
        }
    }
}

struct TensorEntry {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

fn write_gguf_file(path: &Path, kvs: &[(&str, KvVal)], tensors: &[TensorEntry]) {
    let alignment: usize = 32;
    let mut header = Vec::new();
    header.extend_from_slice(&GGUF_MAGIC);
    header.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        write_kv(&mut header, k, v);
    }

    let mut rel_offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        let aligned = rel_offset.div_ceil(alignment) * alignment;
        offsets.push(aligned);
        rel_offset = aligned + t.data.len();
    }

    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        write_gguf_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
        header.extend_from_slice(&(off as u64).to_le_bytes());
    }

    let data_start = header.len().div_ceil(alignment) * alignment;
    header.resize(data_start, 0);

    let mut file = File::create(path).expect("create synthetic GGUF");
    file.write_all(&header).expect("write GGUF header");
    let mut cursor = 0usize;
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        if off > cursor {
            file.write_all(&vec![0u8; off - cursor]).unwrap();
        }
        file.write_all(&t.data).unwrap();
        cursor = off + t.data.len();
    }
}

// ---------------------------------------------------------------------------
// Synthetic PLE Table Generators & Independent FP64 Reference Dequantizers
// ---------------------------------------------------------------------------

fn gen_bf16_ple_rows(num_rows: usize, head_dim: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(num_rows * head_dim * 2);
    for r in 0..num_rows {
        for d in 0..head_dim {
            let bits = match (r, d) {
                (0, 0) => 0x0000u16, // +0.0
                (0, 1) => 0x8000u16, // -0.0
                (0, 2) => 0x0001u16, // smallest positive BF16 subnormal
                (0, 3) => 0x8001u16, // smallest negative BF16 subnormal
                (0, 4) => 0x7F7Fu16, // max finite positive BF16
                (0, 5) => 0xFF7Fu16, // max finite negative BF16
                _ => f32_to_bf16_rne(rng.next_f32(3.5)),
            };
            out.extend_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

fn gen_q8_0_ple_rows(num_rows: usize, head_dim: usize, seed: u64) -> Vec<u8> {
    assert_eq!(head_dim % Q8_0_BLOCK_VALUES, 0);
    let mut rng = Rng::new(seed);
    let blocks_per_row = head_dim / Q8_0_BLOCK_VALUES;
    let mut out = Vec::with_capacity(num_rows * blocks_per_row * Q8_0_BLOCK_BYTES);

    // Explicit edge-case IEEE 754 binary16 scales exercised in early blocks:
    // negative normal, positive subnormal (2^-24), negative subnormal (-5 * 2^-24),
    // +0.0, -0.0, max finite (+65504.0), min finite (-65504.0), normal positive.
    let edge_scales: [u16; 8] = [
        f32_to_f16_bits(-0.125),
        0x0001, // +2^-24 subnormal
        0x8005, // -5 * 2^-24 subnormal
        0x0000, // +0.0
        0x8000, // -0.0
        0x7BFF, // +65504.0 extreme finite
        0xFBFF, // -65504.0 extreme finite
        f32_to_f16_bits(0.03125),
    ];

    let mut blk_idx = 0usize;
    for r in 0..num_rows {
        for b in 0..blocks_per_row {
            let d_bits = if blk_idx < edge_scales.len() {
                edge_scales[blk_idx]
            } else {
                let sign = if (r + b) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let mag = 0.00390625f32 * (((r * 13 + b * 7) % 31) as f32 + 1.0);
                f32_to_f16_bits(sign * mag)
            };
            out.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..Q8_0_BLOCK_VALUES {
                let q: i8 = if blk_idx < edge_scales.len() {
                    match j {
                        0 => -128,
                        1 => -127,
                        2 => -1,
                        3 => 0,
                        4 => 1,
                        5 => 127,
                        _ => ((rng.next_u32() & 0xFF) as u8) as i8,
                    }
                } else {
                    ((rng.next_u32() & 0xFF) as u8) as i8
                };
                out.push(q as u8);
            }
            blk_idx += 1;
        }
    }
    out
}

fn gen_iq4_nl_ple_rows(num_rows: usize, head_dim: usize, seed: u64) -> Vec<u8> {
    let row_bytes = iq4_nl_row_bytes(head_dim).expect("head_dim multiple of 32");
    let blocks_per_row = head_dim / 32;
    let mut rng = Rng::new(seed);
    let mut out = vec![0u8; num_rows * row_bytes];
    for r in 0..num_rows {
        for b in 0..blocks_per_row {
            let off = r * row_bytes + b * 18;
            let sign = if (r + b) % 2 == 0 { 1.0f32 } else { -1.0f32 };
            let scale = sign * ((((r * 5 + b * 11) % 23) as f32 + 1.0) * 0.015_625);
            out[off..off + 2].copy_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
            for j in 0..16 {
                out[off + 2 + j] = (rng.next_u32() & 0xFF) as u8;
            }
        }
    }
    out
}

fn ref_dequant_row_f64(format: GgufPleFormat, raw: &[u8], head_dim: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; head_dim];
    match format {
        GgufPleFormat::Bf16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            for (i, &chunk) in chunks.iter().enumerate() {
                out[i] = f64::from(bf16_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        GgufPleFormat::Q8_0 => {
            let (blocks, _) = raw.as_chunks::<34>();
            for (b, blk) in blocks.iter().enumerate() {
                let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                for j in 0..32 {
                    out[b * 32 + j] = d * f64::from(blk[2 + j] as i8);
                }
            }
        }
        GgufPleFormat::Iq4Nl => {
            let (blocks, _) = raw.as_chunks::<18>();
            for (b, blk) in blocks.iter().enumerate() {
                let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                for j in 0..16 {
                    let q = blk[2 + j];
                    out[b * 32 + j] = d * f64::from(KVALUES_IQ4_NL[(q & 0x0F) as usize]);
                    out[b * 32 + j + 16] = d * f64::from(KVALUES_IQ4_NL[(q >> 4) as usize]);
                }
            }
        }
    }
    out
}

fn write_ple_shard_gguf(
    path: &Path,
    ggml_type: GgmlType,
    head_dim: usize,
    total_rows: usize,
    data: Vec<u8>,
    split_meta: Option<(u16, u16, u32)>,
) {
    let mut kvs = vec![("general.architecture", KvVal::Str("qwen4exp".to_owned()))];
    if let Some((no, count, total_tensors)) = split_meta {
        kvs.push(("split.no", KvVal::U16(no)));
        kvs.push(("split.count", KvVal::U16(count)));
        kvs.push(("split.tensors.count", KvVal::U32(total_tensors)));
    }
    let tensors = vec![TensorEntry {
        name: PLE_TENSOR_NAME.to_owned(),
        dims: vec![head_dim as u64, total_rows as u64],
        ggml_type,
        data,
    }];
    write_gguf_file(path, &kvs, &tensors);
}

// ---------------------------------------------------------------------------
// Synthetic 2-Shard `qwen4exp` Checkpoint Builder (Configurable PLE & Vocab)
// ---------------------------------------------------------------------------

const TEST_HIDDEN: usize = 256;
const TEST_VOCAB: usize = 128;
const TEST_LAYERS: usize = 3;
const TEST_HC_COUNT: usize = 4;
const TEST_HC_LOWRANK: usize = 64;
const TEST_MOE_INTER: usize = 256;
const TEST_SHARED_INTER: usize = 256;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_TOP_K: usize = 2;
const TEST_PLE_HEAD_DIM: usize = 128;
const TEST_PLE_HEADS_PER_NGRAM: usize = 2; // ngram_size=3 -> 4 heads -> ple_embed_dim=512

fn gen_f32_bytes(rng: &mut Rng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        out.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
    }
    out
}

fn gen_bf16_bytes(rng: &mut Rng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        out.extend_from_slice(&f32_to_bf16_rne(rng.next_f32(scale) + bias).to_le_bytes());
    }
    out
}

fn gen_q8_0_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nblk = rows * (cols / 32);
    let mut out = Vec::with_capacity(nblk * 34);
    let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        for _ in 0..32 {
            let q = ((rng.next_u32() & 0x7F) as i8).wrapping_sub(64);
            out.push(q as u8);
        }
    }
    out
}

fn gen_q6_k_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 210);
    let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        for _ in 0..192 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
        for _ in 0..16 {
            let sc = ((rng.next_u32() & 0x0F) as i8).wrapping_sub(8);
            out.push(sc as u8);
        }
        out.extend_from_slice(&d_bits);
    }
    out
}

fn gen_iq4_nl_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nblk = rows * (cols / 32);
    let mut out = Vec::with_capacity(nblk * 18);
    let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        for _ in 0..16 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
    }
    out
}

fn gen_2d_matrix(rng: &mut Rng, ty: GgmlType, out_f: usize, in_f: usize, scale: f32) -> Vec<u8> {
    match ty {
        GgmlType::F32 => gen_f32_bytes(rng, out_f * in_f, scale, 0.0),
        GgmlType::Bf16 => gen_bf16_bytes(rng, out_f * in_f, scale, 0.0),
        GgmlType::Q8_0 => gen_q8_0_matrix(rng, out_f, in_f, scale),
        GgmlType::Q6_K => gen_q6_k_matrix(rng, out_f, in_f, scale),
        GgmlType::Iq4Nl => gen_iq4_nl_matrix(rng, out_f, in_f, scale),
        other => panic!("unsupported synthetic matrix type {other:?}"),
    }
}

struct SyntheticCheckpointSpec {
    ple_format: GgufPleFormat,
    embed_type: GgmlType,
    output_type: Option<GgmlType>,
    ple_is_auxiliary: bool,
    custom_ple_raw: Option<Vec<u8>>,
}

struct SyntheticCheckpoint {
    _dir: TempDir,
    shard1_path: PathBuf,
    ple_path: PathBuf,
    ple_raw: Vec<u8>,
    ple_total_rows: usize,
}

fn build_synthetic_qwen4exp_checkpoint(
    tag: &str,
    spec: SyntheticCheckpointSpec,
) -> SyntheticCheckpoint {
    let dir = TempDir::new(tag);
    let mut rng = Rng::new(0x0003_7073_2026);

    let h = TEST_HIDDEN;
    let hc = TEST_HC_COUNT;
    let hc_dim = hc * h;
    let hc_lr = TEST_HC_LOWRANK;
    let vocab = TEST_VOCAB;
    let moe_inter = TEST_MOE_INTER;
    let shared_inter = TEST_SHARED_INTER;
    let num_experts = TEST_NUM_EXPERTS;

    // Layer 0: GDN, Layer 1: QSA + PLE (head_dim = 128, 4 heads -> ple_embed_dim = 512).
    let gdn_k_heads = 2usize;
    let gdn_v_heads = 4usize;
    let gdn_head_dim = 64usize;
    let gdn_val_dim = gdn_v_heads * gdn_head_dim; // 256
    let gdn_conv_dim = 2 * gdn_k_heads * gdn_head_dim + gdn_val_dim; // 512
    let gdn_conv_k = 4usize;

    let qsa_nq = 4usize;
    let qsa_nkv = 2usize;
    let qsa_hd = 64usize;
    let idx_nh = 2usize;
    let idx_hd = 32usize;

    let ple_head_vocab_sizes: Vec<u64> = vec![17, 19, 23, 29];
    let mut ple_head_offsets = Vec::with_capacity(ple_head_vocab_sizes.len());
    let mut acc = 0u64;
    for &sz in &ple_head_vocab_sizes {
        ple_head_offsets.push(acc);
        acc += sz;
    }
    let ple_total_rows = acc as usize; // 88
    let ple_embed_dim = ple_head_vocab_sizes.len() * TEST_PLE_HEAD_DIM; // 512
    let ple_conv_k = 4usize;

    let mut tensors: Vec<TensorEntry> = Vec::new();
    let push_2d = |tensors: &mut Vec<TensorEntry>,
                   rng: &mut Rng,
                   name: String,
                   ty: GgmlType,
                   out_f: usize,
                   in_f: usize,
                   scale: f32| {
        let data = gen_2d_matrix(rng, ty, out_f, in_f, scale);
        tensors.push(TensorEntry {
            name,
            dims: vec![in_f as u64, out_f as u64],
            ggml_type: ty,
            data,
        });
    };

    push_2d(
        &mut tensors,
        &mut rng,
        "token_embd.weight".to_owned(),
        spec.embed_type,
        vocab,
        h,
        0.12,
    );
    if let Some(out_ty) = spec.output_type {
        push_2d(
            &mut tensors,
            &mut rng,
            "output.weight".to_owned(),
            out_ty,
            vocab,
            h,
            0.10,
        );
    }

    // Final MixOnly HC mixer
    tensors.push(TensorEntry {
        name: "output_hc_norm.weight".to_owned(),
        dims: vec![h as u64, hc as u64],
        ggml_type: GgmlType::F32,
        data: gen_f32_bytes(&mut rng, hc_dim, 0.05, 1.0),
    });
    push_2d(
        &mut tensors,
        &mut rng,
        "output_hc_down.weight".to_owned(),
        GgmlType::F32,
        hc_lr,
        hc_dim,
        0.04,
    );
    push_2d(
        &mut tensors,
        &mut rng,
        "output_hc_up.weight".to_owned(),
        GgmlType::F32,
        hc_dim,
        hc_lr,
        0.04,
    );

    for layer_idx in 0..TEST_LAYERS {
        for slot in ["hc_attn", "hc_ffn"] {
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.{slot}_norm.weight"),
                dims: vec![h as u64, hc as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, hc_dim, 0.05, 1.0),
            });
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.{slot}_up.weight"),
                GgmlType::F32,
                hc_dim,
                hc_lr,
                0.04,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.{slot}_down_inject.weight"),
                GgmlType::F32,
                hc_lr + hc,
                hc_dim,
                0.04,
            );
        }

        if layer_idx == 1 {
            // PLE residual block weights at layer 1
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.1.ple_key.weight".to_owned(),
                GgmlType::Q8_0,
                hc_dim,
                ple_embed_dim,
                0.05,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.1.ple_value.weight".to_owned(),
                GgmlType::Q8_0,
                h,
                ple_embed_dim,
                0.05,
            );
            for norm_name in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                tensors.push(TensorEntry {
                    name: format!("blk.1.{norm_name}.weight"),
                    dims: vec![h as u64, hc as u64],
                    ggml_type: GgmlType::F32,
                    data: gen_f32_bytes(&mut rng, hc_dim, 0.05, 1.0),
                });
            }
            tensors.push(TensorEntry {
                name: "blk.1.ple_conv1d.weight".to_owned(),
                dims: vec![ple_conv_k as u64, hc_dim as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, hc_dim * ple_conv_k, 0.08, 0.0),
            });
        }

        // Layer 0 & 1 = GDN (Layer 1 has PLE), Layer 2 = QSA
        tensors.push(TensorEntry {
            name: format!("blk.{layer_idx}.attn_norm.weight"),
            dims: vec![h as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32_bytes(&mut rng, h, 0.05, 1.0),
        });
        if layer_idx < 2 {
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.attn_qkv_gate.weight"),
                GgmlType::Q8_0,
                gdn_conv_dim + gdn_val_dim,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.ssm_beta_alpha.weight"),
                GgmlType::F32,
                2 * gdn_v_heads,
                h,
                0.05,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.ssm_out.weight"),
                GgmlType::Q8_0,
                h,
                gdn_val_dim,
                0.06,
            );
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ssm_conv1d.weight"),
                dims: vec![gdn_conv_k as u64, gdn_conv_dim as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, gdn_conv_dim * gdn_conv_k, 0.1, 0.0),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ssm_dt.bias"),
                dims: vec![gdn_v_heads as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, gdn_v_heads, 0.2, 0.0),
            });
            let mut ssm_a_bytes = Vec::with_capacity(gdn_v_heads * 4);
            for hi in 0..gdn_v_heads {
                let val = -(0.25f32 + 0.35f32 * (hi as f32));
                ssm_a_bytes.extend_from_slice(&val.to_le_bytes());
            }
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ssm_a"),
                dims: vec![gdn_v_heads as u64],
                ggml_type: GgmlType::F32,
                data: ssm_a_bytes,
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ssm_norm.weight"),
                dims: vec![gdn_head_dim as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, gdn_head_dim, 0.05, 1.0),
            });
        } else {
            let q_dim = qsa_nq * qsa_hd;
            let kv_dim = qsa_nkv * qsa_hd;
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.attn_q.weight"),
                GgmlType::Q8_0,
                2 * q_dim,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.attn_k.weight"),
                GgmlType::Q8_0,
                kv_dim,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.attn_v.weight"),
                GgmlType::Q8_0,
                kv_dim,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.attn_output.weight"),
                GgmlType::Q8_0,
                h,
                q_dim,
                0.06,
            );
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.attn_q_norm.weight"),
                dims: vec![qsa_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, qsa_hd, 0.05, 1.0),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.attn_k_norm.weight"),
                dims: vec![qsa_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, qsa_hd, 0.05, 1.0),
            });
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.indexer.q_proj.weight"),
                GgmlType::F32,
                idx_nh * idx_hd,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.indexer.k_proj.weight"),
                GgmlType::F32,
                idx_hd,
                h,
                0.06,
            );
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.indexer.q_norm.weight"),
                dims: vec![idx_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, idx_hd, 0.05, 1.0),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.indexer.k_norm.weight"),
                dims: vec![idx_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32_bytes(&mut rng, idx_hd, 0.05, 1.0),
            });
        }

        // MoE + shared expert
        tensors.push(TensorEntry {
            name: format!("blk.{layer_idx}.ffn_norm.weight"),
            dims: vec![h as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32_bytes(&mut rng, h, 0.05, 1.0),
        });
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_gate_inp.weight"),
            GgmlType::F32,
            num_experts,
            h,
            0.15,
        );
        tensors.push(TensorEntry {
            name: format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
            dims: vec![h as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32_bytes(&mut rng, h, 0.08, 0.0),
        });
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_gate_shexp.weight"),
            GgmlType::Q8_0,
            shared_inter,
            h,
            0.05,
        );
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_up_shexp.weight"),
            GgmlType::Q8_0,
            shared_inter,
            h,
            0.05,
        );
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_down_shexp.weight"),
            GgmlType::Q8_0,
            h,
            shared_inter,
            0.05,
        );
        tensors.push(TensorEntry {
            name: format!("blk.{layer_idx}.ffn_gate_up_exps.weight"),
            dims: vec![h as u64, (2 * moe_inter) as u64, num_experts as u64],
            ggml_type: GgmlType::Iq4Nl,
            data: gen_iq4_nl_matrix(&mut rng, num_experts * 2 * moe_inter, h, 0.04),
        });
        tensors.push(TensorEntry {
            name: format!("blk.{layer_idx}.ffn_down_exps.weight"),
            dims: vec![moe_inter as u64, h as u64, num_experts as u64],
            ggml_type: GgmlType::Iq4Nl,
            data: gen_iq4_nl_matrix(&mut rng, num_experts * h, moe_inter, 0.04),
        });
    }

    let total_split_tensors = (tensors.len() + 1) as u32;
    let mut shard1_kvs: Vec<(&str, KvVal)> = vec![
        ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
        ("qwen4exp.embedding_length", KvVal::U32(h as u32)),
        ("qwen4exp.block_count", KvVal::U32(TEST_LAYERS as u32)),
        ("qwen4exp.context_length", KvVal::U32(256)),
        ("qwen4exp.vocab_size", KvVal::U32(vocab as u32)),
        ("qwen4exp.attention.head_count", KvVal::U32(qsa_nq as u32)),
        (
            "qwen4exp.attention.head_count_kv",
            KvVal::U32(qsa_nkv as u32),
        ),
        ("qwen4exp.attention.key_length", KvVal::U32(qsa_hd as u32)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            KvVal::F32(1e-6),
        ),
        ("qwen4exp.full_attention_interval", KvVal::U32(3)),
        (
            "qwen4exp.attention.recurrent_layers",
            KvVal::ArrBool(vec![true, true, false]),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            KvVal::ArrU32(vec![0, 0, 4]),
        ),
        ("qwen4exp.ssm.conv_kernel", KvVal::U32(gdn_conv_k as u32)),
        ("qwen4exp.ssm.inner_size", KvVal::U32(gdn_val_dim as u32)),
        ("qwen4exp.ssm.state_size", KvVal::U32(gdn_head_dim as u32)),
        (
            "qwen4exp.ssm.time_step_rank",
            KvVal::U32(gdn_v_heads as u32),
        ),
        ("qwen4exp.ssm.group_count", KvVal::U32(gdn_k_heads as u32)),
        (
            "qwen4exp.attention.indexer.head_count",
            KvVal::U32(idx_nh as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            KvVal::U32(idx_hd as u32),
        ),
        ("qwen4exp.attention.indexer.top_k", KvVal::U32(16)),
        ("qwen4exp.expert_count", KvVal::U32(num_experts as u32)),
        ("qwen4exp.expert_used_count", KvVal::U32(TEST_TOP_K as u32)),
        (
            "qwen4exp.expert_feed_forward_length",
            KvVal::U32(moe_inter as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            KvVal::U32(shared_inter as u32),
        ),
        ("qwen4exp.expert_weights_norm", KvVal::Bool(true)),
        ("qwen4exp.hyper_connection.count", KvVal::U32(hc as u32)),
        (
            "qwen4exp.hyper_connection.low_rank",
            KvVal::U32(hc_lr as u32),
        ),
        ("qwen4exp.rope.freq_base", KvVal::F32(10_000_000.0)),
        ("qwen4exp.rope.dimension_count", KvVal::U32(32)),
        (
            "qwen4exp.rope.dimension_sections",
            KvVal::ArrU32(vec![6, 5, 5, 0]),
        ),
        ("qwen4exp.ple.layers", KvVal::ArrU32(vec![1])),
        ("qwen4exp.ple.ngram_size", KvVal::U32(3)),
        (
            "qwen4exp.ple.heads_per_ngram",
            KvVal::U32(TEST_PLE_HEADS_PER_NGRAM as u32),
        ),
        ("qwen4exp.ple.conv_kernel", KvVal::U32(ple_conv_k as u32)),
        (
            "qwen4exp.embedding_length_per_layer_input",
            KvVal::U32(TEST_PLE_HEAD_DIM as u32),
        ),
        ("qwen4exp.ple.eos_token_id", KvVal::U32(126)),
        ("qwen4exp.ple.image_token_id", KvVal::U32(127)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(125)),
        (
            "qwen4exp.ple.layer_multipliers",
            KvVal::ArrI64(vec![111_111, 222_223, 333_335]),
        ),
        ("qwen4exp.ple.head_offsets", KvVal::ArrU64(ple_head_offsets)),
        (
            "qwen4exp.ple.head_vocab_sizes",
            KvVal::ArrU64(ple_head_vocab_sizes),
        ),
    ];

    if !spec.ple_is_auxiliary {
        shard1_kvs.push(("split.no", KvVal::U16(0)));
        shard1_kvs.push(("split.count", KvVal::U16(2)));
        shard1_kvs.push(("split.tensors.count", KvVal::U32(total_split_tensors)));
    }

    let shard1_name = if spec.ple_is_auxiliary {
        "qwen4exp-t3-backbone.gguf"
    } else {
        "qwen4exp-t3-00001-of-00002.gguf"
    };
    let shard1_path = dir.path().join(shard1_name);
    write_gguf_file(&shard1_path, &shard1_kvs, &tensors);

    let ple_raw = if let Some(custom) = spec.custom_ple_raw {
        custom
    } else {
        match spec.ple_format {
            GgufPleFormat::Bf16 => {
                gen_bf16_ple_rows(ple_total_rows, TEST_PLE_HEAD_DIM, 0xBF16_1234)
            }
            GgufPleFormat::Q8_0 => {
                gen_q8_0_ple_rows(ple_total_rows, TEST_PLE_HEAD_DIM, 0x8000_5678)
            }
            GgufPleFormat::Iq4Nl => {
                gen_iq4_nl_ple_rows(ple_total_rows, TEST_PLE_HEAD_DIM, 0x4100_9ABC)
            }
        }
    };
    let ple_path = if spec.ple_is_auxiliary {
        let ngram_dir = dir.path().join("ngram");
        fs::create_dir_all(&ngram_dir).unwrap();
        let p = ngram_dir.join(format!("ple-{}.gguf", spec.ple_format.as_str()));
        write_ple_shard_gguf(
            &p,
            spec.ple_format.ggml_type(),
            TEST_PLE_HEAD_DIM,
            ple_total_rows,
            ple_raw.clone(),
            None,
        );
        p
    } else {
        let p = dir.path().join("qwen4exp-t3-00002-of-00002.gguf");
        write_ple_shard_gguf(
            &p,
            spec.ple_format.ggml_type(),
            TEST_PLE_HEAD_DIM,
            ple_total_rows,
            ple_raw.clone(),
            Some((1, 2, total_split_tensors)),
        );
        p
    };

    SyntheticCheckpoint {
        _dir: dir,
        shard1_path,
        ple_path,
        ple_raw,
        ple_total_rows,
    }
}

// ---------------------------------------------------------------------------
// 1. Multi-Format PLE Shard Gather Parity vs Exact CPU FP64 Reference
// ---------------------------------------------------------------------------

#[test]
fn gguf_ple_bf16_q8_0_iq4_nl_gather_matches_fp64_reference_across_edge_cases() {
    let dir = TempDir::new("gather_parity");

    // Verify canonical row-byte geometry formulas for all 3 formats.
    assert_eq!(bf16_row_bytes(128), Some(256));
    assert_eq!(q8_0_row_bytes(128), Some(136));
    assert_eq!(iq4_nl_row_bytes(128), Some(72));
    assert_eq!(iq4_nl_row_bytes(256), Some(144));
    assert_eq!(bf16_row_bytes(0), None);
    assert_eq!(q8_0_row_bytes(100), None);
    assert_eq!(iq4_nl_row_bytes(100), None);

    let cases: &[(GgufPleFormat, usize, usize)] = &[
        (GgufPleFormat::Bf16, 128, 256),
        (GgufPleFormat::Q8_0, 128, 136),
        (GgufPleFormat::Iq4Nl, 256, 144),
        (GgufPleFormat::Iq4Nl, 128, 72),
    ];

    // Multi-layer / non-contiguous / duplicate row lookups exercising cold parallel pread + hits.
    let total_rows = 96usize;
    let non_contiguous_rows: [usize; 16] =
        [0, 1, 95, 42, 0, 73, 19, 88, 2, 61, 42, 11, 94, 3, 55, 7];
    let lookups: Vec<PleHeadLookup> = non_contiguous_rows
        .iter()
        .enumerate()
        .map(|(i, &row)| PleHeadLookup {
            head_idx: i % 4,
            local_row: row,
            global_row: row,
        })
        .collect();

    for &(format, head_dim, expected_row_bytes) in cases {
        assert_eq!(format.row_bytes(head_dim), Some(expected_row_bytes));
        let raw_table = match format {
            GgufPleFormat::Bf16 => gen_bf16_ple_rows(total_rows, head_dim, 0x1001),
            GgufPleFormat::Q8_0 => gen_q8_0_ple_rows(total_rows, head_dim, 0x2002),
            GgufPleFormat::Iq4Nl => gen_iq4_nl_ple_rows(total_rows, head_dim, 0x3003),
        };
        assert_eq!(raw_table.len(), total_rows * expected_row_bytes);

        let shard_path = dir
            .path()
            .join(format!("ple_{}_{head_dim}.gguf", format.as_str()));
        write_ple_shard_gguf(
            &shard_path,
            format.ggml_type(),
            head_dim,
            total_rows,
            raw_table.clone(),
            None,
        );

        let gguf = GgufFile::open(&shard_path).expect("open synthetic PLE gguf");
        let tensor = GgufPleTensor::from_gguf_file(&gguf, &shard_path)
            .expect("parse multi-format GgufPleTensor");
        assert_eq!(tensor.format, format);
        assert_eq!(tensor.head_dim, head_dim);
        assert_eq!(tensor.row_bytes, expected_row_bytes);
        assert_eq!(tensor.total_rows, total_rows as u64);

        let backend =
            PleTableBackend::open_gguf(tensor, 64 * 1024, 4).expect("open multi-format backend");
        assert_eq!(backend.gguf_format(), Some(format));
        assert_eq!(backend.row_width(), head_dim);
        assert_eq!(backend.raw_row_bytes(), Some(expected_row_bytes));

        // 1. Gather FP32 embeddings via PleTableBackend (4 tokens x 4 heads = 16 lookups).
        let gathered = backend
            .gather_embeddings_f32(4, 4, &lookups)
            .expect("gather_embeddings_f32");
        assert_eq!(gathered.len(), lookups.len() * head_dim);

        // 2. Compare every element against independent FP64 reference and helper FP64 dequant.
        for (i, lk) in lookups.iter().enumerate() {
            let raw_row = &raw_table
                [lk.global_row * expected_row_bytes..(lk.global_row + 1) * expected_row_bytes];
            let expected_f64 = ref_dequant_row_f64(format, raw_row, head_dim);
            let mut helper_f64 = vec![0.0f64; head_dim];
            match format {
                GgufPleFormat::Bf16 => dequant_bf16_row_f64(raw_row, &mut helper_f64).unwrap(),
                GgufPleFormat::Q8_0 => dequant_q8_0_row_f64(raw_row, &mut helper_f64).unwrap(),
                GgufPleFormat::Iq4Nl => dequant_iq4_nl_row_f64(raw_row, &mut helper_f64).unwrap(),
            }
            assert_eq!(helper_f64, expected_f64);

            let got_row = &gathered[i * head_dim..(i + 1) * head_dim];
            for d in 0..head_dim {
                let want_f32 = expected_f64[d] as f32;
                assert_eq!(
                    got_row[d].to_bits(),
                    want_f32.to_bits(),
                    "format={format:?} head_dim={head_dim} lookup={i} row={} col={d}: got={} want={want_f32}",
                    lk.global_row,
                    got_row[d]
                );
            }

            // Also verify PleTableSource::read_lookup_f32 single-row path.
            let store = backend.as_gguf().expect("gguf store");
            let mut single_dst = vec![0.0f32; head_dim];
            store
                .read_lookup_f32(*lk, &mut single_dst)
                .expect("read_lookup_f32");
            assert_eq!(single_dst, got_row);
        }

        // 3. Second gather of same rows hits 100% in host Clock-LRU (0 disk reads).
        let mut raw_dst = vec![0u8; lookups.len() * expected_row_bytes];
        let stats = backend
            .gather_raw_rows_into(&lookups, &mut raw_dst)
            .expect("warm gather_raw_rows_into");
        assert_eq!(stats.hits, lookups.len());
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.unique_disk_reads, 0);
    }
}

// ---------------------------------------------------------------------------
// 2. Byte-Budgeted Clock-LRU Eviction Across BF16 (256 B), Q8_0 (136 B), IQ4_NL
// ---------------------------------------------------------------------------

#[test]
fn gguf_ple_clock_lru_respects_byte_budget_and_evicts_deterministically() {
    let dir = TempDir::new("clock_lru_bytes");
    let head_dim = 128usize;
    let total_rows = 64usize;
    // Fixed 1536 B host byte budget:
    // - BF16 (256 B/row + 57 B slot overhead = 313 B/slot) -> 4 slots (1252 B <= 1536 B)
    // - Q8_0 (136 B/row + 57 B slot overhead = 193 B/slot) -> 7 slots (1351 B <= 1536 B)
    // - IQ4_NL (72 B/row + 57 B slot overhead = 129 B/slot) -> 11 slots (1419 B <= 1536 B)
    let budget_bytes = 1536usize;

    let mut capacities = Vec::new();
    for format in [
        GgufPleFormat::Bf16,
        GgufPleFormat::Q8_0,
        GgufPleFormat::Iq4Nl,
    ] {
        let row_bytes = format.row_bytes(head_dim).unwrap();
        let raw_table = match format {
            GgufPleFormat::Bf16 => gen_bf16_ple_rows(total_rows, head_dim, 0xAA01),
            GgufPleFormat::Q8_0 => gen_q8_0_ple_rows(total_rows, head_dim, 0xAA02),
            GgufPleFormat::Iq4Nl => gen_iq4_nl_ple_rows(total_rows, head_dim, 0xAA03),
        };
        let shard_path = dir.path().join(format!("lru_{}.gguf", format.as_str()));
        write_ple_shard_gguf(
            &shard_path,
            format.ggml_type(),
            head_dim,
            total_rows,
            raw_table,
            None,
        );
        let gguf = GgufFile::open(&shard_path).unwrap();
        let tensor = GgufPleTensor::from_gguf_file(&gguf, &shard_path).unwrap();
        let backend = PleTableBackend::open_gguf(tensor, budget_bytes, 2).unwrap();
        let store = backend.as_gguf().unwrap();

        let cap = store.host_cache_capacity();
        assert!(cap >= 2, "expected capacity >= 2 for {format:?}, got {cap}");
        assert!(
            backend.host_cache_budget_bytes() <= budget_bytes,
            "format={format:?} budget {} exceeded ceiling {budget_bytes}",
            backend.host_cache_budget_bytes()
        );
        capacities.push((format, cap));

        // Fill the cache to exact capacity with rows 0..cap.
        let mut raw_one = vec![0u8; row_bytes];
        for r in 0..cap {
            let lk = PleHeadLookup {
                head_idx: 0,
                local_row: r,
                global_row: r,
            };
            let st = backend.gather_raw_rows_into(&[lk], &mut raw_one).unwrap();
            assert_eq!(st.misses, 1);
            assert!(backend.host_cache_resident_bytes() <= budget_bytes);
        }
        assert_eq!(store.host_cache_len(), cap);
        assert_eq!(backend.host_cache_resident_bytes(), cap * row_bytes);
        assert_eq!(store.host_cache_stats().evictions, 0);

        // Insert `cap` additional disjoint rows: each insertion must evict 1 row
        // and resident payload bytes must never exceed `cap * row_bytes <= budget_bytes`.
        for r in cap..(2 * cap) {
            let lk = PleHeadLookup {
                head_idx: 0,
                local_row: r,
                global_row: r,
            };
            let st = backend.gather_raw_rows_into(&[lk], &mut raw_one).unwrap();
            assert_eq!(st.misses, 1);
            assert_eq!(store.host_cache_len(), cap);
            assert_eq!(backend.host_cache_resident_bytes(), cap * row_bytes);
            assert!(backend.host_cache_resident_bytes() <= budget_bytes);
        }
        assert_eq!(store.host_cache_stats().evictions, cap as u64);

        // Recently inserted rows `cap..2*cap` hit; evicted row `0` misses.
        let hot_lk = PleHeadLookup {
            head_idx: 0,
            local_row: cap,
            global_row: cap,
        };
        let hot_st = backend
            .gather_raw_rows_into(&[hot_lk], &mut raw_one)
            .unwrap();
        assert_eq!(hot_st.hits, 1);
        assert_eq!(hot_st.misses, 0);

        let cold_lk = PleHeadLookup {
            head_idx: 0,
            local_row: 0,
            global_row: 0,
        };
        let cold_st = backend
            .gather_raw_rows_into(&[cold_lk], &mut raw_one)
            .unwrap();
        assert_eq!(cold_st.misses, 1);
        assert!(backend.host_cache_resident_bytes() <= budget_bytes);
    }

    // Strict byte-budget ordering: narrower rows fit strictly more entries under same byte cap.
    assert!(
        capacities[0].1 < capacities[1].1 && capacities[1].1 < capacities[2].1,
        "expected BF16 ({}) < Q8_0 ({}) < IQ4_NL ({}) row capacity for identical byte budget",
        capacities[0].1,
        capacities[1].1,
        capacities[2].1
    );
}

// ---------------------------------------------------------------------------
// 3. Negative Controls: Truncated Shard, Wrong head_dim, Unsupported Dtype
// ---------------------------------------------------------------------------

#[test]
fn gguf_ple_negative_controls_return_invalid_shape() {
    let dir = TempDir::new("neg_controls");

    // (a) Truncated PLE shard file fails with PleError::InvalidShape on store open.
    let head_dim = 128usize;
    let total_rows = 16usize;
    let bf16_bytes = gen_bf16_ple_rows(total_rows, head_dim, 0xDEAD);
    let trunc_path = dir.path().join("ple_truncated.gguf");
    write_ple_shard_gguf(
        &trunc_path,
        GgmlType::Bf16,
        head_dim,
        total_rows,
        bf16_bytes,
        None,
    );
    let gguf = GgufFile::open(&trunc_path).unwrap();
    let tensor = GgufPleTensor::from_gguf_file(&gguf, &trunc_path).unwrap();
    // Truncate the backing file by 100 bytes after header parse.
    let full_len = fs::metadata(&trunc_path).unwrap().len();
    let f = fs::OpenOptions::new()
        .write(true)
        .open(&trunc_path)
        .unwrap();
    f.set_len(full_len - 100).unwrap();
    drop(f);

    let err =
        PleTableBackend::open_gguf(tensor, 8 * 1024, 1).expect_err("truncated PLE shard must fail");
    assert!(
        matches!(err, PleError::InvalidShape { .. }),
        "expected PleError::InvalidShape on truncated shard, got {err:?}"
    );

    // (b) Unsupported PLE dtypes (`Q4_K`, `F32`) fail cleanly with PleError::InvalidShape.
    for (label, bad_type, payload) in [
        ("q4_k", GgmlType::Q4_K, vec![0u8; 4 * 144]),
        ("f32", GgmlType::F32, vec![0u8; 4 * 256 * 4]),
    ] {
        let bad_path = dir.path().join(format!("ple_bad_{label}.gguf"));
        write_ple_shard_gguf(&bad_path, bad_type, 256, 4, payload, None);
        let bad_gguf = GgufFile::open(&bad_path).unwrap();
        let err = GgufPleTensor::from_gguf_file(&bad_gguf, &bad_path)
            .expect_err("unsupported PLE dtype must fail");
        assert!(
            matches!(err, PleError::InvalidShape { .. }),
            "expected PleError::InvalidShape for unsupported dtype {bad_type:?}, got {err:?}"
        );
    }

    // (c) Wrong `head_dim` fails with PleError::InvalidShape against PleHashSpec and on bad row_bytes.
    let q8_ok_path = dir.path().join("ple_q8_wrong_hd.gguf");
    let q8_data = gen_q8_0_ple_rows(64, 128, 0xCAFE);
    write_ple_shard_gguf(&q8_ok_path, GgmlType::Q8_0, 128, 64, q8_data, None);
    let q8_gguf = GgufFile::open(&q8_ok_path).unwrap();
    let q8_tensor = GgufPleTensor::from_gguf_file(&q8_gguf, &q8_ok_path).unwrap();

    // Spec expecting head_dim = 160 vs tensor head_dim = 128 -> InvalidShape.
    let hash_spec = PleHashSpec {
        layer_idx: 1,
        ple_layer_index: 0,
        ngram_size: 3,
        heads_per_ngram: 2,
        ngram_heads: 4,
        ple_head_dim: 160,
        eos_token_id: 125,
        image_token_id: Some(127),
        layer_multipliers: vec![131, 257, 521],
        head_vocab_sizes: vec![17, 19, 23, 29],
        head_offsets: vec![0, 17, 36, 59],
        total_vocab_size: 88,
        padded_vocab_size: 88,
    };
    let err = q8_tensor
        .validate_against_hash_spec(&hash_spec)
        .expect_err("mismatched head_dim must fail");
    assert!(
        matches!(err, PleError::InvalidShape { .. }),
        "expected PleError::InvalidShape on head_dim mismatch, got {err:?}"
    );

    // Non-multiple-of-32 head_dim for Q8_0 fails with InvalidShape.
    let bad_row_bytes_tensor = GgufPleTensor {
        path: q8_ok_path,
        format: GgufPleFormat::Q8_0,
        file_offset: q8_tensor.file_offset,
        total_rows: q8_tensor.total_rows,
        head_dim: 100,
        row_bytes: 136,
    };
    let err = PleTableBackend::open_gguf(bad_row_bytes_tensor, 8 * 1024, 1)
        .expect_err("non-multiple-of-32 Q8_0 head_dim must fail");
    assert!(
        matches!(err, PleError::InvalidShape { .. }),
        "expected PleError::InvalidShape on invalid Q8_0 head_dim, got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// 4. Cold Tier Namespace Identity: BF16 vs Q8_0 vs IQ4_NL Distinct Digests
// ---------------------------------------------------------------------------

#[test]
fn qwen4_gguf_weight_identity_distinguishes_bf16_q8_0_iq4_nl_and_aux_ple() {
    let ckpt_bf16 = build_synthetic_qwen4exp_checkpoint(
        "id_bf16",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Bf16,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: false,
            custom_ple_raw: None,
        },
    );
    let ckpt_q8 = build_synthetic_qwen4exp_checkpoint(
        "id_q8",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Q8_0,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: false,
            custom_ple_raw: None,
        },
    );
    let ckpt_iq4 = build_synthetic_qwen4exp_checkpoint(
        "id_iq4",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Iq4Nl,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: false,
            custom_ple_raw: None,
        },
    );
    let ckpt_q8_aux = build_synthetic_qwen4exp_checkpoint(
        "id_q8_aux",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Q8_0,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: true,
            custom_ple_raw: None,
        },
    );

    let w_bf16 = Qwen4GgufWeights::open(&ckpt_bf16.shard1_path).expect("open BF16 PLE ckpt");
    let w_bf16_again = Qwen4GgufWeights::open(&ckpt_bf16.shard1_path).expect("reopen BF16 PLE");
    let w_q8 = Qwen4GgufWeights::open(&ckpt_q8.shard1_path).expect("open Q8_0 PLE ckpt");
    let w_iq4 = Qwen4GgufWeights::open(&ckpt_iq4.shard1_path).expect("open IQ4_NL PLE ckpt");
    let w_q8_aux = Qwen4GgufWeights::open_with_auxiliary(
        &ckpt_q8_aux.shard1_path,
        std::slice::from_ref(&ckpt_q8_aux.ple_path),
    )
    .expect("open aux Q8_0 PLE ckpt");

    // Deterministic across re-opens.
    assert_eq!(w_bf16.weight_identity(), w_bf16_again.weight_identity());

    // Pairwise distinct Cold Tier digests across PLE formats & auxiliary source.
    assert_ne!(w_bf16.weight_identity(), w_q8.weight_identity());
    assert_ne!(w_bf16.weight_identity(), w_iq4.weight_identity());
    assert_ne!(w_q8.weight_identity(), w_iq4.weight_identity());
    assert_ne!(w_q8.weight_identity(), w_q8_aux.weight_identity());

    // PLE format & disk byte accounting (strictly excluded from gpu_weight_bytes).
    assert_eq!(w_bf16.ple_format(), Some(GgufPleFormat::Bf16));
    assert_eq!(w_q8.ple_format(), Some(GgufPleFormat::Q8_0));
    assert_eq!(w_iq4.ple_format(), Some(GgufPleFormat::Iq4Nl));
    assert_eq!(w_q8_aux.ple_format(), Some(GgufPleFormat::Q8_0));

    assert_eq!(
        w_bf16.ple_disk_bytes(),
        (ckpt_bf16.ple_total_rows * 256) as u64
    );
    assert_eq!(w_q8.ple_disk_bytes(), (ckpt_q8.ple_total_rows * 136) as u64);
    assert_eq!(
        w_iq4.ple_disk_bytes(),
        (ckpt_iq4.ple_total_rows * 72) as u64
    );
    assert_eq!(w_bf16.gpu_weight_bytes(), w_q8.gpu_weight_bytes());
    assert_eq!(w_q8.gpu_weight_bytes(), w_iq4.gpu_weight_bytes());

    // Format summary only sets `has_ple_iq4_nl` for IQ4_NL, and records `ple_format` for all.
    let s_bf16 = w_bf16.collect_ggml_formats().unwrap();
    let s_q8 = w_q8.collect_ggml_formats().unwrap();
    let s_iq4 = w_iq4.collect_ggml_formats().unwrap();
    assert!(!s_bf16.has_ple_iq4_nl);
    assert_eq!(s_bf16.ple_format, Some(GgufPleFormat::Bf16));
    assert!(!s_q8.has_ple_iq4_nl);
    assert_eq!(s_q8.ple_format, Some(GgufPleFormat::Q8_0));
    assert!(s_iq4.has_ple_iq4_nl);
    assert_eq!(s_iq4.ple_format, Some(GgufPleFormat::Iq4Nl));
}

// ---------------------------------------------------------------------------
// 5. GGML Vocabulary Descriptor Accessor (Weights + Model)
// ---------------------------------------------------------------------------

#[test]
fn qwen4_gguf_vocabulary_descriptor_exposes_untied_ggml_and_tied_bf16_metadata() {
    // Untied Q6_K token_embd + Q8_0 output.weight
    let ckpt_untied = build_synthetic_qwen4exp_checkpoint(
        "vocab_untied",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Bf16,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: false,
            custom_ple_raw: None,
        },
    );
    let w_untied = Qwen4GgufWeights::open(&ckpt_untied.shard1_path).unwrap();
    let desc = w_untied
        .vocabulary_descriptor()
        .expect("vocabulary_descriptor for untied GGML weights");
    assert_eq!(desc.vocab_size, TEST_VOCAB);
    assert_eq!(desc.hidden_size, TEST_HIDDEN);
    assert!(!desc.tied_embeddings);
    assert_eq!(desc.embed.tensor_name, "token_embd.weight");
    assert_eq!(
        desc.embed.dtype,
        Qwen4GgufVocabDtype::Ggml(GgmlWeightFormat::Q6K)
    );
    assert_eq!(desc.embed.ggml_type, GgmlType::Q6_K);
    assert_eq!(desc.embed.out_features, TEST_VOCAB);
    assert_eq!(desc.embed.in_features, TEST_HIDDEN);
    assert_eq!(desc.head.tensor_name, "output.weight");
    assert_eq!(
        desc.head.dtype,
        Qwen4GgufVocabDtype::Ggml(GgmlWeightFormat::Q8_0)
    );
    assert_eq!(desc.head.ggml_type, GgmlType::Q8_0);
    assert_ne!(desc.embed.byte_offset, desc.head.byte_offset);

    // Tied BF16 token_embd (no output.weight)
    let ckpt_tied = build_synthetic_qwen4exp_checkpoint(
        "vocab_tied_bf16",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Q8_0,
            embed_type: GgmlType::Bf16,
            output_type: None,
            ple_is_auxiliary: false,
            custom_ple_raw: None,
        },
    );
    let w_tied = Qwen4GgufWeights::open(&ckpt_tied.shard1_path).unwrap();
    let desc_tied = w_tied
        .vocabulary_descriptor()
        .expect("vocabulary_descriptor for tied BF16 weights");
    assert!(desc_tied.tied_embeddings);
    assert_eq!(desc_tied.embed.tensor_name, "token_embd.weight");
    assert_eq!(desc_tied.head.tensor_name, "token_embd.weight");
    assert_eq!(desc_tied.embed.dtype, Qwen4GgufVocabDtype::Bf16);
    assert_eq!(desc_tied.head.dtype, Qwen4GgufVocabDtype::Bf16);
    assert_eq!(desc_tied.embed.byte_offset, desc_tied.head.byte_offset);

    // Negative control: corrupted PLE shard passed to Qwen4GgufWeights fails cleanly.
    let bad_dir = TempDir::new("bad_ple_weights");
    let bad_ple = bad_dir.path().join("bad_ple.gguf");
    write_ple_shard_gguf(
        &bad_ple,
        GgmlType::F32,
        TEST_PLE_HEAD_DIM,
        88,
        vec![0u8; 88 * 128 * 4],
        None,
    );
    let ckpt_aux_base = build_synthetic_qwen4exp_checkpoint(
        "bad_ple_base",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Q8_0,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: true,
            custom_ple_raw: None,
        },
    );
    let err = Qwen4GgufWeights::open_with_auxiliary(&ckpt_aux_base.shard1_path, &[bad_ple])
        .expect_err("unsupported auxiliary PLE dtype must fail weights open");
    assert!(
        matches!(err, Qwen4WeightError::Ple(ref p) if matches!(**p, PleError::InvalidShape { .. })),
        "expected Qwen4WeightError::Ple(InvalidShape), got {err:?}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn qwen4_model_opens_bf16_and_q8_0_gguf_ple_streams_and_exports_ggml_vocab_descriptor() {
    for (tag, ple_format, embed_type, output_type, aux) in [
        (
            "gpu_bf16_untied",
            GgufPleFormat::Bf16,
            GgmlType::Q6_K,
            Some(GgmlType::Q8_0),
            false,
        ),
        (
            "gpu_q8_aux_tied",
            GgufPleFormat::Q8_0,
            GgmlType::Bf16,
            None,
            true,
        ),
    ] {
        let ckpt = build_synthetic_qwen4exp_checkpoint(
            tag,
            SyntheticCheckpointSpec {
                ple_format,
                embed_type,
                output_type,
                ple_is_auxiliary: aux,
                custom_ple_raw: None,
            },
        );
        let aux_slice: &[PathBuf] = if aux {
            std::slice::from_ref(&ckpt.ple_path)
        } else {
            &[]
        };
        let opts = Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Bf16)
            .with_load_vision(false)
            .with_disable_async_schedule(true)
            .with_ple_host_cache_bytes(32 * 1024)
            .with_ple_pread_threads(2)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident);

        let mut model =
            Qwen4Model::open_gguf_with_auxiliary(&ckpt.shard1_path, aux_slice, None, opts)
                .unwrap_or_else(|e| panic!("open_gguf_with_auxiliary ({tag}) failed: {e}"));

        // PLE shard is NEVER mapped into GPU UMA (`gguf_shard_buffer_count() == 1` backbone only).
        assert_eq!(model.gguf_shard_buffer_count(), 1);
        assert_eq!(model.ple_format(), Some(ple_format));
        let res = model.resident_bytes();
        let expected_ple_bytes =
            (ckpt.ple_total_rows * ple_format.row_bytes(TEST_PLE_HEAD_DIM).unwrap()) as u64;
        assert_eq!(res.ple_disk_bytes, expected_ple_bytes);
        assert_eq!(res.gpu_total(), res.gpu_weight_bytes + res.scratch_bytes);

        // Verify GGML vocabulary descriptor getter ready for T9/T10 DFlash2 consumption.
        let vdesc = model
            .ggml_vocabulary_descriptor()
            .expect("ggml_vocabulary_descriptor must be Some on GGUF model");
        assert_eq!(vdesc.vocab_size, TEST_VOCAB);
        assert_eq!(vdesc.head_vocab_size, TEST_VOCAB);
        assert_eq!(vdesc.hidden_size, TEST_HIDDEN);
        assert_eq!(vdesc.tied_embeddings, output_type.is_none());
        match (embed_type, vdesc.embed) {
            (
                GgmlType::Q6_K,
                Qwen4GgmlVocabWeight::Ggml {
                    format,
                    weight,
                    weight_offset_bytes,
                    out_features,
                    in_features,
                },
            ) => {
                assert_eq!(format, GgmlWeightFormat::Q6K);
                assert!(!weight.is_empty());
                assert!(weight_offset_bytes > 0);
                assert_eq!((out_features, in_features), (TEST_VOCAB, TEST_HIDDEN));
            }
            (
                GgmlType::Bf16,
                Qwen4GgmlVocabWeight::Bf16 {
                    weight,
                    out_features,
                    in_features,
                },
            ) => {
                assert_eq!(weight.len(), TEST_VOCAB * TEST_HIDDEN * 2);
                assert_eq!((out_features, in_features), (TEST_VOCAB, TEST_HIDDEN));
            }
            other => panic!("unexpected embed descriptor for {tag}: {other:?}"),
        }
        match (output_type, vdesc.head) {
            (
                Some(GgmlType::Q8_0),
                Qwen4GgmlVocabWeight::Ggml {
                    format,
                    weight_offset_bytes,
                    ..
                },
            ) => {
                assert_eq!(format, GgmlWeightFormat::Q8_0);
                assert!(weight_offset_bytes > 0);
            }
            (None, Qwen4GgmlVocabWeight::Bf16 { weight, .. }) => {
                assert_eq!(weight.len(), TEST_VOCAB * TEST_HIDDEN * 2);
            }
            other => panic!("unexpected head descriptor for {tag}: {other:?}"),
        }

        // Run GPU prefill + 2 decode steps and confirm finite logits and bounded host PLE LRU.
        let mut session = model.create_session(64).expect("create session");
        let prompt = [5u32, 11, 23, 37, 41];
        let logits_prefill = model
            .forward_prefill_last(&mut session, &prompt, None, None)
            .expect("forward_prefill_last");
        assert_eq!(logits_prefill.len(), TEST_VOCAB);
        assert!(
            logits_prefill.iter().all(|v| v.is_finite()),
            "prefill logits contain non-finite value on {tag}"
        );
        assert!(model.ple_host_cache_resident_bytes() > 0);
        assert!(model.ple_host_cache_resident_bytes() <= 32 * 1024);

        let next_tok = logits_prefill
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        let logits_dec = model
            .forward_decode(&mut session, next_tok, None)
            .expect("forward_decode");
        assert_eq!(logits_dec.len(), TEST_VOCAB);
        assert!(
            logits_dec.iter().all(|v| v.is_finite()),
            "decode logits contain non-finite value on {tag}"
        );
        let _ = ckpt.ple_raw.len();
    }

    // End-to-end GPU numerical parity: identical backbone + bit-exact equivalent BF16 vs Q8_0
    // PLE tables (scale = 0.0625, quants in -64..=63 -> exact in both BF16 and Q8_0) must
    // produce identical prefill and decode logits across the BF16 GPU-decode path and Q8_0
    // host-dequant upload path.
    let ple_rows = 88usize;
    let blocks_per_row = TEST_PLE_HEAD_DIM / Q8_0_BLOCK_VALUES;
    let mut eq_q8_raw = Vec::with_capacity(ple_rows * blocks_per_row * Q8_0_BLOCK_BYTES);
    let mut eq_bf16_raw = Vec::with_capacity(ple_rows * TEST_PLE_HEAD_DIM * 2);
    let scale_f32 = 0.0625f32; // Exact power-of-two in F16, BF16, and F32!
    let scale_f16 = f32_to_f16_bits(scale_f32);
    let mut prng = Rng::new(0xE0A1_BEEF);
    for _ in 0..ple_rows {
        for _ in 0..blocks_per_row {
            eq_q8_raw.extend_from_slice(&scale_f16.to_le_bytes());
            for _ in 0..Q8_0_BLOCK_VALUES {
                let q = ((prng.next_u32() & 0x7F) as i8).wrapping_sub(64);
                eq_q8_raw.push(q as u8);
                let exact_val = scale_f32 * f32::from(q);
                let bf16 = f32_to_bf16_rne(exact_val);
                assert_eq!(bf16_to_f32(bf16), exact_val);
                eq_bf16_raw.extend_from_slice(&bf16.to_le_bytes());
            }
        }
    }

    let ckpt_bf16 = build_synthetic_qwen4exp_checkpoint(
        "gpu_parity_bf16",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Bf16,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: false,
            custom_ple_raw: Some(eq_bf16_raw),
        },
    );
    let ckpt_q8 = build_synthetic_qwen4exp_checkpoint(
        "gpu_parity_q8",
        SyntheticCheckpointSpec {
            ple_format: GgufPleFormat::Q8_0,
            embed_type: GgmlType::Q6_K,
            output_type: Some(GgmlType::Q8_0),
            ple_is_auxiliary: false,
            custom_ple_raw: Some(eq_q8_raw),
        },
    );
    let opts = Qwen4RuntimeOptions::default()
        .with_kv_format(KvFormat::Bf16)
        .with_load_vision(false)
        .with_disable_async_schedule(true)
        .with_ple_host_cache_bytes(64 * 1024)
        .with_ple_pread_threads(2)
        .with_expert_residency(ExpertResidencyPolicy::ForceResident);
    let mut m_bf16 = Qwen4Model::open_gguf(&ckpt_bf16.shard1_path, opts).unwrap();
    let mut m_q8 = Qwen4Model::open_gguf(&ckpt_q8.shard1_path, opts).unwrap();
    let mut s_bf16 = m_bf16.create_session(64).unwrap();
    let mut s_q8 = m_q8.create_session(64).unwrap();

    let prompt = [3u32, 17, 29, 43, 61, 79];
    let p_bf16 = m_bf16
        .forward_prefill_last(&mut s_bf16, &prompt, None, None)
        .unwrap();
    let p_q8 = m_q8
        .forward_prefill_last(&mut s_q8, &prompt, None, None)
        .unwrap();
    let max_prefill_diff = p_bf16
        .iter()
        .zip(p_q8.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_prefill_diff < 1e-5,
        "BF16 vs Q8_0 GPU PLE prefill logits diverged: max_abs_diff={max_prefill_diff}"
    );

    let d_bf16 = m_bf16.forward_decode(&mut s_bf16, 12, None).unwrap();
    let d_q8 = m_q8.forward_decode(&mut s_q8, 12, None).unwrap();
    let max_decode_diff = d_bf16
        .iter()
        .zip(d_q8.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_decode_diff < 1e-5,
        "BF16 vs Q8_0 GPU PLE decode logits diverged: max_abs_diff={max_decode_diff}"
    );
}
