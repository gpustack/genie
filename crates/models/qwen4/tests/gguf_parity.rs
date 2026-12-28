#![forbid(unsafe_code)]

//! End-to-end GGUF v3 (`qwen4exp`) integration & parity tests for [`qwen4`].
//!
//! Constructs a deterministic 2-shard split-PLE `qwen4exp` GGUF checkpoint
//! (`qwen4exp-synth-00001-of-00002.gguf` backbone + `qwen4exp-synth-00002-of-00002.gguf`
//! standalone `IQ4_NL` PLE table + auto-discovered `mmproj-qwen4exp-synth-BF16.gguf`
//! `qwen3vl_merger` vision tower) mixing:
//! - 3 GDN layers (layer 1 with `IQ4_NL` NVMe PLE & `F16` `ple_conv1d`) + 1 QSA layer,
//! - 4-stream HC (`hc_count = 4`, both folded `down_inject` and separate `down`+`inject`),
//! - negative `ssm_a` (`-exp(A_log)`), one-centered norms, lossless `F32`/`F16` routers
//!   (`num_experts = 16`, `top_k = 10`), HC, indexer, and GDN gate projections,
//! - all 8 GGML dense/embed formats (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`,
//!   `IQ3_S`, `Q2_0`), and
//! - mixed-precision MoE at `K = 640` (`IQ1_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` `gate_up`
//!   paired with `IQ4_NL` and `Q2_0` `down`, covering both merged `ffn_gate_up_exps`
//!   and separate `ffn_gate_exps` + `ffn_up_exps`).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blocks::gguf::{GgmlType, GGUF_MAGIC, GGUF_VERSION_3, PLE_TENSOR_NAME};
use metal::nn::ggml_linear::GgmlWeightFormat;
use qwen4::{
    f32_to_bf16_rne, iq4_nl_row_bytes, ssm_a_to_a_log, NormWeightCentering, Qwen4GgufWeights,
    QWEN3VL_MERGER_PROJECTOR_TYPE, VISION_NORM_EPS,
};

#[cfg(feature = "device-tests")]
use metal::kv_pool::KvFormat;
#[cfg(feature = "device-tests")]
use qwen4::{
    dequant_iq4_nl_row_f32, ExpertResidencyPolicy, GdnCpuWeights, HcCpuLayout, HcCpuWeights,
    LayerAttnCpuWeights, MoeCpuWeights, QsaAttnCpuWeights, QsaIndexerConfig, QsaIndexerCpuWeights,
    Qwen4CpuCache, Qwen4CpuModel, Qwen4LayerCpuWeights, Qwen4Model, Qwen4RuntimeOptions,
    SwigluCpuWeights, VisionGrid, VisionInjection,
};

// ---------------------------------------------------------------------------
// Deterministic PRNG, Numeric Encoders & Minimal GGUF v3 Writer
// ---------------------------------------------------------------------------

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
    ArrF32(Vec<f32>),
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
        KvVal::ArrF32(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&6u32.to_le_bytes());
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
// Valid GGML Block Generators (Finite Scales, Exact Block Layouts)
// ---------------------------------------------------------------------------

fn gen_f32(rng: &mut Rng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        out.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
    }
    out
}

fn gen_f16(rng: &mut Rng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let v = rng.next_f32(scale) + bias;
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

fn gen_bf16(rng: &mut Rng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let v = rng.next_f32(scale) + bias;
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn gen_q8_0(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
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

fn gen_q5_k(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 176);
    let d_bits = f32_to_f16_bits(scale / 32.0).to_le_bytes();
    let dmin_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        out.extend_from_slice(&dmin_bits);
        for _ in 0..12 {
            out.push(((rng.next_u32() & 0x07) + 1) as u8);
        }
        for _ in 0..160 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
    }
    out
}

fn gen_q6_k(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 210);
    let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        // 128 B ql + 64 B qh
        for _ in 0..192 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
        // 16 B signed scales
        for _ in 0..16 {
            let sc = ((rng.next_u32() % 21) as i32 - 10) as i8;
            out.push(sc as u8);
        }
        // 2 B FP16 d
        out.extend_from_slice(&d_bits);
    }
    out
}

fn gen_q4_k(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 144);
    let d_bits = f32_to_f16_bits(scale / 32.0).to_le_bytes();
    let dmin_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        out.extend_from_slice(&dmin_bits);
        for _ in 0..12 {
            out.push(((rng.next_u32() & 0x07) + 1) as u8);
        }
        for _ in 0..128 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
    }
    out
}

fn gen_iq4_xs(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 136);
    let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        let scales_h = (rng.next_u32() & 0xFFFF) as u16;
        out.extend_from_slice(&scales_h.to_le_bytes());
        for _ in 0..4 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
        for _ in 0..128 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
    }
    out
}

fn gen_iq4_nl(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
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

fn gen_iq3_s(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 110);
    let d_bits = f32_to_f16_bits(scale / 32.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        // 64 B qs + 8 B qh + 32 B signs + 4 B scales
        for _ in 0..108 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
    }
    out
}

fn gen_q2_0(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 64, 0);
    let nblk = rows * (cols / 64);
    let mut out = Vec::with_capacity(nblk * 18);
    let d_bits = f32_to_f16_bits(scale / 4.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        for _ in 0..16 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
    }
    out
}

fn gen_iq1_m(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 56);
    let d_bits = f32_to_f16_bits(scale);
    let sc0 = ((d_bits & 0x000F) << 12) | 0x0249;
    let sc1 = ((d_bits & 0x00F0) << 8) | 0x0249;
    let sc2 = ((d_bits & 0x0F00) << 4) | 0x0249;
    let sc3 = (d_bits & 0xF000) | 0x0249;
    for _ in 0..nblk {
        for _ in 0..48 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
        out.extend_from_slice(&sc0.to_le_bytes());
        out.extend_from_slice(&sc1.to_le_bytes());
        out.extend_from_slice(&sc2.to_le_bytes());
        out.extend_from_slice(&sc3.to_le_bytes());
    }
    out
}

fn gen_iq3_xxs(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 98);
    let d_bits = f32_to_f16_bits(scale / 32.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        // 64 B qs + 32 B scales_and_signs
        for _ in 0..96 {
            out.push((rng.next_u32() & 0xFF) as u8);
        }
    }
    out
}

fn gen_matrix(rng: &mut Rng, ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    match ty {
        GgmlType::F32 => gen_f32(rng, rows * cols, scale, 0.0),
        GgmlType::F16 => gen_f16(rng, rows * cols, scale, 0.0),
        GgmlType::Bf16 => gen_bf16(rng, rows * cols, scale, 0.0),
        GgmlType::Q8_0 => gen_q8_0(rng, rows, cols, scale),
        GgmlType::Q5_K => gen_q5_k(rng, rows, cols, scale),
        GgmlType::Q6_K => gen_q6_k(rng, rows, cols, scale),
        GgmlType::Q4_K => gen_q4_k(rng, rows, cols, scale),
        GgmlType::Iq4Xs => gen_iq4_xs(rng, rows, cols, scale),
        GgmlType::Iq4Nl => gen_iq4_nl(rng, rows, cols, scale),
        GgmlType::Iq3S => gen_iq3_s(rng, rows, cols, scale),
        GgmlType::Q2_0 => gen_q2_0(rng, rows, cols, scale),
        GgmlType::Iq1M => gen_iq1_m(rng, rows, cols, scale),
        GgmlType::Iq3Xxs => gen_iq3_xxs(rng, rows, cols, scale),
        other => panic!("unsupported test generator dtype {other}"),
    }
}

// ---------------------------------------------------------------------------
// Synthetic 2-Shard Split-PLE `qwen4exp` + `qwen3vl_merger` `mmproj` Fixture
// ---------------------------------------------------------------------------

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie_qwen4_gguf_parity_{tag}_{}_{id}",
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

const SYNTH_HIDDEN: usize = 256;
const SYNTH_VOCAB: usize = 256;
const SYNTH_LAYERS: usize = 4;
const SYNTH_HC_COUNT: usize = 4;
const SYNTH_HC_LOWRANK: usize = 256;
const SYNTH_MOE_INTER: usize = 640; // Exact Qwen3.8-Flash-Next K = 640!
const SYNTH_SHARED_INTER: usize = 256;
const SYNTH_NUM_EXPERTS: usize = 16;
const SYNTH_TOP_K: usize = 10; // Exact Qwen3.8-Flash-Next top_k = 10!
const SYNTH_PLE_HEAD_DIM: usize = 32;
const SYNTH_PLE_HEADS_PER_NGRAM: usize = 4; // 8 heads total -> ple_embed_dim = 256
const SYNTH_PLE_IMAGE_TOKEN_ID: u32 = 250;
const SYNTH_PLE_EOS_TOKEN_ID: u32 = 249;
const SYNTH_TOKENIZER_EOS_TOKEN_ID: u32 = 248;

struct SyntheticGgufFixture {
    _dir: TempDir,
    shard1_path: PathBuf,
    shard2_ple_path: PathBuf,
    mmproj_path: PathBuf,
    ple_total_rows: usize,
}

impl SyntheticGgufFixture {
    fn dir(&self) -> &Path {
        self._dir.path()
    }
}

fn build_synthetic_qwen4exp_fixture(
    tag: &str,
    with_mmproj: bool,
    corrupt_positive_ssm_a: bool,
) -> SyntheticGgufFixture {
    build_synthetic_qwen4exp_fixture_with_extras(
        tag,
        with_mmproj,
        corrupt_positive_ssm_a,
        Vec::new(),
        None,
    )
}

fn build_synthetic_qwen4exp_fixture_with_extras(
    tag: &str,
    with_mmproj: bool,
    corrupt_positive_ssm_a: bool,
    extra_backbone_tensors: Vec<TensorEntry>,
    transpose_tensor_name: Option<&str>,
) -> SyntheticGgufFixture {
    let dir = TempDir::new(tag);
    let mut rng = Rng::new(0x0004_E8A7_2026);

    let h = SYNTH_HIDDEN;
    let hc = SYNTH_HC_COUNT;
    let hc_dim = hc * h; // 1024
    let hc_lr = SYNTH_HC_LOWRANK; // 256
    let vocab = SYNTH_VOCAB;
    let moe_inter = SYNTH_MOE_INTER; // 640
    let shared_inter = SYNTH_SHARED_INTER; // 256
    let num_experts = SYNTH_NUM_EXPERTS; // 16

    // GDN geometry: 2 key heads * 64 = 128, 4 value heads * 64 = 256 -> conv_dim = 512.
    let gdn_k_heads = 2usize;
    let gdn_v_heads = 4usize;
    let gdn_head_dim = 64usize;
    let gdn_val_dim = gdn_v_heads * gdn_head_dim; // 256
    let gdn_conv_dim = 2 * gdn_k_heads * gdn_head_dim + gdn_val_dim; // 512
    let gdn_conv_k = 4usize;

    // QSA geometry: 4 Q heads, 2 KV heads, hd = 64, rotary_dim = 32, indexer 2 heads * 32.
    let qsa_nq = 4usize;
    let qsa_nkv = 2usize;
    let qsa_hd = 64usize;
    let idx_nh = 2usize;
    let idx_hd = 32usize;

    // PLE geometry: layer 1, ngram_size = 3, 4 heads/ngram = 8 heads, head_dim = 32 -> embed_dim = 256.
    let ple_head_vocab_sizes: Vec<u64> = vec![31, 37, 41, 43, 47, 53, 59, 61];
    let mut ple_head_offsets = Vec::with_capacity(ple_head_vocab_sizes.len());
    let mut acc = 0u64;
    for &sz in &ple_head_vocab_sizes {
        ple_head_offsets.push(acc);
        acc += sz;
    }
    let ple_total_rows = acc as usize; // 372
    let ple_embed_dim = ple_head_vocab_sizes.len() * SYNTH_PLE_HEAD_DIM; // 256
    let ple_conv_k = 4usize;

    let mut tensors: Vec<TensorEntry> = Vec::new();
    fn push_2d(
        tensors: &mut Vec<TensorEntry>,
        rng: &mut Rng,
        name: String,
        ty: GgmlType,
        out_f: usize,
        in_f: usize,
        scale: f32,
    ) {
        let data = gen_matrix(rng, ty, out_f, in_f, scale);
        tensors.push(TensorEntry {
            name,
            dims: vec![in_f as u64, out_f as u64],
            ggml_type: ty,
            data,
        });
    }

    // Embeddings & LM head (Q6_K & Q4_K)
    push_2d(
        &mut tensors,
        &mut rng,
        "token_embd.weight".to_owned(),
        GgmlType::Q6_K,
        vocab,
        h,
        0.15,
    );
    push_2d(
        &mut tensors,
        &mut rng,
        "output.weight".to_owned(),
        GgmlType::Q4_K,
        vocab,
        h,
        0.10,
    );

    // Final HC (`MixOnly`, one-centered norm around 1.0)
    tensors.push(TensorEntry {
        name: "output_hc_norm.weight".to_owned(),
        dims: vec![h as u64, hc as u64],
        ggml_type: GgmlType::F32,
        data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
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
        GgmlType::F16,
        hc_dim,
        hc_lr,
        0.04,
    );

    // Per-layer weights across 4 layers: L0 GDN, L1 GDN+PLE, L2 GDN, L3 QSA
    for layer_idx in 0..SYNTH_LAYERS {
        // HC attn + ffn (mix merged `down_inject` and separate `down` + `inject`, F32 & F16)
        for slot in ["hc_attn", "hc_ffn"] {
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.{slot}_norm.weight"),
                dims: vec![h as u64, hc as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
            });
            let up_ty = if layer_idx % 2 == 0 {
                GgmlType::F16
            } else {
                GgmlType::F32
            };
            push_2d(
                &mut tensors,
                &mut rng,
                format!("blk.{layer_idx}.{slot}_up.weight"),
                up_ty,
                hc_dim,
                hc_lr,
                0.03,
            );
            if layer_idx == 1 {
                // Separate `down` + `inject`
                push_2d(
                    &mut tensors,
                    &mut rng,
                    format!("blk.{layer_idx}.{slot}_down.weight"),
                    GgmlType::F32,
                    hc_lr,
                    hc_dim,
                    0.03,
                );
                push_2d(
                    &mut tensors,
                    &mut rng,
                    format!("blk.{layer_idx}.{slot}_inject.weight"),
                    GgmlType::F16,
                    hc,
                    hc_dim,
                    0.03,
                );
            } else {
                // Folded `down_inject` (`[hc_lr + hc, hc_dim]`)
                let di_ty = if layer_idx == 2 {
                    GgmlType::F16
                } else {
                    GgmlType::F32
                };
                push_2d(
                    &mut tensors,
                    &mut rng,
                    format!("blk.{layer_idx}.{slot}_down_inject.weight"),
                    di_ty,
                    hc_lr + hc,
                    hc_dim,
                    0.03,
                );
            }
        }

        // Layer-1 PLE (`blk.1.ple_*`, with `F16` `ple_conv1d.weight`)
        if layer_idx == 1 {
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.1.ple_key.weight".to_owned(),
                GgmlType::Iq4Xs,
                hc_dim,
                ple_embed_dim,
                0.08,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.1.ple_value.weight".to_owned(),
                GgmlType::Iq4Nl,
                h,
                ple_embed_dim,
                0.08,
            );
            for nname in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                tensors.push(TensorEntry {
                    name: format!("blk.1.{nname}.weight"),
                    dims: vec![h as u64, hc as u64],
                    ggml_type: GgmlType::F32,
                    data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
                });
            }
            // Deliberately store `ple_conv1d.weight` in `F16` (`{kernel, 1, hc_dim}`), matching real GGUF!
            tensors.push(TensorEntry {
                name: "blk.1.ple_conv1d.weight".to_owned(),
                dims: vec![ple_conv_k as u64, 1, hc_dim as u64],
                ggml_type: GgmlType::F16,
                data: gen_f16(&mut rng, hc_dim * ple_conv_k, 0.12, 0.0),
            });
        }

        // Attention / GDN block
        if layer_idx < 3 {
            // GDN layers 0, 1, 2
            match layer_idx {
                0 => {
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.0.attn_qkv_gate.weight".to_owned(),
                        GgmlType::Q8_0,
                        gdn_conv_dim + gdn_val_dim,
                        h,
                        0.06,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.0.ssm_beta_alpha.weight".to_owned(),
                        GgmlType::F16,
                        2 * gdn_v_heads,
                        h,
                        0.05,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.0.ssm_out.weight".to_owned(),
                        GgmlType::Q5_K,
                        h,
                        gdn_val_dim,
                        0.06,
                    );
                }
                1 => {
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.1.attn_qkv.weight".to_owned(),
                        GgmlType::Iq4Nl,
                        gdn_conv_dim,
                        h,
                        0.06,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.1.attn_gate.weight".to_owned(),
                        GgmlType::Iq3S,
                        gdn_val_dim,
                        h,
                        0.06,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.1.ssm_beta.weight".to_owned(),
                        GgmlType::F32,
                        gdn_v_heads,
                        h,
                        0.05,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.1.ssm_alpha.weight".to_owned(),
                        GgmlType::F16,
                        gdn_v_heads,
                        h,
                        0.05,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.1.ssm_out.weight".to_owned(),
                        GgmlType::Q2_0,
                        h,
                        gdn_val_dim,
                        0.06,
                    );
                }
                _ => {
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.2.attn_qkv_gate.weight".to_owned(),
                        GgmlType::Q4_K,
                        gdn_conv_dim + gdn_val_dim,
                        h,
                        0.06,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.2.ssm_beta_alpha.weight".to_owned(),
                        GgmlType::F32,
                        2 * gdn_v_heads,
                        h,
                        0.05,
                    );
                    push_2d(
                        &mut tensors,
                        &mut rng,
                        "blk.2.ssm_out.weight".to_owned(),
                        GgmlType::Iq4Xs,
                        h,
                        gdn_val_dim,
                        0.06,
                    );
                }
            }

            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ssm_conv1d.weight"),
                dims: vec![gdn_conv_k as u64, gdn_conv_dim as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, gdn_conv_dim * gdn_conv_k, 0.1, 0.0),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ssm_dt.bias"),
                dims: vec![gdn_v_heads as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, gdn_v_heads, 0.2, 0.0),
            });

            // `blk.{l}.ssm_a` (no `.weight` suffix!): strictly negative `-exp(A_log)`!
            let mut ssm_a_bytes = Vec::with_capacity(gdn_v_heads * 4);
            for hi in 0..gdn_v_heads {
                let val = if corrupt_positive_ssm_a && layer_idx == 0 && hi == 1 {
                    0.25f32 // Invalid positive value for negative-control test
                } else {
                    -(0.25f32 + 0.35f32 * (hi as f32))
                };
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
                data: gen_f32(&mut rng, gdn_head_dim, 0.05, 1.0),
            });
        } else {
            // Layer 3: QSA full attention + indexer
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.3.attn_q.weight".to_owned(),
                GgmlType::Q6_K,
                2 * qsa_nq * qsa_hd,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.3.attn_k.weight".to_owned(),
                GgmlType::Q8_0,
                qsa_nkv * qsa_hd,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.3.attn_v.weight".to_owned(),
                GgmlType::Q5_K,
                qsa_nkv * qsa_hd,
                h,
                0.06,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.3.attn_output.weight".to_owned(),
                GgmlType::Q4_K,
                h,
                qsa_nq * qsa_hd,
                0.06,
            );
            tensors.push(TensorEntry {
                name: "blk.3.attn_q_norm.weight".to_owned(),
                dims: vec![qsa_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, qsa_hd, 0.05, 1.0),
            });
            tensors.push(TensorEntry {
                name: "blk.3.attn_k_norm.weight".to_owned(),
                dims: vec![qsa_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, qsa_hd, 0.05, 1.0),
            });
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.3.indexer.q_proj.weight".to_owned(),
                GgmlType::F32,
                idx_nh * idx_hd,
                h,
                0.05,
            );
            push_2d(
                &mut tensors,
                &mut rng,
                "blk.3.indexer.k_proj.weight".to_owned(),
                GgmlType::F16,
                idx_hd,
                h,
                0.05,
            );
            tensors.push(TensorEntry {
                name: "blk.3.indexer.q_norm.weight".to_owned(),
                dims: vec![idx_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, idx_hd, 0.05, 1.0),
            });
            tensors.push(TensorEntry {
                name: "blk.3.indexer.k_norm.weight".to_owned(),
                dims: vec![idx_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, idx_hd, 0.05, 1.0),
            });
        }

        // MoE routers (`F32` / `F16` lossless), shared expert, and mixed-precision routed experts
        let router_ty = if layer_idx % 2 == 0 {
            GgmlType::F32
        } else {
            GgmlType::F16
        };
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_gate_inp.weight"),
            router_ty,
            num_experts,
            h,
            0.20,
        );
        // 1D `[h]` shared expert gate (matches `qwen4exp.cpp`: `{ n_embd }`)
        let shexp_gate_ty = if layer_idx % 2 == 0 {
            GgmlType::F16
        } else {
            GgmlType::F32
        };
        tensors.push(TensorEntry {
            name: format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
            dims: vec![h as u64],
            ggml_type: shexp_gate_ty,
            data: gen_matrix(&mut rng, shexp_gate_ty, 1, h, 0.08),
        });

        let (sh_g_ty, sh_u_ty, sh_d_ty) = match layer_idx {
            0 => (GgmlType::Q6_K, GgmlType::Q4_K, GgmlType::Iq4Xs),
            1 => (GgmlType::Q8_0, GgmlType::Q5_K, GgmlType::Iq3S),
            2 => (GgmlType::Q2_0, GgmlType::Iq4Nl, GgmlType::Q6_K),
            _ => (GgmlType::Iq4Xs, GgmlType::Q8_0, GgmlType::Q5_K),
        };
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_gate_shexp.weight"),
            sh_g_ty,
            shared_inter,
            h,
            0.05,
        );
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_up_shexp.weight"),
            sh_u_ty,
            shared_inter,
            h,
            0.05,
        );
        push_2d(
            &mut tensors,
            &mut rng,
            format!("blk.{layer_idx}.ffn_down_shexp.weight"),
            sh_d_ty,
            h,
            shared_inter,
            0.05,
        );

        // Routed MoE (`K = 640`): mix IQ1_M / IQ3_XXS / IQ3_S / IQ4_XS `gate_up` × IQ4_NL / Q2_0 `down`
        let (gu_ty, down_ty, separate_gu) = match layer_idx {
            0 => (GgmlType::Iq1M, GgmlType::Iq4Nl, false),
            1 => (GgmlType::Iq3Xxs, GgmlType::Q2_0, true),
            2 => (GgmlType::Iq3S, GgmlType::Iq4Nl, false),
            _ => (GgmlType::Iq4Xs, GgmlType::Q2_0, false),
        };
        if separate_gu {
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                dims: vec![h as u64, moe_inter as u64, num_experts as u64],
                ggml_type: gu_ty,
                data: gen_matrix(&mut rng, gu_ty, num_experts * moe_inter, h, 0.04),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_up_exps.weight"),
                dims: vec![h as u64, moe_inter as u64, num_experts as u64],
                ggml_type: gu_ty,
                data: gen_matrix(&mut rng, gu_ty, num_experts * moe_inter, h, 0.04),
            });
        } else {
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_gate_up_exps.weight"),
                dims: vec![h as u64, (2 * moe_inter) as u64, num_experts as u64],
                ggml_type: gu_ty,
                data: gen_matrix(&mut rng, gu_ty, num_experts * 2 * moe_inter, h, 0.04),
            });
        }
        tensors.push(TensorEntry {
            name: format!("blk.{layer_idx}.ffn_down_exps.weight"),
            dims: vec![moe_inter as u64, h as u64, num_experts as u64],
            ggml_type: down_ty,
            data: gen_matrix(&mut rng, down_ty, num_experts * h, moe_inter, 0.04),
        });
    }

    if let Some(target_name) = transpose_tensor_name {
        let entry = tensors
            .iter_mut()
            .find(|t| t.name == target_name)
            .unwrap_or_else(|| panic!("missing tensor {target_name} to transpose"));
        entry.dims.reverse();
    }
    tensors.extend(extra_backbone_tensors);

    let total_split_tensors = (tensors.len() + 1) as u32; // +1 for Shard 2 PLE tensor

    let shard1_kvs: Vec<(&str, KvVal)> = vec![
        ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
        ("split.no", KvVal::U16(0)),
        ("split.count", KvVal::U16(2)),
        ("split.tensors.count", KvVal::U32(total_split_tensors)),
        ("qwen4exp.embedding_length", KvVal::U32(h as u32)),
        ("qwen4exp.block_count", KvVal::U32(SYNTH_LAYERS as u32)),
        ("qwen4exp.context_length", KvVal::U32(512)),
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
        ("qwen4exp.full_attention_interval", KvVal::U32(4)),
        (
            "qwen4exp.attention.recurrent_layers",
            KvVal::ArrBool(vec![true, true, true, false]),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            KvVal::ArrU32(vec![0, 0, 0, 4]),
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
        ("qwen4exp.expert_used_count", KvVal::U32(SYNTH_TOP_K as u32)),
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
            KvVal::U32(SYNTH_PLE_HEADS_PER_NGRAM as u32),
        ),
        ("qwen4exp.ple.conv_kernel", KvVal::U32(ple_conv_k as u32)),
        (
            "qwen4exp.embedding_length_per_layer_input",
            KvVal::U32(SYNTH_PLE_HEAD_DIM as u32),
        ),
        (
            "qwen4exp.ple.eos_token_id",
            KvVal::U32(SYNTH_PLE_EOS_TOKEN_ID),
        ),
        (
            "qwen4exp.ple.image_token_id",
            KvVal::U32(SYNTH_PLE_IMAGE_TOKEN_ID),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            KvVal::U32(SYNTH_TOKENIZER_EOS_TOKEN_ID),
        ),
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

    let shard1_path = dir.path().join("qwen4exp-synth-00001-of-00002.gguf");
    write_gguf_file(&shard1_path, &shard1_kvs, &tensors);

    // Shard 2: standalone `IQ4_NL` PLE table (`per_layer_token_embd.weight` ONLY)
    let ple_data = gen_iq4_nl(&mut rng, ple_total_rows, SYNTH_PLE_HEAD_DIM, 0.35);
    assert_eq!(
        ple_data.len(),
        ple_total_rows * iq4_nl_row_bytes(SYNTH_PLE_HEAD_DIM).unwrap()
    );
    let shard2_kvs: Vec<(&str, KvVal)> = vec![
        ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
        ("split.no", KvVal::U16(1)),
        ("split.count", KvVal::U16(2)),
        ("split.tensors.count", KvVal::U32(total_split_tensors)),
    ];
    let shard2_tensors = vec![TensorEntry {
        name: PLE_TENSOR_NAME.to_owned(),
        dims: vec![SYNTH_PLE_HEAD_DIM as u64, ple_total_rows as u64],
        ggml_type: GgmlType::Iq4Nl,
        data: ple_data,
    }];
    let shard2_ple_path = dir.path().join("qwen4exp-synth-00002-of-00002.gguf");
    write_gguf_file(&shard2_ple_path, &shard2_kvs, &shard2_tensors);

    // Optional auto-discovered `qwen3vl_merger` `mmproj` GGUF
    let mmproj_path = dir.path().join("mmproj-qwen4exp-synth-BF16.gguf");
    if with_mmproj {
        write_synthetic_mmproj(&mmproj_path, &mut rng, h);
    }

    SyntheticGgufFixture {
        _dir: dir,
        shard1_path,
        shard2_ple_path,
        mmproj_path,
        ple_total_rows,
    }
}

fn write_synthetic_mmproj(path: &Path, rng: &mut Rng, out_hidden: usize) {
    let vh = 64usize;
    let vinter = 128usize;
    let vdepth = 2usize;
    let vheads = 4usize;
    let patch_size = 2usize;
    let spatial_merge = 2usize;
    let num_pos = 16usize; // 4x4 grid
    let merge_w = spatial_merge * spatial_merge * vh; // 256
    let image_size = (4 * patch_size) as u32;

    let mut tensors: Vec<TensorEntry> = vec![
        TensorEntry {
            name: "v.patch_embd.weight".to_owned(),
            dims: vec![patch_size as u64, patch_size as u64, 3, vh as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(rng, vh * 3 * patch_size * patch_size, 0.1, 0.0),
        },
        TensorEntry {
            name: "v.patch_embd.weight.1".to_owned(),
            dims: vec![patch_size as u64, patch_size as u64, 3, vh as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(rng, vh * 3 * patch_size * patch_size, 0.1, 0.0),
        },
        TensorEntry {
            name: "v.patch_embd.bias".to_owned(),
            dims: vec![vh as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vh, 0.05, 0.0),
        },
        TensorEntry {
            name: "v.position_embd.weight".to_owned(),
            dims: vec![vh as u64, num_pos as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, num_pos * vh, 0.05, 0.0),
        },
    ];

    for i in 0..vdepth {
        let p = format!("v.blk.{i}");
        tensors.push(TensorEntry {
            name: format!("{p}.ln1.weight"),
            dims: vec![vh as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vh, 0.05, 1.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.ln1.bias"),
            dims: vec![vh as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vh, 0.02, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.attn_qkv.weight"),
            dims: vec![vh as u64, (3 * vh) as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(rng, 3 * vh * vh, 0.06, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.attn_qkv.bias"),
            dims: vec![(3 * vh) as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, 3 * vh, 0.02, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.attn_out.weight"),
            dims: vec![vh as u64, vh as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(rng, vh * vh, 0.06, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.attn_out.bias"),
            dims: vec![vh as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vh, 0.02, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.ln2.weight"),
            dims: vec![vh as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vh, 0.05, 1.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.ln2.bias"),
            dims: vec![vh as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vh, 0.02, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.ffn_up.weight"),
            dims: vec![vh as u64, vinter as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(rng, vinter * vh, 0.06, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.ffn_up.bias"),
            dims: vec![vinter as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vinter, 0.02, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.ffn_down.weight"),
            dims: vec![vinter as u64, vh as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(rng, vh * vinter, 0.06, 0.0),
        });
        tensors.push(TensorEntry {
            name: format!("{p}.ffn_down.bias"),
            dims: vec![vh as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(rng, vh, 0.02, 0.0),
        });
    }

    tensors.push(TensorEntry {
        name: "v.post_ln.weight".to_owned(),
        dims: vec![vh as u64],
        ggml_type: GgmlType::F32,
        data: gen_f32(rng, vh, 0.05, 1.0),
    });
    tensors.push(TensorEntry {
        name: "v.post_ln.bias".to_owned(),
        dims: vec![vh as u64],
        ggml_type: GgmlType::F32,
        data: gen_f32(rng, vh, 0.02, 0.0),
    });
    tensors.push(TensorEntry {
        name: "mm.0.weight".to_owned(),
        dims: vec![merge_w as u64, merge_w as u64],
        ggml_type: GgmlType::Bf16,
        data: gen_bf16(rng, merge_w * merge_w, 0.05, 0.0),
    });
    tensors.push(TensorEntry {
        name: "mm.0.bias".to_owned(),
        dims: vec![merge_w as u64],
        ggml_type: GgmlType::F32,
        data: gen_f32(rng, merge_w, 0.02, 0.0),
    });
    tensors.push(TensorEntry {
        name: "mm.2.weight".to_owned(),
        dims: vec![merge_w as u64, out_hidden as u64],
        ggml_type: GgmlType::Bf16,
        data: gen_bf16(rng, out_hidden * merge_w, 0.05, 0.0),
    });
    tensors.push(TensorEntry {
        name: "mm.2.bias".to_owned(),
        dims: vec![out_hidden as u64],
        ggml_type: GgmlType::F32,
        data: gen_f32(rng, out_hidden, 0.02, 0.0),
    });

    let kvs: Vec<(&str, KvVal)> = vec![
        ("general.architecture", KvVal::Str("clip".to_owned())),
        ("general.type", KvVal::Str("mmproj".to_owned())),
        (
            "clip.projector_type",
            KvVal::Str(QWEN3VL_MERGER_PROJECTOR_TYPE.to_owned()),
        ),
        ("clip.has_vision_encoder", KvVal::Bool(true)),
        ("clip.vision.embedding_length", KvVal::U32(vh as u32)),
        ("clip.vision.block_count", KvVal::U32(vdepth as u32)),
        (
            "clip.vision.attention.head_count",
            KvVal::U32(vheads as u32),
        ),
        ("clip.vision.feed_forward_length", KvVal::U32(vinter as u32)),
        ("clip.vision.patch_size", KvVal::U32(patch_size as u32)),
        ("clip.vision.image_size", KvVal::U32(image_size)),
        ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
        ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
        (
            "clip.vision.attention.layer_norm_epsilon",
            KvVal::F32(VISION_NORM_EPS),
        ),
        (
            "clip.vision.spatial_merge_size",
            KvVal::U32(spatial_merge as u32),
        ),
        ("clip.vision.projection_dim", KvVal::U32(out_hidden as u32)),
        (
            "clip.vision.is_deepstack_layers",
            KvVal::ArrBool(vec![false; vdepth]),
        ),
    ];

    write_gguf_file(path, &kvs, &tensors);
}

#[cfg(feature = "device-tests")]
fn argmax(row: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        assert!(v.is_finite(), "non-finite logit at index {i}: {v}");
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[cfg(feature = "device-tests")]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[cfg(feature = "device-tests")]
fn min_row_cosine(a: &[f32], b: &[f32], width: usize) -> f32 {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % width, 0);
    let mut min_cos = 1.0f32;
    for (ra, rb) in a.chunks_exact(width).zip(b.chunks_exact(width)) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let cos = if na == 0.0 && nb == 0.0 {
            1.0
        } else {
            (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32
        };
        min_cos = min_cos.min(cos);
    }
    min_cos
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn gguf_ssm_a_transform_and_negative_controls() {
    let valid = [-0.25f32, -1.0, -std::f32::consts::E, -12.5];
    let a_log = ssm_a_to_a_log(&valid, "blk.0.ssm_a").expect("negative ssm_a converts");
    for (&raw, &al) in valid.iter().zip(a_log.iter()) {
        assert!(((-al.exp()) - raw).abs() < 1e-6);
    }

    for bad in [0.0f32, 0.25, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            ssm_a_to_a_log(&[-0.5, bad], "blk.0.ssm_a").is_err(),
            "ssm_a = {bad:?} must be rejected"
        );
    }

    // Loader-level metadata & PLE validation check (CPU-only, no Metal needed).
    let fx = build_synthetic_qwen4exp_fixture("meta_check", false, false);
    let weights = Qwen4GgufWeights::open(fx.dir()).expect("open 2-shard qwen4exp GGUF");
    assert_eq!(
        weights.norm_weight_centering(),
        NormWeightCentering::OneCentered
    );
    let expected_ple_bytes =
        (fx.ple_total_rows as u64) * (iq4_nl_row_bytes(SYNTH_PLE_HEAD_DIM).unwrap() as u64);
    assert_eq!(weights.ple_disk_bytes(), expected_ple_bytes);
    assert!(weights.gpu_weight_bytes() > 0);

    let summary = weights.collect_ggml_formats().expect("collect formats");
    assert!(summary.has_ple_iq4_nl);
    assert!(summary.has_ggml_linear);
    assert!(summary.has_f32_linear);
    assert_eq!(summary.linear_formats.len(), 8);
    // `token_embd.weight` (Q6_K) AND `output.weight` (Q4_K) must both appear in `embed_formats`
    // so `Qwen4Model::encode_lm_head_gather` compiles the `output.weight` gather kernel too!
    assert_eq!(summary.embed_formats.len(), 2);
    assert!(summary.embed_formats.contains(&GgmlWeightFormat::Q6K));
    assert!(summary.embed_formats.contains(&GgmlWeightFormat::Q4K));
    assert!(summary.moe_formats.len() >= 6);

    // Verify trailing MTP blocks (`blk.{l}.*` where `l >= num_hidden_layers`) are excluded from
    // `gpu_weight_bytes()` and `non_expert_weight_bytes_from_index()`.
    let base_disk_index = weights.build_expert_disk_index().expect("base disk index");
    let base_gpu_bytes = weights.gpu_weight_bytes();
    let base_non_expert_bytes = weights.non_expert_weight_bytes_from_index(&base_disk_index);

    let mtp_fx = build_synthetic_qwen4exp_fixture_with_extras(
        "mtp_exclusion",
        false,
        false,
        vec![
            TensorEntry {
                name: format!("blk.{SYNTH_LAYERS}.ffn_gate_inp.weight"),
                dims: vec![SYNTH_HIDDEN as u64, SYNTH_NUM_EXPERTS as u64],
                ggml_type: GgmlType::F32,
                data: vec![0u8; SYNTH_HIDDEN * SYNTH_NUM_EXPERTS * 4],
            },
            TensorEntry {
                name: format!("blk.{SYNTH_LAYERS}.attn_output.weight"),
                dims: vec![SYNTH_HIDDEN as u64, SYNTH_HIDDEN as u64],
                ggml_type: GgmlType::F32,
                data: vec![0u8; SYNTH_HIDDEN * SYNTH_HIDDEN * 4],
            },
        ],
        None,
    );
    let mtp_weights = Qwen4GgufWeights::open(mtp_fx.dir()).expect("open MTP GGUF");
    let mtp_disk_index = mtp_weights
        .build_expert_disk_index()
        .expect("MTP disk index");
    assert_eq!(
        mtp_weights.gpu_weight_bytes(),
        base_gpu_bytes,
        "trailing MTP block blk.{SYNTH_LAYERS}.* must not inflate gpu_weight_bytes"
    );
    assert_eq!(
        mtp_weights.non_expert_weight_bytes_from_index(&mtp_disk_index),
        base_non_expert_bytes,
        "trailing MTP block blk.{SYNTH_LAYERS}.* must not inflate StreamedPread non_expert_weight_bytes"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn gguf_rejects_transposed_conv1d_and_grouped_norm_dims() {
    for (tag, bad_name) in [
        ("bad_ssm_conv_dims", "blk.0.ssm_conv1d.weight"),
        ("bad_ple_conv_dims", "blk.1.ple_conv1d.weight"),
        ("bad_hc_norm_dims", "blk.0.hc_attn_norm.weight"),
    ] {
        let fx = build_synthetic_qwen4exp_fixture_with_extras(
            tag,
            false,
            false,
            Vec::new(),
            Some(bad_name),
        );
        let err = Qwen4Model::open_gguf(
            fx.dir(),
            Qwen4RuntimeOptions::default()
                .with_kv_format(KvFormat::Fp32)
                .with_load_vision(false),
        )
        .expect_err("transposed conv1d/norm tensor dims must fail model open");
        let msg = err.to_string();
        assert!(
            msg.contains(bad_name) && msg.to_lowercase().contains("shape"),
            "expected shape mismatch mentioning {bad_name}, got: {msg}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn gguf_rejects_non_negative_ssm_a_at_model_open() {
    let fx = build_synthetic_qwen4exp_fixture("bad_ssm_a", false, true);
    let err = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false),
    )
    .expect_err("positive blk.0.ssm_a must fail model open");
    let msg = err.to_string();
    assert!(
        msg.contains("ssm_a"),
        "expected error mentioning ssm_a, got: {msg}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn gguf_split_ple_loader_vision_substitution_and_host_cache() {
    let fx = build_synthetic_qwen4exp_fixture("split_ple_vision", true, false);

    // 1. Open via directory (auto-discovers Shard 1, Shard 2 PLE, and `mmproj`!)
    let mut model = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident)
            .with_ple_host_cache_bytes(1024 * 1024)
            .with_ple_pread_threads(2),
    )
    .expect("open 2-shard qwen4exp GGUF with mmproj");

    assert!(model.is_gguf());
    // CRITICAL: Shard 2 (`per_layer_token_embd.weight`) MUST NOT be mapped into GPU UMA!
    assert_eq!(
        model.gguf_shard_buffer_count(),
        1,
        "only backbone Shard 1 may be GPU-mapped; PLE Shard 2 must stay NVMe-only"
    );
    assert_eq!(
        model.resident_bytes().ple_disk_bytes,
        (fx.ple_total_rows as u64) * (iq4_nl_row_bytes(SYNTH_PLE_HEAD_DIM).unwrap() as u64)
    );
    assert!(model.vision().is_some(), "mmproj must auto-discover");
    let vision_bytes = model.vision().unwrap().resident_weight_bytes() as u64;
    assert!(
        vision_bytes > 0,
        "mmproj vision tower must report non-zero resident_weight_bytes"
    );
    let no_vision_model = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open 2-shard qwen4exp GGUF without vision");
    assert_eq!(
        model.resident_bytes().gpu_weight_bytes,
        no_vision_model.resident_bytes().gpu_weight_bytes + vision_bytes,
        "mmproj resident_weight_bytes must be included in model.resident_bytes().gpu_weight_bytes"
    );

    // Verify `encode_lm_head_gather` on mismatched `token_embd.weight` (Q6_K) vs
    // `output.weight` (Q4_K) formats compiles and executes without `GpuError::MissingKernel`.
    {
        let gather_ids: [u32; 4] = [0, 7, 42, 127];
        let tok_bytes: Vec<u8> = gather_ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let tok_buf = model
            .device()
            .buffer_from_bytes(&tok_bytes)
            .expect("upload gather token ids");
        let out_buf = model
            .device()
            .buffer(gather_ids.len() * SYNTH_HIDDEN * std::mem::size_of::<f32>())
            .expect("alloc gather output");
        let enc = model.device().encode().expect("create gather encoder");
        model
            .encode_lm_head_gather(&enc, &tok_buf, &out_buf, gather_ids.len())
            .expect("encode_lm_head_gather must succeed for mismatched Q4_K output.weight");
        enc.finish().expect("finish gather encoder");
        let raw = out_buf.read_bytes();
        let (chunks, rem) = raw.as_chunks::<4>();
        assert!(rem.is_empty());
        let gathered: Vec<f32> = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();
        assert!(
            gathered.iter().all(|v| v.is_finite()),
            "gathered Q4_K lm_head rows must be finite"
        );
        let row0 = &gathered[0..SYNTH_HIDDEN];
        let row1 = &gathered[SYNTH_HIDDEN..2 * SYNTH_HIDDEN];
        assert!(
            row0.iter().map(|v| v.abs()).fold(0.0f32, f32::max) > 1e-4,
            "gathered Q4_K lm_head row 0 must be non-zero"
        );
        assert!(
            max_abs_diff(row0, row1) > 1e-4,
            "distinct gathered Q4_K lm_head rows must differ"
        );
    }

    assert!(
        model.ple_host_cache_budget_bytes() > 0
            && model.ple_host_cache_budget_bytes() <= 1024 * 1024
    );
    assert_eq!(model.ple_host_cache_resident_bytes(), 0);

    // 2. Encode a 1x4x4 synthetic image -> 4 merged vision tokens (`[4, 256]`)
    let grids = [VisionGrid::new(1, 4, 4, 2).unwrap()];
    let patch_dim = model.vision().unwrap().config().patch_dim().unwrap();
    let mut rng = Rng::new(0xBEEF_1234);
    let patches: Vec<f32> = (0..grids[0].patch_rows() * patch_dim)
        .map(|_| rng.next_f32(0.5))
        .collect();
    let vis_embeds = model
        .encode_vision_patches(&patches, &grids)
        .expect("encode mmproj patches");
    assert_eq!(vis_embeds.len(), 4 * SYNTH_HIDDEN);

    // 3. Prove `ple.image_token_id` substitution across the full 9-token dilated conv1d tail!
    // Vision tokens occupy positions 2..6; trailing positions 6..18 span >= 9 tokens (`(4-1)*3 = 9`).
    let mut prompt_a: Vec<u32> = vec![
        10, 11, // prefix text
        7, 13, 19, 23, // arbitrary placeholder IDs at vision positions 2..6
        30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, // 12 trailing text tokens
    ];
    let mut prompt_b = prompt_a.clone();
    prompt_b[2..6].copy_from_slice(&[99, 101, 103, 107]);
    let mut prompt_c = prompt_a.clone();
    prompt_c[2..6].fill(SYNTH_PLE_IMAGE_TOKEN_ID);

    let vis_positions: [usize; 4] = [2, 3, 4, 5];
    let vision_inj = VisionInjection {
        token_indices: &vis_positions,
        embeddings: &vis_embeds,
    };

    let mut sess_a = model.create_session(64).unwrap();
    let logits_a = model
        .forward_prefill(&mut sess_a, &prompt_a, None, Some(vision_inj))
        .expect("multimodal prefill A");

    let mut sess_b = model.create_session(64).unwrap();
    let logits_b = model
        .forward_prefill(&mut sess_b, &prompt_b, None, Some(vision_inj))
        .expect("multimodal prefill B");

    let mut sess_c = model.create_session(64).unwrap();
    let logits_c = model
        .forward_prefill(&mut sess_c, &prompt_c, None, Some(vision_inj))
        .expect("multimodal prefill C");

    let diff_ab = max_abs_diff(&logits_a, &logits_b);
    let diff_ac = max_abs_diff(&logits_a, &logits_c);
    assert!(
        diff_ab < 1e-6 && diff_ac < 1e-6,
        "vision PLE substitution must make logits invariant to placeholder token IDs across all 9 trailing conv1d tokens: diff_ab={diff_ab}, diff_ac={diff_ac}"
    );

    // Negative control: mutating a non-vision text token MUST change logits!
    prompt_a[1] = 200;
    let mut sess_neg = model.create_session(64).unwrap();
    let logits_neg = model
        .forward_prefill(&mut sess_neg, &prompt_a, None, Some(vision_inj))
        .expect("negative-control prefill");
    let diff_neg = max_abs_diff(&logits_a, &logits_neg);
    assert!(
        diff_neg > 1e-4,
        "mutating a non-vision token must change logits (diff_neg={diff_neg})"
    );

    // 4. Verify PLE host Clock-LRU cache accounting & pressure shedding helpers
    let resident_before = model.ple_host_cache_resident_bytes();
    assert!(
        resident_before > 0 && resident_before <= model.ple_host_cache_budget_bytes(),
        "expected populated PLE host cache, got resident={resident_before}"
    );
    let freed = model.shed_ple_host_cache_bytes(usize::MAX);
    assert!(freed >= resident_before);
    assert_eq!(model.ple_host_cache_resident_bytes(), 0);

    // Follow-up decode repopulates PLE host cache, then `clear_ple_host_cache` empties it.
    let _dec = model.forward_decode(&mut sess_a, 42, None).unwrap();
    assert!(model.ple_host_cache_resident_bytes() > 0);
    model.clear_ple_host_cache();
    assert_eq!(model.ple_host_cache_resident_bytes(), 0);

    // 5. Verify explicit `--ple` auxiliary override when Shard 2 is moved to an external path!
    let ext_dir = TempDir::new("ext_ple");
    let ext_ple = ext_dir.path().join("external-ple-iq4nl.gguf");
    fs::rename(&fx.shard2_ple_path, &ext_ple).expect("move shard2 PLE to external path");
    let ext_model = Qwen4Model::open_gguf_with_auxiliary(
        &fx.shard1_path,
        &[ext_ple],
        Some(&fx.mmproj_path),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open Shard 1 with explicit --ple auxiliary shard");
    assert_eq!(ext_model.gguf_shard_buffer_count(), 1);
    assert_eq!(
        ext_model.resident_bytes().ple_disk_bytes,
        model.resident_bytes().ple_disk_bytes
    );
    assert!(ext_model.vision().is_some());
}

#[cfg(feature = "device-tests")]
#[test]
fn gguf_apple8_w_tiled_prefill_parity() {
    let fx = build_synthetic_qwen4exp_fixture("w_tiled_parity", false, false);

    let mut default_model = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open default GGUF model");

    let mut tiled_model = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident)
            .with_force_ggml_w_tiled(true),
    )
    .expect("open forced w_tiled GGUF model");

    if default_model.device().supports_ggml_linear_tensor() {
        assert!(
            !default_model.has_ggml_w_tiled_scratch(),
            "Apple10+ must skip w_tiled scratch by default"
        );
    }
    assert!(
        tiled_model.has_ggml_w_tiled_scratch(),
        "force_ggml_w_tiled must allocate shared w_tiled scratch"
    );

    // M = 324 >= GGML_TILED_DEQUANT_MIN_ROWS (320) to trigger Apple8 tiled dequant + F16 Steel GEMM!
    let prompt_324: Vec<u32> = (0..324).map(|i| ((i * 13 + 5) % 240) as u32).collect();

    let mut sess_def = default_model.create_session(384).unwrap();
    let logits_def = default_model
        .forward_prefill(&mut sess_def, &prompt_324, None, None)
        .expect("default prefill M=324");

    let mut sess_tiled = tiled_model.create_session(384).unwrap();
    let logits_tiled = tiled_model
        .forward_prefill(&mut sess_tiled, &prompt_324, None, None)
        .expect("w_tiled prefill M=324");

    // Compare Apple10 Metal 4 TensorOps (`default_model`) against the Apple8 `w_tiled`
    // FP16-dequant + `f16_matmul_mma_tiled` path (`tiled_model`) across all 324 rows.
    // Two distinct hardware matrix engines can differ by ~1e-3 FMA rounding and at most
    // an isolated near-tied discrete top-k boundary row; greedy argmax must match 100.0%.
    let mut high_cos_rows = 0usize;
    for row in 0..prompt_324.len() {
        let a = &logits_def[row * SYNTH_VOCAB..(row + 1) * SYNTH_VOCAB];
        let b = &logits_tiled[row * SYNTH_VOCAB..(row + 1) * SYNTH_VOCAB];
        assert_eq!(
            argmax(a),
            argmax(b),
            "w_tiled M=324 greedy argmax mismatch at row {row}"
        );
        if min_row_cosine(a, b, SYNTH_VOCAB) >= 0.9999 {
            high_cos_rows += 1;
        }
    }
    assert!(
        high_cos_rows >= prompt_324.len() - 2,
        "w_tiled M=324 expected >= {} rows with cos >= 0.9999, got {high_cos_rows}",
        prompt_324.len() - 2
    );
    let last_off = (prompt_324.len() - 1) * SYNTH_VOCAB;
    let last_cos = min_row_cosine(
        &logits_def[last_off..],
        &logits_tiled[last_off..],
        SYNTH_VOCAB,
    );
    assert!(
        last_cos >= 0.9999,
        "w_tiled M=324 final-row cosine too low: {last_cos}"
    );

    // Follow-up decode steps (`M = 1`) verify KV/GDN/PLE states match after tiled prefill.
    for (step, &tok) in [7u32, 19u32].iter().enumerate() {
        let d_def = default_model
            .forward_decode(&mut sess_def, tok, None)
            .unwrap();
        let d_tiled = tiled_model
            .forward_decode(&mut sess_tiled, tok, None)
            .unwrap();
        let d_cos = min_row_cosine(&d_def, &d_tiled, SYNTH_VOCAB);
        let d_diff = max_abs_diff(&d_def, &d_tiled);
        assert!(
            d_cos >= 0.9999 && d_diff < 5e-3 && argmax(&d_def) == argmax(&d_tiled),
            "post-w_tiled decode step {step} mismatch: cos={d_cos}, diff={d_diff}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn gguf_raw_split_moe_streaming_parity() {
    let fx = build_synthetic_qwen4exp_fixture("raw_split_stream", false, false);

    // Inspect exact per-layer expert byte sizes to size CappedBytes for 10 slots (< 16 experts).
    let weights = Qwen4GgufWeights::open(fx.dir()).expect("open weights");
    let disk_index = weights.build_expert_disk_index().expect("build disk index");
    assert_eq!(disk_index.len(), SYNTH_LAYERS);
    let cap_10_slots: usize = disk_index
        .iter()
        .map(|l| SYNTH_TOP_K * l.bytes_per_expert)
        .sum();

    let mut resident = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open ForceResident GGUF model");
    assert!(!resident.residency_plan().is_streamed());
    assert_eq!(resident.gguf_shard_buffer_count(), 1);

    // P0-C regression: 100%-fitting GGUF under `Auto` (no auto cap) promotes directly to
    // zero-copy `FullResident` (`shared_staging_bytes == 0`, whole-shard mmap), while
    // `Auto` with an explicit `auto_expert_pool_cap_bytes` remains `Streamed`.
    let auto_resident = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(ExpertResidencyPolicy::Auto),
    )
    .expect("open Auto fitting GGUF model");
    assert!(
        !auto_resident.is_expert_streamed() && !auto_resident.residency_plan().is_streamed(),
        "100%-fit Auto GGUF without cap must promote to FullResident"
    );
    assert_eq!(
        auto_resident.residency_plan().shared_staging_bytes,
        0,
        "promoted FullResident GGUF must not allocate streaming staging"
    );
    assert_eq!(
        auto_resident.gguf_shard_buffer_count(),
        1,
        "promoted FullResident GGUF must bind zero-copy whole-shard mmap"
    );

    let auto_capped = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(ExpertResidencyPolicy::Auto)
            .with_auto_expert_pool_cap_bytes(Some(cap_10_slots)),
    )
    .expect("open Auto capped GGUF model");
    assert!(
        auto_capped.is_expert_streamed() && auto_capped.residency_plan().is_streamed(),
        "Auto GGUF with auto_expert_pool_cap_bytes = Some(..) must stay Streamed"
    );
    assert_eq!(
        auto_capped.gguf_shard_buffer_count(),
        0,
        "Auto capped streamed mode must use F_NOCACHE pread without whole-shard mmap"
    );

    let mut streamed = Qwen4Model::open_gguf(
        fx.dir(),
        Qwen4RuntimeOptions::default()
            .with_kv_format(KvFormat::Fp32)
            .with_load_vision(false)
            .with_expert_residency(ExpertResidencyPolicy::CappedBytes(cap_10_slots)),
    )
    .expect("open CappedBytes RawSplit streamed GGUF model");
    assert!(
        streamed.residency_plan().is_streamed(),
        "CappedBytes must activate RawSplit MoE streaming"
    );
    assert_eq!(
        streamed.gguf_shard_buffer_count(),
        0,
        "streamed mode must use F_NOCACHE pread without whole-shard mmap"
    );

    // Test M in {1, 8, 64} with exact greedy parity & < 1e-3 max logit diff!
    for &m in &[1usize, 8, 64] {
        let tokens: Vec<u32> = (0..m).map(|i| ((i * 17 + 3) % 240) as u32).collect();
        let mut sess_r = resident.create_session(128).unwrap();
        let mut sess_s = streamed.create_session(128).unwrap();

        let (logits_r, logits_s) = if m == 1 {
            (
                resident
                    .forward_decode(&mut sess_r, tokens[0], None)
                    .unwrap(),
                streamed
                    .forward_decode(&mut sess_s, tokens[0], None)
                    .unwrap(),
            )
        } else {
            (
                resident
                    .forward_prefill(&mut sess_r, &tokens, None, None)
                    .unwrap(),
                streamed
                    .forward_prefill(&mut sess_s, &tokens, None, None)
                    .unwrap(),
            )
        };

        let diff = max_abs_diff(&logits_r, &logits_s);
        let cos = min_row_cosine(&logits_r, &logits_s, SYNTH_VOCAB);
        assert!(
            diff < 1e-3 && cos >= 0.9999,
            "RawSplit streaming M={m} mismatch: max_abs_diff={diff}, min_cos={cos}"
        );
        for row in 0..m {
            let a = &logits_r[row * SYNTH_VOCAB..(row + 1) * SYNTH_VOCAB];
            let b = &logits_s[row * SYNTH_VOCAB..(row + 1) * SYNTH_VOCAB];
            assert_eq!(
                argmax(a),
                argmax(b),
                "RawSplit streaming M={m} greedy argmax mismatch at row {row}"
            );
        }

        // Follow-up single-token decode after M=8 and M=64 prefill
        if m > 1 {
            let dr = resident.forward_decode(&mut sess_r, 55, None).unwrap();
            let ds = streamed.forward_decode(&mut sess_s, 55, None).unwrap();
            let d_diff = max_abs_diff(&dr, &ds);
            assert!(
                d_diff < 1e-3 && argmax(&dr) == argmax(&ds),
                "RawSplit post-M={m} decode mismatch: diff={d_diff}"
            );
        }
    }

    assert!(
        streamed.expert_io_total_bytes_read() > 0,
        "streamed RawSplit MoE must record real F_NOCACHE expert DMA reads"
    );
}

// ---------------------------------------------------------------------------
// Production-Regime CPU-Oracle Parity Test:
//   - GDN dk = dv = 128, hk = 2, hv = 4 with llama.cpp `_reorder_v_heads`
//     (testing BOTH single-token Fast Path A and M = 20 WY prefill + negative control)
//   - Default KvFormat::Bf16 QSA prefill & decode
//   - Tied-embedding fallback (`output.weight` absent -> `token_embd.weight`)
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(feature = "device-tests")]
fn gen_f32_vec(rng: &mut Rng, len: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32(scale) + bias).collect()
}

/// Apply `llama.cpp`'s `_LinearAttentionVReorderBase._reorder_v_heads` permutation along
/// axis 0: maps Hugging Face grouped `[hk, v_per_k, row_block]` -> GGUF tiled
/// `[v_per_k, hk, row_block]`.
#[cfg(feature = "device-tests")]
fn reorder_v_heads_rows(src: &[f32], hk: usize, v_per_k: usize, row_block: usize) -> Vec<f32> {
    assert_eq!(src.len(), hk * v_per_k * row_block);
    let mut dst = vec![0.0f32; src.len()];
    for k in 0..hk {
        for r in 0..v_per_k {
            let src_h = k * v_per_k + r;
            let dst_h = r * hk + k;
            dst[dst_h * row_block..(dst_h + 1) * row_block]
                .copy_from_slice(&src[src_h * row_block..(src_h + 1) * row_block]);
        }
    }
    dst
}

/// Apply `_reorder_v_heads` along input columns (axis 1) of `ssm_out.weight`
/// (`[out_rows, hk * v_per_k * dv]`).
#[cfg(feature = "device-tests")]
fn reorder_v_heads_cols(
    src: &[f32],
    out_rows: usize,
    hk: usize,
    v_per_k: usize,
    dv: usize,
) -> Vec<f32> {
    let in_cols = hk * v_per_k * dv;
    assert_eq!(src.len(), out_rows * in_cols);
    let mut dst = vec![0.0f32; src.len()];
    for row in 0..out_rows {
        let s_row = &src[row * in_cols..(row + 1) * in_cols];
        let d_row = &mut dst[row * in_cols..(row + 1) * in_cols];
        for k in 0..hk {
            for r in 0..v_per_k {
                let src_h = k * v_per_k + r;
                let dst_h = r * hk + k;
                d_row[dst_h * dv..(dst_h + 1) * dv]
                    .copy_from_slice(&s_row[src_h * dv..(src_h + 1) * dv]);
            }
        }
    }
    dst
}

#[cfg(feature = "device-tests")]
fn dequant_iq4_nl_matrix(raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let row_bytes = iq4_nl_row_bytes(cols).expect("valid IQ4_NL cols");
    assert_eq!(raw.len(), rows * row_bytes);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequant_iq4_nl_row_f32(
            &raw[r * row_bytes..(r + 1) * row_bytes],
            &mut out[r * cols..(r + 1) * cols],
        )
        .expect("dequant IQ4_NL row");
    }
    out
}

#[cfg(feature = "device-tests")]
#[test]
fn gguf_production_regime_gdn_d128_tiled_v_heads_bf16_kv_tied_embed_cpu_parity() {
    let mut rng = Rng::new(0x2026_1228_D128);

    // Production-regime dimensions:
    // - GDN: dk = dv = 128 (hits single-token Fast Path A!), hk = 2, hv = 4 (v_per_k = 2)
    // - QSA: default KvFormat::Bf16, indexer_budget = 16 (exceeded by M = 20 WY prefill)
    // - Tied embeddings: `output.weight` omitted -> `lm_head` bound to `token_embd.weight`
    let h = 256usize;
    let vocab = 128usize;
    let hc = 4usize;
    let hc_dim = hc * h; // 1024
    let hc_lr = 64usize;
    let num_layers = 2usize; // L0: GDN, L1: QSA
    let num_experts = 4usize;
    let top_k = 2usize;
    let moe_inter = 128usize;
    let shared_inter = 128usize;

    let gdn_hk = 2usize;
    let gdn_hv = 4usize;
    let gdn_v_per_k = gdn_hv / gdn_hk;
    let gdn_dk = 128usize;
    let gdn_dv = 128usize;
    let gdn_key_dim = gdn_hk * gdn_dk; // 256
    let gdn_val_dim = gdn_hv * gdn_dv; // 512
    let gdn_conv_dim = 2 * gdn_key_dim + gdn_val_dim; // 1024
    let gdn_conv_k = 4usize;

    let qsa_nq = 4usize;
    let qsa_nkv = 2usize;
    let qsa_hd = 64usize;
    let rotary_dim = 32usize;
    let idx_nh = 2usize;
    let idx_hd = 32usize;
    let idx_compress = 4usize;
    let idx_topk = 4usize;
    let idx_budget = 16usize;
    let rms_eps = 1e-6f32;

    // 1. Generate canonical Hugging Face grouped FP32 weights (shared with CPU oracle).
    let embed_tokens = gen_f32_vec(&mut rng, vocab * h, 0.35, 0.0);

    let out_hc_norm = gen_f32_vec(&mut rng, hc_dim, 0.08, 0.0); // zero-centered in CPU oracle
    let out_hc_down = gen_f32_vec(&mut rng, hc_lr * hc_dim, 0.04, 0.0);
    let out_hc_up = gen_f32_vec(&mut rng, hc_dim * hc_lr, 0.04, 0.0);

    // Layer 0: GDN (make per-head weights strongly distinct across K/V heads so
    // grouped-vs-tiled mismatch cannot cancel out!)
    let mut gdn_qkv = gen_f32_vec(&mut rng, gdn_conv_dim * h, 0.08, 0.0);
    // Boost head-specific signatures in Q, K, and V slices.
    for kh in 0..gdn_hk {
        let sign = if kh == 0 { 0.12 } else { -0.14 };
        for d in 0..gdn_dk {
            let q_row = kh * gdn_dk + d;
            let k_row = gdn_key_dim + kh * gdn_dk + d;
            gdn_qkv[q_row * h + (d % h)] += sign;
            gdn_qkv[k_row * h + ((d + kh * 17) % h)] -= sign;
        }
    }
    let gdn_z = gen_f32_vec(&mut rng, gdn_val_dim * h, 0.08, 0.0);
    let gdn_a = gen_f32_vec(&mut rng, gdn_hv * h, 0.08, 0.0);
    let gdn_b = gen_f32_vec(&mut rng, gdn_hv * h, 0.08, 0.0);
    let gdn_conv = gen_f32_vec(&mut rng, gdn_conv_dim * gdn_conv_k, 0.15, 0.0);
    let gdn_a_log = vec![-0.4f32, 0.25, -0.9, 0.65];
    let gdn_dt_bias = vec![0.15f32, -0.35, 0.45, -0.10];
    let gdn_norm = gen_f32_vec(&mut rng, gdn_dv, 0.08, 1.0); // one-centered in both CPU & GGUF
    let gdn_out = gen_f32_vec(&mut rng, h * gdn_val_dim, 0.06, 0.0);

    // Layer 1: QSA
    let qsa_q = gen_f32_vec(&mut rng, 2 * qsa_nq * qsa_hd * h, 0.06, 0.0);
    let qsa_k = gen_f32_vec(&mut rng, qsa_nkv * qsa_hd * h, 0.06, 0.0);
    let qsa_v = gen_f32_vec(&mut rng, qsa_nkv * qsa_hd * h, 0.06, 0.0);
    let qsa_o = gen_f32_vec(&mut rng, h * qsa_nq * qsa_hd, 0.06, 0.0);
    let qsa_q_norm = gen_f32_vec(&mut rng, qsa_hd, 0.08, 0.0);
    let qsa_k_norm = gen_f32_vec(&mut rng, qsa_hd, 0.08, 0.0);
    let idx_q = gen_f32_vec(&mut rng, idx_nh * idx_hd * h, 0.06, 0.0);
    let idx_k = gen_f32_vec(&mut rng, idx_hd * h, 0.06, 0.0);
    let mut idx_qk = Vec::with_capacity((idx_nh + 1) * idx_hd * h);
    idx_qk.extend_from_slice(&idx_q);
    idx_qk.extend_from_slice(&idx_k);
    let idx_q_norm = gen_f32_vec(&mut rng, idx_hd, 0.08, 0.0);
    let idx_k_norm = gen_f32_vec(&mut rng, idx_hd, 0.08, 0.0);

    // Per-layer HC + MoE (IQ4_NL routed experts dequantized bit-identically into CPU oracle)
    struct LayerBundle {
        attn_hc: HcCpuWeights,
        mlp_hc: HcCpuWeights,
        mlp_cpu: MoeCpuWeights,
        gate_exps_raw: Vec<u8>,
        up_exps_raw: Vec<u8>,
        down_exps_raw: Vec<u8>,
    }

    let mut layer_bundles = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let make_hc = |rng: &mut Rng| HcCpuWeights {
            hc_count: hc,
            hidden_size: h,
            hc_lowrank: hc_lr,
            rms_norm_eps: rms_eps,
            hc_norm: gen_f32_vec(rng, hc_dim, 0.08, 0.0),
            input_mix_up: gen_f32_vec(rng, hc_dim * hc_lr, 0.04, 0.0),
            layout: HcCpuLayout::Folded {
                down_and_inject: gen_f32_vec(rng, (hc_lr + hc) * hc_dim, 0.04, 0.0),
            },
        };
        let attn_hc = make_hc(&mut rng);
        let mlp_hc = make_hc(&mut rng);

        let router_gate = gen_f32_vec(&mut rng, num_experts * h, 0.25, 0.0);
        let shared_expert_gate = gen_f32_vec(&mut rng, h, 0.12, 0.0);
        let shared_expert = SwigluCpuWeights {
            gate_proj: gen_f32_vec(&mut rng, shared_inter * h, 0.06, 0.0),
            up_proj: gen_f32_vec(&mut rng, shared_inter * h, 0.06, 0.0),
            down_proj: gen_f32_vec(&mut rng, h * shared_inter, 0.06, 0.0),
        };

        let gate_exps_raw = gen_iq4_nl(&mut rng, num_experts * moe_inter, h, 0.05);
        let up_exps_raw = gen_iq4_nl(&mut rng, num_experts * moe_inter, h, 0.05);
        let down_exps_raw = gen_iq4_nl(&mut rng, num_experts * h, moe_inter, 0.05);

        let gate_f32 = dequant_iq4_nl_matrix(&gate_exps_raw, num_experts * moe_inter, h);
        let up_f32 = dequant_iq4_nl_matrix(&up_exps_raw, num_experts * moe_inter, h);
        let down_f32 = dequant_iq4_nl_matrix(&down_exps_raw, num_experts * h, moe_inter);

        let mut experts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            experts.push(SwigluCpuWeights {
                gate_proj: gate_f32[e * moe_inter * h..(e + 1) * moe_inter * h].to_vec(),
                up_proj: up_f32[e * moe_inter * h..(e + 1) * moe_inter * h].to_vec(),
                down_proj: down_f32[e * h * moe_inter..(e + 1) * h * moe_inter].to_vec(),
            });
        }

        layer_bundles.push(LayerBundle {
            attn_hc,
            mlp_hc,
            mlp_cpu: MoeCpuWeights {
                router_gate,
                experts,
                shared_expert,
                shared_expert_gate,
            },
            gate_exps_raw,
            up_exps_raw,
            down_exps_raw,
        });
    }

    // Helper that writes a single-shard GGUF (omitting `output.weight` to exercise tied
    // embeddings), optionally applying `_reorder_v_heads` to all 6 GDN V-side tensors.
    let write_variant = |dir: &Path, apply_v_reorder: bool| {
        let mut tensors: Vec<TensorEntry> = Vec::new();
        let one_centered = |zero_c: &[f32]| -> Vec<u8> {
            let shifted: Vec<f32> = zero_c.iter().map(|&v| 1.0 + v).collect();
            f32_slice_to_le_bytes(&shifted)
        };

        // Tied embeddings: write ONLY `token_embd.weight` (no `output.weight`!).
        tensors.push(TensorEntry {
            name: "token_embd.weight".to_owned(),
            dims: vec![h as u64, vocab as u64],
            ggml_type: GgmlType::F32,
            data: f32_slice_to_le_bytes(&embed_tokens),
        });
        tensors.push(TensorEntry {
            name: "output_hc_norm.weight".to_owned(),
            dims: vec![h as u64, hc as u64],
            ggml_type: GgmlType::F32,
            data: one_centered(&out_hc_norm),
        });
        tensors.push(TensorEntry {
            name: "output_hc_down.weight".to_owned(),
            dims: vec![hc_dim as u64, hc_lr as u64],
            ggml_type: GgmlType::F32,
            data: f32_slice_to_le_bytes(&out_hc_down),
        });
        tensors.push(TensorEntry {
            name: "output_hc_up.weight".to_owned(),
            dims: vec![hc_lr as u64, hc_dim as u64],
            ggml_type: GgmlType::F32,
            data: f32_slice_to_le_bytes(&out_hc_up),
        });

        for (layer_idx, lb) in layer_bundles.iter().enumerate() {
            for (slot, hc_w) in [("hc_attn", &lb.attn_hc), ("hc_ffn", &lb.mlp_hc)] {
                tensors.push(TensorEntry {
                    name: format!("blk.{layer_idx}.{slot}_norm.weight"),
                    dims: vec![h as u64, hc as u64],
                    ggml_type: GgmlType::F32,
                    data: one_centered(&hc_w.hc_norm),
                });
                tensors.push(TensorEntry {
                    name: format!("blk.{layer_idx}.{slot}_up.weight"),
                    dims: vec![hc_lr as u64, hc_dim as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&hc_w.input_mix_up),
                });
                let HcCpuLayout::Folded {
                    ref down_and_inject,
                } = hc_w.layout
                else {
                    unreachable!();
                };
                tensors.push(TensorEntry {
                    name: format!("blk.{layer_idx}.{slot}_down_inject.weight"),
                    dims: vec![hc_dim as u64, (hc_lr + hc) as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(down_and_inject),
                });
            }

            if layer_idx == 0 {
                // GDN layer: apply `_reorder_v_heads` when `apply_v_reorder == true`.
                let mut qkv_w = gdn_qkv.clone();
                let v_row_start = 2 * gdn_key_dim * h;
                let z_w = if apply_v_reorder {
                    let v_reordered = reorder_v_heads_rows(
                        &qkv_w[v_row_start..],
                        gdn_hk,
                        gdn_v_per_k,
                        gdn_dv * h,
                    );
                    qkv_w[v_row_start..].copy_from_slice(&v_reordered);
                    reorder_v_heads_rows(&gdn_z, gdn_hk, gdn_v_per_k, gdn_dv * h)
                } else {
                    gdn_z.clone()
                };
                let b_w = if apply_v_reorder {
                    reorder_v_heads_rows(&gdn_b, gdn_hk, gdn_v_per_k, h)
                } else {
                    gdn_b.clone()
                };
                let a_w = if apply_v_reorder {
                    reorder_v_heads_rows(&gdn_a, gdn_hk, gdn_v_per_k, h)
                } else {
                    gdn_a.clone()
                };
                let mut conv_w = gdn_conv.clone();
                if apply_v_reorder {
                    let v_ch_start = 2 * gdn_key_dim * gdn_conv_k;
                    let v_conv_reordered = reorder_v_heads_rows(
                        &conv_w[v_ch_start..],
                        gdn_hk,
                        gdn_v_per_k,
                        gdn_dv * gdn_conv_k,
                    );
                    conv_w[v_ch_start..].copy_from_slice(&v_conv_reordered);
                }
                let raw_ssm_a: Vec<f32> = gdn_a_log.iter().map(|&al| -al.exp()).collect();
                let ssm_a_w = if apply_v_reorder {
                    reorder_v_heads_rows(&raw_ssm_a, gdn_hk, gdn_v_per_k, 1)
                } else {
                    raw_ssm_a
                };
                let dt_bias_w = if apply_v_reorder {
                    reorder_v_heads_rows(&gdn_dt_bias, gdn_hk, gdn_v_per_k, 1)
                } else {
                    gdn_dt_bias.clone()
                };
                let out_w = if apply_v_reorder {
                    reorder_v_heads_cols(&gdn_out, h, gdn_hk, gdn_v_per_k, gdn_dv)
                } else {
                    gdn_out.clone()
                };

                tensors.push(TensorEntry {
                    name: "blk.0.attn_qkv.weight".to_owned(),
                    dims: vec![h as u64, gdn_conv_dim as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&qkv_w),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.attn_gate.weight".to_owned(),
                    dims: vec![h as u64, gdn_val_dim as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&z_w),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.ssm_beta.weight".to_owned(),
                    dims: vec![h as u64, gdn_hv as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&b_w),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.ssm_alpha.weight".to_owned(),
                    dims: vec![h as u64, gdn_hv as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&a_w),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.ssm_conv1d.weight".to_owned(),
                    dims: vec![gdn_conv_k as u64, gdn_conv_dim as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&conv_w),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.ssm_a".to_owned(),
                    dims: vec![gdn_hv as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&ssm_a_w),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.ssm_dt.bias".to_owned(),
                    dims: vec![gdn_hv as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&dt_bias_w),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.ssm_norm.weight".to_owned(),
                    dims: vec![gdn_dv as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&gdn_norm),
                });
                tensors.push(TensorEntry {
                    name: "blk.0.ssm_out.weight".to_owned(),
                    dims: vec![gdn_val_dim as u64, h as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&out_w),
                });
            } else {
                // QSA layer
                tensors.push(TensorEntry {
                    name: "blk.1.attn_q.weight".to_owned(),
                    dims: vec![h as u64, (2 * qsa_nq * qsa_hd) as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&qsa_q),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.attn_k.weight".to_owned(),
                    dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&qsa_k),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.attn_v.weight".to_owned(),
                    dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&qsa_v),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.attn_output.weight".to_owned(),
                    dims: vec![(qsa_nq * qsa_hd) as u64, h as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&qsa_o),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.attn_q_norm.weight".to_owned(),
                    dims: vec![qsa_hd as u64],
                    ggml_type: GgmlType::F32,
                    data: one_centered(&qsa_q_norm),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.attn_k_norm.weight".to_owned(),
                    dims: vec![qsa_hd as u64],
                    ggml_type: GgmlType::F32,
                    data: one_centered(&qsa_k_norm),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.indexer.q_proj.weight".to_owned(),
                    dims: vec![h as u64, (idx_nh * idx_hd) as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&idx_q),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.indexer.k_proj.weight".to_owned(),
                    dims: vec![h as u64, idx_hd as u64],
                    ggml_type: GgmlType::F32,
                    data: f32_slice_to_le_bytes(&idx_k),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.indexer.q_norm.weight".to_owned(),
                    dims: vec![idx_hd as u64],
                    ggml_type: GgmlType::F32,
                    data: one_centered(&idx_q_norm),
                });
                tensors.push(TensorEntry {
                    name: "blk.1.indexer.k_norm.weight".to_owned(),
                    dims: vec![idx_hd as u64],
                    ggml_type: GgmlType::F32,
                    data: one_centered(&idx_k_norm),
                });
            }

            // MoE
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_gate_inp.weight"),
                dims: vec![h as u64, num_experts as u64],
                ggml_type: GgmlType::F32,
                data: f32_slice_to_le_bytes(&lb.mlp_cpu.router_gate),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
                dims: vec![h as u64],
                ggml_type: GgmlType::F32,
                data: f32_slice_to_le_bytes(&lb.mlp_cpu.shared_expert_gate),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_gate_shexp.weight"),
                dims: vec![h as u64, shared_inter as u64],
                ggml_type: GgmlType::F32,
                data: f32_slice_to_le_bytes(&lb.mlp_cpu.shared_expert.gate_proj),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_up_shexp.weight"),
                dims: vec![h as u64, shared_inter as u64],
                ggml_type: GgmlType::F32,
                data: f32_slice_to_le_bytes(&lb.mlp_cpu.shared_expert.up_proj),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_down_shexp.weight"),
                dims: vec![shared_inter as u64, h as u64],
                ggml_type: GgmlType::F32,
                data: f32_slice_to_le_bytes(&lb.mlp_cpu.shared_expert.down_proj),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                dims: vec![h as u64, moe_inter as u64, num_experts as u64],
                ggml_type: GgmlType::Iq4Nl,
                data: lb.gate_exps_raw.clone(),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_up_exps.weight"),
                dims: vec![h as u64, moe_inter as u64, num_experts as u64],
                ggml_type: GgmlType::Iq4Nl,
                data: lb.up_exps_raw.clone(),
            });
            tensors.push(TensorEntry {
                name: format!("blk.{layer_idx}.ffn_down_exps.weight"),
                dims: vec![moe_inter as u64, h as u64, num_experts as u64],
                ggml_type: GgmlType::Iq4Nl,
                data: lb.down_exps_raw.clone(),
            });
        }

        let kvs: Vec<(&str, KvVal)> = vec![
            ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
            ("qwen4exp.embedding_length", KvVal::U32(h as u32)),
            ("qwen4exp.block_count", KvVal::U32(num_layers as u32)),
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
                KvVal::F32(rms_eps),
            ),
            ("qwen4exp.full_attention_interval", KvVal::U32(2)),
            (
                "qwen4exp.attention.recurrent_layers",
                KvVal::ArrBool(vec![true, false]),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                KvVal::ArrU32(vec![0, idx_compress as u32]),
            ),
            ("qwen4exp.ssm.conv_kernel", KvVal::U32(gdn_conv_k as u32)),
            ("qwen4exp.ssm.inner_size", KvVal::U32(gdn_val_dim as u32)),
            ("qwen4exp.ssm.state_size", KvVal::U32(gdn_dk as u32)),
            ("qwen4exp.ssm.time_step_rank", KvVal::U32(gdn_hv as u32)),
            ("qwen4exp.ssm.group_count", KvVal::U32(gdn_hk as u32)),
            (
                "qwen4exp.attention.indexer.head_count",
                KvVal::U32(idx_nh as u32),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                KvVal::U32(idx_hd as u32),
            ),
            (
                "qwen4exp.attention.indexer.top_k",
                KvVal::U32(idx_budget as u32),
            ),
            ("qwen4exp.expert_count", KvVal::U32(num_experts as u32)),
            ("qwen4exp.expert_used_count", KvVal::U32(top_k as u32)),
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
            (
                "qwen4exp.rope.dimension_count",
                KvVal::U32(rotary_dim as u32),
            ),
            (
                "qwen4exp.rope.dimension_sections",
                KvVal::ArrU32(vec![6, 5, 5, 0]),
            ),
        ];
        let gguf_path = dir.join("qwen4exp-prod-regime.gguf");
        write_gguf_file(&gguf_path, &kvs, &tensors);
        gguf_path
    };

    let reordered_dir = TempDir::new("prod_regime_reordered");
    let reordered_path = write_variant(reordered_dir.path(), true);

    let un_reordered_dir = TempDir::new("prod_regime_unreordered_neg");
    let un_reordered_path = write_variant(un_reordered_dir.path(), false);

    // 2. Open GPU GGUF models with DEFAULT `KvFormat::Bf16` (not overriding to Fp32!).
    let opts = Qwen4RuntimeOptions::default()
        .with_load_vision(false)
        .with_expert_residency(ExpertResidencyPolicy::ForceResident);
    assert_eq!(opts.kv_format, KvFormat::Bf16);

    let mut gpu_model = Qwen4Model::open_gguf(&reordered_path, opts).expect("open reordered GGUF");
    let mut neg_model =
        Qwen4Model::open_gguf(&un_reordered_path, opts).expect("open un-reordered GGUF");

    // Verify tied-embedding fallback bound `lm_head` to `token_embd.weight` via `encode_lm_head_gather`.
    {
        let ids: [u32; 3] = [0, 17, 127];
        let tok_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let tok_buf = gpu_model.device().buffer_from_bytes(&tok_bytes).unwrap();
        let out_buf = gpu_model.device().buffer(ids.len() * h * 4).unwrap();
        let enc = gpu_model.device().encode().unwrap();
        gpu_model
            .encode_lm_head_gather(&enc, &tok_buf, &out_buf, ids.len())
            .expect("tied F32 lm_head gather");
        enc.finish().unwrap();
        let raw = out_buf.read_bytes();
        let (chunks, rem) = raw.as_chunks::<4>();
        assert!(rem.is_empty());
        let gathered: Vec<f32> = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();
        for (i, &tok) in ids.iter().enumerate() {
            let expected_row = &embed_tokens[tok as usize * h..(tok as usize + 1) * h];
            let actual_row = &gathered[i * h..(i + 1) * h];
            assert!(
                max_abs_diff(expected_row, actual_row) < 1e-6,
                "tied lm_head gather row {tok} must match token_embd.weight"
            );
        }
    }

    // 3. Construct exact matching `Qwen4CpuModel` from the parsed config & HF-grouped weights.
    let text_cfg = gpu_model.config().text.clone();
    assert_eq!(text_cfg.indexer_budget, idx_budget);

    let idx_cfg = QsaIndexerConfig::from_text_config(&text_cfg).expect("indexer config");
    assert_eq!(idx_cfg.block_topk(), idx_topk);
    let [lb0, lb1] = <[LayerBundle; 2]>::try_from(layer_bundles).ok().unwrap();
    let cpu_model = Qwen4CpuModel {
        config: text_cfg,
        embed_tokens: embed_tokens.clone(),
        layers: vec![
            Qwen4LayerCpuWeights {
                ple: None,
                attn_hc: lb0.attn_hc,
                attn: LayerAttnCpuWeights::Gdn(GdnCpuWeights {
                    in_proj_qkv: gdn_qkv,
                    in_proj_z: gdn_z,
                    in_proj_a: gdn_a,
                    in_proj_b: gdn_b,
                    conv1d_weight: gdn_conv,
                    a_log: gdn_a_log,
                    dt_bias: gdn_dt_bias,
                    norm_weight: gdn_norm,
                    out_proj: gdn_out,
                }),
                mlp_hc: lb0.mlp_hc,
                mlp: lb0.mlp_cpu,
            },
            Qwen4LayerCpuWeights {
                ple: None,
                attn_hc: lb1.attn_hc,
                attn: LayerAttnCpuWeights::Qsa(QsaAttnCpuWeights {
                    q_proj: qsa_q,
                    k_proj: qsa_k,
                    v_proj: qsa_v,
                    o_proj: qsa_o,
                    q_norm: qsa_q_norm,
                    k_norm: qsa_k_norm,
                    indexer: QsaIndexerCpuWeights {
                        config: idx_cfg,
                        hidden_size: h,
                        index_qk_proj: idx_qk,
                        q_layernorm: idx_q_norm,
                        k_layernorm: idx_k_norm,
                    },
                }),
                mlp_hc: lb1.mlp_hc,
                mlp: lb1.mlp_cpu,
            },
        ],
        hyper_connection_mixer: HcCpuWeights {
            hc_count: hc,
            hidden_size: h,
            hc_lowrank: hc_lr,
            rms_norm_eps: rms_eps,
            hc_norm: out_hc_norm,
            input_mix_up: out_hc_up,
            layout: HcCpuLayout::MixOnly { down: out_hc_down },
        },
        lm_head: embed_tokens,
    };

    // 4. Single-token `dk = dv = 128` Fast Path A + `KvFormat::Bf16` QSA decode parity.
    let decode_tokens: [u32; 6] = [5, 19, 43, 71, 102, 11];
    let mut cpu_dec_cache = Qwen4CpuCache::new(&cpu_model.config).unwrap();
    let mut gpu_dec_sess = gpu_model.create_session(64).unwrap();
    let mut neg_dec_sess = neg_model.create_session(64).unwrap();

    let mut neg_dec_max_diff = 0.0f32;
    let mut neg_dec_min_cos = 1.0f32;
    for (step, &tok) in decode_tokens.iter().enumerate() {
        let cpu_logits = cpu_model.forward(&[tok], None, &mut cpu_dec_cache).unwrap();
        let gpu_logits = gpu_model
            .forward_decode(&mut gpu_dec_sess, tok, None)
            .unwrap();
        let neg_logits = neg_model
            .forward_decode(&mut neg_dec_sess, tok, None)
            .unwrap();

        let cos = min_row_cosine(&cpu_logits, &gpu_logits, vocab);
        let diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(
            cos >= 0.9999 && argmax(&cpu_logits) == argmax(&gpu_logits),
            "dk=dv=128 Fast Path A decode step {step} failed CPU oracle parity: cos={cos}, max_abs_diff={diff}"
        );
        neg_dec_max_diff = neg_dec_max_diff.max(max_abs_diff(&cpu_logits, &neg_logits));
        neg_dec_min_cos = neg_dec_min_cos.min(min_row_cosine(&cpu_logits, &neg_logits, vocab));
    }
    assert!(
        neg_dec_max_diff > 1e-2 && neg_dec_min_cos < 0.99,
        "negative control (un-reordered V heads) must diverge on dk=dv=128 Fast Path A: max_diff={neg_dec_max_diff}, min_cos={neg_dec_min_cos}"
    );

    // 5. Multi-token WY prefill (`M = 20 > 16` -> `encode_gdn_wy_prefill` + `KvFormat::Bf16`
    //    QSA sparse prefill past `indexer_budget = 16`) + 2 follow-up decode steps.
    let prefill_tokens: Vec<u32> = (0..20).map(|i| ((i * 11 + 7) % vocab) as u32).collect();
    let mut cpu_pf_cache = Qwen4CpuCache::new(&cpu_model.config).unwrap();
    let cpu_pf_logits = cpu_model
        .forward(&prefill_tokens, None, &mut cpu_pf_cache)
        .unwrap();

    let mut gpu_pf_sess = gpu_model.create_session(64).unwrap();
    let gpu_pf_logits = gpu_model
        .forward_prefill(&mut gpu_pf_sess, &prefill_tokens, None, None)
        .unwrap();

    let mut neg_pf_sess = neg_model.create_session(64).unwrap();
    let neg_pf_logits = neg_model
        .forward_prefill(&mut neg_pf_sess, &prefill_tokens, None, None)
        .unwrap();

    let pf_cos = min_row_cosine(&cpu_pf_logits, &gpu_pf_logits, vocab);
    let pf_diff = max_abs_diff(&cpu_pf_logits, &gpu_pf_logits);
    assert!(
        pf_cos >= 0.9999,
        "dk=dv=128 M=20 WY prefill + KvFormat::Bf16 QSA failed CPU oracle parity: min_cos={pf_cos}, max_abs_diff={pf_diff}"
    );
    for row in 0..prefill_tokens.len() {
        let a = &cpu_pf_logits[row * vocab..(row + 1) * vocab];
        let b = &gpu_pf_logits[row * vocab..(row + 1) * vocab];
        assert_eq!(
            argmax(a),
            argmax(b),
            "WY prefill greedy argmax mismatch at row {row}"
        );
    }

    let neg_pf_cos = min_row_cosine(&cpu_pf_logits, &neg_pf_logits, vocab);
    let neg_pf_diff = max_abs_diff(&cpu_pf_logits, &neg_pf_logits);
    assert!(
        neg_pf_diff > 1e-2 && neg_pf_cos < 0.99,
        "negative control (un-reordered V heads) must diverge on M=20 WY prefill: max_diff={neg_pf_diff}, min_cos={neg_pf_cos}"
    );

    // Follow-up decode steps after M=20 WY prefill (verifying recurrent state + Bf16 QSA KV).
    for (step, &tok) in [33u32, 88u32].iter().enumerate() {
        let cpu_d = cpu_model.forward(&[tok], None, &mut cpu_pf_cache).unwrap();
        let gpu_d = gpu_model
            .forward_decode(&mut gpu_pf_sess, tok, None)
            .unwrap();
        let cos = min_row_cosine(&cpu_d, &gpu_d, vocab);
        let diff = max_abs_diff(&cpu_d, &gpu_d);
        assert!(
            cos >= 0.9999 && argmax(&cpu_d) == argmax(&gpu_d),
            "post-WY-prefill Bf16-KV decode step {step} failed CPU oracle parity: cos={cos}, diff={diff}"
        );
    }

    // 6. Multi-lane (`M = 4`) non-MxuQ4 GDN batched8 decode parity (`gdn_decode_prep_f32`
    //    + `gdn_step_batched8_r1_f32` with `hk != hv` `tiled_kv_heads`) vs 4 independent
    //    `M = 1` single-lane decodes across 5 steps (`max_abs < 1e-4`, 100% greedy match).
    {
        let lane_prompts: [&[u32]; 4] = [
            &[3, 17, 42],
            &[9, 25, 61, 88],
            &[14, 53],
            &[7, 31, 64, 95, 111],
        ];
        let lane_decode_steps: [[u32; 5]; 4] = [
            [12, 47, 83, 19, 104],
            [29, 66, 4, 91, 55],
            [73, 18, 120, 39, 62],
            [5, 84, 37, 108, 22],
        ];

        let mut single_sessions: Vec<_> = (0..4)
            .map(|_| gpu_model.create_session(64).unwrap())
            .collect();
        let mut batch_sessions: Vec<_> = (0..4)
            .map(|_| gpu_model.create_session(64).unwrap())
            .collect();
        for lane in 0..4 {
            let _ = gpu_model
                .forward_prefill(&mut single_sessions[lane], lane_prompts[lane], None, None)
                .unwrap();
            let _ = gpu_model
                .forward_prefill(&mut batch_sessions[lane], lane_prompts[lane], None, None)
                .unwrap();
        }

        for step in 0..5 {
            let mut single_logits: Vec<Vec<f32>> = Vec::with_capacity(4);
            for lane in 0..4 {
                single_logits.push(
                    gpu_model
                        .forward_decode(
                            &mut single_sessions[lane],
                            lane_decode_steps[lane][step],
                            None,
                        )
                        .unwrap(),
                );
            }

            let step_tokens: [u32; 4] = [
                lane_decode_steps[0][step],
                lane_decode_steps[1][step],
                lane_decode_steps[2][step],
                lane_decode_steps[3][step],
            ];
            let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
            let setting = metal::attribution::Setting {
                instrument: instrument.clone(),
                split: metal::attribution::Split::Off,
                wait_each: false,
            };
            let batch_logits = metal::attribution::with_setting(setting, || {
                let mut refs: Vec<_> = batch_sessions.iter_mut().collect();
                gpu_model
                    .forward_decode_batch(&mut refs, &step_tokens, None)
                    .unwrap()
            });

            let dispatches = &instrument.take_forwards()[0].kernel_dispatches;
            assert_eq!(
                dispatches.get("gdn_step_batched8_r1_f32").copied().unwrap_or(0),
                1,
                "M=4 non-MxuQ4 GDN decode must dispatch 1 gdn_step_batched8_r1_f32 per GDN layer (step {step}): {dispatches:?}"
            );
            assert_eq!(
                dispatches.get("gdn_decode_prep_f32").copied().unwrap_or(0),
                4,
                "M=4 non-MxuQ4 GDN decode must fuse conv1d+norm_qk+gates into 4 gdn_decode_prep_f32 dispatches (step {step}): {dispatches:?}"
            );
            assert_eq!(
                dispatches.get("gdn_step").copied().unwrap_or(0),
                0,
                "M=4 non-MxuQ4 GDN decode must not fall back to unbatched gdn_step (step {step}): {dispatches:?}"
            );
            assert_eq!(
                dispatches.get("conv1d_silu").copied().unwrap_or(0),
                0,
                "M=4 non-MxuQ4 GDN decode must not fall back to unbatched conv1d_silu (step {step}): {dispatches:?}"
            );

            for lane in 0..4 {
                let got = &batch_logits[lane * vocab..(lane + 1) * vocab];
                let expected = &single_logits[lane];
                let diff = max_abs_diff(expected, got);
                assert!(
                    diff < 1e-4,
                    "M=4 batched GDN decode lane {lane} step {step} diverged from M=1: max_abs={diff}"
                );
                assert_eq!(
                    argmax(expected),
                    argmax(got),
                    "M=4 batched GDN decode greedy argmax mismatch at lane {lane} step {step}"
                );
            }
        }
    }
}
