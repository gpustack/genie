#![forbid(unsafe_code)]
#![cfg(feature = "device-tests")]

//! Synthetic 6-layer multi-shard GGUF v3 GPU integration suite for
//! `deepseek_v4_flash`.
//!
//! Exercises:
//! - 2-shard backbone GGUF (`IQ1_M` & `IQ2_XXS` routed MoE, `Q8_0` & `Q5_K` dense
//!   projections, `F32` norms/routers/sinks) + auto-discovered standalone PLE-only
//!   `Engram-IQ4_NL.gguf` (`24` heads/layer, `144 B/row`, `6144` concat width).
//! - All 6 layer roles:
//!   - `L0, L1`: `ratio = 0` SWA-only (`L1` 24-head `IQ4_NL` NVMe Engram)
//!   - `L2`: `ratio = 2` KV + indexer source (with `attn_compressor_gate`)
//!   - `L3`: `ratio = 2` shared KV/index consumer
//!   - `L4`: `ratio = 1` KV + `L20`-style Level-1 two-level DSA candidate source
//!     (`cand_pin = +1e30f`, `L4` Engram) + DSpark hidden-state tap
//!   - `L5`: `ratio = 1` Level-2 candidate consumer + `exp_probs_b_vl.bias` + DSpark tap
//! - Parity across `pos = 0..140` (`127 -> 128 -> 129 -> 130` SWA/compressed-KV
//!   boundary, `pos % 2 == 1` & `pos % 8 == 3` tails), prefix snapshot capture &
//!   restore (`pos = 13` and `pos = 131`), multi-sequence `forward_batch`
//!   (`c = 1..=4`), hidden-state taps, and `IQ4_NL` Clock-LRU + async prefetch.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blocks::engram::RawEngramRowSource;
use blocks::gguf::{
    discover_compatible_dspark, discover_gguf_shards, DsparkDiscovery, GgmlType, GgufFile,
    GGUF_MAGIC, GGUF_VERSION_3, PLE_TENSOR_NAME,
};
use deepseek_v4_flash::engram::ENGRAM_DEAD_TOKEN;
use deepseek_v4_flash::model::DeepSeekV4InputSegment;
use deepseek_v4_flash::{
    DeepSeekV4FlashConfig, DeepSeekV4FlashModel, DeepSeekV4LogitMode, DeepSeekV4OpenOptions,
    DeepSeekV4PrefixSnapshot, DsparkDraftRequest, DsparkDrafter, DsparkInjectLane,
};

// ---------------------------------------------------------------------------
// Deterministic PRNG & Minimal GGUF v3 Writer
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

    fn next_f32(&mut self, scale: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }

    fn next_byte(&mut self) -> u8 {
        ((self.next_u64() >> 40) & 0xFF) as u8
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
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrF32(Vec<f32>),
    ArrStr(Vec<String>),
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
        KvVal::I32(v) => {
            buf.extend_from_slice(&5u32.to_le_bytes());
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
        KvVal::ArrI32(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&5u32.to_le_bytes());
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
        KvVal::ArrF32(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        KvVal::ArrStr(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for s in v {
                write_gguf_str(buf, s);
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
            cursor = off;
        }
        file.write_all(&t.data).unwrap();
        cursor += t.data.len();
    }
}

// ---------------------------------------------------------------------------
// Synthetic Weight Payload Generators (Valid GGML Block Formats)
// ---------------------------------------------------------------------------

fn gen_f32(rng: &mut Rng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        out.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
    }
    out
}

fn gen_q8_0(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    gen_q8_0_impl(rng, rows, cols, scale, false)
}

fn gen_q8_0_impl(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
    scale: f32,
    high_entropy: bool,
) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nblk = rows * (cols / 32);
    let mut out = Vec::with_capacity(nblk * 34);
    let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        for _ in 0..32 {
            let raw = if high_entropy {
                rng.next_byte() & 0x7F
            } else {
                (rng.next_u64() & 0x7F) as u8
            };
            let q = (raw as i8).wrapping_sub(64);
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
        // 12 B packed scales (small valid 6-bit values)
        for _ in 0..12 {
            out.push(((rng.next_u64() & 0x07) + 1) as u8);
        }
        // 32 B qh + 128 B qs
        for _ in 0..160 {
            out.push((rng.next_u64() & 0xFF) as u8);
        }
    }
    out
}

fn gen_iq1_m(
    rng: &mut Rng,
    experts: usize,
    rows: usize,
    cols: usize,
    scale: f32,
    high_entropy: bool,
) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = experts * rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 56);
    let d_bits = f32_to_f16_bits(scale);
    let sc0 = ((d_bits & 0x000F) << 12) | 0x0249;
    let sc1 = ((d_bits & 0x00F0) << 8) | 0x0249;
    let sc2 = ((d_bits & 0x0F00) << 4) | 0x0249;
    let sc3 = (d_bits & 0xF000) | 0x0249;
    for _ in 0..nblk {
        // 32 B qs + 16 B qh
        for _ in 0..48 {
            let b = if high_entropy {
                rng.next_byte()
            } else {
                (rng.next_u64() & 0xFF) as u8
            };
            out.push(b);
        }
        // 8 B scales with nibble-encoded FP16 `d`
        out.extend_from_slice(&sc0.to_le_bytes());
        out.extend_from_slice(&sc1.to_le_bytes());
        out.extend_from_slice(&sc2.to_le_bytes());
        out.extend_from_slice(&sc3.to_le_bytes());
    }
    out
}

fn gen_iq2_xxs(
    rng: &mut Rng,
    experts: usize,
    rows: usize,
    cols: usize,
    scale: f32,
    high_entropy: bool,
) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nblk = experts * rows * (cols / 256);
    let mut out = Vec::with_capacity(nblk * 66);
    let d_bits = f32_to_f16_bits(scale).to_le_bytes();
    for _ in 0..nblk {
        out.extend_from_slice(&d_bits);
        for _ in 0..64 {
            let b = if high_entropy {
                rng.next_byte()
            } else {
                (rng.next_u64() & 0xFF) as u8
            };
            out.push(b);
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
            out.push((rng.next_u64() & 0xFF) as u8);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Synthetic 6-Layer Fixture Builder
// ---------------------------------------------------------------------------

struct TempModelDir {
    dir: PathBuf,
}

impl TempModelDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "genie-dsv41-synth-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp model dir");
        Self { dir }
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[derive(Clone, Copy)]
enum SyntheticVlBiasMode {
    /// Legacy fixture: only L5 carries `exp_probs_b_vl.bias`.
    Layer5Only,
    /// Every layer carries a strongly distinct `exp_probs_b_vl.bias` vs `exp_probs_b.bias`.
    AllLayersDistinct,
    /// Every layer carries `exp_probs_b_vl.bias` identical to `exp_probs_b.bias`.
    AllLayersEqualToText,
}

#[derive(Clone, Copy)]
struct SyntheticFixtureOptions {
    vl_bias_mode: SyntheticVlBiasMode,
    engram_seed_xor: u64,
    routed_moe_scale: f32,
    shared_expert_scale: f32,
    zero_mean_q5_k: bool,
}

impl Default for SyntheticFixtureOptions {
    fn default() -> Self {
        Self {
            vl_bias_mode: SyntheticVlBiasMode::Layer5Only,
            engram_seed_xor: 0,
            routed_moe_scale: 0.02,
            shared_expert_scale: 0.1,
            zero_mean_q5_k: false,
        }
    }
}

fn build_synthetic_6l_fixture(dir: &Path) -> PathBuf {
    build_synthetic_6l_fixture_with_options(dir, SyntheticFixtureOptions::default())
}

fn build_synthetic_6l_fixture_with_options(dir: &Path, opts: SyntheticFixtureOptions) -> PathBuf {
    let mut rng = Rng::new(0xD504_1214);

    let vocab = 64usize;
    let hidden = 256usize;
    let num_layers = 6usize;
    let n_head = 8usize;
    let head_dim = 64usize;
    let rotary_dim = 32usize;
    let q_rank = 256usize;
    let swa = 128usize;
    let o_groups = 4usize;
    let o_rank = 64usize;
    let group_in = (n_head * head_dim) / o_groups; // 128
    let idx_nh = 4usize;
    let idx_hd = 32usize;
    let idx_top_k = 16usize;
    let cand_src = 4i32;
    let cand_topk_blocks = 8usize;
    let cand_bs = 8usize;
    let hc_mult = 4usize;
    let hc_dim = hc_mult * hidden; // 1024
    let hc_mix_dim = 24usize;
    let n_exp = 8usize;
    let n_exp_used = 2usize;
    let exp_ff = 256usize;
    let ple_layers: Vec<u32> = vec![1, 4];
    let ple_ngram = 4usize;
    let ple_heads_per_ngram = 8usize;
    let ple_n_heads = (ple_ngram - 1) * ple_heads_per_ngram; // 24
    let ple_head_dim = 256usize; // 144 B/row IQ4_NL

    // Deterministic prime moduli for 48 Engram heads (2 layers x 24 heads)
    let small_primes: [u64; 24] = [
        17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107,
        109, 113,
    ];
    let mut head_offsets = Vec::with_capacity(48);
    let mut head_vocab_sizes = Vec::with_capacity(48);
    let mut total_ple_rows = 0u64;
    for _ in 0..2 {
        for &p in &small_primes {
            head_offsets.push(total_ple_rows);
            head_vocab_sizes.push(p);
            total_ple_rows += p;
        }
    }
    let layer_multipliers: Vec<u64> = vec![
        101, 211, 307, 401, // L1
        503, 601, 701, 809, // L4
    ];
    let token_map: Vec<i32> = (0..vocab as i32).collect();

    let mut shard1_tensors = Vec::new();
    let mut shard2_tensors = Vec::new();

    // Root tensors in shard 1
    let hi = opts.zero_mean_q5_k;
    shard1_tensors.push(TensorEntry {
        name: "token_embd.weight".to_owned(),
        dims: vec![hidden as u64, vocab as u64],
        ggml_type: GgmlType::Q8_0,
        data: gen_q8_0_impl(&mut rng, vocab, hidden, 0.25, hi),
    });
    shard1_tensors.push(TensorEntry {
        name: "output_norm.weight".to_owned(),
        dims: vec![hidden as u64],
        ggml_type: GgmlType::F32,
        data: gen_f32(&mut rng, hidden, 0.05, 1.0),
    });
    shard1_tensors.push(if opts.zero_mean_q5_k {
        TensorEntry {
            name: "output.weight".to_owned(),
            dims: vec![hidden as u64, vocab as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0_impl(&mut rng, vocab, hidden, 0.15, true),
        }
    } else {
        TensorEntry {
            name: "output.weight".to_owned(),
            dims: vec![hidden as u64, vocab as u64],
            ggml_type: GgmlType::Q5_K,
            data: gen_q5_k(&mut rng, vocab, hidden, 0.15),
        }
    });

    let compress_ratios: [u32; 6] = [0, 0, 2, 2, 1, 1];
    let kv_sources: [u32; 2] = [2, 4];
    let idx_sources: [u32; 3] = [2, 4, 5];

    for (i, &ratio) in compress_ratios.iter().enumerate() {
        let dst = if i < 3 {
            &mut shard1_tensors
        } else {
            &mut shard2_tensors
        };

        dst.push(TensorEntry {
            name: format!("blk.{i}.hc_attn_fn.weight"),
            dims: vec![hc_dim as u64, hc_mix_dim as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0(&mut rng, hc_mix_dim, hc_dim, 0.08),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.hc_attn_base.weight"),
            dims: vec![hc_mix_dim as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, hc_mix_dim, 0.1, 0.0),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.hc_attn_scale.weight"),
            dims: vec![3],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, 3, 0.05, 0.1),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.hc_ffn_fn.weight"),
            dims: vec![hc_dim as u64, hc_mix_dim as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0(&mut rng, hc_mix_dim, hc_dim, 0.08),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.hc_ffn_base.weight"),
            dims: vec![hc_mix_dim as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, hc_mix_dim, 0.1, 0.0),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.hc_ffn_scale.weight"),
            dims: vec![3],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, 3, 0.05, 0.1),
        });

        dst.push(TensorEntry {
            name: format!("blk.{i}.attn_norm.weight"),
            dims: vec![hidden as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, hidden, 0.05, 1.0),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.attn_sinks.weight"),
            dims: vec![n_head as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, n_head, 0.2, 0.0),
        });
        dst.push(if opts.zero_mean_q5_k {
            TensorEntry {
                name: format!("blk.{i}.attn_q_a.weight"),
                dims: vec![hidden as u64, q_rank as u64],
                ggml_type: GgmlType::Q8_0,
                data: gen_q8_0_impl(&mut rng, q_rank, hidden, 0.12, true),
            }
        } else {
            TensorEntry {
                name: format!("blk.{i}.attn_q_a.weight"),
                dims: vec![hidden as u64, q_rank as u64],
                ggml_type: GgmlType::Q5_K,
                data: gen_q5_k(&mut rng, q_rank, hidden, 0.12),
            }
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.attn_q_a_norm.weight"),
            dims: vec![q_rank as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, q_rank, 0.05, 1.0),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.attn_q_b.weight"),
            dims: vec![q_rank as u64, (n_head * head_dim) as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0_impl(&mut rng, n_head * head_dim, q_rank, 0.12, hi),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.attn_kv.weight"),
            dims: vec![hidden as u64, head_dim as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0_impl(&mut rng, head_dim, hidden, 0.12, hi),
        });
        // Exact T0 name: `attn_kv_a_norm.weight`
        dst.push(TensorEntry {
            name: format!("blk.{i}.attn_kv_a_norm.weight"),
            dims: vec![head_dim as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, head_dim, 0.05, 1.0),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.attn_output_a.weight"),
            dims: vec![group_in as u64, (o_groups * o_rank) as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0_impl(&mut rng, o_groups * o_rank, group_in, 0.12, hi),
        });
        dst.push(if opts.zero_mean_q5_k {
            TensorEntry {
                name: format!("blk.{i}.attn_output_b.weight"),
                dims: vec![(o_groups * o_rank) as u64, hidden as u64],
                ggml_type: GgmlType::Q8_0,
                data: gen_q8_0_impl(&mut rng, hidden, o_groups * o_rank, 0.12, true),
            }
        } else {
            TensorEntry {
                name: format!("blk.{i}.attn_output_b.weight"),
                dims: vec![(o_groups * o_rank) as u64, hidden as u64],
                ggml_type: GgmlType::Q5_K,
                data: gen_q5_k(&mut rng, hidden, o_groups * o_rank, 0.12),
            }
        });

        if kv_sources.contains(&(i as u32)) {
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_compressor_kv.weight"),
                dims: vec![hidden as u64, head_dim as u64],
                ggml_type: GgmlType::Q8_0,
                data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_compressor_norm.weight"),
                dims: vec![head_dim as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, head_dim, 0.05, 1.0),
            });
            // Present ONLY on ratio > 1 (`L2`); absent on `L4` (`ratio == 1`)!
            if ratio > 1 {
                dst.push(TensorEntry {
                    name: format!("blk.{i}.attn_compressor_gate.weight"),
                    dims: vec![hidden as u64, head_dim as u64],
                    ggml_type: GgmlType::Q8_0,
                    data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
                });
            }
            dst.push(TensorEntry {
                name: format!("blk.{i}.indexer.attn_k.weight"),
                dims: vec![head_dim as u64, idx_hd as u64],
                ggml_type: GgmlType::Q8_0,
                data: gen_q8_0(&mut rng, idx_hd, head_dim, 0.12),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.indexer.k_norm.weight"),
                dims: vec![idx_hd as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, idx_hd, 0.05, 1.0),
            });
        }

        if idx_sources.contains(&(i as u32)) {
            dst.push(TensorEntry {
                name: format!("blk.{i}.indexer.attn_q_b.weight"),
                dims: vec![q_rank as u64, (idx_nh * idx_hd) as u64],
                ggml_type: GgmlType::Q8_0,
                data: gen_q8_0(&mut rng, idx_nh * idx_hd, q_rank, 0.12),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.indexer.proj.weight"),
                dims: vec![hidden as u64, idx_nh as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, idx_nh * hidden, 0.15, 0.0),
            });
        }

        if ple_layers.contains(&(i as u32)) {
            let concat_w = ple_n_heads * ple_head_dim; // 6144
            dst.push(TensorEntry {
                name: format!("blk.{i}.engram_kv.weight"),
                dims: vec![concat_w as u64, ((hc_mult + 1) * hidden) as u64],
                ggml_type: GgmlType::Q8_0,
                data: gen_q8_0(&mut rng, (hc_mult + 1) * hidden, concat_w, 0.04),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.engram_gate.weight"),
                dims: vec![hidden as u64, hc_mult as u64],
                ggml_type: GgmlType::F32,
                data: gen_f32(&mut rng, hc_mult * hidden, 0.1, 1.0),
            });
        }

        dst.push(TensorEntry {
            name: format!("blk.{i}.ffn_norm.weight"),
            dims: vec![hidden as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, hidden, 0.05, 1.0),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.ffn_gate_inp.weight"),
            dims: vec![hidden as u64, n_exp as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, n_exp * hidden, 0.15, 0.0),
        });
        // Exact T0 name: `exp_probs_b.bias`
        let exp_probs_b_bytes = gen_f32(&mut rng, n_exp, 0.05, 0.0);
        dst.push(TensorEntry {
            name: format!("blk.{i}.exp_probs_b.bias"),
            dims: vec![n_exp as u64],
            ggml_type: GgmlType::F32,
            data: exp_probs_b_bytes.clone(),
        });
        match opts.vl_bias_mode {
            SyntheticVlBiasMode::Layer5Only => {
                if i == 5 {
                    // Optional vision router bias parsed & retained for v2a!
                    dst.push(TensorEntry {
                        name: format!("blk.{i}.exp_probs_b_vl.bias"),
                        dims: vec![n_exp as u64],
                        ggml_type: GgmlType::F32,
                        data: gen_f32(&mut rng, n_exp, 0.05, 0.0),
                    });
                }
            }
            SyntheticVlBiasMode::AllLayersEqualToText => {
                dst.push(TensorEntry {
                    name: format!("blk.{i}.exp_probs_b_vl.bias"),
                    dims: vec![n_exp as u64],
                    ggml_type: GgmlType::F32,
                    data: exp_probs_b_bytes,
                });
            }
            SyntheticVlBiasMode::AllLayersDistinct => {
                // Strong deterministic bias shift that flips routed experts on image tokens
                // without consuming from the shared backbone `rng`.
                let mut vl_bytes = Vec::with_capacity(n_exp * 4);
                for e in 0..n_exp {
                    let rotated = (e + i) % n_exp;
                    let val = (rotated as f32 - 3.5) * 2.5;
                    vl_bytes.extend_from_slice(&val.to_le_bytes());
                }
                dst.push(TensorEntry {
                    name: format!("blk.{i}.exp_probs_b_vl.bias"),
                    dims: vec![n_exp as u64],
                    ggml_type: GgmlType::F32,
                    data: vl_bytes,
                });
            }
        }

        // Mix IQ1_M (even layers) and IQ2_XXS (odd layers) routed MoE weights!
        let moe_scale = opts.routed_moe_scale;
        if i % 2 == 0 {
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_gate_exps.weight"),
                dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                ggml_type: GgmlType::Iq1M,
                data: gen_iq1_m(&mut rng, n_exp, exp_ff, hidden, moe_scale, hi),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_up_exps.weight"),
                dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                ggml_type: GgmlType::Iq1M,
                data: gen_iq1_m(&mut rng, n_exp, exp_ff, hidden, moe_scale, hi),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_down_exps.weight"),
                dims: vec![exp_ff as u64, hidden as u64, n_exp as u64],
                ggml_type: GgmlType::Iq1M,
                data: gen_iq1_m(&mut rng, n_exp, hidden, exp_ff, moe_scale, hi),
            });
        } else {
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_gate_exps.weight"),
                dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                ggml_type: GgmlType::Iq2Xxs,
                data: gen_iq2_xxs(&mut rng, n_exp, exp_ff, hidden, moe_scale, hi),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_up_exps.weight"),
                dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                ggml_type: GgmlType::Iq2Xxs,
                data: gen_iq2_xxs(&mut rng, n_exp, exp_ff, hidden, moe_scale, hi),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_down_exps.weight"),
                dims: vec![exp_ff as u64, hidden as u64, n_exp as u64],
                ggml_type: GgmlType::Iq2Xxs,
                data: gen_iq2_xxs(&mut rng, n_exp, hidden, exp_ff, moe_scale, hi),
            });
        }

        let shexp_scale = opts.shared_expert_scale;
        dst.push(TensorEntry {
            name: format!("blk.{i}.ffn_gate_shexp.weight"),
            dims: vec![hidden as u64, exp_ff as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0_impl(&mut rng, exp_ff, hidden, shexp_scale, hi),
        });
        dst.push(TensorEntry {
            name: format!("blk.{i}.ffn_up_shexp.weight"),
            dims: vec![hidden as u64, exp_ff as u64],
            ggml_type: GgmlType::Q8_0,
            data: gen_q8_0_impl(&mut rng, exp_ff, hidden, shexp_scale, hi),
        });
        dst.push(if opts.zero_mean_q5_k {
            TensorEntry {
                name: format!("blk.{i}.ffn_down_shexp.weight"),
                dims: vec![exp_ff as u64, hidden as u64],
                ggml_type: GgmlType::Q8_0,
                data: gen_q8_0_impl(&mut rng, hidden, exp_ff, shexp_scale, true),
            }
        } else {
            TensorEntry {
                name: format!("blk.{i}.ffn_down_shexp.weight"),
                dims: vec![exp_ff as u64, hidden as u64],
                ggml_type: GgmlType::Q5_K,
                data: gen_q5_k(&mut rng, hidden, exp_ff, shexp_scale),
            }
        });
    }

    let total_backbone_tensors = (shard1_tensors.len() + shard2_tensors.len()) as i32;

    // Minimal valid GPT-2 BPE vocabulary (64 tokens)
    let mut vocab_tokens = Vec::with_capacity(vocab);
    let mut token_types = Vec::with_capacity(vocab);
    vocab_tokens.push("<｜begin▁of▁sentence｜>".to_owned());
    token_types.push(3i32); // CONTROL
    vocab_tokens.push("<｜end▁of▁sentence｜>".to_owned());
    token_types.push(3i32);
    for t in 2..vocab {
        vocab_tokens.push(format!("tok_{t}"));
        token_types.push(1i32); // NORMAL
    }

    let shard1_kvs = vec![
        ("general.architecture", KvVal::Str("deepseek41".to_owned())),
        ("general.alignment", KvVal::U32(32)),
        ("split.no", KvVal::U16(0)),
        ("split.count", KvVal::U16(2)),
        ("split.tensors.count", KvVal::I32(total_backbone_tensors)),
        ("deepseek41.context_length", KvVal::U32(512)),
        ("deepseek41.embedding_length", KvVal::U32(hidden as u32)),
        ("deepseek41.block_count", KvVal::U32(num_layers as u32)),
        ("deepseek41.feed_forward_length", KvVal::U32(0)),
        ("deepseek41.attention.head_count", KvVal::U32(n_head as u32)),
        ("deepseek41.attention.head_count_kv", KvVal::U32(1)),
        (
            "deepseek41.attention.key_length",
            KvVal::U32(head_dim as u32),
        ),
        (
            "deepseek41.attention.value_length",
            KvVal::U32(head_dim as u32),
        ),
        (
            "deepseek41.attention.layer_norm_rms_epsilon",
            KvVal::F32(1e-20),
        ),
        (
            "deepseek41.attention.q_lora_rank",
            KvVal::U32(q_rank as u32),
        ),
        (
            "deepseek41.attention.sliding_window",
            KvVal::U32(swa as u32),
        ),
        (
            "deepseek41.attention.output_group_count",
            KvVal::U32(o_groups as u32),
        ),
        (
            "deepseek41.attention.output_lora_rank",
            KvVal::U32(o_rank as u32),
        ),
        (
            "deepseek41.attention.compress_ratios",
            KvVal::ArrU32(compress_ratios.to_vec()),
        ),
        (
            "deepseek41.attention.compress_rope_freq_base",
            KvVal::F32(100_000.0),
        ),
        (
            "deepseek41.attention.kv_source_layers",
            KvVal::ArrU32(kv_sources.to_vec()),
        ),
        (
            "deepseek41.attention.indexer.head_count",
            KvVal::U32(idx_nh as u32),
        ),
        (
            "deepseek41.attention.indexer.key_length",
            KvVal::U32(idx_hd as u32),
        ),
        (
            "deepseek41.attention.indexer.top_k",
            KvVal::U32(idx_top_k as u32),
        ),
        (
            "deepseek41.attention.indexer.source_layers",
            KvVal::ArrU32(idx_sources.to_vec()),
        ),
        (
            "deepseek41.attention.indexer.candidate_source_layer",
            KvVal::I32(cand_src),
        ),
        (
            "deepseek41.attention.indexer.candidate_top_k_blocks",
            KvVal::U32(cand_topk_blocks as u32),
        ),
        (
            "deepseek41.attention.indexer.candidate_block_size",
            KvVal::U32(cand_bs as u32),
        ),
        (
            "deepseek41.hyper_connection.count",
            KvVal::U32(hc_mult as u32),
        ),
        (
            "deepseek41.hyper_connection.sinkhorn_iterations",
            KvVal::U32(20),
        ),
        ("deepseek41.hyper_connection.epsilon", KvVal::F32(1e-6)),
        ("deepseek41.hash_layer_count", KvVal::U32(0)),
        ("deepseek41.expert_count", KvVal::U32(n_exp as u32)),
        (
            "deepseek41.expert_used_count",
            KvVal::U32(n_exp_used as u32),
        ),
        (
            "deepseek41.expert_feed_forward_length",
            KvVal::U32(exp_ff as u32),
        ),
        ("deepseek41.expert_shared_count", KvVal::U32(1)),
        ("deepseek41.expert_gating_func", KvVal::U32(4)),
        ("deepseek41.expert_weights_norm", KvVal::Bool(true)),
        ("deepseek41.expert_weights_scale", KvVal::F32(1.5)),
        ("deepseek41.expert_group_count", KvVal::U32(2)),
        ("deepseek41.expert_group_used_count", KvVal::U32(1)),
        ("deepseek41.swiglu_clamp_exp", KvVal::F32(10.0)),
        ("deepseek41.swiglu_clamp_shexp", KvVal::F32(10.0)),
        (
            "deepseek41.rope.dimension_count",
            KvVal::U32(rotary_dim as u32),
        ),
        ("deepseek41.rope.freq_base", KvVal::F32(10_000.0)),
        (
            "deepseek41.rope.scaling.type",
            KvVal::Str("yarn".to_owned()),
        ),
        ("deepseek41.rope.scaling.factor", KvVal::F32(4.0)),
        (
            "deepseek41.rope.scaling.original_context_length",
            KvVal::U32(128),
        ),
        ("deepseek41.rope.scaling.finetuned", KvVal::Bool(true)),
        ("deepseek41.rope.scaling.yarn_ext_factor", KvVal::F32(1.0)),
        ("deepseek41.rope.scaling.yarn_attn_factor", KvVal::F32(1.0)),
        ("deepseek41.rope.scaling.yarn_beta_fast", KvVal::F32(32.0)),
        ("deepseek41.rope.scaling.yarn_beta_slow", KvVal::F32(1.0)),
        ("deepseek41.ple.layers", KvVal::ArrU32(ple_layers)),
        ("deepseek41.ple.ngram_size", KvVal::U32(ple_ngram as u32)),
        (
            "deepseek41.ple.heads_per_ngram",
            KvVal::U32(ple_heads_per_ngram as u32),
        ),
        (
            "deepseek41.embedding_length_per_layer_input",
            KvVal::U32(ple_head_dim as u32),
        ),
        (
            "deepseek41.ple.layer_multipliers",
            KvVal::ArrU64(layer_multipliers),
        ),
        ("deepseek41.ple.head_offsets", KvVal::ArrU64(head_offsets)),
        (
            "deepseek41.ple.head_vocab_sizes",
            KvVal::ArrU64(head_vocab_sizes),
        ),
        ("deepseek41.engram.pad_token_id", KvVal::U32(0)),
        ("deepseek41.engram.token_map", KvVal::ArrI32(token_map)),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".to_owned())),
        ("tokenizer.ggml.pre", KvVal::Str("deepseek-v3".to_owned())),
        ("tokenizer.ggml.tokens", KvVal::ArrStr(vocab_tokens)),
        ("tokenizer.ggml.merges", KvVal::ArrStr(Vec::new())),
        ("tokenizer.ggml.token_type", KvVal::ArrI32(token_types)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(0)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(1)),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.add_eos_token", KvVal::Bool(false)),
    ];

    let shard2_kvs = vec![
        ("general.alignment", KvVal::U32(32)),
        ("split.no", KvVal::U16(1)),
        ("split.count", KvVal::U16(2)),
        ("split.tensors.count", KvVal::I32(total_backbone_tensors)),
    ];

    let shard1_path = dir.join("dsv41-synth-00001-of-00002.gguf");
    let shard2_path = dir.join("dsv41-synth-00002-of-00002.gguf");
    let ple_path = dir.join("Engram-IQ4_NL.gguf");

    write_gguf_file(&shard1_path, &shard1_kvs, &shard1_tensors);
    write_gguf_file(&shard2_path, &shard2_kvs, &shard2_tensors);

    // Standalone PLE-only Engram-IQ4_NL.gguf shard (`144 B/row` IQ4_NL)
    if opts.engram_seed_xor != 0 {
        rng.0 = (rng.0 ^ opts.engram_seed_xor) | 1;
    }
    let ple_tensor = TensorEntry {
        name: PLE_TENSOR_NAME.to_owned(),
        dims: vec![ple_head_dim as u64, total_ple_rows],
        ggml_type: GgmlType::Iq4Nl,
        data: gen_iq4_nl(&mut rng, total_ple_rows as usize, ple_head_dim, 0.2),
    };
    let ple_kvs = vec![("general.alignment", KvVal::U32(32))];
    write_gguf_file(&ple_path, &ple_kvs, &[ple_tensor]);

    shard1_path
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite logit {x} vs {y}"
        );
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

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
fn synthetic_6l_full_parity_snapshots_batching_taps_and_engram() {
    let tmp = TempModelDir::new("full");
    let shard1 = build_synthetic_6l_fixture(&tmp.dir);

    let model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024, // 512 KiB bounded cache
            engram_pread_threads: 16,
            tap_layers: vec![4, 5],
            max_batch_tokens: 128,
            ..Default::default()
        },
    )
    .expect("open synthetic 6L DeepSeek-V4.1-Flash GGUF");

    // Verify metadata, external Engram separation, bias_vl retention, and budget helpers.
    assert_eq!(model.config().num_layers, 6);
    assert_eq!(model.weights().shard_buffers.len(), 2);
    assert!(model.weights().backbone_weight_bytes > 0);
    assert!(model.weights().engram_nvme_bytes > 0);
    assert!(model.weights().layers[5].exp_probs_b_vl.is_some());
    assert!(model.weights().layers[0].exp_probs_b_vl.is_none());
    assert!(model.weights().layers[2]
        .kv_source
        .as_ref()
        .unwrap()
        .attn_compressor_gate
        .is_some());
    assert!(model.weights().layers[4]
        .kv_source
        .as_ref()
        .unwrap()
        .attn_compressor_gate
        .is_none());
    assert!(DeepSeekV4FlashConfig::session_state_bytes(model.config(), 512, 128) > 0);

    let store = model.engram_store().expect("external IQ4_NL Engram store");
    assert_eq!(store.pread_worker_count(), 16);
    assert_eq!(store.table_count(), 2);
    assert_eq!(store.row_bytes(0).unwrap(), 144);
    let mut raw_row = vec![0u8; 144];
    store.read_row_raw(0, 0, &mut raw_row).unwrap();

    // Deterministic 140-token prompt crossing pos=127->128->129->130 SWA boundary
    // plus pos % 2 == 1 and pos % 8 == 3 tails!
    let tokens: Vec<u32> = (0..140).map(|i| ((i * 13 + 7) % 62 + 2) as u32).collect();

    // -----------------------------------------------------------------------
    // 1. M = 1 token-by-token reference across pos = 0..140
    // -----------------------------------------------------------------------
    let mut ref_state = model.new_state(512).unwrap();
    assert!(ref_state.is_demand_paged());
    let mut ref_logits_per_pos: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
    let mut ref_taps_l4: Vec<f32> = Vec::new();
    let mut ref_taps_l5: Vec<f32> = Vec::new();
    let mut snap_at_13: Option<DeepSeekV4PrefixSnapshot> = None;
    let mut snap_at_131: Option<DeepSeekV4PrefixSnapshot> = None;

    for (pos, &tok) in tokens.iter().enumerate() {
        let out = model.decode_step(&mut ref_state, tok).unwrap();
        assert_eq!(out.logit_rows, 1);
        assert_eq!(out.logits.len(), model.config().vocab_size);
        ref_logits_per_pos.push(out.logits);
        ref_taps_l4.extend_from_slice(&out.hidden_taps[&4]);
        ref_taps_l5.extend_from_slice(&out.hidden_taps[&5]);
        if pos + 1 == 13 {
            assert_eq!(ref_state.seq_len(), 13);
            assert_eq!(ref_state.partial_candidate_block_fill(), 5); // 13 % 8 == 5
            snap_at_13 = Some(model.capture_prefix_snapshot(&ref_state).unwrap());
        }
        if pos + 1 == 131 {
            assert_eq!(ref_state.seq_len(), 131);
            assert_eq!(ref_state.partial_candidate_block_fill(), 3); // 131 % 8 == 3
            snap_at_131 = Some(model.capture_prefix_snapshot(&ref_state).unwrap());
        }
    }

    // -----------------------------------------------------------------------
    // 2. Chunked prefill parity (chunk_size = 7, 16, 64) vs M = 1 across 0..140
    // -----------------------------------------------------------------------
    for &chunk_size in &[7usize, 16, 64] {
        let mut st = model.new_state(512).unwrap();
        let out = model
            .prefill(&mut st, &tokens, chunk_size, DeepSeekV4LogitMode::AllTokens)
            .unwrap();
        assert_eq!(out.logit_rows, tokens.len());
        let vocab = model.config().vocab_size;
        for (pos, expected) in ref_logits_per_pos.iter().enumerate().take(tokens.len()) {
            let got = &out.logits[pos * vocab..(pos + 1) * vocab];
            let cos = cosine_similarity(got, expected);
            assert!(
                cos >= 0.9999,
                "chunk_size={chunk_size} pos={pos}: cos_sim={cos} < 0.9999"
            );
            assert_eq!(
                argmax(got),
                argmax(expected),
                "chunk_size={chunk_size} pos={pos}: greedy token mismatch"
            );
        }
        // Verify DSpark hidden-state tap parity (`0.25 * sum_s x`) on [4, 5]!
        let cos_l4 = cosine_similarity(&out.hidden_taps[&4], &ref_taps_l4);
        let cos_l5 = cosine_similarity(&out.hidden_taps[&5], &ref_taps_l5);
        assert!(cos_l4 >= 0.9999, "L4 tap cos_sim={cos_l4} < 0.9999");
        assert!(cos_l5 >= 0.9999, "L5 tap cos_sim={cos_l5} < 0.9999");
    }

    // -----------------------------------------------------------------------
    // 3. Prefix snapshot capture/restore + binary codec round-trip at pos=13 & pos=131
    // -----------------------------------------------------------------------
    for (cut, snap_opt) in [(13usize, snap_at_13), (131usize, snap_at_131)] {
        let snap = snap_opt.expect("snapshot captured");
        let encoded = snap.to_bytes();
        let decoded = DeepSeekV4PrefixSnapshot::from_bytes(&encoded).expect("decode snapshot");
        assert_eq!(decoded, snap);

        let mut restored = model.new_state(512).unwrap();
        model
            .restore_prefix_snapshot(&mut restored, &decoded)
            .unwrap();
        assert_eq!(restored.seq_len(), cut);

        // Continue decoding remaining tokens and verify 100.0% greedy & logit parity!
        for pos in cut..tokens.len() {
            let out = model.decode_step(&mut restored, tokens[pos]).unwrap();
            let expected = &ref_logits_per_pos[pos];
            let cos = cosine_similarity(&out.logits, expected);
            assert!(
                cos >= 0.99999,
                "snapshot cut={cut} pos={pos}: cos_sim={cos} < 0.99999"
            );
            assert_eq!(
                argmax(&out.logits),
                argmax(expected),
                "snapshot cut={cut} pos={pos}: greedy token mismatch"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 4. Multi-sequence batched step parity (`c = 4` concurrent lanes vs `c = 1`)
    // -----------------------------------------------------------------------
    let mut lane_states = [
        model.new_state(512).unwrap(),
        model.new_state(512).unwrap(),
        model.new_state(512).unwrap(),
        model.new_state(512).unwrap(),
    ];
    let lane_prefixes: [usize; 4] = [1, 13, 65, 131];
    for (st, &pref) in lane_states.iter_mut().zip(lane_prefixes.iter()) {
        model
            .prefill(
                st,
                &tokens[..pref],
                32,
                DeepSeekV4LogitMode::LastTokenPerLane,
            )
            .unwrap();
    }
    let next_toks: [[u32; 1]; 4] = [[tokens[1]], [tokens[13]], [tokens[65]], [tokens[131]]];
    let [s0, s1, s2, s3] = &mut lane_states;
    let mut batch_lanes: [(&mut _, &[u32]); 4] = [
        (s0, &next_toks[0]),
        (s1, &next_toks[1]),
        (s2, &next_toks[2]),
        (s3, &next_toks[3]),
    ];
    let batch_out = model
        .forward_batch(&mut batch_lanes, DeepSeekV4LogitMode::LastTokenPerLane)
        .unwrap();
    for (idx, &pref) in lane_prefixes.iter().enumerate() {
        let expected = &ref_logits_per_pos[pref];
        let cos = cosine_similarity(&batch_out[idx].logits, expected);
        assert!(
            cos >= 0.9999,
            "batch c=4 lane={idx} pos={pref}: cos_sim={cos} < 0.9999"
        );
        assert_eq!(
            argmax(&batch_out[idx].logits),
            argmax(expected),
            "batch c=4 lane={idx} pos={pref}: greedy mismatch"
        );
    }

    // -----------------------------------------------------------------------
    // 5. External IQ4_NL Engram Clock-LRU hit/miss/eviction/shrink + async prefetch parity
    // -----------------------------------------------------------------------
    store.clear_cache();
    let ticket = model
        .prefetch_engram_tokens(&tokens[..16], &[])
        .expect("prefetch ticket");
    let pre_stats = ticket.wait().expect("prefetch complete");
    assert!(pre_stats.unique_disk_reads > 0);

    let mut st_warm = model.new_state(512).unwrap();
    let warm_out = model
        .prefill(
            &mut st_warm,
            &tokens[..16],
            16,
            DeepSeekV4LogitMode::LastTokenPerLane,
        )
        .unwrap();
    // All 16 tokens were prefetched into Clock-LRU -> zero misses!
    assert_eq!(warm_out.engram_stats.misses, 0);
    assert!(warm_out.engram_stats.hits > 0);
    assert!(cosine_similarity(&warm_out.logits, &ref_logits_per_pos[15]) >= 0.9999);

    // Shrink cache aggressively under simulated UMA pressure and verify exact forward parity!
    let freed = model.shrink_engram_cache_to_bytes(4096);
    assert!(
        freed > 0,
        "expected shrink_engram_cache_to_bytes to free bytes"
    );
    let stats_after = model.engram_cache_stats().unwrap();
    assert!(stats_after.capacity <= 4096 / blocks::engram::raw_engram_cache_slot_bytes(144));

    let mut st_shrunk = model.new_state(512).unwrap();
    let shrunk_out = model
        .prefill(
            &mut st_shrunk,
            &tokens[..16],
            16,
            DeepSeekV4LogitMode::LastTokenPerLane,
        )
        .unwrap();
    assert!(shrunk_out.engram_stats.misses > 0);
    assert!(cosine_similarity(&shrunk_out.logits, &ref_logits_per_pos[15]) >= 0.9999);
    assert_eq!(argmax(&shrunk_out.logits), argmax(&ref_logits_per_pos[15]));
}

#[test]
fn synthetic_6l_eval_ppl_chunk_parity_validation_and_non_destructive_cache_eviction() {
    let tmp = TempModelDir::new("eval-ppl");
    let shard1 = build_synthetic_6l_fixture(&tmp.dir);

    let model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            ..Default::default()
        },
    )
    .expect("open synthetic 6L model");

    // 1. Input validation: reject < 2 tokens, chunk_tokens == 0, out-of-vocab token, > max_context_length.
    assert!(model.eval_ppl(&[], 16).is_err());
    assert!(model.eval_ppl(&[2], 16).is_err());
    assert!(model.eval_ppl(&[2, 3, 4], 0).is_err());
    let oob_tok = model.config().vocab_size as u32;
    assert!(model.eval_ppl(&[2, oob_tok], 16).is_err());
    let too_long = vec![2u32; model.config().max_context_length + 2];
    assert!(model.eval_ppl(&too_long, 16).is_err());

    // 2. Teacher-forced perplexity parity across chunk_tokens = 1 (FP32 GEMV),
    //    chunk_tokens = 4 (skinny HMMA), and chunk_tokens = 16 (general HMMA),
    //    plus exact agreement with manual token-by-token decode_step logits.
    let tokens: Vec<u32> = (0..33).map(|i| ((i * 11 + 5) % 62 + 2) as u32).collect();
    let ppl_c1 = model.eval_ppl(&tokens, 1).expect("eval_ppl chunk=1");
    let ppl_c4 = model.eval_ppl(&tokens, 4).expect("eval_ppl chunk=4");
    let ppl_c16 = model.eval_ppl(&tokens, 16).expect("eval_ppl chunk=16");

    assert_eq!(ppl_c1.token_count, tokens.len() - 1);
    assert_eq!(ppl_c4.token_count, tokens.len() - 1);
    assert_eq!(ppl_c16.token_count, tokens.len() - 1);
    for (label, r) in [("c1", ppl_c1), ("c4", ppl_c4), ("c16", ppl_c16)] {
        assert!(
            r.total_nll.is_finite()
                && r.total_nll > 0.0
                && r.mean_nll.is_finite()
                && r.perplexity.is_finite()
                && r.perplexity > 0.0,
            "{label}: non-finite or non-positive report: {r:?}"
        );
    }

    // Exact FP64 agreement between eval_ppl(chunk=1) and manual decode_step NLL.
    let mut manual_state = model.new_state(tokens.len()).expect("manual state");
    let mut manual_total_nll = 0.0f64;
    for pos in 0..(tokens.len() - 1) {
        let out = model
            .decode_step(&mut manual_state, tokens[pos])
            .expect("manual decode_step");
        let max_l = out
            .logits
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = out
            .logits
            .iter()
            .map(|&v| (f64::from(v) - max_l).exp())
            .sum();
        let target = tokens[pos + 1] as usize;
        manual_total_nll += (max_l + sum_exp.ln()) - f64::from(out.logits[target]);
    }
    let manual_mean_nll = manual_total_nll / ((tokens.len() - 1) as f64);
    assert!(
        (ppl_c1.mean_nll - manual_mean_nll).abs() < 1e-10,
        "eval_ppl(c1) mean_nll={} != manual={}",
        ppl_c1.mean_nll,
        manual_mean_nll
    );

    // Cross-schedule parity: M=1 (FP32 GEMV) vs M=4/M=16 (FP16-activation HMMA)
    // stays within 1e-3 relative mean_nll and 5e-3 relative perplexity.
    for (label, report) in [("c4", ppl_c4), ("c16", ppl_c16)] {
        let mean_rel = (ppl_c1.mean_nll - report.mean_nll).abs() / ppl_c1.mean_nll.abs().max(1.0);
        let ppl_rel =
            (ppl_c1.perplexity - report.perplexity).abs() / ppl_c1.perplexity.abs().max(1.0);
        assert!(
            mean_rel < 1e-3,
            "{label}: mean_nll relative diff {mean_rel} >= 1e-3 (c1={} vs {label}={})",
            ppl_c1.mean_nll,
            report.mean_nll
        );
        assert!(
            ppl_rel < 5e-3,
            "{label}: perplexity relative diff {ppl_rel} >= 5e-3 (c1={} vs {label}={})",
            ppl_c1.perplexity,
            report.perplexity
        );
    }

    // 3. Non-destructive Engram cache eviction & clear on model preserve full capacity.
    let before = model.engram_cache_stats().expect("engram stats");
    assert!(before.len > 0);
    let cap = before.capacity;
    let evicted = model.evict_engram_cache_bytes(10 * 144);
    assert_eq!(evicted, 10 * 144);
    let after_evict = model.engram_cache_stats().expect("engram stats");
    assert_eq!(after_evict.capacity, cap);
    assert_eq!(after_evict.len, before.len - 10);

    model.clear_engram_cache();
    let after_clear = model.engram_cache_stats().expect("engram stats");
    assert_eq!(after_clear.capacity, cap);
    assert_eq!(after_clear.len, 0);

    // Re-running eval_ppl refills the cache normally and reproduces the same perplexity.
    let ppl_after_clear = model.eval_ppl(&tokens, 16).expect("eval_ppl after clear");
    assert!((ppl_after_clear.mean_nll - ppl_c16.mean_nll).abs() < 1e-6);
    let refilled = model.engram_cache_stats().expect("engram stats");
    assert_eq!(refilled.capacity, cap);
    assert!(refilled.len > 0);
}

#[test]
fn synthetic_6l_streamed_moe_slot_pool_matches_full_resident_100_percent() {
    let tmp = TempModelDir::new("streamed-moe");
    let shard1 = build_synthetic_6l_fixture(&tmp.dir);

    let full_model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            expert_residency: deepseek_v4_flash::ExpertResidencyPolicy::ForceResident,
            ..Default::default()
        },
    )
    .expect("open FullResident synthetic 6L model");
    assert!(!full_model.is_moe_streamed());

    // Compute exact per-layer routed expert byte geometry to size tight (slots == top_k),
    // half (50%), and identity full-capacity (slots == num_experts) streamed pools.
    let shards =
        deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(&shard1, &[]).expect("shards");
    let specs = full_model
        .config()
        .moe_layer_specs(&shards)
        .expect("moe_layer_specs");
    assert_eq!(specs.len(), full_model.config().num_layers);
    let min_cap_bytes: usize = specs.iter().map(|s| s.top_k * s.bytes_per_expert).sum();
    let half_cap_bytes: usize = specs
        .iter()
        .map(|s| (s.num_experts / 2).max(s.top_k) * s.bytes_per_expert)
        .sum();
    let full_cap_bytes: usize = specs
        .iter()
        .map(|s| s.num_experts * s.bytes_per_expert)
        .sum();

    // Golden FullResident outputs across:
    //  (a) M = 20 > 16 prefill (exercises Grouped HMMA wave path),
    //  (b) 4 sequential M = 1 decode steps (exercises Indirect GEMV wave path),
    //  (c) c = 2 continuous batching (`forward_batch`).
    let prefill_toks: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % 60 + 2) as u32).collect();
    let decode_toks: [u32; 4] = [11, 23, 37, 41];
    let batch_lane0: [u32; 3] = [5, 19, 29];
    let batch_lane1: [u32; 2] = [13, 31];

    let mut ref_state = full_model.new_state(256).expect("ref state");
    let ref_prefill = full_model
        .prefill(
            &mut ref_state,
            &prefill_toks,
            20,
            DeepSeekV4LogitMode::AllTokens,
        )
        .expect("ref prefill M=20");
    let mut ref_decodes = Vec::new();
    for &t in &decode_toks {
        ref_decodes.push(
            full_model
                .decode_step(&mut ref_state, t)
                .expect("ref decode"),
        );
    }
    let mut ref_b0 = full_model.new_state(256).expect("ref b0");
    let mut ref_b1 = full_model.new_state(256).expect("ref b1");
    let ref_batch = full_model
        .forward_batch(
            &mut [
                (&mut ref_b0, &batch_lane0[..]),
                (&mut ref_b1, &batch_lane1[..]),
            ],
            DeepSeekV4LogitMode::LastTokenPerLane,
        )
        .expect("ref c=2 batch");

    let assert_logits_exact = |label: &str, actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
        let max_abs = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-4,
            "{label}: max_abs={max_abs} >= 1e-4 (cos={})",
            cosine_similarity(actual, expected)
        );
        let vocab = full_model.config().vocab_size;
        let rows = actual.len() / vocab;
        for r in 0..rows {
            let a_row = &actual[r * vocab..(r + 1) * vocab];
            let e_row = &expected[r * vocab..(r + 1) * vocab];
            assert_eq!(
                argmax(a_row),
                argmax(e_row),
                "{label}: row {r} greedy token mismatch"
            );
        }
    };

    // Exercise all 3 streamed regimes:
    //  1. tight (`slots == top_k == 2`): forces continuous multi-wave NVMe reload + eviction!
    //  2. half (`slots == 4`): mixed hits + multi-wave misses!
    //  3. identity (`slots == num_experts == 8`): full-capacity in-place promotion!
    for (label, cap_bytes, expect_smaller_uma, expect_identity) in [
        ("tight_slots_eq_topk", min_cap_bytes, true, false),
        ("half_slots", half_cap_bytes, true, false),
        ("identity_full_cap", full_cap_bytes, false, true),
    ] {
        let streamed = DeepSeekV4FlashModel::open(
            &shard1,
            DeepSeekV4OpenOptions {
                engram_cache_bytes: 512 * 1024,
                engram_pread_threads: 4,
                max_batch_tokens: 64,
                expert_residency: deepseek_v4_flash::ExpertResidencyPolicy::CappedBytes(cap_bytes),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{label}: open streamed model failed: {e}"));

        assert!(streamed.is_moe_streamed(), "{label}: must be streamed");
        assert_eq!(
            streamed.residency_plan().is_identity_full_capacity(),
            expect_identity,
            "{label}: unexpected identity_full_capacity"
        );
        if expect_smaller_uma {
            assert!(
                streamed.resident_weight_bytes() < full_model.resident_weight_bytes(),
                "{label}: streamed resident_weight_bytes ({}) must be < FullResident ({})",
                streamed.resident_weight_bytes(),
                full_model.resident_weight_bytes()
            );
        }

        let mut st = streamed.new_state(256).expect("streamed state");
        let got_prefill = streamed
            .prefill(&mut st, &prefill_toks, 20, DeepSeekV4LogitMode::AllTokens)
            .unwrap_or_else(|e| panic!("{label}: prefill M=20 failed: {e}"));
        assert_logits_exact(
            &format!("{label}/prefill_m20"),
            &got_prefill.logits,
            &ref_prefill.logits,
        );

        for (step, &t) in decode_toks.iter().enumerate() {
            let got = streamed
                .decode_step(&mut st, t)
                .unwrap_or_else(|e| panic!("{label}: decode step {step} failed: {e}"));
            assert_logits_exact(
                &format!("{label}/decode_{step}"),
                &got.logits,
                &ref_decodes[step].logits,
            );
        }

        let mut sb0 = streamed.new_state(256).expect("sb0");
        let mut sb1 = streamed.new_state(256).expect("sb1");
        let got_batch = streamed
            .forward_batch(
                &mut [(&mut sb0, &batch_lane0[..]), (&mut sb1, &batch_lane1[..])],
                DeepSeekV4LogitMode::LastTokenPerLane,
            )
            .unwrap_or_else(|e| panic!("{label}: c=2 batch failed: {e}"));
        assert_logits_exact(
            &format!("{label}/batch_lane0"),
            &got_batch[0].logits,
            &ref_batch[0].logits,
        );
        assert_logits_exact(
            &format!("{label}/batch_lane1"),
            &got_batch[1].logits,
            &ref_batch[1].logits,
        );

        if expect_identity {
            // Identity-mode layers that saw all experts promote to zero-sync resident dispatch;
            // re-running decode after promotion must still match FullResident 100%.
            assert!(
                streamed.promoted_streamed_layer_count() > 0,
                "{label}: expected at least one layer to complete identity promotion"
            );
            let mut st_post = streamed.new_state(256).expect("post-promote state");
            let post_out = streamed
                .prefill(
                    &mut st_post,
                    &prefill_toks,
                    20,
                    DeepSeekV4LogitMode::AllTokens,
                )
                .expect("post-promote prefill");
            assert_logits_exact(
                &format!("{label}/post_promote_prefill"),
                &post_out.logits,
                &ref_prefill.logits,
            );
        }

        // Export hotset profile and verify prewarm into a fresh streamed model works cleanly.
        let hotset = streamed
            .export_hotset_profile("synthetic-6l-digest")
            .expect("export hotset profile");
        assert_eq!(hotset.num_layers, full_model.config().num_layers);
        assert_eq!(hotset.num_experts, full_model.config().moe.num_experts);
        assert!(
            streamed.streamed_routed_tokens() >= (prefill_toks.len() + decode_toks.len()) as u64
        );

        if label == "half_slots" {
            let prewarmed = DeepSeekV4FlashModel::open(
                &shard1,
                DeepSeekV4OpenOptions {
                    engram_cache_bytes: 512 * 1024,
                    engram_pread_threads: 4,
                    max_batch_tokens: 64,
                    expert_residency: deepseek_v4_flash::ExpertResidencyPolicy::CappedBytes(
                        cap_bytes,
                    ),
                    hotset_profile: Some(hotset),
                    ..Default::default()
                },
            )
            .expect("open prewarmed streamed model");
            let mut st_pw = prewarmed.new_state(256).expect("prewarmed state");
            let pw_out = prewarmed
                .prefill(
                    &mut st_pw,
                    &prefill_toks,
                    20,
                    DeepSeekV4LogitMode::AllTokens,
                )
                .expect("prewarmed prefill");
            assert_logits_exact("half_slots/prewarmed", &pw_out.logits, &ref_prefill.logits);
        }
    }
}

fn gen_synthetic_image_embeddings(seed: u64, token_count: usize, hidden_size: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(token_count * hidden_size);
    for _ in 0..(token_count * hidden_size) {
        out.push(rng.next_f32(0.35));
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn synthetic_6l_multimodal_router_bias_vl_and_mixed_batch_parity() {
    let tmp_distinct = TempModelDir::new("mm-vl-distinct");
    let tmp_equal = TempModelDir::new("mm-vl-equal");
    let shard_distinct = build_synthetic_6l_fixture_with_options(
        &tmp_distinct.dir,
        SyntheticFixtureOptions {
            vl_bias_mode: SyntheticVlBiasMode::AllLayersDistinct,
            engram_seed_xor: 0,
            // Zero-mean Q5_K + balanced routed MoE scale keep residual norms O(1)
            // so expert routing flips via exp_probs_b_vl produce a clear signal
            // in both image hidden states/logits and downstream text tokens.
            routed_moe_scale: 0.4,
            shared_expert_scale: 0.05,
            zero_mean_q5_k: true,
        },
    );
    let shard_equal = build_synthetic_6l_fixture_with_options(
        &tmp_equal.dir,
        SyntheticFixtureOptions {
            vl_bias_mode: SyntheticVlBiasMode::AllLayersEqualToText,
            engram_seed_xor: 0,
            routed_moe_scale: 0.4,
            shared_expert_scale: 0.05,
            zero_mean_q5_k: true,
        },
    );

    let open_opts = || DeepSeekV4OpenOptions {
        engram_cache_bytes: 512 * 1024,
        engram_pread_threads: 4,
        tap_layers: vec![4, 5],
        max_batch_tokens: 64,
        ..Default::default()
    };
    let model_distinct =
        DeepSeekV4FlashModel::open(&shard_distinct, open_opts()).expect("open distinct model");
    let model_equal =
        DeepSeekV4FlashModel::open(&shard_equal, open_opts()).expect("open equal model");

    assert!(model_distinct
        .weights()
        .layers
        .iter()
        .all(|l| l.exp_probs_b_vl.is_some()));
    assert!(model_equal
        .weights()
        .layers
        .iter()
        .all(|l| l.exp_probs_b_vl.is_some()));

    let h = model_distinct.config().hidden_size;
    let vocab = model_distinct.config().vocab_size;

    // 1. Input validation: mismatched embedding length & empty segments rejected cleanly.
    let mut bad_st = model_distinct.new_state(128).unwrap();
    let short_emb = vec![0.1f32; h - 1];
    assert!(model_distinct
        .forward_multimodal_segments(
            &mut bad_st,
            &[DeepSeekV4InputSegment::ImageEmbeddings {
                embeddings_f32: &short_emb,
                token_count: 1,
            }],
            16,
            DeepSeekV4LogitMode::LastTokenPerLane,
        )
        .is_err());
    assert!(model_distinct
        .forward_multimodal_segments(
            &mut bad_st,
            &[DeepSeekV4InputSegment::Text(&[])],
            16,
            DeepSeekV4LogitMode::LastTokenPerLane,
        )
        .is_err());

    // 2. Pure-text sequence is bit-for-bit identical across distinct vs equal exp_probs_b_vl.
    let pure_text = [2u32, 5, 11, 19, 27, 33];
    let mut st_t_a = model_distinct.new_state(128).unwrap();
    let mut st_t_b = model_equal.new_state(128).unwrap();
    let out_t_a = model_distinct
        .prefill(&mut st_t_a, &pure_text, 16, DeepSeekV4LogitMode::AllTokens)
        .unwrap();
    let out_t_b = model_equal
        .prefill(&mut st_t_b, &pure_text, 16, DeepSeekV4LogitMode::AllTokens)
        .unwrap();
    assert_eq!(
        max_abs_diff(&out_t_a.logits, &out_t_b.logits),
        0.0,
        "pure-text logits must be bit-for-bit unaffected by exp_probs_b_vl"
    );
    assert_eq!(
        max_abs_diff(&out_t_a.hidden_taps[&5], &out_t_b.hidden_taps[&5]),
        0.0
    );

    // 3. Mixed [text_0, image, text_1]: text_0 stays bit-for-bit identical, while image
    //    rows and downstream text_1 rows diverge measurably under distinct exp_probs_b_vl.
    let text_0 = [3u32, 7, 13];
    let img_tokens = 6usize;
    let img_emb = gen_synthetic_image_embeddings(0x1122_3344, img_tokens, h);
    let text_1 = [21u32, 29, 37, 43];
    let segments = [
        DeepSeekV4InputSegment::Text(&text_0),
        DeepSeekV4InputSegment::ImageEmbeddings {
            embeddings_f32: &img_emb,
            token_count: img_tokens,
        },
        DeepSeekV4InputSegment::Text(&text_1),
    ];

    let mut st_mm_a = model_distinct.new_state(128).unwrap();
    let mut st_mm_b = model_equal.new_state(128).unwrap();
    let out_mm_a = model_distinct
        .forward_multimodal_segments(&mut st_mm_a, &segments, 16, DeepSeekV4LogitMode::AllTokens)
        .unwrap();
    let out_mm_b = model_equal
        .forward_multimodal_segments(&mut st_mm_b, &segments, 16, DeepSeekV4LogitMode::AllTokens)
        .unwrap();
    assert_eq!(
        out_mm_a.logit_rows,
        text_0.len() + img_tokens + text_1.len()
    );

    let text0_end = text_0.len() * vocab;
    let img_end = (text_0.len() + img_tokens) * vocab;
    assert_eq!(
        max_abs_diff(&out_mm_a.logits[..text0_end], &out_mm_b.logits[..text0_end]),
        0.0,
        "pre-image text_0 logits must be bit-for-bit identical"
    );
    let img_tap5_a = &out_mm_a.hidden_taps[&5][text_0.len() * h..(text_0.len() + img_tokens) * h];
    let img_tap5_b = &out_mm_b.hidden_taps[&5][text_0.len() * h..(text_0.len() + img_tokens) * h];
    let img_tap5_diff = max_abs_diff(img_tap5_a, img_tap5_b);
    let post_tap5_a = &out_mm_a.hidden_taps[&5][(text_0.len() + img_tokens) * h..];
    let post_tap5_b = &out_mm_b.hidden_taps[&5][(text_0.len() + img_tokens) * h..];
    let post_tap5_diff = max_abs_diff(post_tap5_a, post_tap5_b);
    let img_diff = max_abs_diff(
        &out_mm_a.logits[text0_end..img_end],
        &out_mm_b.logits[text0_end..img_end],
    );
    let post_diff = max_abs_diff(&out_mm_a.logits[img_end..], &out_mm_b.logits[img_end..]);
    assert!(
        img_tap5_diff > 1e-2,
        "image segment hidden states must diverge when exp_probs_b_vl != exp_probs_b (got {img_tap5_diff})"
    );
    assert!(
        img_diff > 1e-2,
        "image segment logits must diverge when exp_probs_b_vl != exp_probs_b (got {img_diff})"
    );
    assert!(
        post_tap5_diff > 1e-3,
        "downstream post-image hidden states must reflect image KV states (got {post_tap5_diff})"
    );
    assert!(
        post_diff > 1e-3,
        "downstream post-image text logits must reflect image KV states (got {post_diff})"
    );

    // 4. Mixed-modality c=2 continuous batching via `forward_batch_with_embeddings`:
    //    Lane 0 (Text -> exp_probs_b) and Lane 1 (ImageEmbeddings -> exp_probs_b_vl)
    //    in ONE GPU batch match their isolated c=1 references!
    let mut iso_text_st = model_distinct.new_state(128).unwrap();
    let mut iso_img_st = model_distinct.new_state(128).unwrap();
    model_distinct
        .prefill(&mut iso_text_st, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();
    model_distinct
        .prefill(&mut iso_img_st, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();
    let iso_text_out = model_distinct
        .forward_batch_with_embeddings(
            &mut [(&mut iso_text_st, DeepSeekV4InputSegment::Text(&text_1))],
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap()
        .remove(0);
    let iso_img_out = model_distinct
        .forward_batch_with_embeddings(
            &mut [(
                &mut iso_img_st,
                DeepSeekV4InputSegment::ImageEmbeddings {
                    embeddings_f32: &img_emb,
                    token_count: img_tokens,
                },
            )],
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap()
        .remove(0);

    let mut mix_text_st = model_distinct.new_state(128).unwrap();
    let mut mix_img_st = model_distinct.new_state(128).unwrap();
    let none_out = model_distinct
        .prefill(&mut mix_text_st, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();
    assert_eq!(none_out.logit_rows, 0);
    assert!(none_out.logits.is_empty());
    model_distinct
        .prefill(&mut mix_img_st, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();

    let mix_out = model_distinct
        .forward_batch_with_embeddings(
            &mut [
                (&mut mix_text_st, DeepSeekV4InputSegment::Text(&text_1)),
                (
                    &mut mix_img_st,
                    DeepSeekV4InputSegment::ImageEmbeddings {
                        embeddings_f32: &img_emb,
                        token_count: img_tokens,
                    },
                ),
            ],
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    assert_eq!(mix_out[1].engram_stats.lookups, 0);
    assert_eq!(mix_out[1].engram_stats.unique_disk_reads, 0);
    assert!(mix_out[0].engram_stats.lookups > 0);

    let cos_text = cosine_similarity(&mix_out[0].logits, &iso_text_out.logits);
    let cos_img = cosine_similarity(&mix_out[1].logits, &iso_img_out.logits);
    // Also compare against same-M pure-text and pure-image batches so the Q8_0 schedule
    // is identical (M=10 vs M=10), isolating pure bias/Engram correctness from M=4 vs M=10
    // router tie-flips.
    let mut pt_l0 = model_distinct.new_state(128).unwrap();
    let mut pt_l1 = model_distinct.new_state(128).unwrap();
    model_distinct
        .prefill(&mut pt_l0, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();
    model_distinct
        .prefill(&mut pt_l1, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();
    let pad_text6 = [2u32, 4, 6, 8, 10, 12];
    let same_m_text = model_distinct
        .forward_batch_with_embeddings(
            &mut [
                (&mut pt_l0, DeepSeekV4InputSegment::Text(&text_1)),
                (&mut pt_l1, DeepSeekV4InputSegment::Text(&pad_text6)),
            ],
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    let mut pi_l0 = model_distinct.new_state(128).unwrap();
    let mut pi_l1 = model_distinct.new_state(128).unwrap();
    model_distinct
        .prefill(&mut pi_l0, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();
    model_distinct
        .prefill(&mut pi_l1, &text_0, 16, DeepSeekV4LogitMode::None)
        .unwrap();
    let pad_img4 = gen_synthetic_image_embeddings(0x9999_8888, 4, h);
    let same_m_img = model_distinct
        .forward_batch_with_embeddings(
            &mut [
                (
                    &mut pi_l0,
                    DeepSeekV4InputSegment::ImageEmbeddings {
                        embeddings_f32: &pad_img4,
                        token_count: 4,
                    },
                ),
                (
                    &mut pi_l1,
                    DeepSeekV4InputSegment::ImageEmbeddings {
                        embeddings_f32: &img_emb,
                        token_count: img_tokens,
                    },
                ),
            ],
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    let same_m_text_diff = max_abs_diff(&mix_out[0].logits, &same_m_text[0].logits);
    let same_m_text_cos = cosine_similarity(&mix_out[0].logits, &same_m_text[0].logits);
    let same_m_img_diff = max_abs_diff(&mix_out[1].logits, &same_m_img[1].logits);
    let same_m_img_cos = cosine_similarity(&mix_out[1].logits, &same_m_img[1].logits);
    assert!(
        same_m_text_cos >= 0.99999 && same_m_text_diff < 1e-3,
        "mixed batch text lane vs same-M pure-text cos={same_m_text_cos} diff={same_m_text_diff} (c=1 cos={cos_text})"
    );
    assert!(
        same_m_img_cos >= 0.99999 && same_m_img_diff < 1e-3,
        "mixed batch image lane vs same-M pure-image cos={same_m_img_cos} diff={same_m_img_diff} (c=1 cos={cos_img})"
    );
    assert!(
        cos_img >= 0.99,
        "mixed batch image lane vs c=1 cos_sim={cos_img} < 0.99"
    );
    for (row, (got, exp)) in mix_out[0]
        .logits
        .chunks_exact(vocab)
        .zip(same_m_text[0].logits.chunks_exact(vocab))
        .enumerate()
    {
        assert_eq!(
            argmax(got),
            argmax(exp),
            "mixed batch text lane row {row} greedy mismatch"
        );
    }
    for (row, (got, exp)) in mix_out[1]
        .logits
        .chunks_exact(vocab)
        .zip(same_m_img[1].logits.chunks_exact(vocab))
        .enumerate()
    {
        assert_eq!(
            argmax(got),
            argmax(exp),
            "mixed batch image lane row {row} greedy mismatch"
        );
    }
}

#[test]
fn synthetic_6l_multimodal_engram_keep_zero_and_dead_history_cascade() {
    let tmp_a = TempModelDir::new("mm-engram-a");
    let tmp_b = TempModelDir::new("mm-engram-b");
    let shard_a = build_synthetic_6l_fixture_with_options(
        &tmp_a.dir,
        SyntheticFixtureOptions {
            vl_bias_mode: SyntheticVlBiasMode::AllLayersDistinct,
            engram_seed_xor: 0,
            ..Default::default()
        },
    );
    let shard_b = build_synthetic_6l_fixture_with_options(
        &tmp_b.dir,
        SyntheticFixtureOptions {
            vl_bias_mode: SyntheticVlBiasMode::AllLayersDistinct,
            engram_seed_xor: 0xDEAD_BEEF_1234_5678,
            ..Default::default()
        },
    );

    let open_opts = || DeepSeekV4OpenOptions {
        engram_cache_bytes: 512 * 1024,
        engram_pread_threads: 4,
        tap_layers: vec![4, 5],
        max_batch_tokens: 64,
        ..Default::default()
    };
    let model_a = DeepSeekV4FlashModel::open(&shard_a, open_opts()).expect("open model A");
    let model_b = DeepSeekV4FlashModel::open(&shard_b, open_opts()).expect("open model B");
    let h = model_a.config().hidden_size;

    // 1. Pure-image forward is bit-for-bit invariant to Engram table mutations
    //    and triggers zero Engram cache lookups or NVMe disk reads.
    let img_emb = gen_synthetic_image_embeddings(0xCAFE_BABE, 5, h);
    let mut st_img_a = model_a.new_state(128).unwrap();
    let mut st_img_b = model_b.new_state(128).unwrap();
    let out_img_a = model_a
        .forward_multimodal_segments(
            &mut st_img_a,
            &[DeepSeekV4InputSegment::ImageEmbeddings {
                embeddings_f32: &img_emb,
                token_count: 5,
            }],
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    let out_img_b = model_b
        .forward_multimodal_segments(
            &mut st_img_b,
            &[DeepSeekV4InputSegment::ImageEmbeddings {
                embeddings_f32: &img_emb,
                token_count: 5,
            }],
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    assert_eq!(out_img_a.engram_stats.lookups, 0);
    assert_eq!(out_img_a.engram_stats.unique_disk_reads, 0);
    assert_eq!(st_img_a.engram_history(), &[ENGRAM_DEAD_TOKEN; 3]);
    assert_eq!(
        max_abs_diff(&out_img_a.logits, &out_img_b.logits),
        0.0,
        "pure-image logits must be bit-for-bit invariant to Engram table weights"
    );
    assert_eq!(
        max_abs_diff(&out_img_a.hidden_taps[&4], &out_img_b.hidden_taps[&4]),
        0.0
    );

    // Sanity check: mutating Engram table DOES measurably change pure-text logits.
    let text_probe = [4u32, 9, 15, 22, 31];
    let mut st_txt_a = model_a.new_state(128).unwrap();
    let mut st_txt_b = model_b.new_state(128).unwrap();
    let out_txt_a = model_a
        .prefill(
            &mut st_txt_a,
            &text_probe,
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    let out_txt_b = model_b
        .prefill(
            &mut st_txt_b,
            &text_probe,
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    assert!(
        max_abs_diff(&out_txt_a.logits, &out_txt_b.logits) > 1e-3,
        "expected Engram table mutation to change text logits"
    );

    // 2. Single-token image between text runs pushes DEAD into rolling history and
    //    blocks cross-boundary n-grams for the first 1..(ngram_size - 1) text tokens.
    let prefix_text = [6u32, 12, 18];
    let single_img = gen_synthetic_image_embeddings(0x7788_99AA, 1, h);
    let suffix_text = [25u32, 33, 41, 49];

    let mut st_single = model_a.new_state(128).unwrap();
    model_a
        .forward_multimodal_segments(
            &mut st_single,
            &[
                DeepSeekV4InputSegment::Text(&prefix_text),
                DeepSeekV4InputSegment::ImageEmbeddings {
                    embeddings_f32: &single_img,
                    token_count: 1,
                },
            ],
            16,
            DeepSeekV4LogitMode::None,
        )
        .unwrap();
    assert_eq!(
        st_single.engram_history(),
        &[12, 18, ENGRAM_DEAD_TOKEN],
        "1-token image must append ENGRAM_DEAD_TOKEN after prefix history"
    );

    // Verify store hashes post-image suffix identically to sequence start (no leakage of 12/18).
    let store = model_a.engram_store().expect("engram store");
    let suffix_i32: Vec<i32> = suffix_text.iter().map(|&t| t as i32).collect();
    let (post_img_rows, post_img_valid) = store
        .hash_tokens_with_dead(0, &suffix_i32, st_single.engram_history())
        .unwrap();
    let (fresh_rows, fresh_valid) = store.hash_tokens_with_dead(0, &suffix_i32, &[]).unwrap();
    assert_eq!(post_img_rows, fresh_rows);
    assert_eq!(post_img_valid, fresh_valid);

    // 3. Chunking parity (chunk_size = 2 vs chunk_size = 32) across [text, image, text].
    let multi_img = gen_synthetic_image_embeddings(0x3344_5566, 7, h);
    let full_segments = [
        DeepSeekV4InputSegment::Text(&prefix_text),
        DeepSeekV4InputSegment::ImageEmbeddings {
            embeddings_f32: &multi_img,
            token_count: 7,
        },
        DeepSeekV4InputSegment::Text(&suffix_text),
    ];
    let mut st_c2 = model_a.new_state(128).unwrap();
    let mut st_c32 = model_a.new_state(128).unwrap();
    let out_c2 = model_a
        .forward_multimodal_segments(
            &mut st_c2,
            &full_segments,
            2,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    let out_c32 = model_a
        .forward_multimodal_segments(
            &mut st_c32,
            &full_segments,
            32,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    assert_eq!(st_c2.engram_history(), st_c32.engram_history());
    let vocab = model_a.config().vocab_size;
    for (pos, (got, exp)) in out_c2
        .logits
        .chunks_exact(vocab)
        .zip(out_c32.logits.chunks_exact(vocab))
        .enumerate()
    {
        let cos = cosine_similarity(got, exp);
        assert!(
            cos >= 0.9999,
            "multimodal chunk parity pos={pos}: cos_sim={cos} < 0.9999"
        );
        assert_eq!(
            argmax(got),
            argmax(exp),
            "multimodal chunk parity pos={pos}: greedy mismatch"
        );
    }
}

#[test]
fn synthetic_6l_multimodal_prefix_snapshot_across_image_boundary() {
    let tmp = TempModelDir::new("mm-snapshot");
    let shard1 = build_synthetic_6l_fixture_with_options(
        &tmp.dir,
        SyntheticFixtureOptions {
            vl_bias_mode: SyntheticVlBiasMode::AllLayersDistinct,
            engram_seed_xor: 0,
            ..Default::default()
        },
    );
    let model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            ..Default::default()
        },
    )
    .expect("open multimodal snapshot model");

    let h = model.config().hidden_size;
    let vocab = model.config().vocab_size;

    // Cut 1: Snapshot immediately after [text_prefix(7), image_block(6)] -> seq_len=13
    // (odd pos % 2 == 1 compressor carry + pos % 8 == 5 partial block + [-1, -1, -1] history).
    let text_prefix: [u32; 7] = [2, 5, 9, 14, 19, 24, 30];
    let img_block = gen_synthetic_image_embeddings(0xABCD_1234, 6, h);
    let text_suffix: [u32; 10] = [35, 40, 45, 50, 55, 11, 17, 23, 29, 37];

    let mut ref_st = model.new_state(128).unwrap();
    let ref_out = model
        .forward_multimodal_segments(
            &mut ref_st,
            &[
                DeepSeekV4InputSegment::Text(&text_prefix),
                DeepSeekV4InputSegment::ImageEmbeddings {
                    embeddings_f32: &img_block,
                    token_count: 6,
                },
                DeepSeekV4InputSegment::Text(&text_suffix),
            ],
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();

    let mut pre_st = model.new_state(128).unwrap();
    model
        .forward_multimodal_segments(
            &mut pre_st,
            &[
                DeepSeekV4InputSegment::Text(&text_prefix),
                DeepSeekV4InputSegment::ImageEmbeddings {
                    embeddings_f32: &img_block,
                    token_count: 6,
                },
            ],
            16,
            DeepSeekV4LogitMode::None,
        )
        .unwrap();
    assert_eq!(pre_st.seq_len(), 13);
    assert_eq!(pre_st.engram_history(), &[ENGRAM_DEAD_TOKEN; 3]);

    let snap = model.capture_prefix_snapshot(&pre_st).unwrap();
    let decoded = DeepSeekV4PrefixSnapshot::from_bytes(&snap.to_bytes()).unwrap();
    assert_eq!(decoded, snap);

    let mut restored = model.new_state(128).unwrap();
    model
        .restore_prefix_snapshot(&mut restored, &decoded)
        .unwrap();
    assert_eq!(restored.seq_len(), 13);
    assert_eq!(restored.engram_history(), &[ENGRAM_DEAD_TOKEN; 3]);

    let suffix_out = model
        .prefill(
            &mut restored,
            &text_suffix,
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    let ref_suffix_logits = &ref_out.logits[13 * vocab..];
    for (pos, (got, exp)) in suffix_out
        .logits
        .chunks_exact(vocab)
        .zip(ref_suffix_logits.chunks_exact(vocab))
        .enumerate()
    {
        let cos = cosine_similarity(got, exp);
        assert!(
            cos >= 0.99999,
            "snapshot right-after-image pos={pos}: cos_sim={cos} < 0.99999"
        );
        assert_eq!(
            argmax(got),
            argmax(exp),
            "snapshot right-after-image pos={pos}: greedy mismatch"
        );
    }

    // Cut 2: Snapshot mid-cascade right after [text(3), image(1), text_after_0(1)]
    // where engram_history == [t2, ENGRAM_DEAD_TOKEN, t_after_0]!
    let short_prefix: [u32; 3] = [4, 8, 12];
    let one_img = gen_synthetic_image_embeddings(0x9988_7766, 1, h);
    let post_first: [u32; 1] = [16];
    let post_rest: [u32; 5] = [20, 24, 28, 32, 36];

    let mut ref2 = model.new_state(128).unwrap();
    let ref2_out = model
        .forward_multimodal_segments(
            &mut ref2,
            &[
                DeepSeekV4InputSegment::Text(&short_prefix),
                DeepSeekV4InputSegment::ImageEmbeddings {
                    embeddings_f32: &one_img,
                    token_count: 1,
                },
                DeepSeekV4InputSegment::Text(&[16, 20, 24, 28, 32, 36]),
            ],
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();

    let mut cut2_st = model.new_state(128).unwrap();
    model
        .forward_multimodal_segments(
            &mut cut2_st,
            &[
                DeepSeekV4InputSegment::Text(&short_prefix),
                DeepSeekV4InputSegment::ImageEmbeddings {
                    embeddings_f32: &one_img,
                    token_count: 1,
                },
                DeepSeekV4InputSegment::Text(&post_first),
            ],
            16,
            DeepSeekV4LogitMode::None,
        )
        .unwrap();
    assert_eq!(cut2_st.engram_history(), &[12, ENGRAM_DEAD_TOKEN, 16]);

    let snap2 = model.capture_prefix_snapshot(&cut2_st).unwrap();
    let decoded2 = DeepSeekV4PrefixSnapshot::from_bytes(&snap2.to_bytes()).unwrap();
    let mut restored2 = model.new_state(128).unwrap();
    model
        .restore_prefix_snapshot(&mut restored2, &decoded2)
        .unwrap();
    assert_eq!(restored2.engram_history(), &[12, ENGRAM_DEAD_TOKEN, 16]);

    let rest_out = model
        .prefill(
            &mut restored2,
            &post_rest,
            16,
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();
    let ref2_rest = &ref2_out.logits[5 * vocab..];
    for (pos, (got, exp)) in rest_out
        .logits
        .chunks_exact(vocab)
        .zip(ref2_rest.chunks_exact(vocab))
        .enumerate()
    {
        let cos = cosine_similarity(got, exp);
        assert!(
            cos >= 0.99999,
            "mid-cascade snapshot pos={pos}: cos_sim={cos} < 0.99999"
        );
        assert_eq!(
            argmax(got),
            argmax(exp),
            "mid-cascade snapshot pos={pos}: greedy mismatch"
        );
    }
}

#[test]
fn synthetic_6l_multimodal_streamed_moe_slot_pool_parity() {
    let tmp = TempModelDir::new("mm-streamed-moe");
    let shard1 = build_synthetic_6l_fixture_with_options(
        &tmp.dir,
        SyntheticFixtureOptions {
            vl_bias_mode: SyntheticVlBiasMode::AllLayersDistinct,
            engram_seed_xor: 0,
            routed_moe_scale: 0.4,
            ..Default::default()
        },
    );

    let full_model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            expert_residency: deepseek_v4_flash::ExpertResidencyPolicy::ForceResident,
            ..Default::default()
        },
    )
    .expect("open FullResident multimodal model");
    assert!(!full_model.is_moe_streamed());

    let shards =
        deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(&shard1, &[]).expect("shards");
    let specs = full_model
        .config()
        .moe_layer_specs(&shards)
        .expect("moe_layer_specs");
    let tight_cap_bytes: usize = specs.iter().map(|s| s.top_k * s.bytes_per_expert).sum();
    let half_cap_bytes: usize = specs
        .iter()
        .map(|s| (s.num_experts / 2).max(s.top_k) * s.bytes_per_expert)
        .sum();

    let h = full_model.config().hidden_size;
    let vocab = full_model.config().vocab_size;
    let text_0: [u32; 5] = [3, 8, 15, 22, 29];
    // 20 image tokens (> 16) exercises the streamed Grouped HMMA wave path with `exp_probs_b_vl`.
    let img_20 = gen_synthetic_image_embeddings(0x5566_7788, 20, h);
    let text_1: [u32; 6] = [34, 41, 47, 53, 12, 18];
    let segments = [
        DeepSeekV4InputSegment::Text(&text_0),
        DeepSeekV4InputSegment::ImageEmbeddings {
            embeddings_f32: &img_20,
            token_count: 20,
        },
        DeepSeekV4InputSegment::Text(&text_1),
    ];

    let mut ref_st = full_model.new_state(128).unwrap();
    let ref_mm = full_model
        .forward_multimodal_segments(&mut ref_st, &segments, 32, DeepSeekV4LogitMode::AllTokens)
        .unwrap();

    // Mixed c=2 batch (Text + ImageEmbeddings) golden reference.
    let img_4 = gen_synthetic_image_embeddings(0x2233_4455, 4, h);
    let mut ref_lane_txt = full_model.new_state(128).unwrap();
    let mut ref_lane_img = full_model.new_state(128).unwrap();
    let ref_mix = full_model
        .forward_batch_with_embeddings(
            &mut [
                (&mut ref_lane_txt, DeepSeekV4InputSegment::Text(&text_0)),
                (
                    &mut ref_lane_img,
                    DeepSeekV4InputSegment::ImageEmbeddings {
                        embeddings_f32: &img_4,
                        token_count: 4,
                    },
                ),
            ],
            DeepSeekV4LogitMode::AllTokens,
        )
        .unwrap();

    let assert_exact = |label: &str, got: &[f32], exp: &[f32]| {
        let diff = max_abs_diff(got, exp);
        let max_mag = exp.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let rel = diff / max_mag;
        let cos = cosine_similarity(got, exp);
        assert!(
            rel < 1e-4 && cos >= 0.99999,
            "{label}: max_abs={diff}, rel={rel}, cos_sim={cos}"
        );
        for (row, (g_row, e_row)) in got
            .chunks_exact(vocab)
            .zip(exp.chunks_exact(vocab))
            .enumerate()
        {
            assert_eq!(
                argmax(g_row),
                argmax(e_row),
                "{label}: row {row} greedy token mismatch"
            );
        }
    };

    for (label, cap_bytes) in [
        ("tight_slots_eq_topk", tight_cap_bytes),
        ("half_slots", half_cap_bytes),
    ] {
        let streamed = DeepSeekV4FlashModel::open(
            &shard1,
            DeepSeekV4OpenOptions {
                engram_cache_bytes: 512 * 1024,
                engram_pread_threads: 4,
                max_batch_tokens: 64,
                expert_residency: deepseek_v4_flash::ExpertResidencyPolicy::CappedBytes(cap_bytes),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{label}: open streamed model failed: {e}"));
        assert!(streamed.is_moe_streamed());

        let mut st = streamed.new_state(128).unwrap();
        let got_mm = streamed
            .forward_multimodal_segments(&mut st, &segments, 32, DeepSeekV4LogitMode::AllTokens)
            .unwrap();
        assert_exact(&format!("{label}/segments"), &got_mm.logits, &ref_mm.logits);

        let mut s_txt = streamed.new_state(128).unwrap();
        let mut s_img = streamed.new_state(128).unwrap();
        let got_mix = streamed
            .forward_batch_with_embeddings(
                &mut [
                    (&mut s_txt, DeepSeekV4InputSegment::Text(&text_0)),
                    (
                        &mut s_img,
                        DeepSeekV4InputSegment::ImageEmbeddings {
                            embeddings_f32: &img_4,
                            token_count: 4,
                        },
                    ),
                ],
                DeepSeekV4LogitMode::AllTokens,
            )
            .unwrap();
        assert_exact(
            &format!("{label}/mixed_lane_text"),
            &got_mix[0].logits,
            &ref_mix[0].logits,
        );
        assert_exact(
            &format!("{label}/mixed_lane_img"),
            &got_mix[1].logits,
            &ref_mix[1].logits,
        );
    }
}

// ---------------------------------------------------------------------------
// Synthetic 3-Layer DSpark Fixture Builder & Independent FP64 CPU Oracle
// ---------------------------------------------------------------------------

fn gen_bf16(rng: &mut Rng, count: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let v = rng.next_f32(scale);
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn gen_mxfp4(rng: &mut Rng, experts: usize, rows: usize, cols: usize, exp_byte: u8) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nblk = experts * rows * (cols / 32);
    let mut out = Vec::with_capacity(nblk * 17);
    for _ in 0..nblk {
        out.push(exp_byte);
        for _ in 0..16 {
            out.push(rng.next_byte());
        }
    }
    out
}

fn build_synthetic_3l_dspark_fixture(dir: &Path, filename: &str, seed: u64) -> PathBuf {
    let mut rng = Rng::new(seed);
    let vocab = 64usize;
    let hidden = 256usize;
    let num_layers = 3usize;
    let n_head = 8usize;
    let head_dim = 64usize;
    let rotary_dim = 32usize;
    let q_rank = 128usize;
    let swa = 128usize;
    let o_groups = 4usize;
    let o_rank = 64usize;
    let group_in = (n_head * head_dim) / o_groups; // 128
    let hc_mult = 4usize;
    let hc_dim = hc_mult * hidden; // 1024
    let hc_mix_dim = (2 + hc_mult) * hc_mult; // 24
    let n_exp = 8usize;
    let n_exp_used = 3usize;
    let exp_ff = 128usize;
    let markov_rank = 32usize;
    let block_size = 5usize;
    let target_layers: Vec<u32> = vec![4, 5];
    let mask_token_id = (vocab - 1) as u32;

    let kvs = vec![
        ("general.architecture", KvVal::Str("dflash".to_owned())),
        ("dflash.block_count", KvVal::U32(num_layers as u32)),
        ("dflash.embedding_length", KvVal::U32(hidden as u32)),
        ("dflash.feed_forward_length", KvVal::U32(exp_ff as u32)),
        ("dflash.attention.head_count", KvVal::U32(n_head as u32)),
        ("dflash.attention.head_count_kv", KvVal::U32(1)),
        ("dflash.attention.key_length", KvVal::U32(head_dim as u32)),
        ("dflash.attention.value_length", KvVal::U32(head_dim as u32)),
        ("dflash.rope.dimension_count", KvVal::U32(rotary_dim as u32)),
        ("dflash.rope.freq_base", KvVal::F32(10_000.0)),
        ("dflash.attention.layer_norm_rms_epsilon", KvVal::F32(1e-20)),
        ("dflash.attention.q_lora_rank", KvVal::U32(q_rank as u32)),
        (
            "dflash.attention.output_group_count",
            KvVal::U32(o_groups as u32),
        ),
        (
            "dflash.attention.output_lora_rank",
            KvVal::U32(o_rank as u32),
        ),
        ("dflash.attention.sliding_window", KvVal::U32(swa as u32)),
        (
            "dflash.attention.compress_ratios",
            KvVal::ArrU32(vec![0; num_layers]),
        ),
        ("dflash.expert_count", KvVal::U32(n_exp as u32)),
        ("dflash.expert_used_count", KvVal::U32(n_exp_used as u32)),
        (
            "dflash.expert_feed_forward_length",
            KvVal::U32(exp_ff as u32),
        ),
        ("dflash.expert_shared_count", KvVal::U32(1)),
        ("dflash.expert_weights_scale", KvVal::F32(1.5)),
        ("dflash.expert_weights_norm", KvVal::Bool(true)),
        ("dflash.expert_gating_func", KvVal::U32(4)),
        (
            "dflash.swiglu_clamp_exp",
            KvVal::ArrF32(vec![10.0; num_layers]),
        ),
        (
            "dflash.swiglu_clamp_shexp",
            KvVal::ArrF32(vec![10.0; num_layers]),
        ),
        ("dflash.hyper_connection.count", KvVal::U32(hc_mult as u32)),
        (
            "dflash.hyper_connection.sinkhorn_iterations",
            KvVal::U32(20),
        ),
        ("dflash.hyper_connection.epsilon", KvVal::F32(1e-6)),
        ("dflash.hyper_connection.single_pass", KvVal::Bool(true)),
        ("dflash.block_size", KvVal::U32(block_size as u32)),
        ("dflash.target_layers", KvVal::ArrU32(target_layers.clone())),
        ("dflash.sample_from_anchor", KvVal::Bool(true)),
        ("dflash.has_confidence_head", KvVal::Bool(true)),
        ("tokenizer.ggml.mask_token_id", KvVal::U32(mask_token_id)),
    ];

    let mut tensors = vec![
        TensorEntry {
            name: "fc.weight".to_owned(),
            dims: vec![(hidden * target_layers.len()) as u64, hidden as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(&mut rng, hidden * hidden * target_layers.len(), 0.08),
        },
        TensorEntry {
            name: "enc.output_norm.weight".to_owned(),
            dims: vec![hidden as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, hidden, 0.1, 1.0),
        },
        TensorEntry {
            name: "output_norm.weight".to_owned(),
            dims: vec![hidden as u64],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, hidden, 0.1, 1.0),
        },
        TensorEntry {
            name: "markov_w1.weight".to_owned(),
            dims: vec![markov_rank as u64, vocab as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(&mut rng, vocab * markov_rank, 0.25),
        },
        TensorEntry {
            name: "markov_w2.weight".to_owned(),
            dims: vec![markov_rank as u64, vocab as u64],
            ggml_type: GgmlType::Bf16,
            data: gen_bf16(&mut rng, vocab * markov_rank, 0.25),
        },
        TensorEntry {
            name: "conf_proj.weight".to_owned(),
            dims: vec![(hidden + markov_rank) as u64, 1],
            ggml_type: GgmlType::F32,
            data: gen_f32(&mut rng, hidden + markov_rank, 0.12, 0.0),
        },
        TensorEntry {
            name: "conf_proj.bias".to_owned(),
            dims: vec![1],
            ggml_type: GgmlType::F32,
            data: 0.15f32.to_le_bytes().to_vec(),
        },
    ];

    for i in 0..num_layers {
        let mut add = |suffix: &str, dims: Vec<u64>, ggml_type: GgmlType, data: Vec<u8>| {
            tensors.push(TensorEntry {
                name: format!("blk.{i}.{suffix}"),
                dims,
                ggml_type,
                data,
            });
        };
        add(
            "hc_attn_fn.weight",
            vec![hc_dim as u64, hc_mix_dim as u64],
            GgmlType::F32,
            gen_f32(&mut rng, hc_mix_dim * hc_dim, 0.04, 0.0),
        );
        add(
            "hc_attn_base.weight",
            vec![hc_mix_dim as u64],
            GgmlType::F32,
            gen_f32(&mut rng, hc_mix_dim, 0.05, 0.0),
        );
        add(
            "hc_attn_scale.weight",
            vec![3],
            GgmlType::F32,
            gen_f32(&mut rng, 3, 0.05, 0.1),
        );
        add(
            "hc_ffn_fn.weight",
            vec![hc_dim as u64, hc_mix_dim as u64],
            GgmlType::F32,
            gen_f32(&mut rng, hc_mix_dim * hc_dim, 0.04, 0.0),
        );
        add(
            "hc_ffn_base.weight",
            vec![hc_mix_dim as u64],
            GgmlType::F32,
            gen_f32(&mut rng, hc_mix_dim, 0.05, 0.0),
        );
        add(
            "hc_ffn_scale.weight",
            vec![3],
            GgmlType::F32,
            gen_f32(&mut rng, 3, 0.05, 0.1),
        );

        add(
            "attn_norm.weight",
            vec![hidden as u64],
            GgmlType::F32,
            gen_f32(&mut rng, hidden, 0.1, 1.0),
        );
        add(
            "attn_sinks.weight",
            vec![n_head as u64],
            GgmlType::F32,
            gen_f32(&mut rng, n_head, 0.3, -0.5),
        );
        add(
            "attn_q_a.weight",
            vec![hidden as u64, q_rank as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, q_rank * hidden, 0.08),
        );
        add(
            "attn_q_a_norm.weight",
            vec![q_rank as u64],
            GgmlType::F32,
            gen_f32(&mut rng, q_rank, 0.1, 1.0),
        );
        add(
            "attn_q_b.weight",
            vec![q_rank as u64, (n_head * head_dim) as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, n_head * head_dim * q_rank, 0.08),
        );
        add(
            "attn_kv.weight",
            vec![hidden as u64, head_dim as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, head_dim * hidden, 0.08),
        );
        add(
            "attn_kv_a_norm.weight",
            vec![head_dim as u64],
            GgmlType::F32,
            gen_f32(&mut rng, head_dim, 0.1, 1.0),
        );
        add(
            "attn_output_a.weight",
            vec![group_in as u64, (o_groups * o_rank) as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, o_groups * o_rank * group_in, 0.08),
        );
        add(
            "attn_output_b.weight",
            vec![(o_groups * o_rank) as u64, hidden as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, hidden * o_groups * o_rank, 0.08),
        );

        add(
            "ffn_norm.weight",
            vec![hidden as u64],
            GgmlType::F32,
            gen_f32(&mut rng, hidden, 0.1, 1.0),
        );
        add(
            "ffn_gate_inp.weight",
            vec![hidden as u64, n_exp as u64],
            GgmlType::F32,
            gen_f32(&mut rng, n_exp * hidden, 0.15, 0.0),
        );
        add(
            "exp_probs_b.bias",
            vec![n_exp as u64],
            GgmlType::F32,
            gen_f32(&mut rng, n_exp, 0.1, 0.0),
        );
        // E8M0 exponent 122 -> scale 2^-5 = 0.03125 (cleanly inside normal range, exercises MXFP4).
        add(
            "ffn_gate_exps.weight",
            vec![hidden as u64, exp_ff as u64, n_exp as u64],
            GgmlType::Mxfp4,
            gen_mxfp4(&mut rng, n_exp, exp_ff, hidden, 122),
        );
        add(
            "ffn_up_exps.weight",
            vec![hidden as u64, exp_ff as u64, n_exp as u64],
            GgmlType::Mxfp4,
            gen_mxfp4(&mut rng, n_exp, exp_ff, hidden, 122),
        );
        add(
            "ffn_down_exps.weight",
            vec![exp_ff as u64, hidden as u64, n_exp as u64],
            GgmlType::Mxfp4,
            gen_mxfp4(&mut rng, n_exp, hidden, exp_ff, 122),
        );
        add(
            "ffn_gate_shexp.weight",
            vec![hidden as u64, exp_ff as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, exp_ff * hidden, 0.08),
        );
        add(
            "ffn_up_shexp.weight",
            vec![hidden as u64, exp_ff as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, exp_ff * hidden, 0.08),
        );
        add(
            "ffn_down_shexp.weight",
            vec![exp_ff as u64, hidden as u64],
            GgmlType::Bf16,
            gen_bf16(&mut rng, hidden * exp_ff, 0.08),
        );
    }

    let path = dir.join(filename);
    write_gguf_file(&path, &kvs, &tensors);
    path
}

fn oracle_read_tensor_f64(file: &GgufFile, raw: &[u8], name: &str) -> Vec<f64> {
    const KVALUES_MXFP4: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let info = file
        .tensor(name)
        .unwrap_or_else(|| panic!("missing oracle tensor {name}"));
    let start = info.data_offset as usize;
    let end = start + info.byte_len as usize;
    let bytes = &raw[start..end];
    match info.ggml_type {
        GgmlType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_le_bytes(c)))
            .collect(),
        GgmlType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16)))
            .collect(),
        GgmlType::Q8_0 => {
            let nblk = bytes.len() / 34;
            let mut out = Vec::with_capacity(nblk * 32);
            for b in 0..nblk {
                let blk = &bytes[b * 34..(b + 1) * 34];
                let d = f64::from(blocks::engram::f16_to_f32(u16::from_le_bytes([
                    blk[0], blk[1],
                ])));
                for &q in &blk[2..34] {
                    out.push(d * f64::from(q as i8));
                }
            }
            out
        }
        GgmlType::Q5_K => {
            let nblk = bytes.len() / 176;
            let mut out = Vec::with_capacity(nblk * 256);
            for b in 0..nblk {
                let blk = &bytes[b * 176..(b + 1) * 176];
                let d = f64::from(blocks::engram::f16_to_f32(u16::from_le_bytes([
                    blk[0], blk[1],
                ])));
                let dmin = f64::from(blocks::engram::f16_to_f32(u16::from_le_bytes([
                    blk[2], blk[3],
                ])));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let get_sc = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (scales[j] & 63, scales[j + 4] & 63)
                    } else {
                        (
                            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
                            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                        )
                    }
                };
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_sc(is);
                    let (sc2, m2) = get_sc(is + 1);
                    let d1 = d * f64::from(sc1);
                    let min1 = dmin * f64::from(m1);
                    let d2 = d * f64::from(sc2);
                    let min2 = dmin * f64::from(m2);
                    let q_slice = &qs[j * 32..(j + 1) * 32];
                    for l in 0..32 {
                        let q_lo = (q_slice[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        out.push(d1 * f64::from(q_lo) - min1);
                    }
                    for l in 0..32 {
                        let q_hi = (q_slice[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out.push(d2 * f64::from(q_hi) - min2);
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            out
        }
        GgmlType::Mxfp4 => {
            let nblk = bytes.len() / 17;
            let mut out = Vec::with_capacity(nblk * 32);
            for b in 0..nblk {
                let blk = &bytes[b * 17..(b + 1) * 17];
                let e = blk[0];
                let scale = if e == 0 {
                    2.0f64.powi(-127)
                } else if e == 255 {
                    f64::INFINITY
                } else {
                    2.0f64.powi(i32::from(e) - 127)
                };
                let mut row = [0.0f64; 32];
                for j in 0..16 {
                    row[j] = scale * KVALUES_MXFP4[(blk[1 + j] & 0x0F) as usize];
                    row[j + 16] = scale * KVALUES_MXFP4[(blk[1 + j] >> 4) as usize];
                }
                out.extend_from_slice(&row);
            }
            out
        }
        other => panic!("unsupported oracle tensor type {other} for {name}"),
    }
}

fn oracle_rmsnorm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / (n as f64);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

fn oracle_matvec(w: &[f64], x: &[f64], out_f: usize, in_f: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; out_f];
    for r in 0..out_f {
        let row = &w[r * in_f..(r + 1) * in_f];
        out[r] = row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
    }
    out
}

fn oracle_rope_trailing(
    vec: &mut [f64],
    head_dim: usize,
    rot_dim: usize,
    pos: usize,
    freq_base: f64,
    inverse: bool,
) {
    let nope = head_dim - rot_dim;
    let half = rot_dim / 2;
    let sign = if inverse { -1.0 } else { 1.0 };
    for i in 0..half {
        let theta = (pos as f64) * freq_base.powf(-2.0 * (i as f64) / (rot_dim as f64));
        let (s, c) = (sign * theta).sin_cos();
        let x0 = vec[nope + 2 * i];
        let x1 = vec[nope + 2 * i + 1];
        vec[nope + 2 * i] = x0 * c - x1 * s;
        vec[nope + 2 * i + 1] = x0 * s + x1 * c;
    }
}

#[allow(clippy::needless_range_loop)]
fn oracle_sinkhorn_mixes(
    flat_4s: &[f64],
    fn_w: &[f64],
    scale: &[f64],
    base: &[f64],
    eps: f64,
    mhc_eps: f64,
) -> ([f64; 4], [f64; 4], [[f64; 4]; 4]) {
    let ones = vec![1.0f64; flat_4s.len()];
    let normed = oracle_rmsnorm(flat_4s, &ones, eps);
    let raw = oracle_matvec(fn_w, &normed, 24, flat_4s.len());
    let mut pre = [0.0f64; 4];
    let mut post = [0.0f64; 4];
    for i in 0..4 {
        let p = 1.0 / (1.0 + (-(raw[i] * scale[0] + base[i])).exp());
        pre[i] = p + mhc_eps;
        let q = 1.0 / (1.0 + (-(raw[4 + i] * scale[1] + base[4 + i])).exp());
        post[i] = 2.0 * q;
    }
    let mut m = [[0.0f64; 4]; 4];
    let mut max_v = f64::NEG_INFINITY;
    for r in 0..4 {
        for c in 0..4 {
            let v = raw[8 + r * 4 + c] * scale[2] + base[8 + r * 4 + c];
            m[r][c] = v;
            max_v = max_v.max(v);
        }
    }
    for r in 0..4 {
        for c in 0..4 {
            m[r][c] = (m[r][c] - max_v).exp() + mhc_eps;
        }
    }
    for _ in 0..20 {
        for r in 0..4 {
            let s: f64 = m[r].iter().sum();
            for c in 0..4 {
                m[r][c] /= s;
            }
        }
        for c in 0..4 {
            let s: f64 = (0..4).map(|r| m[r][c]).sum();
            for r in 0..4 {
                m[r][c] /= s;
            }
        }
    }
    (pre, post, m)
}

fn oracle_read_backbone_tensor_f64(shard1: &Path, name: &str) -> Vec<f64> {
    let discovered = discover_gguf_shards(shard1).unwrap();
    for p in &discovered.backbone_shards {
        let f = GgufFile::open(p).unwrap();
        if f.tensor(name).is_some() {
            let raw = fs::read(p).unwrap();
            return oracle_read_tensor_f64(&f, &raw, name);
        }
    }
    panic!("missing backbone tensor {name}");
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn run_dspark_fp64_oracle(
    backbone_shard0: &Path,
    dspark_path: &Path,
    taps_by_layer: &std::collections::BTreeMap<usize, Vec<f32>>,
    prompt_len: usize,
    anchor_tok: u32,
    draft_len: usize,
    banned: &[u32],
) -> (Vec<u32>, Vec<f64>, Vec<f64>) {
    let ds_file = GgufFile::open(dspark_path).unwrap();
    let ds_raw = fs::read(dspark_path).unwrap();

    let h = 256usize;
    let v = 64usize;
    let r = 32usize;
    let num_layers = 3usize;
    let n_head = 8usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let swa = 128usize;
    let q_rank = 128usize;
    let o_groups = 4usize;
    let o_rank = 64usize;
    let group_in = (n_head * hd) / o_groups;
    let n_exp = 8usize;
    let top_k = 3usize;
    let exp_ff = 128usize;
    let mask_tok = (v - 1) as u32;
    let eps = 1e-20f64;
    let mhc_eps = 1e-6f64;

    let tok_embd = oracle_read_backbone_tensor_f64(backbone_shard0, "token_embd.weight");
    let lm_head = oracle_read_backbone_tensor_f64(backbone_shard0, "output.weight");
    let fc_w = oracle_read_tensor_f64(&ds_file, &ds_raw, "fc.weight");
    let enc_norm = oracle_read_tensor_f64(&ds_file, &ds_raw, "enc.output_norm.weight");
    let out_norm = oracle_read_tensor_f64(&ds_file, &ds_raw, "output_norm.weight");
    let mw1 = oracle_read_tensor_f64(&ds_file, &ds_raw, "markov_w1.weight");
    let mw2 = oracle_read_tensor_f64(&ds_file, &ds_raw, "markov_w2.weight");
    let conf_w = oracle_read_tensor_f64(&ds_file, &ds_raw, "conf_proj.weight");
    let conf_b = oracle_read_tensor_f64(&ds_file, &ds_raw, "conf_proj.bias")[0];

    // 1. Inject trailing min(prompt_len, swa) target taps into 3-layer FP16 SWA rings.
    let inj_count = prompt_len.min(swa);
    let inj_start = prompt_len - inj_count;
    let mut main_x = vec![vec![0.0f64; h]; inj_count];
    for t in 0..inj_count {
        let src_t = inj_start + t;
        let mut concat = Vec::with_capacity(2 * h);
        for &l in &[4usize, 5usize] {
            let slice = &taps_by_layer[&l][src_t * h..(src_t + 1) * h];
            concat.extend(slice.iter().map(|&x| f64::from(x)));
        }
        let proj = oracle_matvec(&fc_w, &concat, h, 2 * h);
        main_x[t] = oracle_rmsnorm(&proj, &enc_norm, eps);
    }

    let mut swa_rings = vec![vec![vec![0.0f64; hd]; swa]; num_layers];
    for il in 0..num_layers {
        let wkv = oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_kv.weight"));
        let kv_n = oracle_read_tensor_f64(
            &ds_file,
            &ds_raw,
            &format!("blk.{il}.attn_kv_a_norm.weight"),
        );
        for t in 0..inj_count {
            let pos = inj_start + t;
            let mut kv = oracle_rmsnorm(&oracle_matvec(&wkv, &main_x[t], hd, h), &kv_n, eps);
            oracle_rope_trailing(&mut kv, hd, rot_dim, pos, 10_000.0, false);
            // Round-trip through FP16 to match ring storage dtype.
            for x in &mut kv {
                let f16 = f32_to_f16_bits(*x as f32);
                *x = f64::from(blocks::engram::f16_to_f32(f16));
            }
            swa_rings[il][pos % swa] = kv;
        }
    }

    // 2. Noise block `[anchor, mask, ...]` -> 4-stream expansion.
    let mut inp_4s: Vec<Vec<f64>> = (0..draft_len)
        .map(|i| {
            let tid = if i == 0 { anchor_tok } else { mask_tok } as usize;
            let emb = &tok_embd[tid * h..(tid + 1) * h];
            let mut s4 = Vec::with_capacity(4 * h);
            for _ in 0..4 {
                s4.extend_from_slice(emb);
            }
            s4
        })
        .collect();
    let mut prev_ffn_pre: Option<Vec<[f64; 4]>> = None;

    for il in 0..num_layers {
        let hc_attn_fn =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.hc_attn_fn.weight"));
        let hc_attn_base =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.hc_attn_base.weight"));
        let hc_attn_scale =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.hc_attn_scale.weight"));
        let hc_ffn_fn =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.hc_ffn_fn.weight"));
        let hc_ffn_base =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.hc_ffn_base.weight"));
        let hc_ffn_scale =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.hc_ffn_scale.weight"));

        let attn_norm =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_norm.weight"));
        let attn_sinks =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_sinks.weight"));
        let wqa = oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_q_a.weight"));
        let qan =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_q_a_norm.weight"));
        let wqb = oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_q_b.weight"));
        let wkv = oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_kv.weight"));
        let kvn = oracle_read_tensor_f64(
            &ds_file,
            &ds_raw,
            &format!("blk.{il}.attn_kv_a_norm.weight"),
        );
        let woa =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_output_a.weight"));
        let wob =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.attn_output_b.weight"));

        let mut attn_mixes = Vec::with_capacity(draft_len);
        let mut q_all = Vec::with_capacity(draft_len);
        let mut kv_block = Vec::with_capacity(draft_len);
        for t in 0..draft_len {
            let mix = oracle_sinkhorn_mixes(
                &inp_4s[t],
                &hc_attn_fn,
                &hc_attn_scale,
                &hc_attn_base,
                eps,
                mhc_eps,
            );
            attn_mixes.push(mix);
            let cur = match &prev_ffn_pre {
                None => inp_4s[t][0..h].to_vec(),
                Some(pre_vec) => {
                    let mut c = vec![0.0f64; h];
                    for s in 0..4 {
                        for d in 0..h {
                            c[d] += pre_vec[t][s] * inp_4s[t][s * h + d];
                        }
                    }
                    c
                }
            };
            let normed = oracle_rmsnorm(&cur, &attn_norm, eps);
            let qr = oracle_rmsnorm(&oracle_matvec(&wqa, &normed, q_rank, h), &qan, eps);
            let mut q = oracle_matvec(&wqb, &qr, n_head * hd, q_rank);
            for head in 0..n_head {
                oracle_rope_trailing(
                    &mut q[head * hd..(head + 1) * hd],
                    hd,
                    rot_dim,
                    prompt_len + t,
                    10_000.0,
                    false,
                );
            }
            let mut kv = oracle_rmsnorm(&oracle_matvec(&wkv, &normed, hd, h), &kvn, eps);
            oracle_rope_trailing(&mut kv, hd, rot_dim, prompt_len + t, 10_000.0, false);
            for x in &mut kv {
                let f16 = f32_to_f16_bits(*x as f32);
                *x = f64::from(blocks::engram::f16_to_f32(f16));
            }
            q_all.push(q);
            kv_block.push(kv);
        }

        // Non-causal BlockUniformSwa attention over main ring `[inj_start..prompt_len)` + `kv_block[0..draft_len)`.
        let scale = 1.0 / (hd as f64).sqrt();
        for t in 0..draft_len {
            let mut attn_raw = vec![0.0f64; n_head * hd];
            for head in 0..n_head {
                let qh = &q_all[t][head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(inj_count + draft_len);
                let mut keys: Vec<&[f64]> = Vec::with_capacity(inj_count + draft_len);
                for pos in inj_start..prompt_len {
                    let k = &swa_rings[il][pos % swa];
                    let dot: f64 = qh.iter().zip(k.iter()).map(|(&a, &b)| a * b).sum();
                    scores.push(dot * scale);
                    keys.push(k);
                }
                for bk in &kv_block {
                    let dot: f64 = qh.iter().zip(bk.iter()).map(|(&a, &b)| a * b).sum();
                    scores.push(dot * scale);
                    keys.push(bk);
                }
                let mut m = attn_sinks[head];
                for &s in &scores {
                    m = m.max(s);
                }
                let mut denom = (attn_sinks[head] - m).exp();
                let mut acc = vec![0.0f64; hd];
                for (&s, k) in scores.iter().zip(keys.iter()) {
                    let w = (s - m).exp();
                    denom += w;
                    for d in 0..hd {
                        acc[d] += w * k[d];
                    }
                }
                for d in 0..hd {
                    attn_raw[head * hd + d] = acc[d] / denom;
                }
                oracle_rope_trailing(
                    &mut attn_raw[head * hd..(head + 1) * hd],
                    hd,
                    rot_dim,
                    prompt_len + t,
                    10_000.0,
                    true,
                );
            }
            let mut oa_out = vec![0.0f64; o_groups * o_rank];
            for g in 0..o_groups {
                let xg = &attn_raw[g * group_in..(g + 1) * group_in];
                let wg = &woa[g * o_rank * group_in..(g + 1) * o_rank * group_in];
                let og = oracle_matvec(wg, xg, o_rank, group_in);
                oa_out[g * o_rank..(g + 1) * o_rank].copy_from_slice(&og);
            }
            let attn_out = oracle_matvec(&wob, &oa_out, h, o_groups * o_rank);
            let (_, post, comb) = attn_mixes[t];
            let res = inp_4s[t].clone();
            let mut next = vec![0.0f64; 4 * h];
            for r_s in 0..4 {
                for d in 0..h {
                    let mut sum = post[r_s] * attn_out[d];
                    for c_s in 0..4 {
                        sum += comb[r_s][c_s] * res[c_s * h + d];
                    }
                    next[r_s * h + d] = sum;
                }
            }
            inp_4s[t] = next;
        }

        // FFN mHC + MXFP4 MoE + BF16 shared expert.
        let ffn_norm =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.ffn_norm.weight"));
        let gate_inp =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.ffn_gate_inp.weight"));
        let exp_b =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.exp_probs_b.bias"));
        let g_exps =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.ffn_gate_exps.weight"));
        let u_exps =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.ffn_up_exps.weight"));
        let d_exps =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.ffn_down_exps.weight"));
        let sh_g = oracle_read_tensor_f64(
            &ds_file,
            &ds_raw,
            &format!("blk.{il}.ffn_gate_shexp.weight"),
        );
        let sh_u =
            oracle_read_tensor_f64(&ds_file, &ds_raw, &format!("blk.{il}.ffn_up_shexp.weight"));
        let sh_d = oracle_read_tensor_f64(
            &ds_file,
            &ds_raw,
            &format!("blk.{il}.ffn_down_shexp.weight"),
        );

        let mut next_prev_ffn = Vec::with_capacity(draft_len);
        for t in 0..draft_len {
            let (ffn_pre, ffn_post, ffn_comb) = oracle_sinkhorn_mixes(
                &inp_4s[t],
                &hc_ffn_fn,
                &hc_ffn_scale,
                &hc_ffn_base,
                eps,
                mhc_eps,
            );
            next_prev_ffn.push(ffn_pre);
            let attn_pre = attn_mixes[t].0;
            let mut cur = vec![0.0f64; h];
            for s in 0..4 {
                for d in 0..h {
                    cur[d] += attn_pre[s] * inp_4s[t][s * h + d];
                }
            }
            let normed = oracle_rmsnorm(&cur, &ffn_norm, eps);
            let r_logits = oracle_matvec(&gate_inp, &normed, n_exp, h);
            let mut scores = Vec::with_capacity(n_exp);
            let mut biased = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let x = r_logits[e];
                let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                let s = sp.sqrt();
                scores.push(s);
                biased.push((e, s + exp_b[e]));
            }
            biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top: Vec<usize> = biased[..top_k].iter().map(|&(e, _)| e).collect();
            let sum_w: f64 = top.iter().map(|&e| scores[e]).sum();
            let mut moe_out = vec![0.0f64; h];
            for &e in &top {
                let w = (scores[e] / (sum_w + 1e-20)) * 1.5;
                let gw = &g_exps[e * exp_ff * h..(e + 1) * exp_ff * h];
                let uw = &u_exps[e * exp_ff * h..(e + 1) * exp_ff * h];
                let dw = &d_exps[e * h * exp_ff..(e + 1) * h * exp_ff];
                let gv = oracle_matvec(gw, &normed, exp_ff, h);
                let uv = oracle_matvec(uw, &normed, exp_ff, h);
                let inter: Vec<f64> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| {
                        let gc = g.min(10.0);
                        let uc = u.clamp(-10.0, 10.0);
                        (gc / (1.0 + (-gc).exp())) * uc
                    })
                    .collect();
                let dv = oracle_matvec(dw, &inter, h, exp_ff);
                for d in 0..h {
                    moe_out[d] += w * dv[d];
                }
            }
            let sg = oracle_matvec(&sh_g, &normed, exp_ff, h);
            let su = oracle_matvec(&sh_u, &normed, exp_ff, h);
            let sinter: Vec<f64> = sg
                .iter()
                .zip(su.iter())
                .map(|(&g, &u)| {
                    let gc = g.min(10.0);
                    let uc = u.clamp(-10.0, 10.0);
                    (gc / (1.0 + (-gc).exp())) * uc
                })
                .collect();
            let sout = oracle_matvec(&sh_d, &sinter, h, exp_ff);
            let ffn_out: Vec<f64> = moe_out
                .iter()
                .zip(sout.iter())
                .map(|(&a, &b)| a + b)
                .collect();
            let res = inp_4s[t].clone();
            let mut next = vec![0.0f64; 4 * h];
            for r_s in 0..4 {
                for d in 0..h {
                    let mut sum = ffn_post[r_s] * ffn_out[d];
                    for c_s in 0..4 {
                        sum += ffn_comb[r_s][c_s] * res[c_s * h + d];
                    }
                    next[r_s * h + d] = sum;
                }
            }
            inp_4s[t] = next;
        }
        prev_ffn_pre = Some(next_prev_ffn);
    }

    // 3. Final collapse + pre-norm conf_proj + output_norm -> shared lm_head -> chained Markov head.
    let last_pre = prev_ffn_pre.unwrap();
    let mut prev = anchor_tok as usize;
    let mut out_tokens = Vec::with_capacity(draft_len);
    let mut out_confs = Vec::with_capacity(draft_len);
    let mut out_logits = Vec::with_capacity(draft_len * v);
    for t in 0..draft_len {
        let mut cur = vec![0.0f64; h];
        for s in 0..4 {
            for d in 0..h {
                cur[d] += last_pre[t][s] * inp_4s[t][s * h + d];
            }
        }
        let normed = oracle_rmsnorm(&cur, &out_norm, eps);
        let base_logits = oracle_matvec(&lm_head, &normed, v, h);
        let w1_prev = &mw1[prev * r..(prev + 1) * r];
        let bias = oracle_matvec(&mw2, w1_prev, v, r);
        let mut logits: Vec<f64> = base_logits
            .iter()
            .zip(bias.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        out_logits.extend_from_slice(&logits);

        let mut feat = cur.clone();
        feat.extend_from_slice(w1_prev);
        let conf_raw: f64 = conf_w
            .iter()
            .zip(feat.iter())
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            + conf_b;
        out_confs.push(1.0 / (1.0 + (-conf_raw).exp()));

        for &b_id in banned {
            logits[b_id as usize] = f64::NEG_INFINITY;
        }
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(idx, _)| idx)
            .unwrap();
        out_tokens.push(best as u32);
        prev = best;
    }
    (out_tokens, out_confs, out_logits)
}

fn bytes_to_f16_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| blocks::engram::f16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn assert_active_snapshots_match(
    label: &str,
    got: &DeepSeekV4PrefixSnapshot,
    expected: &DeepSeekV4PrefixSnapshot,
    pre_verify_len: usize,
    require_bit_exact: bool,
) {
    assert_eq!(got.seq_len, expected.seq_len, "{label}: seq_len mismatch");
    assert_eq!(
        got.engram_history, expected.engram_history,
        "{label}: engram_history mismatch"
    );
    assert_eq!(
        got.comp_sources.len(),
        expected.comp_sources.len(),
        "{label}: comp_sources count mismatch"
    );

    let row_bytes = got.head_dim * std::mem::size_of::<u16>();
    let active_start = got.seq_len.saturating_sub(got.sliding_window);
    for il in 0..got.num_layers {
        for pos in active_start..got.seq_len {
            let slot = pos % got.swa_ring_capacity;
            let got_row = &got.swa_kv_bytes[il][slot * row_bytes..(slot + 1) * row_bytes];
            let exp_row = &expected.swa_kv_bytes[il][slot * row_bytes..(slot + 1) * row_bytes];
            if require_bit_exact || pos < pre_verify_len {
                assert_eq!(
                    got_row, exp_row,
                    "{label}: active SWA slot mismatch at layer {il} pos {pos}"
                );
            } else {
                let g = bytes_to_f16_vec(got_row);
                let e = bytes_to_f16_vec(exp_row);
                let cos = cosine_similarity(&g, &e);
                assert!(
                    cos >= 0.9995,
                    "{label}: post-verify SWA layer {il} pos {pos} cos_sim={cos}"
                );
            }
        }
    }

    for (gs, es) in got.comp_sources.iter().zip(expected.comp_sources.iter()) {
        assert_eq!(gs.layer_idx, es.layer_idx, "{label}: comp layer_idx");
        assert_eq!(gs.ratio, es.ratio, "{label}: comp ratio");
        assert_eq!(gs.comp_len, es.comp_len, "{label}: comp_len");
        assert_eq!(gs.has_carry, es.has_carry, "{label}: has_carry");
        assert_eq!(
            gs.carry_kv_bytes.is_some(),
            es.carry_kv_bytes.is_some(),
            "{label}: carry_kv presence"
        );
        assert_eq!(
            gs.carry_score_bytes.is_some(),
            es.carry_score_bytes.is_some(),
            "{label}: carry_score presence"
        );
        let pre_comp_rows = pre_verify_len / gs.ratio;
        let pre_kv_bytes = pre_comp_rows * got.head_dim * std::mem::size_of::<u16>();
        let pre_ik_bytes = pre_comp_rows * got.idx_key_len * std::mem::size_of::<u16>();
        assert_eq!(
            &gs.comp_kv_bytes[..pre_kv_bytes],
            &es.comp_kv_bytes[..pre_kv_bytes],
            "{label}: pre-verify comp_kv bytes mutated at layer {}",
            gs.layer_idx
        );
        assert_eq!(
            &gs.ik_cache_bytes[..pre_ik_bytes],
            &es.ik_cache_bytes[..pre_ik_bytes],
            "{label}: pre-verify ik_cache bytes mutated at layer {}",
            gs.layer_idx
        );
        if require_bit_exact {
            assert_eq!(
                gs, es,
                "{label}: exact comp_source mismatch at layer {}",
                gs.layer_idx
            );
        } else {
            if gs.comp_kv_bytes.len() > pre_kv_bytes {
                let g = bytes_to_f16_vec(&gs.comp_kv_bytes[pre_kv_bytes..]);
                let e = bytes_to_f16_vec(&es.comp_kv_bytes[pre_kv_bytes..]);
                let cos = cosine_similarity(&g, &e);
                assert!(
                    cos >= 0.9995,
                    "{label}: layer {} comp_kv cos_sim={cos}",
                    gs.layer_idx
                );
            }
            if gs.ik_cache_bytes.len() > pre_ik_bytes {
                let g = bytes_to_f16_vec(&gs.ik_cache_bytes[pre_ik_bytes..]);
                let e = bytes_to_f16_vec(&es.ik_cache_bytes[pre_ik_bytes..]);
                let cos = cosine_similarity(&g, &e);
                assert!(
                    cos >= 0.9995,
                    "{label}: layer {} ik_cache cos_sim={cos}",
                    gs.layer_idx
                );
            }
            if let (Some(g_kv), Some(e_kv)) = (&gs.carry_kv_bytes, &es.carry_kv_bytes) {
                let g = bytes_to_f32_vec(g_kv);
                let e = bytes_to_f32_vec(e_kv);
                let cos = cosine_similarity(&g, &e);
                assert!(
                    cos >= 0.9999 && max_abs_diff(&g, &e) < 5e-3,
                    "{label}: layer {} carry_kv cos_sim={cos}, max_abs={}",
                    gs.layer_idx,
                    max_abs_diff(&g, &e)
                );
            }
            if let (Some(g_sc), Some(e_sc)) = (&gs.carry_score_bytes, &es.carry_score_bytes) {
                let g = bytes_to_f32_vec(g_sc);
                let e = bytes_to_f32_vec(e_sc);
                let cos = cosine_similarity(&g, &e);
                assert!(
                    cos >= 0.9999 && max_abs_diff(&g, &e) < 5e-3,
                    "{label}: layer {} carry_score cos_sim={cos}, max_abs={}",
                    gs.layer_idx,
                    max_abs_diff(&g, &e)
                );
            }
        }
    }
}

#[test]
fn synthetic_6l_dspark_3l_gpu_vs_fp64_cpu_oracle_parity() {
    let tmp = TempModelDir::new("dspark-oracle");
    let shard1 = build_synthetic_6l_fixture(&tmp.dir);
    let dspark_path =
        build_synthetic_3l_dspark_fixture(&tmp.dir, "dspark-synth-MXFP4.gguf", 0xD5AA_0001);

    // Verify discover_gguf_shards skips sibling dflash sidecar and discover_compatible_dspark finds it.
    let shards =
        discover_gguf_shards(&tmp.dir).expect("discover backbone shards with sibling dspark");
    assert_eq!(shards.backbone_shards.len(), 2);

    let model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            tap_layers: vec![4, 5],
            ..Default::default()
        },
    )
    .expect("open 6L target with tap_layers=[4, 5]");

    match discover_compatible_dspark(
        &shard1,
        model.config().hidden_size,
        model.config().num_layers,
    )
    .expect("discover_compatible_dspark")
    {
        DsparkDiscovery::Selected { path: found, .. } => assert_eq!(found, dspark_path),
        other => panic!("expected DsparkDiscovery::Selected, got {other:?}"),
    }

    let drafter = DsparkDrafter::open(&dspark_path, &model).expect("open 3L DSpark drafter");
    assert_eq!(drafter.config().target_layers, vec![4, 5]);
    assert_eq!(drafter.config().block_size, 5);

    let vocab = model.config().vocab_size;

    // Exercise both short prompt (pos < swa) and SWA wrap-around (> 128 tokens, SWA Bounded Replay).
    for (case_name, prompt_len) in [("short_10", 10usize), ("wrap_135", 135usize)] {
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| ((i * 7 + 3) % (vocab - 1)) as u32)
            .collect();
        let mut target_state = model.new_state(256).unwrap();
        let out = model
            .prefill(
                &mut target_state,
                &prompt,
                32,
                DeepSeekV4LogitMode::LastTokenPerLane,
            )
            .unwrap();
        let anchor = argmax(&out.logits) as u32;

        // Test host injection path (matching GPU tap injection) + diagnostic readback.
        let mut draft_state = drafter.new_state().unwrap();
        drafter
            .inject_target_features_host(&mut draft_state, &out.hidden_taps, prompt_len, 0)
            .unwrap();
        assert_eq!(draft_state.next_pos(), prompt_len);
        assert_eq!(draft_state.valid_tokens(), prompt_len.min(128));

        let req = DsparkDraftRequest {
            draft_state: &draft_state,
            anchor_token_id: anchor,
            draft_len: 5,
            seq_pos: prompt_len,
            conf_threshold: 0.0,
            banned_token_ids: &[],
        };
        let gpu_diag = drafter
            .draft_block_with_diagnostics(&model, &req)
            .expect("gpu draft_block_with_diagnostics");

        let (cpu_toks, cpu_confs, cpu_logits) = run_dspark_fp64_oracle(
            &shard1,
            &dspark_path,
            &out.hidden_taps,
            prompt_len,
            anchor,
            5,
            &[],
        );

        assert_eq!(
            gpu_diag.tokens, cpu_toks,
            "{case_name}: drafted token IDs mismatch vs FP64 oracle"
        );
        for i in 0..5 {
            let gpu_row = &gpu_diag.logits[i * vocab..(i + 1) * vocab];
            let cpu_row: Vec<f32> = cpu_logits[i * vocab..(i + 1) * vocab]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let cos = cosine_similarity(gpu_row, &cpu_row);
            assert!(
                cos >= 0.9995,
                "{case_name} pos={i}: Markov logits cos_sim={cos} < 0.9995"
            );
            let conf_err = (f64::from(gpu_diag.confidences[i]) - cpu_confs[i]).abs();
            assert!(
                conf_err < 1e-3,
                "{case_name} pos={i}: conf mismatch gpu={} cpu={} (err={conf_err})",
                gpu_diag.confidences[i],
                cpu_confs[i]
            );
        }

        // Verify banned_token_ids masking (mask_eos_on_ignore_eos) changes argmax coherently vs oracle.
        let ban_first = [cpu_toks[0]];
        let req_ban = DsparkDraftRequest {
            draft_state: &draft_state,
            anchor_token_id: anchor,
            draft_len: 5,
            seq_pos: prompt_len,
            conf_threshold: 0.0,
            banned_token_ids: &ban_first,
        };
        let gpu_ban = drafter
            .draft_block_batched(&model, &[req_ban])
            .unwrap()
            .pop()
            .unwrap();
        let (cpu_ban_toks, _, _) = run_dspark_fp64_oracle(
            &shard1,
            &dspark_path,
            &out.hidden_taps,
            prompt_len,
            anchor,
            5,
            &ban_first,
        );
        assert_ne!(
            gpu_ban.tokens[0], ban_first[0],
            "{case_name}: banned token was not masked"
        );
        assert_eq!(
            gpu_ban.tokens, cpu_ban_toks,
            "{case_name}: banned-token chain mismatch vs oracle"
        );

        // Verify confidence early stopping truncates at the first position below threshold.
        let min_conf = gpu_diag
            .confidences
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let max_conf = gpu_diag
            .confidences
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mid_thresh = (min_conf + max_conf) * 0.5;
        let expected_len = gpu_diag
            .confidences
            .iter()
            .take_while(|&&c| c >= mid_thresh)
            .count();
        let req_thresh = DsparkDraftRequest {
            draft_state: &draft_state,
            anchor_token_id: anchor,
            draft_len: 5,
            seq_pos: prompt_len,
            conf_threshold: mid_thresh,
            banned_token_ids: &[],
        };
        let gpu_thresh = drafter
            .draft_block_batched(&model, &[req_thresh])
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(gpu_thresh.tokens.len(), expected_len);
        assert_eq!(gpu_thresh.tokens, &gpu_diag.tokens[..expected_len]);
    }
}

#[test]
fn synthetic_6l_dspark_bit_exact_rollback_oracle_and_batched_lanes() {
    let tmp = TempModelDir::new("dspark-rollback");
    let shard1 = build_synthetic_6l_fixture(&tmp.dir);
    let dspark_path =
        build_synthetic_3l_dspark_fixture(&tmp.dir, "dspark-synth-MXFP4.gguf", 0xD5AA_0002);

    let model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            tap_layers: vec![4, 5],
            ..Default::default()
        },
    )
    .expect("open 6L target");
    let drafter = DsparkDrafter::open(&dspark_path, &model).expect("open 3L DSpark");
    let vocab = model.config().vocab_size;

    // Test both even and odd starting seq_len (including across SWA-128 boundary!)
    // across EVERY committed count 0..=6 (covering partial accept AND intra-block early stop).
    let verify_block: [u32; 6] = [11, 17, 23, 29, 31, 37];
    let probe_next: [u32; 3] = [41, 43, 47];

    for &start_len in &[12usize, 13usize, 130usize, 131usize] {
        let prefix: Vec<u32> = (0..start_len)
            .map(|i| ((i * 5 + 1) % (vocab - 1)) as u32)
            .collect();
        let mut base_prefix = model.new_state(256).unwrap();
        model
            .prefill(&mut base_prefix, &prefix, 32, DeepSeekV4LogitMode::None)
            .unwrap();
        let prefix_snap = model.capture_prefix_snapshot(&base_prefix).unwrap();

        for committed in 0..=verify_block.len() {
            // Unspeculated baseline: advance prefix by exactly `verify_block[..committed]`.
            let mut baseline = model.new_state(256).unwrap();
            model
                .restore_prefix_snapshot(&mut baseline, &prefix_snap)
                .unwrap();
            if committed > 0 {
                model
                    .forward_batch_with_embeddings(
                        &mut [(
                            &mut baseline,
                            DeepSeekV4InputSegment::Text(&verify_block[..committed]),
                        )],
                        DeepSeekV4LogitMode::None,
                    )
                    .unwrap();
            }
            let base_snap = model.capture_prefix_snapshot(&baseline).unwrap();
            let base_next = model
                .prefill(
                    &mut baseline,
                    &probe_next,
                    16,
                    DeepSeekV4LogitMode::AllTokens,
                )
                .unwrap();

            // Speculative verify of all 6 tokens + rollback to `committed`.
            let mut spec = model.new_state(256).unwrap();
            model
                .restore_prefix_snapshot(&mut spec, &prefix_snap)
                .unwrap();
            spec.arm_verify_rollback(model.device(), 6).unwrap();
            model
                .forward_batch_with_options(
                    &mut [(&mut spec, DeepSeekV4InputSegment::Text(&verify_block))],
                    DeepSeekV4LogitMode::AllTokens,
                    false,
                )
                .unwrap();
            spec.rollback_verify_to(model.device(), committed, &verify_block[..committed])
                .unwrap();
            spec.disarm_verify_rollback();

            let spec_snap = model.capture_prefix_snapshot(&spec).unwrap();
            assert_active_snapshots_match(
                &format!("start={start_len}/committed={committed}"),
                &spec_snap,
                &base_snap,
                start_len,
                committed == 0,
            );

            // Also verify bit-exact determinism when two M=6 verify passes with different
            // rejected tails (`verify_block` vs `alt_verify_block`) roll back to `committed`:
            // rejected tail tokens MUST leave zero observable residue on active state!
            if committed > 0 && committed < verify_block.len() {
                let mut alt_block = verify_block;
                for slot in &mut alt_block[committed..] {
                    *slot = (*slot + 13) % (vocab as u32 - 1);
                }
                let mut spec_alt = model.new_state(256).unwrap();
                model
                    .restore_prefix_snapshot(&mut spec_alt, &prefix_snap)
                    .unwrap();
                spec_alt.arm_verify_rollback(model.device(), 6).unwrap();
                model
                    .forward_batch_with_options(
                        &mut [(&mut spec_alt, DeepSeekV4InputSegment::Text(&alt_block))],
                        DeepSeekV4LogitMode::AllTokens,
                        false,
                    )
                    .unwrap();
                spec_alt
                    .rollback_verify_to(model.device(), committed, &alt_block[..committed])
                    .unwrap();
                let alt_snap = model.capture_prefix_snapshot(&spec_alt).unwrap();
                assert_active_snapshots_match(
                    &format!("start={start_len}/committed={committed}/tail_isolation"),
                    &spec_snap,
                    &alt_snap,
                    start_len,
                    true,
                );
            }

            let spec_next = model
                .prefill(&mut spec, &probe_next, 16, DeepSeekV4LogitMode::AllTokens)
                .unwrap();
            for (row, (g, e)) in spec_next
                .logits
                .chunks_exact(vocab)
                .zip(base_next.logits.chunks_exact(vocab))
                .enumerate()
            {
                let cos = cosine_similarity(g, e);
                assert!(
                    cos >= 0.9999,
                    "start={start_len}/committed={committed} probe row={row}: cos_sim={cos}"
                );
                assert_eq!(argmax(g), argmax(e));
            }
        }
    }

    // Concurrent c=3 batched verify -> Submit 2 (fused rollback + GPU tap inject + heterogeneous draft).
    let prompts: [Vec<u32>; 3] = [
        vec![2, 4, 6, 8, 10, 12],
        vec![3, 6, 9, 12, 15, 18, 21],
        vec![5, 10, 15, 20, 25],
    ];
    let mut t_states = Vec::new();
    let mut d_states = Vec::new();
    let mut anchors = Vec::new();
    for p in &prompts {
        let mut ts = model.new_state(256).unwrap();
        let out = model
            .prefill(&mut ts, p, 32, DeepSeekV4LogitMode::LastTokenPerLane)
            .unwrap();
        let mut ds = drafter.new_state().unwrap();
        drafter
            .inject_target_features_host(&mut ds, &out.hidden_taps, p.len(), 0)
            .unwrap();
        ts.arm_verify_rollback(model.device(), 6).unwrap();
        anchors.push(argmax(&out.logits) as u32);
        t_states.push(ts);
        d_states.push(ds);
    }

    // Heterogeneous draft lengths [5, 3, 2] with heterogeneous banned sets.
    let draft_outs = drafter
        .draft_block_batched(
            &model,
            &[
                DsparkDraftRequest {
                    draft_state: &d_states[0],
                    anchor_token_id: anchors[0],
                    draft_len: 5,
                    seq_pos: t_states[0].seq_len(),
                    conf_threshold: 0.0,
                    banned_token_ids: &[1],
                },
                DsparkDraftRequest {
                    draft_state: &d_states[1],
                    anchor_token_id: anchors[1],
                    draft_len: 3,
                    seq_pos: t_states[1].seq_len(),
                    conf_threshold: 0.0,
                    banned_token_ids: &[],
                },
                DsparkDraftRequest {
                    draft_state: &d_states[2],
                    anchor_token_id: anchors[2],
                    draft_len: 2,
                    seq_pos: t_states[2].seq_len(),
                    conf_threshold: 0.0,
                    banned_token_ids: &[1],
                },
            ],
        )
        .expect("heterogeneous c=3 draft_block_batched");
    assert_eq!(draft_outs[0].tokens.len(), 5);
    assert_eq!(draft_outs[1].tokens.len(), 3);
    assert_eq!(draft_outs[2].tokens.len(), 2);

    // Submit 1: Batched target verify (`total_tokens = 6 + 4 + 3 = 13 <= 16`).
    let mut v_seqs: Vec<Vec<u32>> = Vec::new();
    for i in 0..3 {
        let mut seq = vec![anchors[i]];
        seq.extend_from_slice(&draft_outs[i].tokens);
        v_seqs.push(seq);
    }
    let start_pos: Vec<usize> = t_states.iter().map(|s| s.seq_len()).collect();
    {
        let (s0, rest) = t_states.split_at_mut(1);
        let (s1, s2) = rest.split_at_mut(1);
        model
            .forward_batch_with_options(
                &mut [
                    (&mut s0[0], DeepSeekV4InputSegment::Text(&v_seqs[0])),
                    (&mut s1[0], DeepSeekV4InputSegment::Text(&v_seqs[1])),
                    (&mut s2[0], DeepSeekV4InputSegment::Text(&v_seqs[2])),
                ],
                DeepSeekV4LogitMode::AllTokens,
                false,
            )
            .unwrap();
    }

    // Submit 2: Single GPU command buffer fusing rollback + GPU tap inject + next-round draft (lane 2 exits!).
    let committed_counts = [1usize, 4usize, 2usize];
    let tok_offsets = [0usize, v_seqs[0].len(), v_seqs[0].len() + v_seqs[1].len()];
    let enc = model.device().encode().unwrap();
    for i in 0..3 {
        t_states[i]
            .encode_rollback_verify_to(&enc, committed_counts[i], &v_seqs[i][..committed_counts[i]])
            .unwrap();
    }
    model.with_gpu_tap_buffers(|taps, total_tok| {
        assert_eq!(total_tok, v_seqs.iter().map(Vec::len).sum::<usize>());
        let (d0, drest) = d_states.split_at_mut(1);
        let (d1, d2) = drest.split_at_mut(1);
        let mut inj = [
            DsparkInjectLane {
                draft_state: &mut d0[0],
                tok_offset: tok_offsets[0],
                token_count: committed_counts[0],
                start_pos: start_pos[0],
            },
            DsparkInjectLane {
                draft_state: &mut d1[0],
                tok_offset: tok_offsets[1],
                token_count: committed_counts[1],
                start_pos: start_pos[1],
            },
            DsparkInjectLane {
                draft_state: &mut d2[0],
                tok_offset: tok_offsets[2],
                token_count: committed_counts[2],
                start_pos: start_pos[2],
            },
        ];
        drafter
            .encode_inject_target_features_gpu(&enc, taps, &mut inj)
            .unwrap();
    });
    // Continuing lanes 0 and 1 draft next round inside the SAME Submit 2 encoder.
    let plan = drafter
        .encode_draft_block_batched(
            &enc,
            &model,
            &[
                DsparkDraftRequest {
                    draft_state: &d_states[0],
                    anchor_token_id: 7,
                    draft_len: 5,
                    seq_pos: t_states[0].seq_len(),
                    conf_threshold: 0.0,
                    banned_token_ids: &[],
                },
                DsparkDraftRequest {
                    draft_state: &d_states[1],
                    anchor_token_id: 9,
                    draft_len: 5,
                    seq_pos: t_states[1].seq_len(),
                    conf_threshold: 0.0,
                    banned_token_ids: &[],
                },
            ],
            false,
        )
        .unwrap();
    enc.finish().unwrap();
    let round2 = drafter.read_draft_block_outputs(&plan).unwrap();
    assert_eq!(round2.len(), 2);
    assert_eq!(round2[0].tokens.len(), 5);
    assert_eq!(round2[1].tokens.len(), 5);
    for i in 0..3 {
        assert_eq!(t_states[i].seq_len(), start_pos[i] + committed_counts[i]);
        assert_eq!(d_states[i].next_pos(), t_states[i].seq_len());
    }
}

#[test]
fn synthetic_6l_dspark_snapshot_v1_v2_streaming_and_multimodal() {
    let tmp = TempModelDir::new("dspark-v2-stream-mm");
    let shard1 = build_synthetic_6l_fixture(&tmp.dir);
    let dspark_path =
        build_synthetic_3l_dspark_fixture(&tmp.dir, "dspark-synth-MXFP4.gguf", 0xD5AA_0003);

    let full_model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            tap_layers: vec![4, 5],
            expert_residency: deepseek_v4_flash::ExpertResidencyPolicy::ForceResident,
            ..Default::default()
        },
    )
    .expect("open FullResident target");
    let full_drafter =
        DsparkDrafter::open(&dspark_path, &full_model).expect("open FullResident DSpark");

    // 1. DSV4SNAP v2 round-trip + v1 / fingerprint-mismatch fail-open restore.
    let prompt: Vec<u32> = (0..19).map(|i| ((i * 3 + 2) % 63) as u32).collect();
    let mut ts = full_model.new_state(128).unwrap();
    let pre = full_model
        .prefill(&mut ts, &prompt, 16, DeepSeekV4LogitMode::LastTokenPerLane)
        .unwrap();
    let anchor = argmax(&pre.logits) as u32;
    let mut ds = full_drafter.new_state().unwrap();
    full_drafter
        .inject_target_features_host(&mut ds, &pre.hidden_taps, prompt.len(), 0)
        .unwrap();

    let ref_draft = full_drafter
        .draft_block_with_diagnostics(
            &full_model,
            &DsparkDraftRequest {
                draft_state: &ds,
                anchor_token_id: anchor,
                draft_len: 5,
                seq_pos: ts.seq_len(),
                conf_threshold: 0.0,
                banned_token_ids: &[],
            },
        )
        .unwrap();

    let dspark_snap = ds.capture_swa_snapshot(full_drafter.fingerprint()).unwrap();
    let snap_v2 = full_model
        .capture_prefix_snapshot(&ts)
        .unwrap()
        .with_dspark_swa(Some(dspark_snap));
    let decoded_v2 = DeepSeekV4PrefixSnapshot::from_bytes(&snap_v2.to_bytes()).unwrap();
    assert_eq!(decoded_v2, snap_v2);

    let mut ds_restored = full_drafter.new_state().unwrap();
    let matched = ds_restored
        .restore_swa_snapshot(
            decoded_v2.seq_len,
            decoded_v2.dspark_swa.as_ref().unwrap(),
            &full_drafter.fingerprint(),
        )
        .unwrap();
    assert!(
        matched,
        "matching drafter fingerprint must restore SWA ring"
    );
    let restored_draft = full_drafter
        .draft_block_with_diagnostics(
            &full_model,
            &DsparkDraftRequest {
                draft_state: &ds_restored,
                anchor_token_id: anchor,
                draft_len: 5,
                seq_pos: decoded_v2.seq_len,
                conf_threshold: 0.0,
                banned_token_ids: &[],
            },
        )
        .unwrap();
    assert_eq!(restored_draft.tokens, ref_draft.tokens);
    assert!(max_abs_diff(&restored_draft.logits, &ref_draft.logits) < 1e-5);

    // Mismatched drafter fingerprint fails open (resets empty ring at seq_len, still drafts cleanly).
    let mut bad_fp = full_drafter.fingerprint();
    bad_fp[0] ^= 0xFF;
    let mut ds_mismatch = full_drafter.new_state().unwrap();
    let matched_bad = ds_mismatch
        .restore_swa_snapshot(
            decoded_v2.seq_len,
            decoded_v2.dspark_swa.as_ref().unwrap(),
            &bad_fp,
        )
        .unwrap();
    assert!(!matched_bad, "mismatched fingerprint must fail open");
    assert_eq!(ds_mismatch.next_pos(), decoded_v2.seq_len);
    assert_eq!(ds_mismatch.valid_tokens(), 0);
    let cold_draft = full_drafter
        .draft_block_batched(
            &full_model,
            &[DsparkDraftRequest {
                draft_state: &ds_mismatch,
                anchor_token_id: anchor,
                draft_len: 5,
                seq_pos: decoded_v2.seq_len,
                conf_threshold: 0.0,
                banned_token_ids: &[],
            }],
        )
        .unwrap();
    assert_eq!(cold_draft[0].tokens.len(), 5);
    assert!(cold_draft[0].confidences.iter().all(|c| c.is_finite()));

    // 2. MoeSlotPool RawSplit streamed target + DSpark parity vs FullResident.
    let shards =
        deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(&shard1, &[]).expect("shards");
    let specs = full_model.config().moe_layer_specs(&shards).unwrap();
    let tight_cap: usize = specs.iter().map(|s| s.top_k * s.bytes_per_expert).sum();
    let streamed_model = DeepSeekV4FlashModel::open(
        &shard1,
        DeepSeekV4OpenOptions {
            engram_cache_bytes: 512 * 1024,
            engram_pread_threads: 4,
            max_batch_tokens: 64,
            tap_layers: vec![4, 5],
            expert_residency: deepseek_v4_flash::ExpertResidencyPolicy::CappedBytes(tight_cap),
            ..Default::default()
        },
    )
    .expect("open streamed target");
    assert!(streamed_model.is_moe_streamed());
    let streamed_drafter = DsparkDrafter::open(&dspark_path, &streamed_model).unwrap();

    let mut ts_st = streamed_model.new_state(128).unwrap();
    let pre_st = streamed_model
        .prefill(
            &mut ts_st,
            &prompt,
            16,
            DeepSeekV4LogitMode::LastTokenPerLane,
        )
        .unwrap();
    let mut ds_st = streamed_drafter.new_state().unwrap();
    streamed_drafter
        .inject_target_features_host(&mut ds_st, &pre_st.hidden_taps, prompt.len(), 0)
        .unwrap();
    let st_draft = streamed_drafter
        .draft_block_with_diagnostics(
            &streamed_model,
            &DsparkDraftRequest {
                draft_state: &ds_st,
                anchor_token_id: anchor,
                draft_len: 5,
                seq_pos: ts_st.seq_len(),
                conf_threshold: 0.0,
                banned_token_ids: &[],
            },
        )
        .unwrap();
    assert_eq!(st_draft.tokens, ref_draft.tokens);
    assert!(cosine_similarity(&st_draft.logits, &ref_draft.logits) >= 0.99999);

    // 3. Multimodal [text, ImageEmbeddings, text] prompt taps -> DSpark inject + draft + rollback.
    let h = full_model.config().hidden_size;
    let img_emb = gen_synthetic_image_embeddings(0x7788_99AA, 4, h);
    let mut mm_ts = full_model.new_state(128).unwrap();
    let mm_out = full_model
        .forward_multimodal_segments(
            &mut mm_ts,
            &[
                DeepSeekV4InputSegment::Text(&[2, 5, 9]),
                DeepSeekV4InputSegment::ImageEmbeddings {
                    embeddings_f32: &img_emb,
                    token_count: 4,
                },
                DeepSeekV4InputSegment::Text(&[14, 19]),
            ],
            16,
            DeepSeekV4LogitMode::LastTokenPerLane,
        )
        .unwrap();
    assert_eq!(mm_ts.seq_len(), 9);
    let mut mm_ds = full_drafter.new_state().unwrap();
    full_drafter
        .inject_target_features_host(&mut mm_ds, &mm_out.hidden_taps, mm_ts.seq_len(), 0)
        .unwrap();
    assert_eq!(mm_ds.next_pos(), 9);
    assert_eq!(mm_ds.valid_tokens(), 9);
    let mm_anchor = argmax(&mm_out.logits) as u32;
    let mm_draft = full_drafter
        .draft_block_batched(
            &full_model,
            &[DsparkDraftRequest {
                draft_state: &mm_ds,
                anchor_token_id: mm_anchor,
                draft_len: 5,
                seq_pos: mm_ts.seq_len(),
                conf_threshold: 0.0,
                banned_token_ids: &[],
            }],
        )
        .unwrap();
    assert_eq!(mm_draft[0].tokens.len(), 5);
    assert!(mm_draft[0].confidences.iter().all(|c| c.is_finite()));
}
