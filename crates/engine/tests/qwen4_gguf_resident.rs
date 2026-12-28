#![forbid(unsafe_code)]

//! End-to-end `Engine` integration tests for `qwen4exp` GGUF v3 checkpoints
//! (`Qwen3.8-Flash-Next`), covering:
//! - `detect_model_family` & `is_qwen4_directory` routing (file, directory,
//!   Shard-1-only + explicit `--ple`, SafeTensors untouched, non-`qwen4exp`
//!   ignored),
//! - Cold Tier `mmproj` namespace isolation (`mmproj` active vs `--no-vision`)
//!   and reload determinism,
//! - `MemoryPressureLevel::{Warn, Critical}` shedding and `Overloaded`
//!   admission refusal + recovery via `Engine::open_with_pressure_source`,
//! - Continuous batching (`c = 2`), `ReasoningEffort::Medium`, `<think>`,
//!   XML `<tool_call>` chat rendering, and multimodal image inference.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
#[cfg(feature = "device-tests")]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "device-tests")]
use std::sync::Arc;

use engine::{detect_model_family, is_qwen4_directory, ModelFamily};
#[cfg(feature = "device-tests")]
use engine::{
    ActivationFormat, Content, ContentPart, Engine, EngineConfig, EngineError, EngineOpenOptions,
    ExpertResidencyPolicy, FinishReason, GenerationRequest, KvFormat, MemoryPressureLevel,
    MemoryPressureSource, Message, PrefixCacheConfig, RawFrame, Role, SamplingOverrides,
    StreamEvent, Tool, VisualKind, VisualPart, VisualSource, DEFAULT_MAX_IMAGES,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie_engine_qwen4_gguf_{tag}_{}_{id}",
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

fn gpt2_byte_to_char() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0u32..256 {
        let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        map[b as usize] = if keep {
            char::from_u32(b).unwrap()
        } else {
            let ch = char::from_u32(256 + extra).unwrap();
            extra += 1;
            ch
        };
    }
    map
}

enum KvVal {
    U16(u16),
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrI64(Vec<i64>),
    ArrF32(Vec<f32>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<String>),
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ggml_type_u32: u32,
    data: Vec<u8>,
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf(path: &Path, kvs: &[(&str, KvVal)], tensors: &[TensorDef]) {
    let alignment = 32usize;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut hdr, k);
        match v {
            KvVal::U16(x) => {
                hdr.extend_from_slice(&2u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            KvVal::U32(x) => {
                hdr.extend_from_slice(&4u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            KvVal::F32(x) => {
                hdr.extend_from_slice(&6u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            KvVal::Bool(x) => {
                hdr.extend_from_slice(&7u32.to_le_bytes());
                hdr.push(u8::from(*x));
            }
            KvVal::Str(s) => {
                hdr.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut hdr, s);
            }
            KvVal::ArrU32(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&4u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrI32(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&5u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrU64(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&10u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrI64(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&11u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrF32(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&6u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrBool(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&7u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for &x in xs {
                    hdr.push(u8::from(x));
                }
            }
            KvVal::ArrStr(xs) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&8u32.to_le_bytes());
                hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for s in xs {
                    push_str(&mut hdr, s);
                }
            }
        }
    }
    let mut rel = 0usize;
    let mut offs = Vec::with_capacity(tensors.len());
    for t in tensors {
        let aligned = rel.div_ceil(alignment) * alignment;
        offs.push(aligned);
        rel = aligned + t.data.len();
    }
    for (t, &off) in tensors.iter().zip(offs.iter()) {
        push_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&t.ggml_type_u32.to_le_bytes());
        hdr.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let start = hdr.len().div_ceil(alignment) * alignment;
    hdr.resize(start, 0);
    let mut file = File::create(path).expect("create synthetic GGUF");
    file.write_all(&hdr).unwrap();
    let mut cur = 0usize;
    for (t, &off) in tensors.iter().zip(offs.iter()) {
        if off > cur {
            file.write_all(&vec![0u8; off - cur]).unwrap();
        }
        file.write_all(&t.data).unwrap();
        cur = off + t.data.len();
    }
}

struct SyntheticQwen4ExpFixture {
    _dir: TempDir,
    shard1_path: PathBuf,
    shard2_ple_path: PathBuf,
    mmproj_path: PathBuf,
}

impl SyntheticQwen4ExpFixture {
    fn dir(&self) -> &Path {
        self._dir.path()
    }
}

fn build_synthetic_qwen4exp(
    tag: &str,
    with_shard2: bool,
    with_mmproj: bool,
) -> SyntheticQwen4ExpFixture {
    let dir = TempDir::new(tag);
    let mut rng = Rng::new(0x0004_E8A7_2026);
    let b2c = gpt2_byte_to_char();
    let mut tokens: Vec<String> = (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
    let mut token_types: Vec<i32> = vec![1; 256];
    for sp in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<tool_call>",
        "</tool_call>",
    ] {
        tokens.push(sp.to_owned());
        token_types.push(3);
    }
    let vocab = tokens.len();
    let eos_id = 258u32;
    let image_id = 263u32;

    let h = 256usize;
    let hc = 4usize;
    let hc_dim = hc * h;
    let hc_lr = 256usize;
    let moe_inter = 640usize;
    let shared_inter = 256usize;
    let num_experts = 16usize;
    let top_k = 10usize;
    let gdn_kh = 2usize;
    let gdn_vh = 4usize;
    let gdn_hd = 64usize;
    let gdn_val = gdn_vh * gdn_hd;
    let gdn_conv = 2 * gdn_kh * gdn_hd + gdn_val;
    let qsa_nq = 4usize;
    let qsa_nkv = 2usize;
    let qsa_hd = 64usize;
    let idx_nh = 2usize;
    let idx_hd = 32usize;
    let ple_head_dim = 32usize;
    let ple_head_vocab: Vec<u64> = vec![31, 37, 41, 43, 47, 53, 59, 61];
    let mut ple_offsets = Vec::new();
    let mut ple_rows = 0u64;
    for &s in &ple_head_vocab {
        ple_offsets.push(ple_rows);
        ple_rows += s;
    }
    let ple_embed_dim = ple_head_vocab.len() * ple_head_dim;

    let gen_f32 = |rng: &mut Rng, n: usize, scale: f32, bias: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
        }
        out
    };
    let gen_f16 = |rng: &mut Rng, n: usize, scale: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&f32_to_f16_bits(rng.next_f32(scale)).to_le_bytes());
        }
        out
    };
    let gen_bf16 = |rng: &mut Rng, n: usize, scale: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&qwen4::f32_to_bf16_rne(rng.next_f32(scale)).to_le_bytes());
        }
        out
    };
    let gen_q8_0 = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let nblk = rows * (cols / 32);
        let mut out = Vec::with_capacity(nblk * 34);
        let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..32 {
                out.push((((rng.next_u32() & 0x7F) as i8).wrapping_sub(64)) as u8);
            }
        }
        out
    };
    let gen_iq4_nl = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let nblk = rows * (cols / 32);
        let mut out = Vec::with_capacity(nblk * 18);
        let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..16 {
                out.push((rng.next_u32() & 0xFF) as u8);
            }
        }
        out
    };
    let gen_iq1_m = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 56);
        let d = f32_to_f16_bits(scale);
        let sc0 = ((d & 0x000F) << 12) | 0x0249;
        let sc1 = ((d & 0x00F0) << 8) | 0x0249;
        let sc2 = ((d & 0x0F00) << 4) | 0x0249;
        let sc3 = (d & 0xF000) | 0x0249;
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
    };

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".to_owned(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: 8,
            data: gen_q8_0(&mut rng, vocab, h, 0.15),
        },
        TensorDef {
            name: "output.weight".to_owned(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: 8,
            data: gen_q8_0(&mut rng, vocab, h, 0.10),
        },
        TensorDef {
            name: "output_hc_norm.weight".to_owned(),
            dims: vec![h as u64, hc as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
        },
        TensorDef {
            name: "output_hc_down.weight".to_owned(),
            dims: vec![hc_dim as u64, hc_lr as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, hc_lr * hc_dim, 0.04, 0.0),
        },
        TensorDef {
            name: "output_hc_up.weight".to_owned(),
            dims: vec![hc_lr as u64, hc_dim as u64],
            ggml_type_u32: 1,
            data: gen_f16(&mut rng, hc_dim * hc_lr, 0.04),
        },
    ];

    for l in 0..4usize {
        for slot in ["hc_attn", "hc_ffn"] {
            tensors.push(TensorDef {
                name: format!("blk.{l}.{slot}_norm.weight"),
                dims: vec![h as u64, hc as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.{slot}_up.weight"),
                dims: vec![hc_lr as u64, hc_dim as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, hc_dim * hc_lr, 0.03, 0.0),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.{slot}_down_inject.weight"),
                dims: vec![hc_dim as u64, (hc_lr + hc) as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, (hc_lr + hc) * hc_dim, 0.03, 0.0),
            });
        }
        if l == 1 {
            tensors.push(TensorDef {
                name: "blk.1.ple_key.weight".to_owned(),
                dims: vec![ple_embed_dim as u64, hc_dim as u64],
                ggml_type_u32: 20,
                data: gen_iq4_nl(&mut rng, hc_dim, ple_embed_dim, 0.08),
            });
            tensors.push(TensorDef {
                name: "blk.1.ple_value.weight".to_owned(),
                dims: vec![ple_embed_dim as u64, h as u64],
                ggml_type_u32: 20,
                data: gen_iq4_nl(&mut rng, h, ple_embed_dim, 0.08),
            });
            for nn in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                tensors.push(TensorDef {
                    name: format!("blk.1.{nn}.weight"),
                    dims: vec![h as u64, hc as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
                });
            }
            tensors.push(TensorDef {
                name: "blk.1.ple_conv1d.weight".to_owned(),
                dims: vec![4, 1, hc_dim as u64],
                ggml_type_u32: 1,
                data: gen_f16(&mut rng, hc_dim * 4, 0.10),
            });
        }
        if l < 3 {
            tensors.push(TensorDef {
                name: format!("blk.{l}.attn_qkv_gate.weight"),
                dims: vec![h as u64, (gdn_conv + gdn_val) as u64],
                ggml_type_u32: 8,
                data: gen_q8_0(&mut rng, gdn_conv + gdn_val, h, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_beta_alpha.weight"),
                dims: vec![h as u64, (2 * gdn_vh) as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, 2 * gdn_vh * h, 0.05, 0.0),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_out.weight"),
                dims: vec![gdn_val as u64, h as u64],
                ggml_type_u32: 8,
                data: gen_q8_0(&mut rng, h, gdn_val, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_conv1d.weight"),
                dims: vec![4, gdn_conv as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, gdn_conv * 4, 0.1, 0.0),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_dt.bias"),
                dims: vec![gdn_vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, gdn_vh, 0.2, 0.0),
            });
            let mut ssm_a = Vec::with_capacity(gdn_vh * 4);
            for hi in 0..gdn_vh {
                ssm_a.extend_from_slice(&(-(0.3 + 0.2 * hi as f32)).to_le_bytes());
            }
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_a"),
                dims: vec![gdn_vh as u64],
                ggml_type_u32: 0,
                data: ssm_a,
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_norm.weight"),
                dims: vec![gdn_hd as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, gdn_hd, 0.05, 1.0),
            });
        } else {
            tensors.push(TensorDef {
                name: "blk.3.attn_q.weight".to_owned(),
                dims: vec![h as u64, (2 * qsa_nq * qsa_hd) as u64],
                ggml_type_u32: 8,
                data: gen_q8_0(&mut rng, 2 * qsa_nq * qsa_hd, h, 0.06),
            });
            tensors.push(TensorDef {
                name: "blk.3.attn_k.weight".to_owned(),
                dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                ggml_type_u32: 8,
                data: gen_q8_0(&mut rng, qsa_nkv * qsa_hd, h, 0.06),
            });
            tensors.push(TensorDef {
                name: "blk.3.attn_v.weight".to_owned(),
                dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                ggml_type_u32: 8,
                data: gen_q8_0(&mut rng, qsa_nkv * qsa_hd, h, 0.06),
            });
            tensors.push(TensorDef {
                name: "blk.3.attn_output.weight".to_owned(),
                dims: vec![(qsa_nq * qsa_hd) as u64, h as u64],
                ggml_type_u32: 8,
                data: gen_q8_0(&mut rng, h, qsa_nq * qsa_hd, 0.06),
            });
            for n in ["attn_q_norm", "attn_k_norm"] {
                tensors.push(TensorDef {
                    name: format!("blk.3.{n}.weight"),
                    dims: vec![qsa_hd as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, qsa_hd, 0.05, 1.0),
                });
            }
            tensors.push(TensorDef {
                name: "blk.3.indexer.q_proj.weight".to_owned(),
                dims: vec![h as u64, (idx_nh * idx_hd) as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, idx_nh * idx_hd * h, 0.05, 0.0),
            });
            tensors.push(TensorDef {
                name: "blk.3.indexer.k_proj.weight".to_owned(),
                dims: vec![h as u64, idx_hd as u64],
                ggml_type_u32: 1,
                data: gen_f16(&mut rng, idx_hd * h, 0.05),
            });
            for n in ["indexer.q_norm", "indexer.k_norm"] {
                tensors.push(TensorDef {
                    name: format!("blk.3.{n}.weight"),
                    dims: vec![idx_hd as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, idx_hd, 0.05, 1.0),
                });
            }
        }
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_gate_inp.weight"),
            dims: vec![h as u64, num_experts as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, num_experts * h, 0.15, 0.0),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            dims: vec![h as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, h, 0.08, 0.0),
        });
        for (sn, rows, cols) in [
            ("ffn_gate_shexp", shared_inter, h),
            ("ffn_up_shexp", shared_inter, h),
            ("ffn_down_shexp", h, shared_inter),
        ] {
            tensors.push(TensorDef {
                name: format!("blk.{l}.{sn}.weight"),
                dims: vec![cols as u64, rows as u64],
                ggml_type_u32: 8,
                data: gen_q8_0(&mut rng, rows, cols, 0.05),
            });
        }
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_gate_up_exps.weight"),
            dims: vec![h as u64, (2 * moe_inter) as u64, num_experts as u64],
            ggml_type_u32: 29,
            data: gen_iq1_m(&mut rng, num_experts * 2 * moe_inter, h, 0.04),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_down_exps.weight"),
            dims: vec![moe_inter as u64, h as u64, num_experts as u64],
            ggml_type_u32: 20,
            data: gen_iq4_nl(&mut rng, num_experts * h, moe_inter, 0.04),
        });
    }

    let total_tensors = (tensors.len() + 1) as u32;
    let shard1_path = dir.path().join("qwen4exp-it-00001-of-00002.gguf");
    write_gguf(
        &shard1_path,
        &[
            ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
            ("split.no", KvVal::U16(0)),
            ("split.count", KvVal::U16(2)),
            ("split.tensors.count", KvVal::U32(total_tensors)),
            ("qwen4exp.embedding_length", KvVal::U32(h as u32)),
            ("qwen4exp.block_count", KvVal::U32(4)),
            ("qwen4exp.context_length", KvVal::U32(1024)),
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
            ("qwen4exp.ssm.conv_kernel", KvVal::U32(4)),
            ("qwen4exp.ssm.inner_size", KvVal::U32(gdn_val as u32)),
            ("qwen4exp.ssm.state_size", KvVal::U32(gdn_hd as u32)),
            ("qwen4exp.ssm.time_step_rank", KvVal::U32(gdn_vh as u32)),
            ("qwen4exp.ssm.group_count", KvVal::U32(gdn_kh as u32)),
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
            ("qwen4exp.rope.dimension_count", KvVal::U32(32)),
            (
                "qwen4exp.rope.dimension_sections",
                KvVal::ArrU32(vec![6, 5, 5, 0]),
            ),
            ("qwen4exp.ple.layers", KvVal::ArrU32(vec![1])),
            ("qwen4exp.ple.ngram_size", KvVal::U32(3)),
            ("qwen4exp.ple.heads_per_ngram", KvVal::U32(4)),
            ("qwen4exp.ple.conv_kernel", KvVal::U32(4)),
            (
                "qwen4exp.embedding_length_per_layer_input",
                KvVal::U32(ple_head_dim as u32),
            ),
            ("qwen4exp.ple.eos_token_id", KvVal::U32(eos_id)),
            ("qwen4exp.ple.image_token_id", KvVal::U32(image_id)),
            (
                "qwen4exp.ple.layer_multipliers",
                KvVal::ArrI64(vec![111_111, 222_223, 333_335]),
            ),
            ("qwen4exp.ple.head_offsets", KvVal::ArrU64(ple_offsets)),
            (
                "qwen4exp.ple.head_vocab_sizes",
                KvVal::ArrU64(ple_head_vocab),
            ),
            ("tokenizer.ggml.model", KvVal::Str("gpt2".to_owned())),
            ("tokenizer.ggml.pre", KvVal::Str("qwen4".to_owned())),
            ("tokenizer.ggml.tokens", KvVal::ArrStr(tokens)),
            ("tokenizer.ggml.token_type", KvVal::ArrI32(token_types)),
            ("tokenizer.ggml.merges", KvVal::ArrStr(Vec::new())),
            ("tokenizer.ggml.add_bos_token", KvVal::Bool(false)),
            ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
            (
                "tokenizer.chat_template",
                KvVal::Str(qwen4::DEFAULT_QWEN4_CHAT_TEMPLATE.to_owned()),
            ),
        ],
        &tensors,
    );

    let shard2_ple_path = dir.path().join("qwen4exp-it-00002-of-00002.gguf");
    if with_shard2 {
        let ple_data = gen_iq4_nl(&mut rng, ple_rows as usize, ple_head_dim, 0.35);
        write_gguf(
            &shard2_ple_path,
            &[
                ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
                ("split.no", KvVal::U16(1)),
                ("split.count", KvVal::U16(2)),
                ("split.tensors.count", KvVal::U32(total_tensors)),
            ],
            &[TensorDef {
                name: "per_layer_token_embd.weight".to_owned(),
                dims: vec![ple_head_dim as u64, ple_rows],
                ggml_type_u32: 20,
                data: ple_data,
            }],
        );
    }

    let mmproj_path = dir.path().join("mmproj-qwen4exp-it-BF16.gguf");
    if with_mmproj {
        let vh = 64usize;
        let vinter = 128usize;
        let patch_size = 16usize;
        let merge_w = 4 * vh;
        let mut vt = vec![
            TensorDef {
                name: "v.patch_embd.weight".to_owned(),
                dims: vec![patch_size as u64, patch_size as u64, 3, vh as u64],
                ggml_type_u32: 30,
                data: gen_bf16(&mut rng, vh * 3 * patch_size * patch_size, 0.1),
            },
            TensorDef {
                name: "v.patch_embd.weight.1".to_owned(),
                dims: vec![patch_size as u64, patch_size as u64, 3, vh as u64],
                ggml_type_u32: 30,
                data: gen_bf16(&mut rng, vh * 3 * patch_size * patch_size, 0.1),
            },
            TensorDef {
                name: "v.patch_embd.bias".to_owned(),
                dims: vec![vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vh, 0.05, 0.0),
            },
            TensorDef {
                name: "v.position_embd.weight".to_owned(),
                dims: vec![vh as u64, 16],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, 16 * vh, 0.05, 0.0),
            },
        ];
        for i in 0..2usize {
            let p = format!("v.blk.{i}");
            vt.push(TensorDef {
                name: format!("{p}.ln1.weight"),
                dims: vec![vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vh, 0.05, 1.0),
            });
            vt.push(TensorDef {
                name: format!("{p}.ln1.bias"),
                dims: vec![vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vh, 0.02, 0.0),
            });
            vt.push(TensorDef {
                name: format!("{p}.attn_qkv.weight"),
                dims: vec![vh as u64, (3 * vh) as u64],
                ggml_type_u32: 30,
                data: gen_bf16(&mut rng, 3 * vh * vh, 0.06),
            });
            vt.push(TensorDef {
                name: format!("{p}.attn_qkv.bias"),
                dims: vec![(3 * vh) as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, 3 * vh, 0.02, 0.0),
            });
            vt.push(TensorDef {
                name: format!("{p}.attn_out.weight"),
                dims: vec![vh as u64, vh as u64],
                ggml_type_u32: 30,
                data: gen_bf16(&mut rng, vh * vh, 0.06),
            });
            vt.push(TensorDef {
                name: format!("{p}.attn_out.bias"),
                dims: vec![vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vh, 0.02, 0.0),
            });
            vt.push(TensorDef {
                name: format!("{p}.ln2.weight"),
                dims: vec![vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vh, 0.05, 1.0),
            });
            vt.push(TensorDef {
                name: format!("{p}.ln2.bias"),
                dims: vec![vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vh, 0.02, 0.0),
            });
            vt.push(TensorDef {
                name: format!("{p}.ffn_up.weight"),
                dims: vec![vh as u64, vinter as u64],
                ggml_type_u32: 30,
                data: gen_bf16(&mut rng, vinter * vh, 0.06),
            });
            vt.push(TensorDef {
                name: format!("{p}.ffn_up.bias"),
                dims: vec![vinter as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vinter, 0.02, 0.0),
            });
            vt.push(TensorDef {
                name: format!("{p}.ffn_down.weight"),
                dims: vec![vinter as u64, vh as u64],
                ggml_type_u32: 30,
                data: gen_bf16(&mut rng, vh * vinter, 0.06),
            });
            vt.push(TensorDef {
                name: format!("{p}.ffn_down.bias"),
                dims: vec![vh as u64],
                ggml_type_u32: 0,
                data: gen_f32(&mut rng, vh, 0.02, 0.0),
            });
        }
        vt.push(TensorDef {
            name: "v.post_ln.weight".to_owned(),
            dims: vec![vh as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, vh, 0.05, 1.0),
        });
        vt.push(TensorDef {
            name: "v.post_ln.bias".to_owned(),
            dims: vec![vh as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, vh, 0.02, 0.0),
        });
        vt.push(TensorDef {
            name: "mm.0.weight".to_owned(),
            dims: vec![merge_w as u64, merge_w as u64],
            ggml_type_u32: 30,
            data: gen_bf16(&mut rng, merge_w * merge_w, 0.05),
        });
        vt.push(TensorDef {
            name: "mm.0.bias".to_owned(),
            dims: vec![merge_w as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, merge_w, 0.02, 0.0),
        });
        vt.push(TensorDef {
            name: "mm.2.weight".to_owned(),
            dims: vec![merge_w as u64, h as u64],
            ggml_type_u32: 30,
            data: gen_bf16(&mut rng, h * merge_w, 0.05),
        });
        vt.push(TensorDef {
            name: "mm.2.bias".to_owned(),
            dims: vec![h as u64],
            ggml_type_u32: 0,
            data: gen_f32(&mut rng, h, 0.02, 0.0),
        });
        write_gguf(
            &mmproj_path,
            &[
                ("general.architecture", KvVal::Str("clip".to_owned())),
                ("general.type", KvVal::Str("mmproj".to_owned())),
                (
                    "clip.projector_type",
                    KvVal::Str(qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE.to_owned()),
                ),
                ("clip.has_vision_encoder", KvVal::Bool(true)),
                ("clip.vision.embedding_length", KvVal::U32(vh as u32)),
                ("clip.vision.block_count", KvVal::U32(2)),
                ("clip.vision.attention.head_count", KvVal::U32(4)),
                ("clip.vision.feed_forward_length", KvVal::U32(vinter as u32)),
                ("clip.vision.patch_size", KvVal::U32(patch_size as u32)),
                (
                    "clip.vision.image_size",
                    KvVal::U32((4 * patch_size) as u32),
                ),
                ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                (
                    "clip.vision.attention.layer_norm_epsilon",
                    KvVal::F32(qwen4::VISION_NORM_EPS),
                ),
                ("clip.vision.spatial_merge_size", KvVal::U32(2)),
                ("clip.vision.projection_dim", KvVal::U32(h as u32)),
                (
                    "clip.vision.is_deepstack_layers",
                    KvVal::ArrBool(vec![false, false]),
                ),
            ],
            &vt,
        );
    }

    SyntheticQwen4ExpFixture {
        _dir: dir,
        shard1_path,
        shard2_ple_path,
        mmproj_path,
    }
}

#[cfg(feature = "device-tests")]
fn base_engine_config(
    context: usize,
    max_concurrency: usize,
    prefix_cache: Option<PrefixCacheConfig>,
) -> EngineConfig {
    EngineConfig {
        context,
        queue_capacity: 8,
        max_concurrency,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            ..Default::default()
        },
        prefix_cache,
        speculative: None,
        disable_ane_accelerate: true,
        kv_format: KvFormat::Bf16,
        kv_pool_bytes: None,
        activation_format: ActivationFormat::Bf16,
        gpu_keepalive: false,
        max_images: DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    }
}

#[cfg(feature = "device-tests")]
fn drain_stream(stream: engine::Stream) -> Result<(String, engine::Outcome), String> {
    let mut text = String::new();
    while let Some(ev) = stream.next_event() {
        match ev {
            StreamEvent::Chunk { text: delta } => text.push_str(&delta),
            StreamEvent::Done(outcome) => return Ok((text, outcome)),
            StreamEvent::Failed(err) => return Err(err.to_string()),
        }
    }
    Err("stream ended without terminal event".to_string())
}

/// Valid 1x1 RGB PNG bytes (decoded by `vision::decode::decode_to_rgb`).
#[cfg(feature = "device-tests")]
const TINY_PNG_BYTES: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
    0x00, 0x03, 0x01, 0x01, 0x00, 0xC9, 0xFE, 0x92, 0xEF, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E,
    0x44, 0xAE, 0x42, 0x60, 0x82,
];

#[test]
fn detect_model_family_routes_qwen4exp_gguf_file_dir_and_split_ple_without_affecting_safetensors() {
    // 1. Complete 2-shard qwen4exp GGUF directory and Shard 1 file route to Qwen4.
    let complete = build_synthetic_qwen4exp("detect_complete", true, true);
    assert!(is_qwen4_directory(complete.dir()));
    assert!(is_qwen4_directory(&complete.shard1_path));
    assert_eq!(detect_model_family(complete.dir()), ModelFamily::Qwen4);
    assert_eq!(
        detect_model_family(&complete.shard1_path),
        ModelFamily::Qwen4
    );
    // Standalone PLE-only Shard 2 and mmproj sidecar are NOT primary backbones.
    assert!(!is_qwen4_directory(&complete.shard2_ple_path));
    assert!(!is_qwen4_directory(&complete.mmproj_path));

    // 2. Shard-1-only directory (where Shard 2 PLE will be passed via `--ple`) still routes to Qwen4.
    let split_only = build_synthetic_qwen4exp("detect_split_only", false, false);
    assert!(is_qwen4_directory(split_only.dir()));
    assert!(is_qwen4_directory(&split_only.shard1_path));
    assert_eq!(detect_model_family(split_only.dir()), ModelFamily::Qwen4);
    assert_eq!(
        detect_model_family(&split_only.shard1_path),
        ModelFamily::Qwen4
    );

    // 3. SafeTensors `qwen4_moe` and `qwen3_5` directories retain existing detection cleanly.
    let st_q4 = TempDir::new("detect_st_q4");
    fs::write(
        st_q4.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    assert!(is_qwen4_directory(st_q4.path()));
    assert_eq!(detect_model_family(st_q4.path()), ModelFamily::Qwen4);

    let st_q35 = TempDir::new("detect_st_q35");
    fs::write(
        st_q35.path().join("config.json"),
        r#"{"model_type":"qwen3_5"}"#,
    )
    .unwrap();
    assert!(!is_qwen4_directory(st_q35.path()));
    assert_eq!(detect_model_family(st_q35.path()), ModelFamily::Qwen3_5);
}

#[cfg(feature = "device-tests")]
#[test]
fn qwen4exp_gguf_cold_tier_namespace_isolates_mmproj_active_vs_no_vision_and_stays_deterministic() {
    let fx = build_synthetic_qwen4exp("cold_ns", true, true);
    let cold_root = TempDir::new("cold_ns_store");

    let list_ns_dirs = |root: &Path| -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(root)
            .unwrap()
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        names
    };

    let make_pcfg = || PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes: 0,
        ttl_ms: 300_000,
        admission_total_bytes: 512 * 1024 * 1024,
        admission_session_bytes: 256 * 1024 * 1024,
        salt: "qwen4exp-cold-test".to_string(),
        cold_dir: Some(cold_root.path().to_path_buf()),
        cold_disk_quota: Some(256 * 1024 * 1024),
    };

    // Session 1: mmproj active -> creates namespace digest A.
    let cfg_vision = base_engine_config(384, 2, Some(make_pcfg()));
    let eng_vis = Engine::open_with_options(
        fx.dir(),
        cfg_vision.clone(),
        engine::DecodeMlp::default(),
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open qwen4exp GGUF with mmproj");
    let vis_uma = eng_vis.planned_uma_bytes().expect("planned UMA reported");
    eng_vis.shutdown();
    let dirs_after_vis = list_ns_dirs(cold_root.path());
    assert_eq!(
        dirs_after_vis.len(),
        1,
        "mmproj-active open must create exactly 1 ColdTier namespace dir: {dirs_after_vis:?}"
    );

    // Session 2: reload identical mmproj-active config -> reuses EXACT SAME namespace dir!
    let eng_vis2 = Engine::open_with_options(
        fx.dir(),
        cfg_vision.clone(),
        engine::DecodeMlp::default(),
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("reload qwen4exp GGUF with mmproj");
    eng_vis2.shutdown();
    assert_eq!(
        list_ns_dirs(cold_root.path()),
        dirs_after_vis,
        "reloading with identical mmproj must stay deterministic and reuse namespace"
    );

    // Session 3: `--no-vision` -> creates strictly distinct namespace digest B!
    let cfg_no_vis = base_engine_config(384, 2, Some(make_pcfg())).with_disable_vision(true);
    let eng_no_vis = Engine::open_with_options(
        fx.dir(),
        cfg_no_vis,
        engine::DecodeMlp::default(),
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open qwen4exp GGUF with --no-vision");
    let no_vis_uma = eng_no_vis.planned_uma_bytes().expect("planned UMA");
    assert!(
        vis_uma > no_vis_uma,
        "mmproj active UMA ({vis_uma}) must exceed --no-vision UMA ({no_vis_uma})"
    );
    eng_no_vis.shutdown();
    let dirs_after_no_vis = list_ns_dirs(cold_root.path());
    assert_eq!(
        dirs_after_no_vis.len(),
        2,
        "--no-vision must isolate into a second ColdTier namespace dir: {dirs_after_no_vis:?}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn qwen4exp_gguf_continuous_batching_medium_effort_think_tools_explicit_ple_and_multimodal_e2e() {
    // Place Shard 2 PLE in a separate directory and pass it explicitly via `extra_gguf_shards`!
    let complete = build_synthetic_qwen4exp("e2e_src", true, true);
    let ple_dir = TempDir::new("e2e_explicit_ple");
    let explicit_ple = ple_dir.path().join("external-ple.gguf");
    fs::rename(&complete.shard2_ple_path, &explicit_ple).unwrap();

    let cfg = base_engine_config(768, 2, None).with_extra_gguf_shards(vec![explicit_ple.clone()]);
    let engine = Engine::open_with_options(
        &complete.shard1_path,
        cfg,
        engine::DecodeMlp::default(),
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open qwen4exp GGUF Shard 1 + explicit --ple + auto-discovered mmproj");

    // 1. Continuous batching (`c = 2`) with `ReasoningEffort::Medium`, `<think>`, and XML tool schema.
    let tool = Tool {
        name: "get_weather".to_string(),
        description: Some("Fetch weather".to_string()),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string"}}
        })),
    };
    let mut req1 = GenerationRequest::from_user("Check Tokyo weather");
    req1.reasoning_effort = Some("medium".to_string());
    req1.tools = vec![tool.clone()];
    req1.thinking_budget = Some(2);
    req1.max_tokens = Some(6);
    req1.ignore_eos = true;

    let mut req2 = GenerationRequest::from_user("Check Paris weather");
    req2.reasoning_effort = Some("medium".to_string());
    req2.tools = vec![tool];
    req2.max_tokens = Some(6);
    req2.ignore_eos = true;

    let s1 = engine.submit(req1).expect("submit req1");
    let s2 = engine.submit(req2).expect("submit req2");
    let (txt1, out1) = drain_stream(s1).expect("req1 succeeds");
    let (txt2, out2) = drain_stream(s2).expect("req2 succeeds");
    assert_eq!(out1.finish_reason, FinishReason::MaxTokens);
    assert_eq!(out2.finish_reason, FinishReason::MaxTokens);
    assert_eq!(out1.generated_tokens, 6);
    assert_eq!(out2.generated_tokens, 6);
    assert!(!txt1.is_empty());
    assert!(!txt2.is_empty());

    // 2. Multimodal PNG image request executes end-to-end through `mmproj` ViT + PLE image substitution!
    let mut img_req = GenerationRequest::from_user("");
    img_req.messages = vec![Message::with_content(
        Role::User,
        Content::from_parts(vec![
            ContentPart::Text("Describe pixel.".into()),
            ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(TINY_PNG_BYTES.to_vec()),
                }],
            }),
        ]),
    )];
    img_req.reasoning_effort = Some("medium".to_string());
    img_req.max_tokens = Some(4);
    img_req.ignore_eos = true;
    let img_stream = engine.submit(img_req.clone()).expect("submit image req");
    let (_img_txt, img_out) = drain_stream(img_stream).expect("multimodal request succeeds");
    assert_eq!(img_out.generated_tokens, 4);
    assert_eq!(img_out.finish_reason, FinishReason::MaxTokens);
    engine.shutdown();

    // 3. Same image request cleanly fails under `--no-vision`.
    let cfg_no_vis = base_engine_config(768, 1, None)
        .with_extra_gguf_shards(vec![explicit_ple])
        .with_disable_vision(true);
    let engine_no_vis = Engine::open_with_options(
        &complete.shard1_path,
        cfg_no_vis,
        engine::DecodeMlp::default(),
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open qwen4exp GGUF with --no-vision");
    let no_vis_stream = engine_no_vis.submit(img_req).expect("submit accepted");
    let err = drain_stream(no_vis_stream).expect_err("image request must fail with --no-vision");
    assert!(
        err.to_ascii_lowercase().contains("vision"),
        "expected vision refusal error, got: {err}"
    );
    engine_no_vis.shutdown();
}

#[cfg(feature = "device-tests")]
#[test]
fn qwen4exp_gguf_memory_pressure_critical_rejects_and_recovers() {
    struct MockPressure(AtomicU8);
    impl MemoryPressureSource for MockPressure {
        fn level(&self) -> MemoryPressureLevel {
            match self.0.load(Ordering::SeqCst) {
                1 => MemoryPressureLevel::Warn,
                2 => MemoryPressureLevel::Critical,
                _ => MemoryPressureLevel::Normal,
            }
        }
    }

    let fx = build_synthetic_qwen4exp("pressure_e2e", true, false);
    let pressure = Arc::new(MockPressure(AtomicU8::new(0)));
    let engine = Engine::open_with_pressure_source(
        fx.dir(),
        base_engine_config(384, 1, None),
        pressure.clone(),
    )
    .expect("open qwen4exp GGUF with custom pressure source");

    // 1. Normal: runs cleanly.
    let mut req = GenerationRequest::from_prompt("hello qwen4exp");
    req.max_tokens = Some(3);
    req.ignore_eos = true;
    let (_, out) = drain_stream(engine.submit(req.clone()).unwrap()).unwrap();
    assert_eq!(out.generated_tokens, 3);

    // 2. Warn: sheds cleanly and still serves requests.
    pressure.0.store(1, Ordering::SeqCst);
    let (_, out_warn) = drain_stream(engine.submit(req.clone()).unwrap()).unwrap();
    assert_eq!(out_warn.generated_tokens, 3);

    // 3. Critical: rejects new admission with `EngineError::Overloaded`.
    pressure.0.store(2, Ordering::SeqCst);
    assert!(matches!(
        engine.submit(req.clone()),
        Err(EngineError::Overloaded(_))
    ));

    // 4. Recovery back to Normal: serves cleanly again.
    pressure.0.store(0, Ordering::SeqCst);
    let (_, out_rec) = drain_stream(engine.submit(req).unwrap()).unwrap();
    assert_eq!(out_rec.generated_tokens, 3);
    engine.shutdown();
}

#[cfg(feature = "device-tests")]
#[test]
fn qwen4exp_gguf_concurrent_c4_gpu_sampling_matches_single_lane_greedy() {
    let fx = build_synthetic_qwen4exp("c4_gpu_sample", true, false);
    let prompts = [
        "Summarize the solar system planets briefly.",
        "Explain how hash tables resolve collisions.",
        "List three properties of prime numbers.",
        "Describe why ocean tides follow the moon.",
    ];
    let decode_tokens = 8usize;

    let make_greedy_req = |prompt: &str| {
        let mut req = GenerationRequest::from_prompt(prompt);
        req.max_tokens = Some(decode_tokens as u32);
        req.ignore_eos = true;
        req.sampling = SamplingOverrides {
            temperature: Some(0.0),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            ..SamplingOverrides::default()
        };
        req
    };

    // 1. Reference: 4 independent `c = 1` single-lane greedy decodes.
    let single_engine = Engine::open_with_options(
        fx.dir(),
        base_engine_config(512, 1, None),
        engine::DecodeMlp::default(),
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open c=1 qwen4exp engine");
    let mut expected_texts = Vec::with_capacity(prompts.len());
    for &prompt in &prompts {
        let (txt, out) = drain_stream(single_engine.submit(make_greedy_req(prompt)).unwrap())
            .expect("c=1 greedy request succeeds");
        assert_eq!(out.generated_tokens, decode_tokens);
        assert_eq!(out.finish_reason, FinishReason::MaxTokens);
        expected_texts.push(txt);
    }
    single_engine.shutdown();

    // 2. Concurrent `c = 4` decode through `step_decode_lanes` in-CB GPU sampling.
    let batch_engine = Engine::open_with_options(
        fx.dir(),
        base_engine_config(512, 4, None),
        engine::DecodeMlp::default(),
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open c=4 qwen4exp engine");
    let streams: Vec<_> = prompts
        .iter()
        .map(|&p| {
            batch_engine
                .submit(make_greedy_req(p))
                .expect("submit c=4 req")
        })
        .collect();
    for (idx, stream) in streams.into_iter().enumerate() {
        let (txt, out) = drain_stream(stream).expect("c=4 greedy request succeeds");
        assert_eq!(out.generated_tokens, decode_tokens);
        assert_eq!(out.finish_reason, FinishReason::MaxTokens);
        assert_eq!(
            txt, expected_texts[idx],
            "c=4 concurrent in-CB GPU sampling diverged from c=1 single-lane greedy at lane {idx}"
        );
    }

    // 3. Also verify stochastic + repetition penalty runs deterministically across c=4 vs c=1.
    let make_stoch_req = |prompt: &str, seed: u64| {
        let mut req = GenerationRequest::from_prompt(prompt);
        req.max_tokens = Some(6);
        req.ignore_eos = true;
        req.seed = Some(seed);
        req.sampling = SamplingOverrides {
            temperature: Some(0.8),
            top_k: Some(16),
            top_p: Some(0.9),
            min_p: Some(0.05),
            repetition_penalty: Some(1.15),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.1),
            ..SamplingOverrides::default()
        };
        req
    };
    let stoch_streams: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            batch_engine
                .submit(make_stoch_req(p, 1000 + i as u64))
                .expect("submit c=4 stochastic req")
        })
        .collect();
    let mut stoch_batch_texts = Vec::with_capacity(prompts.len());
    for stream in stoch_streams {
        let (txt, out) = drain_stream(stream).expect("c=4 stochastic request succeeds");
        assert_eq!(out.generated_tokens, 6);
        stoch_batch_texts.push(txt);
    }
    // Re-submit one lane at a time on the same engine to verify seeded + penalty determinism.
    for (i, &p) in prompts.iter().enumerate() {
        let (txt, out) = drain_stream(
            batch_engine
                .submit(make_stoch_req(p, 1000 + i as u64))
                .unwrap(),
        )
        .expect("single stochastic rerun succeeds");
        assert_eq!(out.generated_tokens, 6);
        assert_eq!(
            txt, stoch_batch_texts[i],
            "c=4 seeded stochastic + penalty decode diverged from single-lane rerun at lane {i}"
        );
    }
    batch_engine.shutdown();
}
