#![forbid(unsafe_code)]

//! End-to-end `Engine` integration tests for T10:
//! - GGUF routing for `hy_v4_flash`, `nemochonk`, `muse-glimmer`, and `qwen4exp`,
//!   plus fail-closed rejection of standalone drafter GGUFs (`dfly-*.gguf`,
//!   `dflash-*.gguf`, `mtp-NemoChonk-*.gguf`),
//! - `qwen4exp` `BF16` & `Q8_0` PLE streaming, Cold Tier namespace isolation
//!   across PLE formats, and hybrid SafeTensors `DFlash2` speculation,
//! - `hy_v4_flash` GGUF backbone (`Q1_0` + `IQ2_S` MoE) + NVMe `BF16` Engram +
//!   `mmproj` + `DFly2.1` GGUF auto-discovery / fail-closed explicit loading +
//!   Cold Tier isolation,
//! - `nemochonk` GGUF (`FullResident` & 2-matrix `SingleRaw` streamed) + lazy
//!   `pixtral` `mmproj` + hybrid SafeTensors `DFlash2` (`block_readout`) +
//!   Cold Tier isolation,
//! - `muse-glimmer` GGUF (split SWA/NoPE) + `muse-glimmer-1.5` `mmproj`
//!   (image & video frame sequence) + hybrid SafeTensors `DFlash2` + Cold Tier
//!   isolation,
//! - Unified speculator failure policy across all 4 GGUF architectures:
//!   explicit `--speculative` fails closed while auto-discovery (`fail_open`)
//!   fails open cleanly to baseline decode.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use engine::{
    detect_model_family, ActivationFormat, Engine, EngineConfig, EngineError, KvFormat,
    ModelFamily, SamplingOverrides, DEFAULT_MAX_IMAGES,
};
#[cfg(feature = "device-tests")]
use engine::{
    Content, ContentPart, Enablement, EngineOpenOptions, ExpertResidencyPolicy, FinishReason,
    GenerationRequest, Message, PrefixCacheConfig, RawFrame, Role, SpeculativeConfig, StreamEvent,
    VisualKind, VisualPart, VisualSource,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie_engine_t10_{tag}_{}_{id}",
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

// ---------------------------------------------------------------------------
// Minimal GGUF v3 Binary Writer + Deterministic Quantizers + DFlash2 Writer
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

    fn vec_f32(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }

    fn f32_bytes(&mut self, n: usize, bias: f32, spread: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&(bias + self.next_f32(spread)).to_le_bytes());
        }
        out
    }

    fn f16_bytes(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&f32_to_f16_bits(self.next_f32(scale)).to_le_bytes());
        }
        out
    }

    fn bf16_bytes(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&f32_to_bf16_bits(self.next_f32(scale)).to_le_bytes());
        }
        out
    }

    fn q8_0_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 32);
        let mut out = Vec::with_capacity(nblk * 34);
        let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..32 {
                out.push((((self.next_u32() & 0x7F) as i8).wrapping_sub(64)) as u8);
            }
        }
        out
    }

    fn iq4_nl_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 32);
        let mut out = Vec::with_capacity(nblk * 18);
        let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..16 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
        }
        out
    }

    fn iq4_xs_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 136);
        let d = f32_to_f16_bits(scale).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&[0x44u8; 4]);
            for _ in 0..128 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
        }
        out
    }

    fn q4_k_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 144);
        let d = f32_to_f16_bits(scale).to_le_bytes();
        let dmin = f32_to_f16_bits(scale * 0.25).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            out.extend_from_slice(&dmin);
            out.extend_from_slice(&[0x11u8; 12]);
            for _ in 0..128 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
        }
        out
    }

    fn q1_0_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 128);
        let mut out = Vec::with_capacity(nblk * 18);
        let d = f32_to_f16_bits(scale).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..16 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
        }
        out
    }

    fn iq3_s_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 110);
        let d = f32_to_f16_bits(scale).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..64 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
            for _ in 0..8 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
            for _ in 0..32 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
            out.extend_from_slice(&[0x22; 4]);
        }
        out
    }

    fn iq3_xxs_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 98);
        let d = f32_to_f16_bits(scale).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..64 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
            for _ in 0..8 {
                let aux = ((self.next_u32() & 0x0FFF_FFFF) | (2u32 << 28)).to_le_bytes();
                out.extend_from_slice(&aux);
            }
        }
        out
    }

    fn iq2_s_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 82);
        let d = f32_to_f16_bits(scale).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d);
            for _ in 0..64 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
            for _ in 0..8 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
            out.extend_from_slice(&[0x11; 8]);
        }
        out
    }

    fn iq1_m_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 56);
        let d = f32_to_f16_bits(scale);
        let sc0 = ((d & 0x000F) << 12) | 0x0249;
        let sc1 = ((d & 0x00F0) << 8) | 0x0249;
        let sc2 = ((d & 0x0F00) << 4) | 0x0249;
        let sc3 = (d & 0xF000) | 0x0249;
        for _ in 0..nblk {
            for _ in 0..48 {
                out.push((self.next_u32() & 0xFF) as u8);
            }
            out.extend_from_slice(&sc0.to_le_bytes());
            out.extend_from_slice(&sc1.to_le_bytes());
            out.extend_from_slice(&sc2.to_le_bytes());
            out.extend_from_slice(&sc3.to_le_bytes());
        }
        out
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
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

fn f32_slice_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bf16_slice_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&f32_to_bf16_bits(x).to_le_bytes());
    }
    out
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

#[allow(dead_code)]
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

const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_Q8_0: u32 = 8;
const GGML_Q4_K: u32 = 12;
const GGML_IQ2_S: u32 = 22;
const GGML_IQ3_XXS: u32 = 18;
const GGML_IQ3_S: u32 = 21;
const GGML_IQ4_NL: u32 = 20;
const GGML_IQ4_XS: u32 = 23;
const GGML_IQ1_M: u32 = 29;
const GGML_BF16: u32 = 30;
const GGML_Q1_0: u32 = 41;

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
    let data_start = hdr.len().div_ceil(alignment) * alignment;
    hdr.resize(data_start, 0);
    let mut file = File::create(path).expect("create gguf");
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

fn base_engine_config(context: usize) -> EngineConfig {
    EngineConfig {
        context,
        queue_capacity: 8,
        max_concurrency: 2,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        prefix_cache: None,
        speculative: None,
        disable_ane_accelerate: true,
        kv_format: KvFormat::Bf16,
        activation_format: ActivationFormat::Bf16,
        kv_pool_bytes: None,
        gpu_keepalive: false,
        max_images: DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    }
}

/// Build a valid RGB PNG (`width x height`) using uncompressed zlib stored blocks
/// so multimodal vision/video tests satisfy minimum frame dimensions (`>= 56x56`).
#[cfg(feature = "device-tests")]
fn make_solid_png(width: u32, height: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let crc = crc32_ieee(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let mut raw = Vec::with_capacity((height as usize) * (1 + (width as usize) * 3));
    let mut row = Vec::with_capacity(1 + (width as usize) * 3);
    row.push(0u8); // filter type 0 (None)
    for _ in 0..width {
        row.extend_from_slice(&[r, g, b]);
    }
    for _ in 0..height {
        raw.extend_from_slice(&row);
    }
    // Wrap `raw` in a zlib stream with uncompressed stored blocks (`<= 65535` B each).
    let mut zlib = Vec::with_capacity(raw.len() + 32);
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: FCHECK so (0x78*256 + 0x01) % 31 == 0
    let mut offset = 0usize;
    while offset < raw.len() {
        let chunk_len = (raw.len() - offset).min(65535);
        let is_final = offset + chunk_len == raw.len();
        zlib.push(u8::from(is_final));
        let len16 = chunk_len as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in &raw {
        s1 = (s1 + u32::from(byte)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

#[cfg(feature = "device-tests")]
fn make_image_request(prompt: &str) -> GenerationRequest {
    let mut req = GenerationRequest::from_user("");
    req.messages = vec![Message::with_content(
        Role::User,
        Content::from_parts(vec![
            ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(make_solid_png(56, 56, 128, 96, 64)),
                }],
            }),
            ContentPart::Text(prompt.into()),
        ]),
    )];
    req
}

#[cfg(feature = "device-tests")]
fn make_video_request(prompt: &str) -> GenerationRequest {
    let mut req = GenerationRequest::from_user("");
    req.messages = vec![Message::with_content(
        Role::User,
        Content::from_parts(vec![
            ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: vec![
                    RawFrame {
                        seconds: 0.0,
                        source: VisualSource::Inline(make_solid_png(56, 56, 64, 128, 192)),
                    },
                    RawFrame {
                        seconds: 1.0,
                        source: VisualSource::Inline(make_solid_png(56, 56, 192, 128, 64)),
                    },
                ],
            }),
            ContentPart::Text(prompt.into()),
        ]),
    )];
    req
}

/// Build a deterministic long prompt (`>= 2176` byte-level tokens) that exceeds
/// `cache::cold::MIN_RESTORE_TOKENS` (`2048`) so Cold Tier checkpoints admit and restore.
#[cfg(feature = "device-tests")]
fn long_cold_prompt(prefix: &str) -> String {
    let mut s = String::from(prefix);
    let chunk = " alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi";
    while s.len() < 2240 {
        s.push_str(chunk);
    }
    s
}

#[cfg(feature = "device-tests")]
fn run_greedy(engine: &Engine, mut req: GenerationRequest, max_tokens: usize) -> (String, usize) {
    req.max_tokens = Some(max_tokens as u32);
    req.ignore_eos = true;
    let stream = engine.submit(req).expect("submit request");
    let mut text = String::new();
    let mut cached = 0usize;
    while let Some(ev) = stream.next_event() {
        match ev {
            StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
            StreamEvent::Done(outcome) => {
                assert_eq!(outcome.finish_reason, FinishReason::MaxTokens);
                assert_eq!(outcome.generated_tokens, max_tokens);
                cached = outcome.cached_tokens;
                break;
            }
            StreamEvent::Failed(err) => panic!("generation failed: {err}"),
        }
    }
    (text, cached)
}

#[cfg(feature = "device-tests")]
fn cold_prefix_cfg(cold_root: &Path, salt: &str) -> PrefixCacheConfig {
    PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes: 64 * 1024 * 1024,
        ttl_ms: 300_000,
        admission_total_bytes: 256 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: salt.to_string(),
        cold_dir: Some(cold_root.to_path_buf()),
        cold_disk_quota: Some(512 * 1024 * 1024),
    }
}

#[cfg(feature = "device-tests")]
struct SyntheticDflash2Spec<'a> {
    hidden_size: usize,
    vocab_size: usize,
    num_target_layers: usize,
    target_layer_ids: &'a [usize],
    tap_mode: &'a str,
    mask_token_id: u32,
    seed: u64,
}

/// Write a synthetic BF16 SafeTensors `DFlash2` drafter checkpoint matching any
/// target `(hidden_size, vocab_size, num_target_layers, target_layer_ids, tap_mode)`.
#[cfg(feature = "device-tests")]
fn write_synthetic_dflash2_drafter(dir: &Path, spec: &SyntheticDflash2Spec<'_>) {
    let SyntheticDflash2Spec {
        hidden_size,
        vocab_size,
        num_target_layers,
        target_layer_ids,
        tap_mode,
        mask_token_id,
        seed,
    } = *spec;
    fs::create_dir_all(dir).expect("create drafter dir");
    let num_hidden_layers = 2usize;
    let intermediate_size = hidden_size * 2;
    let num_attention_heads = 4usize;
    let num_key_value_heads = 2usize;
    let head_dim = 128usize;
    let q_dim = num_attention_heads * head_dim;
    let kv_dim = num_key_value_heads * head_dim;
    let block_size = 8usize;
    let conv_group_size = 16usize;
    let conv_kernel_size = 4usize;
    let conv_stages = 2usize;
    let dynamic_width = (hidden_size / conv_group_size) * conv_kernel_size * conv_stages;
    let selector_rank = 32usize;
    let selector_top_k = 8usize;

    let cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "dtype": "bfloat16",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "is_causal": false,
        "num_attention_heads": num_attention_heads,
        "num_hidden_layers": num_hidden_layers,
        "num_key_value_heads": num_key_value_heads,
        "num_target_layers": num_target_layers,
        "sliding_window": 128,
        "vocab_size": vocab_size,
        "rope_parameters": {
            "rope_theta": 10_000.0,
            "rope_type": "default"
        },
        "tap_mode": tap_mode,
        "dflash_config": {
            "block_size": block_size,
            "conv_group_size": conv_group_size,
            "conv_kernel_size": conv_kernel_size,
            "mask_token_id": mask_token_id,
            "selector_rank": selector_rank,
            "selector_top_k": selector_top_k,
            "target_layer_ids": target_layer_ids,
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut rng = Rng::new(seed);
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_bf16 = |name: String, shape: Vec<usize>, scale: f32, unit: bool| {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = if unit {
            (0..len).map(|_| 1.0 + rng.next_f32(0.05)).collect()
        } else {
            rng.vec_f32(len, scale)
        };
        tensors.push((name, shape, bf16_slice_bytes(&vals)));
    };

    let cap_in = target_layer_ids.len() * hidden_size;
    push_bf16(
        dflash2::model::CAPTURE_PROJECTION.into(),
        vec![hidden_size, cap_in],
        0.04,
        false,
    );
    push_bf16(
        dflash2::model::HIDDEN_NORM.into(),
        vec![hidden_size],
        1.0,
        true,
    );
    push_bf16(
        dflash2::model::FINAL_NORM.into(),
        vec![hidden_size],
        1.0,
        true,
    );
    push_bf16(
        dflash2::model::SELECTOR_PROJECTION.into(),
        vec![selector_rank, hidden_size],
        0.05,
        false,
    );
    push_bf16(
        dflash2::model::PREDECESSOR_CODEBOOK.into(),
        vec![vocab_size, selector_rank],
        0.05,
        false,
    );
    push_bf16(
        dflash2::model::SUCCESSOR_CODEBOOK.into(),
        vec![vocab_size, selector_rank],
        0.05,
        false,
    );

    for l in 0..num_hidden_layers {
        let names = dflash2::LayerTensors::new(l);
        push_bf16(names.input_norm(), vec![hidden_size], 1.0, true);
        push_bf16(names.post_attention_norm(), vec![hidden_size], 1.0, true);
        push_bf16(names.q_norm(), vec![head_dim], 1.0, true);
        push_bf16(names.k_norm(), vec![head_dim], 1.0, true);
        push_bf16(
            names.attention_conv_base(),
            vec![conv_stages, conv_kernel_size, hidden_size],
            0.05,
            false,
        );
        push_bf16(
            names.attention_conv_projection(),
            vec![dynamic_width, hidden_size],
            0.04,
            false,
        );
        push_bf16(
            names.mlp_conv_base(),
            vec![conv_stages, conv_kernel_size, hidden_size],
            0.05,
            false,
        );
        push_bf16(
            names.mlp_conv_projection(),
            vec![dynamic_width, hidden_size],
            0.04,
            false,
        );
        push_bf16(names.q_proj(), vec![q_dim, hidden_size], 0.04, false);
        push_bf16(names.k_proj(), vec![kv_dim, hidden_size], 0.04, false);
        push_bf16(names.v_proj(), vec![kv_dim, hidden_size], 0.04, false);
        push_bf16(names.o_proj(), vec![hidden_size, q_dim], 0.04, false);
        push_bf16(
            names.gate_proj(),
            vec![intermediate_size, hidden_size],
            0.04,
            false,
        );
        push_bf16(
            names.up_proj(),
            vec![intermediate_size, hidden_size],
            0.04,
            false,
        );
        push_bf16(
            names.down_proj(),
            vec![hidden_size, intermediate_size],
            0.04,
            false,
        );
    }

    // Write standard single-file `model.safetensors`.
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut data_buf = Vec::new();
    for (name, shape, bytes) in &tensors {
        let start = offset;
        let end = offset + bytes.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        data_buf.extend_from_slice(bytes);
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut f = File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    f.write_all(&data_buf).unwrap();
}

// ===========================================================================
// Test 1: GGUF Routing & Standalone Drafter Rejection
// ===========================================================================

#[test]
fn gguf_routing_detects_all_new_architectures_and_rejects_standalone_drafters() {
    let dir = TempDir::new("routing");

    // 1. `hy_v4_flash` GGUF file + dir
    let hy4_dir = dir.path().join("hy4_gguf");
    fs::create_dir_all(&hy4_dir).unwrap();
    let hy4_file = hy4_dir.join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    write_gguf(
        &hy4_file,
        &[
            ("general.architecture", KvVal::Str("hy_v4_flash".into())),
            ("general.type", KvVal::Str("model".into())),
        ],
        &[TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![32, 32],
            ggml_type_u32: GGML_BF16,
            data: vec![0u8; 32 * 32 * 2],
        }],
    );
    assert_eq!(detect_model_family(&hy4_file), ModelFamily::Hy4Flash);
    assert_eq!(detect_model_family(&hy4_dir), ModelFamily::Hy4Flash);

    // 2. `nemochonk` GGUF file + dir
    let nemo_dir = dir.path().join("nemochonk_gguf");
    fs::create_dir_all(&nemo_dir).unwrap();
    let nemo_file = nemo_dir.join("NemoChonk-Nano-95B-IQ3_XXS.gguf");
    write_gguf(
        &nemo_file,
        &[
            ("general.architecture", KvVal::Str("nemochonk".into())),
            ("general.type", KvVal::Str("model".into())),
        ],
        &[
            TensorDef {
                name: "blk.0.attn_norm.weight".into(),
                dims: vec![32],
                ggml_type_u32: GGML_F32,
                data: vec![0u8; 32 * 4],
            },
            TensorDef {
                name: "output_norm.weight".into(),
                dims: vec![32],
                ggml_type_u32: GGML_F32,
                data: vec![0u8; 32 * 4],
            },
        ],
    );
    assert_eq!(detect_model_family(&nemo_file), ModelFamily::MistralLarge5);
    assert_eq!(detect_model_family(&nemo_dir), ModelFamily::MistralLarge5);

    // 3. `muse-glimmer` GGUF file + dir
    let muse_dir = dir.path().join("muse_gguf");
    fs::create_dir_all(&muse_dir).unwrap();
    let muse_file = muse_dir.join("Muse-Glimmer-1.5-30B-IQ3_XXS.gguf");
    write_gguf(
        &muse_file,
        &[
            ("general.architecture", KvVal::Str("muse-glimmer".into())),
            ("general.type", KvVal::Str("model".into())),
        ],
        &[TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![32, 32],
            ggml_type_u32: GGML_BF16,
            data: vec![0u8; 32 * 32 * 2],
        }],
    );
    assert_eq!(detect_model_family(&muse_file), ModelFamily::MuseGlimmer);
    assert_eq!(detect_model_family(&muse_dir), ModelFamily::MuseGlimmer);

    // 4. Standalone drafters MUST be rejected cleanly with actionable errors instead of misrouting.
    let dfly_file = dir.path().join("dfly-Hy4.1-flash-Q8_0.gguf");
    write_gguf(
        &dfly_file,
        &[
            ("general.architecture", KvVal::Str("hy_v4_next_dfly".into())),
            ("general.type", KvVal::Str("model".into())),
        ],
        &[],
    );
    let err = Engine::open(&dfly_file, base_engine_config(256))
        .expect_err("standalone dfly-*.gguf must be rejected");
    let msg = match err {
        EngineError::Model(m) => m,
        other => panic!("expected EngineError::Model for dfly drafter, got {other:?}"),
    };
    assert!(
        msg.contains("DFly2.1") && msg.contains("--speculative"),
        "dfly error must be actionable: {msg}"
    );

    let dflash_file = dir.path().join("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf");
    write_gguf(
        &dflash_file,
        &[("general.architecture", KvVal::Str("muse-glimmer".into()))],
        &[],
    );
    let err = Engine::open(&dflash_file, base_engine_config(256))
        .expect_err("standalone dflash-*.gguf must be rejected");
    let msg = match err {
        EngineError::Model(m) => m,
        other => panic!("expected EngineError::Model for dflash drafter, got {other:?}"),
    };
    assert!(
        msg.contains("DFlash") && msg.contains("--speculative"),
        "dflash error must be actionable: {msg}"
    );

    let mtp_file = dir
        .path()
        .join("mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf");
    write_gguf(
        &mtp_file,
        &[("general.architecture", KvVal::Str("nemochonk".into()))],
        &[TensorDef {
            name: "mtp.norm_e.weight".into(),
            dims: vec![32],
            ggml_type_u32: GGML_F32,
            data: vec![0u8; 32 * 4],
        }],
    );
    assert_ne!(
        detect_model_family(&mtp_file),
        ModelFamily::MistralLarge5,
        "standalone mtp-NemoChonk-*.gguf must not detect as MistralLarge5 backbone"
    );
    let err = Engine::open(&mtp_file, base_engine_config(256))
        .expect_err("standalone mtp-NemoChonk-*.gguf must be rejected");
    let msg = match err {
        EngineError::Model(m) => m,
        other => panic!("expected EngineError::Model for mtp drafter, got {other:?}"),
    };
    assert!(
        msg.contains("MTP") && msg.contains("--model"),
        "mtp error must be actionable: {msg}"
    );
}

// ===========================================================================
// Test 2: `qwen4exp` GGUF (`BF16`/`Q8_0` PLE) + Cold Tier + Hybrid `DFlash2`
// ===========================================================================

#[cfg(feature = "device-tests")]
fn write_synthetic_qwen4exp_with_ple(dir: &Path, ple_ggml_type: u32) -> PathBuf {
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
    let vocab = tokens.len(); // 267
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

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".to_owned(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(vocab, h, 0.15),
        },
        TensorDef {
            name: "output.weight".to_owned(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(vocab, h, 0.10),
        },
        TensorDef {
            name: "output_hc_norm.weight".to_owned(),
            dims: vec![h as u64, hc as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(hc_dim, 1.0, 0.05),
        },
        TensorDef {
            name: "output_hc_down.weight".to_owned(),
            dims: vec![hc_dim as u64, hc_lr as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(hc_lr * hc_dim, 0.0, 0.04),
        },
        TensorDef {
            name: "output_hc_up.weight".to_owned(),
            dims: vec![hc_lr as u64, hc_dim as u64],
            ggml_type_u32: GGML_F16,
            data: rng.f16_bytes(hc_dim * hc_lr, 0.04),
        },
    ];

    for l in 0..4usize {
        for slot in ["hc_attn", "hc_ffn"] {
            tensors.push(TensorDef {
                name: format!("blk.{l}.{slot}_norm.weight"),
                dims: vec![h as u64, hc as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(hc_dim, 1.0, 0.05),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.{slot}_up.weight"),
                dims: vec![hc_lr as u64, hc_dim as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(hc_dim * hc_lr, 0.0, 0.03),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.{slot}_down_inject.weight"),
                dims: vec![hc_dim as u64, (hc_lr + hc) as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes((hc_lr + hc) * hc_dim, 0.0, 0.03),
            });
        }
        if l == 1 {
            tensors.push(TensorDef {
                name: "blk.1.ple_key.weight".to_owned(),
                dims: vec![ple_embed_dim as u64, hc_dim as u64],
                ggml_type_u32: GGML_IQ4_NL,
                data: rng.iq4_nl_bytes(hc_dim, ple_embed_dim, 0.08),
            });
            tensors.push(TensorDef {
                name: "blk.1.ple_value.weight".to_owned(),
                dims: vec![ple_embed_dim as u64, h as u64],
                ggml_type_u32: GGML_IQ4_NL,
                data: rng.iq4_nl_bytes(h, ple_embed_dim, 0.08),
            });
            for nn in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                tensors.push(TensorDef {
                    name: format!("blk.1.{nn}.weight"),
                    dims: vec![h as u64, hc as u64],
                    ggml_type_u32: GGML_F32,
                    data: rng.f32_bytes(hc_dim, 1.0, 0.05),
                });
            }
            tensors.push(TensorDef {
                name: "blk.1.ple_conv1d.weight".to_owned(),
                dims: vec![4, 1, hc_dim as u64],
                ggml_type_u32: GGML_F16,
                data: rng.f16_bytes(hc_dim * 4, 0.10),
            });
        }
        if l < 3 {
            tensors.push(TensorDef {
                name: format!("blk.{l}.attn_qkv_gate.weight"),
                dims: vec![h as u64, (gdn_conv + gdn_val) as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(gdn_conv + gdn_val, h, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_beta_alpha.weight"),
                dims: vec![h as u64, (2 * gdn_vh) as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(2 * gdn_vh * h, 0.0, 0.05),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_out.weight"),
                dims: vec![gdn_val as u64, h as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(h, gdn_val, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_conv1d.weight"),
                dims: vec![4, gdn_conv as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(gdn_conv * 4, 0.0, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_dt.bias"),
                dims: vec![gdn_vh as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(gdn_vh, 0.0, 0.2),
            });
            let mut ssm_a = Vec::with_capacity(gdn_vh * 4);
            for hi in 0..gdn_vh {
                ssm_a.extend_from_slice(&(-0.25f32 - 0.1 * hi as f32).to_le_bytes());
            }
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_a"),
                dims: vec![gdn_vh as u64],
                ggml_type_u32: GGML_F32,
                data: ssm_a,
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ssm_norm.weight"),
                dims: vec![gdn_hd as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(gdn_hd, 1.0, 0.05),
            });
        } else {
            tensors.push(TensorDef {
                name: "blk.3.attn_q.weight".to_owned(),
                dims: vec![h as u64, (2 * qsa_nq * qsa_hd) as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(2 * qsa_nq * qsa_hd, h, 0.06),
            });
            tensors.push(TensorDef {
                name: "blk.3.attn_k.weight".to_owned(),
                dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(qsa_nkv * qsa_hd, h, 0.06),
            });
            tensors.push(TensorDef {
                name: "blk.3.attn_v.weight".to_owned(),
                dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(qsa_nkv * qsa_hd, h, 0.06),
            });
            tensors.push(TensorDef {
                name: "blk.3.attn_output.weight".to_owned(),
                dims: vec![(qsa_nq * qsa_hd) as u64, h as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(h, qsa_nq * qsa_hd, 0.06),
            });
            for n in ["attn_q_norm", "attn_k_norm"] {
                tensors.push(TensorDef {
                    name: format!("blk.3.{n}.weight"),
                    dims: vec![qsa_hd as u64],
                    ggml_type_u32: GGML_F32,
                    data: rng.f32_bytes(qsa_hd, 1.0, 0.05),
                });
            }
            tensors.push(TensorDef {
                name: "blk.3.indexer.q_proj.weight".to_owned(),
                dims: vec![h as u64, (idx_nh * idx_hd) as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(idx_nh * idx_hd * h, 0.0, 0.05),
            });
            tensors.push(TensorDef {
                name: "blk.3.indexer.k_proj.weight".to_owned(),
                dims: vec![h as u64, idx_hd as u64],
                ggml_type_u32: GGML_F16,
                data: rng.f16_bytes(idx_hd * h, 0.05),
            });
            for n in ["indexer.q_norm", "indexer.k_norm"] {
                tensors.push(TensorDef {
                    name: format!("blk.3.{n}.weight"),
                    dims: vec![idx_hd as u64],
                    ggml_type_u32: GGML_F32,
                    data: rng.f32_bytes(idx_hd, 1.0, 0.05),
                });
            }
        }
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_gate_inp.weight"),
            dims: vec![h as u64, num_experts as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(num_experts * h, 0.0, 0.1),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.0, 0.1),
        });
        for (nm, rows, cols) in [
            ("ffn_gate_shexp.weight", shared_inter, h),
            ("ffn_up_shexp.weight", shared_inter, h),
            ("ffn_down_shexp.weight", h, shared_inter),
        ] {
            tensors.push(TensorDef {
                name: format!("blk.{l}.{nm}"),
                dims: vec![cols as u64, rows as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(rows, cols, 0.05),
            });
        }
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_gate_up_exps.weight"),
            dims: vec![h as u64, (2 * moe_inter) as u64, num_experts as u64],
            ggml_type_u32: GGML_IQ1_M,
            data: rng.iq1_m_bytes(num_experts * 2 * moe_inter, h, 0.04),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_down_exps.weight"),
            dims: vec![moe_inter as u64, h as u64, num_experts as u64],
            ggml_type_u32: GGML_IQ4_NL,
            data: rng.iq4_nl_bytes(num_experts * h, moe_inter, 0.04),
        });
    }

    let total_tensors = (tensors.len() + 1) as u32;
    let shard1_path = dir.join("qwen4exp-t10-00001-of-00002.gguf");
    write_gguf(
        &shard1_path,
        &[
            ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
            ("split.no", KvVal::U16(0)),
            ("split.count", KvVal::U16(2)),
            ("split.tensors.count", KvVal::U32(total_tensors)),
            ("qwen4exp.embedding_length", KvVal::U32(h as u32)),
            ("qwen4exp.block_count", KvVal::U32(4)),
            ("qwen4exp.context_length", KvVal::U32(4096)),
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

    let ple_data = match ple_ggml_type {
        GGML_BF16 => rng.bf16_bytes(ple_rows as usize * ple_head_dim, 0.2),
        GGML_Q8_0 => rng.q8_0_bytes(ple_rows as usize, ple_head_dim, 0.2),
        GGML_IQ4_NL => rng.iq4_nl_bytes(ple_rows as usize, ple_head_dim, 0.2),
        other => panic!("unsupported synthetic PLE ggml type {other}"),
    };
    let shard2_path = dir.join("qwen4exp-t10-00002-of-00002.gguf");
    write_gguf(
        &shard2_path,
        &[
            ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
            ("split.no", KvVal::U16(1)),
            ("split.count", KvVal::U16(2)),
            ("split.tensors.count", KvVal::U32(total_tensors)),
        ],
        &[TensorDef {
            name: "per_layer_token_embd.weight".to_owned(),
            dims: vec![ple_head_dim as u64, ple_rows],
            ggml_type_u32: ple_ggml_type,
            data: ple_data,
        }],
    );
    shard1_path
}

#[cfg(feature = "device-tests")]
#[test]
fn qwen4exp_gguf_bf16_q8_ple_cold_tier_isolation_and_hybrid_dflash2_speculation() {
    let dir_bf16 = TempDir::new("qwen4_bf16_ple");
    let dir_q8 = TempDir::new("qwen4_q8_ple");
    let cold_dir = TempDir::new("qwen4_cold");
    let drafter_dir = TempDir::new("qwen4_dflash2");
    let bad_mtp_drafter_dir = TempDir::new("qwen4_dflash2_bad_mtp");

    let shard_bf16 = write_synthetic_qwen4exp_with_ple(dir_bf16.path(), GGML_BF16);
    let shard_q8 = write_synthetic_qwen4exp_with_ple(dir_q8.path(), GGML_Q8_0);

    // Valid SafeTensors BF16 DFlash2 drafter (`hidden = 256`, `vocab = 267`, `layers = [0, 1, 2, 3]`).
    write_synthetic_dflash2_drafter(
        drafter_dir.path(),
        &SyntheticDflash2Spec {
            hidden_size: 256,
            vocab_size: 267,
            num_target_layers: 4,
            target_layer_ids: &[0, 1, 2, 3],
            tap_mode: "default",
            mask_token_id: 260,
            seed: 0xDF10_0001,
        },
    );
    // Invalid drafter referencing trailing MTP layer `4 == num_hidden_layers` (simulating `blk.40`!).
    write_synthetic_dflash2_drafter(
        bad_mtp_drafter_dir.path(),
        &SyntheticDflash2Spec {
            hidden_size: 256,
            vocab_size: 267,
            num_target_layers: 4,
            target_layer_ids: &[0, 4],
            tap_mode: "default",
            mask_token_id: 260,
            seed: 0xDF10_0002,
        },
    );

    let prompt = long_cold_prompt("qwen4exp");
    let opts =
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident);

    // 1. Baseline `BF16` PLE + populate Cold Tier.
    let mut cfg_bf16 = base_engine_config(3072);
    cfg_bf16.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "qwen4-ple-iso"));
    let eng_bf16 = Engine::open_with_options(
        &shard_bf16,
        cfg_bf16.clone(),
        engine::DecodeMlp::default(),
        opts,
    )
    .expect("open qwen4exp GGUF with BF16 PLE");
    let (base_text, cached_cold_miss) =
        run_greedy(&eng_bf16, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(cached_cold_miss, 0, "first run must populate cold tier");
    eng_bf16.shutdown();

    // 2. Replay identical `BF16` PLE -> Cold Tier HIT!
    let eng_bf16_replay =
        Engine::open_with_options(&shard_bf16, cfg_bf16, engine::DecodeMlp::default(), opts)
            .expect("reopen qwen4exp GGUF BF16 PLE");
    let (replay_text, cached_hit) =
        run_greedy(&eng_bf16_replay, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(replay_text, base_text);
    assert!(
        cached_hit > 0,
        "identical BF16 PLE config must hit Cold Tier (got cached_tokens={cached_hit})"
    );
    eng_bf16_replay.shutdown();

    // 3. Switch to `Q8_0` PLE against the SAME Cold Tier root -> Cold Tier MISS!
    let mut cfg_q8 = base_engine_config(3072);
    cfg_q8.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "qwen4-ple-iso"));
    let eng_q8 = Engine::open_with_options(&shard_q8, cfg_q8, engine::DecodeMlp::default(), opts)
        .expect("open qwen4exp GGUF with Q8_0 PLE");
    let (_, cached_q8_miss) = run_greedy(&eng_q8, GenerationRequest::from_prompt(&prompt), 4);
    assert_eq!(
        cached_q8_miss, 0,
        "switching PLE format from BF16 to Q8_0 must miss Cold Tier"
    );
    eng_q8.shutdown();

    // 4. Hybrid SafeTensors `DFlash2` on `qwen4exp` GGUF (`fail_open: false`) -> lossless argmax!
    let short_prompt = "alpha beta gamma delta epsilon zeta";
    let eng_short_base = Engine::open_with_options(
        &shard_bf16,
        base_engine_config(512),
        engine::DecodeMlp::default(),
        opts,
    )
    .expect("open qwen4exp GGUF baseline for hybrid spec");
    let (short_base_text, _) = run_greedy(
        &eng_short_base,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    eng_short_base.shutdown();

    let mut cfg_spec = base_engine_config(512);
    let mut sc = SpeculativeConfig::new(drafter_dir.path());
    sc.enablement = Enablement::Forced;
    sc.fail_open = false;
    cfg_spec.speculative = Some(sc);
    let eng_spec =
        Engine::open_with_options(&shard_bf16, cfg_spec, engine::DecodeMlp::default(), opts)
            .expect("open qwen4exp GGUF with hybrid SafeTensors DFlash2");
    let (spec_text, _) = run_greedy(&eng_spec, GenerationRequest::from_prompt(short_prompt), 6);
    assert_eq!(
        spec_text, short_base_text,
        "hybrid GGUF + SafeTensors DFlash2 must match baseline target argmax exactly"
    );
    eng_spec.shutdown();

    // 5. Explicit `--speculative` with trailing MTP layer `4` MUST fail closed!
    let mut cfg_bad_explicit = base_engine_config(512);
    let mut sc_bad = SpeculativeConfig::new(bad_mtp_drafter_dir.path());
    sc_bad.enablement = Enablement::Forced;
    sc_bad.fail_open = false;
    cfg_bad_explicit.speculative = Some(sc_bad);
    let err = Engine::open_with_options(
        &shard_bf16,
        cfg_bad_explicit,
        engine::DecodeMlp::default(),
        opts,
    )
    .expect_err("explicit --speculative with MTP layer index must fail closed");
    assert!(
        matches!(err, EngineError::Model(_)),
        "expected EngineError::Model for MTP layer rejection, got {err:?}"
    );

    // 6. Auto-discovery (`fail_open: true`) with incompatible drafter MUST fail open to baseline!
    let mut cfg_bad_auto = base_engine_config(512);
    let mut sc_auto = SpeculativeConfig::new(bad_mtp_drafter_dir.path());
    sc_auto.enablement = Enablement::Forced;
    sc_auto.fail_open = true;
    cfg_bad_auto.speculative = Some(sc_auto);
    let eng_fail_open = Engine::open_with_options(
        &shard_bf16,
        cfg_bad_auto,
        engine::DecodeMlp::default(),
        opts,
    )
    .expect("fail_open=true incompatible drafter must fall back cleanly to baseline decode");
    let (fallback_text, _) = run_greedy(
        &eng_fail_open,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    assert_eq!(fallback_text, short_base_text);
    eng_fail_open.shutdown();
}

// ===========================================================================
// Test 3: `hy_v4_flash` GGUF + `BF16` Engram + `mmproj` + `DFly2.1` + Cold Tier
// ===========================================================================

#[cfg(feature = "device-tests")]
fn write_synthetic_hy4_flash_suite(
    dir: &Path,
    dfly_schema_version: u32,
) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let mut rng = Rng::new(0x0041_F1A5_2026);
    let h = 256usize;
    let inter_dense = 256usize;
    let moe_lat = 256usize;
    let moe_inter = 256usize;
    let n_experts = 4usize;
    let top_k = 2usize;
    let q_lora = 128usize;
    let kv_lora = 64usize;
    let qk_nope = 64usize;
    let qk_rope = 64usize;
    let qk_dim = qk_nope + qk_rope;
    let v_dim = 128usize;
    let dsa_heads = 2usize;
    let swa_heads = 4usize;
    let swa_window = 16usize;
    let idx_hd = 128usize;
    let idx_nh = 4usize;
    let idx_kpool = 4usize;
    let idx_topk = 16usize;
    let hc_mult = 4usize;
    let engram_row_dim = 96usize;
    let engram_heads_per_ngram = 8usize;
    let engram_total_heads = engram_heads_per_ngram * 2;
    let engram_in_dim = engram_total_heads * engram_row_dim;

    let b2c = gpt2_byte_to_char();
    let mut tokens: Vec<String> = (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
    let mut token_types: Vec<i32> = vec![1; 256];
    let specials = [
        hy4_flash::TOK_HY_START,
        hy4_flash::TOK_HY_MIDDLE,
        hy4_flash::TOK_HY_END,
        hy4_flash::TOK_HY_PAD,
        hy4_flash::TOK_DFLY_MASK,
        hy4_flash::TOK_THINK_BEGIN,
        hy4_flash::TOK_THINK_END,
        hy4_flash::TOK_IMAGE_START,
        hy4_flash::TOK_IMAGE_PAD,
        hy4_flash::TOK_IMAGE_END,
        hy4_flash::TOK_IMAGE_NEWLINE,
    ];
    for sp in specials {
        tokens.push(sp.to_string());
        token_types.push(3);
    }
    let vocab = tokens.len(); // 267
    let bos_id = 256u32;
    let eos_id = 258u32;
    let pad_id = 259u32;
    let mask_id = 260u32;

    let head_primes: Vec<u32> = (0..engram_total_heads as u32).map(|i| 11 + 2 * i).collect();
    let mut head_offsets = Vec::with_capacity(engram_total_heads);
    let mut cursor = 0u32;
    for &p in &head_primes {
        head_offsets.push(cursor);
        cursor += p;
    }
    let total_engram_rows = cursor as u64;
    let token_map: Vec<i32> = (0..vocab as i32).collect();

    let chat_tpl = "{{ '<｜hy_start:opensource｜>' }}{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}{{ '<｜hy_middle:opensource｜>' }}";

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(vocab * h, 0.30),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.15, 0.12),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: GGML_IQ4_XS,
            data: rng.iq4_xs_bytes(vocab, h, 0.002),
        },
        TensorDef {
            name: "output_hc_fn.weight".into(),
            dims: vec![(hc_mult * h) as u64, hc_mult as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(hc_mult * hc_mult * h, 0.0, 0.04),
        },
        TensorDef {
            name: "output_hc_scale.weight".into(),
            dims: vec![1],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.25]),
        },
        TensorDef {
            name: "output_hc_base.weight".into(),
            dims: vec![hc_mult as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.1, -0.1, 0.05, 0.2]),
        },
    ];

    for l in 0..3usize {
        let is_swa = l == 0;
        let nh = if is_swa { swa_heads } else { dsa_heads };
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.16, 0.03),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_q_a.weight"),
            dims: vec![h as u64, q_lora as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(q_lora * h, 0.08),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_q_a_norm.weight"),
            dims: vec![q_lora as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(q_lora, 0.9, 0.1),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_q_b.weight"),
            dims: vec![q_lora as u64, (nh * qk_dim) as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(nh * qk_dim, q_lora, 0.01),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_kv_a_mqa.weight"),
            dims: vec![h as u64, (kv_lora + qk_rope) as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes((kv_lora + qk_rope) * h, 0.08),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_kv_a_norm.weight"),
            dims: vec![kv_lora as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(kv_lora, 0.35, 0.05),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_k_b.weight"),
            dims: vec![qk_nope as u64, kv_lora as u64, nh as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(nh * kv_lora * qk_nope, 0.08),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_v_b.weight"),
            dims: vec![kv_lora as u64, v_dim as u64, nh as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(nh * v_dim * kv_lora, 0.08),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_gate.weight"),
            dims: vec![h as u64, (nh * v_dim) as u64],
            ggml_type_u32: GGML_Q4_K,
            data: rng.q4_k_bytes(nh * v_dim, h, 0.008),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_output.weight"),
            dims: vec![(nh * v_dim) as u64, h as u64],
            ggml_type_u32: GGML_Q4_K,
            data: rng.q4_k_bytes(h, nh * v_dim, 0.006),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.post_attention_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.35, 0.15),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.attn_sinks.weight"),
            dims: vec![nh as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(nh, 0.2, 0.5),
        });
        let ffn_norm_mean = if l == 0 { 0.0185 } else { 0.25 };
        let ffn_norm_spread = if l == 0 { 0.003 } else { 0.05 };
        tensors.push(TensorDef {
            name: format!("blk.{l}.ffn_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, ffn_norm_mean, ffn_norm_spread),
        });
        tensors.push(TensorDef {
            name: format!("blk.{l}.post_ffw_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.10, 0.12),
        });
        for kind in ["attn", "ffn"] {
            tensors.push(TensorDef {
                name: format!("blk.{l}.hc_{kind}_fn.weight"),
                dims: vec![(hc_mult * h) as u64, (2 * hc_mult) as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(2 * hc_mult * hc_mult * h, 0.0, 0.03),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.hc_{kind}_scale.weight"),
                dims: vec![2],
                ggml_type_u32: GGML_F32,
                data: f32_slice_bytes(&[0.2, 0.3]),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.hc_{kind}_base.weight"),
                dims: vec![(2 * hc_mult) as u64],
                ggml_type_u32: GGML_F32,
                data: f32_slice_bytes(&[0.1, -0.1, 0.05, 0.15, 0.2, -0.05, 0.1, -0.2]),
            });
        }
        if !is_swa {
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer.attn_q_b.weight"),
                dims: vec![q_lora as u64, (idx_nh * idx_hd) as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(idx_nh * idx_hd * q_lora, 0.08),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer.proj.weight"),
                dims: vec![h as u64, idx_nh as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(idx_nh * h, 0.0, 0.08),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer.attn_k.weight"),
                dims: vec![h as u64, idx_hd as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(idx_hd * h, 0.08),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer.k_norm.weight"),
                dims: vec![idx_hd as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(idx_hd, 0.85, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer_compressor_value.weight"),
                dims: vec![idx_hd as u64, idx_hd as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(idx_hd * idx_hd, 0.08),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer_compressor_gate.weight"),
                dims: vec![idx_hd as u64, idx_hd as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(idx_hd * idx_hd, 0.08),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer_compressor_ape.weight"),
                dims: vec![idx_hd as u64, idx_kpool as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(idx_kpool * idx_hd, 0.0, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.indexer_compressor_norm.weight"),
                dims: vec![idx_hd as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(idx_hd, 0.9, 0.1),
            });
        }
        if l == 1 {
            tensors.push(TensorDef {
                name: "blk.1.engram_kv.weight".into(),
                dims: vec![engram_in_dim as u64, ((hc_mult + 1) * h) as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes((hc_mult + 1) * h * engram_in_dim, 0.06),
            });
            tensors.push(TensorDef {
                name: "blk.1.engram_kv_b.weight".into(),
                dims: vec![h as u64, (hc_mult + 1) as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes((hc_mult + 1) * h, 0.05, 0.1),
            });
            tensors.push(TensorDef {
                name: "blk.1.engram_gate.weight".into(),
                dims: vec![h as u64, hc_mult as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(hc_mult * h, 0.8, 0.2),
            });
            tensors.push(TensorDef {
                name: "blk.1.engram_lookup_norm.weight".into(),
                dims: vec![engram_row_dim as u64, engram_total_heads as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(engram_total_heads * engram_row_dim, 0.25, 0.05),
            });
            tensors.push(TensorDef {
                name: "blk.1.engram_pre_gamma.weight".into(),
                dims: vec![h as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(h, 0.6, 0.1),
            });
            tensors.push(TensorDef {
                name: "blk.1.engram_hc_scale.weight".into(),
                dims: vec![h as u64, hc_mult as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(hc_mult * h, 0.0, 0.08),
            });
        }
        if l == 0 {
            tensors.push(TensorDef {
                name: "blk.0.ffn_gate.weight".into(),
                dims: vec![h as u64, inter_dense as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(inter_dense * h, 0.08),
            });
            tensors.push(TensorDef {
                name: "blk.0.ffn_up.weight".into(),
                dims: vec![h as u64, inter_dense as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(inter_dense * h, 0.08),
            });
            tensors.push(TensorDef {
                name: "blk.0.ffn_down.weight".into(),
                dims: vec![inter_dense as u64, h as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(h * inter_dense, 0.08),
            });
        } else {
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_gate_inp.weight"),
                dims: vec![h as u64, n_experts as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(n_experts * h, 0.0, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.exp_probs_b.bias"),
                dims: vec![n_experts as u64],
                ggml_type_u32: GGML_F32,
                data: f32_slice_bytes(&[0.2, -0.1, 0.05, -0.15]),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_routed_down.weight"),
                dims: vec![h as u64, moe_lat as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(moe_lat * h, 0.08),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_routed_up.weight"),
                dims: vec![moe_lat as u64, h as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(h * moe_lat, 0.08),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_gate_exps.weight"),
                dims: vec![moe_lat as u64, moe_inter as u64, n_experts as u64],
                ggml_type_u32: GGML_Q1_0,
                data: rng.q1_0_bytes(n_experts * moe_inter, moe_lat, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_up_exps.weight"),
                dims: vec![moe_lat as u64, moe_inter as u64, n_experts as u64],
                ggml_type_u32: GGML_Q1_0,
                data: rng.q1_0_bytes(n_experts * moe_inter, moe_lat, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_down_exps.weight"),
                dims: vec![moe_inter as u64, moe_lat as u64, n_experts as u64],
                ggml_type_u32: GGML_IQ2_S,
                data: rng.iq2_s_bytes(n_experts * moe_lat, moe_inter, 0.008),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_gate_shexp.weight"),
                dims: vec![h as u64, moe_inter as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(moe_inter, h, 0.01),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_up_shexp.weight"),
                dims: vec![h as u64, moe_inter as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(moe_inter, h, 0.01),
            });
            tensors.push(TensorDef {
                name: format!("blk.{l}.ffn_down_shexp.weight"),
                dims: vec![moe_inter as u64, h as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(h, moe_inter, 0.01),
            });
        }
    }

    let backbone_path = dir.join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    write_gguf(
        &backbone_path,
        &[
            ("general.architecture", KvVal::Str("hy_v4_flash".into())),
            ("general.type", KvVal::Str("model".into())),
            ("hy_v4_flash.context_length", KvVal::U32(4096)),
            ("hy_v4_flash.embedding_length", KvVal::U32(h as u32)),
            ("hy_v4_flash.block_count", KvVal::U32(3)),
            ("hy_v4_flash.leading_dense_block_count", KvVal::U32(1)),
            (
                "hy_v4_flash.feed_forward_length",
                KvVal::U32(inter_dense as u32),
            ),
            (
                "hy_v4_flash.expert_feed_forward_length",
                KvVal::U32(moe_inter as u32),
            ),
            (
                "hy_v4_flash.expert_shared_feed_forward_length",
                KvVal::U32(moe_inter as u32),
            ),
            (
                "hy_v4_flash.expert_latent_length",
                KvVal::U32(moe_lat as u32),
            ),
            ("hy_v4_flash.expert_count", KvVal::U32(n_experts as u32)),
            ("hy_v4_flash.expert_used_count", KvVal::U32(top_k as u32)),
            ("hy_v4_flash.expert_shared_count", KvVal::U32(1)),
            ("hy_v4_flash.expert_gating_func", KvVal::U32(2)),
            ("hy_v4_flash.expert_weights_norm", KvVal::Bool(true)),
            ("hy_v4_flash.expert_weights_scale", KvVal::F32(2.5)),
            ("hy_v4_flash.swiglu_clamp_exp", KvVal::F32(10.0)),
            (
                "hy_v4_flash.attention.head_count",
                KvVal::ArrU32(vec![swa_heads as u32, dsa_heads as u32, dsa_heads as u32]),
            ),
            (
                "hy_v4_flash.attention.head_count_kv",
                KvVal::ArrU32(vec![1, 1, 1]),
            ),
            (
                "hy_v4_flash.attention.key_length_mla",
                KvVal::U32(qk_dim as u32),
            ),
            (
                "hy_v4_flash.attention.value_length_mla",
                KvVal::U32(v_dim as u32),
            ),
            (
                "hy_v4_flash.attention.q_lora_rank",
                KvVal::U32(q_lora as u32),
            ),
            (
                "hy_v4_flash.attention.kv_lora_rank",
                KvVal::U32(kv_lora as u32),
            ),
            (
                "hy_v4_flash.attention.layer_norm_rms_epsilon",
                KvVal::F32(1e-5),
            ),
            (
                "hy_v4_flash.attention.sliding_window",
                KvVal::U32(swa_window as u32),
            ),
            (
                "hy_v4_flash.attention.sliding_window_pattern",
                KvVal::ArrBool(vec![true, false, false]),
            ),
            (
                "hy_v4_flash.attention.indexer.head_size",
                KvVal::U32(idx_hd as u32),
            ),
            (
                "hy_v4_flash.attention.indexer.n_head",
                KvVal::U32(idx_nh as u32),
            ),
            (
                "hy_v4_flash.attention.indexer.top_k",
                KvVal::U32(idx_topk as u32),
            ),
            (
                "hy_v4_flash.attention.indexer.kpool",
                KvVal::U32(idx_kpool as u32),
            ),
            (
                "hy_v4_flash.attention.indexer.kpool_select_tail",
                KvVal::Bool(true),
            ),
            (
                "hy_v4_flash.rope.dimension_count",
                KvVal::U32(qk_rope as u32),
            ),
            (
                "hy_v4_flash.rope.dimension_sections",
                KvVal::ArrI32(vec![12, 10, 10, 0]),
            ),
            ("hy_v4_flash.rope.freq_base", KvVal::F32(10_000_000.0)),
            ("hy_v4_flash.rope.freq_base_swa", KvVal::F32(10_000.0)),
            (
                "hy_v4_flash.hyper_connection.n_streams",
                KvVal::U32(hc_mult as u32),
            ),
            ("hy_v4_flash.hyper_connection.eps", KvVal::F32(1e-20)),
            ("hy_v4_flash.hyper_connection.magnitude", KvVal::F32(2.0)),
            ("hy_v4_flash.vocab_size", KvVal::U32(vocab as u32)),
            ("hy_v4_flash.ple.layers", KvVal::ArrU32(vec![1])),
            ("hy_v4_flash.ple.ngram_size", KvVal::U32(3)),
            (
                "hy_v4_flash.ple.heads_per_ngram",
                KvVal::U32(engram_heads_per_ngram as u32),
            ),
            (
                "hy_v4_flash.embedding_length_per_layer_input",
                KvVal::U32(engram_row_dim as u32),
            ),
            (
                "hy_v4_flash.ple.layer_multipliers",
                KvVal::ArrU64(vec![1_000_003, 1_000_033, 1_000_037]),
            ),
            (
                "hy_v4_flash.ple.head_vocab_sizes",
                KvVal::ArrU32(head_primes),
            ),
            ("hy_v4_flash.ple.head_offsets", KvVal::ArrU32(head_offsets)),
            ("hy_v4_flash.engram.pad_token_id", KvVal::U32(pad_id)),
            ("hy_v4_flash.engram.token_map", KvVal::ArrI32(token_map)),
            (
                "hy_v4_flash.ple.file",
                KvVal::Str("Hy4.1-flash-Engram-BF16.gguf".into()),
            ),
            ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
            ("tokenizer.ggml.pre", KvVal::Str("hy_v4".into())),
            ("tokenizer.ggml.bos_token_id", KvVal::U32(bos_id)),
            ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
            ("tokenizer.ggml.padding_token_id", KvVal::U32(pad_id)),
            ("tokenizer.ggml.tokens", KvVal::ArrStr(tokens.clone())),
            ("tokenizer.ggml.token_type", KvVal::ArrI32(token_types)),
            ("tokenizer.ggml.merges", KvVal::ArrStr(Vec::new())),
            ("tokenizer.chat_template", KvVal::Str(chat_tpl.into())),
        ],
        &tensors,
    );

    let engram_path = dir.join("Hy4.1-flash-Engram-BF16.gguf");
    write_gguf(
        &engram_path,
        &[
            ("general.architecture", KvVal::Str("hy_v4_flash".into())),
            ("general.type", KvVal::Str("ple".into())),
            ("general.file_type", KvVal::U32(32)),
        ],
        &[TensorDef {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![engram_row_dim as u64, total_engram_rows],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(total_engram_rows as usize * engram_row_dim, 0.5),
        }],
    );

    // Companion `mmproj` (`BF16`).
    let vis_h = 64usize;
    let vis_inter = 80usize;
    let vis_heads = 4usize;
    let vis_layers = 2usize;
    let vis_patch = 4usize;
    let vis_merge = 2usize;
    let vis_pos_side = 4usize;
    let merged_h = vis_h * vis_merge * vis_merge;
    let mut mm_tensors = vec![
        TensorDef {
            name: "v.patch_embd.weight".into(),
            dims: vec![vis_patch as u64, vis_patch as u64, 3, vis_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vis_h * 3 * vis_patch * vis_patch, 0.0, 0.1),
        },
        TensorDef {
            name: "v.patch_embd.bias".into(),
            dims: vec![vis_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vis_h, 0.0, 0.05),
        },
        TensorDef {
            name: "v.position_embd.weight".into(),
            dims: vec![vis_h as u64, (vis_pos_side * vis_pos_side) as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vis_pos_side * vis_pos_side * vis_h, 0.0, 0.1),
        },
    ];
    for l in 0..vis_layers {
        for ln in ["ln1", "ln2"] {
            mm_tensors.push(TensorDef {
                name: format!("v.blk.{l}.{ln}.weight"),
                dims: vec![vis_h as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(vis_h, 1.0, 0.1),
            });
            mm_tensors.push(TensorDef {
                name: format!("v.blk.{l}.{ln}.bias"),
                dims: vec![vis_h as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(vis_h, 0.0, 0.05),
            });
        }
        for proj in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            mm_tensors.push(TensorDef {
                name: format!("v.blk.{l}.{proj}.weight"),
                dims: vec![vis_h as u64, vis_h as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(vis_h * vis_h, 0.1),
            });
            mm_tensors.push(TensorDef {
                name: format!("v.blk.{l}.{proj}.bias"),
                dims: vec![vis_h as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(vis_h, 0.0, 0.04),
            });
        }
        mm_tensors.push(TensorDef {
            name: format!("v.blk.{l}.ffn_up.weight"),
            dims: vec![vis_h as u64, vis_inter as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(vis_inter * vis_h, 0.1),
        });
        mm_tensors.push(TensorDef {
            name: format!("v.blk.{l}.ffn_up.bias"),
            dims: vec![vis_inter as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vis_inter, 0.0, 0.04),
        });
        mm_tensors.push(TensorDef {
            name: format!("v.blk.{l}.ffn_down.weight"),
            dims: vec![vis_inter as u64, vis_h as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(vis_h * vis_inter, 0.1),
        });
        mm_tensors.push(TensorDef {
            name: format!("v.blk.{l}.ffn_down.bias"),
            dims: vec![vis_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vis_h, 0.0, 0.04),
        });
    }
    mm_tensors.extend([
        TensorDef {
            name: "mm.pre_norm.weight".into(),
            dims: vec![vis_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vis_h, 1.05, 0.1),
        },
        TensorDef {
            name: "mm.0.weight".into(),
            dims: vec![
                vis_merge as u64,
                vis_merge as u64,
                vis_h as u64,
                merged_h as u64,
            ],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(merged_h * vis_h * vis_merge * vis_merge, 0.0, 0.08),
        },
        TensorDef {
            name: "mm.0.bias".into(),
            dims: vec![merged_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(merged_h, 0.0, 0.04),
        },
        TensorDef {
            name: "mm.2.weight".into(),
            dims: vec![1, 1, merged_h as u64, h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h * merged_h, 0.0, 0.08),
        },
        TensorDef {
            name: "mm.2.bias".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.0, 0.04),
        },
        TensorDef {
            name: "v.image_newline".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.0, 0.1),
        },
    ]);
    let mmproj_path = dir.join("mmproj-Hy4.1-flash-BF16.gguf");
    write_gguf(
        &mmproj_path,
        &[
            ("general.architecture", KvVal::Str("clip".into())),
            ("general.type", KvVal::Str("mmproj".into())),
            ("clip.projector_type", KvVal::Str("hy_v4_flash".into())),
            ("clip.has_vision_encoder", KvVal::Bool(true)),
            ("clip.use_gelu", KvVal::Bool(true)),
            ("clip.vision.block_count", KvVal::U32(vis_layers as u32)),
            ("clip.vision.embedding_length", KvVal::U32(vis_h as u32)),
            (
                "clip.vision.feed_forward_length",
                KvVal::U32(vis_inter as u32),
            ),
            (
                "clip.vision.attention.head_count",
                KvVal::U32(vis_heads as u32),
            ),
            ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
            ("clip.vision.patch_size", KvVal::U32(vis_patch as u32)),
            ("clip.vision.image_size", KvVal::U32(64)),
            (
                "clip.vision.spatial_merge_size",
                KvVal::U32(vis_merge as u32),
            ),
            ("clip.vision.projection_dim", KvVal::U32(h as u32)),
            ("clip.vision.image_min_pixels", KvVal::U32(64)),
            ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
            ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
        ],
        &mm_tensors,
    );

    // Companion `DFly2.1` GGUF (`schema_version = dfly_schema_version`).
    let dfly_rank = 32usize;
    let dfly_block_size = 8usize;
    let max_props = dfly_block_size - 1;
    let dfly_tensors = vec![
        TensorDef {
            name: "dfly_fusion_enorm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.85, 0.1),
        },
        TensorDef {
            name: "dfly_fusion_hnorm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.15, 0.1),
        },
        TensorDef {
            name: "dfly_fusion_eh.weight".into(),
            dims: vec![(2 * h) as u64, h as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(h, 2 * h, 0.015),
        },
        TensorDef {
            name: "dfly_fusion_gate.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.0, 0.25),
        },
        TensorDef {
            name: "dfly_fusion_gate1.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.0, 0.20),
        },
        TensorDef {
            name: "dfly_fusion_gate2.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.0, 0.15),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.15, 0.12),
        },
        TensorDef {
            name: "dfly_correction_hnorm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.72, 0.08),
        },
        TensorDef {
            name: "dfly_correction_enorm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.78, 0.08),
        },
        TensorDef {
            name: "dfly_correction_gate.weight".into(),
            dims: vec![(2 * h) as u64, h as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(h, 2 * h, 0.015),
        },
        TensorDef {
            name: "dfly_correction_up.weight".into(),
            dims: vec![(2 * h) as u64, h as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(h, 2 * h, 0.015),
        },
        TensorDef {
            name: "dfly_correction_down.weight".into(),
            dims: vec![h as u64, dfly_rank as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(dfly_rank, h, 0.02),
        },
        TensorDef {
            name: "dfly_correction_scale.weight".into(),
            dims: vec![max_props as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.92, 1.15, 1.20, 1.23, 1.18, 1.10, 1.05]),
        },
        TensorDef {
            name: "dfly_correction_out.weight".into(),
            dims: vec![dfly_rank as u64, vocab as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(vocab, dfly_rank, 0.02),
        },
        TensorDef {
            name: "dfly_confidence.weight".into(),
            dims: vec![(h + dfly_rank) as u64, 1],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h + dfly_rank, 0.0, 0.05),
        },
        TensorDef {
            name: "dfly_confidence.bias".into(),
            dims: vec![1],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[-0.125]),
        },
        TensorDef {
            name: "blk.0.attn_norm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.24, 0.04),
        },
        TensorDef {
            name: "blk.0.attn_q_a.weight".into(),
            dims: vec![h as u64, q_lora as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(q_lora, h, 0.015),
        },
        TensorDef {
            name: "blk.0.attn_q_a_norm.weight".into(),
            dims: vec![q_lora as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(q_lora, 1.0, 0.1),
        },
        TensorDef {
            name: "blk.0.attn_q_b.weight".into(),
            dims: vec![q_lora as u64, (dsa_heads * qk_dim) as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(dsa_heads * qk_dim, q_lora, 0.015),
        },
        TensorDef {
            name: "blk.0.attn_kv_a_mqa.weight".into(),
            dims: vec![h as u64, (kv_lora + qk_rope) as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(kv_lora + qk_rope, h, 0.015),
        },
        TensorDef {
            name: "blk.0.attn_kv_a_norm.weight".into(),
            dims: vec![kv_lora as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(kv_lora, 0.35, 0.05),
        },
        TensorDef {
            name: "blk.0.attn_k_b.weight".into(),
            dims: vec![qk_nope as u64, kv_lora as u64, dsa_heads as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(dsa_heads * kv_lora, qk_nope, 0.012),
        },
        TensorDef {
            name: "blk.0.attn_v_b.weight".into(),
            dims: vec![kv_lora as u64, v_dim as u64, dsa_heads as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(dsa_heads * v_dim, kv_lora, 0.012),
        },
        TensorDef {
            name: "blk.0.attn_sinks.weight".into(),
            dims: vec![dsa_heads as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.3, -0.4]),
        },
        TensorDef {
            name: "blk.0.attn_gate.weight".into(),
            dims: vec![h as u64, (dsa_heads * v_dim) as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(dsa_heads * v_dim, h, 0.015),
        },
        TensorDef {
            name: "blk.0.attn_output.weight".into(),
            dims: vec![(dsa_heads * v_dim) as u64, h as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(h, dsa_heads * v_dim, 0.015),
        },
        TensorDef {
            name: "blk.0.post_attention_norm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.45, 0.12),
        },
        TensorDef {
            name: "blk.0.ffn_norm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 0.88, 0.08),
        },
        TensorDef {
            name: "blk.0.ffn_gate.weight".into(),
            dims: vec![h as u64, inter_dense as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(inter_dense, h, 0.015),
        },
        TensorDef {
            name: "blk.0.ffn_up.weight".into(),
            dims: vec![h as u64, inter_dense as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(inter_dense, h, 0.015),
        },
        TensorDef {
            name: "blk.0.ffn_down.weight".into(),
            dims: vec![inter_dense as u64, h as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(h, inter_dense, 0.015),
        },
    ];
    let dfly_path = dir.join("dfly-Hy4.1-flash-Q8_0.gguf");
    write_gguf(
        &dfly_path,
        &[
            ("general.architecture", KvVal::Str("hy_v4_next_dfly".into())),
            ("general.type", KvVal::Str("model".into())),
            (
                "hy_v4_next_dfly.schema_version",
                KvVal::U32(dfly_schema_version),
            ),
            ("hy_v4_next_dfly.mtp_fusion", KvVal::Str("fuse012".into())),
            (
                "hy_v4_next_dfly.logit_correction_rank",
                KvVal::U32(dfly_rank as u32),
            ),
            ("hy_v4_next_dfly.has_confidence_head", KvVal::Bool(true)),
            (
                "hy_v4_next_dfly.rope_layout",
                KvVal::Str("norm_adjacent".into()),
            ),
            ("hy_v4_next_dfly.block_count", KvVal::U32(1)),
            (
                "hy_v4_next_dfly.block_size",
                KvVal::U32(dfly_block_size as u32),
            ),
            ("hy_v4_next_dfly.context_length", KvVal::U32(4096)),
            ("hy_v4_next_dfly.embedding_length", KvVal::U32(h as u32)),
            (
                "hy_v4_next_dfly.feed_forward_length",
                KvVal::U32(inter_dense as u32),
            ),
            ("hy_v4_next_dfly.attention.causal", KvVal::Bool(true)),
            (
                "hy_v4_next_dfly.attention.head_count",
                KvVal::U32(dsa_heads as u32),
            ),
            ("hy_v4_next_dfly.attention.head_count_kv", KvVal::U32(1)),
            (
                "hy_v4_next_dfly.attention.q_lora_rank",
                KvVal::U32(q_lora as u32),
            ),
            (
                "hy_v4_next_dfly.attention.kv_lora_rank",
                KvVal::U32(kv_lora as u32),
            ),
            (
                "hy_v4_next_dfly.attention.key_length",
                KvVal::U32((kv_lora + qk_rope) as u32),
            ),
            (
                "hy_v4_next_dfly.attention.value_length",
                KvVal::U32(kv_lora as u32),
            ),
            (
                "hy_v4_next_dfly.attention.key_length_mla",
                KvVal::U32(qk_dim as u32),
            ),
            (
                "hy_v4_next_dfly.attention.value_length_mla",
                KvVal::U32(v_dim as u32),
            ),
            (
                "hy_v4_next_dfly.attention.layer_norm_rms_epsilon",
                KvVal::F32(1e-5),
            ),
            (
                "hy_v4_next_dfly.rope.dimension_count",
                KvVal::U32(qk_rope as u32),
            ),
            ("hy_v4_next_dfly.rope.freq_base", KvVal::F32(10_000_000.0)),
            (
                "hy_v4_next_dfly.source_mrope_sections",
                KvVal::ArrI32(vec![12, 10, 10]),
            ),
            ("hy_v4_next_dfly.target_kv_layers", KvVal::ArrI32(vec![2])),
            (
                "hy_v4_next_dfly.target_index_layers",
                KvVal::ArrI32(vec![2]),
            ),
            (
                "hy_v4_next_dfly.target_index_top_k",
                KvVal::U32(idx_topk as u32),
            ),
            ("hy_v4_next_dfly.target_layer_ids", KvVal::ArrI32(vec![-1])),
            ("tokenizer.ggml.mask_token_id", KvVal::U32(mask_id)),
            ("tokenizer.ggml.tokens", KvVal::ArrStr(tokens)),
        ],
        &dfly_tensors,
    );

    (backbone_path, engram_path, mmproj_path, dfly_path)
}

#[cfg(feature = "device-tests")]
#[test]
fn hy4_flash_gguf_engram_mmproj_dfly21_and_cold_tier_isolation() {
    let dir = TempDir::new("hy4_gguf");
    let bad_dir = TempDir::new("hy4_gguf_bad_dfly");
    let cold_dir = TempDir::new("hy4_cold");

    let (backbone_path, _engram_path, _mmproj_path, dfly_path) =
        write_synthetic_hy4_flash_suite(dir.path(), 2);
    let (_bad_bb, _bad_eng, _bad_mm, bad_dfly_path) =
        write_synthetic_hy4_flash_suite(bad_dir.path(), 3);

    let prompt = long_cold_prompt("hy4flash");
    let opts_no_spec = EngineOpenOptions::default()
        .with_disable_speculative(true)
        .with_expert_residency(ExpertResidencyPolicy::ForceResident);
    let opts_spec = EngineOpenOptions::default()
        .with_disable_speculative(false)
        .with_expert_residency(ExpertResidencyPolicy::ForceResident);

    // 1. Baseline (--no-speculative) + Cold Tier population + multimodal image check.
    let mut cfg_base = base_engine_config(3072);
    cfg_base.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "hy4-gguf-iso"));
    let eng_base = Engine::open_with_options(
        &backbone_path,
        cfg_base.clone(),
        engine::DecodeMlp::default(),
        opts_no_spec,
    )
    .expect("open hy_v4_flash GGUF baseline");
    let (base_text, cached_miss) =
        run_greedy(&eng_base, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(cached_miss, 0);

    // Verify multimodal `mmproj` image path works through `Engine`.
    let img_req = make_image_request("describe");
    let (_img_text, _) = run_greedy(&eng_base, img_req, 3);
    eng_base.shutdown();

    // 2. Replay identical config -> Cold Tier HIT!
    let eng_replay = Engine::open_with_options(
        &backbone_path,
        cfg_base,
        engine::DecodeMlp::default(),
        opts_no_spec,
    )
    .expect("reopen hy_v4_flash GGUF");
    let (replay_text, cached_hit) =
        run_greedy(&eng_replay, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(replay_text, base_text);
    assert!(
        cached_hit > 0,
        "identical hy_v4_flash GGUF config must hit Cold Tier"
    );
    eng_replay.shutdown();

    // 3. Switch `--no-vision` against same Cold Tier root -> Cold Tier MISS!
    let mut cfg_no_vis = base_engine_config(3072);
    cfg_no_vis.disable_vision = true;
    cfg_no_vis.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "hy4-gguf-iso"));
    let eng_no_vis = Engine::open_with_options(
        &backbone_path,
        cfg_no_vis,
        engine::DecodeMlp::default(),
        opts_no_spec,
    )
    .expect("open hy_v4_flash GGUF --no-vision");
    let (_, cached_no_vis) = run_greedy(&eng_no_vis, GenerationRequest::from_prompt(&prompt), 4);
    assert_eq!(
        cached_no_vis, 0,
        "toggling --no-vision on hy_v4_flash GGUF must isolate Cold Tier namespace"
    );
    eng_no_vis.shutdown();

    // 4. Auto-discovered `DFly2.1` GGUF produces greedy tokens identical to baseline!
    let short_prompt = "The quick brown fox jumps over the lazy dog.";
    let eng_short_base = Engine::open_with_options(
        &backbone_path,
        base_engine_config(512),
        engine::DecodeMlp::default(),
        opts_no_spec,
    )
    .expect("open hy_v4_flash baseline for dfly parity");
    let (short_base_text, _) = run_greedy(
        &eng_short_base,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    eng_short_base.shutdown();

    let eng_auto_dfly = Engine::open_with_options(
        &backbone_path,
        base_engine_config(512),
        engine::DecodeMlp::default(),
        opts_spec,
    )
    .expect("open hy_v4_flash GGUF with auto-discovered DFly2.1");
    let (auto_dfly_text, _) = run_greedy(
        &eng_auto_dfly,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    assert_eq!(
        auto_dfly_text, short_base_text,
        "auto-discovered DFly2.1 GGUF must match baseline greedy decode"
    );
    eng_auto_dfly.shutdown();

    // 5. Explicit `--speculative <valid dfly.gguf>` (`fail_open: false`) succeeds and matches!
    let mut cfg_explicit_ok = base_engine_config(512);
    let mut sc_ok = SpeculativeConfig::new(&dfly_path);
    sc_ok.enablement = Enablement::Forced;
    sc_ok.fail_open = false;
    cfg_explicit_ok.speculative = Some(sc_ok);
    let eng_explicit_ok = Engine::open_with_options(
        &backbone_path,
        cfg_explicit_ok,
        engine::DecodeMlp::default(),
        opts_spec,
    )
    .expect("explicit valid DFly2.1 GGUF must load");
    let (explicit_dfly_text, _) = run_greedy(
        &eng_explicit_ok,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    assert_eq!(explicit_dfly_text, short_base_text);
    eng_explicit_ok.shutdown();

    // 6. Explicit `--speculative <schema_version=3 dfly.gguf>` (`fail_open: false`) MUST fail closed!
    let mut cfg_explicit_bad = base_engine_config(512);
    let mut sc_bad = SpeculativeConfig::new(&bad_dfly_path);
    sc_bad.enablement = Enablement::Forced;
    sc_bad.fail_open = false;
    cfg_explicit_bad.speculative = Some(sc_bad);
    let err = Engine::open_with_options(
        &backbone_path,
        cfg_explicit_bad,
        engine::DecodeMlp::default(),
        opts_spec,
    )
    .expect_err("explicit incompatible DFly2.1 GGUF must fail closed");
    assert!(
        matches!(err, EngineError::Model(_) | EngineError::InvalidConfig(_)),
        "expected fail-closed error for bad DFly2.1, got {err:?}"
    );

    // 7. Auto-discovery (`fail_open: true`) on `schema_version=3` MUST fail open to baseline!
    let eng_bad_auto = Engine::open_with_options(
        &_bad_bb,
        base_engine_config(512),
        engine::DecodeMlp::default(),
        opts_spec,
    )
    .expect("auto-discovered incompatible DFly2.1 GGUF must fail open cleanly");
    let (bad_auto_text, _) = run_greedy(
        &eng_bad_auto,
        GenerationRequest::from_prompt(short_prompt),
        4,
    );
    assert!(!bad_auto_text.is_empty());
    eng_bad_auto.shutdown();
}

// ===========================================================================
// Test 4: `nemochonk` GGUF + Lazy `pixtral` `mmproj` + Hybrid `DFlash2`
// ===========================================================================

#[cfg(feature = "device-tests")]
fn write_synthetic_nemochonk_suite(dir: &Path) -> (PathBuf, PathBuf) {
    let mut rng = Rng::new(0x5EED_C0DE_0007);
    let hidden = 256usize;
    let vocab = 512usize;
    let streams = 3usize;
    let layers = 4usize;
    let attn_heads = 2usize;
    let kv_heads = 1usize;
    let head_dim = 256usize;
    let idx_heads = 4usize;
    let idx_hd = 128usize;
    let idx_topk = 8usize;
    let gdp_heads = 2usize;
    let gdp_dk = 128usize;
    let gdp_dv = 64usize;
    let gdp_steps = 3usize;
    let conv_k = 4usize;
    let inter = 256usize;
    let moe_lat = 256usize;
    let moe_inter = 256usize;
    let experts = 4usize;
    let top_k = 2usize;

    let mut tokens = Vec::with_capacity(vocab);
    let mut token_types = Vec::with_capacity(vocab);
    let specials = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[THINK]",
        "[IMG]",
        "<pad>",
        "[IMG_BREAK]",
        "[IMG_END]",
        "[/THINK]",
    ];
    for (i, s) in specials.iter().enumerate() {
        tokens.push((*s).to_string());
        token_types.push(if i == 0 { 2 } else { 3 });
    }
    let b2c = gpt2_byte_to_char();
    for b in 0u8..=255u8 {
        if tokens.len() >= vocab {
            break;
        }
        let s = b2c[b as usize].to_string();
        if !tokens.contains(&s) {
            tokens.push(s);
            token_types.push(1);
        }
    }
    while tokens.len() < vocab {
        let idx = tokens.len();
        tokens.push(format!("tok_{idx}"));
        token_types.push(1);
    }

    let chat_tpl = r#"{{- bos_token -}}{%- for message in messages -%}{%- if message.role == 'user' -%}[INST]{%- if message.content is string -%}{{ message.content }}{%- else -%}{%- for part in message.content -%}{% if part.type == 'image' %}[IMG]{% else %}{{ part.text }}{% endif %}{%- endfor -%}{%- endif -%}[/INST]{%- endif -%}{%- endfor -%}"#;

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![hidden as u64, vocab as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(vocab, hidden, 0.08),
        },
        TensorDef {
            name: "hc_head_read.weight".into(),
            dims: vec![streams as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.35, 0.45, 0.20]),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![hidden as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(hidden, 1.0, 0.15),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![hidden as u64, vocab as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(vocab, hidden, 0.06),
        },
    ];

    let q_dim_gdp = gdp_heads * gdp_dk;
    let k_dim_gdp = gdp_heads * gdp_steps * gdp_dk;
    let v_dim_gdp = gdp_heads * gdp_steps * gdp_dv;
    let gate_dim_gdp = gdp_heads * gdp_dv;
    let beta_dim_gdp = gdp_heads * gdp_steps;
    let conv_ch = q_dim_gdp + k_dim_gdp + v_dim_gdp;
    let full_q_dim = attn_heads * head_dim;
    let full_kv_dim = kv_heads * head_dim;

    for l in 0..layers {
        let p = format!("blk.{l}.");
        tensors.push(TensorDef {
            name: format!("{p}attn_norm.weight"),
            dims: vec![hidden as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(hidden, 1.0, 0.15),
        });
        tensors.push(TensorDef {
            name: format!("{p}hc_attn_read.weight"),
            dims: vec![streams as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.25, 0.55, 0.20]),
        });
        tensors.push(TensorDef {
            name: format!("{p}hc_attn_write.weight"),
            dims: vec![streams as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.3, 0.6, 0.4]),
        });
        tensors.push(TensorDef {
            name: format!("{p}hc_attn_mix.weight"),
            dims: vec![streams as u64, streams as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&[0.92, 0.0, 0.0, 0.0, 0.88, 0.0, 0.0, 0.0, 0.95]),
        });
        if l != 2 {
            tensors.push(TensorDef {
                name: format!("{p}attn_q.weight"),
                dims: vec![hidden as u64, q_dim_gdp as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(q_dim_gdp, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}attn_k.weight"),
                dims: vec![hidden as u64, k_dim_gdp as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(k_dim_gdp, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}attn_v.weight"),
                dims: vec![hidden as u64, v_dim_gdp as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(v_dim_gdp, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}attn_gate.weight"),
                dims: vec![hidden as u64, gate_dim_gdp as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(gate_dim_gdp, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}attn_output.weight"),
                dims: vec![gate_dim_gdp as u64, hidden as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(hidden, gate_dim_gdp, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}ssm_alpha.weight"),
                dims: vec![hidden as u64, gdp_heads as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(gdp_heads, hidden, 0.05),
            });
            tensors.push(TensorDef {
                name: format!("{p}ssm_beta.weight"),
                dims: vec![hidden as u64, beta_dim_gdp as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(beta_dim_gdp, hidden, 0.05),
            });
            tensors.push(TensorDef {
                name: format!("{p}ssm_conv1d.weight"),
                dims: vec![conv_k as u64, conv_ch as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(conv_ch * conv_k, 0.0, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("{p}ssm_a.weight"),
                dims: vec![gdp_heads as u64],
                ggml_type_u32: GGML_F32,
                data: f32_slice_bytes(&[-0.45, -0.72]),
            });
            tensors.push(TensorDef {
                name: format!("{p}ssm_dt.bias"),
                dims: vec![gdp_heads as u64],
                ggml_type_u32: GGML_F32,
                data: f32_slice_bytes(&[0.12, -0.08]),
            });
            tensors.push(TensorDef {
                name: format!("{p}ssm_norm.weight"),
                dims: vec![gate_dim_gdp as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(gate_dim_gdp, 1.0, 0.1),
            });
        } else {
            tensors.push(TensorDef {
                name: format!("{p}attn_q.weight"),
                dims: vec![hidden as u64, full_q_dim as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(full_q_dim, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}attn_k.weight"),
                dims: vec![hidden as u64, full_kv_dim as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(full_kv_dim, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}attn_v.weight"),
                dims: vec![hidden as u64, full_kv_dim as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(full_kv_dim, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}attn_output.weight"),
                dims: vec![full_q_dim as u64, hidden as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(hidden, full_q_dim, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}indexer.q_norm.weight"),
                dims: vec![hidden as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(hidden, 1.0, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("{p}indexer.q_norm.bias"),
                dims: vec![hidden as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(hidden, 0.0, 0.02),
            });
            tensors.push(TensorDef {
                name: format!("{p}indexer.k_norm.weight"),
                dims: vec![idx_hd as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(idx_hd, 1.0, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("{p}indexer.k_norm.bias"),
                dims: vec![idx_hd as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(idx_hd, 0.0, 0.02),
            });
            tensors.push(TensorDef {
                name: format!("{p}indexer.attn_q_b.weight"),
                dims: vec![hidden as u64, (idx_heads * idx_hd) as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(idx_heads * idx_hd, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}indexer.attn_k.weight"),
                dims: vec![hidden as u64, idx_hd as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(idx_hd, hidden, 0.06),
            });
            tensors.push(TensorDef {
                name: format!("{p}indexer.proj.weight"),
                dims: vec![hidden as u64, idx_heads as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(idx_heads, hidden, 0.08),
            });
        }
        match l {
            0 => {
                tensors.push(TensorDef {
                    name: format!("{p}ffn_norm.weight"),
                    dims: vec![hidden as u64],
                    ggml_type_u32: GGML_F32,
                    data: rng.f32_bytes(hidden, 1.0, 0.1),
                });
                tensors.push(TensorDef {
                    name: format!("{p}hc_ffn_read.weight"),
                    dims: vec![streams as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.3, 0.4, 0.3]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}hc_ffn_write.weight"),
                    dims: vec![streams as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.4, 0.5, 0.35]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}hc_ffn_mix.weight"),
                    dims: vec![streams as u64, streams as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.9, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_up.weight"),
                    dims: vec![hidden as u64, inter as u64],
                    ggml_type_u32: GGML_Q8_0,
                    data: rng.q8_0_bytes(inter, hidden, 0.06),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_down.weight"),
                    dims: vec![inter as u64, hidden as u64],
                    ggml_type_u32: GGML_Q8_0,
                    data: rng.q8_0_bytes(hidden, inter, 0.06),
                });
            }
            1 => {}
            2 | 3 => {
                tensors.push(TensorDef {
                    name: format!("{p}ffn_norm.weight"),
                    dims: vec![hidden as u64],
                    ggml_type_u32: GGML_F32,
                    data: rng.f32_bytes(hidden, 1.0, 0.1),
                });
                tensors.push(TensorDef {
                    name: format!("{p}hc_ffn_read.weight"),
                    dims: vec![streams as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.3, 0.4, 0.3]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}hc_ffn_write.weight"),
                    dims: vec![streams as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.45, 0.35, 0.55]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}hc_ffn_mix.weight"),
                    dims: vec![streams as u64, streams as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.91, 0.0, 0.0, 0.0, 0.89, 0.0, 0.0, 0.0, 0.93]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}hc_moe_read.weight"),
                    dims: vec![streams as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.5, 0.3, 0.2]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_pre_exp_norm.weight"),
                    dims: vec![hidden as u64],
                    ggml_type_u32: GGML_F32,
                    data: rng.f32_bytes(hidden, 1.0, 0.1),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_gate_inp.weight"),
                    dims: vec![hidden as u64, experts as u64],
                    ggml_type_u32: GGML_Q8_0,
                    data: rng.q8_0_bytes(experts, hidden, 0.12),
                });
                tensors.push(TensorDef {
                    name: format!("{p}exp_probs_b.bias"),
                    dims: vec![experts as u64],
                    ggml_type_u32: GGML_F32,
                    data: f32_slice_bytes(&[0.02, -0.01, 0.03, -0.02]),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_latent_down.weight"),
                    dims: vec![hidden as u64, moe_lat as u64],
                    ggml_type_u32: GGML_Q8_0,
                    data: rng.q8_0_bytes(moe_lat, hidden, 0.06),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_routed_norm.weight"),
                    dims: vec![moe_lat as u64],
                    ggml_type_u32: GGML_F32,
                    data: rng.f32_bytes(moe_lat, 1.0, 0.1),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_latent_up.weight"),
                    dims: vec![moe_lat as u64, hidden as u64],
                    ggml_type_u32: GGML_Q8_0,
                    data: rng.q8_0_bytes(hidden, moe_lat, 0.06),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_up_shexp.weight"),
                    dims: vec![hidden as u64, moe_inter as u64],
                    ggml_type_u32: GGML_Q8_0,
                    data: rng.q8_0_bytes(moe_inter, hidden, 0.05),
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_down_shexp.weight"),
                    dims: vec![moe_inter as u64, hidden as u64],
                    ggml_type_u32: GGML_Q8_0,
                    data: rng.q8_0_bytes(hidden, moe_inter, 0.05),
                });
                let (up_ty, up_bytes, dn_ty, dn_bytes) = if l == 2 {
                    (
                        GGML_IQ3_S,
                        rng.iq3_s_bytes(experts * moe_inter, moe_lat, 0.015),
                        GGML_IQ3_XXS,
                        rng.iq3_xxs_bytes(experts * moe_lat, moe_inter, 0.015),
                    )
                } else {
                    (
                        GGML_IQ2_S,
                        rng.iq2_s_bytes(experts * moe_inter, moe_lat, 0.015),
                        GGML_IQ2_S,
                        rng.iq2_s_bytes(experts * moe_lat, moe_inter, 0.015),
                    )
                };
                tensors.push(TensorDef {
                    name: format!("{p}ffn_up_exps.weight"),
                    dims: vec![moe_lat as u64, moe_inter as u64, experts as u64],
                    ggml_type_u32: up_ty,
                    data: up_bytes,
                });
                tensors.push(TensorDef {
                    name: format!("{p}ffn_down_exps.weight"),
                    dims: vec![moe_inter as u64, moe_lat as u64, experts as u64],
                    ggml_type_u32: dn_ty,
                    data: dn_bytes,
                });
            }
            _ => unreachable!(),
        }
    }

    let backbone_path = dir.join("NemoChonk-Nano-95B-IQ3_XXS.gguf");
    write_gguf(
        &backbone_path,
        &[
            ("general.architecture", KvVal::Str("nemochonk".into())),
            ("general.name", KvVal::Str("NemoChonk-T10-Mini".into())),
            ("nemochonk.context_length", KvVal::U32(4096)),
            ("nemochonk.embedding_length", KvVal::U32(hidden as u32)),
            ("nemochonk.block_count", KvVal::U32(layers as u32)),
            ("nemochonk.num_residual_streams", KvVal::U32(streams as u32)),
            (
                "nemochonk.attention.head_count",
                KvVal::U32(attn_heads as u32),
            ),
            (
                "nemochonk.attention.head_count_kv",
                KvVal::ArrU32(vec![0, 0, kv_heads as u32, 0]),
            ),
            (
                "nemochonk.attention.key_length",
                KvVal::U32(head_dim as u32),
            ),
            (
                "nemochonk.attention.value_length",
                KvVal::U32(head_dim as u32),
            ),
            (
                "nemochonk.attention.layer_norm_rms_epsilon",
                KvVal::F32(1e-5),
            ),
            ("nemochonk.rope.freq_base", KvVal::F32(1_000_000.0)),
            ("nemochonk.rope.dimension_count", KvVal::U32(0)),
            (
                "nemochonk.attention.index_topk",
                KvVal::U32(idx_topk as u32),
            ),
            (
                "nemochonk.attention.index_n_heads",
                KvVal::U32(idx_heads as u32),
            ),
            (
                "nemochonk.attention.index_head_dim",
                KvVal::U32(idx_hd as u32),
            ),
            ("nemochonk.attention.indexer_norm_eps", KvVal::F32(1e-6)),
            ("nemochonk.ssm.conv_kernel", KvVal::U32(conv_k as u32)),
            ("nemochonk.ssm.state_size", KvVal::U32(gdp_dk as u32)),
            ("nemochonk.ssm.group_count", KvVal::U32(gdp_heads as u32)),
            ("nemochonk.ssm.time_step_rank", KvVal::U32(gdp_heads as u32)),
            (
                "nemochonk.ssm.inner_size",
                KvVal::U32((gdp_heads * gdp_dv) as u32),
            ),
            (
                "nemochonk.feed_forward_length",
                KvVal::ArrU32(vec![inter as u32, 0, 0, 0]),
            ),
            ("nemochonk.expert_count", KvVal::U32(experts as u32)),
            ("nemochonk.expert_used_count", KvVal::U32(top_k as u32)),
            ("nemochonk.moe_latent_size", KvVal::U32(moe_lat as u32)),
            (
                "nemochonk.expert_feed_forward_length",
                KvVal::ArrU32(vec![0, 0, moe_inter as u32, moe_inter as u32]),
            ),
            ("nemochonk.expert_shared_count", KvVal::U32(1)),
            ("nemochonk.expert_weights_scale", KvVal::F32(3.16)),
            ("nemochonk.expert_weights_norm", KvVal::Bool(true)),
            ("nemochonk.activation_tanh_clamp_scale", KvVal::F32(16.0)),
            ("nemochonk.leading_dense_block_count", KvVal::U32(1)),
            ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
            ("tokenizer.ggml.pre", KvVal::Str("tekken-num3".into())),
            ("tokenizer.ggml.tokens", KvVal::ArrStr(tokens)),
            ("tokenizer.ggml.token_type", KvVal::ArrI32(token_types)),
            ("tokenizer.ggml.merges", KvVal::ArrStr(Vec::new())),
            ("tokenizer.ggml.bos_token_id", KvVal::U32(1)),
            ("tokenizer.ggml.eos_token_id", KvVal::U32(2)),
            ("tokenizer.ggml.padding_token_id", KvVal::U32(11)),
            ("tokenizer.chat_template", KvVal::Str(chat_tpl.into())),
        ],
        &tensors,
    );

    // Lazy `pixtral` `mmproj` (`BF16` + `F32` `mm.patch_merger.weight`).
    let vit_h = 128usize;
    let vit_ffn = 256usize;
    let vit_heads = 2usize;
    let vit_patch = 16usize;
    let vit_merge = 2usize;
    let vit_layers = 2usize;
    let mut mm_tensors = vec![
        TensorDef {
            name: "v.patch_embd.weight".into(),
            dims: vec![vit_patch as u64, vit_patch as u64, 3, vit_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vit_h * 3 * vit_patch * vit_patch, 0.0, 0.04),
        },
        TensorDef {
            name: "v.pre_ln.weight".into(),
            dims: vec![vit_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vit_h, 0.03, 0.002),
        },
    ];
    for l in 0..vit_layers {
        let p = format!("v.blk.{l}.");
        mm_tensors.push(TensorDef {
            name: format!("{p}ln1.weight"),
            dims: vec![vit_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vit_h, if l == 1 { 0.02 } else { 1.05 }, 0.003),
        });
        mm_tensors.push(TensorDef {
            name: format!("{p}ln2.weight"),
            dims: vec![vit_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vit_h, 0.95, 0.08),
        });
        for proj in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            mm_tensors.push(TensorDef {
                name: format!("{p}{proj}.weight"),
                dims: vec![vit_h as u64, vit_h as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(vit_h * vit_h, 0.08),
            });
        }
        mm_tensors.push(TensorDef {
            name: format!("{p}ffn_gate.weight"),
            dims: vec![vit_h as u64, vit_ffn as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(vit_ffn * vit_h, 0.06),
        });
        mm_tensors.push(TensorDef {
            name: format!("{p}ffn_up.weight"),
            dims: vec![vit_h as u64, vit_ffn as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(vit_ffn * vit_h, 0.06),
        });
        mm_tensors.push(TensorDef {
            name: format!("{p}ffn_down.weight"),
            dims: vec![vit_ffn as u64, vit_h as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(vit_h * vit_ffn, 0.06),
        });
    }
    mm_tensors.extend([
        TensorDef {
            name: "mm.input_norm.weight".into(),
            dims: vec![vit_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vit_h, 0.85, 0.08),
        },
        TensorDef {
            name: "mm.patch_merger.weight".into(),
            dims: vec![(vit_h * vit_merge * vit_merge) as u64, vit_h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vit_h * vit_h * vit_merge * vit_merge, 0.0, 0.06),
        },
        TensorDef {
            name: "mm.1.weight".into(),
            dims: vec![vit_h as u64, hidden as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(hidden * vit_h, 0.06),
        },
        TensorDef {
            name: "mm.2.weight".into(),
            dims: vec![hidden as u64, hidden as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(hidden * hidden, 0.06),
        },
    ]);
    let mmproj_path = dir.join("mmproj-NemoChonk-Nano-95B-BF16.gguf");
    write_gguf(
        &mmproj_path,
        &[
            ("general.architecture", KvVal::Str("clip".into())),
            ("general.type", KvVal::Str("mmproj".into())),
            ("clip.has_vision_encoder", KvVal::Bool(true)),
            ("clip.use_silu", KvVal::Bool(true)),
            ("clip.projector_type", KvVal::Str("pixtral".into())),
            ("clip.vision.embedding_length", KvVal::U32(vit_h as u32)),
            (
                "clip.vision.feed_forward_length",
                KvVal::U32(vit_ffn as u32),
            ),
            ("clip.vision.block_count", KvVal::U32(vit_layers as u32)),
            (
                "clip.vision.attention.head_count",
                KvVal::U32(vit_heads as u32),
            ),
            ("clip.vision.patch_size", KvVal::U32(vit_patch as u32)),
            ("clip.vision.image_size", KvVal::U32(64)),
            ("clip.vision.projection_dim", KvVal::U32(hidden as u32)),
            (
                "clip.vision.spatial_merge_size",
                KvVal::U32(vit_merge as u32),
            ),
            ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-5)),
            (
                "clip.vision.image_mean",
                KvVal::ArrF32(vec![0.48145466, 0.4578275, 0.40821073]),
            ),
            (
                "clip.vision.image_std",
                KvVal::ArrF32(vec![0.268_629_55, 0.261_302_6, 0.275_777_1]),
            ),
        ],
        &mm_tensors,
    );
    (backbone_path, mmproj_path)
}

#[cfg(feature = "device-tests")]
#[test]
fn nemochonk_gguf_lazy_pixtral_mmproj_hybrid_dflash2_and_cold_tier_isolation() {
    let dir = TempDir::new("nemochonk_gguf");
    let cold_dir = TempDir::new("nemochonk_cold");
    let drafter_dir = TempDir::new("nemochonk_dflash2");
    let bad_drafter_dir = TempDir::new("nemochonk_dflash2_bad");

    let (backbone_path, _mmproj_path) = write_synthetic_nemochonk_suite(dir.path());
    write_synthetic_dflash2_drafter(
        drafter_dir.path(),
        &SyntheticDflash2Spec {
            hidden_size: 256,
            vocab_size: 512,
            num_target_layers: 4,
            target_layer_ids: &[0, 1, 2, 3],
            tap_mode: "block_readout",
            mask_token_id: 11,
            seed: 0xDF20_0001,
        },
    );
    // Incompatible vocab_size (off-by-one = 513).
    write_synthetic_dflash2_drafter(
        bad_drafter_dir.path(),
        &SyntheticDflash2Spec {
            hidden_size: 256,
            vocab_size: 513,
            num_target_layers: 4,
            target_layer_ids: &[0, 1, 2, 3],
            tap_mode: "block_readout",
            mask_token_id: 11,
            seed: 0xDF20_0002,
        },
    );

    let prompt = long_cold_prompt("nemochonk tekken num3 1234567890");
    let opts_resident =
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident);

    // 1. Baseline FullResident + Cold Tier populate + lazy Pixtral image check.
    let mut cfg_base = base_engine_config(3072);
    cfg_base.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "nemochonk-iso"));
    let eng_base = Engine::open_with_options(
        &backbone_path,
        cfg_base.clone(),
        engine::DecodeMlp::default(),
        opts_resident,
    )
    .expect("open nemochonk GGUF baseline");
    let (base_text, cached_miss) =
        run_greedy(&eng_base, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(cached_miss, 0);

    // Trigger lazy `pixtral` `mmproj` on multimodal image request!
    let img_req = make_image_request("see");
    let (_img_text, _) = run_greedy(&eng_base, img_req, 3);
    eng_base.shutdown();

    // 2. Replay identical config -> Cold Tier HIT!
    let eng_replay = Engine::open_with_options(
        &backbone_path,
        cfg_base,
        engine::DecodeMlp::default(),
        opts_resident,
    )
    .expect("reopen nemochonk GGUF");
    let (replay_text, cached_hit) =
        run_greedy(&eng_replay, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(replay_text, base_text);
    assert!(
        cached_hit > 0,
        "identical nemochonk GGUF config must hit Cold Tier"
    );
    eng_replay.shutdown();

    // 3. Switch `--no-vision` against same Cold Tier root -> Cold Tier MISS!
    let mut cfg_no_vis = base_engine_config(3072);
    cfg_no_vis.disable_vision = true;
    cfg_no_vis.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "nemochonk-iso"));
    let eng_no_vis = Engine::open_with_options(
        &backbone_path,
        cfg_no_vis,
        engine::DecodeMlp::default(),
        opts_resident,
    )
    .expect("open nemochonk GGUF --no-vision");
    let (_, cached_no_vis) = run_greedy(&eng_no_vis, GenerationRequest::from_prompt(&prompt), 4);
    assert_eq!(
        cached_no_vis, 0,
        "toggling --no-vision on nemochonk GGUF must miss Cold Tier"
    );
    eng_no_vis.shutdown();

    // 4. 2-matrix `SingleRaw` Streamed MoE (`CappedBytes`) matches FullResident greedy decode!
    let short_prompt = "nemochonk tekken num3 1234567890 alpha beta";
    let eng_short_base = Engine::open_with_options(
        &backbone_path,
        base_engine_config(512),
        engine::DecodeMlp::default(),
        opts_resident,
    )
    .expect("open nemochonk FullResident short baseline");
    let (short_base_text, _) = run_greedy(
        &eng_short_base,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    eng_short_base.shutdown();

    let opts_streamed = EngineOpenOptions::default()
        .with_expert_residency(ExpertResidencyPolicy::CappedBytes(512 * 1024));
    let eng_streamed = Engine::open_with_options(
        &backbone_path,
        base_engine_config(512),
        engine::DecodeMlp::default(),
        opts_streamed,
    )
    .expect("open nemochonk GGUF with SingleRaw streamed MoE");
    let (streamed_text, _) = run_greedy(
        &eng_streamed,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    assert_eq!(
        streamed_text, short_base_text,
        "streamed SingleRaw MoE must match FullResident greedy tokens"
    );
    eng_streamed.shutdown();

    // 5. Hybrid SafeTensors `DFlash2` (`block_readout`) on `nemochonk` GGUF -> lossless argmax!
    let mut cfg_spec = base_engine_config(512);
    let mut sc = SpeculativeConfig::new(drafter_dir.path());
    sc.enablement = Enablement::Forced;
    sc.fail_open = false;
    cfg_spec.speculative = Some(sc);
    let eng_spec = Engine::open_with_options(
        &backbone_path,
        cfg_spec,
        engine::DecodeMlp::default(),
        opts_resident,
    )
    .expect("open nemochonk GGUF with hybrid SafeTensors DFlash2");
    let (spec_text, _) = run_greedy(&eng_spec, GenerationRequest::from_prompt(short_prompt), 6);
    assert_eq!(
        spec_text, short_base_text,
        "hybrid nemochonk GGUF + SafeTensors DFlash2 must match baseline greedy tokens"
    );
    eng_spec.shutdown();

    // 6. Explicit `--speculative` with incompatible drafter MUST fail closed!
    let mut cfg_bad_explicit = base_engine_config(512);
    let mut sc_bad = SpeculativeConfig::new(bad_drafter_dir.path());
    sc_bad.enablement = Enablement::Forced;
    sc_bad.fail_open = false;
    cfg_bad_explicit.speculative = Some(sc_bad);
    let err = Engine::open_with_options(
        &backbone_path,
        cfg_bad_explicit,
        engine::DecodeMlp::default(),
        opts_resident,
    )
    .expect_err("explicit incompatible DFlash2 on nemochonk GGUF must fail closed");
    assert!(matches!(err, EngineError::Model(_)));

    // 7. Auto-discovery (`fail_open: true`) with incompatible drafter MUST fail open!
    let mut cfg_bad_auto = base_engine_config(512);
    let mut sc_auto = SpeculativeConfig::new(bad_drafter_dir.path());
    sc_auto.enablement = Enablement::Forced;
    sc_auto.fail_open = true;
    cfg_bad_auto.speculative = Some(sc_auto);
    let eng_fail_open = Engine::open_with_options(
        &backbone_path,
        cfg_bad_auto,
        engine::DecodeMlp::default(),
        opts_resident,
    )
    .expect("fail_open=true incompatible DFlash2 on nemochonk GGUF must fail open");
    let (fallback_text, _) = run_greedy(
        &eng_fail_open,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    assert_eq!(fallback_text, short_base_text);
    eng_fail_open.shutdown();
}

// ===========================================================================
// Test 5: `muse-glimmer` GGUF + `mmproj` Vision/Video + Hybrid `DFlash2`
// ===========================================================================

#[cfg(feature = "device-tests")]
fn write_synthetic_muse_glimmer_suite(dir: &Path) -> (PathBuf, PathBuf) {
    let mut rng = Rng::new(0x0015_611A_2026);
    let h = 512usize;
    let inter = 512usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let num_layers = 4usize;

    let b2c = gpt2_byte_to_char();
    let mut tokens: Vec<String> = (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
    let mut token_types: Vec<i32> = vec![1; 256];
    let specials = [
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
        "<|pad|>",
    ];
    for sp in specials {
        tokens.push(sp.to_string());
        token_types.push(3);
    }
    let vocab = tokens.len(); // 272
    let bos_id = 256u32;
    let eos_id = 257u32;
    let eot_id = 261u32;

    let chat_tpl = "{%- if add_generation_prompt -%}<|begin_of_text|><|header_start|>user<|header_end|>\n{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}<|patch|>{% elif p.type == 'video' %}<|video|>{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}<|eot|><|header_start|>assistant<|header_end|>\n{%- generation -%}{%- endgeneration -%}{%- endif -%}";

    let output_norm: Vec<f32> = (0..h)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
            sign * (2.977 + ((i % 13) as f32 - 6.0) * 0.25) - 0.0112
        })
        .collect();

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: GGML_Q8_0,
            data: rng.q8_0_bytes(vocab, h, 0.20),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![h as u64, vocab as u64],
            ggml_type_u32: GGML_IQ4_XS,
            data: rng.iq4_xs_bytes(vocab, h, 0.004),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&output_norm),
        },
    ];

    for i in 0..num_layers {
        tensors.push(TensorDef {
            name: format!("blk.{i}.attn_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.0, 0.12),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.post_attention_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.0, 0.12),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.ffn_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.0, 0.12),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.post_ffw_norm.weight"),
            dims: vec![h as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(h, 1.0, 0.12),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.attn_q_norm.weight"),
            dims: vec![hd as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&vec![3.87f32; hd]),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.attn_k_norm.weight"),
            dims: vec![hd as u64],
            ggml_type_u32: GGML_F32,
            data: f32_slice_bytes(&vec![1.0f32; hd]),
        });
        for (suffix, out_f, in_f) in [
            ("attn_q.weight", q_dim, h),
            ("attn_k.weight", kv_dim, h),
            ("attn_v.weight", kv_dim, h),
            ("attn_gate.weight", q_dim, h),
            ("attn_output.weight", h, q_dim),
            ("ffn_gate.weight", inter, h),
            ("ffn_up.weight", inter, h),
            ("ffn_down.weight", h, inter),
        ] {
            tensors.push(TensorDef {
                name: format!("blk.{i}.{suffix}"),
                dims: vec![in_f as u64, out_f as u64],
                ggml_type_u32: GGML_Q8_0,
                data: rng.q8_0_bytes(out_f, in_f, 0.08),
            });
        }
    }

    let backbone_path = dir.join("Muse-Glimmer-1.5-30B-IQ3_XXS.gguf");
    write_gguf(
        &backbone_path,
        &[
            ("general.architecture", KvVal::Str("muse-glimmer".into())),
            ("general.name", KvVal::Str("Muse-Glimmer-T10-Mini".into())),
            ("muse-glimmer.block_count", KvVal::U32(num_layers as u32)),
            ("muse-glimmer.embedding_length", KvVal::U32(h as u32)),
            ("muse-glimmer.feed_forward_length", KvVal::U32(inter as u32)),
            (
                "muse-glimmer.attention.head_count",
                KvVal::U32(n_heads as u32),
            ),
            (
                "muse-glimmer.attention.head_count_kv",
                KvVal::U32(n_kv as u32),
            ),
            ("muse-glimmer.attention.key_length", KvVal::U32(hd as u32)),
            ("muse-glimmer.attention.value_length", KvVal::U32(hd as u32)),
            ("muse-glimmer.context_length", KvVal::U32(4096)),
            (
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                KvVal::F32(1e-5),
            ),
            (
                "muse-glimmer.attention.post_norm_rms_epsilon",
                KvVal::F32(1e-8),
            ),
            ("muse-glimmer.attention.sliding_window", KvVal::U32(16)),
            (
                "muse-glimmer.attention.sliding_window_pattern",
                KvVal::ArrBool(vec![true, true, true, false]),
            ),
            ("muse-glimmer.rope.freq_base", KvVal::F32(500_000.0)),
            ("muse-glimmer.rope.dimension_count", KvVal::U32(hd as u32)),
            ("muse-glimmer.logit_scale", KvVal::F32(0.196_116_13)),
            ("muse-glimmer.final_logit_softcapping", KvVal::F32(20.0)),
            ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
            ("tokenizer.ggml.pre", KvVal::Str("llama4".into())),
            ("tokenizer.ggml.tokens", KvVal::ArrStr(tokens)),
            ("tokenizer.ggml.token_type", KvVal::ArrI32(token_types)),
            ("tokenizer.ggml.merges", KvVal::ArrStr(Vec::new())),
            ("tokenizer.ggml.bos_token_id", KvVal::U32(bos_id)),
            ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
            ("tokenizer.ggml.eot_token_id", KvVal::U32(eot_id)),
            ("tokenizer.chat_template", KvVal::Str(chat_tpl.into())),
        ],
        &tensors,
    );

    // Companion `muse-glimmer-1.5` `mmproj` (`BF16`, split Conv3d `v.patch_embd.weight{.1}`).
    let dim = 192usize;
    let vis_inter = 256usize;
    let vis_heads = 2usize;
    let vis_layers = 2usize;
    let p = 14usize;
    let pos_side = 4usize;
    let spatial_merge = 2usize;
    let merged_dim = dim * spatial_merge * spatial_merge;
    let proj_dim = 256usize;
    let elems_per_frame = 3 * p * p;

    let mut mm_tensors = vec![
        TensorDef {
            name: "v.patch_embd.weight".into(),
            dims: vec![p as u64, p as u64, 3, dim as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(dim * elems_per_frame, 0.05, 0.08),
        },
        TensorDef {
            name: "v.patch_embd.weight.1".into(),
            dims: vec![p as u64, p as u64, 3, dim as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(dim * elems_per_frame, -0.05, 0.08),
        },
        TensorDef {
            name: "v.position_embd.weight".into(),
            dims: vec![dim as u64, (pos_side * pos_side) as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(pos_side * pos_side * dim, 0.0, 0.05),
        },
        TensorDef {
            name: "v.pre_ln.weight".into(),
            dims: vec![dim as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(dim, 1.0, 0.1),
        },
        TensorDef {
            name: "v.pre_ln.bias".into(),
            dims: vec![dim as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(dim, 0.0, 0.05),
        },
        TensorDef {
            name: "v.post_ln.weight".into(),
            dims: vec![dim as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(dim, 1.0, 0.1),
        },
        TensorDef {
            name: "v.post_ln.bias".into(),
            dims: vec![dim as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(dim, 0.0, 0.05),
        },
    ];
    for i in 0..vis_layers {
        let pf = format!("v.blk.{i}.");
        for ln in ["ln1", "ln2"] {
            mm_tensors.push(TensorDef {
                name: format!("{pf}{ln}.weight"),
                dims: vec![dim as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(dim, 1.0, 0.1),
            });
            mm_tensors.push(TensorDef {
                name: format!("{pf}{ln}.bias"),
                dims: vec![dim as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(dim, 0.0, 0.05),
            });
        }
        for proj in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            mm_tensors.push(TensorDef {
                name: format!("{pf}{proj}.weight"),
                dims: vec![dim as u64, dim as u64],
                ggml_type_u32: GGML_BF16,
                data: rng.bf16_bytes(dim * dim, 0.08),
            });
            mm_tensors.push(TensorDef {
                name: format!("{pf}{proj}.bias"),
                dims: vec![dim as u64],
                ggml_type_u32: GGML_F32,
                data: rng.f32_bytes(dim, 0.0, 0.04),
            });
        }
        mm_tensors.push(TensorDef {
            name: format!("{pf}ffn_up.weight"),
            dims: vec![dim as u64, vis_inter as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(vis_inter * dim, 0.08),
        });
        mm_tensors.push(TensorDef {
            name: format!("{pf}ffn_up.bias"),
            dims: vec![vis_inter as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(vis_inter, 0.0, 0.04),
        });
        mm_tensors.push(TensorDef {
            name: format!("{pf}ffn_down.weight"),
            dims: vec![vis_inter as u64, dim as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(dim * vis_inter, 0.08),
        });
        mm_tensors.push(TensorDef {
            name: format!("{pf}ffn_down.bias"),
            dims: vec![dim as u64],
            ggml_type_u32: GGML_F32,
            data: rng.f32_bytes(dim, 0.0, 0.04),
        });
    }
    mm_tensors.extend([
        TensorDef {
            name: "mm.0.weight".into(),
            dims: vec![merged_dim as u64, proj_dim as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(proj_dim * merged_dim, 0.06),
        },
        TensorDef {
            name: "mm.1.weight".into(),
            dims: vec![proj_dim as u64, proj_dim as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(proj_dim * proj_dim, 0.06),
        },
        TensorDef {
            name: "mm.2.weight".into(),
            dims: vec![proj_dim as u64, h as u64],
            ggml_type_u32: GGML_BF16,
            data: rng.bf16_bytes(h * proj_dim, 0.06),
        },
    ]);

    let mmproj_path = dir.join("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf");
    write_gguf(
        &mmproj_path,
        &[
            ("general.architecture", KvVal::Str("clip".into())),
            ("general.type", KvVal::Str("mmproj".into())),
            (
                "clip.vision.projector_type",
                KvVal::Str("muse-glimmer-1.5".into()),
            ),
            ("clip.has_vision_encoder", KvVal::Bool(true)),
            ("clip.vision.embedding_length", KvVal::U32(dim as u32)),
            ("clip.vision.block_count", KvVal::U32(vis_layers as u32)),
            (
                "clip.vision.attention.head_count",
                KvVal::U32(vis_heads as u32),
            ),
            (
                "clip.vision.feed_forward_length",
                KvVal::U32(vis_inter as u32),
            ),
            ("clip.vision.patch_size", KvVal::U32(p as u32)),
            ("clip.vision.image_size", KvVal::U32((p * pos_side) as u32)),
            ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
            ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
            ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
            (
                "clip.vision.spatial_merge_size",
                KvVal::U32(spatial_merge as u32),
            ),
            ("clip.vision.projection_dim", KvVal::U32(h as u32)),
        ],
        &mm_tensors,
    );

    (backbone_path, mmproj_path)
}

#[cfg(feature = "device-tests")]
#[test]
fn muse_glimmer_gguf_mmproj_vision_video_hybrid_dflash2_and_cold_tier_isolation() {
    let dir = TempDir::new("muse_gguf");
    let cold_dir = TempDir::new("muse_cold");
    let drafter_dir = TempDir::new("muse_dflash2");
    let bad_drafter_dir = TempDir::new("muse_dflash2_bad");

    let (backbone_path, _mmproj_path) = write_synthetic_muse_glimmer_suite(dir.path());
    write_synthetic_dflash2_drafter(
        drafter_dir.path(),
        &SyntheticDflash2Spec {
            hidden_size: 512,
            vocab_size: 272,
            num_target_layers: 4,
            target_layer_ids: &[0, 1, 2, 3],
            tap_mode: "default",
            mask_token_id: 271,
            seed: 0xDF30_0001,
        },
    );
    // Incompatible hidden_size = 256 (vs target 512).
    write_synthetic_dflash2_drafter(
        bad_drafter_dir.path(),
        &SyntheticDflash2Spec {
            hidden_size: 256,
            vocab_size: 272,
            num_target_layers: 4,
            target_layer_ids: &[0, 1, 2, 3],
            tap_mode: "default",
            mask_token_id: 271,
            seed: 0xDF30_0002,
        },
    );

    let prompt = long_cold_prompt("muse glimmer split swa nope");
    let opts = EngineOpenOptions::default();

    // 1. Baseline + Cold Tier populate + image & video frame-sequence requests via `mmproj`!
    let mut cfg_base = base_engine_config(3072);
    cfg_base.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "muse-gguf-iso"));
    let eng_base = Engine::open_with_options(
        &backbone_path,
        cfg_base.clone(),
        engine::DecodeMlp::default(),
        opts,
    )
    .expect("open muse-glimmer GGUF baseline");
    let (base_text, cached_miss) =
        run_greedy(&eng_base, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(cached_miss, 0);

    // Image request (`VisualKind::Image`).
    let img_req = make_image_request("img");
    let (_img_text, _) = run_greedy(&eng_base, img_req, 3);

    // Video frame-sequence request (`VisualKind::FrameSequence`, 2 frames).
    let vid_req = make_video_request("vid");
    let (_vid_text, _) = run_greedy(&eng_base, vid_req, 3);
    eng_base.shutdown();

    // 2. Replay identical config -> Cold Tier HIT!
    let eng_replay =
        Engine::open_with_options(&backbone_path, cfg_base, engine::DecodeMlp::default(), opts)
            .expect("reopen muse-glimmer GGUF");
    let (replay_text, cached_hit) =
        run_greedy(&eng_replay, GenerationRequest::from_prompt(&prompt), 6);
    assert_eq!(replay_text, base_text);
    assert!(
        cached_hit > 0,
        "identical muse-glimmer GGUF config must hit Cold Tier"
    );
    eng_replay.shutdown();

    // 3. Switch `--no-vision` against same Cold Tier root -> Cold Tier MISS!
    let mut cfg_no_vis = base_engine_config(3072);
    cfg_no_vis.disable_vision = true;
    cfg_no_vis.prefix_cache = Some(cold_prefix_cfg(cold_dir.path(), "muse-gguf-iso"));
    let eng_no_vis = Engine::open_with_options(
        &backbone_path,
        cfg_no_vis,
        engine::DecodeMlp::default(),
        opts,
    )
    .expect("open muse-glimmer GGUF --no-vision");
    let (_, cached_no_vis) = run_greedy(&eng_no_vis, GenerationRequest::from_prompt(&prompt), 4);
    assert_eq!(
        cached_no_vis, 0,
        "toggling --no-vision on muse-glimmer GGUF must miss Cold Tier"
    );
    eng_no_vis.shutdown();

    // 4. Hybrid SafeTensors `DFlash2` on `muse-glimmer` GGUF (`Q8_0` embed + `IQ4_XS` head) -> lossless argmax!
    let short_prompt = "muse glimmer split swa nope attention";
    let eng_short_base = Engine::open_with_options(
        &backbone_path,
        base_engine_config(512),
        engine::DecodeMlp::default(),
        opts,
    )
    .expect("open muse-glimmer baseline for hybrid spec");
    let (short_base_text, _) = run_greedy(
        &eng_short_base,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    eng_short_base.shutdown();

    let mut cfg_spec = base_engine_config(512);
    let mut sc = SpeculativeConfig::new(drafter_dir.path());
    sc.enablement = Enablement::Forced;
    sc.fail_open = false;
    cfg_spec.speculative = Some(sc);
    let eng_spec =
        Engine::open_with_options(&backbone_path, cfg_spec, engine::DecodeMlp::default(), opts)
            .expect("open muse-glimmer GGUF with hybrid SafeTensors DFlash2");
    let (spec_text, _) = run_greedy(&eng_spec, GenerationRequest::from_prompt(short_prompt), 6);
    assert_eq!(
        spec_text, short_base_text,
        "hybrid muse-glimmer GGUF + SafeTensors DFlash2 must match baseline greedy tokens"
    );
    eng_spec.shutdown();

    // 5. Explicit `--speculative` with incompatible drafter MUST fail closed!
    let mut cfg_bad_explicit = base_engine_config(512);
    let mut sc_bad = SpeculativeConfig::new(bad_drafter_dir.path());
    sc_bad.enablement = Enablement::Forced;
    sc_bad.fail_open = false;
    cfg_bad_explicit.speculative = Some(sc_bad);
    let err = Engine::open_with_options(
        &backbone_path,
        cfg_bad_explicit,
        engine::DecodeMlp::default(),
        opts,
    )
    .expect_err("explicit incompatible DFlash2 on muse-glimmer GGUF must fail closed");
    assert!(matches!(err, EngineError::Model(_)));

    // 6. Auto-discovery (`fail_open: true`) with incompatible drafter MUST fail open!
    let mut cfg_bad_auto = base_engine_config(512);
    let mut sc_auto = SpeculativeConfig::new(bad_drafter_dir.path());
    sc_auto.enablement = Enablement::Forced;
    sc_auto.fail_open = true;
    cfg_bad_auto.speculative = Some(sc_auto);
    let eng_fail_open = Engine::open_with_options(
        &backbone_path,
        cfg_bad_auto,
        engine::DecodeMlp::default(),
        opts,
    )
    .expect("fail_open=true incompatible DFlash2 on muse-glimmer GGUF must fail open");
    let (fallback_text, _) = run_greedy(
        &eng_fail_open,
        GenerationRequest::from_prompt(short_prompt),
        6,
    );
    assert_eq!(fallback_text, short_base_text);
    eng_fail_open.shutdown();
}
