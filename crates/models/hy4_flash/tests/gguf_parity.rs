#![forbid(unsafe_code)]
#![cfg(feature = "device-tests")]

//! End-to-end synthetic GGUF v3 GPU parity and fail-closed negative-control suite
//! for `Hy4.1-Flash` (`hy_v4_flash`), external NVMe `BF16` Engram, `mmproj`
//! (`BF16` and `Q8_0` + unaligned `F16` `ffn_down`), and `DFly2.1` (`hy_v4_next_dfly`,
//! `schema_version = 2`, `fuse012`, rank-`R` logit correction, biased confidence).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use blocks::engram::{bf16_to_f32, f32_to_bf16, EngramHasher};
use blocks::gguf::{
    GgmlType, GgufFile, GgufMetadataArray, GgufMetadataValue, DEFAULT_GGUF_ALIGNMENT, GGUF_MAGIC,
    GGUF_VERSION_3, PLE_TENSOR_NAME,
};
use blocks::{rms_norm_f64, ExpertResidencyPolicy};
use hy4_flash::{
    build_hy4_mrope_positions, discover_dfly2_gguf, prepare_rgb_image, Dfly2Config,
    Dfly2DraftOptions, Dfly2Drafter, Dfly2GgufDiscovery, EngramError, EngramStore, Hy4Checkpoint,
    Hy4CpuVisionTower, Hy4FlashModel, Hy4GgufWeights, Hy4LogitMode, Hy4MultimodalInput,
    Hy4OpenOptions, Hy4VisionEncoder, Hy4VisionSpecialTokens, WeightsError, ENGRAM_ROW_DIM,
};
use metal::nn::mla::build_interleaved_mrope_selector;
use metal::nn::Device;

// ---------------------------------------------------------------------------
// Miniature Synthetic Geometry Constants (Satisfies All GGML Block Sizes)
// ---------------------------------------------------------------------------

const H: usize = 256;
const INTER_DENSE: usize = 256;
const MOE_LAT: usize = 256;
const MOE_INTER: usize = 256;
const N_EXPERTS: usize = 4;
const TOP_K: usize = 2;
const Q_LORA: usize = 128;
const KV_LORA: usize = 64;
const QK_NOPE: usize = 64;
const QK_ROPE: usize = 64;
const QK_DIM: usize = QK_NOPE + QK_ROPE;
const V_DIM: usize = 128;
const DSA_HEADS: usize = 2;
const SWA_HEADS: usize = 4;
const SWA_WINDOW: usize = 16;
const IDX_HEAD_DIM: usize = 128;
const IDX_N_HEADS: usize = 4;
const IDX_KPOOL: usize = 4;
const IDX_TOPK: usize = 16;
const HC_MULT: usize = 4;
const VOCAB: usize = 256;
const PAD_TOK: u32 = 2;
const DEAD_TOK: u32 = 251;
const MASK_TOK: u32 = 250;
const IMG_START_TOK: u32 = 240;
const IMG_PAD_TOK: u32 = 241;
const IMG_END_TOK: u32 = 242;
const IMG_NEWLINE_TOK: u32 = 243;
const ENGRAM_HEADS_PER_NGRAM: usize = 8;
const ENGRAM_TOTAL_HEADS: usize = ENGRAM_HEADS_PER_NGRAM * 2;
const ENGRAM_IN_DIM: usize = ENGRAM_TOTAL_HEADS * ENGRAM_ROW_DIM; // 1536
const SWIGLU_CLAMP: f32 = 10.0;
const ROUTED_SCALE: f32 = 2.5;
const RMS_EPS: f32 = 1e-5;
const HC_EPS: f32 = 1e-20;
const HC_MAG: f32 = 2.0;
const ENGRAM_EPS: f64 = 1e-5;
const THETA_DSA: f64 = 10_000_000.0;
const THETA_SWA: f64 = 10_000.0;

const DFLY_RANK: usize = 32;
const DFLY_BLOCK_SIZE: usize = 8;

const VIS_H: usize = 64;
const VIS_INTER: usize = 80; // 80 % 32 == 16 != 0 -> forces unaligned F16 ffn_down in Q8_0 mmproj!
const VIS_HEADS: usize = 4;
const VIS_LAYERS: usize = 2;
const VIS_PATCH: usize = 4;
const VIS_MERGE: usize = 2;
const VIS_POS_SIDE: usize = 4;

// Canonical GGML lookup table prefixes (exact match with `llama.cpp` and `crates/metal`).
const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const IQ2S_GRID_2BIT_16: [u16; 16] = [
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0014, 0x0016, 0x0019, 0x0020, 0x0022, 0x0025,
    0x0028, 0x0041, 0x0044, 0x0046,
];
const IQ3_S_GRID_16: [u16; 16] = [
    0x1111, 0x1113, 0x1115, 0x111B, 0x111F, 0x1131, 0x1133, 0x1135, 0x1139, 0x113D, 0x1151, 0x1153,
    0x115B, 0x1177, 0x1191, 0x1195,
];

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Deterministic PRNG, TempDir, Float/GGML Encoders & Dequantizers
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}

impl Rng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn signed_f64(&mut self, scale: f64) -> f64 {
        (self.unit_f64() * 2.0 - 1.0) * scale
    }

    fn f32_bytes(&mut self, len: usize, mean: f64, spread: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            let v = (mean + self.signed_f64(spread)) as f32;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bf16_bytes(&mut self, len: usize, scale: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            let v = self.signed_f64(scale) as f32;
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn f16_bytes(&mut self, len: usize, scale: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            let v = self.signed_f64(scale) as f32;
            out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        out
    }

    fn q8_0_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        assert_eq!(cols % 32, 0);
        let nb = (rows * cols) / 32;
        let mut out = Vec::with_capacity(nb * 34);
        for _ in 0..nb {
            let d = (scale as f64 * (0.5 + self.unit_f64())) as f32;
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for _ in 0..32 {
                let q = ((self.next_u64() % 25) as i8) - 12;
                out.push(q as u8);
            }
        }
        out
    }

    fn q4_k_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        assert_eq!(cols % 256, 0);
        let nsb = (rows * cols) / 256;
        let mut out = Vec::with_capacity(nsb * 144);
        for _ in 0..nsb {
            let d = (scale as f64 * (0.5 + self.unit_f64())) as f32;
            let dmin = (scale as f64 * 0.4 * (0.5 + self.unit_f64())) as f32;
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            out.extend_from_slice(&f32_to_f16_bits(dmin).to_le_bytes());
            // 12 scale bytes with small 6-bit values (avoid saturation).
            for _ in 0..12 {
                out.push((self.next_u64() & 0x07) as u8 | (((self.next_u64() & 0x07) as u8) << 4));
            }
            for _ in 0..128 {
                out.push(self.next_u64() as u8);
            }
        }
        out
    }

    fn iq4_xs_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        assert_eq!(cols % 256, 0);
        let nsb = (rows * cols) / 256;
        let mut out = Vec::with_capacity(nsb * 136);
        for _ in 0..nsb {
            let d = (scale as f64 * (0.5 + self.unit_f64())) as f32;
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            // scales_h (u16): set bits so ls in [30..35] -> ls - 32 in [-2..3]
            let scales_h: u16 = 0xAAAA; // 0b10 for each 2-bit slot (bit 5 = 1 => +32)
            out.extend_from_slice(&scales_h.to_le_bytes());
            for _ in 0..4 {
                let lo = 1 + (self.next_u64() % 3) as u8;
                let hi = 1 + (self.next_u64() % 3) as u8;
                out.push(lo | (hi << 4));
            }
            for _ in 0..128 {
                out.push(self.next_u64() as u8);
            }
        }
        out
    }

    fn iq3_s_bytes(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        assert_eq!(cols % 256, 0);
        let nsb = (rows * cols) / 256;
        let mut out = Vec::with_capacity(nsb * 110);
        for _ in 0..nsb {
            let d = (scale as f64 * (0.5 + self.unit_f64())) as f32;
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            // qs (64 bytes): grid index in 0..16 so IQ3_S_GRID_16 is exact.
            for _ in 0..64 {
                out.push((self.next_u64() & 0x0F) as u8);
            }
            // qh (8 bytes): 0 so high bit = 0.
            out.extend_from_slice(&[0u8; 8]);
            // signs (32 bytes): random sign bits.
            for _ in 0..32 {
                out.push(self.next_u64() as u8);
            }
            // scales (4 bytes): small 4-bit scales.
            for _ in 0..4 {
                let lo = (self.next_u64() & 0x03) as u8;
                let hi = (self.next_u64() & 0x03) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    }

    fn q1_0_bytes(&mut self, total_rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        assert_eq!(cols % 128, 0);
        let nb = (total_rows * cols) / 128;
        let mut out = Vec::with_capacity(nb * 18);
        for _ in 0..nb {
            let d = (scale as f64 * (0.5 + self.unit_f64())) as f32;
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for _ in 0..16 {
                out.push(self.next_u64() as u8);
            }
        }
        out
    }

    fn iq2_s_bytes(&mut self, total_rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        assert_eq!(cols % 256, 0);
        let nsb = (total_rows * cols) / 256;
        let mut out = Vec::with_capacity(nsb * 82);
        for _ in 0..nsb {
            let d = (scale as f64 * (0.5 + self.unit_f64())) as f32;
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            // qs (32 bytes): index in 0..16 so IQ2S_GRID_2BIT_16 is exact.
            for _ in 0..32 {
                out.push((self.next_u64() & 0x0F) as u8);
            }
            // signs (32 bytes): random sign bits.
            for _ in 0..32 {
                out.push(self.next_u64() as u8);
            }
            // qh (8 bytes): 0 so top 2 grid index bits are 0.
            out.extend_from_slice(&[0u8; 8]);
            // scales (8 bytes): small 4-bit scales.
            for _ in 0..8 {
                let lo = (self.next_u64() & 0x03) as u8;
                let hi = (self.next_u64() & 0x03) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | u16::from(frac != 0);
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        return sign | ((m >> shift) as u16);
    }
    let rounded = frac + 0x1000;
    if rounded >= 0x0080_0000 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f = if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 0x1F {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    };
    f64::from(f)
}

fn f32_vec_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn decode_iq2_mag(code2: u16) -> f64 {
    let c = (code2 & 3) as u32;
    (8 + 17 * c + (c >> 1)) as f64
}

fn dequant_gguf_tensor_f64(file: &GgufFile, bytes: &[u8], name: &str) -> Vec<f64> {
    let t = file
        .tensor(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    let start = t.data_offset as usize;
    let end = start + (t.byte_len as usize);
    let raw = &bytes[start..end];
    let elems: usize = t.dims.iter().map(|&d| d as usize).product();
    let cols = t.dims[0] as usize;
    let rows = elems / cols;
    match t.ggml_type {
        GgmlType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f64::from(f32::from_le_bytes(*c)))
            .collect(),
        GgmlType::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f64::from(bf16_to_f32(u16::from_le_bytes(*c))))
            .collect(),
        GgmlType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f64(u16::from_le_bytes(*c)))
            .collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity(elems);
            for b in 0..(elems / 32) {
                let blk = &raw[b * 34..(b + 1) * 34];
                let d = f16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    out.push(d * f64::from(q as i8));
                }
            }
            out
        }
        GgmlType::Q4_K => {
            let mut out = vec![0.0f64; elems];
            let nsb_row = cols / 256;
            for r in 0..rows {
                for sb in 0..nsb_row {
                    let off = (r * nsb_row + sb) * 144;
                    let d = f16_bits_to_f64(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let dmin = f16_bits_to_f64(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                    let mut scales = [0u8; 12];
                    scales.copy_from_slice(&raw[off + 4..off + 16]);
                    let qs = &raw[off + 16..off + 144];
                    for is in 0..8 {
                        let (sc, m) = get_scale_min_k4(is, &scales);
                        let dl = d * f64::from(sc);
                        let ml = dmin * f64::from(m);
                        let p = is / 2;
                        let hi = is & 1;
                        for l in 0..32 {
                            let q = if hi == 0 {
                                qs[p * 32 + l] & 0x0f
                            } else {
                                qs[p * 32 + l] >> 4
                            };
                            out[r * cols + sb * 256 + is * 32 + l] = dl * f64::from(q) - ml;
                        }
                    }
                }
            }
            out
        }
        GgmlType::Iq4Xs => {
            let mut out = vec![0.0f64; elems];
            let nsb_row = cols / 256;
            for r in 0..rows {
                for sb in 0..nsb_row {
                    let off = (r * nsb_row + sb) * 136;
                    let d = f16_bits_to_f64(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let scales_h = u16::from_le_bytes([raw[off + 2], raw[off + 3]]);
                    let scales_l = &raw[off + 4..off + 8];
                    let qs = &raw[off + 8..off + 136];
                    for ib in 0..8 {
                        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                            | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                        let dl = d * f64::from(ls - 32);
                        for j in 0..16 {
                            let b = qs[ib * 16 + j];
                            out[r * cols + sb * 256 + ib * 32 + j] =
                                dl * f64::from(KVALUES_IQ4_NL[(b & 0x0f) as usize]);
                            out[r * cols + sb * 256 + ib * 32 + j + 16] =
                                dl * f64::from(KVALUES_IQ4_NL[(b >> 4) as usize]);
                        }
                    }
                }
            }
            out
        }
        GgmlType::Iq3S => {
            let mut out = vec![0.0f64; elems];
            let nsb_row = cols / 256;
            for r in 0..rows {
                for sb in 0..nsb_row {
                    let off = (r * nsb_row + sb) * 110;
                    let d = f16_bits_to_f64(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let qs = &raw[off + 2..off + 66];
                    let qh = &raw[off + 66..off + 74];
                    let signs = &raw[off + 74..off + 106];
                    let scales = &raw[off + 106..off + 110];
                    for ib32 in 0..8 {
                        let sc_byte = scales[ib32 / 2];
                        let sc4 = if ib32 % 2 == 0 {
                            sc_byte & 0x0f
                        } else {
                            sc_byte >> 4
                        };
                        let db = d * f64::from(1 + 2 * i32::from(sc4));
                        for q in 0..8 {
                            let idx = (qs[ib32 * 8 + q] as usize)
                                | ((((qh[ib32] >> q) & 1) as usize) << 8);
                            let g = IQ3_S_GRID_16[idx];
                            let sbyte = signs[ib32 * 4 + q / 2];
                            let s_shift = (q & 1) * 4;
                            for j in 0..4 {
                                let val = f64::from((g >> (4 * j)) & 0x0f);
                                let sgn = if ((sbyte >> (s_shift + j)) & 1) != 0 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                out[r * cols + sb * 256 + ib32 * 32 + q * 4 + j] = db * val * sgn;
                            }
                        }
                    }
                }
            }
            out
        }
        GgmlType::Q1_0 => {
            let mut out = vec![0.0f64; elems];
            let nb_row = cols / 128;
            for r in 0..rows {
                for b in 0..nb_row {
                    let off = (r * nb_row + b) * 18;
                    let d = f16_bits_to_f64(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    for j in 0..128 {
                        let bit = (raw[off + 2 + (j >> 3)] >> (j & 7)) & 1;
                        out[r * cols + b * 128 + j] = if bit != 0 { d } else { -d };
                    }
                }
            }
            out
        }
        GgmlType::Iq2S => {
            let mut out = vec![0.0f64; elems];
            let nsb_row = cols / 256;
            for r in 0..rows {
                for sb in 0..nsb_row {
                    let off = (r * nsb_row + sb) * 82;
                    let blk = &raw[off..off + 82];
                    let d = f16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                    for ib32 in 0..8 {
                        let sc_byte = blk[74 + ib32];
                        let qh_byte = blk[66 + ib32];
                        for g in 0..4 {
                            let sc4 = f64::from((sc_byte >> (4 * (g >> 1))) & 0x0f);
                            let dl = d * (0.5 + sc4) * 0.25;
                            let oct = 4 * ib32 + g;
                            let idx = (blk[2 + oct] as usize)
                                | ((((qh_byte >> (2 * g)) & 3) as usize) << 8);
                            let signs = blk[34 + oct] as u32;
                            let packed = IQ2S_GRID_2BIT_16[idx];
                            for w in 0..8 {
                                let mag = decode_iq2_mag(packed >> (2 * w));
                                let sgn = if ((signs >> w) & 1) != 0 { -1.0 } else { 1.0 };
                                out[r * cols + sb * 256 + oct * 8 + w] = dl * mag * sgn;
                            }
                        }
                    }
                }
            }
            out
        }
        other => panic!("unsupported dequant type {other} in test"),
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-hy4-gguf-parity-{tag}-{}-{nanos}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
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
// Minimal GGUF v3 Serializer
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct GgufTensorBuild {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    payload: Vec<u8>,
}

#[derive(Clone)]
struct GgufBuilder {
    kvs: Vec<(String, GgufMetadataValue)>,
    tensors: Vec<GgufTensorBuild>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn set_kv(&mut self, key: impl Into<String>, value: GgufMetadataValue) {
        let k = key.into();
        if let Some((_, existing)) = self.kvs.iter_mut().find(|(ek, _)| ek == &k) {
            *existing = value;
        } else {
            self.kvs.push((k, value));
        }
    }

    fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        payload: Vec<u8>,
    ) {
        let expected = ggml_type.tensor_bytes(&dims).expect("valid dims");
        assert_eq!(payload.len() as u64, expected, "payload mismatch on tensor");
        self.tensors.push(GgufTensorBuild {
            name: name.into(),
            dims,
            ggml_type,
            payload,
        });
    }

    fn replace_payload(&mut self, name: &str, payload: Vec<u8>) {
        let t = self
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        assert_eq!(t.payload.len(), payload.len());
        t.payload = payload;
    }

    fn remove_tensor(&mut self, name: &str) {
        self.tensors.retain(|t| t.name != name);
    }

    fn build_bytes(&self) -> Vec<u8> {
        let align = DEFAULT_GGUF_ALIGNMENT;
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            write_gguf_str(&mut out, k);
            write_gguf_val(&mut out, v);
        }
        let mut cur_offset = 0u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let aligned = cur_offset.div_ceil(align) * align;
            offsets.push(aligned);
            write_gguf_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
            out.extend_from_slice(&aligned.to_le_bytes());
            cur_offset = aligned + (t.payload.len() as u64);
        }
        let data_start = (out.len() as u64).div_ceil(align) * align;
        out.resize(data_start as usize, 0);
        for (t, off) in self.tensors.iter().zip(offsets.iter()) {
            let abs = (data_start + *off) as usize;
            if out.len() < abs {
                out.resize(abs, 0);
            }
            out.extend_from_slice(&t.payload);
        }
        out
    }

    fn write_to(&self, path: &Path) -> Vec<u8> {
        let bytes = self.build_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&bytes).unwrap();
        bytes
    }
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_val(out: &mut Vec<u8>, val: &GgufMetadataValue) {
    out.extend_from_slice(&(val.value_type() as u32).to_le_bytes());
    match val {
        GgufMetadataValue::U8(v) => out.push(*v),
        GgufMetadataValue::I8(v) => out.push(*v as u8),
        GgufMetadataValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Bool(v) => out.push(u8::from(*v)),
        GgufMetadataValue::String(s) => write_gguf_str(out, s),
        GgufMetadataValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Array(arr) => {
            out.extend_from_slice(&(arr.element_type() as u32).to_le_bytes());
            out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            match arr {
                GgufMetadataArray::U8(vs) => out.extend_from_slice(vs),
                GgufMetadataArray::I8(vs) => out.extend(vs.iter().map(|&v| v as u8)),
                GgufMetadataArray::U16(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::I16(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::U32(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::I32(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::F32(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::Bool(vs) => {
                    for &v in vs {
                        out.push(u8::from(v));
                    }
                }
                GgufMetadataArray::String(vs) => {
                    for s in vs {
                        write_gguf_str(out, s);
                    }
                }
                GgufMetadataArray::U64(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::I64(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::F64(vs) => {
                    for &v in vs {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgufMetadataArray::Array(_) => panic!("nested arrays unused"),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Synthetic Backbone + Engram + mmproj + DFly2.1 Builders
// ---------------------------------------------------------------------------

fn build_synthetic_backbone_and_engram(
    output_ggml_type: GgmlType,
    seed: u64,
) -> (GgufBuilder, GgufBuilder) {
    let mut rng = Rng::new(seed);
    let mut b = GgufBuilder::new();

    // Engram metadata: 1 module at 0-based layer 1, 16 heads (8 bigram + 8 trigram), row_dim = 96.
    let head_primes: Vec<u32> = (0..ENGRAM_TOTAL_HEADS as u32).map(|i| 11 + 2 * i).collect();
    let mut head_offsets = Vec::with_capacity(ENGRAM_TOTAL_HEADS);
    let mut cursor = 0u32;
    for &p in &head_primes {
        head_offsets.push(cursor);
        cursor += p;
    }
    let total_engram_rows = cursor as u64;
    let mut token_map: Vec<i32> = (0..VOCAB as i32).collect();
    token_map[DEAD_TOK as usize] = -1; // Dead token negative control!

    let mut tokens_vocab: Vec<String> = (0..VOCAB).map(|i| format!("tok_{i}")).collect();
    tokens_vocab[IMG_START_TOK as usize] = "<｜hy_image▁start:opensource｜>".to_string();
    tokens_vocab[IMG_PAD_TOK as usize] = "<｜hy_image▁pad:opensource｜>".to_string();
    tokens_vocab[IMG_END_TOK as usize] = "<｜hy_image▁end:opensource｜>".to_string();
    tokens_vocab[IMG_NEWLINE_TOK as usize] = "<｜hy_image▁newline:opensource｜>".to_string();

    b.set_kv(
        "general.architecture",
        GgufMetadataValue::String("hy_v4_flash".to_string()),
    );
    b.set_kv(
        "general.type",
        GgufMetadataValue::String("model".to_string()),
    );
    b.set_kv("hy_v4_flash.context_length", GgufMetadataValue::U32(256));
    b.set_kv(
        "hy_v4_flash.embedding_length",
        GgufMetadataValue::U32(H as u32),
    );
    b.set_kv("hy_v4_flash.block_count", GgufMetadataValue::U32(3));
    b.set_kv(
        "hy_v4_flash.leading_dense_block_count",
        GgufMetadataValue::U32(1),
    );
    b.set_kv(
        "hy_v4_flash.feed_forward_length",
        GgufMetadataValue::U32(INTER_DENSE as u32),
    );
    b.set_kv(
        "hy_v4_flash.expert_feed_forward_length",
        GgufMetadataValue::U32(MOE_INTER as u32),
    );
    b.set_kv(
        "hy_v4_flash.expert_shared_feed_forward_length",
        GgufMetadataValue::U32(MOE_INTER as u32),
    );
    b.set_kv(
        "hy_v4_flash.expert_latent_length",
        GgufMetadataValue::U32(MOE_LAT as u32),
    );
    b.set_kv(
        "hy_v4_flash.expert_count",
        GgufMetadataValue::U32(N_EXPERTS as u32),
    );
    b.set_kv(
        "hy_v4_flash.expert_used_count",
        GgufMetadataValue::U32(TOP_K as u32),
    );
    b.set_kv("hy_v4_flash.expert_shared_count", GgufMetadataValue::U32(1));
    b.set_kv("hy_v4_flash.expert_gating_func", GgufMetadataValue::U32(2));
    b.set_kv(
        "hy_v4_flash.expert_weights_norm",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_flash.expert_weights_scale",
        GgufMetadataValue::F32(ROUTED_SCALE),
    );
    b.set_kv(
        "hy_v4_flash.swiglu_clamp_exp",
        GgufMetadataValue::F32(SWIGLU_CLAMP),
    );
    b.set_kv(
        "hy_v4_flash.attention.head_count",
        GgufMetadataValue::Array(GgufMetadataArray::U32(vec![
            SWA_HEADS as u32,
            DSA_HEADS as u32,
            DSA_HEADS as u32,
        ])),
    );
    b.set_kv(
        "hy_v4_flash.attention.head_count_kv",
        GgufMetadataValue::Array(GgufMetadataArray::U32(vec![1, 1, 1])),
    );
    b.set_kv(
        "hy_v4_flash.attention.key_length_mla",
        GgufMetadataValue::U32(QK_DIM as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.value_length_mla",
        GgufMetadataValue::U32(V_DIM as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.q_lora_rank",
        GgufMetadataValue::U32(Q_LORA as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.kv_lora_rank",
        GgufMetadataValue::U32(KV_LORA as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.layer_norm_rms_epsilon",
        GgufMetadataValue::F32(RMS_EPS),
    );
    b.set_kv(
        "hy_v4_flash.attention.sliding_window",
        GgufMetadataValue::U32(SWA_WINDOW as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.sliding_window_pattern",
        GgufMetadataValue::Array(GgufMetadataArray::Bool(vec![true, false, false])),
    );
    b.set_kv(
        "hy_v4_flash.attention.indexer.head_size",
        GgufMetadataValue::U32(IDX_HEAD_DIM as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.indexer.n_head",
        GgufMetadataValue::U32(IDX_N_HEADS as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.indexer.top_k",
        GgufMetadataValue::U32(IDX_TOPK as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.indexer.kpool",
        GgufMetadataValue::U32(IDX_KPOOL as u32),
    );
    b.set_kv(
        "hy_v4_flash.attention.indexer.kpool_select_tail",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_flash.rope.dimension_count",
        GgufMetadataValue::U32(QK_ROPE as u32),
    );
    b.set_kv(
        "hy_v4_flash.rope.dimension_sections",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![12, 10, 10, 0])),
    );
    b.set_kv(
        "hy_v4_flash.rope.freq_base",
        GgufMetadataValue::F32(THETA_DSA as f32),
    );
    b.set_kv(
        "hy_v4_flash.rope.freq_base_swa",
        GgufMetadataValue::F32(THETA_SWA as f32),
    );
    b.set_kv(
        "hy_v4_flash.hyper_connection.n_streams",
        GgufMetadataValue::U32(HC_MULT as u32),
    );
    b.set_kv(
        "hy_v4_flash.hyper_connection.eps",
        GgufMetadataValue::F32(HC_EPS),
    );
    b.set_kv(
        "hy_v4_flash.hyper_connection.magnitude",
        GgufMetadataValue::F32(HC_MAG),
    );
    b.set_kv(
        "hy_v4_flash.vocab_size",
        GgufMetadataValue::U32(VOCAB as u32),
    );
    b.set_kv(
        "hy_v4_flash.ple.layers",
        GgufMetadataValue::Array(GgufMetadataArray::U32(vec![1])),
    );
    b.set_kv("hy_v4_flash.ple.ngram_size", GgufMetadataValue::U32(3));
    b.set_kv(
        "hy_v4_flash.ple.heads_per_ngram",
        GgufMetadataValue::U32(ENGRAM_HEADS_PER_NGRAM as u32),
    );
    b.set_kv(
        "hy_v4_flash.embedding_length_per_layer_input",
        GgufMetadataValue::U32(ENGRAM_ROW_DIM as u32),
    );
    b.set_kv(
        "hy_v4_flash.ple.layer_multipliers",
        GgufMetadataValue::Array(GgufMetadataArray::U64(vec![
            1_000_003, 1_000_033, 1_000_037,
        ])),
    );
    b.set_kv(
        "hy_v4_flash.ple.head_vocab_sizes",
        GgufMetadataValue::Array(GgufMetadataArray::U32(head_primes)),
    );
    b.set_kv(
        "hy_v4_flash.ple.head_offsets",
        GgufMetadataValue::Array(GgufMetadataArray::U32(head_offsets)),
    );
    b.set_kv(
        "hy_v4_flash.engram.pad_token_id",
        GgufMetadataValue::U32(PAD_TOK),
    );
    b.set_kv(
        "hy_v4_flash.engram.token_map",
        GgufMetadataValue::Array(GgufMetadataArray::I32(token_map)),
    );
    b.set_kv(
        "hy_v4_flash.ple.file",
        GgufMetadataValue::String("Hy4.1-flash-Engram-BF16.gguf".to_string()),
    );
    b.set_kv("tokenizer.ggml.bos_token_id", GgufMetadataValue::U32(1));
    b.set_kv("tokenizer.ggml.eos_token_id", GgufMetadataValue::U32(0));
    b.set_kv(
        "tokenizer.ggml.padding_token_id",
        GgufMetadataValue::U32(PAD_TOK),
    );
    b.set_kv(
        "tokenizer.ggml.tokens",
        GgufMetadataValue::Array(GgufMetadataArray::String(tokens_vocab)),
    );

    // Global tensors (6).
    b.add_tensor(
        "token_embd.weight",
        vec![H as u64, VOCAB as u64],
        GgmlType::Bf16,
        rng.bf16_bytes(VOCAB * H, 0.35),
    );
    b.add_tensor(
        "output_norm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 1.15, 0.15),
    );
    let out_payload = match output_ggml_type {
        GgmlType::Iq4Xs => rng.iq4_xs_bytes(VOCAB, H, 0.002),
        GgmlType::Iq3S => rng.iq3_s_bytes(VOCAB, H, 0.003),
        GgmlType::Bf16 => rng.bf16_bytes(VOCAB * H, 0.15),
        other => panic!("unexpected output type {other}"),
    };
    b.add_tensor(
        "output.weight",
        vec![H as u64, VOCAB as u64],
        output_ggml_type,
        out_payload,
    );
    b.add_tensor(
        "output_hc_fn.weight",
        vec![(HC_MULT * H) as u64, HC_MULT as u64],
        GgmlType::F32,
        rng.f32_bytes(HC_MULT * HC_MULT * H, 0.0, 0.04),
    );
    b.add_tensor(
        "output_hc_scale.weight",
        vec![1],
        GgmlType::F32,
        f32_vec_bytes(&[0.25]),
    );
    b.add_tensor(
        "output_hc_base.weight",
        vec![HC_MULT as u64],
        GgmlType::F32,
        f32_vec_bytes(&[0.1, -0.1, 0.05, 0.2]),
    );

    // 3 layers: L0 (SWA + dense), L1 (DSA + LatentMoE + Engram), L2 (DSA + LatentMoE).
    for l in 0..3usize {
        let is_swa = l == 0;
        let nh = if is_swa { SWA_HEADS } else { DSA_HEADS };

        b.add_tensor(
            format!("blk.{l}.attn_norm.weight"),
            vec![H as u64],
            GgmlType::F32,
            rng.f32_bytes(H, 0.16, 0.03),
        );
        b.add_tensor(
            format!("blk.{l}.attn_q_a.weight"),
            vec![H as u64, Q_LORA as u64],
            GgmlType::Bf16,
            rng.bf16_bytes(Q_LORA * H, 0.08),
        );
        b.add_tensor(
            format!("blk.{l}.attn_q_a_norm.weight"),
            vec![Q_LORA as u64],
            GgmlType::F32,
            rng.f32_bytes(Q_LORA, 0.9, 0.1),
        );
        b.add_tensor(
            format!("blk.{l}.attn_q_b.weight"),
            vec![Q_LORA as u64, (nh * QK_DIM) as u64],
            GgmlType::Q8_0,
            rng.q8_0_bytes(nh * QK_DIM, Q_LORA, 0.01),
        );
        b.add_tensor(
            format!("blk.{l}.attn_kv_a_mqa.weight"),
            vec![H as u64, (KV_LORA + QK_ROPE) as u64],
            GgmlType::Bf16,
            rng.bf16_bytes((KV_LORA + QK_ROPE) * H, 0.08),
        );
        b.add_tensor(
            format!("blk.{l}.attn_kv_a_norm.weight"),
            vec![KV_LORA as u64],
            GgmlType::F32,
            rng.f32_bytes(KV_LORA, 0.35, 0.05),
        );
        // Transposed GGML layout `[QK_NOPE, KV_LORA, nh]` = flat `[nh, KV_LORA, QK_NOPE]`.
        b.add_tensor(
            format!("blk.{l}.attn_k_b.weight"),
            vec![QK_NOPE as u64, KV_LORA as u64, nh as u64],
            GgmlType::Bf16,
            rng.bf16_bytes(nh * KV_LORA * QK_NOPE, 0.08),
        );
        b.add_tensor(
            format!("blk.{l}.attn_v_b.weight"),
            vec![KV_LORA as u64, V_DIM as u64, nh as u64],
            GgmlType::Bf16,
            rng.bf16_bytes(nh * V_DIM * KV_LORA, 0.08),
        );
        b.add_tensor(
            format!("blk.{l}.attn_gate.weight"),
            vec![H as u64, (nh * V_DIM) as u64],
            GgmlType::Q4_K,
            rng.q4_k_bytes(nh * V_DIM, H, 0.008),
        );
        b.add_tensor(
            format!("blk.{l}.attn_output.weight"),
            vec![(nh * V_DIM) as u64, H as u64],
            GgmlType::Q4_K,
            rng.q4_k_bytes(H, nh * V_DIM, 0.006),
        );
        b.add_tensor(
            format!("blk.{l}.post_attention_norm.weight"),
            vec![H as u64],
            GgmlType::F32,
            rng.f32_bytes(H, 1.35, 0.15),
        );
        b.add_tensor(
            format!("blk.{l}.attn_sinks.weight"),
            vec![nh as u64],
            GgmlType::F32,
            rng.f32_bytes(nh, 0.2, 0.5),
        );
        // Test damped real-checkpoint pre-norm on L0 (`mean = +0.0185`, `pos_frac = 1.0`)!
        let ffn_norm_mean = if l == 0 { 0.0185 } else { 0.25 };
        let ffn_norm_spread = if l == 0 { 0.003 } else { 0.05 };
        b.add_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            vec![H as u64],
            GgmlType::F32,
            rng.f32_bytes(H, ffn_norm_mean, ffn_norm_spread),
        );
        b.add_tensor(
            format!("blk.{l}.post_ffw_norm.weight"),
            vec![H as u64],
            GgmlType::F32,
            rng.f32_bytes(H, 1.10, 0.12),
        );

        for kind in ["attn", "ffn"] {
            b.add_tensor(
                format!("blk.{l}.hc_{kind}_fn.weight"),
                vec![(HC_MULT * H) as u64, (2 * HC_MULT) as u64],
                GgmlType::F32,
                rng.f32_bytes(2 * HC_MULT * HC_MULT * H, 0.0, 0.03),
            );
            b.add_tensor(
                format!("blk.{l}.hc_{kind}_scale.weight"),
                vec![2],
                GgmlType::F32,
                f32_vec_bytes(&[0.2, 0.3]),
            );
            b.add_tensor(
                format!("blk.{l}.hc_{kind}_base.weight"),
                vec![(2 * HC_MULT) as u64],
                GgmlType::F32,
                f32_vec_bytes(&[0.1, -0.1, 0.05, 0.15, 0.2, -0.05, 0.1, -0.2]),
            );
        }

        if !is_swa {
            b.add_tensor(
                format!("blk.{l}.indexer.attn_q_b.weight"),
                vec![Q_LORA as u64, (IDX_N_HEADS * IDX_HEAD_DIM) as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(IDX_N_HEADS * IDX_HEAD_DIM * Q_LORA, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.indexer.proj.weight"),
                vec![H as u64, IDX_N_HEADS as u64],
                GgmlType::F32,
                rng.f32_bytes(IDX_N_HEADS * H, 0.0, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.indexer.attn_k.weight"),
                vec![H as u64, IDX_HEAD_DIM as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(IDX_HEAD_DIM * H, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.indexer.k_norm.weight"),
                vec![IDX_HEAD_DIM as u64],
                GgmlType::F32,
                rng.f32_bytes(IDX_HEAD_DIM, 0.85, 0.1),
            );
            b.add_tensor(
                format!("blk.{l}.indexer_compressor_value.weight"),
                vec![IDX_HEAD_DIM as u64, IDX_HEAD_DIM as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(IDX_HEAD_DIM * IDX_HEAD_DIM, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.indexer_compressor_gate.weight"),
                vec![IDX_HEAD_DIM as u64, IDX_HEAD_DIM as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(IDX_HEAD_DIM * IDX_HEAD_DIM, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.indexer_compressor_ape.weight"),
                vec![IDX_HEAD_DIM as u64, IDX_KPOOL as u64],
                GgmlType::F32,
                rng.f32_bytes(IDX_KPOOL * IDX_HEAD_DIM, 0.0, 0.1),
            );
            b.add_tensor(
                format!("blk.{l}.indexer_compressor_norm.weight"),
                vec![IDX_HEAD_DIM as u64],
                GgmlType::F32,
                rng.f32_bytes(IDX_HEAD_DIM, 0.9, 0.1),
            );
        }

        if l == 1 {
            b.add_tensor(
                format!("blk.{l}.engram_kv.weight"),
                vec![ENGRAM_IN_DIM as u64, ((HC_MULT + 1) * H) as u64],
                GgmlType::Bf16,
                rng.bf16_bytes((HC_MULT + 1) * H * ENGRAM_IN_DIM, 0.06),
            );
            b.add_tensor(
                format!("blk.{l}.engram_kv_b.weight"),
                vec![H as u64, (HC_MULT + 1) as u64],
                GgmlType::F32,
                rng.f32_bytes((HC_MULT + 1) * H, 0.05, 0.1),
            );
            b.add_tensor(
                format!("blk.{l}.engram_gate.weight"),
                vec![H as u64, HC_MULT as u64],
                GgmlType::F32,
                rng.f32_bytes(HC_MULT * H, 0.8, 0.2),
            );
            b.add_tensor(
                format!("blk.{l}.engram_lookup_norm.weight"),
                vec![ENGRAM_ROW_DIM as u64, ENGRAM_TOTAL_HEADS as u64],
                GgmlType::F32,
                rng.f32_bytes(ENGRAM_TOTAL_HEADS * ENGRAM_ROW_DIM, 0.25, 0.05),
            );
            b.add_tensor(
                format!("blk.{l}.engram_pre_gamma.weight"),
                vec![H as u64],
                GgmlType::F32,
                rng.f32_bytes(H, 0.6, 0.1),
            );
            b.add_tensor(
                format!("blk.{l}.engram_hc_scale.weight"),
                vec![H as u64, HC_MULT as u64],
                GgmlType::F32,
                rng.f32_bytes(HC_MULT * H, 0.0, 0.08),
            );
        }

        if l == 0 {
            b.add_tensor(
                format!("blk.{l}.ffn_gate.weight"),
                vec![H as u64, INTER_DENSE as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(INTER_DENSE * H, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_up.weight"),
                vec![H as u64, INTER_DENSE as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(INTER_DENSE * H, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_down.weight"),
                vec![INTER_DENSE as u64, H as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(H * INTER_DENSE, 0.08),
            );
        } else {
            b.add_tensor(
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![H as u64, N_EXPERTS as u64],
                GgmlType::F32,
                rng.f32_bytes(N_EXPERTS * H, 0.0, 0.15),
            );
            b.add_tensor(
                format!("blk.{l}.exp_probs_b.bias"),
                vec![N_EXPERTS as u64],
                GgmlType::F32,
                f32_vec_bytes(&[0.2, -0.1, 0.05, -0.15]),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_routed_down.weight"),
                vec![H as u64, MOE_LAT as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(MOE_LAT * H, 0.08),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_routed_up.weight"),
                vec![MOE_LAT as u64, H as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(H * MOE_LAT, 0.08),
            );
            // Q1_0 gate/up + IQ2_S down (matches live IQ2_S mixed expert formats!).
            b.add_tensor(
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![MOE_LAT as u64, MOE_INTER as u64, N_EXPERTS as u64],
                GgmlType::Q1_0,
                rng.q1_0_bytes(N_EXPERTS * MOE_INTER, MOE_LAT, 0.06),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![MOE_LAT as u64, MOE_INTER as u64, N_EXPERTS as u64],
                GgmlType::Q1_0,
                rng.q1_0_bytes(N_EXPERTS * MOE_INTER, MOE_LAT, 0.06),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![MOE_INTER as u64, MOE_LAT as u64, N_EXPERTS as u64],
                GgmlType::Iq2S,
                rng.iq2_s_bytes(N_EXPERTS * MOE_LAT, MOE_INTER, 0.008),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_gate_shexp.weight"),
                vec![H as u64, MOE_INTER as u64],
                GgmlType::Q8_0,
                rng.q8_0_bytes(MOE_INTER, H, 0.01),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_up_shexp.weight"),
                vec![H as u64, MOE_INTER as u64],
                GgmlType::Q8_0,
                rng.q8_0_bytes(MOE_INTER, H, 0.01),
            );
            b.add_tensor(
                format!("blk.{l}.ffn_down_shexp.weight"),
                vec![MOE_INTER as u64, H as u64],
                GgmlType::Q8_0,
                rng.q8_0_bytes(H, MOE_INTER, 0.01),
            );
        }
    }

    // Companion external BF16 Engram GGUF (`per_layer_token_embd.weight` [96, total_engram_rows]).
    let mut eng = GgufBuilder::new();
    eng.set_kv(
        "general.architecture",
        GgufMetadataValue::String("hy_v4_flash".to_string()),
    );
    eng.set_kv("general.type", GgufMetadataValue::String("ple".to_string()));
    eng.set_kv("general.file_type", GgufMetadataValue::U32(32));
    eng.add_tensor(
        PLE_TENSOR_NAME,
        vec![ENGRAM_ROW_DIM as u64, total_engram_rows],
        GgmlType::Bf16,
        rng.bf16_bytes((total_engram_rows as usize) * ENGRAM_ROW_DIM, 0.5),
    );

    (b, eng)
}

fn build_synthetic_mmproj(is_q8_0: bool, seed: u64) -> GgufBuilder {
    let mut rng = Rng::new(seed);
    let mut b = GgufBuilder::new();
    let merged_h = VIS_H * VIS_MERGE * VIS_MERGE; // 256

    b.set_kv(
        "general.architecture",
        GgufMetadataValue::String("clip".to_string()),
    );
    b.set_kv(
        "general.type",
        GgufMetadataValue::String("mmproj".to_string()),
    );
    b.set_kv(
        "clip.projector_type",
        GgufMetadataValue::String("hy_v4_flash".to_string()),
    );
    b.set_kv("clip.has_vision_encoder", GgufMetadataValue::Bool(true));
    b.set_kv("clip.use_gelu", GgufMetadataValue::Bool(true));
    b.set_kv(
        "clip.vision.block_count",
        GgufMetadataValue::U32(VIS_LAYERS as u32),
    );
    b.set_kv(
        "clip.vision.embedding_length",
        GgufMetadataValue::U32(VIS_H as u32),
    );
    b.set_kv(
        "clip.vision.feed_forward_length",
        GgufMetadataValue::U32(VIS_INTER as u32),
    );
    b.set_kv(
        "clip.vision.attention.head_count",
        GgufMetadataValue::U32(VIS_HEADS as u32),
    );
    b.set_kv(
        "clip.vision.attention.layer_norm_epsilon",
        GgufMetadataValue::F32(1e-6),
    );
    b.set_kv(
        "clip.vision.patch_size",
        GgufMetadataValue::U32(VIS_PATCH as u32),
    );
    b.set_kv("clip.vision.image_size", GgufMetadataValue::U32(64));
    b.set_kv(
        "clip.vision.spatial_merge_size",
        GgufMetadataValue::U32(VIS_MERGE as u32),
    );
    b.set_kv(
        "clip.vision.projection_dim",
        GgufMetadataValue::U32(H as u32),
    );
    b.set_kv("clip.vision.image_min_pixels", GgufMetadataValue::U32(64));
    b.set_kv(
        "clip.vision.image_mean",
        GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
    );
    b.set_kv(
        "clip.vision.image_std",
        GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
    );

    b.add_tensor(
        "v.patch_embd.weight",
        vec![VIS_PATCH as u64, VIS_PATCH as u64, 3, VIS_H as u64],
        GgmlType::F32,
        rng.f32_bytes(VIS_H * 3 * VIS_PATCH * VIS_PATCH, 0.0, 0.1),
    );
    b.add_tensor(
        "v.patch_embd.bias",
        vec![VIS_H as u64],
        GgmlType::F32,
        rng.f32_bytes(VIS_H, 0.0, 0.05),
    );
    // Pre-stripped 4x4 = 16 rows (NO CLS row 0!).
    b.add_tensor(
        "v.position_embd.weight",
        vec![VIS_H as u64, (VIS_POS_SIDE * VIS_POS_SIDE) as u64],
        GgmlType::F32,
        rng.f32_bytes(VIS_POS_SIDE * VIS_POS_SIDE * VIS_H, 0.0, 0.1),
    );

    for l in 0..VIS_LAYERS {
        for ln in ["ln1", "ln2"] {
            b.add_tensor(
                format!("v.blk.{l}.{ln}.weight"),
                vec![VIS_H as u64],
                GgmlType::F32,
                rng.f32_bytes(VIS_H, 1.0, 0.1),
            );
            b.add_tensor(
                format!("v.blk.{l}.{ln}.bias"),
                vec![VIS_H as u64],
                GgmlType::F32,
                rng.f32_bytes(VIS_H, 0.0, 0.05),
            );
        }
        for proj in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            if is_q8_0 {
                b.add_tensor(
                    format!("v.blk.{l}.{proj}.weight"),
                    vec![VIS_H as u64, VIS_H as u64],
                    GgmlType::Q8_0,
                    rng.q8_0_bytes(VIS_H, VIS_H, 0.015),
                );
            } else {
                b.add_tensor(
                    format!("v.blk.{l}.{proj}.weight"),
                    vec![VIS_H as u64, VIS_H as u64],
                    GgmlType::Bf16,
                    rng.bf16_bytes(VIS_H * VIS_H, 0.1),
                );
            }
            b.add_tensor(
                format!("v.blk.{l}.{proj}.bias"),
                vec![VIS_H as u64],
                GgmlType::F32,
                rng.f32_bytes(VIS_H, 0.0, 0.04),
            );
        }
        // `ffn_up`: [VIS_H=64, VIS_INTER=80] (Q8_0 valid because ne[0] = 64 % 32 == 0).
        if is_q8_0 {
            b.add_tensor(
                format!("v.blk.{l}.ffn_up.weight"),
                vec![VIS_H as u64, VIS_INTER as u64],
                GgmlType::Q8_0,
                rng.q8_0_bytes(VIS_INTER, VIS_H, 0.015),
            );
        } else {
            b.add_tensor(
                format!("v.blk.{l}.ffn_up.weight"),
                vec![VIS_H as u64, VIS_INTER as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(VIS_INTER * VIS_H, 0.1),
            );
        }
        b.add_tensor(
            format!("v.blk.{l}.ffn_up.bias"),
            vec![VIS_INTER as u64],
            GgmlType::F32,
            rng.f32_bytes(VIS_INTER, 0.0, 0.04),
        );
        // `ffn_down`: [VIS_INTER=80, VIS_H=64]: `80 % 32 == 16 != 0` -> `F16` in Q8_0 mmproj!
        if is_q8_0 {
            b.add_tensor(
                format!("v.blk.{l}.ffn_down.weight"),
                vec![VIS_INTER as u64, VIS_H as u64],
                GgmlType::F16,
                rng.f16_bytes(VIS_H * VIS_INTER, 0.1),
            );
        } else {
            b.add_tensor(
                format!("v.blk.{l}.ffn_down.weight"),
                vec![VIS_INTER as u64, VIS_H as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(VIS_H * VIS_INTER, 0.1),
            );
        }
        b.add_tensor(
            format!("v.blk.{l}.ffn_down.bias"),
            vec![VIS_H as u64],
            GgmlType::F32,
            rng.f32_bytes(VIS_H, 0.0, 0.04),
        );
    }

    b.add_tensor(
        "mm.pre_norm.weight",
        vec![VIS_H as u64],
        GgmlType::F32,
        rng.f32_bytes(VIS_H, 1.05, 0.1),
    );
    b.add_tensor(
        "mm.0.weight",
        vec![
            VIS_MERGE as u64,
            VIS_MERGE as u64,
            VIS_H as u64,
            merged_h as u64,
        ],
        GgmlType::F32,
        rng.f32_bytes(merged_h * VIS_H * VIS_MERGE * VIS_MERGE, 0.0, 0.08),
    );
    b.add_tensor(
        "mm.0.bias",
        vec![merged_h as u64],
        GgmlType::F32,
        rng.f32_bytes(merged_h, 0.0, 0.04),
    );
    b.add_tensor(
        "mm.2.weight",
        vec![1, 1, merged_h as u64, H as u64],
        GgmlType::F32,
        rng.f32_bytes(H * merged_h, 0.0, 0.08),
    );
    b.add_tensor(
        "mm.2.bias",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.0, 0.04),
    );
    b.add_tensor(
        "v.image_newline",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.0, 0.1),
    );

    b
}

fn build_synthetic_dfly21(is_q8_0: bool, seed: u64, boost_token: Option<usize>) -> GgufBuilder {
    let mut rng = Rng::new(seed);
    let mut b = GgufBuilder::new();
    let max_props = DFLY_BLOCK_SIZE - 1;
    let tokens_vocab: Vec<String> = (0..VOCAB).map(|i| format!("tok_{i}")).collect();

    b.set_kv(
        "general.architecture",
        GgufMetadataValue::String("hy_v4_next_dfly".to_string()),
    );
    b.set_kv(
        "general.type",
        GgufMetadataValue::String("model".to_string()),
    );
    b.set_kv("hy_v4_next_dfly.schema_version", GgufMetadataValue::U32(2));
    b.set_kv(
        "hy_v4_next_dfly.mtp_fusion",
        GgufMetadataValue::String("fuse012".to_string()),
    );
    b.set_kv(
        "hy_v4_next_dfly.logit_correction_rank",
        GgufMetadataValue::U32(DFLY_RANK as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.has_confidence_head",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope_layout",
        GgufMetadataValue::String("norm_adjacent".to_string()),
    );
    b.set_kv("hy_v4_next_dfly.block_count", GgufMetadataValue::U32(1));
    b.set_kv(
        "hy_v4_next_dfly.block_size",
        GgufMetadataValue::U32(DFLY_BLOCK_SIZE as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.context_length",
        GgufMetadataValue::U32(256),
    );
    b.set_kv(
        "hy_v4_next_dfly.embedding_length",
        GgufMetadataValue::U32(H as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.feed_forward_length",
        GgufMetadataValue::U32(INTER_DENSE as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.causal",
        GgufMetadataValue::Bool(true),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.head_count",
        GgufMetadataValue::U32(DSA_HEADS as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.head_count_kv",
        GgufMetadataValue::U32(1),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.q_lora_rank",
        GgufMetadataValue::U32(Q_LORA as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.kv_lora_rank",
        GgufMetadataValue::U32(KV_LORA as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.key_length",
        GgufMetadataValue::U32((KV_LORA + QK_ROPE) as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.value_length",
        GgufMetadataValue::U32(KV_LORA as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.key_length_mla",
        GgufMetadataValue::U32(QK_DIM as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.value_length_mla",
        GgufMetadataValue::U32(V_DIM as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.attention.layer_norm_rms_epsilon",
        GgufMetadataValue::F32(RMS_EPS),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope.dimension_count",
        GgufMetadataValue::U32(QK_ROPE as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.rope.freq_base",
        GgufMetadataValue::F32(THETA_DSA as f32),
    );
    b.set_kv(
        "hy_v4_next_dfly.source_mrope_sections",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![12, 10, 10])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_kv_layers",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![2])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_index_layers",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![2])),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_index_top_k",
        GgufMetadataValue::U32(IDX_TOPK as u32),
    );
    b.set_kv(
        "hy_v4_next_dfly.target_layer_ids",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![-1])),
    );
    b.set_kv(
        "tokenizer.ggml.mask_token_id",
        GgufMetadataValue::U32(MASK_TOK),
    );
    b.set_kv(
        "tokenizer.ggml.tokens",
        GgufMetadataValue::Array(GgufMetadataArray::String(tokens_vocab)),
    );

    let add_mat = |builder: &mut GgufBuilder,
                   rng: &mut Rng,
                   name: String,
                   rows: usize,
                   cols: usize,
                   sc: f64| {
        if is_q8_0 {
            builder.add_tensor(
                name,
                vec![cols as u64, rows as u64],
                GgmlType::Q8_0,
                rng.q8_0_bytes(rows, cols, (sc * 0.15) as f32),
            );
        } else {
            builder.add_tensor(
                name,
                vec![cols as u64, rows as u64],
                GgmlType::Bf16,
                rng.bf16_bytes(rows * cols, sc),
            );
        }
    };

    // Top-level fusion (`fuse012`), output_norm, rank-32 logit correction, biased confidence.
    b.add_tensor(
        "dfly_fusion_enorm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.85, 0.1),
    );
    b.add_tensor(
        "dfly_fusion_hnorm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 1.15, 0.1),
    );
    add_mat(
        &mut b,
        &mut rng,
        "dfly_fusion_eh.weight".to_string(),
        H,
        2 * H,
        0.08,
    );
    b.add_tensor(
        "dfly_fusion_gate.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.0, 0.25),
    );
    b.add_tensor(
        "dfly_fusion_gate1.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.0, 0.20),
    );
    b.add_tensor(
        "dfly_fusion_gate2.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.0, 0.15),
    );
    b.add_tensor(
        "output_norm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 1.15, 0.12),
    );
    b.add_tensor(
        "dfly_correction_hnorm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.72, 0.08),
    );
    b.add_tensor(
        "dfly_correction_enorm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.78, 0.08),
    );
    add_mat(
        &mut b,
        &mut rng,
        "dfly_correction_gate.weight".to_string(),
        H,
        2 * H,
        0.09,
    );
    add_mat(
        &mut b,
        &mut rng,
        "dfly_correction_up.weight".to_string(),
        H,
        2 * H,
        0.09,
    );
    add_mat(
        &mut b,
        &mut rng,
        "dfly_correction_down.weight".to_string(),
        DFLY_RANK,
        H,
        0.15,
    );
    b.add_tensor(
        "dfly_correction_scale.weight",
        vec![max_props as u64],
        GgmlType::F32,
        f32_vec_bytes(&[0.92, 1.15, 1.20, 1.23, 1.18, 1.10, 1.05]),
    );
    if let Some(target_tok) = boost_token {
        // Construct BF16 `dfly_correction_out` where row `target_tok` has strong positive
        // weight so full-vocab `(W_lm @ Hf) + (W_corr_out @ delta)` promotes `target_tok`
        // to rank #1 even if it was outside `W_lm @ Hf`'s top-8!
        let mut out_bf16 = rng.bf16_bytes(VOCAB * DFLY_RANK, 0.05);
        for c in 0..DFLY_RANK {
            let bits = f32_to_bf16(3.5).to_le_bytes();
            let off = (target_tok * DFLY_RANK + c) * 2;
            out_bf16[off] = bits[0];
            out_bf16[off + 1] = bits[1];
        }
        b.add_tensor(
            "dfly_correction_out.weight",
            vec![DFLY_RANK as u64, VOCAB as u64],
            GgmlType::Bf16,
            out_bf16,
        );
    } else {
        add_mat(
            &mut b,
            &mut rng,
            "dfly_correction_out.weight".to_string(),
            VOCAB,
            DFLY_RANK,
            0.12,
        );
    }
    b.add_tensor(
        "dfly_confidence.weight",
        vec![(H + DFLY_RANK) as u64, 1],
        GgmlType::F32,
        rng.f32_bytes(H + DFLY_RANK, 0.0, 0.05),
    );
    b.add_tensor(
        "dfly_confidence.bias",
        vec![1],
        GgmlType::F32,
        f32_vec_bytes(&[-0.125]),
    );

    // Layer 0 (16 tensors).
    b.add_tensor(
        "blk.0.attn_norm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.24, 0.04),
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.attn_q_a.weight".to_string(),
        Q_LORA,
        H,
        0.08,
    );
    b.add_tensor(
        "blk.0.attn_q_a_norm.weight",
        vec![Q_LORA as u64],
        GgmlType::F32,
        rng.f32_bytes(Q_LORA, 1.0, 0.1),
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.attn_q_b.weight".to_string(),
        DSA_HEADS * QK_DIM,
        Q_LORA,
        0.08,
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.attn_kv_a_mqa.weight".to_string(),
        KV_LORA + QK_ROPE,
        H,
        0.08,
    );
    b.add_tensor(
        "blk.0.attn_kv_a_norm.weight",
        vec![KV_LORA as u64],
        GgmlType::F32,
        rng.f32_bytes(KV_LORA, 0.35, 0.05),
    );
    if is_q8_0 {
        b.add_tensor(
            "blk.0.attn_k_b.weight",
            vec![QK_NOPE as u64, KV_LORA as u64, DSA_HEADS as u64],
            GgmlType::Q8_0,
            rng.q8_0_bytes(DSA_HEADS * KV_LORA, QK_NOPE, 0.012),
        );
        b.add_tensor(
            "blk.0.attn_v_b.weight",
            vec![KV_LORA as u64, V_DIM as u64, DSA_HEADS as u64],
            GgmlType::Q8_0,
            rng.q8_0_bytes(DSA_HEADS * V_DIM, KV_LORA, 0.012),
        );
    } else {
        b.add_tensor(
            "blk.0.attn_k_b.weight",
            vec![QK_NOPE as u64, KV_LORA as u64, DSA_HEADS as u64],
            GgmlType::Bf16,
            rng.bf16_bytes(DSA_HEADS * KV_LORA * QK_NOPE, 0.08),
        );
        b.add_tensor(
            "blk.0.attn_v_b.weight",
            vec![KV_LORA as u64, V_DIM as u64, DSA_HEADS as u64],
            GgmlType::Bf16,
            rng.bf16_bytes(DSA_HEADS * V_DIM * KV_LORA, 0.08),
        );
    }
    b.add_tensor(
        "blk.0.attn_sinks.weight",
        vec![DSA_HEADS as u64],
        GgmlType::F32,
        f32_vec_bytes(&[0.3, -0.4]),
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.attn_gate.weight".to_string(),
        DSA_HEADS * V_DIM,
        H,
        0.08,
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.attn_output.weight".to_string(),
        H,
        DSA_HEADS * V_DIM,
        0.08,
    );
    b.add_tensor(
        "blk.0.post_attention_norm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 1.45, 0.12),
    );
    b.add_tensor(
        "blk.0.ffn_norm.weight",
        vec![H as u64],
        GgmlType::F32,
        rng.f32_bytes(H, 0.88, 0.08),
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.ffn_gate.weight".to_string(),
        INTER_DENSE,
        H,
        0.08,
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.ffn_up.weight".to_string(),
        INTER_DENSE,
        H,
        0.08,
    );
    add_mat(
        &mut b,
        &mut rng,
        "blk.0.ffn_down.weight".to_string(),
        H,
        INTER_DENSE,
        0.08,
    );

    b
}

// ---------------------------------------------------------------------------
// Independent FP64 CPU Reference Evaluator for Backbone & DFly2.1
// ---------------------------------------------------------------------------

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn matvec_f64(w: &[f64], x: &[f64], out_f: usize, in_f: usize) -> Vec<f64> {
    let mut y = Vec::with_capacity(out_f);
    for o in 0..out_f {
        y.push(dot_f64(&w[o * in_f..(o + 1) * in_f], x));
    }
    y
}

fn rms_norm_vec(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    rms_norm_f64(x, Some(w), eps, &mut out).unwrap();
    out
}

fn rms_norm_unweighted(x: &[f64], eps: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    rms_norm_f64(x, None, eps, &mut out).unwrap();
    out
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

fn apply_interleaved_rope_f64(v: &mut [f64], pos: usize, theta: f64) {
    let pairs = v.len() / 2;
    for p in 0..pairs {
        let freq = theta.powf(-(2.0 * p as f64) / (v.len() as f64));
        let ang = (pos as f64) * freq;
        let (s, c) = ang.sin_cos();
        let x0 = v[2 * p];
        let x1 = v[2 * p + 1];
        v[2 * p] = x0 * c - x1 * s;
        v[2 * p + 1] = x0 * s + x1 * c;
    }
}

fn cosine_sim_f32_f64(gpu: &[f32], cpu: &[f64]) -> f64 {
    assert_eq!(gpu.len(), cpu.len());
    let mut num = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        let gf = f64::from(g);
        num += gf * c;
        na += gf * gf;
        nb += c * c;
    }
    num / (na.sqrt() * nb.sqrt())
}

fn argmax_f32(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap()
}

fn argmax_f64(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap()
}

struct CpuBackboneRef {
    tensors: BTreeMap<String, Vec<f64>>,
    engram_table: Vec<f64>,
    engram_hasher: EngramHasher,
}

type KvEntryF64 = (Vec<f64>, Vec<f64>);
type DsaKvMap = BTreeMap<usize, Vec<KvEntryF64>>;
type GgufNegCase<'a> = (&'a str, Box<dyn FnOnce(&mut GgufBuilder)>);

struct CpuForwardResult {
    last_logits: Vec<f64>,
    final_hidden: Vec<Vec<f64>>,
    /// Per-DSA-layer cached KV `(c_kv[64], k_pe[64])` for every token `0..T`.
    dsa_kv: DsaKvMap,
    /// Per-DSA-layer last-token sparse key indices (`None` when `pos < IDX_TOPK`).
    dsa_last_sparse_keys: BTreeMap<usize, Option<Vec<usize>>>,
}

impl CpuBackboneRef {
    fn from_files(backbone_path: &Path, engram_path: &Path) -> Self {
        let bb_bytes = fs::read(backbone_path).unwrap();
        let bb_file = GgufFile::open(backbone_path).unwrap();
        let mut tensors = BTreeMap::new();
        for t in &bb_file.tensors {
            tensors.insert(
                t.name.clone(),
                dequant_gguf_tensor_f64(&bb_file, &bb_bytes, &t.name),
            );
        }
        let eng_bytes = fs::read(engram_path).unwrap();
        let eng_file = GgufFile::open(engram_path).unwrap();
        let engram_table = dequant_gguf_tensor_f64(&eng_file, &eng_bytes, PLE_TENSOR_NAME);

        let cfg = hy4_flash::Hy4Config::from_gguf_file(&bb_file).unwrap();
        let ec = cfg.gguf_engram.as_ref().unwrap();
        let engram_hasher = EngramHasher::new(
            ec.token_map.clone(),
            ec.pad_token_id,
            ec.heads_per_ngram,
            ec.modules.clone(),
        )
        .unwrap();
        Self {
            tensors,
            engram_table,
            engram_hasher,
        }
    }

    fn t(&self, name: &str) -> &[f64] {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing cpu ref tensor {name}"))
    }

    fn forward(&self, tokens: &[u32]) -> CpuForwardResult {
        let seq_len = tokens.len();
        let emb_w = self.t("token_embd.weight");

        // Expand 4-stream iHC state `[seq_len][HC_MULT][H]`.
        let mut x4: Vec<Vec<Vec<f64>>> = tokens
            .iter()
            .map(|&tok| {
                let row = emb_w[(tok as usize) * H..(tok as usize + 1) * H].to_vec();
                vec![row; HC_MULT]
            })
            .collect();

        let mut dsa_kv: DsaKvMap = BTreeMap::new();
        let mut dsa_last_sparse_keys: BTreeMap<usize, Option<Vec<usize>>> = BTreeMap::new();

        for l in 0..3usize {
            let is_swa = l == 0;
            let nh = if is_swa { SWA_HEADS } else { DSA_HEADS };
            let theta = if is_swa { THETA_SWA } else { THETA_DSA };

            // Optional Engram at layer 1.
            if l == 1 {
                let full_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
                let mut row_ids = vec![0u64; seq_len * ENGRAM_TOTAL_HEADS];
                let mut valid_u8 = vec![0u8; seq_len * ENGRAM_TOTAL_HEADS];
                self.engram_hasher
                    .hash_tokens(0, &full_i32, 0, seq_len, &mut row_ids, &mut valid_u8)
                    .unwrap();
                let lookup_norm = self.t("blk.1.engram_lookup_norm.weight");
                let kv_w = self.t("blk.1.engram_kv.weight");
                let kv_b = self.t("blk.1.engram_kv_b.weight");
                let egate = self.t("blk.1.engram_gate.weight");
                let pre_gamma = self.t("blk.1.engram_pre_gamma.weight");
                let hc_scale = self.t("blk.1.engram_hc_scale.weight");

                for t_idx in 0..seq_len {
                    let mut r = vec![0.0f64; ENGRAM_IN_DIM];
                    let mut any_valid = false;
                    for h_idx in 0..ENGRAM_TOTAL_HEADS {
                        let vflag = valid_u8[t_idx * ENGRAM_TOTAL_HEADS + h_idx];
                        if vflag == 0 {
                            continue;
                        }
                        any_valid = true;
                        let rid = row_ids[t_idx * ENGRAM_TOTAL_HEADS + h_idx] as usize;
                        let raw_row =
                            &self.engram_table[rid * ENGRAM_ROW_DIM..(rid + 1) * ENGRAM_ROW_DIM];
                        let lw = &lookup_norm[h_idx * ENGRAM_ROW_DIM..(h_idx + 1) * ENGRAM_ROW_DIM];
                        let normed = rms_norm_vec(raw_row, lw, ENGRAM_EPS);
                        r[h_idx * ENGRAM_ROW_DIM..(h_idx + 1) * ENGRAM_ROW_DIM]
                            .copy_from_slice(&normed);
                    }
                    if !any_valid {
                        continue;
                    }
                    let kv = matvec_f64(kv_w, &r, (HC_MULT + 1) * H, ENGRAM_IN_DIM);
                    let mut val_v = vec![0.0f64; H];
                    for d in 0..H {
                        val_v[d] = kv[HC_MULT * H + d] + kv_b[HC_MULT * H + d];
                    }
                    let signal = rms_norm_vec(&val_v, pre_gamma, ENGRAM_EPS);
                    for s in 0..HC_MULT {
                        let mut key_s = vec![0.0f64; H];
                        for d in 0..H {
                            key_s[d] = kv[s * H + d] + kv_b[s * H + d];
                        }
                        let nx = rms_norm_unweighted(&x4[t_idx][s], ENGRAM_EPS);
                        let nk = rms_norm_unweighted(&key_s, ENGRAM_EPS);
                        let mut dot = 0.0f64;
                        for d in 0..H {
                            dot += nx[d] * nk[d] * egate[s * H + d];
                        }
                        dot /= (H as f64).sqrt();
                        let mag = dot.abs().max(1e-6).sqrt();
                        let signed_mag = if dot < 0.0 { -mag } else { mag };
                        let gate = sigmoid_f64(signed_mag);
                        for d in 0..H {
                            x4[t_idx][s][d] += signal[d] * (gate + hc_scale[s * H + d]);
                        }
                    }
                }
            }

            // Attention iHC pre-reduce + attn_norm.
            let (attn_cur, attn_post) = self.cpu_ihc_pre(
                &x4,
                self.t(&format!("blk.{l}.hc_attn_fn.weight")),
                self.t(&format!("blk.{l}.hc_attn_scale.weight")),
                self.t(&format!("blk.{l}.hc_attn_base.weight")),
            );
            let attn_norm_w = self.t(&format!("blk.{l}.attn_norm.weight"));
            let attn_in: Vec<Vec<f64>> = attn_cur
                .iter()
                .map(|r| rms_norm_vec(r, attn_norm_w, f64::from(RMS_EPS)))
                .collect();

            // MLA projections.
            let qa_w = self.t(&format!("blk.{l}.attn_q_a.weight"));
            let qa_n = self.t(&format!("blk.{l}.attn_q_a_norm.weight"));
            let qb_w = self.t(&format!("blk.{l}.attn_q_b.weight"));
            let kva_w = self.t(&format!("blk.{l}.attn_kv_a_mqa.weight"));
            let kva_n = self.t(&format!("blk.{l}.attn_kv_a_norm.weight"));
            let kb_w = self.t(&format!("blk.{l}.attn_k_b.weight"));
            let vb_w = self.t(&format!("blk.{l}.attn_v_b.weight"));
            let gate_w = self.t(&format!("blk.{l}.attn_gate.weight"));
            let o_w = self.t(&format!("blk.{l}.attn_output.weight"));
            let ppn_w = self.t(&format!("blk.{l}.post_attention_norm.weight"));
            let sinks = self.t(&format!("blk.{l}.attn_sinks.weight"));

            let mut kv_entries: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(seq_len);
            let mut qr_rows: Vec<Vec<f64>> = Vec::with_capacity(seq_len);
            let mut q_abs_all: Vec<Vec<Vec<f64>>> = Vec::with_capacity(seq_len);
            let mut q_pe_all: Vec<Vec<Vec<f64>>> = Vec::with_capacity(seq_len);

            for (t_idx, attn_row) in attn_in.iter().enumerate().take(seq_len) {
                let qa = matvec_f64(qa_w, attn_row, Q_LORA, H);
                let qr = rms_norm_vec(&qa, qa_n, f64::from(RMS_EPS));
                let qb = matvec_f64(qb_w, &qr, nh * QK_DIM, Q_LORA);
                qr_rows.push(qr);

                let mut q_abs_t = Vec::with_capacity(nh);
                let mut q_pe_t = Vec::with_capacity(nh);
                for hd in 0..nh {
                    let q_nope = &qb[hd * QK_DIM..hd * QK_DIM + QK_NOPE];
                    let mut q_pe = qb[hd * QK_DIM + QK_NOPE..(hd + 1) * QK_DIM].to_vec();
                    apply_interleaved_rope_f64(&mut q_pe, t_idx, theta);
                    let mut qa_h = vec![0.0f64; KV_LORA];
                    for (c, qa_val) in qa_h.iter_mut().enumerate().take(KV_LORA) {
                        let base = (hd * KV_LORA + c) * QK_NOPE;
                        *qa_val = dot_f64(&kb_w[base..base + QK_NOPE], q_nope);
                    }
                    q_abs_t.push(qa_h);
                    q_pe_t.push(q_pe);
                }
                q_abs_all.push(q_abs_t);
                q_pe_all.push(q_pe_t);

                let kva = matvec_f64(kva_w, attn_row, KV_LORA + QK_ROPE, H);
                let c_kv = rms_norm_vec(&kva[..KV_LORA], kva_n, f64::from(RMS_EPS));
                let mut k_pe = kva[KV_LORA..].to_vec();
                apply_interleaved_rope_f64(&mut k_pe, t_idx, theta);
                kv_entries.push((c_kv, k_pe));
            }

            // DSA compressed indexer pooling & sparse key selection.
            let mut sparse_lists: Vec<Option<Vec<usize>>> = vec![None; seq_len];
            if !is_swa {
                let iq_w = self.t(&format!("blk.{l}.indexer.attn_q_b.weight"));
                let ip_w = self.t(&format!("blk.{l}.indexer.proj.weight"));
                let ik_w = self.t(&format!("blk.{l}.indexer.attn_k.weight"));
                let ik_n = self.t(&format!("blk.{l}.indexer.k_norm.weight"));
                let icv_w = self.t(&format!("blk.{l}.indexer_compressor_value.weight"));
                let icg_w = self.t(&format!("blk.{l}.indexer_compressor_gate.weight"));
                let ic_ape = self.t(&format!("blk.{l}.indexer_compressor_ape.weight"));
                let ic_n = self.t(&format!("blk.{l}.indexer_compressor_norm.weight"));

                let mut iv_all = Vec::with_capacity(seq_len);
                let mut ig_all = Vec::with_capacity(seq_len);
                for attn_row in attn_in.iter().take(seq_len) {
                    let k_raw = matvec_f64(ik_w, attn_row, IDX_HEAD_DIM, H);
                    let k_norm = rms_norm_vec(&k_raw, ik_n, f64::from(RMS_EPS));
                    iv_all.push(matvec_f64(icv_w, &k_norm, IDX_HEAD_DIM, IDX_HEAD_DIM));
                    ig_all.push(matvec_f64(icg_w, &k_norm, IDX_HEAD_DIM, IDX_HEAD_DIM));
                }

                let num_pools = seq_len / IDX_KPOOL;
                let mut pooled_keys: Vec<Vec<f64>> = Vec::with_capacity(num_pools);
                for p in 0..num_pools {
                    let mut p_raw = vec![0.0f64; IDX_HEAD_DIM];
                    for d in 0..IDX_HEAD_DIM {
                        let mut mx = f64::NEG_INFINITY;
                        let mut logits = [0.0f64; IDX_KPOOL];
                        for j in 0..IDX_KPOOL {
                            let l = ig_all[p * IDX_KPOOL + j][d] + ic_ape[j * IDX_HEAD_DIM + d];
                            logits[j] = l;
                            mx = mx.max(l);
                        }
                        let mut denom = 0.0f64;
                        let mut numer = 0.0f64;
                        for j in 0..IDX_KPOOL {
                            let w = (logits[j] - mx).exp();
                            denom += w;
                            numer += w * iv_all[p * IDX_KPOOL + j][d];
                        }
                        p_raw[d] = numer / denom;
                    }
                    let mut pk = rms_norm_vec(&p_raw, ic_n, f64::from(RMS_EPS));
                    let rope_pos = p * IDX_KPOOL;
                    let rope_start = IDX_HEAD_DIM - QK_ROPE;
                    apply_interleaved_rope_f64(&mut pk[rope_start..], rope_pos, THETA_DSA);
                    pooled_keys.push(pk);
                }

                let head_scale = 1.0 / ((IDX_HEAD_DIM * IDX_N_HEADS) as f64).sqrt();
                let top_pools = IDX_TOPK / IDX_KPOOL - 1;
                for t_idx in 0..seq_len {
                    if t_idx < IDX_TOPK {
                        continue;
                    }
                    let cur_group = t_idx / IDX_KPOOL;
                    let q_flat =
                        matvec_f64(iq_w, &qr_rows[t_idx], IDX_N_HEADS * IDX_HEAD_DIM, Q_LORA);
                    let w_raw = matvec_f64(ip_w, &attn_in[t_idx], IDX_N_HEADS, H);
                    let mut q_heads = Vec::with_capacity(IDX_N_HEADS);
                    for ih in 0..IDX_N_HEADS {
                        let mut qh = q_flat[ih * IDX_HEAD_DIM..(ih + 1) * IDX_HEAD_DIM].to_vec();
                        let rope_start = IDX_HEAD_DIM - QK_ROPE;
                        apply_interleaved_rope_f64(&mut qh[rope_start..], t_idx, THETA_DSA);
                        q_heads.push(qh);
                    }
                    let mut scored: Vec<(usize, f64)> = (0..cur_group)
                        .map(|p| {
                            let mut s = 0.0f64;
                            for ih in 0..IDX_N_HEADS {
                                let d = dot_f64(&q_heads[ih], &pooled_keys[p]).max(0.0);
                                s += w_raw[ih] * head_scale * d;
                            }
                            (p, s)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut keys = Vec::new();
                    for &(p, _) in scored.iter().take(top_pools) {
                        for j in 0..IDX_KPOOL {
                            keys.push(p * IDX_KPOOL + j);
                        }
                    }
                    for pos in (cur_group * IDX_KPOOL)..=t_idx {
                        keys.push(pos);
                    }
                    sparse_lists[t_idx] = Some(keys);
                }
                dsa_kv.insert(l, kv_entries.clone());
                dsa_last_sparse_keys.insert(l, sparse_lists[seq_len - 1].clone());
            }

            // MLA Attention + gate + o_proj + post_attention_norm + iHC post scatter.
            let attn_scale = 1.0 / (QK_DIM as f64).sqrt();
            let mut attn_sub = Vec::with_capacity(seq_len);
            for t_idx in 0..seq_len {
                let key_positions: Vec<usize> = if is_swa {
                    let start = (t_idx + 1).saturating_sub(SWA_WINDOW);
                    (start..=t_idx).collect()
                } else if let Some(ref sp) = sparse_lists[t_idx] {
                    sp.clone()
                } else {
                    (0..=t_idx).collect()
                };

                let g_raw = matvec_f64(gate_w, &attn_in[t_idx], nh * V_DIM, H);
                let mut vup_cat = vec![0.0f64; nh * V_DIM];
                for hd in 0..nh {
                    let mut scores = Vec::with_capacity(key_positions.len());
                    let mut mx = sinks[hd];
                    for &kp in &key_positions {
                        let (ref c_kv, ref k_pe) = kv_entries[kp];
                        let sc = attn_scale
                            * (dot_f64(&q_abs_all[t_idx][hd], c_kv)
                                + dot_f64(&q_pe_all[t_idx][hd], k_pe));
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let mut denom = (sinks[hd] - mx).exp();
                    let mut ctx = vec![0.0f64; KV_LORA];
                    for (&kp, &sc) in key_positions.iter().zip(scores.iter()) {
                        let w = (sc - mx).exp();
                        denom += w;
                        let c_kv = &kv_entries[kp].0;
                        for c in 0..KV_LORA {
                            ctx[c] += w * c_kv[c];
                        }
                    }
                    for c_val in ctx.iter_mut().take(KV_LORA) {
                        *c_val /= denom;
                    }
                    for v in 0..V_DIM {
                        let base = (hd * V_DIM + v) * KV_LORA;
                        let v_out = dot_f64(&vb_w[base..base + KV_LORA], &ctx);
                        let g = sigmoid_f64(g_raw[hd * V_DIM + v]);
                        vup_cat[hd * V_DIM + v] = v_out * g;
                    }
                }
                let o_raw = matvec_f64(o_w, &vup_cat, H, nh * V_DIM);
                attn_sub.push(rms_norm_vec(&o_raw, ppn_w, f64::from(RMS_EPS)));
            }
            Self::cpu_ihc_post(&mut x4, &attn_sub, &attn_post);

            // FFN / LatentMoE iHC pre-reduce + ffn_norm.
            let (ffn_cur, ffn_post) = self.cpu_ihc_pre(
                &x4,
                self.t(&format!("blk.{l}.hc_ffn_fn.weight")),
                self.t(&format!("blk.{l}.hc_ffn_scale.weight")),
                self.t(&format!("blk.{l}.hc_ffn_base.weight")),
            );
            let ffn_norm_w = self.t(&format!("blk.{l}.ffn_norm.weight"));
            let post_ffw_w = self.t(&format!("blk.{l}.post_ffw_norm.weight"));
            let mut ffn_sub = Vec::with_capacity(seq_len);

            for ffn_row in ffn_cur.iter().take(seq_len) {
                let x_in = rms_norm_vec(ffn_row, ffn_norm_w, f64::from(RMS_EPS));
                let raw_out = if l == 0 {
                    let g = matvec_f64(self.t("blk.0.ffn_gate.weight"), &x_in, INTER_DENSE, H);
                    let u = matvec_f64(self.t("blk.0.ffn_up.weight"), &x_in, INTER_DENSE, H);
                    let act: Vec<f64> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&a, &b)| silu_f64(a) * b)
                        .collect();
                    matvec_f64(self.t("blk.0.ffn_down.weight"), &act, H, INTER_DENSE)
                } else {
                    let r_logits = matvec_f64(
                        self.t(&format!("blk.{l}.ffn_gate_inp.weight")),
                        &x_in,
                        N_EXPERTS,
                        H,
                    );
                    let r_bias = self.t(&format!("blk.{l}.exp_probs_b.bias"));
                    let mut scored: Vec<(usize, f64, f64)> = (0..N_EXPERTS)
                        .map(|e| {
                            let p = sigmoid_f64(r_logits[e]);
                            (e, p + r_bias[e], p)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let chosen = &scored[..TOP_K];
                    let sum_p: f64 = chosen.iter().map(|c| c.2).sum();

                    let z_in = matvec_f64(
                        self.t(&format!("blk.{l}.ffn_routed_down.weight")),
                        &x_in,
                        MOE_LAT,
                        H,
                    );
                    let g_exps = self.t(&format!("blk.{l}.ffn_gate_exps.weight"));
                    let u_exps = self.t(&format!("blk.{l}.ffn_up_exps.weight"));
                    let d_exps = self.t(&format!("blk.{l}.ffn_down_exps.weight"));
                    let mut z_out = vec![0.0f64; MOE_LAT];
                    let lim = f64::from(SWIGLU_CLAMP);
                    for &(e, _, p) in chosen {
                        let w = (p / sum_p) * f64::from(ROUTED_SCALE);
                        let g_w = &g_exps[e * MOE_INTER * MOE_LAT..(e + 1) * MOE_INTER * MOE_LAT];
                        let u_w = &u_exps[e * MOE_INTER * MOE_LAT..(e + 1) * MOE_INTER * MOE_LAT];
                        let d_w = &d_exps[e * MOE_LAT * MOE_INTER..(e + 1) * MOE_LAT * MOE_INTER];
                        let gv = matvec_f64(g_w, &z_in, MOE_INTER, MOE_LAT);
                        let uv = matvec_f64(u_w, &z_in, MOE_INTER, MOE_LAT);
                        let act: Vec<f64> = gv
                            .iter()
                            .zip(uv.iter())
                            .map(|(&a, &b)| silu_f64(a.min(lim)) * b.clamp(-lim, lim))
                            .collect();
                        let ey = matvec_f64(d_w, &act, MOE_LAT, MOE_INTER);
                        for d in 0..MOE_LAT {
                            z_out[d] += w * ey[d];
                        }
                    }
                    let moe_up = matvec_f64(
                        self.t(&format!("blk.{l}.ffn_routed_up.weight")),
                        &z_out,
                        H,
                        MOE_LAT,
                    );
                    let sg = matvec_f64(
                        self.t(&format!("blk.{l}.ffn_gate_shexp.weight")),
                        &x_in,
                        MOE_INTER,
                        H,
                    );
                    let su = matvec_f64(
                        self.t(&format!("blk.{l}.ffn_up_shexp.weight")),
                        &x_in,
                        MOE_INTER,
                        H,
                    );
                    let sact: Vec<f64> = sg
                        .iter()
                        .zip(su.iter())
                        .map(|(&a, &b)| silu_f64(a) * b)
                        .collect();
                    let sh = matvec_f64(
                        self.t(&format!("blk.{l}.ffn_down_shexp.weight")),
                        &sact,
                        H,
                        MOE_INTER,
                    );
                    (0..H).map(|d| moe_up[d] + sh[d]).collect()
                };
                ffn_sub.push(rms_norm_vec(&raw_out, post_ffw_w, f64::from(RMS_EPS)));
            }
            Self::cpu_ihc_post(&mut x4, &ffn_sub, &ffn_post);
        }

        // Output hc_head + output_norm + lm_head.
        let head_fn = self.t("output_hc_fn.weight");
        let head_scale = self.t("output_hc_scale.weight")[0];
        let head_base = self.t("output_hc_base.weight");
        let out_norm = self.t("output_norm.weight");
        let lm_head = self.t("output.weight");

        let mut final_hidden = Vec::with_capacity(seq_len);
        for streams in x4.iter().take(seq_len) {
            let mut flat = Vec::with_capacity(HC_MULT * H);
            for stream in streams.iter().take(HC_MULT) {
                flat.extend_from_slice(stream);
            }
            let flat_norm = rms_norm_unweighted(&flat, f64::from(RMS_EPS));
            let mix = matvec_f64(head_fn, &flat_norm, HC_MULT, HC_MULT * H);
            let mut reduced = vec![0.0f64; H];
            for s in 0..HC_MULT {
                let w = sigmoid_f64(mix[s] * head_scale + head_base[s]) + f64::from(HC_EPS);
                for d in 0..H {
                    reduced[d] += w * streams[s][d];
                }
            }
            final_hidden.push(rms_norm_vec(&reduced, out_norm, f64::from(RMS_EPS)));
        }
        let last_logits = matvec_f64(lm_head, &final_hidden[seq_len - 1], VOCAB, H);

        CpuForwardResult {
            last_logits,
            final_hidden,
            dsa_kv,
            dsa_last_sparse_keys,
        }
    }

    fn cpu_ihc_pre(
        &self,
        x4: &[Vec<Vec<f64>>],
        hc_fn: &[f64],
        hc_scale: &[f64],
        hc_base: &[f64],
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut cur = Vec::with_capacity(x4.len());
        let mut post = Vec::with_capacity(x4.len());
        for streams in x4 {
            let mut flat = Vec::with_capacity(HC_MULT * H);
            for stream in streams.iter().take(HC_MULT) {
                flat.extend_from_slice(stream);
            }
            let flat_norm = rms_norm_unweighted(&flat, f64::from(RMS_EPS));
            let mix = matvec_f64(hc_fn, &flat_norm, 2 * HC_MULT, HC_MULT * H);
            let mut c_row = vec![0.0f64; H];
            let mut p_row = Vec::with_capacity(HC_MULT);
            for s in 0..HC_MULT {
                let pre_w = sigmoid_f64(mix[s] * hc_scale[0] + hc_base[s]) + f64::from(HC_EPS);
                for d in 0..H {
                    c_row[d] += pre_w * streams[s][d];
                }
                let post_w = sigmoid_f64(mix[HC_MULT + s] * hc_scale[1] + hc_base[HC_MULT + s])
                    * f64::from(HC_MAG)
                    + f64::from(HC_EPS);
                p_row.push(post_w);
            }
            cur.push(c_row);
            post.push(p_row);
        }
        (cur, post)
    }

    fn cpu_ihc_post(x4: &mut [Vec<Vec<f64>>], sub: &[Vec<f64>], post: &[Vec<f64>]) {
        for t in 0..x4.len() {
            for s in 0..HC_MULT {
                let p = post[t][s];
                for d in 0..H {
                    x4[t][s][d] += p * sub[t][d];
                }
            }
        }
    }
}

struct CpuDfly21Ref {
    tensors: BTreeMap<String, Vec<f64>>,
}

impl CpuDfly21Ref {
    fn from_file(path: &Path) -> Self {
        let bytes = fs::read(path).unwrap();
        let file = GgufFile::open(path).unwrap();
        let mut tensors = BTreeMap::new();
        for t in &file.tensors {
            tensors.insert(
                t.name.clone(),
                dequant_gguf_tensor_f64(&file, &bytes, &t.name),
            );
        }
        Self { tensors }
    }

    fn t(&self, name: &str) -> &[f64] {
        self.tensors.get(name).unwrap()
    }

    fn propose(
        &self,
        backbone: &CpuBackboneRef,
        past_kv: &[(Vec<f64>, Vec<f64>)],
        sparse_past_keys: Option<&[usize]>,
        h_prev: &[f64],
        anchor_token: u32,
        n_draft: usize,
    ) -> (Vec<u32>, Vec<f64>, Vec<Vec<f64>>) {
        let eps = f64::from(RMS_EPS);
        let a = past_kv.len();
        let emb_w = backbone.t("token_embd.weight");
        let lm_w = backbone.t("output.weight");
        let emb = |tok: u32| -> &[f64] { &emb_w[(tok as usize) * H..(tok as usize + 1) * H] };

        let mut hidden: Vec<Vec<f64>> = (0..n_draft)
            .map(|j| {
                let tok = if j == 0 { anchor_token } else { MASK_TOK };
                emb(tok).to_vec()
            })
            .collect();

        // 3-slot `fuse012` (`[enorm; hnorm]`).
        let ue = rms_norm_vec(emb(anchor_token), self.t("dfly_fusion_enorm.weight"), eps);
        let uh = rms_norm_vec(h_prev, self.t("dfly_fusion_hnorm.weight"), eps);
        let mut pair = Vec::with_capacity(2 * H);
        pair.extend_from_slice(&ue);
        pair.extend_from_slice(&uh);
        let fused = matvec_f64(self.t("dfly_fusion_eh.weight"), &pair, H, 2 * H);
        let gates = [
            self.t("dfly_fusion_gate.weight"),
            self.t("dfly_fusion_gate1.weight"),
            self.t("dfly_fusion_gate2.weight"),
        ];
        for (j, g) in gates.iter().enumerate() {
            if j < n_draft {
                for d in 0..H {
                    hidden[j][d] += g[d] * fused[d];
                }
            }
        }

        // Layer 0 causal MLA + SwiGLU.
        let attn_in: Vec<Vec<f64>> = hidden
            .iter()
            .map(|r| rms_norm_vec(r, self.t("blk.0.attn_norm.weight"), eps))
            .collect();
        let mut draft_kv = Vec::with_capacity(n_draft);
        let mut q_abs = Vec::with_capacity(n_draft);
        let mut q_pe = Vec::with_capacity(n_draft);
        for (j, attn_row) in attn_in.iter().enumerate().take(n_draft) {
            let pos = a + j;
            let qa = matvec_f64(self.t("blk.0.attn_q_a.weight"), attn_row, Q_LORA, H);
            let qr = rms_norm_vec(&qa, self.t("blk.0.attn_q_a_norm.weight"), eps);
            let qb = matvec_f64(
                self.t("blk.0.attn_q_b.weight"),
                &qr,
                DSA_HEADS * QK_DIM,
                Q_LORA,
            );
            let kb_w = self.t("blk.0.attn_k_b.weight");
            let mut qa_j = Vec::with_capacity(DSA_HEADS);
            let mut qp_j = Vec::with_capacity(DSA_HEADS);
            for hd in 0..DSA_HEADS {
                let q_nope = &qb[hd * QK_DIM..hd * QK_DIM + QK_NOPE];
                let mut qp = qb[hd * QK_DIM + QK_NOPE..(hd + 1) * QK_DIM].to_vec();
                apply_interleaved_rope_f64(&mut qp, pos, THETA_DSA);
                let mut qh = vec![0.0f64; KV_LORA];
                for (c, qh_val) in qh.iter_mut().enumerate().take(KV_LORA) {
                    let base = (hd * KV_LORA + c) * QK_NOPE;
                    *qh_val = dot_f64(&kb_w[base..base + QK_NOPE], q_nope);
                }
                qa_j.push(qh);
                qp_j.push(qp);
            }
            q_abs.push(qa_j);
            q_pe.push(qp_j);

            let kva = matvec_f64(
                self.t("blk.0.attn_kv_a_mqa.weight"),
                attn_row,
                KV_LORA + QK_ROPE,
                H,
            );
            let c_kv = rms_norm_vec(&kva[..KV_LORA], self.t("blk.0.attn_kv_a_norm.weight"), eps);
            let mut k_pe = kva[KV_LORA..].to_vec();
            apply_interleaved_rope_f64(&mut k_pe, pos, THETA_DSA);
            draft_kv.push((c_kv, k_pe));
        }

        let vb_w = self.t("blk.0.attn_v_b.weight");
        let sinks = self.t("blk.0.attn_sinks.weight");
        let scale = 1.0 / (QK_DIM as f64).sqrt();
        for j in 0..n_draft {
            let mut keys: Vec<&(Vec<f64>, Vec<f64>)> = Vec::new();
            if let Some(sp) = sparse_past_keys {
                for &idx in sp {
                    keys.push(&past_kv[idx]);
                }
            } else {
                for entry in past_kv {
                    keys.push(entry);
                }
            }
            for entry in draft_kv.iter().take(j + 1) {
                keys.push(entry);
            }

            let g_raw = matvec_f64(
                self.t("blk.0.attn_gate.weight"),
                &attn_in[j],
                DSA_HEADS * V_DIM,
                H,
            );
            let mut vup = vec![0.0f64; DSA_HEADS * V_DIM];
            for hd in 0..DSA_HEADS {
                let mut scores = Vec::with_capacity(keys.len());
                let mut mx = sinks[hd];
                for (ck, kp) in &keys {
                    let sc = scale * (dot_f64(&q_abs[j][hd], ck) + dot_f64(&q_pe[j][hd], kp));
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let mut denom = (sinks[hd] - mx).exp();
                let mut ctx = vec![0.0f64; KV_LORA];
                for ((ck, _), &sc) in keys.iter().zip(scores.iter()) {
                    let w = (sc - mx).exp();
                    denom += w;
                    for c in 0..KV_LORA {
                        ctx[c] += w * ck[c];
                    }
                }
                for c_val in ctx.iter_mut().take(KV_LORA) {
                    *c_val /= denom;
                }
                for v in 0..V_DIM {
                    let base = (hd * V_DIM + v) * KV_LORA;
                    vup[hd * V_DIM + v] = dot_f64(&vb_w[base..base + KV_LORA], &ctx)
                        * sigmoid_f64(g_raw[hd * V_DIM + v]);
                }
            }
            let o_raw = matvec_f64(
                self.t("blk.0.attn_output.weight"),
                &vup,
                H,
                DSA_HEADS * V_DIM,
            );
            let o_norm = rms_norm_vec(&o_raw, self.t("blk.0.post_attention_norm.weight"), eps);
            let mut h_mid = vec![0.0f64; H];
            for d in 0..H {
                h_mid[d] = hidden[j][d] + o_norm[d];
            }
            let fn_in = rms_norm_vec(&h_mid, self.t("blk.0.ffn_norm.weight"), eps);
            let fg = matvec_f64(self.t("blk.0.ffn_gate.weight"), &fn_in, INTER_DENSE, H);
            let fu = matvec_f64(self.t("blk.0.ffn_up.weight"), &fn_in, INTER_DENSE, H);
            let act: Vec<f64> = fg
                .iter()
                .zip(fu.iter())
                .map(|(&x, &y)| silu_f64(x) * y)
                .collect();
            let fd = matvec_f64(self.t("blk.0.ffn_down.weight"), &act, H, INTER_DENSE);
            for d in 0..H {
                hidden[j][d] = h_mid[d] + fd[d];
            }
        }

        let hf: Vec<Vec<f64>> = hidden
            .iter()
            .map(|r| rms_norm_vec(r, self.t("output_norm.weight"), eps))
            .collect();

        // Autoregressive rank-R logit correction (`[hnorm(Hf[j]); enorm(E(prev))]`).
        let mut prev_tok = anchor_token;
        let mut draft_tokens = Vec::with_capacity(n_draft);
        let mut confs = Vec::with_capacity(n_draft);
        let mut logits_all = Vec::with_capacity(n_draft);
        let scales = self.t("dfly_correction_scale.weight");
        let conf_w = self.t("dfly_confidence.weight");
        let conf_b = self.t("dfly_confidence.bias")[0];

        for j in 0..n_draft {
            let nh = rms_norm_vec(&hf[j], self.t("dfly_correction_hnorm.weight"), eps);
            let ne = rms_norm_vec(emb(prev_tok), self.t("dfly_correction_enorm.weight"), eps);
            let mut p = Vec::with_capacity(2 * H);
            p.extend_from_slice(&nh);
            p.extend_from_slice(&ne);
            let cg = matvec_f64(self.t("dfly_correction_gate.weight"), &p, H, 2 * H);
            let cu = matvec_f64(self.t("dfly_correction_up.weight"), &p, H, 2 * H);
            let act: Vec<f64> = cg
                .iter()
                .zip(cu.iter())
                .map(|(&x, &y)| silu_f64(x) * y)
                .collect();
            let d_raw = matvec_f64(self.t("dfly_correction_down.weight"), &act, DFLY_RANK, H);
            let delta: Vec<f64> = d_raw.iter().map(|&x| x * scales[j]).collect();

            let base_l = matvec_f64(lm_w, &hf[j], VOCAB, H);
            let corr_l = matvec_f64(
                self.t("dfly_correction_out.weight"),
                &delta,
                VOCAB,
                DFLY_RANK,
            );
            let total_l: Vec<f64> = base_l
                .iter()
                .zip(corr_l.iter())
                .map(|(&x, &y)| x + y)
                .collect();

            let mut cin = Vec::with_capacity(H + DFLY_RANK);
            cin.extend_from_slice(&hf[j]);
            cin.extend_from_slice(&delta);
            let conf = sigmoid_f64(dot_f64(conf_w, &cin) + conf_b);
            let best = argmax_f64(&total_l) as u32;

            draft_tokens.push(best);
            confs.push(conf);
            logits_all.push(total_l);
            prev_tok = best;
        }
        (draft_tokens, confs, logits_all)
    }
}

// ---------------------------------------------------------------------------
// Test Group 1: Text Prefill & Decode GPU vs CPU FP64 Parity (Q1_0 + IQ2_S + Dense GGML)
// ---------------------------------------------------------------------------

#[test]
fn gguf_text_prefill_and_decode_parity_q1_0_iq2_s_and_dense_ggml() {
    for (tag, out_ty) in [("iq4xs", GgmlType::Iq4Xs), ("iq3s", GgmlType::Iq3S)] {
        let dir = TempDir::new(&format!("text-{tag}"));
        let bb_path = dir.path().join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
        let eng_path = dir.path().join("Hy4.1-flash-Engram-BF16.gguf");
        let (bb, eng) = build_synthetic_backbone_and_engram(out_ty, 0x1010_0001);
        bb.write_to(&bb_path);
        eng.write_to(&eng_path);

        let cpu_ref = CpuBackboneRef::from_files(&bb_path, &eng_path);
        let mut model = Hy4FlashModel::load_gguf(
            &bb_path,
            &[],
            Hy4OpenOptions::default()
                .with_max_context_tokens(64)
                .with_max_batch_tokens(32)
                .with_residency_policy(ExpertResidencyPolicy::ForceResident),
        )
        .expect("load_gguf backbone");
        assert!(!model.is_expert_streamed());
        assert!(model.weight_identity().is_some());

        // Prefill 6 tokens (includes a regular sequence + dead token at pos 3).
        let prompt = [5u32, 17, 42, DEAD_TOK, 91, 13];
        let mut session = model.new_session_with_context(64).unwrap();
        let gpu_prefill = model
            .forward(&mut session, &prompt, Hy4LogitMode::LastToken)
            .unwrap();
        let cpu_prefill = cpu_ref.forward(&prompt);
        let cos = cosine_sim_f32_f64(&gpu_prefill, &cpu_prefill.last_logits);
        assert!(cos >= 0.9999, "{tag} prefill cos_sim={cos:.6} < 0.9999");
        assert_eq!(
            argmax_f32(&gpu_prefill),
            argmax_f64(&cpu_prefill.last_logits),
            "{tag} prefill top-1 mismatch"
        );

        // Multi-step decode parity (3 steps).
        let mut history = prompt.to_vec();
        for step in 0..3u32 {
            let next_tok = 30 + step * 7;
            history.push(next_tok);
            let gpu_dec = model
                .forward(&mut session, &[next_tok], Hy4LogitMode::LastToken)
                .unwrap();
            let cpu_dec = cpu_ref.forward(&history);
            let cos_d = cosine_sim_f32_f64(&gpu_dec, &cpu_dec.last_logits);
            assert!(
                cos_d >= 0.9999,
                "{tag} decode step {step} cos_sim={cos_d:.6} < 0.9999"
            );
            assert_eq!(
                argmax_f32(&gpu_dec),
                argmax_f64(&cpu_dec.last_logits),
                "{tag} decode step {step} top-1 mismatch"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Test Group 2: FullResident vs Streamed (`RawSplit` MoeSlotPool) Parity & Promotion
// ---------------------------------------------------------------------------

#[test]
fn gguf_full_resident_vs_streamed_raw_split_parity_and_promotion() {
    let dir = TempDir::new("stream-parity");
    let bb_path = dir.path().join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    let eng_path = dir.path().join("Hy4.1-flash-Engram-BF16.gguf");
    let (bb, eng) = build_synthetic_backbone_and_engram(GgmlType::Iq4Xs, 0x2020_0002);
    bb.write_to(&bb_path);
    eng.write_to(&eng_path);

    let prompt = [7u32, 19, 31, 43, 55, 67, 79, 91];
    let decode_toks = [103u32, 115, 127];

    let weights_info = Hy4GgufWeights::open(&bb_path).unwrap();
    let full_routed_bytes = weights_info.routed_expert_weight_bytes() as usize;
    // 2 MoE layers (layers 1 & 2), `N_EXPERTS = 4` experts/layer -> cap to 50% of routed
    // bytes (= 2 slots/layer) to force eviction on every step, cap to 100% of routed bytes
    // to exercise demand-paged identity-slot streaming, and use uncapped `Auto` to verify
    // automatic zero-copy `FullResident` promotion when full weights fit UMA.
    let two_slot_cap = full_routed_bytes / 2;

    let mut resident = Hy4FlashModel::load_gguf(
        &bb_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(32)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    let mut auto_resident = Hy4FlashModel::load_gguf(
        &bb_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(32)
            .with_residency_policy(ExpertResidencyPolicy::Auto),
    )
    .unwrap();
    let mut streamed_evict = Hy4FlashModel::load_gguf(
        &bb_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(32)
            .with_residency_policy(ExpertResidencyPolicy::CappedBytes(two_slot_cap)),
    )
    .unwrap();
    let mut streamed_promote = Hy4FlashModel::load_gguf(
        &bb_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(32)
            .with_residency_policy(ExpertResidencyPolicy::CappedBytes(full_routed_bytes)),
    )
    .unwrap();

    assert!(!resident.is_expert_streamed());
    assert!(
        !auto_resident.is_expert_streamed(),
        "uncapped Auto GGUF must promote directly to zero-copy FullResident when all experts fit"
    );
    assert!(streamed_evict.is_expert_streamed());
    assert!(streamed_promote.is_expert_streamed());

    let mut s_res = resident.new_session_with_context(64).unwrap();
    let mut s_auto = auto_resident.new_session_with_context(64).unwrap();
    let mut s_ev = streamed_evict.new_session_with_context(64).unwrap();
    let mut s_pr = streamed_promote.new_session_with_context(64).unwrap();

    let l_res = resident
        .forward(&mut s_res, &prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let l_auto = auto_resident
        .forward(&mut s_auto, &prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let l_ev = streamed_evict
        .forward(&mut s_ev, &prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let l_pr = streamed_promote
        .forward(&mut s_pr, &prompt, Hy4LogitMode::LastToken)
        .unwrap();

    for (label, cand) in [
        ("auto_zero_copy", &l_auto),
        ("evict2", &l_ev),
        ("promote4", &l_pr),
    ] {
        let max_abs = l_res
            .iter()
            .zip(cand.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-4,
            "prefill {label} diverged from FullResident: max_abs={max_abs}"
        );
        assert_eq!(argmax_f32(&l_res), argmax_f32(cand));
    }

    for &tok in &decode_toks {
        let d_res = resident
            .forward(&mut s_res, &[tok], Hy4LogitMode::LastToken)
            .unwrap();
        let d_auto = auto_resident
            .forward(&mut s_auto, &[tok], Hy4LogitMode::LastToken)
            .unwrap();
        let d_ev = streamed_evict
            .forward(&mut s_ev, &[tok], Hy4LogitMode::LastToken)
            .unwrap();
        let d_pr = streamed_promote
            .forward(&mut s_pr, &[tok], Hy4LogitMode::LastToken)
            .unwrap();
        for (label, cand) in [
            ("auto_zero_copy", &d_auto),
            ("evict2", &d_ev),
            ("promote4", &d_pr),
        ] {
            let max_abs = d_res
                .iter()
                .zip(cand.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 1e-4,
                "decode {label} diverged from FullResident: max_abs={max_abs}"
            );
            assert_eq!(argmax_f32(&d_res), argmax_f32(cand));
        }
    }
}

// ---------------------------------------------------------------------------
// Test Group 3: DSA Sparse Crossing (> index_topk), SWA Wrap, & Prefix Checkpoint Parity
// ---------------------------------------------------------------------------

#[test]
fn gguf_dsa_sparse_crossing_swa_wrap_and_prefix_checkpoint_parity() {
    let dir = TempDir::new("dsa-sparse");
    let bb_path = dir.path().join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    let eng_path = dir.path().join("Hy4.1-flash-Engram-BF16.gguf");
    let (bb, eng) = build_synthetic_backbone_and_engram(GgmlType::Iq4Xs, 0x3030_0003);
    bb.write_to(&bb_path);
    eng.write_to(&eng_path);

    let cpu_ref = CpuBackboneRef::from_files(&bb_path, &eng_path);
    let mut model = Hy4FlashModel::load_gguf(
        &bb_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(32)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();

    // 28 tokens (> IDX_TOPK = 16, > SWA_WINDOW = 16, 7 completed 4-token IndexPool groups).
    let seq: Vec<u32> = (0..28u32).map(|i| 4 + ((i * 11) % 200)).collect();
    let mut sess = model.new_session_with_context(64).unwrap();
    let gpu_prefill20 = model
        .forward(&mut sess, &seq[..20], Hy4LogitMode::LastToken)
        .unwrap();
    let cpu_20 = cpu_ref.forward(&seq[..20]);
    let cos20 = cosine_sim_f32_f64(&gpu_prefill20, &cpu_20.last_logits);
    assert!(
        cos20 >= 0.9999,
        "DSA sparse T=20 cos_sim={cos20:.6} < 0.9999"
    );
    assert_eq!(argmax_f32(&gpu_prefill20), argmax_f64(&cpu_20.last_logits));

    // Save prefix checkpoint at pos=20, serialize/deserialize round-trip, restore into a fresh session.
    let ckpt = sess.snapshot_checkpoint();
    let ckpt_bytes = ckpt.to_bytes();
    let restored_ckpt = Hy4Checkpoint::from_bytes(&ckpt_bytes).unwrap();
    let mut restored_sess = model.new_session_with_context(64).unwrap();
    restored_sess.restore_checkpoint(&restored_ckpt).unwrap();

    // Continue both sessions through pos 28 (crossing pool boundaries and SWA wrap).
    for pos in 20..28 {
        let tok = seq[pos];
        let l_orig = model
            .forward(&mut sess, &[tok], Hy4LogitMode::LastToken)
            .unwrap();
        let l_rest = model
            .forward(&mut restored_sess, &[tok], Hy4LogitMode::LastToken)
            .unwrap();
        let max_diff = l_orig
            .iter()
            .zip(l_rest.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "prefix checkpoint replay drifted at pos={pos}: max_diff={max_diff}"
        );
        let cpu_step = cpu_ref.forward(&seq[..=pos]);
        let cos_s = cosine_sim_f32_f64(&l_orig, &cpu_step.last_logits);
        assert!(
            cos_s >= 0.9999,
            "DSA sparse decode pos={pos} cos_sim={cos_s:.6} < 0.9999"
        );
        assert_eq!(argmax_f32(&l_orig), argmax_f64(&cpu_step.last_logits));
    }
}

// ---------------------------------------------------------------------------
// Test Group 4: External BF16 Engram LRU, Dead-Token Masking, UMA Exclusion, & Negative Controls
// ---------------------------------------------------------------------------

#[test]
fn gguf_external_bf16_engram_lru_dead_token_masking_and_negative_controls() {
    let dir = TempDir::new("engram-nvme");
    let bb_path = dir.path().join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    let eng_path = dir.path().join("Hy4.1-flash-Engram-BF16.gguf");
    let (bb, eng) = build_synthetic_backbone_and_engram(GgmlType::Iq4Xs, 0x4040_0004);
    bb.write_to(&bb_path);
    eng.write_to(&eng_path);

    // 1. UMA exclusion check: Engram bytes live on NVMe (`engram_disk_bytes > 0`) and are
    //    strictly excluded from GPU weight accounting.
    let weights = Hy4GgufWeights::open(&bb_path).unwrap();
    assert!(weights.engram_disk_bytes() > 0);
    assert_eq!(weights.engram_gguf_path(), Some(eng_path.as_path()));
    let model = Hy4FlashModel::load_gguf(
        &bb_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(16)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    assert!(
        (model.resident_weight_bytes() as u64) < weights.gpu_weight_bytes() + 1024 * 1024,
        "resident GPU weight bytes must not map external Engram table into UMA"
    );

    // 2. Byte-budgeted host LRU eviction and hit-rate check (3 rows).
    let row_bytes = ENGRAM_ROW_DIM * std::mem::size_of::<u16>();
    let store =
        EngramStore::open_gguf_bf16(&eng_path, &[1], ENGRAM_ROW_DIM, 10, 3 * row_bytes).unwrap();
    let mut dst = vec![0u8; 5 * row_bytes];
    store
        .fetch_rows_into(1, &[0, 1, 2, 3, 4], &mut dst)
        .unwrap();
    let stats1 = store.cache_stats();
    assert_eq!(stats1.misses, 5);
    assert!(
        stats1.evictions >= 2,
        "expected LRU evictions, got {stats1:?}"
    );
    // Re-fetching the 3 most-recent rows `[2, 3, 4]` must hit 100% cache!
    let mut dst3 = vec![0u8; 3 * row_bytes];
    store.fetch_rows_into(1, &[2, 3, 4], &mut dst3).unwrap();
    let stats2 = store.cache_stats();
    assert_eq!(stats2.hits - stats1.hits, 3);
    assert_eq!(stats2.misses, stats1.misses);

    // 3. Dead token (`DEAD_TOK`, `token_map == -1`) zeroes out Engram delta completely
    //    (verifies zero `engram_kv_b` bias leak!).
    let mut model = model;
    let mut sess = model.new_session_with_context(64).unwrap();
    let insp = model
        .forward_inspect(&mut sess, &[10, DEAD_TOK, IMG_PAD_TOK])
        .unwrap();
    // Layer 1 has Engram: compare `post_engram_4stream` against Layer 0's `post_mlp_state`.
    let l0_out = &insp.layers[0].post_mlp_state;
    let l1_eng = insp.layers[1]
        .post_engram_4stream
        .as_ref()
        .expect("layer 1 must report post_engram_4stream");
    let row_floats = HC_MULT * H;
    // Token 0 (valid text) MUST receive a non-zero Engram delta.
    let diff_valid: f32 = l0_out[..row_floats]
        .iter()
        .zip(l1_eng[..row_floats].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_valid > 1e-4,
        "valid text token received zero Engram delta"
    );
    // Token 1 (dead token) and Token 2 (vision pad) MUST receive exact ZERO Engram delta!
    for tok_pos in [1usize, 2usize] {
        let diff_masked: f32 = l0_out[tok_pos * row_floats..(tok_pos + 1) * row_floats]
            .iter()
            .zip(l1_eng[tok_pos * row_floats..(tok_pos + 1) * row_floats].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            diff_masked, 0.0,
            "masked/dead token {tok_pos} leaked Engram delta (max_diff={diff_masked})"
        );
    }

    // 4. Negative control: missing companion Engram GGUF fails closed.
    let lonely_dir = TempDir::new("engram-missing");
    let lonely_bb = lonely_dir.path().join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    bb.write_to(&lonely_bb);
    let err = Hy4GgufWeights::open(&lonely_bb).expect_err("missing Engram must fail closed");
    assert!(
        matches!(
            err,
            WeightsError::MissingCompanionFile { kind: "engram", .. }
        ),
        "expected MissingCompanionFile, got {err}"
    );

    // 5. Negative control: truncated Engram shard fails closed with `EngramError::InvalidShape`.
    let trunc_path = dir.path().join("truncated-engram.gguf");
    let mut eng_bytes = eng.build_bytes();
    eng_bytes.truncate(eng_bytes.len() - 64);
    fs::write(&trunc_path, &eng_bytes).unwrap();
    let trunc_err = EngramStore::open_gguf_bf16(&trunc_path, &[1], ENGRAM_ROW_DIM, 10, 4096)
        .err()
        .expect("truncated Engram must fail");
    assert!(
        matches!(trunc_err, EngramError::InvalidShape { .. }),
        "expected EngramError::InvalidShape on truncated shard, got {trunc_err}"
    );

    // 6. Negative control: wrong Engram width (`row_dim = 64 != 96`) fails closed with `InvalidShape`.
    let bad_width_err = EngramStore::open_gguf_bf16(&eng_path, &[1], 64, 10, 4096)
        .err()
        .expect("wrong row_dim must fail");
    assert!(
        matches!(bad_width_err, EngramError::InvalidShape { .. }),
        "expected EngramError::InvalidShape on wrong row_dim, got {bad_width_err}"
    );
}

// ---------------------------------------------------------------------------
// Test Group 5: Vision `mmproj` Parity (`BF16` & `Q8_0` + Unaligned `F16` `ffn_down`)
// ---------------------------------------------------------------------------

#[test]
fn gguf_mmproj_vision_parity_bf16_and_q8_0_with_unaligned_f16_ffn_down() {
    let dir = TempDir::new("mmproj-parity");
    let bb_path = dir.path().join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    let eng_path = dir.path().join("Hy4.1-flash-Engram-BF16.gguf");
    let mm_bf16_path = dir.path().join("mmproj-Hy4.1-flash-BF16.gguf");
    let mm_q8_path = dir.path().join("mmproj-Hy4.1-flash-Q8_0.gguf");

    let (bb, eng) = build_synthetic_backbone_and_engram(GgmlType::Iq4Xs, 0x5050_0005);
    bb.write_to(&bb_path);
    eng.write_to(&eng_path);
    build_synthetic_mmproj(false, 0x5151_0001).write_to(&mm_bf16_path);
    build_synthetic_mmproj(true, 0x5151_0002).write_to(&mm_q8_path);

    // Deterministic 16x16 RGB image -> 4x4 patches -> 2x2 merged cells -> 2*(2+1) = 6 visual tokens.
    let mut rgb = Vec::with_capacity(16 * 16 * 3);
    for y in 0..16u8 {
        for x in 0..16u8 {
            rgb.push(x.wrapping_mul(15));
            rgb.push(y.wrapping_mul(15));
            rgb.push(x.wrapping_add(y).wrapping_mul(7));
        }
    }
    let mm_weights =
        Hy4GgufWeights::open_with_auxiliary(&bb_path, std::slice::from_ref(&mm_bf16_path)).unwrap();
    let vis_cfg = mm_weights
        .config()
        .vision
        .as_ref()
        .expect("mmproj populates vision config");
    let prepared = prepare_rgb_image(vis_cfg, &rgb, 16, 16, 3, 64, 4096).unwrap();

    for (label, mm_path) in [("bf16", &mm_bf16_path), ("q8_0_f16_down", &mm_q8_path)] {
        let cpu_tower = Hy4CpuVisionTower::from_mmproj_gguf(mm_path, H).unwrap();
        let cpu_out = cpu_tower.forward(&prepared).unwrap();

        let weights =
            Hy4GgufWeights::open_with_auxiliary(&bb_path, std::slice::from_ref(mm_path)).unwrap();
        let device = Device::open(&weights.required_kernels()).unwrap();
        let gpu_enc = Hy4VisionEncoder::open_mmproj_gguf(&device, mm_path, H).unwrap();
        let gpu_out = gpu_enc.encode_image_f32(&device, &prepared).unwrap();

        assert_eq!(gpu_out.len(), cpu_out.len());
        let cpu_f64: Vec<f64> = cpu_out.iter().map(|&v| f64::from(v)).collect();
        let cos = cosine_sim_f32_f64(&gpu_out, &cpu_f64);
        let max_abs = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos >= 0.9999 && max_abs < 1e-3,
            "mmproj {label} parity failed: cos={cos:.6}, max_abs={max_abs:.6}"
        );
    }

    // End-to-end multimodal `Hy4FlashModel::load_gguf` with lazy `mmproj` & 3D MRoPE!
    let mut model = Hy4FlashModel::load_gguf(
        &bb_path,
        std::slice::from_ref(&mm_q8_path),
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(32)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    assert_eq!(model.vision_resident_weight_bytes(), 0);
    let vis_buf = model.encode_image(&prepared).unwrap();
    assert!(model.vision_resident_weight_bytes() > 0);

    let vis_toks = prepared.grid.visual_token_count();
    let mut prompt = vec![5u32, IMG_START_TOK];
    prompt.resize(prompt.len() + vis_toks, IMG_PAD_TOK);
    prompt.push(IMG_END_TOK);
    prompt.push(19);
    let mrope = build_hy4_mrope_positions(&prompt, IMG_PAD_TOK, None, &[prepared.grid]).unwrap();
    let special = Hy4VisionSpecialTokens::from_config(model.config());
    assert!(special.is_vision_token(IMG_PAD_TOK));

    let mut sess = model.new_session_with_context(64).unwrap();
    let mm_logits = model
        .forward_multimodal(
            &mut sess,
            &prompt,
            Hy4MultimodalInput {
                mrope: &mrope,
                visual_embeddings: &vis_buf,
            },
            Hy4LogitMode::LastToken,
        )
        .unwrap();
    assert_eq!(mm_logits.len(), VOCAB);
    assert!(mm_logits.iter().all(|v| v.is_finite()));
    let dec_logits = model
        .forward(&mut sess, &[23], Hy4LogitMode::LastToken)
        .unwrap();
    assert!(dec_logits.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// Test Group 6: `DFly2.1` (`schema_version = 2`) Parity, Lossless Spec Decode, & Negative Controls
// ---------------------------------------------------------------------------

#[test]
fn gguf_dfly2_1_bf16_and_q8_0_parity_lossless_spec_decode_and_negative_controls() {
    let dir = TempDir::new("dfly21-parity");
    let bb_path = dir.path().join("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf");
    let eng_path = dir.path().join("Hy4.1-flash-Engram-BF16.gguf");
    let dfly_bf16_path = dir.path().join("dfly-Hy4.1-flash-BF16.gguf");
    let dfly_q8_path = dir.path().join("dfly-Hy4.1-flash-Q8_0.gguf");
    let dfly_boost_path = dir.path().join("dfly-boost-BF16.gguf");

    let (bb, eng) = build_synthetic_backbone_and_engram(GgmlType::Iq4Xs, 0x6060_0006);
    bb.write_to(&bb_path);
    eng.write_to(&eng_path);
    build_synthetic_dfly21(false, 0x6161_0001, None).write_to(&dfly_bf16_path);
    build_synthetic_dfly21(true, 0x6161_0002, None).write_to(&dfly_q8_path);

    let cpu_bb = CpuBackboneRef::from_files(&bb_path, &eng_path);
    let mut model = Hy4FlashModel::load_gguf(
        &bb_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(32)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();

    // Auto-discovery must prefer BF16 over Q8_0.
    match discover_dfly2_gguf(&bb_path, &[], model.config()) {
        Dfly2GgufDiscovery::Found { path, config, .. } => {
            assert_eq!(path, dfly_bf16_path);
            assert_eq!(config.schema_version, 2);
            assert_eq!(config.block_size, DFLY_BLOCK_SIZE);
        }
        other => panic!("expected BF16 DFly2.1 Found, got {other:?}"),
    }

    // Verify BF16 AND Q8_0 `DFly2.1` full-vocab logits, confidence, & anchor-first proposals vs CPU FP64!
    for (label, dfly_path) in [("bf16", &dfly_bf16_path), ("q8_0", &dfly_q8_path)] {
        let mut drafter = Dfly2Drafter::open_gguf(model.device(), dfly_path, &model).unwrap();
        let cpu_dfly = CpuDfly21Ref::from_file(dfly_path);

        // Test both short (`pos = 6 <= IDX_TOPK`) and sparse (`pos = 20 > IDX_TOPK`) regimes!
        for seq_len in [6usize, 20usize] {
            let prompt: Vec<u32> = (0..seq_len as u32).map(|i| 6 + ((i * 9) % 200)).collect();
            let mut sess = model.new_session_with_context(64).unwrap();
            sess.enable_dfly_capture(model.device(), drafter.target_index_layers(), IDX_TOPK)
                .unwrap();
            let pre_logits = model
                .forward(&mut sess, &prompt, Hy4LogitMode::LastToken)
                .unwrap();
            let anchor = argmax_f32(&pre_logits) as u32;

            // Snapshot session checkpoint bytes before drafting to verify ZERO target KV mutation.
            let ckpt_before = sess.snapshot_checkpoint().to_bytes();

            let insp = drafter
                .inspect_v2_proposals(&model, &sess, anchor, 5)
                .unwrap();
            assert_eq!(insp.draft_tokens.len(), 5);
            assert_eq!(insp.confidences.len(), 5);

            // Assert session KV & state remained byte-for-byte identical after drafting!
            let ckpt_after = sess.snapshot_checkpoint().to_bytes();
            assert_eq!(
                ckpt_before, ckpt_after,
                "DFly2.1 {label} mutated target session state at seq_len={seq_len}"
            );

            let cpu_pre = cpu_bb.forward(&prompt);
            let past_kv = cpu_pre.dsa_kv.get(&2).unwrap();
            let sparse_keys = cpu_pre
                .dsa_last_sparse_keys
                .get(&2)
                .and_then(|o| o.as_deref());
            let (cpu_toks, cpu_confs, cpu_logits) = cpu_dfly.propose(
                &cpu_bb,
                past_kv,
                sparse_keys,
                &cpu_pre.final_hidden[seq_len - 1],
                anchor,
                5,
            );
            for j in 0..5 {
                let cos = cosine_sim_f32_f64(&insp.logits[j], &cpu_logits[j]);
                assert!(
                    cos >= 0.9999,
                    "DFly2.1 {label} seq_len={seq_len} slot={j} cos_sim={cos:.6} < 0.9999"
                );
                assert_eq!(
                    insp.draft_tokens[j], cpu_toks[j],
                    "DFly2.1 {label} seq_len={seq_len} slot={j} draft token mismatch"
                );
                let c_diff = (f64::from(insp.confidences[j]) - cpu_confs[j]).abs();
                let conf_tol = if label == "bf16" { 1e-3 } else { 5e-3 };
                assert!(
                    c_diff < conf_tol,
                    "DFly2.1 {label} seq_len={seq_len} slot={j} confidence diff={c_diff:.6} >= {conf_tol}"
                );
            }
        }
    }

    // Verify exact full-vocab `(W_lm @ Hf) + (W_corr_out @ delta)` promotes a token outside
    // `W_lm @ Hf`'s top-8 to rank #1!
    let base_prompt = [8u32, 14, 22, 30, 38, 46];
    let mut sess_b = model.new_session_with_context(64).unwrap();
    sess_b
        .enable_dfly_capture(model.device(), &[2], IDX_TOPK)
        .unwrap();
    let base_out = model
        .forward(&mut sess_b, &base_prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let anchor_b = argmax_f32(&base_out) as u32;
    let mut ranked: Vec<(usize, f32)> = base_out.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let low_ranked_tok = ranked[200].0; // Far outside top-8 of base logits!
    build_synthetic_dfly21(false, 0x6262_0003, Some(low_ranked_tok)).write_to(&dfly_boost_path);
    let mut boost_drafter =
        Dfly2Drafter::open_gguf(model.device(), &dfly_boost_path, &model).unwrap();
    let boost_insp = boost_drafter
        .inspect_v2_proposals(&model, &sess_b, anchor_b, 2)
        .unwrap();
    let cpu_boost = CpuDfly21Ref::from_file(&dfly_boost_path);
    let cpu_pre_b = cpu_bb.forward(&base_prompt);
    let (cpu_b_toks, _, cpu_b_logits) = cpu_boost.propose(
        &cpu_bb,
        cpu_pre_b.dsa_kv.get(&2).unwrap(),
        None,
        &cpu_pre_b.final_hidden[base_prompt.len() - 1],
        anchor_b,
        2,
    );
    assert_eq!(boost_insp.draft_tokens[0], cpu_b_toks[0]);
    assert!(cosine_sim_f32_f64(&boost_insp.logits[0], &cpu_b_logits[0]) >= 0.9999);

    // End-to-end lossless greedy speculative decode vs non-speculative greedy decode
    // crossing `IDX_TOPK = 16`!
    let mut spec_drafter =
        Dfly2Drafter::open_gguf(model.device(), &dfly_bf16_path, &model).unwrap();
    let seed_prompt: Vec<u32> = (0..12u32).map(|i| 10 + i * 5).collect();
    let decode_steps = 10usize;

    // Baseline non-speculative greedy decode.
    let mut s_base = model.new_session_with_context(64).unwrap();
    let mut logits = model
        .forward(&mut s_base, &seed_prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let mut base_emitted = Vec::with_capacity(decode_steps);
    let mut tok = argmax_f32(&logits) as u32;
    base_emitted.push(tok);
    while base_emitted.len() < decode_steps {
        logits = model
            .forward(&mut s_base, &[tok], Hy4LogitMode::LastToken)
            .unwrap();
        tok = argmax_f32(&logits) as u32;
        base_emitted.push(tok);
    }

    // Speculative DFly2.1 greedy decode.
    let mut s_spec = model.new_session_with_context(64).unwrap();
    s_spec
        .enable_dfly_capture(model.device(), spec_drafter.target_index_layers(), IDX_TOPK)
        .unwrap();
    let init_logits = model
        .forward(&mut s_spec, &seed_prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let mut spec_emitted = Vec::with_capacity(decode_steps);
    let mut anchor = argmax_f32(&init_logits) as u32;
    spec_emitted.push(anchor);
    while spec_emitted.len() < decode_steps {
        let tree = spec_drafter
            .draft_tree(
                &model,
                &s_spec,
                anchor,
                Dfly2DraftOptions {
                    max_verify_nodes: 6,
                    enable_tree: false,
                    ..Dfly2DraftOptions::default()
                },
            )
            .unwrap();
        let verify_logits = model
            .forward_tree_verify(&mut s_spec, &tree.tokens, &tree.parents)
            .unwrap();
        let argmax: Vec<u32> = (0..tree.len())
            .map(|r| argmax_f32(&verify_logits[r * VOCAB..(r + 1) * VOCAB]) as u32)
            .collect();
        let (acc_nodes, emitted) = tree.verify_greedy(&argmax, |_| false);
        model
            .commit_tree_path(&mut s_spec, &tree.tokens, &acc_nodes, tree.is_branched)
            .unwrap();
        for &et in &emitted {
            if spec_emitted.len() < decode_steps {
                spec_emitted.push(et);
            }
            anchor = et;
        }
    }
    assert_eq!(
        spec_emitted, base_emitted,
        "DFly2.1 speculative decode diverged from lossless greedy baseline"
    );

    // Fail-closed negative controls on `Dfly2Config::from_gguf` & `Dfly2Drafter::open_gguf`.
    let neg_cases: Vec<GgufNegCase<'_>> = vec![
        (
            "schema_version=3",
            Box::new(|b| b.set_kv("hy_v4_next_dfly.schema_version", GgufMetadataValue::U32(3))),
        ),
        (
            "unknown_mtp_fusion",
            Box::new(|b| {
                b.set_kv(
                    "hy_v4_next_dfly.mtp_fusion",
                    GgufMetadataValue::String("fuse0123".to_string()),
                )
            }),
        ),
        (
            "cross_wired_v2_slot0",
            Box::new(|b| {
                b.set_kv(
                    "hy_v4_next_dfly.mtp_fusion",
                    GgufMetadataValue::String("slot0".to_string()),
                )
            }),
        ),
        (
            "swa_target_kv_layer",
            Box::new(|b| {
                b.set_kv(
                    "hy_v4_next_dfly.target_kv_layers",
                    GgufMetadataValue::Array(GgufMetadataArray::I32(vec![0])),
                );
                b.set_kv(
                    "hy_v4_next_dfly.target_index_layers",
                    GgufMetadataValue::Array(GgufMetadataArray::I32(vec![0])),
                );
            }),
        ),
        (
            "bad_target_layer_ids",
            Box::new(|b| {
                b.set_kv(
                    "hy_v4_next_dfly.target_layer_ids",
                    GgufMetadataValue::Array(GgufMetadataArray::I32(vec![1])),
                )
            }),
        ),
        (
            "missing_confidence_bias",
            Box::new(|b| b.remove_tensor("dfly_confidence.bias")),
        ),
    ];
    for (label, mutate) in neg_cases {
        let mut bad = build_synthetic_dfly21(false, 0x6969_0001, None);
        mutate(&mut bad);
        let p = dir.path().join(format!("dfly-bad-{label}.gguf"));
        bad.write_to(&p);
        let res = Dfly2Drafter::open_gguf(model.device(), &p, &model);
        assert!(
            res.is_err(),
            "DFly2.1 negative control '{label}' unexpectedly succeeded"
        );
    }
    // Also verify `Dfly2Config::from_gguf` directly rejects bad MRoPE sections.
    let mut bad_mrope = build_synthetic_dfly21(false, 0x6969_0002, None);
    bad_mrope.set_kv(
        "hy_v4_next_dfly.source_mrope_sections",
        GgufMetadataValue::Array(GgufMetadataArray::I32(vec![10, 10, 10])),
    );
    let mrope_path = dir.path().join("dfly-bad-mrope.gguf");
    bad_mrope.write_to(&mrope_path);
    let mrope_file = GgufFile::open(&mrope_path).unwrap();
    assert!(Dfly2Config::from_gguf(&mrope_file).is_err());
}

// ---------------------------------------------------------------------------
// Test Group 7: Norm Centering & Perturbation Negative Controls
// ---------------------------------------------------------------------------

#[test]
fn gguf_norm_centering_and_perturbation_negative_controls() {
    let dir = TempDir::new("neg-controls");
    let eng_path = dir.path().join("Hy4.1-flash-Engram-BF16.gguf");
    let (base_bb, eng) = build_synthetic_backbone_and_engram(GgmlType::Iq4Xs, 0x7070_0007);
    eng.write_to(&eng_path);

    // 1. Zero-centered `blk.0.attn_norm.weight` (`mean ~ 0.0`, `pos_frac = 0.5`) MUST fail closed!
    let mut zero_attn = base_bb.clone();
    let zero_centered: Vec<f32> = (0..H)
        .map(|i| if i % 2 == 0 { 0.05 } else { -0.05 })
        .collect();
    zero_attn.replace_payload("blk.0.attn_norm.weight", f32_vec_bytes(&zero_centered));
    let p_za = dir.path().join("zero-attn.gguf");
    zero_attn.write_to(&p_za);
    let err_za = Hy4GgufWeights::open(&p_za).expect_err("zero-centered attn_norm must fail");
    assert!(
        matches!(err_za, WeightsError::InvalidNormCentering { .. }),
        "expected InvalidNormCentering, got {err_za}"
    );

    // 2. Zero-centered `output_norm.weight` MUST fail closed!
    let mut zero_out = base_bb.clone();
    zero_out.replace_payload("output_norm.weight", f32_vec_bytes(&zero_centered));
    let p_zo = dir.path().join("zero-out.gguf");
    zero_out.write_to(&p_zo);
    let err_zo = Hy4GgufWeights::open(&p_zo).expect_err("zero-centered output_norm must fail");
    assert!(
        matches!(err_zo, WeightsError::InvalidNormCentering { .. }),
        "expected InvalidNormCentering, got {err_zo}"
    );

    // 3. Perturbing a `Q1_0` expert block must be detected immediately against CPU FP64 reference!
    let clean_path = dir.path().join("clean.gguf");
    base_bb.write_to(&clean_path);
    let cpu_clean = CpuBackboneRef::from_files(&clean_path, &eng_path);

    let mut perturbed = base_bb.clone();
    let mut q1_bytes = perturbed
        .tensors
        .iter()
        .find(|t| t.name == "blk.1.ffn_gate_exps.weight")
        .unwrap()
        .payload
        .clone();
    // Flip sign bits across every Q1_0 block so all routed experts in layer 1 invert!
    for blk in q1_bytes.as_chunks_mut::<18>().0 {
        for b in &mut blk[2..18] {
            *b = !*b;
        }
    }
    perturbed.replace_payload("blk.1.ffn_gate_exps.weight", q1_bytes);
    let pert_path = dir.path().join("perturbed-q1.gguf");
    perturbed.write_to(&pert_path);
    let mut pert_model = Hy4FlashModel::load_gguf(
        &pert_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(16)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    let mut sess = pert_model.new_session_with_context(64).unwrap();
    let prompt = [5u32, 17, 42, 91];
    let pert_logits = pert_model
        .forward(&mut sess, &prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let clean_cpu = cpu_clean.forward(&prompt);
    let cos_pert = cosine_sim_f32_f64(&pert_logits, &clean_cpu.last_logits);
    assert!(
        cos_pert < 0.999,
        "Q1_0 perturbation went undetected (cos_sim={cos_pert:.6})"
    );

    // 4a. Negative control: swapping `blk.0.post_attention_norm.weight` (`UnitScalePositive`)
    //     with `blk.0.ffn_norm.weight` (`SmallPositivePreNorm`, Landmine A) MUST be caught at
    //     load time by per-class norm validation!
    let mut swapped_l0 = base_bb.clone();
    let pa0 = swapped_l0
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.post_attention_norm.weight")
        .unwrap()
        .payload
        .clone();
    let fnm0 = swapped_l0
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_norm.weight")
        .unwrap()
        .payload
        .clone();
    swapped_l0.replace_payload("blk.0.post_attention_norm.weight", fnm0);
    swapped_l0.replace_payload("blk.0.ffn_norm.weight", pa0);
    let swap_l0_path = dir.path().join("swapped-norms-l0.gguf");
    swapped_l0.write_to(&swap_l0_path);
    let err_swap_l0 = Hy4GgufWeights::open(&swap_l0_path)
        .expect_err("swapping UnitScalePositive post_attention_norm with SmallPositivePreNorm ffn_norm must fail closed");
    assert!(
        matches!(err_swap_l0, WeightsError::InvalidNormCentering { .. }),
        "expected InvalidNormCentering on swapped L0 norms, got {err_swap_l0}"
    );

    // 4b. Negative control: swapping two `UnitScalePositive` norms on Layer 1
    //     (`blk.1.post_attention_norm.weight` <-> `blk.1.post_ffw_norm.weight`, different
    //     mean scales) passes load-time checks and MUST be detected against CPU FP64 ref!
    let mut swapped_l1 = base_bb.clone();
    let pa1 = swapped_l1
        .tensors
        .iter()
        .find(|t| t.name == "blk.1.post_attention_norm.weight")
        .unwrap()
        .payload
        .clone();
    let pf1 = swapped_l1
        .tensors
        .iter()
        .find(|t| t.name == "blk.1.post_ffw_norm.weight")
        .unwrap()
        .payload
        .clone();
    swapped_l1.replace_payload("blk.1.post_attention_norm.weight", pf1);
    swapped_l1.replace_payload("blk.1.post_ffw_norm.weight", pa1);
    let swap_l1_path = dir.path().join("swapped-norms-l1.gguf");
    swapped_l1.write_to(&swap_l1_path);
    let mut swap_model = Hy4FlashModel::load_gguf(
        &swap_l1_path,
        &[],
        Hy4OpenOptions::default()
            .with_max_context_tokens(64)
            .with_max_batch_tokens(16)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .unwrap();
    let mut swap_sess = swap_model.new_session_with_context(64).unwrap();
    let swap_logits = swap_model
        .forward(&mut swap_sess, &prompt, Hy4LogitMode::LastToken)
        .unwrap();
    let cos_swap = cosine_sim_f32_f64(&swap_logits, &clean_cpu.last_logits);
    assert!(
        cos_swap < 0.999,
        "swapped L1 post_attention_norm/post_ffw_norm went undetected (cos_sim={cos_swap:.6})"
    );

    // 5. Verify MRoPE interleaved selector sanity (non-NeoX modulo-3 triples).
    let sel = build_interleaved_mrope_selector([12, 10, 10], 64).unwrap();
    assert_eq!(sel.len(), 32);
    assert_eq!(&sel[0..6], &[0, 1, 2, 0, 1, 2]);
    assert_eq!(&sel[30..32], &[0, 0]);
}

// ---------------------------------------------------------------------------
// Test Group 8: Cold Tier `weight_identity()` Isolation Across Backbone, Engram, & `mmproj`
// ---------------------------------------------------------------------------

#[test]
fn gguf_cold_tier_weight_identity_isolation() {
    let dir = TempDir::new("identity");
    let bb1_path = dir.path().join("bb1.gguf");
    let bb2_path = dir.path().join("bb2.gguf");
    let eng1_path = dir.path().join("engram1.gguf");
    let eng2_path = dir.path().join("engram2.gguf");
    let aux_dir = dir.path().join("aux");
    fs::create_dir_all(&aux_dir).unwrap();
    let mm1_path = aux_dir.join("mmproj-BF16.gguf");
    let mm2_path = aux_dir.join("mmproj-Q8_0.gguf");

    let (bb1, eng1) = build_synthetic_backbone_and_engram(GgmlType::Iq4Xs, 0x8080_0001);
    let (bb2, eng2) = build_synthetic_backbone_and_engram(GgmlType::Iq3S, 0x8080_0002);
    bb1.write_to(&bb1_path);
    bb2.write_to(&bb2_path);
    eng1.write_to(&eng1_path);
    eng2.write_to(&eng2_path);
    build_synthetic_mmproj(false, 0x8181_0001).write_to(&mm1_path);
    build_synthetic_mmproj(true, 0x8181_0002).write_to(&mm2_path);

    let w_a =
        Hy4GgufWeights::open_with_auxiliary(&bb1_path, std::slice::from_ref(&eng1_path)).unwrap();
    let w_b =
        Hy4GgufWeights::open_with_auxiliary(&bb2_path, std::slice::from_ref(&eng1_path)).unwrap();
    let w_c =
        Hy4GgufWeights::open_with_auxiliary(&bb1_path, std::slice::from_ref(&eng2_path)).unwrap();
    let w_d =
        Hy4GgufWeights::open_with_auxiliary(&bb1_path, &[eng1_path.clone(), mm1_path.clone()])
            .unwrap();
    let w_e = Hy4GgufWeights::open_with_auxiliary(&bb1_path, &[eng1_path, mm2_path]).unwrap();

    assert_ne!(
        w_a.weight_identity(),
        w_b.weight_identity(),
        "backbone change must change identity"
    );
    assert_ne!(
        w_a.weight_identity(),
        w_c.weight_identity(),
        "Engram change must change identity"
    );
    assert_ne!(
        w_a.weight_identity(),
        w_d.weight_identity(),
        "adding mmproj must change identity"
    );
    assert_ne!(
        w_d.weight_identity(),
        w_e.weight_identity(),
        "switching mmproj BF16 vs Q8_0 must change identity"
    );
}
