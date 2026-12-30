//! Synthetic cross-format GGML target + BF16 SafeTensors `DFlash2` drafter
//! parity, zero-copy `u64` offset, lossless speculative verify-path, and
//! fail-closed validation tests (`MTL_DEBUG_LAYER=1`).

mod support;

use std::io::Write;
use std::mem::size_of;

use dflash2::config::ConfigError;
use dflash2::model::{
    BatchDraftLane, CaptureSlotsRef, DrafterBatchScratch, DrafterContext, PendingCommitSpec,
    CAPTURE_PROJECTION, FINAL_NORM, HIDDEN_NORM, PREDECESSOR_CODEBOOK, SELECTOR_PROJECTION,
    SUCCESSOR_CODEBOOK,
};
use dflash2::quant::{f32_to_bf16_rne, quantize_bf16_to_q4g64, should_quantize_bf16_tensor};
use dflash2::{
    required_dflash2_ggml_vocab_kernels, required_dflash2_kernels, DflashTapMode, Drafter,
    DrafterError, LayerTensors, MetalVocabHead, MetalVocabularyRef, TargetVocabulary,
    QWEN_DRAFT_VOCAB_FULL, QWEN_NARROW_DRAFT_VOCAB_LEADING,
};
use metal::dflash::{WalkGate, RMS_EPSILON};
use metal::nn::{
    encode_ggml_embed_gather, encode_ggml_linear, Device, EmbedWeight, GgmlLinearScratch,
    GgmlLinearShape, GgmlWeight, GgmlWeightFormat, HardwareTier, LinearScratch,
    GGML_IQ3_S_BLOCK_BYTES, GGML_IQ3_S_BLOCK_ELEMS, GGML_IQ4_XS_BLOCK_BYTES,
    GGML_IQ4_XS_BLOCK_ELEMS, GGML_Q6_K_BLOCK_BYTES, GGML_Q6_K_BLOCK_ELEMS, GGML_Q8_0_BLOCK_BYTES,
    GGML_Q8_0_BLOCK_ELEMS,
};
use serde_json::{json, Value};
use support::{TempDir, Tensor};

const HIDDEN_SIZE: usize = 256;
const INTERMEDIATE_SIZE: usize = 512;
const NUM_HIDDEN_LAYERS: usize = 2;
const TARGET_NUM_HIDDEN_LAYERS: usize = 40;
const TARGET_LAYER_IDS: [usize; 4] = [1, 13, 25, 39];
const QUERY_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const QUERY_DIM: usize = QUERY_HEADS * HEAD_DIM; // 512
const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 256
const BLOCK_SIZE: usize = 8;
const PROPOSALS: usize = BLOCK_SIZE - 1;
const SLIDING_WINDOW: usize = 64;
const CONV_STAGES: usize = 2;
const CONV_KERNEL_SIZE: usize = 2;
const CONV_GROUP_SIZE: usize = 16;
const DYNAMIC_WIDTH: usize = CONV_STAGES * CONV_KERNEL_SIZE * (HIDDEN_SIZE / CONV_GROUP_SIZE);
const SELECTOR_RANK: usize = 64;
const SELECTOR_TOP_K: usize = 8;
const VOCAB_SIZE: usize = 320;
const MASK_TOKEN_ID: u32 = 319;
const ROPE_THETA: f32 = 1_000_000.0;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[rustfmt::skip]
const IQ3_S_GRID: [u16; 512] = [
    0x1111, 0x1113, 0x1115, 0x111B, 0x111F, 0x1131, 0x1133, 0x1135, 0x1139, 0x113D, 0x1151, 0x1153,
    0x115B, 0x1177, 0x1191, 0x1195, 0x119B, 0x119F, 0x11B3, 0x11B7, 0x11D1, 0x11D5, 0x11F3, 0x11F9,
    0x11FF, 0x1311, 0x1313, 0x1315, 0x1319, 0x1331, 0x1333, 0x133B, 0x1351, 0x1357, 0x135F, 0x1373,
    0x137B, 0x1399, 0x13D3, 0x13DB, 0x13F5, 0x1511, 0x1513, 0x151B, 0x151F, 0x1531, 0x1537, 0x153D,
    0x1553, 0x155B, 0x1571, 0x1579, 0x1595, 0x159B, 0x159F, 0x15B3, 0x15B7, 0x15F1, 0x15F7, 0x1717,
    0x1733, 0x173B, 0x1751, 0x1755, 0x1773, 0x1777, 0x177D, 0x1799, 0x17B1, 0x17B5, 0x17DF, 0x17F3,
    0x17FB, 0x1911, 0x1937, 0x193F, 0x1953, 0x1959, 0x1975, 0x1991, 0x1997, 0x19B3, 0x19F1, 0x1B15,
    0x1B19, 0x1B51, 0x1B55, 0x1B5D, 0x1B77, 0x1B93, 0x1B9B, 0x1B9F, 0x1BDD, 0x1BF7, 0x1D1D, 0x1D33,
    0x1D37, 0x1D73, 0x1DB5, 0x1DF3, 0x1F11, 0x1F15, 0x1F19, 0x1F51, 0x1F55, 0x1F5D, 0x1F77, 0x1FB1,
    0x1FB9, 0x3111, 0x3113, 0x3115, 0x3119, 0x3131, 0x3133, 0x3137, 0x313B, 0x313F, 0x3151, 0x3155,
    0x3173, 0x3179, 0x317D, 0x31B9, 0x31BD, 0x31D3, 0x31F5, 0x3311, 0x3313, 0x3317, 0x331D, 0x3331,
    0x3339, 0x3353, 0x3371, 0x3377, 0x3393, 0x33B1, 0x33B5, 0x33F1, 0x33FD, 0x3511, 0x3535, 0x353B,
    0x353F, 0x3551, 0x3559, 0x3575, 0x3591, 0x3597, 0x35BB, 0x35D1, 0x35F5, 0x3713, 0x3719, 0x371F,
    0x3731, 0x3737, 0x3753, 0x375F, 0x3771, 0x3779, 0x3793, 0x37D5, 0x37F1, 0x3917, 0x391B, 0x3935,
    0x3939, 0x3973, 0x3977, 0x3995, 0x399D, 0x39B1, 0x39B9, 0x3B13, 0x3B31, 0x3B37, 0x3B53, 0x3B71,
    0x3B75, 0x3BB3, 0x3D51, 0x3D59, 0x3D5F, 0x3D99, 0x3D9D, 0x3F13, 0x3F17, 0x3F31, 0x3F35, 0x3F53,
    0x3F7B, 0x3F93, 0x3FD5, 0x3FF1, 0x5111, 0x5113, 0x5117, 0x511B, 0x511F, 0x5131, 0x5135, 0x5139,
    0x513D, 0x5153, 0x5157, 0x515F, 0x5171, 0x5175, 0x5193, 0x5197, 0x519B, 0x51B1, 0x51B5, 0x51DF,
    0x51F1, 0x51F7, 0x51FB, 0x5311, 0x5315, 0x5331, 0x5337, 0x533F, 0x5355, 0x535B, 0x5373, 0x5379,
    0x5395, 0x53B3, 0x5513, 0x5519, 0x551F, 0x5553, 0x5557, 0x5571, 0x557F, 0x5593, 0x55B7, 0x55BF,
    0x55F3, 0x55F9, 0x5711, 0x5715, 0x571B, 0x5733, 0x5755, 0x5759, 0x5773, 0x5777, 0x5795, 0x57B1,
    0x57DD, 0x5913, 0x591F, 0x5951, 0x5957, 0x5975, 0x597B, 0x5993, 0x59F5, 0x59FB, 0x5B19, 0x5B33,
    0x5B55, 0x5B7F, 0x5B91, 0x5BB7, 0x5BF1, 0x5D11, 0x5D15, 0x5D1F, 0x5D53, 0x5DBB, 0x5DD3, 0x5F1B,
    0x5F33, 0x5F5D, 0x5F71, 0x5F97, 0x5FB1, 0x7115, 0x7133, 0x7137, 0x713B, 0x713F, 0x7155, 0x7173,
    0x7177, 0x717B, 0x7195, 0x7199, 0x719F, 0x71B3, 0x71D7, 0x71F3, 0x7313, 0x7317, 0x731B, 0x7339,
    0x7353, 0x7357, 0x7391, 0x73D1, 0x73F5, 0x73FD, 0x7511, 0x7535, 0x7551, 0x7575, 0x7579, 0x75B1,
    0x7713, 0x7731, 0x7739, 0x7753, 0x7757, 0x775F, 0x7771, 0x7793, 0x7797, 0x779F, 0x77BB, 0x77F7,
    0x7917, 0x7933, 0x793D, 0x7955, 0x7973, 0x79B5, 0x79D1, 0x79D9, 0x7B13, 0x7B31, 0x7B35, 0x7B5B,
    0x7B75, 0x7B99, 0x7BBD, 0x7BF7, 0x7D3D, 0x7D93, 0x7F13, 0x7F17, 0x7F51, 0x7F55, 0x7F7B, 0x9111,
    0x9119, 0x9135, 0x9151, 0x9159, 0x915F, 0x9175, 0x9193, 0x91B1, 0x91F1, 0x9315, 0x931F, 0x9333,
    0x9337, 0x9355, 0x9371, 0x937B, 0x9397, 0x93B3, 0x93BB, 0x9513, 0x9517, 0x9531, 0x953B, 0x9553,
    0x9577, 0x9591, 0x95BF, 0x95D5, 0x95F1, 0x9719, 0x9733, 0x9737, 0x9751, 0x9755, 0x9773, 0x977B,
    0x9911, 0x9915, 0x9959, 0x997F, 0x9991, 0x99F3, 0x9B1B, 0x9B1F, 0x9B53, 0x9BD5, 0x9D37, 0x9D79,
    0x9DD1, 0x9F31, 0x9F3B, 0x9F71, 0x9F97, 0x9FB3, 0xB115, 0xB131, 0xB139, 0xB155, 0xB191, 0xB199,
    0xB19F, 0xB1B5, 0xB1DD, 0xB1F9, 0xB313, 0xB317, 0xB31B, 0xB335, 0xB353, 0xB375, 0xB3F5, 0xB511,
    0xB533, 0xB557, 0xB571, 0xB57D, 0xB5B7, 0xB715, 0xB71F, 0xB731, 0xB75F, 0xB799, 0xB7B3, 0xB7DB,
    0xB7F7, 0xB913, 0xB919, 0xB951, 0xB975, 0xB99D, 0xBB35, 0xBB5D, 0xBBB3, 0xBBB7, 0xBD95, 0xBF15,
    0xBF19, 0xBF55, 0xD133, 0xD137, 0xD13B, 0xD173, 0xD177, 0xD1D1, 0xD311, 0xD351, 0xD35F, 0xD3D9,
    0xD535, 0xD579, 0xD595, 0xD5BB, 0xD5D5, 0xD5F1, 0xD711, 0xD739, 0xD753, 0xD791, 0xD95B, 0xD997,
    0xD9D5, 0xDB11, 0xDB17, 0xDB79, 0xDBD1, 0xDD1B, 0xDD91, 0xDF33, 0xDF37, 0xF111, 0xF119, 0xF11F,
    0xF151, 0xF155, 0xF17D, 0xF191, 0xF1B9, 0xF1D5, 0xF315, 0xF333, 0xF359, 0xF397, 0xF39B, 0xF513,
    0xF519, 0xF531, 0xF53D, 0xF553, 0xF571, 0xF5B3, 0xF715, 0xF775, 0xF77B, 0xF7B7, 0xF913, 0xF91B,
    0xF937, 0xF951, 0xF9B1, 0xFB55, 0xFB95, 0xFD15, 0xFD73, 0xFF11,
];

fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if abs >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    if abs < 0x3300_0000 {
        return sign;
    }
    if abs < 0x3880_0000 {
        let exp = (abs >> 23) as i32;
        let shift = 113 - exp;
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let half_bit = 1u32 << (shift + 12);
        let mask = (half_bit << 1) - 1;
        let rem = mant & mask;
        let mut q = mant >> (shift + 13);
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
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

fn f16_to_f64(bits: u16) -> f64 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f = if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    };
    f64::from(f)
}

fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn f64_round_bf16(v: f64) -> f64 {
    bf16_to_f64(f32_to_bf16_rne(v as f32))
}

fn build_q8_0_bytes(rows: usize, k: usize, seed: u64) -> Vec<u8> {
    let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    let mut buf = vec![0u8; rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = r * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 41) as i32 - 20) as f32 * 0.0025;
            let d = if raw_d == 0.0 { 0.005 } else { raw_d };
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d).to_le_bytes());
            for i in 0..GGML_Q8_0_BLOCK_ELEMS {
                let q = ((rng.next_u32() % 255) as i32 - 127) as i8;
                buf[off + 2 + i] = q as u8;
            }
        }
    }
    buf
}

fn build_iq4_xs_bytes(rows: usize, k: usize, seed: u64, scale_mult: f32) -> Vec<u8> {
    let num_sb = k / GGML_IQ4_XS_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ4_XS_BLOCK_BYTES;
    let mut buf = vec![0u8; rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = r * row_bytes + sb * GGML_IQ4_XS_BLOCK_BYTES;
            let d_val = (0.00015 + ((rng.next_u32() % 9) as f32) * 0.00005) * scale_mult;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            let scales_h = (rng.next_u32() & 0xffff) as u16;
            buf[off + 2..off + 4].copy_from_slice(&scales_h.to_le_bytes());
            for i in 0..4 {
                buf[off + 4 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..128 {
                buf[off + 8 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_iq3_s_bytes(rows: usize, k: usize, seed: u64, scale_mult: f32) -> Vec<u8> {
    let num_sb = k / GGML_IQ3_S_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ3_S_BLOCK_BYTES;
    let mut buf = vec![0u8; rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = r * row_bytes + sb * GGML_IQ3_S_BLOCK_BYTES;
            let d_val = (0.0004 + ((rng.next_u32() % 11) as f32) * 0.0001) * scale_mult;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            for i in 2..GGML_IQ3_S_BLOCK_BYTES {
                buf[off + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_q6_k_bytes(rows: usize, k: usize, seed: u64, scale_mult: f32) -> Vec<u8> {
    let num_sb = k / GGML_Q6_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q6_K_BLOCK_BYTES;
    let mut buf = vec![0u8; rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = r * row_bytes + sb * GGML_Q6_K_BLOCK_BYTES;
            for i in 0..192 {
                buf[off + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..16 {
                let sc = ((rng.next_u32() % 41) as i32 - 20) as i8;
                buf[off + 192 + i] = sc as u8;
            }
            let raw_d = ((rng.next_u32() % 21) as i32 - 10) as f32 * 0.0005;
            let d_val = (if raw_d == 0.0 { 0.001 } else { raw_d }) * scale_mult;
            buf[off + 208..off + 210].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
        }
    }
    buf
}

fn build_ggml_bytes(
    format: GgmlWeightFormat,
    rows: usize,
    k: usize,
    seed: u64,
    scale_mult: f32,
) -> Vec<u8> {
    match format {
        GgmlWeightFormat::Q8_0 => build_q8_0_bytes(rows, k, seed),
        GgmlWeightFormat::Iq4Xs => build_iq4_xs_bytes(rows, k, seed, scale_mult),
        GgmlWeightFormat::Iq3S => build_iq3_s_bytes(rows, k, seed, scale_mult),
        GgmlWeightFormat::Q6K => build_q6_k_bytes(rows, k, seed, scale_mult),
        other => panic!("unsupported test GGML format {other:?}"),
    }
}

fn dequant_ggml_row_f64(format: GgmlWeightFormat, bytes: &[u8], row: usize, k: usize) -> Vec<f64> {
    match format {
        GgmlWeightFormat::Q8_0 => {
            let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
            let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
            let mut out = Vec::with_capacity(k);
            for b in 0..num_blocks {
                let off = row * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
                let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                for i in 0..GGML_Q8_0_BLOCK_ELEMS {
                    out.push(d * f64::from(bytes[off + 2 + i] as i8));
                }
            }
            out
        }
        GgmlWeightFormat::Iq4Xs => {
            let num_sb = k / GGML_IQ4_XS_BLOCK_ELEMS;
            let row_bytes = num_sb * GGML_IQ4_XS_BLOCK_BYTES;
            let mut out = vec![0.0f64; k];
            for sb in 0..num_sb {
                let off = row * row_bytes + sb * GGML_IQ4_XS_BLOCK_BYTES;
                let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                let scales_h = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
                let scales_l = &bytes[off + 4..off + 8];
                let qs = &bytes[off + 8..off + 136];
                for ib in 0..8 {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * f64::from(ls - 32);
                    for j in 0..16 {
                        let b = qs[ib * 16 + j];
                        out[sb * 256 + ib * 32 + j] =
                            dl * f64::from(KVALUES_IQ4_NL[usize::from(b & 0x0f)]);
                        out[sb * 256 + ib * 32 + j + 16] =
                            dl * f64::from(KVALUES_IQ4_NL[usize::from(b >> 4)]);
                    }
                }
            }
            out
        }
        GgmlWeightFormat::Iq3S => {
            let num_sb = k / GGML_IQ3_S_BLOCK_ELEMS;
            let row_bytes = num_sb * GGML_IQ3_S_BLOCK_BYTES;
            let mut out = vec![0.0f64; k];
            for sb in 0..num_sb {
                let off = row * row_bytes + sb * GGML_IQ3_S_BLOCK_BYTES;
                let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                let qs = &bytes[off + 2..off + 66];
                let qh = &bytes[off + 66..off + 74];
                let signs = &bytes[off + 74..off + 106];
                let scales = &bytes[off + 106..off + 110];
                for ib32 in 0..8 {
                    let sc_byte = scales[ib32 / 2];
                    let sc4 = if ib32 % 2 == 0 {
                        sc_byte & 0x0f
                    } else {
                        sc_byte >> 4
                    };
                    let db = d * f64::from(1 + 2 * i32::from(sc4));
                    for q in 0..8 {
                        let idx =
                            usize::from(qs[ib32 * 8 + q]) | (usize::from((qh[ib32] >> q) & 1) << 8);
                        let g = IQ3_S_GRID[idx];
                        let sbyte = signs[ib32 * 4 + q / 2];
                        let s_shift = (q & 1) * 4;
                        for j in 0..4 {
                            let val = f64::from((g >> (4 * j)) & 0x0f);
                            let sgn = if ((sbyte >> (s_shift + j)) & 1) != 0 {
                                -1.0f64
                            } else {
                                1.0f64
                            };
                            out[sb * 256 + ib32 * 32 + q * 4 + j] = db * val * sgn;
                        }
                    }
                }
            }
            out
        }
        GgmlWeightFormat::Q6K => {
            let num_sb = k / GGML_Q6_K_BLOCK_ELEMS;
            let row_bytes = num_sb * GGML_Q6_K_BLOCK_BYTES;
            let mut out = vec![0.0f64; k];
            for sb in 0..num_sb {
                let off = row * row_bytes + sb * GGML_Q6_K_BLOCK_BYTES;
                let d = f16_to_f64(u16::from_le_bytes([bytes[off + 208], bytes[off + 209]]));
                for h in 0..2 {
                    let ql = &bytes[off + h * 64..off + h * 64 + 64];
                    let qh = &bytes[off + 128 + h * 32..off + 128 + h * 32 + 32];
                    let sc = &bytes[off + 192 + h * 8..off + 192 + h * 8 + 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                        let base = sb * 256 + h * 128 + l;
                        out[base] = d * f64::from(sc[is] as i8) * f64::from(q1);
                        out[base + 32] = d * f64::from(sc[is + 2] as i8) * f64::from(q2);
                        out[base + 64] = d * f64::from(sc[is + 4] as i8) * f64::from(q3);
                        out[base + 96] = d * f64::from(sc[is + 6] as i8) * f64::from(q4);
                    }
                }
            }
            out
        }
        other => panic!("unsupported test GGML format {other:?}"),
    }
}

fn dequant_ggml_matrix_f64(
    format: GgmlWeightFormat,
    bytes: &[u8],
    rows: usize,
    k: usize,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * k);
    for r in 0..rows {
        out.extend_from_slice(&dequant_ggml_row_f64(format, bytes, r, k));
    }
    out
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    (0..len)
        .map(|_| {
            let unit = ((rng.next_u32() & 0x00ff_ffff) as f32 / (0x0080_0000 as f32)) - 1.0;
            unit * scale
        })
        .collect()
}

fn f32s_to_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for &v in values {
        bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    bytes
}

fn bf16_bytes_to_f64(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f64(u16::from_le_bytes(c)))
        .collect()
}

fn effective_resident_weight_f64(
    name: &str,
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Vec<f64> {
    if !should_quantize_bf16_tensor(name, out_features, in_features) {
        return bf16_bytes_to_f64(bf16_bytes);
    }
    let (packed, scales, biases) =
        quantize_bf16_to_q4g64(bf16_bytes, out_features, in_features).expect("q4g64 quantize");
    let groups = in_features / 64;
    let packed_row_bytes = (in_features / 8) * 4;
    let meta_row_bytes = groups * 2;
    let mut out = vec![0.0f64; out_features * in_features];
    for r in 0..out_features {
        let p_row = &packed[r * packed_row_bytes..(r + 1) * packed_row_bytes];
        let s_row = &scales[r * meta_row_bytes..(r + 1) * meta_row_bytes];
        let b_row = &biases[r * meta_row_bytes..(r + 1) * meta_row_bytes];
        for g in 0..groups {
            let s = bf16_to_f64(u16::from_le_bytes([s_row[2 * g], s_row[2 * g + 1]]));
            let b = bf16_to_f64(u16::from_le_bytes([b_row[2 * g], b_row[2 * g + 1]]));
            for w in 0..8 {
                let off = (g * 8 + w) * 4;
                let word = u32::from_le_bytes([
                    p_row[off],
                    p_row[off + 1],
                    p_row[off + 2],
                    p_row[off + 3],
                ]);
                for lane in 0..8 {
                    let q = (word >> (lane * 4)) & 0x0f;
                    out[r * in_features + g * 64 + w * 8 + lane] = f64::from(q) * s + b;
                }
            }
        }
    }
    out
}

fn matmul_f64(a: &[f64], w: &[f64], rows: usize, out_f: usize, in_f: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * out_f];
    for r in 0..rows {
        let a_row = &a[r * in_f..(r + 1) * in_f];
        for n in 0..out_f {
            let w_row = &w[n * in_f..(n + 1) * in_f];
            let acc: f64 = a_row.iter().zip(w_row.iter()).map(|(x, y)| x * y).sum();
            out[r * out_f + n] = acc;
        }
    }
    out
}

fn rmsnorm_f64(x: &[f64], weight: &[f64], rows: usize, width: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * width];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mean_sq = row.iter().map(|v| v * v).sum::<f64>() / width as f64;
        let inv = 1.0 / (mean_sq + f64::from(RMS_EPSILON)).sqrt();
        for c in 0..width {
            out[r * width + c] = row[c] * inv * weight[c];
        }
    }
    out
}

fn conv_stage_f64(
    input: &[f64],
    base: &[f64],
    dynamic: &[f64],
    residual: Option<&[f64]>,
    rows: usize,
    stage: usize,
) -> Vec<f64> {
    let groups = HIDDEN_SIZE / CONV_GROUP_SIZE;
    let mut out = vec![0.0f64; rows * HIDDEN_SIZE];
    for r in 0..rows {
        for g in 0..groups {
            for c in 0..CONV_GROUP_SIZE {
                let col = g * CONV_GROUP_SIZE + c;
                let mut acc = residual.map_or(0.0f64, |res| res[r * HIDDEN_SIZE + col]);
                for tap in 0..CONV_KERNEL_SIZE {
                    if tap <= r {
                        let src_row = r - tap;
                        let base_w = base[(stage * CONV_KERNEL_SIZE + tap) * HIDDEN_SIZE + col];
                        let dyn_idx =
                            r * DYNAMIC_WIDTH + (stage * CONV_KERNEL_SIZE + tap) * groups + g;
                        let eff_w = base_w + dynamic[dyn_idx];
                        acc += input[src_row * HIDDEN_SIZE + col] * eff_w;
                    }
                }
                out[r * HIDDEN_SIZE + col] = acc;
            }
        }
    }
    out
}

fn apply_rope_f64(vec: &mut [f64], position: usize) {
    let pairs = HEAD_DIM / 2;
    for p in 0..pairs {
        let freq =
            (position as f64) * f64::from(ROPE_THETA).powf(-2.0 * (p as f64) / (HEAD_DIM as f64));
        let (s, c) = freq.sin_cos();
        let x0 = vec[p];
        let x1 = vec[p + pairs];
        vec[p] = x0 * c - x1 * s;
        vec[p + pairs] = x0 * s + x1 * c;
    }
}

struct CpuLayer {
    input_norm: Vec<f64>,
    post_attn_norm: Vec<f64>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    attn_conv_base: Vec<f64>,
    attn_conv_proj: Vec<f64>,
    mlp_conv_base: Vec<f64>,
    mlp_conv_proj: Vec<f64>,
    q_proj: Vec<f64>,
    k_proj: Vec<f64>,
    v_proj: Vec<f64>,
    o_proj: Vec<f64>,
    gate_proj: Vec<f64>,
    up_proj: Vec<f64>,
    down_proj: Vec<f64>,
}

struct CpuDrafter {
    capture_proj: Vec<f64>,
    hidden_norm: Vec<f64>,
    final_norm: Vec<f64>,
    layers: Vec<CpuLayer>,
}

fn cpu_commit_and_forward_logits_f64(
    cpu: &CpuDrafter,
    embed_f64: &[f64],
    head_f64: &[f64],
    capture_rows: &[f64],
    context_len: usize,
    block_tokens: &[u32],
    use_rope: bool,
) -> Vec<f64> {
    let rows = block_tokens.len();
    let cap_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let projected = matmul_f64(
        capture_rows,
        &cpu.capture_proj,
        context_len,
        HIDDEN_SIZE,
        cap_in,
    );
    let committed = rmsnorm_f64(&projected, &cpu.hidden_norm, context_len, HIDDEN_SIZE);

    let mut hidden = Vec::with_capacity(rows * HIDDEN_SIZE);
    for &tok in block_tokens {
        let t = tok as usize;
        hidden.extend_from_slice(&embed_f64[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE]);
    }

    let group = QUERY_HEADS / KV_HEADS;
    let scale = 1.0f64 / (HEAD_DIM as f64).sqrt();

    for layer in &cpu.layers {
        let ctx_k_raw = matmul_f64(&committed, &layer.k_proj, context_len, KV_DIM, HIDDEN_SIZE);
        let ctx_v_raw = matmul_f64(&committed, &layer.v_proj, context_len, KV_DIM, HIDDEN_SIZE);
        let mut ctx_k = vec![0.0f64; context_len * KV_DIM];
        let mut ctx_v = vec![0.0f64; context_len * KV_DIM];
        for pos in 0..context_len {
            for h in 0..KV_HEADS {
                let src =
                    &ctx_k_raw[pos * KV_DIM + h * HEAD_DIM..pos * KV_DIM + (h + 1) * HEAD_DIM];
                let mut normed = rmsnorm_f64(src, &layer.k_norm, 1, HEAD_DIM);
                if use_rope {
                    apply_rope_f64(&mut normed, pos);
                }
                for d in 0..HEAD_DIM {
                    ctx_k[pos * KV_DIM + h * HEAD_DIM + d] = f64_round_bf16(normed[d]);
                    ctx_v[pos * KV_DIM + h * HEAD_DIM + d] =
                        f64_round_bf16(ctx_v_raw[pos * KV_DIM + h * HEAD_DIM + d]);
                }
            }
        }

        let norm0 = rmsnorm_f64(&hidden, &layer.input_norm, rows, HIDDEN_SIZE);
        let dyn0 = matmul_f64(
            &norm0,
            &layer.attn_conv_proj,
            rows,
            DYNAMIC_WIDTH,
            HIDDEN_SIZE,
        );
        let conv0 = conv_stage_f64(&norm0, &layer.attn_conv_base, &dyn0, None, rows, 0);
        let q_raw = matmul_f64(&conv0, &layer.q_proj, rows, QUERY_DIM, HIDDEN_SIZE);
        let k_raw = matmul_f64(&conv0, &layer.k_proj, rows, KV_DIM, HIDDEN_SIZE);
        let v_raw = matmul_f64(&conv0, &layer.v_proj, rows, KV_DIM, HIDDEN_SIZE);

        let mut q = vec![0.0f64; rows * QUERY_DIM];
        let mut bk = vec![0.0f64; rows * KV_DIM];
        for r in 0..rows {
            let pos = context_len + r;
            for h in 0..QUERY_HEADS {
                let src = &q_raw[r * QUERY_DIM + h * HEAD_DIM..r * QUERY_DIM + (h + 1) * HEAD_DIM];
                let mut normed = rmsnorm_f64(src, &layer.q_norm, 1, HEAD_DIM);
                if use_rope {
                    apply_rope_f64(&mut normed, pos);
                }
                q[r * QUERY_DIM + h * HEAD_DIM..r * QUERY_DIM + (h + 1) * HEAD_DIM]
                    .copy_from_slice(&normed);
            }
            for h in 0..KV_HEADS {
                let src = &k_raw[r * KV_DIM + h * HEAD_DIM..r * KV_DIM + (h + 1) * HEAD_DIM];
                let mut normed = rmsnorm_f64(src, &layer.k_norm, 1, HEAD_DIM);
                if use_rope {
                    apply_rope_f64(&mut normed, pos);
                }
                bk[r * KV_DIM + h * HEAD_DIM..r * KV_DIM + (h + 1) * HEAD_DIM]
                    .copy_from_slice(&normed);
            }
        }

        let mut attn = vec![0.0f64; rows * QUERY_DIM];
        for r in 0..rows {
            for qh in 0..QUERY_HEADS {
                let kvh = qh / group;
                let q_vec = &q[r * QUERY_DIM + qh * HEAD_DIM..r * QUERY_DIM + (qh + 1) * HEAD_DIM];
                let mut scores = Vec::with_capacity(context_len + rows);
                for c in 0..context_len {
                    let k_vec =
                        &ctx_k[c * KV_DIM + kvh * HEAD_DIM..c * KV_DIM + (kvh + 1) * HEAD_DIM];
                    scores.push(
                        q_vec
                            .iter()
                            .zip(k_vec.iter())
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            * scale,
                    );
                }
                for br in 0..rows {
                    let k_vec =
                        &bk[br * KV_DIM + kvh * HEAD_DIM..br * KV_DIM + (kvh + 1) * HEAD_DIM];
                    scores.push(
                        q_vec
                            .iter()
                            .zip(k_vec.iter())
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            * scale,
                    );
                }
                let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_exp: f64 = exps.iter().sum();
                for d in 0..HEAD_DIM {
                    let mut acc = 0.0f64;
                    for c in 0..context_len {
                        acc += (exps[c] / sum_exp) * ctx_v[c * KV_DIM + kvh * HEAD_DIM + d];
                    }
                    for br in 0..rows {
                        acc += (exps[context_len + br] / sum_exp)
                            * v_raw[br * KV_DIM + kvh * HEAD_DIM + d];
                    }
                    attn[r * QUERY_DIM + qh * HEAD_DIM + d] = acc;
                }
            }
        }

        let o_out = matmul_f64(&attn, &layer.o_proj, rows, HIDDEN_SIZE, QUERY_DIM);
        let resid = conv_stage_f64(&o_out, &layer.attn_conv_base, &dyn0, Some(&hidden), rows, 1);

        let norm1 = rmsnorm_f64(&resid, &layer.post_attn_norm, rows, HIDDEN_SIZE);
        let dyn1 = matmul_f64(
            &norm1,
            &layer.mlp_conv_proj,
            rows,
            DYNAMIC_WIDTH,
            HIDDEN_SIZE,
        );
        let conv1 = conv_stage_f64(&norm1, &layer.mlp_conv_base, &dyn1, None, rows, 0);
        let gate = matmul_f64(
            &conv1,
            &layer.gate_proj,
            rows,
            INTERMEDIATE_SIZE,
            HIDDEN_SIZE,
        );
        let up = matmul_f64(&conv1, &layer.up_proj, rows, INTERMEDIATE_SIZE, HIDDEN_SIZE);
        let act: Vec<f64> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = matmul_f64(&act, &layer.down_proj, rows, HIDDEN_SIZE, INTERMEDIATE_SIZE);
        hidden = conv_stage_f64(&down, &layer.mlp_conv_base, &dyn1, Some(&resid), rows, 1);
    }

    let final_h = rmsnorm_f64(&hidden, &cpu.final_norm, rows, HIDDEN_SIZE);
    let head_in = if rows > 2 {
        &final_h[HIDDEN_SIZE..]
    } else {
        &final_h[..]
    };
    let head_rows = if rows > 2 { rows - 1 } else { rows };
    matmul_f64(head_in, head_f64, head_rows, VOCAB_SIZE, HIDDEN_SIZE)
}

fn build_synthetic_bf16_drafter(
    dir: &TempDir,
    vocab_size: usize,
    mask_token_id: u32,
    tap_mode: &str,
    no_rope_layers: &[usize],
    full_attention_last: bool,
) -> (Drafter, CpuDrafter) {
    let layer_types: Vec<&str> = (0..NUM_HIDDEN_LAYERS)
        .map(|i| {
            if full_attention_last && i == NUM_HIDDEN_LAYERS - 1 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "dtype": "bfloat16",
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "is_causal": false,
        "num_attention_heads": QUERY_HEADS,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "num_key_value_heads": KV_HEADS,
        "num_target_layers": TARGET_NUM_HIDDEN_LAYERS,
        "sliding_window": SLIDING_WINDOW,
        "vocab_size": vocab_size,
        "rope_parameters": {
            "rope_theta": ROPE_THETA,
            "rope_type": "default"
        },
        "layer_types": layer_types,
        "no_rope_layers": no_rope_layers,
        "tap_mode": tap_mode,
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "conv_group_size": CONV_GROUP_SIZE,
            "conv_kernel_size": CONV_KERNEL_SIZE,
            "mask_token_id": mask_token_id,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": SELECTOR_TOP_K,
            "target_layer_ids": TARGET_LAYER_IDS,
        }
    });
    support::write_config_value(dir.path(), &cfg);

    let mut tensors = Vec::new();
    let mut push_bf16 = |name: String, shape: Vec<usize>, seed: u64, scale: f32, unit: bool| {
        let len: usize = shape.iter().product();
        let vals = if unit {
            (0..len)
                .map(|i| 0.95 + (((seed as usize + i) % 9) as f32) * 0.01)
                .collect()
        } else {
            det_vec(len, seed, scale)
        };
        let bytes = f32s_to_bf16_bytes(&vals);
        tensors.push(Tensor {
            name,
            dtype: "BF16".to_string(),
            shape,
            bytes: bytes.clone(),
        });
        bytes
    };

    let cap_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let cap_b = push_bf16(
        CAPTURE_PROJECTION.to_string(),
        vec![HIDDEN_SIZE, cap_in],
        101,
        0.04,
        false,
    );
    let hidden_norm_b = push_bf16(HIDDEN_NORM.to_string(), vec![HIDDEN_SIZE], 102, 1.0, true);
    let final_norm_b = push_bf16(FINAL_NORM.to_string(), vec![HIDDEN_SIZE], 103, 1.0, true);
    let _sel_b = push_bf16(
        SELECTOR_PROJECTION.to_string(),
        vec![SELECTOR_RANK, HIDDEN_SIZE],
        104,
        0.05,
        false,
    );
    let _pred_b = push_bf16(
        PREDECESSOR_CODEBOOK.to_string(),
        vec![vocab_size, SELECTOR_RANK],
        105,
        0.05,
        false,
    );
    let _succ_b = push_bf16(
        SUCCESSOR_CODEBOOK.to_string(),
        vec![vocab_size, SELECTOR_RANK],
        106,
        0.05,
        false,
    );

    let mut cpu_layers = Vec::with_capacity(NUM_HIDDEN_LAYERS);
    for l in 0..NUM_HIDDEN_LAYERS {
        let names = LayerTensors::new(l);
        let s = 1000 + (l as u64) * 50;
        let in_norm = push_bf16(names.input_norm(), vec![HIDDEN_SIZE], s + 1, 1.0, true);
        let post_norm = push_bf16(
            names.post_attention_norm(),
            vec![HIDDEN_SIZE],
            s + 2,
            1.0,
            true,
        );
        let q_norm = push_bf16(names.q_norm(), vec![HEAD_DIM], s + 3, 1.0, true);
        let k_norm = push_bf16(names.k_norm(), vec![HEAD_DIM], s + 4, 1.0, true);
        let attn_base = push_bf16(
            names.attention_conv_base(),
            vec![CONV_STAGES, CONV_KERNEL_SIZE, HIDDEN_SIZE],
            s + 5,
            0.05,
            false,
        );
        let attn_proj = push_bf16(
            names.attention_conv_projection(),
            vec![DYNAMIC_WIDTH, HIDDEN_SIZE],
            s + 6,
            0.04,
            false,
        );
        let mlp_base = push_bf16(
            names.mlp_conv_base(),
            vec![CONV_STAGES, CONV_KERNEL_SIZE, HIDDEN_SIZE],
            s + 7,
            0.05,
            false,
        );
        let mlp_proj = push_bf16(
            names.mlp_conv_projection(),
            vec![DYNAMIC_WIDTH, HIDDEN_SIZE],
            s + 8,
            0.04,
            false,
        );
        let q_proj = push_bf16(
            names.q_proj(),
            vec![QUERY_DIM, HIDDEN_SIZE],
            s + 9,
            0.04,
            false,
        );
        let k_proj = push_bf16(
            names.k_proj(),
            vec![KV_DIM, HIDDEN_SIZE],
            s + 10,
            0.04,
            false,
        );
        let v_proj = push_bf16(
            names.v_proj(),
            vec![KV_DIM, HIDDEN_SIZE],
            s + 11,
            0.04,
            false,
        );
        let o_proj = push_bf16(
            names.o_proj(),
            vec![HIDDEN_SIZE, QUERY_DIM],
            s + 12,
            0.04,
            false,
        );
        let gate_proj = push_bf16(
            names.gate_proj(),
            vec![INTERMEDIATE_SIZE, HIDDEN_SIZE],
            s + 13,
            0.04,
            false,
        );
        let up_proj = push_bf16(
            names.up_proj(),
            vec![INTERMEDIATE_SIZE, HIDDEN_SIZE],
            s + 14,
            0.04,
            false,
        );
        let down_proj = push_bf16(
            names.down_proj(),
            vec![HIDDEN_SIZE, INTERMEDIATE_SIZE],
            s + 15,
            0.04,
            false,
        );

        cpu_layers.push(CpuLayer {
            input_norm: bf16_bytes_to_f64(&in_norm),
            post_attn_norm: bf16_bytes_to_f64(&post_norm),
            q_norm: bf16_bytes_to_f64(&q_norm),
            k_norm: bf16_bytes_to_f64(&k_norm),
            attn_conv_base: bf16_bytes_to_f64(&attn_base),
            attn_conv_proj: effective_resident_weight_f64(
                &names.attention_conv_projection(),
                &attn_proj,
                DYNAMIC_WIDTH,
                HIDDEN_SIZE,
            ),
            mlp_conv_base: bf16_bytes_to_f64(&mlp_base),
            mlp_conv_proj: effective_resident_weight_f64(
                &names.mlp_conv_projection(),
                &mlp_proj,
                DYNAMIC_WIDTH,
                HIDDEN_SIZE,
            ),
            q_proj: effective_resident_weight_f64(&names.q_proj(), &q_proj, QUERY_DIM, HIDDEN_SIZE),
            k_proj: effective_resident_weight_f64(&names.k_proj(), &k_proj, KV_DIM, HIDDEN_SIZE),
            v_proj: effective_resident_weight_f64(&names.v_proj(), &v_proj, KV_DIM, HIDDEN_SIZE),
            o_proj: effective_resident_weight_f64(&names.o_proj(), &o_proj, HIDDEN_SIZE, QUERY_DIM),
            gate_proj: effective_resident_weight_f64(
                &names.gate_proj(),
                &gate_proj,
                INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
            ),
            up_proj: effective_resident_weight_f64(
                &names.up_proj(),
                &up_proj,
                INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
            ),
            down_proj: effective_resident_weight_f64(
                &names.down_proj(),
                &down_proj,
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
            ),
        });
    }

    // Write safetensors with 8-byte aligned header padding so `Drafter::open` succeeds cleanly.
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_string(), json!({"format": "pt"}));
    let mut payload = Vec::new();
    for t in &tensors {
        let start = payload.len();
        payload.extend_from_slice(&t.bytes);
        header.insert(
            t.name.clone(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let header_text = serde_json::to_string(&Value::Object(header)).unwrap();
    let ckpt_path = dir.path().join("model.safetensors");
    let mut file = std::fs::File::create(&ckpt_path).unwrap();
    file.write_all(&(header_text.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header_text.as_bytes()).unwrap();
    file.write_all(&payload).unwrap();
    drop(file);

    let drafter = Drafter::open(dir.path()).expect("open synthetic BF16 DFlash2 drafter");
    let cpu = CpuDrafter {
        capture_proj: effective_resident_weight_f64(
            CAPTURE_PROJECTION,
            &cap_b,
            HIDDEN_SIZE,
            cap_in,
        ),
        hidden_norm: bf16_bytes_to_f64(&hidden_norm_b),
        final_norm: bf16_bytes_to_f64(&final_norm_b),
        layers: cpu_layers,
    };
    (drafter, cpu)
}

fn open_test_device_for_formats(
    embed_fmts: &[Option<GgmlWeightFormat>],
    head_fmts: &[Option<GgmlWeightFormat>],
) -> Option<Device> {
    let Ok(probe) = Device::open(&[]) else {
        return None;
    };
    let tier = HardwareTier::from_device(&probe);
    let mut kernels = Vec::new();
    for &ef in embed_fmts {
        for &hf in head_fmts {
            for k in required_dflash2_kernels(ef, hf, tier) {
                if !kernels.contains(&k) {
                    kernels.push(k);
                }
            }
        }
    }
    Device::open(&kernels).ok()
}

fn commit_capture_to_context(
    device: &Device,
    drafter: &Drafter,
    scratch: &mut dflash2::DrafterScratch,
    context: &mut DrafterContext,
    capture_rows: &[f32],
    context_len: usize,
) {
    let cap_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let mut slot_bufs = Vec::with_capacity(TARGET_LAYER_IDS.len());
    for tap_idx in 0..TARGET_LAYER_IDS.len() {
        let mut slot_host = Vec::with_capacity(context_len * HIDDEN_SIZE);
        for r in 0..context_len {
            let start = r * cap_in + tap_idx * HIDDEN_SIZE;
            slot_host.extend_from_slice(&capture_rows[start..start + HIDDEN_SIZE]);
        }
        let slot_bytes: Vec<u8> = slot_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        slot_bufs.push(device.buffer_from_bytes(&slot_bytes).unwrap());
    }
    let cap_ref = CaptureSlotsRef {
        layer_count: TARGET_LAYER_IDS.len(),
        hidden_size: HIDDEN_SIZE,
        max_rows: context_len,
        slots: &slot_bufs,
    };
    drafter
        .commit_captured_slots_from_ref(device, context, cap_ref, 0, context_len, 0)
        .expect("commit target capture slots");
    let _ = scratch;
}

#[test]
fn target_compatibility_validation_rejects_mtp_layers_mismatched_hidden_and_off_by_one_vocab() {
    let dir = TempDir::new("t9-compat-validate");
    let (drafter, _) =
        build_synthetic_bf16_drafter(&dir, VOCAB_SIZE, MASK_TOKEN_ID, "block_readout", &[1], true);
    assert_eq!(drafter.tap_mode(), DflashTapMode::BlockReadout);

    // Valid standard non-MTP target (`target_layer_ids = [1, 13, 25, 39] < 40`).
    drafter
        .config()
        .validate_against_target(TARGET_NUM_HIDDEN_LAYERS, HIDDEN_SIZE, VOCAB_SIZE)
        .expect("valid target must pass");
    drafter
        .validate_against_target(TARGET_NUM_HIDDEN_LAYERS, HIDDEN_SIZE, VOCAB_SIZE)
        .expect("Drafter::validate_against_target must pass");

    // 1. MTP layer index (`target_num_hidden_layers == 39` when `target_layer_ids` contains `39`,
    //    equivalent to `blk.40` on a 40-layer target) MUST fail closed.
    let mtp_err = drafter
        .validate_against_target(39, HIDDEN_SIZE, VOCAB_SIZE)
        .expect_err("trailing MTP layer index == target_num_hidden_layers must fail closed");
    assert!(
        matches!(
            mtp_err,
            DrafterError::Config(ConfigError::CaptureOutOfRange {
                id: 39,
                num_target_layers: 39
            })
        ),
        "unexpected MTP rejection error: {mtp_err}"
    );

    // Explicitly test `blk.40` on a 40-layer target (`target_layer_ids = [..., 40]`).
    let dir_mtp40 = TempDir::new("t9-compat-mtp40");
    let mut cfg40: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap()).unwrap();
    cfg40["dflash_config"]["target_layer_ids"] = json!([1, 13, 25, 40]);
    cfg40["num_target_layers"] = json!(41);
    let cfg40_path = support::write_config_value(dir_mtp40.path(), &cfg40);
    let dcfg40 = dflash2::read(&cfg40_path).expect("standalone config reads");
    assert!(
        matches!(
            dcfg40.validate_against_target(40, HIDDEN_SIZE, VOCAB_SIZE),
            Err(ConfigError::CaptureOutOfRange {
                id: 40,
                num_target_layers: 40
            })
        ),
        "qwen4exp blk.40 on 40-layer target must fail closed"
    );

    // 2. Off-by-one `vocab_size` (both `VOCAB_SIZE - 1` and `VOCAB_SIZE + 1`) MUST fail closed.
    for bad_vocab in [VOCAB_SIZE - 1, VOCAB_SIZE + 1] {
        let err = drafter
            .validate_against_target(TARGET_NUM_HIDDEN_LAYERS, HIDDEN_SIZE, bad_vocab)
            .expect_err("off-by-one vocab_size must fail closed");
        assert!(
            matches!(
                err,
                DrafterError::Config(ConfigError::TargetMismatch {
                    field: "vocab_size",
                    drafter_value: VOCAB_SIZE,
                    target_value,
                }) if target_value == bad_vocab
            ),
            "unexpected vocab_size mismatch error: {err}"
        );
    }

    // 3. Mismatched `hidden_size` MUST fail closed.
    for bad_hidden in [HIDDEN_SIZE - 64, HIDDEN_SIZE + 64] {
        let err = drafter
            .validate_against_target(TARGET_NUM_HIDDEN_LAYERS, bad_hidden, VOCAB_SIZE)
            .expect_err("mismatched hidden_size must fail closed");
        assert!(
            matches!(
                err,
                DrafterError::Config(ConfigError::TargetMismatch {
                    field: "hidden_size",
                    drafter_value: HIDDEN_SIZE,
                    target_value,
                }) if target_value == bad_hidden
            ),
            "unexpected hidden_size mismatch error: {err}"
        );
    }
}

#[test]
fn ggml_vocab_embed_and_head_parity_zero_copy_offsets_and_negative_controls() {
    let embed_fmts = [
        None,
        Some(GgmlWeightFormat::Q8_0),
        Some(GgmlWeightFormat::Iq4Xs),
    ];
    let head_fmts = [
        Some(GgmlWeightFormat::Iq4Xs),
        Some(GgmlWeightFormat::Iq3S),
        Some(GgmlWeightFormat::Q6K),
    ];
    let Some(device) = open_test_device_for_formats(&embed_fmts, &head_fmts) else {
        return;
    };

    let dir = TempDir::new("t9-ggml-parity");
    let (mut drafter, cpu) =
        build_synthetic_bf16_drafter(&dir, VOCAB_SIZE, MASK_TOKEN_ID, "default", &[], false);
    drafter.upload(&device).expect("upload drafter");

    let cap_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let context_len = 4usize;
    let capture_host = det_vec(context_len * cap_in, 777, 0.25);
    let capture_f64: Vec<f64> = capture_host.iter().map(|&v| f64::from(v)).collect();

    let mut scratch = drafter.new_scratch(&device).expect("new scratch");
    let mut context = drafter.new_context(&device).expect("new context");
    commit_capture_to_context(
        &device,
        &drafter,
        &mut scratch,
        &mut context,
        &capture_host,
        context_len,
    );

    // Prepare BF16 embedding bytes as baseline non-GGML embed alongside GGML Q8_0 / IQ4_XS embeds.
    let bf16_embed_bytes = f32s_to_bf16_bytes(&det_vec(VOCAB_SIZE * HIDDEN_SIZE, 3001, 0.3));
    let bf16_embed_f64 = bf16_bytes_to_f64(&bf16_embed_bytes);
    let bf16_embed_buf = device.buffer_from_bytes(&bf16_embed_bytes).unwrap();

    let block_tokens: Vec<u32> = (0..BLOCK_SIZE)
        .map(|i| if i == 0 { 17 } else { MASK_TOKEN_ID })
        .collect();
    scratch
        .write_validated_tokens(&block_tokens, VOCAB_SIZE)
        .unwrap();

    // Test every combination of:
    // - `EmbedWeight` in { `Bf16`, `Ggml(Q8_0)`, `Ggml(Iq4Xs)` }
    // - `MetalVocabHead::Ggml` in { `Iq4Xs`, `Iq3S`, `Q6K` }
    // stored inside ONE shared `shard_buf` at non-zero `% 4 == 2` `u64` offsets,
    // plus `rows in [2, 4, 8]` (`_r1` / `_r4` / `skinny_r8`) to confirm zero `w_tiled` scratch.
    for &head_fmt in &[
        GgmlWeightFormat::Iq4Xs,
        GgmlWeightFormat::Iq3S,
        GgmlWeightFormat::Q6K,
    ] {
        // Scale up head weights on Q6_K to verify raw logits > 20.0 pass un-softcapped (`draft_softcap == false`).
        let scale_mult = if head_fmt == GgmlWeightFormat::Q6K {
            25.0
        } else {
            1.0
        };
        let head_bytes = build_ggml_bytes(head_fmt, VOCAB_SIZE, HIDDEN_SIZE, 4000, scale_mult);
        let head_f64 = dequant_ggml_matrix_f64(head_fmt, &head_bytes, VOCAB_SIZE, HIDDEN_SIZE);

        for &embed_opt in &[
            None,
            Some(GgmlWeightFormat::Q8_0),
            Some(GgmlWeightFormat::Iq4Xs),
        ] {
            let (shard_buf, embed_off, head_off, embed_f64) = match embed_opt {
                None => {
                    let head_off = 4098u64; // non-zero % 4 == 2 offset
                    let mut shard = vec![0x5Au8; head_off as usize + head_bytes.len() + 64];
                    shard[head_off as usize..head_off as usize + head_bytes.len()]
                        .copy_from_slice(&head_bytes);
                    (
                        device.buffer_from_bytes(&shard).unwrap(),
                        0u64,
                        head_off,
                        bf16_embed_f64.clone(),
                    )
                }
                Some(emb_fmt) => {
                    let emb_bytes = build_ggml_bytes(emb_fmt, VOCAB_SIZE, HIDDEN_SIZE, 3500, 1.0);
                    let emb_f64 =
                        dequant_ggml_matrix_f64(emb_fmt, &emb_bytes, VOCAB_SIZE, HIDDEN_SIZE);
                    let embed_off = 2050u64; // non-zero % 4 == 2
                    let head_off = embed_off + emb_bytes.len() as u64 + 66; // also % 4 == 2
                    let mut shard = vec![0xA5u8; head_off as usize + head_bytes.len() + 64];
                    shard[embed_off as usize..embed_off as usize + emb_bytes.len()]
                        .copy_from_slice(&emb_bytes);
                    shard[head_off as usize..head_off as usize + head_bytes.len()]
                        .copy_from_slice(&head_bytes);
                    (
                        device.buffer_from_bytes(&shard).unwrap(),
                        embed_off,
                        head_off,
                        emb_f64,
                    )
                }
            };

            let embed_weight = match embed_opt {
                None => EmbedWeight::Bf16 {
                    table: &bf16_embed_buf,
                },
                Some(emb_fmt) => EmbedWeight::Ggml {
                    format: emb_fmt,
                    table: &shard_buf,
                    table_offset_bytes: embed_off,
                },
            };
            let head_weight = MetalVocabHead::Ggml {
                format: head_fmt,
                weight: &shard_buf,
                weight_offset_bytes: head_off,
            };

            // Verify zero duplicate weight allocation: borrowed handles point directly at `shard_buf`
            // GPU address and drafter resident bytes stay strictly bounded to drafter weights/scratch.
            if let EmbedWeight::Ggml { table, .. } = embed_weight {
                assert!(std::ptr::eq(table, &shard_buf));
                assert_eq!(table.gpu_address(), shard_buf.gpu_address());
            }
            if let MetalVocabHead::Ggml { weight, .. } = head_weight {
                assert!(std::ptr::eq(weight, &shard_buf));
                assert_eq!(weight.gpu_address(), shard_buf.gpu_address());
            }
            assert!(
                drafter.resident_weight_bytes() < 2 * 1024 * 1024,
                "drafter must not duplicate target vocabulary weights"
            );

            let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
                device: &device,
                vocab_size: VOCAB_SIZE,
                head_vocab_size: VOCAB_SIZE,
                hidden_size: HIDDEN_SIZE,
                embed: embed_weight,
                head: head_weight,
                linear_scratch: LinearScratch::new(),
            });

            for &rows in &[2usize, 4, BLOCK_SIZE] {
                let enc = device.encode().expect("encode forward");
                drafter
                    .forward(
                        &enc,
                        &mut scratch,
                        &context,
                        &vocab,
                        context_len as u64,
                        rows,
                    )
                    .expect("drafter forward with GGML vocab");
                enc.finish().expect("finish forward");

                let expected_head_rows = if rows > 2 { rows - 1 } else { rows };
                let gpu_logits =
                    scratch.logits.read_f32().unwrap()[..expected_head_rows * VOCAB_SIZE].to_vec();
                let cpu_logits = cpu_commit_and_forward_logits_f64(
                    &cpu,
                    &embed_f64,
                    &head_f64,
                    &capture_f64,
                    context_len,
                    &block_tokens[..rows],
                    true,
                );

                const TOLERANCE_ABS: f64 = 1.5e-2;
                const TOLERANCE_REL: f64 = 8.0e-3;
                let max_mag = gpu_logits
                    .iter()
                    .fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
                if head_fmt == GgmlWeightFormat::Q6K {
                    assert!(
                        max_mag > 20.0,
                        "draft_softcap=false must let Q6_K raw logits > 20.0 pass through (got {max_mag})"
                    );
                }
                let max_diff = gpu_logits
                    .iter()
                    .zip(cpu_logits.iter())
                    .map(|(&g, &c)| (f64::from(g) - c).abs())
                    .fold(0.0f64, f64::max);
                let limit = TOLERANCE_ABS + TOLERANCE_REL * max_mag;
                assert!(
                    max_diff <= limit,
                    "GGML vocab parity failed (embed={embed_opt:?}, head={head_fmt:?}, rows={rows}): max_diff={max_diff} > {limit} (max_mag={max_mag})"
                );
            }

            // Raw `token_embd` negative control (`draft_embedding_norm == false`):
            // scaling a `Q8_0` embedding block `d` by 4.0x must change drafter logits materially.
            if embed_opt == Some(GgmlWeightFormat::Q8_0) {
                let mut scaled_emb =
                    build_ggml_bytes(GgmlWeightFormat::Q8_0, VOCAB_SIZE, HIDDEN_SIZE, 3500, 1.0);
                let num_blocks = HIDDEN_SIZE / GGML_Q8_0_BLOCK_ELEMS;
                let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
                for r in 0..VOCAB_SIZE {
                    for b in 0..num_blocks {
                        let off = r * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
                        let d =
                            f16_to_f64(u16::from_le_bytes([scaled_emb[off], scaled_emb[off + 1]]))
                                as f32;
                        scaled_emb[off..off + 2]
                            .copy_from_slice(&f32_to_f16_rne(d * 4.0).to_le_bytes());
                    }
                }
                let scaled_emb_buf = device.buffer_from_bytes(&scaled_emb).unwrap();
                let base_logits =
                    scratch.logits.read_f32().unwrap()[..PROPOSALS * VOCAB_SIZE].to_vec();
                let scaled_vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
                    device: &device,
                    vocab_size: VOCAB_SIZE,
                    head_vocab_size: VOCAB_SIZE,
                    hidden_size: HIDDEN_SIZE,
                    embed: EmbedWeight::Ggml {
                        format: GgmlWeightFormat::Q8_0,
                        table: &scaled_emb_buf,
                        table_offset_bytes: 0,
                    },
                    head: head_weight,
                    linear_scratch: LinearScratch::new(),
                });
                let enc = device.encode().unwrap();
                drafter
                    .forward(
                        &enc,
                        &mut scratch,
                        &context,
                        &scaled_vocab,
                        context_len as u64,
                        BLOCK_SIZE,
                    )
                    .unwrap();
                enc.finish().unwrap();
                let scaled_logits =
                    scratch.logits.read_f32().unwrap()[..PROPOSALS * VOCAB_SIZE].to_vec();
                let diff = base_logits
                    .iter()
                    .zip(scaled_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff > 0.05,
                    "draft_embedding_norm=false requires embedding scale to alter logits (diff={diff})"
                );
                let scaled_emb_f64 = dequant_ggml_matrix_f64(
                    GgmlWeightFormat::Q8_0,
                    &scaled_emb,
                    VOCAB_SIZE,
                    HIDDEN_SIZE,
                );
                let scaled_cpu_logits = cpu_commit_and_forward_logits_f64(
                    &cpu,
                    &scaled_emb_f64,
                    &head_f64,
                    &capture_f64,
                    context_len,
                    &block_tokens[..BLOCK_SIZE],
                    true,
                );
                let scaled_max_mag = scaled_logits
                    .iter()
                    .fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
                let scaled_cpu_diff = scaled_logits
                    .iter()
                    .zip(scaled_cpu_logits.iter())
                    .map(|(&g, &c)| (f64::from(g) - c).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    scaled_cpu_diff <= 1.5e-2 + 8.0e-3 * scaled_max_mag,
                    "scaled raw token_embd GPU vs CPU mismatch ({head_fmt:?}): {scaled_cpu_diff}"
                );
            }
        }
    }

    // Batched multi-lane (`lanes = 2`, `M = 2 * 7 = 14` rows exercising TensorOps M16 / Metal 3.1 M64)
    // with `EmbedWeight::Ggml(Iq4Xs)` + `MetalVocabHead::Ggml(Iq4Xs)`.
    {
        let emb_bytes =
            build_ggml_bytes(GgmlWeightFormat::Iq4Xs, VOCAB_SIZE, HIDDEN_SIZE, 3901, 1.0);
        let head_bytes =
            build_ggml_bytes(GgmlWeightFormat::Iq4Xs, VOCAB_SIZE, HIDDEN_SIZE, 4901, 1.0);
        let emb_f64 =
            dequant_ggml_matrix_f64(GgmlWeightFormat::Iq4Xs, &emb_bytes, VOCAB_SIZE, HIDDEN_SIZE);
        let head_f64 = dequant_ggml_matrix_f64(
            GgmlWeightFormat::Iq4Xs,
            &head_bytes,
            VOCAB_SIZE,
            HIDDEN_SIZE,
        );
        let emb_off = 1026u64;
        let head_off = emb_off + emb_bytes.len() as u64 + 34;
        let mut shard = vec![0u8; head_off as usize + head_bytes.len() + 32];
        shard[emb_off as usize..emb_off as usize + emb_bytes.len()].copy_from_slice(&emb_bytes);
        shard[head_off as usize..head_off as usize + head_bytes.len()].copy_from_slice(&head_bytes);
        let shard_buf = device.buffer_from_bytes(&shard).unwrap();
        let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
            device: &device,
            vocab_size: VOCAB_SIZE,
            head_vocab_size: VOCAB_SIZE,
            hidden_size: HIDDEN_SIZE,
            embed: EmbedWeight::Ggml {
                format: GgmlWeightFormat::Iq4Xs,
                table: &shard_buf,
                table_offset_bytes: emb_off,
            },
            head: MetalVocabHead::Ggml {
                format: GgmlWeightFormat::Iq4Xs,
                weight: &shard_buf,
                weight_offset_bytes: head_off,
            },
            linear_scratch: LinearScratch::new(),
        });

        let mut ctx0 = drafter.new_context(&device).unwrap();
        let mut ctx1 = drafter.new_context(&device).unwrap();
        commit_capture_to_context(
            &device,
            &drafter,
            &mut scratch,
            &mut ctx0,
            &capture_host,
            context_len,
        );
        commit_capture_to_context(
            &device,
            &drafter,
            &mut scratch,
            &mut ctx1,
            &capture_host,
            context_len,
        );

        let mut batch =
            DrafterBatchScratch::new(&device, &drafter.geometry(), drafter.selector_geometry(), 2)
                .unwrap();
        let mut t0 = vec![MASK_TOKEN_ID; BLOCK_SIZE];
        t0[0] = 5;
        let mut t1 = vec![MASK_TOKEN_ID; BLOCK_SIZE];
        t1[0] = 29;
        let mut lanes = [
            BatchDraftLane {
                context: &mut ctx0,
                tokens: &t0,
                rotary_position: context_len as u64,
                pending_commit: None::<PendingCommitSpec>,
                allow_vocab_subset: false,
            },
            BatchDraftLane {
                context: &mut ctx1,
                tokens: &t1,
                rotary_position: context_len as u64,
                pending_commit: None::<PendingCommitSpec>,
                allow_vocab_subset: false,
            },
        ];
        let trees = drafter
            .commit_and_draft_trees_batch_from_slots(
                &mut batch,
                None,
                &mut [],
                &mut lanes,
                &vocab,
                &[PROPOSALS, PROPOSALS],
            )
            .expect("batched GGML commit_and_draft_trees_batch_from_slots");
        assert_eq!(trees.len(), 2);
        let logits_flat = batch.logits.read_f32().unwrap();
        for (lane_idx, toks) in [&t0, &t1].into_iter().enumerate() {
            let cpu_logits = cpu_commit_and_forward_logits_f64(
                &cpu,
                &emb_f64,
                &head_f64,
                &capture_f64,
                context_len,
                toks,
                true,
            );
            let got = &logits_flat
                [lane_idx * PROPOSALS * VOCAB_SIZE..(lane_idx + 1) * PROPOSALS * VOCAB_SIZE];
            let max_mag = got.iter().fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
            let max_diff = got
                .iter()
                .zip(cpu_logits.iter())
                .map(|(&g, &c)| (f64::from(g) - c).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff <= 1.5e-2 + 8.0e-3 * max_mag,
                "batched GGML lane {lane_idx} diverged: max_diff={max_diff}"
            );
        }
    }

    // Live `> 4 GiB` `u64` offset test (when host `max_buffer_length` permits) verifying zero u32 truncation.
    let over_4gib_off: u64 = (1u64 << 32) + 1026; // > 4 GiB and % 4 == 2
    let emb_4g = build_ggml_bytes(GgmlWeightFormat::Q8_0, VOCAB_SIZE, HIDDEN_SIZE, 5100, 1.0);
    let head_4g = build_ggml_bytes(GgmlWeightFormat::Iq4Xs, VOCAB_SIZE, HIDDEN_SIZE, 5200, 1.0);
    let emb_off_4g = over_4gib_off;
    let head_off_4g = emb_off_4g + emb_4g.len() as u64 + 66;
    let total_4g = (head_off_4g as usize) + head_4g.len() + 64;
    if device.max_buffer_length() >= total_4g {
        let mut big_buf = device
            .buffer(total_4g)
            .expect("allocate >4GiB virtual buffer");
        big_buf.write_range(emb_off_4g as usize, &emb_4g).unwrap();
        big_buf.write_range(head_off_4g as usize, &head_4g).unwrap();

        let vocab_4g = TargetVocabulary::from_metal(MetalVocabularyRef {
            device: &device,
            vocab_size: VOCAB_SIZE,
            head_vocab_size: VOCAB_SIZE,
            hidden_size: HIDDEN_SIZE,
            embed: EmbedWeight::Ggml {
                format: GgmlWeightFormat::Q8_0,
                table: &big_buf,
                table_offset_bytes: emb_off_4g,
            },
            head: MetalVocabHead::Ggml {
                format: GgmlWeightFormat::Iq4Xs,
                weight: &big_buf,
                weight_offset_bytes: head_off_4g,
            },
            linear_scratch: LinearScratch::new(),
        });
        let enc = device.encode().unwrap();
        drafter
            .forward(
                &enc,
                &mut scratch,
                &context,
                &vocab_4g,
                context_len as u64,
                BLOCK_SIZE,
            )
            .expect("> 4 GiB offset GGML drafter forward");
        enc.finish().unwrap();
        let got_4g = scratch.logits.read_f32().unwrap()[..PROPOSALS * VOCAB_SIZE].to_vec();
        let emb_4g_f64 =
            dequant_ggml_matrix_f64(GgmlWeightFormat::Q8_0, &emb_4g, VOCAB_SIZE, HIDDEN_SIZE);
        let head_4g_f64 =
            dequant_ggml_matrix_f64(GgmlWeightFormat::Iq4Xs, &head_4g, VOCAB_SIZE, HIDDEN_SIZE);
        let cpu_4g = cpu_commit_and_forward_logits_f64(
            &cpu,
            &emb_4g_f64,
            &head_4g_f64,
            &capture_f64,
            context_len,
            &block_tokens,
            true,
        );
        let max_mag = got_4g
            .iter()
            .fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
        let max_diff = got_4g
            .iter()
            .zip(cpu_4g.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff <= 1.5e-2 + 8.0e-3 * max_mag,
            "> 4 GiB offset GGML vocab forward diverged: max_diff={max_diff}"
        );
    }

    // Negative controls at runtime:
    // 1. Odd non-aligned `weight_offset_bytes` (`% min_alignment != 0`) MUST fail closed.
    let valid_head_bytes =
        build_ggml_bytes(GgmlWeightFormat::Iq4Xs, VOCAB_SIZE, HIDDEN_SIZE, 6100, 1.0);
    let mut padded = vec![0u8; valid_head_bytes.len() + 64];
    padded[3..3 + valid_head_bytes.len()].copy_from_slice(&valid_head_bytes);
    let odd_buf = device.buffer_from_bytes(&padded).unwrap();

    for odd_head_off in [1u64, 3u64, (1u64 << 32) + 3] {
        let bad_head_vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
            device: &device,
            vocab_size: VOCAB_SIZE,
            head_vocab_size: VOCAB_SIZE,
            hidden_size: HIDDEN_SIZE,
            embed: EmbedWeight::Bf16 {
                table: &bf16_embed_buf,
            },
            head: MetalVocabHead::Ggml {
                format: GgmlWeightFormat::Iq4Xs,
                weight: &odd_buf,
                weight_offset_bytes: odd_head_off,
            },
            linear_scratch: LinearScratch::new(),
        });
        let enc = device.encode().unwrap();
        let err = drafter.forward(
            &enc,
            &mut scratch,
            &context,
            &bad_head_vocab,
            context_len as u64,
            BLOCK_SIZE,
        );
        enc.finish().unwrap();
        assert!(
            err.is_err(),
            "odd weight_offset_bytes={odd_head_off} on MetalVocabHead::Ggml must fail closed"
        );
    }

    // 2. Odd non-aligned `table_offset_bytes` on `EmbedWeight::Ggml` MUST fail closed.
    let bad_embed_vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: VOCAB_SIZE,
        head_vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE,
        embed: EmbedWeight::Ggml {
            format: GgmlWeightFormat::Q8_0,
            table: &odd_buf,
            table_offset_bytes: 1,
        },
        head: MetalVocabHead::Ggml {
            format: GgmlWeightFormat::Iq4Xs,
            weight: &odd_buf,
            weight_offset_bytes: 2,
        },
        linear_scratch: LinearScratch::new(),
    });
    let enc = device.encode().unwrap();
    let err = drafter.forward(
        &enc,
        &mut scratch,
        &context,
        &bad_embed_vocab,
        context_len as u64,
        BLOCK_SIZE,
    );
    enc.finish().unwrap();
    assert!(
        err.is_err(),
        "odd table_offset_bytes=1 on EmbedWeight::Ggml must fail closed"
    );

    // 3. Off-by-one `vocab_size` on `MetalVocabularyRef` MUST fail closed in `Drafter::forward`.
    for bad_vocab in [VOCAB_SIZE - 1, VOCAB_SIZE + 1] {
        let off_by_one_vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
            device: &device,
            vocab_size: bad_vocab,
            head_vocab_size: bad_vocab,
            hidden_size: HIDDEN_SIZE,
            embed: EmbedWeight::Bf16 {
                table: &bf16_embed_buf,
            },
            head: MetalVocabHead::Ggml {
                format: GgmlWeightFormat::Iq4Xs,
                weight: &odd_buf,
                weight_offset_bytes: 2,
            },
            linear_scratch: LinearScratch::new(),
        });
        let enc = device.encode().unwrap();
        let err = drafter.forward(
            &enc,
            &mut scratch,
            &context,
            &off_by_one_vocab,
            context_len as u64,
            BLOCK_SIZE,
        );
        enc.finish().unwrap();
        assert!(
            err.is_err(),
            "off-by-one TargetVocabulary vocab_size={bad_vocab} must fail closed"
        );
    }

    // 4. Mismatched `hidden_size` on `MetalVocabularyRef` MUST fail closed.
    let bad_hidden_vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: VOCAB_SIZE,
        head_vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE + 64,
        embed: EmbedWeight::Bf16 {
            table: &bf16_embed_buf,
        },
        head: MetalVocabHead::Ggml {
            format: GgmlWeightFormat::Iq4Xs,
            weight: &odd_buf,
            weight_offset_bytes: 2,
        },
        linear_scratch: LinearScratch::new(),
    });
    let enc = device.encode().unwrap();
    let err = drafter.forward(
        &enc,
        &mut scratch,
        &context,
        &bad_hidden_vocab,
        context_len as u64,
        BLOCK_SIZE,
    );
    enc.finish().unwrap();
    assert!(
        err.is_err(),
        "mismatched MetalVocabularyRef.hidden_size must fail closed"
    );
}

#[test]
fn end_to_end_ggml_target_verify_path_lossless_token_equivalence() {
    let Some(device) = open_test_device_for_formats(
        &[Some(GgmlWeightFormat::Q8_0)],
        &[Some(GgmlWeightFormat::Iq4Xs)],
    ) else {
        return;
    };

    let dir = TempDir::new("t9-e2e-lossless");
    let (mut drafter, _) =
        build_synthetic_bf16_drafter(&dir, VOCAB_SIZE, MASK_TOKEN_ID, "default", &[], false);
    drafter
        .validate_against_target(TARGET_NUM_HIDDEN_LAYERS, HIDDEN_SIZE, VOCAB_SIZE)
        .expect("drafter validates against synthetic 40-layer GGML target");
    drafter.upload(&device).expect("upload drafter");

    // Synthetic GGML target: `Q8_0` `token_embd` + `IQ4_XS` `lm_head` at non-zero `u64` offset.
    // Make `token_embd` rows distinct and `lm_head` rows well-conditioned so target argmax is decisive.
    let emb_bytes = build_ggml_bytes(GgmlWeightFormat::Q8_0, VOCAB_SIZE, HIDDEN_SIZE, 7100, 1.0);
    let head_bytes = build_ggml_bytes(GgmlWeightFormat::Iq4Xs, VOCAB_SIZE, HIDDEN_SIZE, 7200, 1.0);
    let emb_off = 514u64;
    let head_off = emb_off + emb_bytes.len() as u64 + 66;
    let mut shard = vec![0u8; head_off as usize + head_bytes.len() + 64];
    shard[emb_off as usize..emb_off as usize + emb_bytes.len()].copy_from_slice(&emb_bytes);
    shard[head_off as usize..head_off as usize + head_bytes.len()].copy_from_slice(&head_bytes);
    let shard_buf = device.buffer_from_bytes(&shard).unwrap();

    let target_embed = GgmlWeight::new(GgmlWeightFormat::Q8_0, &shard_buf, emb_off);
    let target_head = GgmlWeight::new(GgmlWeightFormat::Iq4Xs, &shard_buf, head_off);
    let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: VOCAB_SIZE,
        head_vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE,
        embed: EmbedWeight::Ggml {
            format: GgmlWeightFormat::Q8_0,
            table: &shard_buf,
            table_offset_bytes: emb_off,
        },
        head: MetalVocabHead::Ggml {
            format: GgmlWeightFormat::Iq4Xs,
            weight: &shard_buf,
            weight_offset_bytes: head_off,
        },
        linear_scratch: LinearScratch::new(),
    });

    // Helper: run synthetic GGML target verify forward for `tokens` (embed + residual step -> lm_head).
    // Uses `Metal` `encode_ggml_embed_gather` and `encode_ggml_linear` directly on `shard_buf`.
    let x_half_ws = device
        .buffer(BLOCK_SIZE * HIDDEN_SIZE * size_of::<u16>())
        .unwrap();
    let run_target_verify = |tokens: &[u32]| -> (Vec<u32>, Vec<f32>) {
        let m = tokens.len();
        let tok_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tok_buf = device.buffer_from_bytes(&tok_bytes).unwrap();
        let hidden_buf = device.buffer(m * HIDDEN_SIZE * size_of::<f32>()).unwrap();
        let logits_buf = device.buffer(m * VOCAB_SIZE * size_of::<f32>()).unwrap();
        let enc = device.encode().unwrap();
        encode_ggml_embed_gather(
            &enc,
            target_embed,
            &tok_buf,
            &hidden_buf,
            m,
            HIDDEN_SIZE,
            VOCAB_SIZE,
        )
        .unwrap();
        enc.memory_barrier_buffers();
        encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(GgmlWeightFormat::Iq4Xs, m, VOCAB_SIZE, HIDDEN_SIZE).unwrap(),
            &hidden_buf,
            target_head,
            &logits_buf,
            GgmlLinearScratch {
                x_half: Some(&x_half_ws),
                w_tiled: None,
            },
        )
        .unwrap();
        enc.finish().unwrap();
        let logits = logits_buf.read_f32().unwrap();
        let argmaxes = (0..m)
            .map(|r| {
                logits[r * VOCAB_SIZE..(r + 1) * VOCAB_SIZE]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .unwrap()
                    .0 as u32
            })
            .collect();
        (argmaxes, hidden_buf.read_f32().unwrap())
    };

    // Baseline target-only autoregressive decode for 12 tokens from prompt [3, 19, 41].
    let prompt = [3u32, 19, 41];
    let total_emit = 12usize;
    let mut baseline_tokens = Vec::with_capacity(total_emit);
    let mut cur_tok = *prompt.last().unwrap();
    for _ in 0..total_emit {
        let (argmaxes, _) = run_target_verify(&[cur_tok]);
        let next_tok = argmaxes[0];
        baseline_tokens.push(next_tok);
        cur_tok = next_tok;
    }

    // Speculative decode using BF16 SafeTensors DFlash2 + GGML TargetVocabulary + GGML verify-path.
    let mut scratch = drafter.new_scratch(&device).unwrap();
    let mut context = drafter.new_context(&device).unwrap();
    let cap_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let seed_cap = det_vec(prompt.len() * cap_in, 8100, 0.25);
    commit_capture_to_context(
        &device,
        &drafter,
        &mut scratch,
        &mut context,
        &seed_cap,
        prompt.len(),
    );

    let mut spec_tokens = Vec::with_capacity(total_emit);
    let mut anchor = *prompt.last().unwrap();
    let mut rot_pos = prompt.len() as u64;
    let _ = drafter.walk(1).unwrap();
    let mut saw_rejection_or_bonus = false;
    while spec_tokens.len() < total_emit {
        let mut block = vec![MASK_TOKEN_ID; BLOCK_SIZE];
        block[0] = anchor;
        scratch.write_validated_tokens(&block, VOCAB_SIZE).unwrap();
        let enc = device.encode().unwrap();
        drafter
            .forward(&enc, &mut scratch, &context, &vocab, rot_pos, BLOCK_SIZE)
            .unwrap();
        drafter.select(&enc, &scratch, WalkGate::OFF).unwrap();
        enc.finish().unwrap();
        let proposals = drafter.read_selected_tokens(&scratch).unwrap();
        assert!(!proposals.is_empty());

        let mut verify_batch = Vec::with_capacity(1 + proposals.len());
        verify_batch.push(anchor);
        verify_batch.extend_from_slice(&proposals);
        let (verify_argmax, _) = run_target_verify(&verify_batch);

        let mut accepted = 0usize;
        for (i, &prop) in proposals.iter().enumerate() {
            let target_tok = verify_argmax[i];
            spec_tokens.push(target_tok);
            if spec_tokens.len() == total_emit {
                break;
            }
            if prop == target_tok {
                accepted += 1;
            } else {
                saw_rejection_or_bonus = true;
                break;
            }
        }
        if spec_tokens.len() < total_emit && accepted == proposals.len() {
            saw_rejection_or_bonus = true;
            spec_tokens.push(verify_argmax[proposals.len()]);
        }

        // Advance drafter context and anchor to latest emitted token.
        let step_cap = det_vec((accepted + 1) * cap_in, 8200 + rot_pos, 0.25);
        let mut slot_bufs = Vec::with_capacity(TARGET_LAYER_IDS.len());
        for tap_idx in 0..TARGET_LAYER_IDS.len() {
            let mut slot_host = Vec::with_capacity((accepted + 1) * HIDDEN_SIZE);
            for r in 0..=accepted {
                let start = r * cap_in + tap_idx * HIDDEN_SIZE;
                slot_host.extend_from_slice(&step_cap[start..start + HIDDEN_SIZE]);
            }
            let bytes: Vec<u8> = slot_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            slot_bufs.push(device.buffer_from_bytes(&bytes).unwrap());
        }
        let cap_ref = CaptureSlotsRef {
            layer_count: TARGET_LAYER_IDS.len(),
            hidden_size: HIDDEN_SIZE,
            max_rows: accepted + 1,
            slots: &slot_bufs,
        };
        let prev_comm = context.committed;
        drafter
            .commit_captured_slots_from_ref(
                &device,
                &mut context,
                cap_ref,
                0,
                accepted + 1,
                prev_comm,
            )
            .unwrap();
        anchor = *spec_tokens.last().unwrap();
        rot_pos += (accepted + 1) as u64;
    }

    assert!(saw_rejection_or_bonus);
    assert_eq!(
        spec_tokens, baseline_tokens,
        "GGML target + DFlash2 speculative tokens MUST strictly equal baseline target verify-path argmax"
    );
}

#[test]
fn qwen_subset_projection_on_ggml_head_matches_full_vocab_logits() {
    let Some(device) = open_test_device_for_formats(
        &[Some(GgmlWeightFormat::Q8_0)],
        &[Some(GgmlWeightFormat::Iq4Xs)],
    ) else {
        return;
    };

    let dir = TempDir::new("t9-qwen-subset-ggml");
    let (mut drafter, _) =
        build_synthetic_bf16_drafter(&dir, QWEN_DRAFT_VOCAB_FULL, 248_070, "default", &[], false);
    drafter
        .upload(&device)
        .expect("upload 248320-vocab drafter");

    let emb_bytes = build_ggml_bytes(
        GgmlWeightFormat::Q8_0,
        QWEN_DRAFT_VOCAB_FULL,
        HIDDEN_SIZE,
        9100,
        1.0,
    );
    let head_bytes = build_ggml_bytes(
        GgmlWeightFormat::Iq4Xs,
        QWEN_DRAFT_VOCAB_FULL,
        HIDDEN_SIZE,
        9200,
        1.0,
    );
    let emb_buf = device.buffer_from_bytes(&emb_bytes).unwrap();
    let head_off = 514u64;
    let mut padded_head = vec![0u8; head_off as usize + head_bytes.len() + 64];
    padded_head[head_off as usize..head_off as usize + head_bytes.len()]
        .copy_from_slice(&head_bytes);
    let head_buf = device.buffer_from_bytes(&padded_head).unwrap();

    let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: QWEN_DRAFT_VOCAB_FULL,
        head_vocab_size: QWEN_DRAFT_VOCAB_FULL,
        hidden_size: HIDDEN_SIZE,
        embed: EmbedWeight::Ggml {
            format: GgmlWeightFormat::Q8_0,
            table: &emb_buf,
            table_offset_bytes: 0,
        },
        head: MetalVocabHead::Ggml {
            format: GgmlWeightFormat::Iq4Xs,
            weight: &head_buf,
            weight_offset_bytes: head_off,
        },
        linear_scratch: LinearScratch::new(),
    });

    let mut scratch = drafter.new_scratch(&device).unwrap();
    let mut context = drafter.new_context(&device).unwrap();
    let cap_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let cap_host = det_vec(2 * cap_in, 9300, 0.2);
    commit_capture_to_context(&device, &drafter, &mut scratch, &mut context, &cap_host, 2);

    let mut block = vec![248_070u32; BLOCK_SIZE];
    block[0] = 42;
    scratch
        .write_validated_tokens(&block, QWEN_DRAFT_VOCAB_FULL)
        .unwrap();

    // Run full vocab baseline.
    drafter.set_vocab_subset_leading(None);
    let enc = device.encode().unwrap();
    drafter
        .forward(&enc, &mut scratch, &context, &vocab, 2, BLOCK_SIZE)
        .unwrap();
    enc.finish().unwrap();
    let full = scratch.logits.read_f32().unwrap()[..PROPOSALS * QWEN_DRAFT_VOCAB_FULL].to_vec();

    // Run narrow Tier-1 two-range subset on MetalVocabHead::Ggml.
    drafter.set_vocab_subset_leading(Some(QWEN_NARROW_DRAFT_VOCAB_LEADING));
    let enc = device.encode().unwrap();
    drafter
        .forward(&enc, &mut scratch, &context, &vocab, 2, BLOCK_SIZE)
        .unwrap();
    enc.finish().unwrap();
    let lead_cols = QWEN_NARROW_DRAFT_VOCAB_LEADING;
    let trail_start = dflash2::QWEN_DRAFT_VOCAB_TRAILING_START;
    let trail_cols = QWEN_DRAFT_VOCAB_FULL - trail_start;
    let sub = scratch.logits.read_f32().unwrap()[..PROPOSALS * (lead_cols + trail_cols)].to_vec();
    let sub_lead = &sub[..PROPOSALS * lead_cols];
    let sub_trail = &sub[PROPOSALS * lead_cols..];

    let mut max_diff = 0.0f32;
    for r in 0..PROPOSALS {
        for c in [0usize, 1, 77, lead_cols - 1] {
            max_diff = max_diff
                .max((sub_lead[r * lead_cols + c] - full[r * QWEN_DRAFT_VOCAB_FULL + c]).abs());
        }
        for c in 0..trail_cols {
            max_diff = max_diff.max(
                (sub_trail[r * trail_cols + c] - full[r * QWEN_DRAFT_VOCAB_FULL + trail_start + c])
                    .abs(),
            );
        }
    }
    assert!(
        max_diff <= 1.0e-3,
        "GGML Qwen subset logits diverged from full-vocab GGML logits: max_diff={max_diff}"
    );
}

#[test]
fn required_dflash2_ggml_vocab_kernels_covers_ggml_and_bf16_fallbacks() {
    for tier in HardwareTier::ALL {
        let ggml_only = required_dflash2_ggml_vocab_kernels(
            Some(GgmlWeightFormat::Q8_0),
            Some(GgmlWeightFormat::Iq4Xs),
            tier,
        );
        assert!(ggml_only.contains(&"ggml_q8_0_embed_gather_f32"));
        assert!(ggml_only.contains(&"ggml_iq4_xs_f32_gemv_r1"));
        assert!(ggml_only.contains(&"ggml_iq4_xs_f16_skinny_r8"));
        assert!(ggml_only.contains(&"ggml_iq4_xs_dequant_f16_tiled"));

        let mixed_bf16_embed =
            required_dflash2_ggml_vocab_kernels(None, Some(GgmlWeightFormat::Q6K), tier);
        assert!(mixed_bf16_embed.contains(&"embed_gather_bf16"));
        assert!(mixed_bf16_embed.contains(&"ggml_q6_k_f32_gemv_r1"));

        let full = required_dflash2_kernels(
            Some(GgmlWeightFormat::Iq4Xs),
            Some(GgmlWeightFormat::Iq3S),
            tier,
        );
        assert!(full.contains(&"dflash_conv_stage"));
        assert!(full.contains(&"ggml_iq4_xs_embed_gather_f32"));
        assert!(full.contains(&"ggml_iq3_s_f32_gemv_r1"));
    }
}
