//! Deterministic GPU parity, golden `llama.cpp` dequantization, alignment,
//! N-panel, PSO occupancy/SRAM, and negative-control tests for all 8 GGML dense
//! linear & embedding formats (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`,
//! `IQ4_NL`, `IQ3_S`, `Q2_0`) across Metal 3.1 (`nn_ggml_dequant.metal`,
//! `nn_ggml_linear.metal`) and Apple10+ Metal 4 (`nn_ggml_linear_tensor.metal`).
//!
//! Run with Metal API validation enabled:
//! `MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear`

use std::mem::size_of;

use metal::nn::{
    encode_ggml_dequant_f16_panel, encode_ggml_embed_gather, encode_ggml_f32_to_f16,
    encode_ggml_gate_up_swiglu, encode_ggml_gate_up_swiglu_f16, encode_ggml_linear,
    encode_ggml_linear_f16, encode_ggml_linear_f16_metal3, encode_ggml_linear_tensor_f16,
    ggml_panel_cols, required_ggml_embed_kernels, required_ggml_gate_up_swiglu_kernels,
    required_ggml_linear_kernels, Device, GgmlLinearBackend, GgmlLinearScratch, GgmlLinearShape,
    GgmlTensorTileM, GgmlWeight, GgmlWeightFormat, GpuError, HardwareTier, GGML_DEQUANT_KERNELS,
    GGML_GATE_UP_SWIGLU_ACT_CLAMPED, GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
    GGML_GATE_UP_SWIGLU_ACT_SWIGLU, GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL, GGML_GATE_UP_SWIGLU_KERNELS,
    GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL, GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL, GGML_IQ3_S_BLOCK_BYTES,
    GGML_IQ3_S_BLOCK_ELEMS, GGML_IQ3_S_F16_SKINNY_R8_KERNEL, GGML_IQ4_NL_BLOCK_BYTES,
    GGML_IQ4_NL_BLOCK_ELEMS, GGML_IQ4_XS_BLOCK_BYTES, GGML_IQ4_XS_BLOCK_ELEMS,
    GGML_IQ4_XS_F16_SKINNY_R8_KERNEL, GGML_LINEAR_KERNELS, GGML_LINEAR_TENSOR_KERNELS,
    GGML_MAX_PANEL_COLS, GGML_Q2_0_BLOCK_BYTES, GGML_Q2_0_BLOCK_ELEMS, GGML_Q4_K_BLOCK_BYTES,
    GGML_Q4_K_BLOCK_ELEMS, GGML_Q4_K_F16_SKINNY_R8_KERNEL, GGML_Q5_K_BLOCK_BYTES,
    GGML_Q5_K_BLOCK_ELEMS, GGML_Q5_K_F16_SKINNY_R8_KERNEL, GGML_Q6_K_BLOCK_BYTES,
    GGML_Q6_K_BLOCK_ELEMS, GGML_Q6_K_F16_SKINNY_R8_KERNEL, GGML_Q8_0_BLOCK_BYTES,
    GGML_Q8_0_BLOCK_ELEMS, GGML_TILE_COLS,
};

const TOLERANCE_F32_ABS: f64 = 1.0e-4;
const TOLERANCE_F32_REL: f64 = 2.0e-4;

// Tight parity against exact FP64 accumulation of the FP16-staged operands
// (`sum_k f64(f16(x_k)) * f64(f16(w_k))`), catching any indexing/dequant bug.
const TOLERANCE_F16_OPS_ABS: f64 = 2.0e-3;
const TOLERANCE_F16_OPS_REL: f64 = 3.0e-4;

// Analytical IEEE-754 binary16 operand-rounding envelope vs unrounded FP64
// (`6-sigma * eps_f16` scaled by `sqrt(sum_k (x_k * w_k)^2)`).
const TOLERANCE_F16_VS_F64_ABS: f64 = 2.0e-3;
const TOLERANCE_F16_VS_F64_L2: f64 = 8.0e-3;
const TOLERANCE_F16_VS_F64_REL: f64 = 5.0e-3;

const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

// Packed `iq3s_grid[512]` (4 odd nibbles `{1..15}` per u16, little-endian element order),
// verified bit-for-bit against `llama.cpp` `fd36a77cf`.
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

// ---------------------------------------------------------------------------
// Golden raw-block byte fixtures & exact FP32 outputs generated directly from
// `llama.cpp` `HEAD fd36a77cf` (`dequantize_row_{q6_K,q4_K,iq4_xs,iq4_nl,iq3_s,q2_0}`).
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const GOLDEN_Q6_K_BYTES: [u8; 210] = [
    0x3D, 0x2E, 0xF1, 0x5F, 0xE1, 0x76, 0xED, 0x43, 0x8F, 0x1E, 0x52, 0xAE, 0xB3, 0x52, 0x9B, 0x3E,
    0xBB, 0x81, 0xB3, 0x34, 0xBF, 0x06, 0x69, 0xB3, 0x01, 0x52, 0x00, 0xDC, 0x72, 0xF9, 0x4C, 0xCA,
    0x18, 0xAF, 0x96, 0x94, 0xA6, 0x28, 0xF4, 0x0D, 0x5E, 0x35, 0x96, 0x0F, 0x9A, 0x69, 0xA3, 0x07,
    0x03, 0x95, 0x83, 0xDD, 0x71, 0x5C, 0x49, 0x1E, 0xBF, 0x67, 0xD8, 0x07, 0x68, 0xD2, 0x12, 0x07,
    0x67, 0x22, 0x86, 0xCD, 0x2B, 0x16, 0x2B, 0xF6, 0x64, 0xF6, 0xA1, 0xA5, 0x87, 0x5A, 0x95, 0xDB,
    0xC1, 0xBC, 0x8C, 0x7A, 0xCC, 0xBA, 0x3D, 0x87, 0x48, 0xD4, 0x25, 0x33, 0x90, 0x1F, 0x25, 0x8F,
    0x73, 0x04, 0xCD, 0xE9, 0x06, 0x16, 0x92, 0x7C, 0x1D, 0x53, 0xF1, 0x0E, 0x35, 0xF6, 0x5B, 0x91,
    0x10, 0x9F, 0xF2, 0x6E, 0xE9, 0xE0, 0xCA, 0xB0, 0x3D, 0x5A, 0xE5, 0x48, 0x62, 0x79, 0x2A, 0x99,
    0x6C, 0x74, 0x5B, 0x4C, 0x1D, 0x4B, 0x29, 0x4F, 0xD2, 0x81, 0x76, 0x39, 0x6B, 0x73, 0xFD, 0x3C,
    0x0B, 0x84, 0x60, 0x7B, 0x28, 0xAF, 0x66, 0xD0, 0x4A, 0x25, 0x01, 0x47, 0xC8, 0x47, 0x7F, 0xF7,
    0x01, 0xA1, 0x3A, 0x19, 0xBC, 0xF8, 0x12, 0xA1, 0xA0, 0x40, 0xC9, 0xB7, 0x89, 0xC3, 0x3A, 0x20,
    0xA5, 0x9E, 0x98, 0xC6, 0x2B, 0x4A, 0x38, 0x13, 0x99, 0xF2, 0xA1, 0x28, 0x5B, 0x58, 0x32, 0x6C,
    0xF0, 0xAD, 0xD2, 0xFA, 0xB0, 0xEC, 0xDD, 0x03, 0x09, 0xCD, 0x9C, 0xE3, 0x73, 0x10, 0x77, 0xE4,
    0x66, 0xA2,
];

#[rustfmt::skip]
const GOLDEN_Q6_K_F32_BITS: [u32; 256] = [
    0xC0732400, 0xC0665800, 0x40598C00, 0xC0598C00, 0xC03FF400, 0x408CC400, 0xBF199000, 0x40732400,
    0x403FF400, 0xBECCC000, 0x3ECCC000, 0xBECCC000, 0x40732400, 0x40665800, 0xBF7FF000, 0xC0665800,
    0x41E00B98, 0xC2009E5C, 0xC1F0A428, 0x41A5F5A0, 0xC18D10C8, 0x41B68E30, 0x41155D10, 0xC1F0A428,
    0x3F84C480, 0xC16857E0, 0xC184C480, 0x41E857E0, 0xC1F8F070, 0x41CF7308, 0x41E857E0, 0x41D7BF50,
    0x415CBF00, 0xBF132A00, 0x405CBF00, 0x4137F480, 0x414A59C0, 0x40932A00, 0x40132A00, 0x41855E10,
    0xC1258F40, 0xC17856E0, 0xC0B7F480, 0x4109F760, 0x40B7F480, 0xC1538C60, 0x412EC1E0, 0x41538C60,
    0x3E665800, 0xBF532600, 0xC00B2A80, 0x3F798A00, 0x3D999000, 0x40065E00, 0xBF065E00, 0xBFACC200,
    0x3F8FF700, 0xBF2CC200, 0xBFE65800, 0xBF2CC200, 0x3F199000, 0xBF865E00, 0x3FACC200, 0xBF2CC200,
    0x403FF400, 0x418FF700, 0xBF7FF000, 0xC1D7F280, 0xBFFFF000, 0xC1C7F380, 0x415FF200, 0xC1DFF200,
    0xC0FFF000, 0xC1F7F080, 0x41A7F580, 0x41CFF300, 0x412FF500, 0x41A7F580, 0x41C7F380, 0x4197F680,
    0xC0A7F580, 0xC0BFF400, 0x402FF500, 0x4097F680, 0x402FF500, 0x00000000, 0x3FBFF400, 0xBF9FF600,
    0xC0FFF000, 0x3F9FF600, 0xC0FFF000, 0xC097F680, 0xC0C7F380, 0xC087F780, 0x409FF600, 0x40DFF200,
    0xC0D1F2E0, 0xC027F580, 0xC043F3C0, 0xC043F3C0, 0xC119F660, 0xC0C3F3C0, 0xC0EDF120, 0xC0DFF200,
    0x4112F6D0, 0x3FA7F580, 0xC043F3C0, 0xC15FF200, 0xC043F3C0, 0xC08BF740, 0x4135F4A0, 0xC15FF200,
    0x3F999000, 0xBEACC200, 0x3E999000, 0x3DE65800, 0x3F6FF100, 0xBE3FF400, 0x3EE65800, 0xBF232900,
    0x3E3FF400, 0x3F798A00, 0x3F365B00, 0x3F199000, 0xBF532600, 0x3DE65800, 0x3F0FF700, 0xBF199000,
    0x3F819180, 0x3FC98D00, 0xBF2CC200, 0x3EACC200, 0x401729C0, 0x403B2780, 0xBF9E5C80, 0x3F8FF700,
    0x40498D00, 0x403B2780, 0x3FD7F280, 0xC01729C0, 0x3F819180, 0xC03B2780, 0xBF0FF700, 0x401729C0,
    0xC118F670, 0x40F4BD80, 0xC14BF340, 0x40CBF340, 0x418EC3E0, 0x40CBF340, 0xC141C0B0, 0x416A8AF0,
    0xC0A32900, 0x40232900, 0xC0E05860, 0xC193DD28, 0x41232900, 0xC12D5B90, 0x404BF340, 0xC12D5B90,
    0xC210F6F0, 0xC20BF740, 0x4181F7E0, 0x4133F4C0, 0x41DBF240, 0x40EFF100, 0xC215F6A0, 0xC1C7F380,
    0xC1BDF420, 0xC210F6F0, 0x3F9FF600, 0xC01FF600, 0x40C7F380, 0xC201F7E0, 0x415BF240, 0xC21AF650,
    0xC0B98E00, 0x4133C190, 0x3F398E00, 0xBF398E00, 0x4050BFC0, 0x00000000, 0x4067F180, 0xC1398E00,
    0x4096C360, 0xC0FF2340, 0xC11C8FD0, 0x40398E00, 0x3F398E00, 0x4050BFC0, 0xC0FF2340, 0x4110F6F0,
    0x421576A8, 0xC037F480, 0xC209F760, 0x40B7F480, 0xC1CEF310, 0xC1C373C8, 0x41A0F5F0, 0xC1AC7538,
    0xC109F760, 0x41C373C8, 0x41FCF030, 0xC21576A8, 0x4209F760, 0x421B364C, 0xC20FB704, 0xC19576A8,
    0xC0199000, 0x3F7FF000, 0x3FCCC000, 0x409FF600, 0xC0199000, 0x40865E00, 0xC0732400, 0x3FCCC000,
    0x40199000, 0xC0B98E00, 0xBECCC000, 0xBF199000, 0x3FB32800, 0x403FF400, 0xC0665800, 0xBFCCC000,
    0x4214B6B4, 0x80000000, 0x41EDF120, 0x41D625D0, 0x80000000, 0xC1CA4028, 0x4208D10C, 0xC1268F30,
    0xBFBE5A80, 0x4182DE38, 0xC23867AC, 0x80000000, 0xC08EC3E0, 0xC23867AC, 0x42209C5C, 0x4208D10C,
    0x3EB32800, 0x40498D00, 0x40A7F580, 0x40F65700, 0xC0C98D00, 0xBF332800, 0xC0DFF200, 0xC0EB2480,
    0x3F865E00, 0x40EB2480, 0x409CC300, 0xC11CC300, 0xC05FF200, 0xC0498D00, 0xC127F580, 0xC01CC300,
];

#[rustfmt::skip]
const GOLDEN_Q4_K_BYTES: [u8; 144] = [
    0x7B, 0x24, 0x7B, 0x20, 0x33, 0x18, 0x6D, 0x08, 0x14, 0xCC, 0x4B, 0x63, 0xC9, 0x7F, 0x2A, 0x18,
    0xB7, 0xBD, 0xF0, 0x3F, 0xA6, 0x0D, 0x3E, 0xA4, 0xD9, 0x30, 0x9E, 0x84, 0x3E, 0xB7, 0xC5, 0x26,
    0xE6, 0x3E, 0x60, 0x19, 0x0A, 0xB9, 0xBD, 0xB6, 0x8E, 0x68, 0xF4, 0x19, 0x92, 0x5E, 0x9C, 0x43,
    0xF1, 0x70, 0xBD, 0xCC, 0x96, 0x6E, 0xCC, 0xB8, 0xF2, 0xF9, 0x0A, 0x0C, 0x2C, 0xF6, 0x26, 0x71,
    0xAD, 0x8E, 0x57, 0x61, 0x37, 0x7D, 0x4F, 0x4A, 0xD4, 0x52, 0xAF, 0xFF, 0x6E, 0x9A, 0xA2, 0xD6,
    0x16, 0xBE, 0xF9, 0xF6, 0x0C, 0x01, 0x41, 0x74, 0xF3, 0xB6, 0x52, 0x67, 0x39, 0x6B, 0x27, 0x2F,
    0xFB, 0xC9, 0x97, 0x18, 0xDF, 0x19, 0x4E, 0x7C, 0xB0, 0x89, 0xE5, 0x99, 0x62, 0xB6, 0x78, 0x3F,
    0x3E, 0xA5, 0x87, 0x46, 0x82, 0x5F, 0xB1, 0xCA, 0x37, 0x2D, 0x19, 0xA5, 0x35, 0x8A, 0x65, 0x4D,
    0x54, 0x5A, 0xB3, 0x39, 0x34, 0x1A, 0x29, 0x07, 0x58, 0x74, 0x58, 0xD1, 0xD8, 0x3F, 0xD3, 0x7B,
];

#[rustfmt::skip]
const GOLDEN_Q4_K_F32_BITS: [u32; 256] = [
    0x40C25720, 0x4136DBF0, 0xBE333800, 0x41536C10, 0x40A5C700, 0x4136DBF0, 0x41452400, 0x40594D80,
    0x40FB7760, 0xBE333800, 0x41452400, 0x40594D80, 0x41452400, 0x40C25720, 0x408936E0, 0x40A5C700,
    0x40A5C700, 0x41452400, 0xBE333800, 0x40FB7760, 0x410C03C0, 0x40FB7760, 0x4136DBF0, 0x40A5C700,
    0x41452400, 0x40DEE740, 0x40594D80, 0x40FB7760, 0x3FCE1A00, 0x41452400, 0x412893E0, 0x40202D40,
    0x40907EC0, 0x40907EC0, 0x40C642C0, 0x3F93DB00, 0x40830DC0, 0xBDD71000, 0x3F93DB00, 0x40830DC0,
    0x40AB60C0, 0x3F93DB00, 0x406B3980, 0x40505780, 0x3F93DB00, 0x40907EC0, 0x409DEFC0, 0x3F3C2E00,
    0x40B8D1C0, 0x3F93DB00, 0x401A9380, 0x3EA14C00, 0xBDD71000, 0x40907EC0, 0x40907EC0, 0x40907EC0,
    0x40505780, 0x401A9380, 0x40C642C0, 0x3EA14C00, 0x406B3980, 0x3FFF6300, 0x406B3980, 0x3FC99F00,
    0x3F30FA80, 0xBDC52400, 0x412246E8, 0x4115ACF8, 0x409422B0, 0x412EE0D8, 0x4115ACF8, 0x40C68A70,
    0x3FBD4CC0, 0x40DFBE50, 0x40F8F230, 0x4115ACF8, 0x4115ACF8, 0x409422B0, 0x409422B0, 0x3F30FA80,
    0x412246E8, 0x412EE0D8, 0x40AD5690, 0x3F30FA80, 0x40AD5690, 0x412246E8, 0x413B7AC8, 0x40F8F230,
    0x404375E0, 0x3FBD4CC0, 0x413B7AC8, 0x413B7AC8, 0x412EE0D8, 0x40F8F230, 0x3FBD4CC0, 0x409422B0,
    0x3FE59FC0, 0x3F2C7F80, 0x3F9DEFC0, 0x3FAFDBC0, 0x3F742F80, 0x3F08A780, 0x3FAFDBC0, 0x3F9DEFC0,
    0x3FE59FC0, 0x3FE59FC0, 0xBE9CD100, 0xBE9CD100, 0xBCD71000, 0x3FE59FC0, 0xBCD71000, 0x3F2C7F80,
    0x3F8C03C0, 0x3F505780, 0x3EC99F00, 0x3F08A780, 0x3DE8FC00, 0x3F2C7F80, 0x3E81EF00, 0x3E81EF00,
    0x3FC1C7C0, 0x3EC99F00, 0x3F8C03C0, 0x3FE59FC0, 0x3F08A780, 0x3F742F80, 0x3F8C03C0, 0x3FC1C7C0,
    0x3F571000, 0x40066A00, 0x3FA80480, 0x3F571000, 0x3FE48100, 0x3D571000, 0x3D571000, 0x3F066A00,
    0x3EBC2E00, 0x3F571000, 0x3E571000, 0x3F7F6300, 0x3FA80480, 0x3FD05780, 0x3F7F6300, 0x40107EC0,
    0x3FD05780, 0x3FA80480, 0x3F7F6300, 0x3F93DB00, 0x40107EC0, 0x3FA80480, 0x40066A00, 0x3FE48100,
    0xBDD71000, 0x3FA80480, 0x3F2EBD00, 0x3FA80480, 0x3E571000, 0x3F571000, 0x3F93DB00, 0x40107EC0,
    0xBE600600, 0x401A0420, 0x405D3920, 0x405D3920, 0xBEF66D00, 0xBEF66D00, 0x3F119D80, 0x3FAD9E40,
    0x405D3920, 0x401A0420, 0x3F54D280, 0x3F8C03C0, 0x3E9CD100, 0x3F8C03C0, 0x3D333800, 0x3D333800,
    0x405D3920, 0x402AD160, 0x3FF0D340, 0xBE600600, 0x403B9EA0, 0xBE600600, 0x3F119D80, 0x3FAD9E40,
    0x401A0420, 0x3FCF38C0, 0x404C6BE0, 0x3FF0D340, 0x3F8C03C0, 0x401A0420, 0x3FAD9E40, 0x3E9CD100,
    0x40C6D220, 0x400788C0, 0x4041C7C0, 0x4024A840, 0x3F40A900, 0x40D561E0, 0x3E985600, 0x408C9320,
    0x4041C7C0, 0x40B84260, 0x407C06C0, 0x400788C0, 0x400788C0, 0x408C9320, 0x400788C0, 0x40B84260,
    0x3FD4D280, 0x408C9320, 0x3F9A9380, 0x407C06C0, 0x3FD4D280, 0x408C9320, 0x407C06C0, 0x4041C7C0,
    0x405EE740, 0x3FD4D280, 0x405EE740, 0x3E985600, 0x405EE740, 0x40D561E0, 0x3F9A9380, 0x409B22E0,
    0x3E8AE500, 0x3FA02D40, 0x3F78AA80, 0x3ED29500, 0x3F78AA80, 0x3F0D2280, 0x3FB21940, 0x3FC40540,
    0x3E8AE500, 0x3E066A00, 0xBC0F6000, 0x3FA02D40, 0x3E8AE500, 0x3F78AA80, 0x3F30FA80, 0x3ED29500,
    0x3F0D2280, 0x3F0D2280, 0x3FB21940, 0x3E8AE500, 0x3E8AE500, 0xBC0F6000, 0x3E066A00, 0xBE185600,
    0x3F0D2280, 0x3F54D280, 0x3F0D2280, 0x3FD5F140, 0x3FD5F140, 0x3E8AE500, 0x3FD5F140, 0x3F54D280,
];

#[rustfmt::skip]
const GOLDEN_IQ4_XS_BYTES: [u8; 136] = [
    0x66, 0x1E, 0x4D, 0xAD, 0x61, 0x9E, 0x27, 0x35, 0x68, 0xAB, 0xAD, 0xCA, 0x3E, 0x68, 0x89, 0xE7,
    0x4D, 0xF4, 0xAF, 0x96, 0xA6, 0xA7, 0xB1, 0xBF, 0xA5, 0x93, 0xFA, 0x2E, 0x4F, 0xFF, 0x51, 0xCA,
    0xBC, 0x8C, 0x8D, 0x5E, 0xB9, 0x95, 0x6D, 0x47, 0xAF, 0x64, 0x15, 0x3B, 0x2B, 0x8C, 0xEA, 0xBD,
    0x53, 0xFA, 0x48, 0x7A, 0x05, 0x70, 0x32, 0xFE, 0x44, 0xF5, 0xD0, 0xBC, 0x89, 0xB7, 0xBD, 0xAA,
    0xF5, 0xC2, 0xFE, 0x5C, 0x20, 0x3B, 0x6E, 0x4B, 0xC9, 0x38, 0xE0, 0xF1, 0xCD, 0xE5, 0xBD, 0x21,
    0xAA, 0x37, 0xCC, 0x73, 0xD6, 0xB8, 0x6E, 0x77, 0x42, 0x37, 0xE8, 0xFE, 0x9C, 0x04, 0x4F, 0x0C,
    0x17, 0x98, 0x26, 0xFE, 0x18, 0x9F, 0x8E, 0xD7, 0x15, 0x32, 0x84, 0x59, 0xB1, 0x43, 0x50, 0xD5,
    0xFA, 0x96, 0x45, 0x06, 0x3D, 0x39, 0xC4, 0x64, 0x97, 0x74, 0xA2, 0xF2, 0x02, 0x36, 0xCD, 0x91,
    0xA8, 0x04, 0x81, 0x49, 0xA1, 0x2F, 0xCB, 0xC0,
];

#[rustfmt::skip]
const GOLDEN_IQ4_XS_F32_BITS: [u32; 256] = [
    0xBDBFF400, 0xC063F1C0, 0xC0CEF310, 0xC015F6A0, 0xC10577A8, 0xBDBFF400, 0xBF9BF640, 0x3F6FF100,
    0xC0CEF310, 0x4092F6D0, 0xC1297568, 0x4003F7C0, 0x4003F7C0, 0x3F6FF100, 0x411BF640, 0xC1297568,
    0x4003F7C0, 0xC015F6A0, 0xC015F6A0, 0xC09EF610, 0x40C2F3D0, 0x4003F7C0, 0xBDBFF400, 0xC10577A8,
    0x4092F6D0, 0xC1297568, 0xC015F6A0, 0xBF9BF640, 0xC015F6A0, 0xC015F6A0, 0xC063F1C0, 0xC063F1C0,
    0xC099F660, 0xC10EF710, 0x405BF240, 0x4143C090, 0x41788A10, 0x41788A10, 0xC164BE80, 0x405BF240,
    0x40E924A0, 0x40E924A0, 0x4117C350, 0x4143C090, 0x3FE4BE80, 0xC099F660, 0x4117C350, 0xBFAFF500,
    0x405BF240, 0x3FE4BE80, 0x41788A10, 0xC1368E30, 0xC0D78C20, 0x41788A10, 0xC099F660, 0x40E924A0,
    0x40A728C0, 0x3E0CC400, 0x3E0CC400, 0xC099F660, 0x40A728C0, 0x3FE4BE80, 0xC0418D80, 0xC0D78C20,
    0xC14B59B0, 0x40B05B60, 0x407BF040, 0xC088C440, 0xC088C440, 0xC0BEC0E0, 0xC033F4C0, 0xC0F856E0,
    0x40E9F160, 0xC033F4C0, 0xBDE65800, 0xC033F4C0, 0x407BF040, 0x41648B50, 0x41155D10, 0xC1202930,
    0xC033F4C0, 0x401E5C80, 0x413B2780, 0x40E9F160, 0x41155D10, 0xBDE65800, 0xC1202930, 0xC088C440,
    0x407BF040, 0xC14B59B0, 0x40B05B60, 0x3F8FF700, 0x41648B50, 0x3F8FF700, 0x40E9F160, 0xC14B59B0,
    0x40092AA0, 0x3FC3F3C0, 0x40B1C1B0, 0xC0145D20, 0xBF119080, 0x3EDFF200, 0xC0412720, 0xBF8BF740,
    0x3FC3F3C0, 0x406857E0, 0xC07923A0, 0xC0145D20, 0x40B1C1B0, 0xBFD4BF80, 0xC07923A0, 0xBFD4BF80,
    0x40092AA0, 0xC09E2950, 0xC0412720, 0xBFD4BF80, 0xBD332800, 0xBFD4BF80, 0xBFD4BF80, 0xBF8BF740,
    0xC09E2950, 0xC0145D20, 0xC09E2950, 0x3FC3F3C0, 0x406857E0, 0x4035F4A0, 0x3F765700, 0x40092AA0,
    0xBF3B2780, 0xBD665800, 0x40E48B50, 0x40BB2780, 0xC07856E0, 0x3FFBF040, 0xC07856E0, 0x40BB2780,
    0xBFB3F4C0, 0x3F0FF700, 0xC03EC0E0, 0x4069F160, 0x3F9E5C80, 0xBD665800, 0xC0A02930, 0x3F0FF700,
    0xC03EC0E0, 0x4069F160, 0xC0A02930, 0xC0CB59B0, 0xC03EC0E0, 0xC0A02930, 0xC008C440, 0x40955D10,
    0xBFB3F4C0, 0x4069F160, 0xC03EC0E0, 0x3F0FF700, 0xC07856E0, 0xC008C440, 0x3F9E5C80, 0x3F0FF700,
    0xC1155D10, 0xBF8FF700, 0x3DE65800, 0x41202930, 0x40BEC0E0, 0xC0B05B60, 0x414B59B0, 0x40BEC0E0,
    0xBF8FF700, 0x3DE65800, 0xC01E5C80, 0x41202930, 0x3DE65800, 0x414B59B0, 0x41202930, 0xBF8FF700,
    0xC0B05B60, 0xC0E9F160, 0x41202930, 0x414B59B0, 0x3FBB2780, 0xC1648B50, 0xC0B05B60, 0xC1648B50,
    0xC13B2780, 0x3FBB2780, 0xC1155D10, 0x414B59B0, 0xC13B2780, 0x3FBB2780, 0x3DE65800, 0x40F856E0,
    0xBF8BF740, 0xC025F5A0, 0xBFC3F3C0, 0x3ECFF300, 0xC04FF300, 0xC001F7E0, 0xC07DF020, 0xBF8BF740,
    0x3F47F380, 0xBF2FF500, 0xBF8BF740, 0xBF2FF500, 0x4009F760, 0x3ECFF300, 0xBFC3F3C0, 0xBFC3F3C0,
    0xC04FF300, 0xC001F7E0, 0x3CFFF000, 0xBF8BF740, 0x3F97F680, 0xBFC3F3C0, 0xBF8BF740, 0x4009F760,
    0x4061F1E0, 0x3ECFF300, 0xBFC3F3C0, 0xC07DF020, 0xC001F7E0, 0xC001F7E0, 0x3FD3F2C0, 0xBF2FF500,
    0xBE3FF400, 0xBF6B2480, 0xBFC726C0, 0xBFC726C0, 0xBFC726C0, 0xBED32600, 0x3FA58F40, 0xBFF98A00,
    0x3C999000, 0xBF6B2480, 0xBFF98A00, 0x3E798A00, 0xBFF98A00, 0x40079120, 0x3F365B00, 0xC0185CE0,
    0x3E798A00, 0xBE3FF400, 0x3EEFF100, 0x40079120, 0xC0185CE0, 0xBF9BF640, 0x3F7E5680, 0x3E798A00,
    0x3EEFF100, 0xC0185CE0, 0x3C999000, 0xBF6B2480, 0x3EEFF100, 0xBFC726C0, 0x3F7E5680, 0x3F7E5680,
];

#[rustfmt::skip]
const GOLDEN_IQ4_NL_BYTES: [u8; 36] = [
    0xAE, 0x1F, 0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D,
    0x1E, 0x0F, 0x1F, 0x9D, 0x78, 0x6D, 0x9E, 0x24, 0x4D, 0x91, 0xB5, 0x43, 0x7E, 0xE7, 0x51, 0x08,
    0xD0, 0x1B, 0x6D, 0xEE,
];

#[rustfmt::skip]
const GOLDEN_IQ4_NL_F32_BITS: [u32; 64] = [
    0xBF73D480, 0xBF47AC00, 0xBF1F5A80, 0xBEF99700, 0xBEBC2700, 0xBE866500, 0xBE28F400, 0xBD999800,
    0x3BF5C000, 0x3DC7AC00, 0x3E3FFE00, 0x3E91EA00, 0x3ECB8300, 0x3F047980, 0x3F2ADF80, 0x3F58F380,
    0x3F58F380, 0x3F2ADF80, 0x3F047980, 0x3ECB8300, 0x3E91EA00, 0x3E3FFE00, 0x3DC7AC00, 0x3BF5C000,
    0xBD999800, 0xBE28F400, 0xBE866500, 0xBEBC2700, 0xBEF99700, 0xBF1F5A80, 0xBF47AC00, 0xBF73D480,
    0xBBA3E000, 0xBEB0AD80, 0xBEE3E380, 0x3E7AEF00, 0xBEB0AD80, 0x3F052600, 0x3E333D00, 0x3EA66F80,
    0xBEE3E380, 0x3D4CD800, 0x3F052600, 0xBBA3E000, 0x3F229840, 0xBE429A00, 0xBEB0AD80, 0xBEE3E380,
    0x3D4CD800, 0x3DE15400, 0xBD852600, 0x3ED48680, 0x3E7AEF00, 0xBD852600, 0xBE429A00, 0x3E7AEF00,
    0x3D4CD800, 0xBEE3E380, 0x3E333D00, 0x3F229840, 0xBEB0AD80, 0x3F052600, 0x3DE15400, 0xBEE3E380,
];

#[rustfmt::skip]
const GOLDEN_IQ3_S_BYTES: [u8; 110] = [
    0x66, 0x1A, 0x08, 0xE2, 0x78, 0x6A, 0x8E, 0x65, 0x05, 0x89, 0x4C, 0x1A, 0x67, 0xDE, 0x2E, 0x4C,
    0x78, 0x18, 0x8C, 0x60, 0x50, 0xBD, 0x8E, 0x8A, 0x89, 0x09, 0x68, 0x24, 0x29, 0x31, 0x11, 0x80,
    0x8B, 0x25, 0x13, 0x4B, 0x55, 0x51, 0x38, 0x20, 0x15, 0xD7, 0x25, 0x65, 0xE3, 0x5F, 0x8B, 0x0C,
    0xA6, 0x70, 0xCA, 0x64, 0x1A, 0x2A, 0x11, 0x11, 0x71, 0x1E, 0xCA, 0x67, 0xC6, 0xE9, 0x33, 0x78,
    0xB9, 0x9E, 0x4A, 0xD8, 0xB3, 0x54, 0x2E, 0xDD, 0xFE, 0x75, 0xE4, 0x34, 0x57, 0x82, 0xF0, 0x5A,
    0xBC, 0xEE, 0x87, 0xBB, 0x63, 0xED, 0x94, 0x97, 0xEF, 0xE3, 0x15, 0x3B, 0x7E, 0xD1, 0x5F, 0xD5,
    0x89, 0xFA, 0xAD, 0xA2, 0xE5, 0x88, 0xC0, 0x91, 0x30, 0xA4, 0xD4, 0x4C, 0x07, 0x2E,
];

#[rustfmt::skip]
const GOLDEN_IQ3_S_F32_BITS: [u32; 256] = [
    0x3E819180, 0x3DACC200, 0xBCE65800, 0x3CE65800, 0x3EBB2780, 0xBE498D00, 0xBCE65800, 0xBED7F280,
    0x3DACC200, 0x3E498D00, 0xBCE65800, 0x3DACC200, 0xBCE65800, 0xBE498D00, 0x3DACC200, 0x3E819180,
    0xBE0FF700, 0xBDACC200, 0xBE0FF700, 0x3DACC200, 0xBE0FF700, 0x3CE65800, 0xBED7F280, 0x3CE65800,
    0x3E9E5C80, 0xBED7F280, 0x3E819180, 0x3E0FF700, 0x3CE65800, 0x3E9E5C80, 0x3DACC200, 0xBDACC200,
    0x3E819180, 0x3ED7F280, 0x3F425A40, 0x3DACC200, 0xBE819180, 0xBDACC200, 0xBE819180, 0xBDACC200,
    0x3DACC200, 0xBED7F280, 0x3FA1F5E0, 0xBDACC200, 0xBF425A40, 0x3DACC200, 0xBDACC200, 0x3FA1F5E0,
    0x3DACC200, 0x3F425A40, 0xBE819180, 0xBF1729C0, 0xBE819180, 0xBED7F280, 0x3F425A40, 0xBDACC200,
    0x3DACC200, 0xBFA1F5E0, 0xBED7F280, 0xBF425A40, 0x3DACC200, 0xBF6D8AC0, 0xBFA1F5E0, 0xBED7F280,
    0xBD9FF600, 0xBF81F7E0, 0xBF81F7E0, 0x3F33F4C0, 0x3F95F6A0, 0x3EC7F380, 0x3D9FF600, 0xBF33F4C0,
    0xBF0BF740, 0xBF33F4C0, 0x3F33F4C0, 0xBD9FF600, 0xBD9FF600, 0xBE6FF100, 0x3F95F6A0, 0xBE6FF100,
    0xBF5BF240, 0xBE6FF100, 0x3F95F6A0, 0x3F33F4C0, 0x3F0BF740, 0xBE6FF100, 0xBF81F7E0, 0x3F33F4C0,
    0xBD9FF600, 0x3F5BF240, 0xBE6FF100, 0xBE6FF100, 0x3F95F6A0, 0xBF0BF740, 0xBF5BF240, 0xBEC7F380,
    0x3E0FF700, 0x3E0FF700, 0xBED7F280, 0x3CE65800, 0xBE9E5C80, 0x3E498D00, 0x3DACC200, 0xBCE65800,
    0xBE498D00, 0xBCE65800, 0xBDACC200, 0x3E498D00, 0xBE9E5C80, 0x3E0FF700, 0x3E0FF700, 0xBCE65800,
    0xBE9E5C80, 0xBE9E5C80, 0xBEBB2780, 0xBE0FF700, 0x3DACC200, 0xBCE65800, 0xBDACC200, 0xBDACC200,
    0xBE819180, 0xBE498D00, 0x3EBB2780, 0x3E819180, 0x3E819180, 0xBE819180, 0xBDACC200, 0xBCE65800,
    0xBEA7F580, 0x3F03F7C0, 0xBD3FF400, 0x3D3FF400, 0xBED7F280, 0x3F1BF640, 0x3ED7F280, 0x3EA7F580,
    0xBE0FF700, 0xBED7F280, 0x3F1BF640, 0xBEA7F580, 0xBED7F280, 0xBED7F280, 0x3F03F7C0, 0x3EA7F580,
    0x3EA7F580, 0xBF03F7C0, 0xBE6FF100, 0xBD3FF400, 0xBEA7F580, 0xBEA7F580, 0xBD3FF400, 0x3EA7F580,
    0xBE6FF100, 0x3F1BF640, 0x3D3FF400, 0x3D3FF400, 0xBF33F4C0, 0x3F1BF640, 0xBD3FF400, 0xBE6FF100,
    0xBC199000, 0xBD0CC400, 0xBB4CC000, 0xBCB32800, 0xBC7FF000, 0x3B4CC000, 0xBD3FF400, 0x3B4CC000,
    0xBB4CC000, 0x3CE65800, 0xBB4CC000, 0x3D3FF400, 0xBCE65800, 0x3C7FF000, 0xBB4CC000, 0xBCE65800,
    0xBCE65800, 0x3CB32800, 0x3D265C00, 0xBCE65800, 0x3D0CC400, 0x3C7FF000, 0x3B4CC000, 0xBB4CC000,
    0x3B4CC000, 0xBCB32800, 0x3C7FF000, 0xBD0CC400, 0xBCB32800, 0xBB4CC000, 0xBC7FF000, 0xBCE65800,
    0xBEE7F180, 0x3E8B2A80, 0xBDB98E00, 0xBEE7F180, 0x3DB98E00, 0xBFADF520, 0x3DB98E00, 0xBF50BFC0,
    0x3E8B2A80, 0xBE8B2A80, 0x3DB98E00, 0x3F225C40, 0x3F7F2340, 0xBDB98E00, 0x3E8B2A80, 0xBF225C40,
    0xBF7F2340, 0x3F7F2340, 0xBF96C360, 0x3EE7F180, 0x3F7F2340, 0xBF7F2340, 0xBF96C360, 0xBEE7F180,
    0x3DB98E00, 0x3E8B2A80, 0x3EE7F180, 0xBF50BFC0, 0x3EE7F180, 0x3EE7F180, 0x3DB98E00, 0xBF225C40,
    0x3D9FF600, 0x3E0FF700, 0x3D9FF600, 0x3E4FF300, 0x3C7FF000, 0x3D9FF600, 0xBE6FF100, 0xBC7FF000,
    0xBE6FF100, 0x3D9FF600, 0x3D3FF400, 0x3E4FF300, 0xBD3FF400, 0x3D9FF600, 0x3D9FF600, 0xBD9FF600,
    0x3D9FF600, 0x3D3FF400, 0x3D9FF600, 0x3DDFF200, 0xBC7FF000, 0xBE6FF100, 0x3D9FF600, 0x3E0FF700,
    0x3DDFF200, 0x3E2FF500, 0xBE2FF500, 0x3E2FF500, 0x3D3FF400, 0xBD9FF600, 0x3DDFF200, 0xBD3FF400,
];

#[rustfmt::skip]
const GOLDEN_Q2_0_BYTES: [u8; 36] = [
    0x00, 0x2C, 0xE4, 0xF5, 0xC6, 0xD7, 0xA0, 0xB1, 0x82, 0x93, 0x6C, 0x7D, 0x4E, 0x5F, 0x28, 0x39,
    0x0A, 0x1B, 0x00, 0xA8, 0x46, 0x53, 0xB3, 0xD5, 0xBC, 0xCA, 0x9B, 0x9E, 0x37, 0xBF, 0x9F, 0x55,
    0x33, 0xAC, 0x65, 0x00,
];

#[rustfmt::skip]
const GOLDEN_Q2_0_F32_BITS: [u32; 128] = [
    0xBD800000, 0x00000000, 0x3D800000, 0x3E000000, 0x00000000, 0x00000000, 0x3E000000, 0x3E000000,
    0x3D800000, 0x00000000, 0xBD800000, 0x3E000000, 0x3E000000, 0x00000000, 0x00000000, 0x3E000000,
    0xBD800000, 0xBD800000, 0x3D800000, 0x3D800000, 0x00000000, 0xBD800000, 0x3E000000, 0x3D800000,
    0x3D800000, 0xBD800000, 0xBD800000, 0x3D800000, 0x3E000000, 0xBD800000, 0x00000000, 0x3D800000,
    0xBD800000, 0x3E000000, 0x3D800000, 0x00000000, 0x00000000, 0x3E000000, 0x3E000000, 0x00000000,
    0x3D800000, 0x3E000000, 0xBD800000, 0x00000000, 0x3E000000, 0x3E000000, 0x00000000, 0x00000000,
    0xBD800000, 0x3D800000, 0x3D800000, 0xBD800000, 0x00000000, 0x3D800000, 0x3E000000, 0xBD800000,
    0x3D800000, 0x3D800000, 0xBD800000, 0xBD800000, 0x3E000000, 0x3D800000, 0x00000000, 0xBD800000,
    0xBD000000, 0x80000000, 0x3D000000, 0x80000000, 0xBD800000, 0x3D000000, 0x80000000, 0x80000000,
    0xBD800000, 0x3D000000, 0xBD800000, 0xBD000000, 0x80000000, 0x80000000, 0x80000000, 0xBD800000,
    0x3D000000, 0xBD800000, 0xBD800000, 0xBD000000, 0xBD000000, 0xBD000000, 0x3D000000, 0xBD800000,
    0xBD800000, 0xBD000000, 0x80000000, 0xBD000000, 0xBD000000, 0xBD800000, 0x80000000, 0xBD000000,
    0xBD800000, 0x80000000, 0xBD800000, 0x3D000000, 0xBD800000, 0xBD800000, 0xBD800000, 0xBD000000,
    0xBD800000, 0xBD800000, 0x80000000, 0xBD000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
    0xBD800000, 0x3D000000, 0xBD800000, 0x3D000000, 0x3D000000, 0xBD800000, 0xBD000000, 0xBD000000,
    0x80000000, 0x80000000, 0xBD000000, 0x80000000, 0x3D000000, 0x3D000000, 0x3D000000, 0x3D000000,
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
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

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - new_exp) as u32;
        return sign | ((m >> shift) as u16);
    }
    let round = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0fff) != 0);
    let lsb = (mant >> 13) & 1;
    let inc = u32::from(round != 0 && (sticky != 0 || lsb != 0));
    let h = (((new_exp as u32) << 10) | (mant >> 13)) + inc;
    sign | (h as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let f_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Build deterministic `Q8_0` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_q8_0_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_Q8_0_BLOCK_ELEMS));
    let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    let mut buf = vec![0xA5u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = prefix_bytes + r * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 41) as i32 - 20) as f32 * 0.0025;
            let d_bits = f32_to_f16_bits(if raw_d == 0.0 { 0.005 } else { raw_d });
            buf[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for i in 0..GGML_Q8_0_BLOCK_ELEMS {
                let q = ((rng.next_u32() % 255) as i32 - 127) as i8;
                buf[off + 2 + i] = q as u8;
            }
        }
    }
    buf
}

/// Build deterministic `Q5_K` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_q5_k_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_Q5_K_BLOCK_ELEMS));
    let num_sb = k / GGML_Q5_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;
    let mut buf = vec![0x5Au8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_Q5_K_BLOCK_BYTES;
            let d_val = 0.0004 + ((rng.next_u32() % 15) as f32) * 0.0001;
            let dmin_val = 0.0002 + ((rng.next_u32() % 13) as f32) * 0.0001;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dmin_val).to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..32 {
                buf[off + 16 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..128 {
                buf[off + 48 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

/// Build deterministic `Q6_K` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_q6_k_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_Q6_K_BLOCK_ELEMS));
    let num_sb = k / GGML_Q6_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q6_K_BLOCK_BYTES;
    let mut buf = vec![0x66u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_Q6_K_BLOCK_BYTES;
            for i in 0..128 {
                buf[off + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..64 {
                buf[off + 128 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..16 {
                let sc = ((rng.next_u32() % 41) as i32 - 20) as i8;
                buf[off + 192 + i] = sc as u8;
            }
            let raw_d = ((rng.next_u32() % 21) as i32 - 10) as f32 * 0.0005;
            let d_val = if raw_d == 0.0 { 0.001 } else { raw_d };
            buf[off + 208..off + 210].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
        }
    }
    buf
}

/// Build deterministic `Q4_K` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_q4_k_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_Q4_K_BLOCK_ELEMS));
    let num_sb = k / GGML_Q4_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q4_K_BLOCK_BYTES;
    let mut buf = vec![0x44u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_Q4_K_BLOCK_BYTES;
            let d_val = 0.0004 + ((rng.next_u32() % 15) as f32) * 0.0001;
            let dmin_val = 0.0002 + ((rng.next_u32() % 13) as f32) * 0.0001;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dmin_val).to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..128 {
                buf[off + 16 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

/// Build deterministic `IQ4_XS` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_iq4_xs_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_IQ4_XS_BLOCK_ELEMS));
    let num_sb = k / GGML_IQ4_XS_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ4_XS_BLOCK_BYTES;
    let mut buf = vec![0x4Au8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_IQ4_XS_BLOCK_BYTES;
            let d_val = 0.00015 + ((rng.next_u32() % 9) as f32) * 0.00005;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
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

/// Build deterministic `IQ4_NL` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_iq4_nl_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_IQ4_NL_BLOCK_ELEMS));
    let num_blocks = k / GGML_IQ4_NL_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_IQ4_NL_BLOCK_BYTES;
    let mut buf = vec![0x4Eu8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = prefix_bytes + r * row_bytes + b * GGML_IQ4_NL_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 21) as i32 - 10) as f32 * 0.0004;
            let d_val = if raw_d == 0.0 { 0.0008 } else { raw_d };
            buf[off..off + 2].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
            for i in 0..16 {
                buf[off + 2 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

/// Build deterministic `IQ3_S` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_iq3_s_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_IQ3_S_BLOCK_ELEMS));
    let num_sb = k / GGML_IQ3_S_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ3_S_BLOCK_BYTES;
    let mut buf = vec![0x35u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_IQ3_S_BLOCK_BYTES;
            let d_val = 0.0004 + ((rng.next_u32() % 11) as f32) * 0.0001;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
            for i in 0..64 {
                buf[off + 2 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..8 {
                buf[off + 66 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..32 {
                buf[off + 74 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..4 {
                buf[off + 106 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

/// Build deterministic `Q2_0` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_q2_0_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_Q2_0_BLOCK_ELEMS));
    let num_blocks = k / GGML_Q2_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q2_0_BLOCK_BYTES;
    let mut buf = vec![0x20u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = prefix_bytes + r * row_bytes + b * GGML_Q2_0_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 41) as i32 - 20) as f32 * 0.005;
            let d_val = if raw_d == 0.0 { 0.01 } else { raw_d };
            buf[off..off + 2].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
            for i in 0..16 {
                buf[off + 2 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_format_bytes(
    format: GgmlWeightFormat,
    rows: usize,
    k: usize,
    prefix_bytes: usize,
    seed: u64,
) -> Vec<u8> {
    match format {
        GgmlWeightFormat::Q8_0 => build_q8_0_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q5K => build_q5_k_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q6K => build_q6_k_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q4K => build_q4_k_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Iq4Xs => build_iq4_xs_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Iq4Nl => build_iq4_nl_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Iq3S => build_iq3_s_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q2_0 => build_q2_0_bytes(rows, k, prefix_bytes, seed),
    }
}

fn dequant_q8_0_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(k);
    for b in 0..num_blocks {
        let off = base_off + row * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
        let d_bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let d = f16_bits_to_f32(d_bits) as f64;
        for i in 0..GGML_Q8_0_BLOCK_ELEMS {
            let q = bytes[off + 2 + i] as i8 as f64;
            out.push(d * q);
        }
    }
    out
}

fn dequant_q5_k_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_Q5_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_Q5_K_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
        let dmin = f16_bits_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])) as f64;
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[off + 4..off + 16]);
        let qh = &bytes[off + 16..off + 48];
        let qs = &bytes[off + 48..off + 176];
        for is in 0..8 {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let dl = d * (sc as f64);
            let ml = dmin * (m as f64);
            let p = is / 2;
            let is_hi = is & 1;
            let qh_mask = 1u8 << is;
            for l in 0..32 {
                let q_lo = if is_hi == 0 {
                    qs[p * 32 + l] & 0x0f
                } else {
                    qs[p * 32 + l] >> 4
                };
                let q_hi = if (qh[l] & qh_mask) != 0 { 16 } else { 0 };
                out[sb * 256 + is * 32 + l] = dl * ((q_lo + q_hi) as f64) - ml;
            }
        }
    }
    out
}

fn dequant_q6_k_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_Q6_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q6_K_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_Q6_K_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off + 208], bytes[off + 209]])) as f64;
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
                out[base] = d * (sc[is] as i8 as f64) * (q1 as f64);
                out[base + 32] = d * (sc[is + 2] as i8 as f64) * (q2 as f64);
                out[base + 64] = d * (sc[is + 4] as i8 as f64) * (q3 as f64);
                out[base + 96] = d * (sc[is + 6] as i8 as f64) * (q4 as f64);
            }
        }
    }
    out
}

fn dequant_q4_k_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_Q4_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q4_K_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_Q4_K_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
        let dmin = f16_bits_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])) as f64;
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[off + 4..off + 16]);
        let qs = &bytes[off + 16..off + 144];
        for is in 0..8 {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let dl = d * (sc as f64);
            let ml = dmin * (m as f64);
            let p = is / 2;
            let is_hi = is & 1;
            for l in 0..32 {
                let q = if is_hi == 0 {
                    qs[p * 32 + l] & 0x0f
                } else {
                    qs[p * 32 + l] >> 4
                };
                out[sb * 256 + is * 32 + l] = dl * (q as f64) - ml;
            }
        }
    }
    out
}

fn dequant_iq4_xs_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_IQ4_XS_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ4_XS_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_IQ4_XS_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
        let scales_h = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
        let scales_l = &bytes[off + 4..off + 8];
        let qs = &bytes[off + 8..off + 136];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f64);
            for j in 0..16 {
                let b = qs[ib * 16 + j];
                out[sb * 256 + ib * 32 + j] = dl * (KVALUES_IQ4_NL[(b & 0x0f) as usize] as f64);
                out[sb * 256 + ib * 32 + j + 16] = dl * (KVALUES_IQ4_NL[(b >> 4) as usize] as f64);
            }
        }
    }
    out
}

fn dequant_iq4_nl_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_blocks = k / GGML_IQ4_NL_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_IQ4_NL_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for blk in 0..num_blocks {
        let off = base_off + row * row_bytes + blk * GGML_IQ4_NL_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
        let qs = &bytes[off + 2..off + 18];
        for j in 0..16 {
            out[blk * 32 + j] = d * (KVALUES_IQ4_NL[(qs[j] & 0x0f) as usize] as f64);
            out[blk * 32 + j + 16] = d * (KVALUES_IQ4_NL[(qs[j] >> 4) as usize] as f64);
        }
    }
    out
}

fn dequant_iq3_s_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_IQ3_S_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ3_S_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_IQ3_S_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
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
            let db = d * ((1 + 2 * (sc4 as i32)) as f64);
            for q in 0..8 {
                let idx = (qs[ib32 * 8 + q] as usize) | ((((qh[ib32] >> q) & 1) as usize) << 8);
                let g = IQ3_S_GRID[idx];
                let sbyte = signs[ib32 * 4 + q / 2];
                let s_shift = (q & 1) * 4;
                for j in 0..4 {
                    let val = ((g >> (4 * j)) & 0x0f) as f64;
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

fn dequant_q2_0_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_blocks = k / GGML_Q2_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q2_0_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for blk in 0..num_blocks {
        let off = base_off + row * row_bytes + blk * GGML_Q2_0_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
        let qs = &bytes[off + 2..off + 18];
        for j in 0..64 {
            let q = ((qs[j / 4] >> ((j % 4) * 2)) & 3) as i32;
            out[blk * 64 + j] = ((q - 1) as f64) * d;
        }
    }
    out
}

fn dequant_row_f64(
    format: GgmlWeightFormat,
    bytes: &[u8],
    base_off: usize,
    row: usize,
    k: usize,
) -> Vec<f64> {
    match format {
        GgmlWeightFormat::Q8_0 => dequant_q8_0_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q5K => dequant_q5_k_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q6K => dequant_q6_k_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q4K => dequant_q4_k_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Iq4Xs => dequant_iq4_xs_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Iq4Nl => dequant_iq4_nl_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Iq3S => dequant_iq3_s_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q2_0 => dequant_q2_0_row_f64(bytes, base_off, row, k),
    }
}

fn expected_metal3_backend(format: GgmlWeightFormat, rows: usize) -> GgmlLinearBackend {
    use GgmlLinearBackend as B;
    use GgmlWeightFormat as F;
    match (format, rows) {
        (F::Q8_0, 1) => B::Q8_0GemvR1,
        (F::Q8_0, 2..=4) => B::Q8_0GemvR4,
        (F::Q8_0, 5..=8) => B::Q8_0SkinnyR8,
        (F::Q8_0, 9..=319) => B::Q8_0MatmulM64,
        (F::Q8_0, _) => B::Q8_0TiledF16,
        (F::Q5K, 1) => B::Q5KGemvR1,
        (F::Q5K, 2..=8) => B::Q5KSkinnyR8,
        (F::Q5K, 9..=319) => B::Q5KMatmulM64,
        (F::Q5K, _) => B::Q5KTiledF16,
        (F::Q6K, 1) => B::Q6KGemvR1,
        (F::Q6K, 2..=8) => B::Q6KSkinnyR8,
        (F::Q6K, 9..=319) => B::Q6KMatmulM64,
        (F::Q6K, _) => B::Q6KTiledF16,
        (F::Q4K, 1) => B::Q4KGemvR1,
        (F::Q4K, 2..=8) => B::Q4KSkinnyR8,
        (F::Q4K, 9..=319) => B::Q4KMatmulM64,
        (F::Q4K, _) => B::Q4KTiledF16,
        (F::Iq4Xs, 1) => B::Iq4XsGemvR1,
        (F::Iq4Xs, 2..=8) => B::Iq4XsSkinnyR8,
        (F::Iq4Xs, 9..=319) => B::Iq4XsMatmulM64,
        (F::Iq4Xs, _) => B::Iq4XsTiledF16,
        (F::Iq4Nl, 1) => B::Iq4NlGemvR1,
        (F::Iq4Nl, 2..=4) => B::Iq4NlGemvR4,
        (F::Iq4Nl, 5..=8) => B::Iq4NlSkinnyR8,
        (F::Iq4Nl, 9..=319) => B::Iq4NlMatmulM64,
        (F::Iq4Nl, _) => B::Iq4NlTiledF16,
        (F::Iq3S, 1) => B::Iq3SGemvR1,
        (F::Iq3S, 2..=8) => B::Iq3SSkinnyR8,
        (F::Iq3S, 9..=319) => B::Iq3SMatmulM64,
        (F::Iq3S, _) => B::Iq3STiledF16,
        (F::Q2_0, 1) => B::Q2_0GemvR1,
        (F::Q2_0, 2..=4) => B::Q2_0GemvR4,
        (F::Q2_0, 5..=8) => B::Q2_0SkinnyR8,
        (F::Q2_0, 9..=319) => B::Q2_0MatmulM64,
        (F::Q2_0, _) => B::Q2_0TiledF16,
    }
}

fn expected_tensor_backend(format: GgmlWeightFormat, rows: usize) -> GgmlLinearBackend {
    use GgmlLinearBackend as B;
    use GgmlTensorTileM as T;
    use GgmlWeightFormat as F;
    match (format, T::for_rows(rows)) {
        (F::Q8_0, T::M16) => B::Q8_0TensorM16,
        (F::Q8_0, T::M32) => B::Q8_0TensorM32,
        (F::Q8_0, T::M64) => B::Q8_0TensorM64,
        (F::Q5K, T::M16) => B::Q5KTensorM16,
        (F::Q5K, T::M32) => B::Q5KTensorM32,
        (F::Q5K, T::M64) => B::Q5KTensorM64,
        (F::Q6K, T::M16) => B::Q6KTensorM16,
        (F::Q6K, T::M32) => B::Q6KTensorM32,
        (F::Q6K, T::M64) => B::Q6KTensorM64,
        (F::Q4K, T::M16) => B::Q4KTensorM16,
        (F::Q4K, T::M32) => B::Q4KTensorM32,
        (F::Q4K, T::M64) => B::Q4KTensorM64,
        (F::Iq4Xs, T::M16) => B::Iq4XsTensorM16,
        (F::Iq4Xs, T::M32) => B::Iq4XsTensorM32,
        (F::Iq4Xs, T::M64) => B::Iq4XsTensorM64,
        (F::Iq4Nl, T::M16) => B::Iq4NlTensorM16,
        (F::Iq4Nl, T::M32) => B::Iq4NlTensorM32,
        (F::Iq4Nl, T::M64) => B::Iq4NlTensorM64,
        (F::Iq3S, T::M16) => B::Iq3STensorM16,
        (F::Iq3S, T::M32) => B::Iq3STensorM32,
        (F::Iq3S, T::M64) => B::Iq3STensorM64,
        (F::Q2_0, T::M16) => B::Q2_0TensorM16,
        (F::Q2_0, T::M32) => B::Q2_0TensorM32,
        (F::Q2_0, T::M64) => B::Q2_0TensorM64,
    }
}

fn build_x_f32(rows: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(rows * k);
    for _ in 0..(rows * k) {
        let v = ((rng.next_u32() % 201) as i32 - 100) as f32 * 0.0125;
        out.push(v);
    }
    out
}

fn buffer_from_f32_slice(dev: &Device, values: &[f32]) -> metal::nn::Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    dev.buffer_from_bytes(&bytes).unwrap()
}

fn open_ggml_device() -> Device {
    let mut kernels =
        required_ggml_linear_kernels(&GgmlWeightFormat::ALL, HardwareTier::BaselineMma);
    for k in required_ggml_embed_kernels(&GgmlWeightFormat::ALL) {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    for &k in GGML_DEQUANT_KERNELS
        .iter()
        .chain(GGML_LINEAR_KERNELS.iter())
    {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    Device::open(&kernels).expect("GGML Metal device opens cleanly")
}

fn assert_close_f32(label: &str, r: usize, c: usize, actual: f64, expected: f64, l2_norm: f64) {
    let tol = TOLERANCE_F32_ABS + TOLERANCE_F32_REL * expected.abs() + 2.0e-5 * l2_norm;
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label} FP32 mismatch at ({r}, {c}): got={actual}, ref={expected}, diff={}, tol={tol}",
        (actual - expected).abs()
    );
}

fn assert_close_dot(
    label: &str,
    r: usize,
    c: usize,
    actual: f64,
    x_row: &[f32],
    w_row: &[f64],
    f16_path: bool,
) {
    let mut ref_f64 = 0.0f64;
    let mut ref_f16_ops = 0.0f64;
    let mut l2_sq = 0.0f64;
    for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
        let xf = xv as f64;
        let term = xf * wv;
        ref_f64 += term;
        l2_sq += term * term;
        if f16_path {
            let xh = f16_bits_to_f32(f32_to_f16_bits(xv)) as f64;
            let wh = f16_bits_to_f32(f32_to_f16_bits(wv as f32)) as f64;
            ref_f16_ops += xh * wh;
        }
    }
    let l2_norm = l2_sq.sqrt();
    if !f16_path {
        assert_close_f32(label, r, c, actual, ref_f64, l2_norm);
        return;
    }
    let tol_ops =
        TOLERANCE_F16_OPS_ABS + TOLERANCE_F16_OPS_REL * ref_f16_ops.abs() + 1.0e-4 * l2_norm;
    assert!(
        actual.is_finite() && (actual - ref_f16_ops).abs() <= tol_ops,
        "{label} FP16-ops mismatch at ({r}, {c}): got={actual}, ref_f16_ops={ref_f16_ops}, diff={}, tol={tol_ops}",
        (actual - ref_f16_ops).abs()
    );
    let tol_f64 = TOLERANCE_F16_VS_F64_ABS
        + TOLERANCE_F16_VS_F64_L2 * l2_norm
        + TOLERANCE_F16_VS_F64_REL * ref_f64.abs();
    assert!(
        (actual - ref_f64).abs() <= tol_f64,
        "{label} FP64 envelope mismatch at ({r}, {c}): got={actual}, ref_f64={ref_f64}, diff={}, tol={tol_f64}",
        (actual - ref_f64).abs()
    );
}

fn sample_indices(len: usize, extra: &[usize]) -> Vec<usize> {
    if len <= 48 {
        return (0..len).collect();
    }
    let mut idx = vec![
        0,
        1,
        2,
        7,
        8,
        15,
        16,
        31,
        32,
        62,
        63,
        64,
        65,
        len - 2,
        len - 1,
    ];
    idx.extend_from_slice(extra);
    let step = (len / 16).max(1);
    let mut p = 0;
    while p < len {
        idx.push(p);
        p += step;
    }
    idx.retain(|&i| i < len);
    idx.sort_unstable();
    idx.dedup();
    idx
}

#[test]
fn golden_llama_cpp_fd36a77cf_dequant_and_gpu_parity_all_six_new_formats() {
    let dev = open_ggml_device();

    let fixtures: &[(GgmlWeightFormat, &[u8], &[u32])] = &[
        (
            GgmlWeightFormat::Q6K,
            &GOLDEN_Q6_K_BYTES,
            &GOLDEN_Q6_K_F32_BITS,
        ),
        (
            GgmlWeightFormat::Q4K,
            &GOLDEN_Q4_K_BYTES,
            &GOLDEN_Q4_K_F32_BITS,
        ),
        (
            GgmlWeightFormat::Iq4Xs,
            &GOLDEN_IQ4_XS_BYTES,
            &GOLDEN_IQ4_XS_F32_BITS,
        ),
        (
            GgmlWeightFormat::Iq4Nl,
            &GOLDEN_IQ4_NL_BYTES,
            &GOLDEN_IQ4_NL_F32_BITS,
        ),
        (
            GgmlWeightFormat::Iq3S,
            &GOLDEN_IQ3_S_BYTES,
            &GOLDEN_IQ3_S_F32_BITS,
        ),
        (
            GgmlWeightFormat::Q2_0,
            &GOLDEN_Q2_0_BYTES,
            &GOLDEN_Q2_0_F32_BITS,
        ),
    ];

    for &(format, golden_bytes, golden_bits) in fixtures {
        let k = golden_bits.len();
        assert_eq!(
            golden_bytes.len(),
            format.row_bytes(k).unwrap(),
            "golden byte length mismatch for {format:?}"
        );

        // 1. CPU FP64 reference matches `llama.cpp` `fd36a77cf` exact FP32 output.
        let cpu_f64 = dequant_row_f64(format, golden_bytes, 0, 0, k);
        for (i, &bits) in golden_bits.iter().enumerate() {
            let llama_f32 = f32::from_bits(bits);
            let diff = (cpu_f64[i] - llama_f32 as f64).abs();
            assert!(
                diff <= 1.0e-6 + 1.0e-6 * (llama_f32 as f64).abs(),
                "CPU ref vs llama.cpp mismatch for {format:?} elem {i}: cpu={}, llama={llama_f32}, diff={diff}",
                cpu_f64[i]
            );
        }

        // 2. GPU embed_gather_f32 on raw golden bytes (at % 4 == 2 offset = 66) matches
        //    `llama.cpp` `fd36a77cf` FP32 output element-by-element.
        let byte_offset = 66usize;
        let mut padded_w = vec![0xA5u8; byte_offset];
        for _ in 0..64 {
            padded_w.extend_from_slice(golden_bytes);
        }
        let w_buf = dev.buffer_from_bytes(&padded_w).unwrap();
        let tok_ids: [u32; 2] = [0, 37];
        let tok_bytes: Vec<u8> = tok_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tok_buf = dev.buffer_from_bytes(&tok_bytes).unwrap();
        let emb_out = dev.buffer(2 * k * size_of::<f32>()).unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_embed_gather(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &tok_buf,
            &emb_out,
            2,
            k,
            64,
        )
        .unwrap();
        enc.finish().unwrap();

        let gpu_emb = emb_out.read_f32().unwrap();
        for (row_idx, &tok) in tok_ids.iter().enumerate() {
            for (i, &bits) in golden_bits.iter().enumerate() {
                let llama_f32 = f32::from_bits(bits);
                let got = gpu_emb[row_idx * k + i];
                let diff = (got - llama_f32).abs();
                assert!(
                    got.is_finite() && diff <= 2.0e-6 + 2.0e-6 * llama_f32.abs(),
                    "GPU embed_gather vs llama.cpp mismatch for {format:?} tok={tok} elem={i}: got={got}, llama={llama_f32}, diff={diff}"
                );
            }
        }

        // 3. GPU dequant_f16_tiled panel on raw golden bytes matches f16(llama.cpp).
        let out_tiled = dev.buffer(64 * k * size_of::<u16>()).unwrap();
        let enc = dev.encode().unwrap();
        encode_ggml_dequant_f16_panel(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            64,
            k,
            0,
            &out_tiled,
        )
        .unwrap();
        enc.finish().unwrap();
        let tiled_bytes = out_tiled.read_bytes();
        for c in [0usize, 1, 31, 63] {
            for (i, &bits) in golden_bits.iter().enumerate() {
                let elem_idx = i * GGML_TILE_COLS + c;
                let h_got =
                    u16::from_le_bytes([tiled_bytes[elem_idx * 2], tiled_bytes[elem_idx * 2 + 1]]);
                let got_f64 = f16_bits_to_f32(h_got) as f64;
                let expected_f16 = f16_bits_to_f32(f32_to_f16_bits(f32::from_bits(bits))) as f64;
                assert!(
                    (got_f64 - expected_f16).abs() <= 1.0e-3 + 1.0e-3 * expected_f16.abs(),
                    "GPU dequant_f16_tiled vs llama.cpp mismatch for {format:?} c={c} elem={i}: got={got_f64}, ref={expected_f16}"
                );
            }
        }

        // 4. GPU linear (_r1, _r4, _r8, _m64, and Apple10 _tensor_m16) dot products
        //    against golden `llama.cpp` rows match exact dot(x, golden_f32).
        let golden_f64: Vec<f64> = golden_bits
            .iter()
            .map(|&b| f32::from_bits(b) as f64)
            .collect();
        for &m in &[1usize, 3, 8, 16] {
            let x_f32 = build_x_f32(m, k, 0xCAFE_0000 + m as u64);
            let x_buf = buffer_from_f32_slice(&dev, &x_f32);
            let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
            let out_buf = dev.buffer(m * 64 * size_of::<f32>()).unwrap();
            let shape = GgmlLinearShape::new(format, m, 64, k).unwrap();

            let enc = dev.encode().unwrap();
            encode_ggml_linear(
                &enc,
                shape,
                &x_buf,
                GgmlWeight::new(format, &w_buf, byte_offset as u64),
                &out_buf,
                GgmlLinearScratch {
                    x_half: Some(&x_half),
                    w_tiled: None,
                },
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            for r in 0..m {
                for c in [0usize, 1, 31, 63] {
                    assert_close_dot(
                        &format!("golden linear {format:?} M={m}"),
                        r,
                        c,
                        got[r * 64 + c] as f64,
                        &x_f32[r * k..(r + 1) * k],
                        &golden_f64,
                        m >= 5 || (m >= 2 && format.block_elems() == 256),
                    );
                }
            }
        }
    }
}

#[test]
fn supports_f16_matmul_mma_tiled_is_decoupled_from_apple8_wide_gemm() {
    let dev = open_ggml_device();
    assert!(
        dev.supports_f16_matmul_mma_tiled(),
        "f16_matmul_mma_tiled must be available cross-family on Apple Silicon"
    );
    let enc = dev.encode().unwrap();
    assert!(enc.supports_f16_matmul_mma_tiled());
    if dev.routing().architecture() == Some(metal::identity::GpuFamily::Apple10) {
        assert!(
            !dev.supports_wide_gemm(),
            "supports_wide_gemm must remain false on Apple10"
        );
    }
    enc.finish().unwrap();
}

#[test]
fn ggml_all_pso_occupancy_and_static_sram_bounds() {
    let dev = open_ggml_device();
    let enc = dev.encode().unwrap();
    assert_eq!(
        dev.supports_ggml_linear_tensor(),
        enc.supports_ggml_linear_tensor(),
        "Device and Encoder supports_ggml_linear_tensor must match symmetrically"
    );
    enc.finish().unwrap();

    // 1. Universal Metal 3.1 kernels (`nn_ggml_dequant.metal` & `nn_ggml_linear.metal`):
    //    - `maxTotalThreadsPerThreadgroup >= 256` (including spill-checking `Q2_0` & `IQ4_NL` `_r4`)
    //    - `static_threadgroup_memory_length <= 9,728 B` (3 TGs/core on Apple8 32 KiB)
    for &kernel in GGML_DEQUANT_KERNELS
        .iter()
        .chain(GGML_LINEAR_KERNELS.iter())
    {
        let max_tg = dev
            .max_threads_per_threadgroup(kernel)
            .unwrap_or_else(|| panic!("Metal 3.1 PSO {kernel} missing"));
        let sram = dev
            .kernel_static_threadgroup_memory_length(kernel)
            .unwrap_or_else(|| panic!("Metal 3.1 static TG memory {kernel} missing"));
        println!("[metal3] {kernel}: max_threads_per_threadgroup={max_tg}, static_tg_mem={sram} B");
        assert!(
            max_tg >= 256,
            "{kernel} occupancy regression: maxTotalThreadsPerThreadgroup={max_tg} < 256"
        );
        assert!(
            sram <= 9_728,
            "{kernel} TG SRAM regression: static_threadgroup_memory_length={sram} > 9728"
        );
    }

    // 1b. Strict `<= 9,472 B` static TG SRAM bound across all 5 coalesced `BM=8, BN=8, BK=256`
    //     `skinny_r8` kernels and all 6 fused `gate_up_swiglu_*_skinny_r8` kernels, plus
    //     exact `64 B` / `8,512 B` static TG SRAM on the 2 mixed sb256 kernels and
    //     `>= 256` occupancy across all 15 `GGML_GATE_UP_SWIGLU_KERNELS`.
    assert_eq!(GGML_GATE_UP_SWIGLU_KERNELS.len(), 15);
    for kernel in [
        GGML_Q5_K_F16_SKINNY_R8_KERNEL,
        GGML_Q6_K_F16_SKINNY_R8_KERNEL,
        GGML_Q4_K_F16_SKINNY_R8_KERNEL,
        GGML_IQ4_XS_F16_SKINNY_R8_KERNEL,
        GGML_IQ3_S_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL,
    ] {
        let max_tg = dev
            .max_threads_per_threadgroup(kernel)
            .unwrap_or_else(|| panic!("coalesced skinny_r8 PSO {kernel} missing"));
        let sram = dev
            .kernel_static_threadgroup_memory_length(kernel)
            .unwrap_or_else(|| panic!("coalesced skinny_r8 SRAM {kernel} missing"));
        assert!(
            max_tg >= 256,
            "{kernel} occupancy regression: maxTotalThreadsPerThreadgroup={max_tg} < 256"
        );
        assert!(
            sram <= 9_472,
            "{kernel} TG SRAM regression: static_threadgroup_memory_length={sram} > 9472"
        );
    }
    assert_eq!(
        dev.kernel_static_threadgroup_memory_length(
            GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL
        ),
        Some(64),
        "mixed sb256 _r1 expected exact 64 B TG SRAM (lut[16])"
    );
    assert_eq!(
        dev.kernel_static_threadgroup_memory_length(
            GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL
        ),
        Some(8_512),
        "mixed sb256 skinny_r8 expected exact 8,512 B TG SRAM (x_storage + w_storage + s_lut16)"
    );

    // 2. Apple10+ Metal 4 kernels (`nn_ggml_linear_tensor.metal`, all 24 PSOs):
    //    - `maxTotalThreadsPerThreadgroup >= 256`
    //    - exact `4,096 B` (`4 KiB`) `w_tile` static TG SRAM
    if dev.supports_ggml_linear_tensor() {
        assert_eq!(GGML_LINEAR_TENSOR_KERNELS.len(), 24);
        for &kernel in GGML_LINEAR_TENSOR_KERNELS {
            let max_tg = dev
                .max_threads_per_threadgroup(kernel)
                .unwrap_or_else(|| panic!("Apple10 Metal 4 PSO {kernel} missing"));
            let sram = dev
                .kernel_static_threadgroup_memory_length(kernel)
                .unwrap_or_else(|| panic!("Apple10 Metal 4 static TG memory {kernel} missing"));
            println!(
                "[metal4] {kernel}: max_threads_per_threadgroup={max_tg}, static_tg_mem={sram} B"
            );
            assert!(
                max_tg >= 256,
                "{kernel} occupancy regression: maxTotalThreadsPerThreadgroup={max_tg} < 256"
            );
            assert_eq!(
                sram, 4_096,
                "{kernel} TG SRAM regression: expected exact 4096 B w_tile, got {sram} B"
            );
        }
    }
}

#[test]
fn ggml_dequant_f16_tiled_panel_parity_all_eight_formats() {
    let dev = open_ggml_device();

    // Includes `% 4 == 2` row strides (`Q8_0` K=288 -> 306 B, `Q6_K` K=256 -> 210 B,
    // `IQ4_NL` K=160 -> 90 B, `IQ3_S` K=256 -> 110 B, `Q2_0` K=192 -> 54 B) and
    // `% 4 == 2` base offsets.
    let cases: &[(GgmlWeightFormat, usize, usize, usize, usize, usize)] = &[
        (GgmlWeightFormat::Q8_0, 256, 288, 1026, 64, 128),
        (GgmlWeightFormat::Q5K, 256, 512, 514, 128, 128),
        (GgmlWeightFormat::Q6K, 192, 256, 514, 64, 128),
        (GgmlWeightFormat::Q4K, 192, 512, 258, 64, 128),
        (GgmlWeightFormat::Iq4Xs, 192, 256, 130, 64, 128),
        (GgmlWeightFormat::Iq4Nl, 192, 160, 1026, 64, 128),
        (GgmlWeightFormat::Iq3S, 192, 256, 770, 64, 128),
        (GgmlWeightFormat::Q2_0, 192, 192, 514, 64, 128),
    ];

    for (idx, &(format, total_n, k, byte_offset, start_row, n_panel)) in cases.iter().enumerate() {
        let raw = build_format_bytes(format, total_n, k, byte_offset, 0xA100 + idx as u64);
        let w_buf = dev.buffer_from_bytes(&raw).unwrap();
        let out_tiled = dev.buffer(n_panel * k * size_of::<u16>()).unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_dequant_f16_panel(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            n_panel,
            k,
            start_row,
            &out_tiled,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_bytes = out_tiled.read_bytes();
        for local_c in [0usize, 1, 31, 63, 64, 95, n_panel - 1] {
            let ref_row = dequant_row_f64(format, &raw, byte_offset, start_row + local_c, k);
            let col_tile = local_c / GGML_TILE_COLS;
            let c_in_tile = local_c % GGML_TILE_COLS;
            for (kk, &ref_val) in ref_row.iter().enumerate().take(k) {
                let elem_idx = (col_tile * k + kk) * GGML_TILE_COLS + c_in_tile;
                let h_got =
                    u16::from_le_bytes([got_bytes[elem_idx * 2], got_bytes[elem_idx * 2 + 1]]);
                let got_f64 = f16_bits_to_f32(h_got) as f64;
                let expected_f16 = f16_bits_to_f32(f32_to_f16_bits(ref_val as f32)) as f64;
                assert!(
                    (got_f64 - expected_f16).abs() <= 1.0e-3 + 1.0e-3 * expected_f16.abs(),
                    "dequant {format:?} mismatch at local_c={local_c}, k={kk}: got={got_f64}, ref={expected_f16}"
                );
            }
        }
    }
}

#[test]
fn ggml_all_eight_formats_metal3_and_auto_regimes_unaligned_and_mod4_eq_2_parity() {
    let dev = open_ggml_device();
    let w_tiled_scratch = dev.buffer(8 * 1024 * 1024).unwrap();

    // Format-specific K values exercising `% 4 == 2` row strides (`K in {96, 160, 192, 256, 640, 768}`)
    // plus unaligned `N = 324` (`5 * 64 + 4`) and small unaligned `N = 24, 130`.
    let format_configs: &[(GgmlWeightFormat, &[usize], usize)] = &[
        (GgmlWeightFormat::Q8_0, &[96, 160, 288], 1026),
        (GgmlWeightFormat::Q5K, &[256, 768], 514),
        (GgmlWeightFormat::Q6K, &[256, 768], 514),
        (GgmlWeightFormat::Q4K, &[256, 768], 258),
        (GgmlWeightFormat::Iq4Xs, &[256, 768], 130),
        (GgmlWeightFormat::Iq4Nl, &[96, 160, 640], 1026),
        (GgmlWeightFormat::Iq3S, &[256, 768], 770),
        (GgmlWeightFormat::Q2_0, &[192, 640, 768], 514),
    ];

    for (fmt_idx, &(format, ks, byte_offset)) in format_configs.iter().enumerate() {
        for (k_idx, &k) in ks.iter().enumerate() {
            // Test all row regimes on the primary K (index 0) and `% 4 == 2` / `K=640` / `K=768`
            // on decode (`M=1`), small-batch (`M=3`), skinny (`M=8`), block (`M=16`), and wide (`M=320`).
            let regime_shapes: &[(usize, usize)] = if k_idx == 0 {
                &[
                    (1, 130),
                    (2, 130),
                    (4, 24),
                    (8, 130),
                    (16, 130),
                    (64, 324),
                    (320, 324),
                ]
            } else {
                &[(1, 324), (3, 73), (8, 324), (16, 324), (320, 324)]
            };

            for (s_idx, &(m, n)) in regime_shapes.iter().enumerate() {
                let seed =
                    0x10_0000 + (fmt_idx as u64) * 1000 + (k_idx as u64) * 100 + s_idx as u64;
                let raw_w = build_format_bytes(format, n, k, byte_offset, seed);
                let x_f32 = build_x_f32(m, k, seed ^ 0x5555_5555);

                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let needs_x_half = m >= 5 || (m >= 2 && format.block_elems() == 256);
                let x_half_buf = if needs_x_half {
                    Some(dev.buffer(m * k * size_of::<u16>()).unwrap())
                } else {
                    None
                };
                let shape = GgmlLinearShape::new(format, m, n, k).unwrap();

                // 1. Default auto-routed `encode_ggml_linear` (uses Metal 4 on Apple10 at M >= 9).
                let enc = dev.encode().unwrap();
                let backend = encode_ggml_linear(
                    &enc,
                    shape,
                    &x_buf,
                    GgmlWeight::new(format, &w_buf, byte_offset as u64),
                    &out_buf,
                    GgmlLinearScratch {
                        x_half: x_half_buf.as_ref(),
                        w_tiled: Some(&w_tiled_scratch),
                    },
                )
                .unwrap();
                enc.finish().unwrap();

                let expected = if dev.supports_ggml_linear_tensor() && m >= 9 {
                    expected_tensor_backend(format, m)
                } else {
                    expected_metal3_backend(format, m)
                };
                assert_eq!(
                    backend, expected,
                    "unexpected backend for {format:?} M={m} N={n} K={k}"
                );

                let got = out_buf.read_f32().unwrap();
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "non-finite output for {format:?} M={m} N={n} K={k}"
                );

                // 2. On Apple10, ALSO explicitly exercise the Metal 3.1 path (`_m64` and
                //    `N`-paneled tiled + tail) for `M >= 9` so Metal 3.1 coverage never goes dark.
                let got_m3 = if dev.supports_ggml_linear_tensor() && m >= 9 {
                    let out_m3 = dev.buffer(m * n * size_of::<f32>()).unwrap();
                    let enc_m3 = dev.encode().unwrap();
                    let m3_backend = encode_ggml_linear_f16_metal3(
                        &enc_m3,
                        shape,
                        x_half_buf.as_ref().unwrap(),
                        GgmlWeight::new(format, &w_buf, byte_offset as u64),
                        &out_m3,
                        Some(&w_tiled_scratch),
                    )
                    .unwrap();
                    enc_m3.finish().unwrap();
                    assert_eq!(
                        m3_backend,
                        expected_metal3_backend(format, m),
                        "unexpected Metal 3.1 backend for {format:?} M={m} N={n} K={k}"
                    );
                    let vals = out_m3.read_f32().unwrap();
                    assert!(
                        vals.iter().all(|v| v.is_finite()),
                        "non-finite Metal 3.1 output for {format:?} M={m} N={n} K={k}"
                    );
                    Some(vals)
                } else {
                    None
                };

                let check_rows = sample_indices(m, &[0, 1, 7, 8, 63, 64, 319]);
                let check_cols = sample_indices(n, &[0, 1, 15, 16, 63, 64, 319, 320, 323]);
                let f16_path = needs_x_half;

                for &c in &check_cols {
                    let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k);
                    for &r in &check_rows {
                        assert_close_dot(
                            &format!("{format:?} M={m} N={n} K={k}"),
                            r,
                            c,
                            got[r * n + c] as f64,
                            &x_f32[r * k..(r + 1) * k],
                            &w_row,
                            f16_path,
                        );
                        if let Some(ref m3) = got_m3 {
                            assert_close_dot(
                                &format!("metal3 {format:?} M={m} N={n} K={k}"),
                                r,
                                c,
                                m3[r * n + c] as f64,
                                &x_f32[r * k..(r + 1) * k],
                                &w_row,
                                true,
                            );
                        }
                    }
                }
            }
        }
    }

    // Explicit `x_half: None` fallback check for 256-elem super-blocks at `2 <= M <= 4`
    // (`M = 3`), also exercising multi-row (`grid.y = 3`) execution across the
    // TG-SRAM LUT kernels (`IQ4_XS` and `IQ3_S`).
    for (format, expected_backend) in [
        (GgmlWeightFormat::Q6K, GgmlLinearBackend::Q6KGemvR4),
        (GgmlWeightFormat::Q4K, GgmlLinearBackend::Q4KGemvR4),
        (GgmlWeightFormat::Iq4Xs, GgmlLinearBackend::Iq4XsGemvR4),
        (GgmlWeightFormat::Iq3S, GgmlLinearBackend::Iq3SGemvR4),
    ] {
        let (m, n, k, byte_offset) = (3usize, 73usize, 512usize, 514usize);
        let raw_w = build_format_bytes(format, n, k, byte_offset, 0x6F11_BAD5);
        let x_f32 = build_x_f32(m, k, 0x6F11_CAFE);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
        let shape = GgmlLinearShape::new(format, m, n, k).unwrap();

        let enc = dev.encode().unwrap();
        let backend = encode_ggml_linear(
            &enc,
            shape,
            &x_buf,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &out_buf,
            GgmlLinearScratch::default(),
        )
        .unwrap();
        enc.finish().unwrap();

        assert_eq!(
            backend, expected_backend,
            "{format:?} with x_half: None at M=3 must gracefully fall back to {expected_backend:?}"
        );
        let got = out_buf.read_f32().unwrap();
        for c in [0usize, 1, 7, 8, 15, 72] {
            let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k);
            for r in 0..m {
                assert_close_dot(
                    &format!("{format:?} x_half=None fallback M=3"),
                    r,
                    c,
                    got[r * n + c] as f64,
                    &x_f32[r * k..(r + 1) * k],
                    &w_row,
                    false,
                );
            }
        }
    }
}

#[test]
fn ggml_canonical_shapes_and_multipanel_lm_head_parity() {
    let dev = open_ggml_device();

    // Canonical dense shapes across Q8_0 and Q5_K at decode (M=1) and block (M=16):
    let canonical_shapes: &[(usize, usize)] = &[
        (5120, 1280),
        (1280, 32768),
        (5120, 512),
        (8192, 5120),
        (6144, 25600),
    ];

    for &format in &[GgmlWeightFormat::Q8_0, GgmlWeightFormat::Q5K] {
        for &(k, n) in canonical_shapes {
            let byte_offset = 64usize;
            let raw_w = build_format_bytes(format, n, k, byte_offset, (k ^ n) as u64);
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();

            for &m in &[1usize, 16usize] {
                let x_f32 = build_x_f32(m, k, (m * 997 + k) as u64);
                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let needs_x_half = m >= 5 || (m >= 2 && format.block_elems() == 256);
                let x_half = if needs_x_half {
                    Some(dev.buffer(m * k * size_of::<u16>()).unwrap())
                } else {
                    None
                };

                let enc = dev.encode().unwrap();
                encode_ggml_linear(
                    &enc,
                    GgmlLinearShape::new(format, m, n, k).unwrap(),
                    &x_buf,
                    GgmlWeight::new(format, &w_buf, byte_offset as u64),
                    &out_buf,
                    GgmlLinearScratch {
                        x_half: x_half.as_ref(),
                        w_tiled: None,
                    },
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                assert!(got.iter().all(|v| v.is_finite()));
                let check_rows = sample_indices(m, &[0, 1, 7, 15]);
                let check_cols = sample_indices(n, &[0, 63, 64, 511, 1279, 16383, 16384, n - 1]);
                for &c in &check_cols {
                    let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k);
                    for &r in &check_rows {
                        assert_close_dot(
                            &format!("canonical {format:?} ({k}->{n}) M={m}"),
                            r,
                            c,
                            got[r * n + c] as f64,
                            &x_f32[r * k..(r + 1) * k],
                            &w_row,
                            needs_x_half,
                        );
                    }
                }
            }
        }
    }

    // Multi-panel lm_head simulation (`N > 16,384`):
    // - N = 20,000, K = 512 (panel 0: 0..16384, panel 1: 16384..19968, direct _m64 tail: 19968..20000)
    // - N = 20,032, K = 512 (panel 0: 0..16384, panel 1: 16384..20032, exact 64-col multiple)
    let m_wide = 320usize;
    let k_lm = 512usize;
    let w_tiled_scratch = dev
        .buffer(GGML_MAX_PANEL_COLS * k_lm * size_of::<u16>())
        .unwrap();
    assert_eq!(
        ggml_panel_cols(20_000, k_lm, w_tiled_scratch.len()),
        GGML_MAX_PANEL_COLS
    );

    for &format in &[
        GgmlWeightFormat::Q8_0,
        GgmlWeightFormat::Q5K,
        GgmlWeightFormat::Q6K,
        GgmlWeightFormat::Iq4Xs,
    ] {
        for &n_lm in &[20_000usize, 20_032usize] {
            let byte_offset = 128usize;
            let raw_w = build_format_bytes(format, n_lm, k_lm, byte_offset, 0xFACE + n_lm as u64);
            let x_f32 = build_x_f32(m_wide, k_lm, 0xCAFE);
            let x_buf = buffer_from_f32_slice(&dev, &x_f32);
            let x_half = dev.buffer(m_wide * k_lm * size_of::<u16>()).unwrap();
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
            let out_buf = dev.buffer(m_wide * n_lm * size_of::<f32>()).unwrap();

            let enc = dev.encode().unwrap();
            let backend = encode_ggml_linear(
                &enc,
                GgmlLinearShape::new(format, m_wide, n_lm, k_lm).unwrap(),
                &x_buf,
                GgmlWeight::new(format, &w_buf, byte_offset as u64),
                &out_buf,
                GgmlLinearScratch {
                    x_half: Some(&x_half),
                    w_tiled: Some(&w_tiled_scratch),
                },
            )
            .unwrap();
            enc.finish().unwrap();

            let expected = if dev.supports_ggml_linear_tensor() {
                expected_tensor_backend(format, m_wide)
            } else {
                expected_metal3_backend(format, m_wide)
            };
            assert_eq!(backend, expected);

            let got_m3 = if dev.supports_ggml_linear_tensor() {
                let out_m3 = dev.buffer(m_wide * n_lm * size_of::<f32>()).unwrap();
                let enc_m3 = dev.encode().unwrap();
                let m3_backend = encode_ggml_linear_f16_metal3(
                    &enc_m3,
                    GgmlLinearShape::new(format, m_wide, n_lm, k_lm).unwrap(),
                    &x_half,
                    GgmlWeight::new(format, &w_buf, byte_offset as u64),
                    &out_m3,
                    Some(&w_tiled_scratch),
                )
                .unwrap();
                enc_m3.finish().unwrap();
                assert_eq!(m3_backend, expected_metal3_backend(format, m_wide));
                let vals = out_m3.read_f32().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()));
                Some(vals)
            } else {
                None
            };

            let got = out_buf.read_f32().unwrap();
            assert!(got.iter().all(|v| v.is_finite()));

            let boundary_cols = [
                0,
                1,
                63,
                64,
                16_382,
                16_383,
                16_384,
                16_385,
                19_967,
                19_968,
                19_969,
                n_lm - 2,
                n_lm - 1,
            ];
            let check_rows = [0, 1, 63, 64, 191, 255, 256, 318, 319];
            for &c in &boundary_cols {
                let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k_lm);
                for &r in &check_rows {
                    assert_close_dot(
                        &format!("lm_head {format:?} N={n_lm} K={k_lm}"),
                        r,
                        c,
                        got[r * n_lm + c] as f64,
                        &x_f32[r * k_lm..(r + 1) * k_lm],
                        &w_row,
                        true,
                    );
                    if let Some(ref m3) = got_m3 {
                        assert_close_dot(
                            &format!("lm_head_m3 {format:?} N={n_lm} K={k_lm}"),
                            r,
                            c,
                            m3[r * n_lm + c] as f64,
                            &x_f32[r * k_lm..(r + 1) * k_lm],
                            &w_row,
                            true,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ggml_embed_gather_all_eight_formats_parity_and_oob_safety() {
    let dev = open_ggml_device();

    let cases: &[(GgmlWeightFormat, usize, usize, usize)] = &[
        (GgmlWeightFormat::Q8_0, 64, 288, 1026),
        (GgmlWeightFormat::Q5K, 64, 512, 514),
        (GgmlWeightFormat::Q6K, 64, 256, 514),
        (GgmlWeightFormat::Q4K, 64, 512, 258),
        (GgmlWeightFormat::Iq4Xs, 64, 256, 130),
        (GgmlWeightFormat::Iq4Nl, 64, 160, 1026),
        (GgmlWeightFormat::Iq3S, 64, 256, 770),
        (GgmlWeightFormat::Q2_0, 64, 192, 514),
    ];

    for (idx, &(format, vocab_size, hidden_size, byte_offset)) in cases.iter().enumerate() {
        let raw_w = build_format_bytes(
            format,
            vocab_size,
            hidden_size,
            byte_offset,
            0xE100 + idx as u64,
        );
        let token_ids: Vec<u32> = vec![0, 17, 63, 17, 99, 5];
        let token_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();

        let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
        let tok_buf = dev.buffer_from_bytes(&token_bytes).unwrap();
        let out_buf = dev
            .buffer(token_ids.len() * hidden_size * size_of::<f32>())
            .unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_embed_gather(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &tok_buf,
            &out_buf,
            token_ids.len(),
            hidden_size,
            vocab_size,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        for (t, &tok) in token_ids.iter().enumerate() {
            if (tok as usize) >= vocab_size {
                for h in 0..hidden_size {
                    assert_eq!(
                        got[t * hidden_size + h],
                        0.0,
                        "OOB token {tok} must produce 0.0 at h={h} for {format:?}"
                    );
                }
            } else {
                let ref_row =
                    dequant_row_f64(format, &raw_w, byte_offset, tok as usize, hidden_size);
                for h in 0..hidden_size {
                    assert_close_f32(
                        &format!("embed {format:?} tok={tok}"),
                        t,
                        h,
                        got[t * hidden_size + h] as f64,
                        ref_row[h],
                        0.0,
                    );
                }
            }
        }
    }
}

#[test]
fn ggml_negative_control_perturbation_and_invalid_inputs_rejected() {
    let dev = open_ggml_device();

    // 1. Perturbing a single weight byte MUST break FP64 parity for all 8 formats.
    let cases: &[(GgmlWeightFormat, usize, usize)] = &[
        (GgmlWeightFormat::Q8_0, 288, 10),
        (GgmlWeightFormat::Q5K, 512, 60),
        (GgmlWeightFormat::Q6K, 256, 20),
        (GgmlWeightFormat::Q4K, 256, 30),
        (GgmlWeightFormat::Iq4Xs, 256, 20),
        (GgmlWeightFormat::Iq4Nl, 160, 6),
        (GgmlWeightFormat::Iq3S, 256, 12),
        (GgmlWeightFormat::Q2_0, 192, 6),
    ];

    for (idx, &(format, k, perturb_rel_off)) in cases.iter().enumerate() {
        let m = 16usize;
        let n = 64usize;
        let byte_offset = 66usize;
        let raw_w = build_format_bytes(format, n, k, byte_offset, 0x9000 + idx as u64);
        let mut corrupted_w = raw_w.clone();
        corrupted_w[byte_offset + perturb_rel_off] ^= 0xFF;

        let x_f32 = build_x_f32(m, k, 0x9100 + idx as u64);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let w_bad_buf = dev.buffer_from_bytes(&corrupted_w).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(format, m, n, k).unwrap(),
            &x_buf,
            GgmlWeight::new(format, &w_bad_buf, byte_offset as u64),
            &out_buf,
            GgmlLinearScratch {
                x_half: Some(&x_half),
                w_tiled: None,
            },
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        let w_ref = dequant_row_f64(format, &raw_w, byte_offset, 0, k);
        let mut max_err = 0.0f64;
        for r in 0..m {
            let mut ref_sum = 0.0f64;
            for kk in 0..k {
                ref_sum += (x_f32[r * k + kk] as f64) * w_ref[kk];
            }
            max_err = max_err.max((got[r * n] as f64 - ref_sum).abs());
        }
        assert!(
            max_err > TOLERANCE_F16_OPS_ABS * 5.0,
            "negative control failed for {format:?}: perturbed weight produced max_err={max_err}"
        );
    }

    // 2. Invalid shapes / odd byte offset / missing scratch must fail cleanly without panicking.
    for &format in &GgmlWeightFormat::ALL {
        assert!(GgmlLinearShape::new(format, 0, 64, format.block_elems()).is_err());
        assert!(GgmlLinearShape::new(format, 1, 0, format.block_elems()).is_err());
        assert!(GgmlLinearShape::new(format, 1, 64, format.block_elems() - 2).is_err());
    }

    let dummy_w = dev.buffer(4096).unwrap();
    let dummy_x = dev.buffer(1024).unwrap();
    let dummy_out = dev.buffer(1024).unwrap();
    let enc = dev.encode().unwrap();
    assert!(encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 1, 8, 32).unwrap(),
        &dummy_x,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 3),
        &dummy_out,
        GgmlLinearScratch::default(),
    )
    .is_err());
    assert!(encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 5, 8, 32).unwrap(),
        &dummy_x,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 0),
        &dummy_out,
        GgmlLinearScratch::default(),
    )
    .is_err());
    enc.finish().unwrap();
}

#[test]
fn ggml_even_out_features_rejects_4_byte_only_out_slice_and_allows_odd() {
    let dev = open_ggml_device();
    let k = 32usize;
    let rows_m64 = 64usize;
    let rows_tiled = 320usize;
    let even_n = 64usize;
    let odd_n = 65usize;

    let raw_w = build_q8_0_bytes(odd_n, k, 0, 0xD101);
    let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
    let x_f32 = build_x_f32(rows_tiled, k, 0xD102);
    let x_buf = buffer_from_f32_slice(&dev, &x_f32);
    let x_half = dev.buffer(rows_tiled * k * size_of::<u16>()).unwrap();
    let w_tiled = dev.buffer(even_n * k * size_of::<u16>()).unwrap();

    let out_backing = dev
        .buffer(rows_tiled * odd_n * size_of::<f32>() + size_of::<[f32; 2]>())
        .unwrap();
    let out_4byte_only = out_backing
        .byte_slice(size_of::<f32>(), rows_tiled * odd_n * size_of::<f32>())
        .unwrap();

    let enc = dev.encode().unwrap();

    let err_direct = encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows_m64, even_n, k).unwrap(),
        &x_buf,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &w_buf, 0),
        &out_4byte_only,
        GgmlLinearScratch {
            x_half: Some(&x_half),
            w_tiled: None,
        },
    );
    assert!(
        matches!(err_direct, Err(GpuError::Encode(_))),
        "expected Err(GpuError::Encode(_)) for even out_features with 4-byte-aligned out slice, got {err_direct:?}"
    );

    let err_tiled = encode_ggml_linear_f16(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows_tiled, even_n, k).unwrap(),
        &x_half,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &w_buf, 0),
        &out_4byte_only,
        Some(&w_tiled),
    );
    assert!(
        matches!(err_tiled, Err(GpuError::Encode(_))),
        "expected Err(GpuError::Encode(_)) for tiled even out_features with 4-byte-aligned out slice, got {err_tiled:?}"
    );

    let backend_odd = encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows_m64, odd_n, k).unwrap(),
        &x_buf,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &w_buf, 0),
        &out_4byte_only,
        GgmlLinearScratch {
            x_half: Some(&x_half),
            w_tiled: None,
        },
    )
    .expect("odd out_features must accept 4-byte-aligned out slice");
    let expected_odd = if dev.supports_ggml_linear_tensor() {
        GgmlLinearBackend::Q8_0TensorM64
    } else {
        GgmlLinearBackend::Q8_0MatmulM64
    };
    assert_eq!(backend_odd, expected_odd);

    enc.finish().unwrap();
}

#[test]
fn ggml_q5_k_grouped_gemv_r1_and_r4_parity() {
    use metal::nn::encode_ggml_q5_k_grouped_gemv;

    let dev = open_ggml_device();
    let num_groups = 8usize;
    let in_features = 512usize;
    let out_features = 130usize;
    let byte_offset = 514usize;
    let raw_w = build_q5_k_bytes(num_groups * out_features, in_features, byte_offset, 0x9911);
    let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();

    for &rows in &[1usize, 2usize, 3usize, 4usize] {
        let x_f32 = build_x_f32(rows * num_groups, in_features, 0x7700 + rows as u64);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let out_buf = dev
            .buffer(rows * num_groups * out_features * size_of::<f32>())
            .unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_q5_k_grouped_gemv(
            &enc,
            rows,
            num_groups,
            out_features,
            in_features,
            &x_buf,
            GgmlWeight::new(GgmlWeightFormat::Q5K, &w_buf, byte_offset as u64),
            &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        assert!(got.iter().all(|v| v.is_finite()));
        for g in [0usize, 3, num_groups - 1] {
            for c in [0usize, 1, 15, 16, out_features - 1] {
                let w_row = dequant_row_f64(
                    GgmlWeightFormat::Q5K,
                    &raw_w,
                    byte_offset,
                    g * out_features + c,
                    in_features,
                );
                for r in 0..rows {
                    let io_row = r * num_groups + g;
                    assert_close_dot(
                        &format!("grouped Q5K rows={rows} g={g}"),
                        r,
                        c,
                        got[io_row * out_features + c] as f64,
                        &x_f32[io_row * in_features..(io_row + 1) * in_features],
                        &w_row,
                        false,
                    );
                }
            }
        }
    }
}

#[test]
fn ggml_linear_tensor_all_eight_formats_tiles_unaligned_and_nan_tail_immunity() {
    let dev = open_ggml_device();
    if !dev.supports_ggml_linear_tensor() {
        return;
    }

    // Exercise all 8 formats across all three Metal 4 tiles (`BM in {16, 32, 64}`),
    // unaligned `N in {73, 324}`, `% 4 == 2` row strides & byte_offsets, non-zero
    // `start_row`, custom `out_stride` sentinel guard, and `0x7E00` NaN-poisoned
    // activation tail rows `M..padded_M`.
    let format_specs: &[(GgmlWeightFormat, usize, usize)] = &[
        (GgmlWeightFormat::Q8_0, 288, 1026),
        (GgmlWeightFormat::Q5K, 512, 514),
        (GgmlWeightFormat::Q6K, 256, 514),
        (GgmlWeightFormat::Q4K, 256, 258),
        (GgmlWeightFormat::Iq4Xs, 256, 130),
        (GgmlWeightFormat::Iq4Nl, 160, 1026),
        (GgmlWeightFormat::Iq3S, 256, 770),
        (GgmlWeightFormat::Q2_0, 192, 514),
    ];

    let tile_cases: &[(usize, usize, GgmlTensorTileM)] = &[
        (9, 130, GgmlTensorTileM::M16),
        (16, 73, GgmlTensorTileM::M16),
        (31, 324, GgmlTensorTileM::M32),
        (32, 192, GgmlTensorTileM::M32),
        (64, 130, GgmlTensorTileM::M64),
        (129, 324, GgmlTensorTileM::M64),
    ];

    let start_row = 37usize;
    let sentinel = -123_456.75f32;

    for (f_idx, &(format, k, byte_offset)) in format_specs.iter().enumerate() {
        for (t_idx, &(m, n, tile_m)) in tile_cases.iter().enumerate() {
            let total_w_rows = start_row + n + 11;
            let seed = 0x51_0000 + (f_idx as u64) * 100 + t_idx as u64;
            let raw_w = build_format_bytes(format, total_w_rows, k, byte_offset, seed);
            let x_f32 = build_x_f32(m, k, seed ^ 0x7100);

            let bm = tile_m.tile_rows();
            let padded_m = m.div_ceil(bm) * bm + bm;
            let mut x_half_bytes = vec![0u8; padded_m * k * size_of::<u16>()];
            for (i, &v) in x_f32.iter().enumerate() {
                let h = f32_to_f16_bits(v).to_le_bytes();
                x_half_bytes[i * 2] = h[0];
                x_half_bytes[i * 2 + 1] = h[1];
            }
            for elem in (m * k)..(padded_m * k) {
                let nan_h = 0x7E00u16.to_le_bytes();
                x_half_bytes[elem * 2] = nan_h[0];
                x_half_bytes[elem * 2 + 1] = nan_h[1];
            }

            let out_stride = n + 29;
            let out_init = vec![sentinel; m * out_stride];
            let x_half_buf = dev.buffer_from_bytes(&x_half_bytes).unwrap();
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
            let out_buf = buffer_from_f32_slice(&dev, &out_init);

            let enc = dev.encode().unwrap();
            let backend = encode_ggml_linear_tensor_f16(
                &enc,
                GgmlLinearShape::new(format, m, n, k).unwrap(),
                &x_half_buf,
                GgmlWeight::new(format, &w_buf, byte_offset as u64),
                &out_buf,
                start_row,
                out_stride,
                tile_m,
            )
            .unwrap();
            enc.finish().unwrap();

            assert_eq!(backend, expected_tensor_backend(format, m));

            let got = out_buf.read_f32().unwrap();
            for r in 0..m {
                for c in 0..n {
                    assert!(
                        got[r * out_stride + c].is_finite(),
                        "0x7E00 NaN tail leaked into ({r}, {c}) for {format:?} M={m} N={n} {tile_m:?}"
                    );
                }
                for c in n..out_stride {
                    assert_eq!(
                        got[r * out_stride + c],
                        sentinel,
                        "out_stride sentinel overwritten at ({r}, {c}) for {format:?} M={m} N={n}"
                    );
                }
            }

            let check_rows = sample_indices(m, &[0, 1, 8, 15, 16, 30, 31, 63, 64, 128, m - 1]);
            let check_cols = sample_indices(n, &[0, 1, 63, 64, 319, 320, n - 2, n - 1]);
            for &c in &check_cols {
                let w_row = dequant_row_f64(format, &raw_w, byte_offset, start_row + c, k);
                for &r in &check_rows {
                    assert_close_dot(
                        &format!("tensor {format:?} {tile_m:?} M={m} N={n} K={k}"),
                        r,
                        c,
                        got[r * out_stride + c] as f64,
                        &x_f32[r * k..(r + 1) * k],
                        &w_row,
                        true,
                    );
                }
            }
        }
    }
}

#[test]
fn ggml_linear_tensor_no_w_tiled_scratch_and_over_4gib_u64_offset_all_eight_formats() {
    let dev = open_ggml_device();

    let format_ks: &[(GgmlWeightFormat, usize)] = &[
        (GgmlWeightFormat::Q8_0, 288),
        (GgmlWeightFormat::Q5K, 512),
        (GgmlWeightFormat::Q6K, 256),
        (GgmlWeightFormat::Q4K, 256),
        (GgmlWeightFormat::Iq4Xs, 256),
        (GgmlWeightFormat::Iq4Nl, 160),
        (GgmlWeightFormat::Iq3S, 256),
        (GgmlWeightFormat::Q2_0, 192),
    ];

    // 1. M >= 320 must succeed on Apple10+ with `w_tiled: None` (zero 160 MiB scratch)
    //    across all 8 formats.
    if dev.supports_ggml_linear_tensor() {
        for (idx, &(format, k)) in format_ks.iter().enumerate() {
            let m = 320usize;
            let n = 130usize;
            let raw_w = build_format_bytes(format, n, k, 66, 0x8100 + idx as u64);
            let x_f32 = build_x_f32(m, k, 0x8200 + idx as u64);
            let x_buf = buffer_from_f32_slice(&dev, &x_f32);
            let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
            let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();

            let enc = dev.encode().unwrap();
            let backend = encode_ggml_linear(
                &enc,
                GgmlLinearShape::new(format, m, n, k).unwrap(),
                &x_buf,
                GgmlWeight::new(format, &w_buf, 66),
                &out_buf,
                GgmlLinearScratch {
                    x_half: Some(&x_half),
                    w_tiled: None,
                },
            )
            .unwrap();
            enc.finish().unwrap();

            assert_eq!(backend, expected_tensor_backend(format, m));

            let got = out_buf.read_f32().unwrap();
            for c in [0usize, 63, 64, n - 1] {
                let w_row = dequant_row_f64(format, &raw_w, 66, c, k);
                for r in [0usize, 63, 64, 319] {
                    assert_close_dot(
                        &format!("no-scratch M=320 {format:?}"),
                        r,
                        c,
                        got[r * n + c] as f64,
                        &x_f32[r * k..(r + 1) * k],
                        &w_row,
                        true,
                    );
                }
            }
        }
    }

    // 2. High-32-bit (> 4 GiB) u64 offset bounds check and live GPU execution across all 8 formats
    //    (allocating one shared > 4 GiB buffer to keep UMA footprint bounded).
    let over_4gib_off: u64 = (1u64 << 32) + 1026; // > 4 GiB and % 4 == 2
    let m = 16usize;
    let n = 70usize;
    let max_tensor_bytes = format_ks
        .iter()
        .map(|&(f, k)| f.tensor_bytes(n, k).unwrap())
        .max()
        .unwrap();
    let total_len = (over_4gib_off as usize) + max_tensor_bytes;
    let mut large_w = if dev.max_buffer_length() >= total_len {
        Some(dev.buffer(total_len).unwrap())
    } else {
        None
    };

    for (idx, &(format, k)) in format_ks.iter().enumerate() {
        let tensor_bytes = format.tensor_bytes(n, k).unwrap();
        let small_w = dev.buffer(tensor_bytes + 2048).unwrap();
        let x_f32 = build_x_f32(m, k, 0x9200 + idx as u64);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();

        // Bounds check must reject > 4 GiB offset against a small buffer (proves no u32 truncation).
        let enc = dev.encode().unwrap();
        let err = encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(format, 1, n, k).unwrap(),
            &x_buf,
            GgmlWeight::new(format, &small_w, over_4gib_off),
            &out_buf,
            GgmlLinearScratch::default(),
        );
        enc.finish().unwrap();
        assert!(
            matches!(err, Err(GpuError::Encode(_))),
            "high-32-bit >4 GiB offset must fail bounds check on small buffer for {format:?}"
        );

        if let Some(ref mut big_w) = large_w {
            let raw_w = build_format_bytes(format, n, k, 0, 0x9300 + idx as u64);
            big_w.write_range(over_4gib_off as usize, &raw_w).unwrap();

            // Live > 4 GiB Metal 3.1 decode GEMV (`_r1`)
            let out_r1 = dev.buffer(n * size_of::<f32>()).unwrap();
            let enc = dev.encode().unwrap();
            encode_ggml_linear(
                &enc,
                GgmlLinearShape::new(format, 1, n, k).unwrap(),
                &x_buf,
                GgmlWeight::new(format, big_w, over_4gib_off),
                &out_r1,
                GgmlLinearScratch::default(),
            )
            .unwrap();
            enc.finish().unwrap();
            let got_r1 = out_r1.read_f32().unwrap();
            for c in [0usize, 1, 63, 64, n - 1] {
                let w_row = dequant_row_f64(format, &raw_w, 0, c, k);
                assert_close_dot(
                    &format!(">4GiB r1 {format:?}"),
                    0,
                    c,
                    got_r1[c] as f64,
                    &x_f32[0..k],
                    &w_row,
                    false,
                );
            }

            // Live > 4 GiB embed_gather_f32
            let tok_bytes = 3u32.to_le_bytes();
            let tok_buf = dev.buffer_from_bytes(&tok_bytes).unwrap();
            let emb_out = dev.buffer(k * size_of::<f32>()).unwrap();
            let enc = dev.encode().unwrap();
            encode_ggml_embed_gather(
                &enc,
                GgmlWeight::new(format, big_w, over_4gib_off),
                &tok_buf,
                &emb_out,
                1,
                k,
                n,
            )
            .unwrap();
            enc.finish().unwrap();
            let got_emb = emb_out.read_f32().unwrap();
            let ref_emb = dequant_row_f64(format, &raw_w, 0, 3, k);
            for h in [0usize, 1, 31, 63, k - 1] {
                assert_close_f32(
                    &format!(">4GiB embed {format:?}"),
                    0,
                    h,
                    got_emb[h] as f64,
                    ref_emb[h],
                    0.0,
                );
            }

            // Live > 4 GiB Apple10 Metal 4 `matmul2d` (`M = 16`)
            if dev.supports_ggml_linear_tensor() {
                let enc = dev.encode().unwrap();
                encode_ggml_f32_to_f16(&enc, m, k, &x_buf, &x_half).unwrap();
                encode_ggml_linear_tensor_f16(
                    &enc,
                    GgmlLinearShape::new(format, m, n, k).unwrap(),
                    &x_half,
                    GgmlWeight::new(format, big_w, over_4gib_off),
                    &out_buf,
                    0,
                    n,
                    GgmlTensorTileM::M16,
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                for c in [0usize, 1, 63, 64, n - 1] {
                    let w_row = dequant_row_f64(format, &raw_w, 0, c, k);
                    for r in [0usize, 7, 15] {
                        assert_close_dot(
                            &format!(">4GiB tensor {format:?}"),
                            r,
                            c,
                            got[r * n + c] as f64,
                            &x_f32[r * k..(r + 1) * k],
                            &w_row,
                            true,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ggml_coalesced_skinny_r8_tail_shapes_mod4_eq_2_and_over_4gib_parity() {
    let dev = open_ggml_device();
    let sb_formats = [
        GgmlWeightFormat::Q5K,
        GgmlWeightFormat::Q6K,
        GgmlWeightFormat::Q4K,
        GgmlWeightFormat::Iq4Xs,
        GgmlWeightFormat::Iq3S,
    ];
    let tail_ns = [1usize, 7, 8, 9, 15, 16, 17, 324, 640];
    let rows_list = [2usize, 3, 4, 7, 8];

    // 1. Aligned + unaligned tail `N` and `rows in {2, 3, 4, 7, 8}` with `% 4 == 2` offsets and
    //    `% 4 == 2` row strides (`Q6_K` `K = 256 -> 210 B`, `IQ3_S` `K = 256 -> 110 B`).
    for (f_idx, &format) in sb_formats.iter().enumerate() {
        let k = if f_idx % 2 == 0 { 256usize } else { 512usize };
        let byte_offset = 514usize; // % 4 == 2
        for (n_idx, &n) in tail_ns.iter().enumerate() {
            let raw_w = build_format_bytes(
                format,
                n,
                k,
                byte_offset,
                0xA100 + (f_idx as u64) * 100 + n_idx as u64,
            );
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
            let weight = GgmlWeight::new(format, &w_buf, byte_offset as u64);

            for &m in &rows_list {
                // Keep total runtime brisk while hitting every (format, m, n) boundary.
                if n >= 324 && m != 4 && m != 8 {
                    continue;
                }
                let x_f32 = build_x_f32(m, k, 0xB200 + (m as u64) * 17 + n as u64);
                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let shape = GgmlLinearShape::new(format, m, n, k).unwrap();

                let enc = dev.encode().unwrap();
                let backend = encode_ggml_linear(
                    &enc,
                    shape,
                    &x_buf,
                    weight,
                    &out_buf,
                    GgmlLinearScratch {
                        x_half: Some(&x_half),
                        w_tiled: None,
                    },
                )
                .unwrap();
                enc.finish().unwrap();

                assert_eq!(
                    backend,
                    expected_metal3_backend(format, m),
                    "expected coalesced skinny_r8 backend for {format:?} M={m} N={n}"
                );
                let got = out_buf.read_f32().unwrap();
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "non-finite skinny_r8 output for {format:?} M={m} N={n} K={k}"
                );

                let check_cols = sample_indices(n, &[0, 1, 7, 8, 9, 15, 16, 323, 639]);
                for &c in &check_cols {
                    let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k);
                    for r in 0..m {
                        assert_close_dot(
                            &format!("coalesced skinny_r8 {format:?} M={m} N={n} K={k}"),
                            r,
                            c,
                            got[r * n + c] as f64,
                            &x_f32[r * k..(r + 1) * k],
                            &w_row,
                            true,
                        );
                    }
                }
            }
        }
    }

    // 2. Small-block formats (`Q8_0`, `IQ4_NL`, `Q2_0`) remain intact on non-256 `K` (`BN=16, BK=32`).
    for &(format, k) in &[
        (GgmlWeightFormat::Q8_0, 96usize),
        (GgmlWeightFormat::Iq4Nl, 160),
        (GgmlWeightFormat::Q2_0, 640),
    ] {
        let (m, n, byte_offset) = (7usize, 17usize, 514usize);
        let raw_w = build_format_bytes(format, n, k, byte_offset, 0xC300 + k as u64);
        let x_f32 = build_x_f32(m, k, 0xC400 + k as u64);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
        let shape = GgmlLinearShape::new(format, m, n, k).unwrap();

        let enc = dev.encode().unwrap();
        let backend = encode_ggml_linear(
            &enc,
            shape,
            &x_buf,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &out_buf,
            GgmlLinearScratch {
                x_half: Some(&x_half),
                w_tiled: None,
            },
        )
        .unwrap();
        enc.finish().unwrap();
        assert_eq!(backend, expected_metal3_backend(format, m));
        let got = out_buf.read_f32().unwrap();
        for c in 0..n {
            let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k);
            for r in 0..m {
                assert_close_dot(
                    &format!("small-block skinny_r8 {format:?} M={m} N={n} K={k}"),
                    r,
                    c,
                    got[r * n + c] as f64,
                    &x_f32[r * k..(r + 1) * k],
                    &w_row,
                    true,
                );
            }
        }
    }

    // 3. Live `> 4 GiB` `u64` byte offset on coalesced `skinny_r8` (`M = 4`, `N = 17`, `% 4 == 2`).
    let over_4gib_off: u64 = (1u64 << 32) + 1026;
    let total_alloc = over_4gib_off as usize + 1024 * 1024;
    if dev.max_buffer_length() >= total_alloc {
        if let Ok(mut big_w) = dev.buffer(total_alloc) {
            let (m, n, k) = (4usize, 17usize, 256usize);
            for (idx, &format) in sb_formats.iter().enumerate() {
                let raw_w = build_format_bytes(format, n, k, 0, 0xD500 + idx as u64);
                big_w.write_range(over_4gib_off as usize, &raw_w).unwrap();
                let x_f32 = build_x_f32(m, k, 0xD600 + idx as u64);
                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let shape = GgmlLinearShape::new(format, m, n, k).unwrap();

                let enc = dev.encode().unwrap();
                encode_ggml_linear(
                    &enc,
                    shape,
                    &x_buf,
                    GgmlWeight::new(format, &big_w, over_4gib_off),
                    &out_buf,
                    GgmlLinearScratch {
                        x_half: Some(&x_half),
                        w_tiled: None,
                    },
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                for c in [0usize, 7, 8, 15, 16] {
                    let w_row = dequant_row_f64(format, &raw_w, 0, c, k);
                    for r in 0..m {
                        assert_close_dot(
                            &format!(">4GiB skinny_r8 {format:?}"),
                            r,
                            c,
                            got[r * n + c] as f64,
                            &x_f32[r * k..(r + 1) * k],
                            &w_row,
                            true,
                        );
                    }
                }
            }
        }
    }
}

fn eval_swiglu_act_f64(gate: f64, up: f64, act_kind: u32, limit: f64) -> f64 {
    let sigmoid = |v: f64| -> f64 {
        if v >= 0.0 {
            1.0 / (1.0 + (-v).exp())
        } else {
            let e = v.exp();
            e / (1.0 + e)
        }
    };
    match act_kind {
        0 => (gate * sigmoid(gate)) * up,
        2 => {
            let sg = gate * sigmoid(gate);
            sg.min(limit) * up.clamp(-limit, limit)
        }
        3 => {
            let g = gate.min(limit);
            let u = up.clamp(-limit, limit);
            (g * sigmoid(g)) * u
        }
        other => panic!("unexpected act_kind {other}"),
    }
}

#[test]
fn ggml_gate_up_swiglu_r1_and_skinny_r8_all_formats_and_act_kinds_parity() {
    let dev = open_ggml_device();

    // 1. All 8 formats at `M = 1` (`_r1`), plus `M = 4` (`skinny_r8` for 256-elem super-blocks,
    //    `_r1` multi-row for small-block formats and `x_half_scratch: None` fallback), across
    //    all 3 `act_kind in {0, 2, 3}`, tail `N in {1, 7, 8, 9, 17, 640}`, and `% 4 == 2` offsets.
    let cases: &[(GgmlWeightFormat, usize, usize, usize)] = &[
        (GgmlWeightFormat::Q8_0, 1, 17, 96),
        (GgmlWeightFormat::Q8_0, 4, 9, 160),
        (GgmlWeightFormat::Q5K, 1, 17, 256),
        (GgmlWeightFormat::Q5K, 4, 640, 256),
        (GgmlWeightFormat::Q6K, 1, 9, 256),
        (GgmlWeightFormat::Q6K, 7, 17, 256),
        (GgmlWeightFormat::Q4K, 1, 7, 512),
        (GgmlWeightFormat::Q4K, 8, 9, 512),
        (GgmlWeightFormat::Iq4Xs, 1, 1, 256),
        (GgmlWeightFormat::Iq4Xs, 4, 17, 512),
        (GgmlWeightFormat::Iq4Nl, 1, 17, 160),
        (GgmlWeightFormat::Iq4Nl, 3, 9, 640),
        (GgmlWeightFormat::Iq3S, 1, 17, 256),
        (GgmlWeightFormat::Iq3S, 4, 640, 256),
        (GgmlWeightFormat::Q2_0, 1, 9, 192),
        (GgmlWeightFormat::Q2_0, 4, 17, 640),
    ];

    let act_configs: &[(u32, f32)] = &[
        (GGML_GATE_UP_SWIGLU_ACT_SWIGLU, 0.0),
        (GGML_GATE_UP_SWIGLU_ACT_CLAMPED, 2.5),
        (GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED, 2.5),
    ];

    for (c_idx, &(format, m, n, k)) in cases.iter().enumerate() {
        let gate_off = 514usize; // % 4 == 2
        let up_off = 770usize; // % 4 == 2
        let raw_gate = build_format_bytes(format, n, k, gate_off, 0xE100 + c_idx as u64);
        let raw_up = build_format_bytes(format, n, k, up_off, 0xE200 + c_idx as u64);
        let x_f32: Vec<f32> = build_x_f32(m, k, 0xE300 + c_idx as u64)
            .into_iter()
            .map(|v| v * 4.0) // push pre-activations past +/-2.5 to exercise clamping
            .collect();

        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let g_buf = dev.buffer_from_bytes(&raw_gate).unwrap();
        let u_buf = dev.buffer_from_bytes(&raw_up).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
        let shape = GgmlLinearShape::new(format, m, n, k).unwrap();
        let g_w = GgmlWeight::new(format, &g_buf, gate_off as u64);
        let u_w = GgmlWeight::new(format, &u_buf, up_off as u64);
        let uses_f16 = m >= 2 && format.block_elems() == 256;

        for &(act_kind, limit) in act_configs {
            let enc = dev.encode().unwrap();
            encode_ggml_gate_up_swiglu(
                &enc,
                shape,
                &x_buf,
                g_w,
                u_w,
                &out_buf,
                if uses_f16 { Some(&x_half) } else { None },
                act_kind,
                limit,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "non-finite gate_up_swiglu for {format:?} M={m} N={n} act={act_kind}"
            );

            let check_cols = sample_indices(n, &[0, 1, 7, 8, 9, 16, 639]);
            for &c in &check_cols {
                let g_row = dequant_row_f64(format, &raw_gate, gate_off, c, k);
                let u_row = dequant_row_f64(format, &raw_up, up_off, c, k);
                for r in 0..m {
                    let mut g_dot = 0.0f64;
                    let mut u_dot = 0.0f64;
                    for j in 0..k {
                        let xv = if uses_f16 {
                            f16_bits_to_f32(f32_to_f16_bits(x_f32[r * k + j])) as f64
                        } else {
                            x_f32[r * k + j] as f64
                        };
                        let gv = if uses_f16 {
                            f16_bits_to_f32(f32_to_f16_bits(g_row[j] as f32)) as f64
                        } else {
                            g_row[j]
                        };
                        let uv = if uses_f16 {
                            f16_bits_to_f32(f32_to_f16_bits(u_row[j] as f32)) as f64
                        } else {
                            u_row[j]
                        };
                        g_dot += xv * gv;
                        u_dot += xv * uv;
                    }
                    let want = eval_swiglu_act_f64(g_dot, u_dot, act_kind, limit as f64);
                    let actual = got[r * n + c] as f64;
                    let tol = if uses_f16 {
                        2.5e-2 + 2.0e-2 * want.abs()
                    } else {
                        5.0e-4 + 5.0e-4 * want.abs()
                    };
                    let err = (actual - want).abs();
                    assert!(
                        err <= tol,
                        "gate_up_swiglu {format:?} M={m} N={n} K={k} act={act_kind} ({r},{c}): got={actual} want={want} err={err} tol={tol}"
                    );
                }
            }
        }
    }

    // 2. Direct `encode_ggml_gate_up_swiglu_f16` at `M = 1` + `x_half_scratch: None` fallback at
    //    `M = 3`, plus explicit divergence proof between `act_kind == 2` and `act_kind == 3`.
    {
        let format = GgmlWeightFormat::Q5K;
        let (m, n, k) = (3usize, 9usize, 256usize);
        let raw_gate = build_format_bytes(format, n, k, 0, 0xF001);
        let raw_up = build_format_bytes(format, n, k, 0, 0xF002);
        // Scale activations large enough that at least one gate pre-activation exceeds `limit = 1.0`,
        // where `silu(min(g, 1.0))` strictly differs from `min(silu(g), 1.0)`!
        let x_f32: Vec<f32> = build_x_f32(m, k, 0xF003)
            .into_iter()
            .map(|v| v * 8.0)
            .collect();
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let g_buf = dev.buffer_from_bytes(&raw_gate).unwrap();
        let u_buf = dev.buffer_from_bytes(&raw_up).unwrap();
        let out_c = dev.buffer(m * n * size_of::<f32>()).unwrap();
        let out_p = dev.buffer(m * n * size_of::<f32>()).unwrap();
        let shape = GgmlLinearShape::new(format, m, n, k).unwrap();
        let g_w = GgmlWeight::new(format, &g_buf, 0);
        let u_w = GgmlWeight::new(format, &u_buf, 0);

        // `x_half_scratch: None` fallback at M=3 uses `_r1` multi-row.
        let enc = dev.encode().unwrap();
        encode_ggml_gate_up_swiglu(
            &enc,
            shape,
            &x_buf,
            g_w,
            u_w,
            &out_c,
            None,
            GGML_GATE_UP_SWIGLU_ACT_CLAMPED,
            1.0,
        )
        .unwrap();
        encode_ggml_gate_up_swiglu(
            &enc,
            shape,
            &x_buf,
            g_w,
            u_w,
            &out_p,
            None,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            1.0,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_c = out_c.read_f32().unwrap();
        let got_p = out_p.read_f32().unwrap();
        let max_div = got_c
            .iter()
            .zip(got_p.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_div > 1.0e-3,
            "ClampedSwiGlu vs PreClampedSwiGlu must diverge at limit=1.0, got max_div={max_div}"
        );

        // Direct `encode_ggml_gate_up_swiglu_f16` at `M = 1`.
        let out_f16 = dev.buffer(n * size_of::<f32>()).unwrap();
        let shape1 = GgmlLinearShape::new(format, 1, n, k).unwrap();
        let enc = dev.encode().unwrap();
        encode_ggml_f32_to_f16(&enc, 1, k, &x_buf, &x_half).unwrap();
        enc.memory_barrier_buffers();
        encode_ggml_gate_up_swiglu_f16(
            &enc,
            shape1,
            &x_half,
            g_w,
            u_w,
            &out_f16,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            1.0,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_f16 = out_f16.read_f32().unwrap();
        for c in 0..n {
            assert!(
                (got_f16[c] - got_p[c]).abs() <= 3.0e-2 + 2.0e-2 * got_p[c].abs(),
                "encode_ggml_gate_up_swiglu_f16 M=1 mismatch col {c}: {} vs {}",
                got_f16[c],
                got_p[c]
            );
        }
    }

    // 3. Validation failure guards (mismatched format, rows=9, invalid act_kind, small-block f16).
    {
        let dummy_w = dev.buffer(65536).unwrap();
        let dummy_x = dev.buffer(16384).unwrap();
        let dummy_xh = dev.buffer(16384).unwrap();
        let dummy_o = dev.buffer(16384).unwrap();
        let enc = dev.encode().unwrap();

        let s1 = GgmlLinearShape::new(GgmlWeightFormat::Q5K, 1, 8, 256).unwrap();
        assert!(encode_ggml_gate_up_swiglu(
            &enc,
            s1,
            &dummy_x,
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 0),
            &dummy_o,
            None,
            0,
            0.0,
        )
        .is_err());
        assert!(encode_ggml_gate_up_swiglu(
            &enc,
            s1,
            &dummy_x,
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            GgmlWeight::new(GgmlWeightFormat::Iq3S, &dummy_w, 0),
            &dummy_o,
            None,
            0,
            0.0,
        )
        .is_err());

        let s9 = GgmlLinearShape::new(GgmlWeightFormat::Q5K, 9, 8, 256).unwrap();
        assert!(encode_ggml_gate_up_swiglu(
            &enc,
            s9,
            &dummy_x,
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            &dummy_o,
            Some(&dummy_xh),
            0,
            0.0,
        )
        .is_err());

        assert!(encode_ggml_gate_up_swiglu(
            &enc,
            s1,
            &dummy_x,
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            &dummy_o,
            None,
            1,
            0.0,
        )
        .is_err());

        assert!(encode_ggml_gate_up_swiglu(
            &enc,
            s1,
            &dummy_x,
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            GgmlWeight::new(GgmlWeightFormat::Q5K, &dummy_w, 0),
            &dummy_o,
            None,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            -1.0,
        )
        .is_err());

        let s_q8 = GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 4, 8, 64).unwrap();
        assert!(encode_ggml_gate_up_swiglu_f16(
            &enc,
            s_q8,
            &dummy_xh,
            GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 0),
            GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 0),
            &dummy_o,
            0,
            0.0,
        )
        .is_err());
        enc.finish().unwrap();
    }
}

#[test]
fn ggml_gate_up_swiglu_sb256_mixed_parity_and_over_4gib() {
    // 0. `required_ggml_gate_up_swiglu_kernels` emits mixed kernels iff >= 2 distinct
    //    formats in `{Q5K, Q6K, Q4K, Iq4Xs}` are requested.
    let single = required_ggml_gate_up_swiglu_kernels(&[GgmlWeightFormat::Q6K]);
    assert!(!single.contains(&GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL));
    assert!(!single.contains(&GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL));
    let pair =
        required_ggml_gate_up_swiglu_kernels(&[GgmlWeightFormat::Iq4Xs, GgmlWeightFormat::Q4K]);
    assert!(pair.contains(&GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL));
    assert!(pair.contains(&GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL));

    let dev = open_ggml_device();

    // 1. Mixed pairs `(IQ4_XS, Q4_K)`, `(Q4_K, Q6_K)`, `(Q6_K, Q5_K)`, `(Q5_K, IQ4_XS)`
    //    at `M = 1` (`_r1`) and `M = 4` (`skinny_r8` + `x_half: None` `_r1` fallback),
    //    across `act_kind in {0, 2, 3}`, `N = 640` & tail `N = 643`, `% 4 == 2` offsets.
    let mixed_cases: &[(
        GgmlWeightFormat,
        GgmlWeightFormat,
        usize,
        usize,
        usize,
        bool,
    )] = &[
        (
            GgmlWeightFormat::Iq4Xs,
            GgmlWeightFormat::Q4K,
            1,
            640,
            256,
            false,
        ),
        (
            GgmlWeightFormat::Iq4Xs,
            GgmlWeightFormat::Q4K,
            4,
            640,
            256,
            true,
        ),
        (
            GgmlWeightFormat::Iq4Xs,
            GgmlWeightFormat::Q4K,
            4,
            643,
            512,
            false,
        ),
        (
            GgmlWeightFormat::Q4K,
            GgmlWeightFormat::Q6K,
            1,
            643,
            256,
            false,
        ),
        (
            GgmlWeightFormat::Q4K,
            GgmlWeightFormat::Q6K,
            4,
            640,
            512,
            true,
        ),
        (
            GgmlWeightFormat::Q6K,
            GgmlWeightFormat::Q5K,
            1,
            640,
            512,
            false,
        ),
        (
            GgmlWeightFormat::Q6K,
            GgmlWeightFormat::Q5K,
            4,
            643,
            256,
            true,
        ),
        (
            GgmlWeightFormat::Q5K,
            GgmlWeightFormat::Iq4Xs,
            1,
            643,
            256,
            false,
        ),
        (
            GgmlWeightFormat::Q5K,
            GgmlWeightFormat::Iq4Xs,
            4,
            643,
            512,
            true,
        ),
    ];
    let act_configs: &[(u32, f32)] = &[
        (GGML_GATE_UP_SWIGLU_ACT_SWIGLU, 0.0),
        (GGML_GATE_UP_SWIGLU_ACT_CLAMPED, 2.5),
        (GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED, 2.5),
    ];

    for (idx, &(g_fmt, u_fmt, m, n, k, use_f16)) in mixed_cases.iter().enumerate() {
        let gate_off = 514usize; // % 4 == 2
        let up_off = 770usize; // % 4 == 2
        let raw_gate = build_format_bytes(g_fmt, n, k, gate_off, 0xA100 + idx as u64);
        let raw_up = build_format_bytes(u_fmt, n, k, up_off, 0xA200 + idx as u64);
        let x_f32: Vec<f32> = build_x_f32(m, k, 0xA300 + idx as u64)
            .into_iter()
            .map(|v| v * 4.0)
            .collect();

        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let g_buf = dev.buffer_from_bytes(&raw_gate).unwrap();
        let u_buf = dev.buffer_from_bytes(&raw_up).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
        let shape = GgmlLinearShape::new(g_fmt, m, n, k).unwrap();
        let g_w = GgmlWeight::new(g_fmt, &g_buf, gate_off as u64);
        let u_w = GgmlWeight::new(u_fmt, &u_buf, up_off as u64);

        for &(act_kind, limit) in act_configs {
            let enc = dev.encode().unwrap();
            encode_ggml_gate_up_swiglu(
                &enc,
                shape,
                &x_buf,
                g_w,
                u_w,
                &out_buf,
                use_f16.then_some(&x_half),
                act_kind,
                limit,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "non-finite mixed gate_up_swiglu ({g_fmt:?},{u_fmt:?}) M={m} N={n} act={act_kind}"
            );

            let check_cols = sample_indices(n, &[0, 1, 7, 8, 9, 639, 640, 641, 642]);
            for &c in &check_cols {
                let g_row = dequant_row_f64(g_fmt, &raw_gate, gate_off, c, k);
                let u_row = dequant_row_f64(u_fmt, &raw_up, up_off, c, k);
                for r in 0..m {
                    let mut g_dot = 0.0f64;
                    let mut u_dot = 0.0f64;
                    for j in 0..k {
                        let xv = if use_f16 {
                            f16_bits_to_f32(f32_to_f16_bits(x_f32[r * k + j])) as f64
                        } else {
                            x_f32[r * k + j] as f64
                        };
                        let gv = if use_f16 {
                            f16_bits_to_f32(f32_to_f16_bits(g_row[j] as f32)) as f64
                        } else {
                            g_row[j]
                        };
                        let uv = if use_f16 {
                            f16_bits_to_f32(f32_to_f16_bits(u_row[j] as f32)) as f64
                        } else {
                            u_row[j]
                        };
                        g_dot += xv * gv;
                        u_dot += xv * uv;
                    }
                    let want = eval_swiglu_act_f64(g_dot, u_dot, act_kind, limit as f64);
                    let actual = got[r * n + c] as f64;
                    let tol = if use_f16 {
                        2.5e-2 + 2.0e-2 * want.abs()
                    } else {
                        5.0e-4 + 5.0e-4 * want.abs()
                    };
                    let err = (actual - want).abs();
                    assert!(
                        err <= tol,
                        "mixed gate_up_swiglu ({g_fmt:?},{u_fmt:?}) M={m} N={n} K={k} f16={use_f16} act={act_kind} ({r},{c}): got={actual} want={want} err={err} tol={tol}"
                    );
                }
            }
        }
    }

    // 2. Live `> 4 GiB` `u64` byte offsets (`% 4 == 2`) for both mixed `_r1` (`M = 1`) and
    //    mixed `skinny_r8` (`M = 4`) on `(IQ4_XS, Q4_K)` and `(Q6_K, Q5_K)`.
    let over_4gib_gate: u64 = (1u64 << 32) + 1026;
    let over_4gib_up: u64 = (1u64 << 32) + 1026 + 262_144;
    let total_alloc = over_4gib_up as usize + 512 * 1024;
    if dev.max_buffer_length() >= total_alloc {
        if let Ok(mut big_w) = dev.buffer(total_alloc) {
            for (idx, &(g_fmt, u_fmt, m)) in [
                (GgmlWeightFormat::Iq4Xs, GgmlWeightFormat::Q4K, 1usize),
                (GgmlWeightFormat::Q6K, GgmlWeightFormat::Q5K, 4usize),
            ]
            .iter()
            .enumerate()
            {
                let (n, k) = (17usize, 256usize);
                let raw_gate = build_format_bytes(g_fmt, n, k, 0, 0xA800 + idx as u64);
                let raw_up = build_format_bytes(u_fmt, n, k, 0, 0xA900 + idx as u64);
                big_w
                    .write_range(over_4gib_gate as usize, &raw_gate)
                    .unwrap();
                big_w.write_range(over_4gib_up as usize, &raw_up).unwrap();

                let x_f32 = build_x_f32(m, k, 0xAA00 + idx as u64);
                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let shape = GgmlLinearShape::new(g_fmt, m, n, k).unwrap();
                let use_f16 = m >= 2;

                let enc = dev.encode().unwrap();
                encode_ggml_gate_up_swiglu(
                    &enc,
                    shape,
                    &x_buf,
                    GgmlWeight::new(g_fmt, &big_w, over_4gib_gate),
                    GgmlWeight::new(u_fmt, &big_w, over_4gib_up),
                    &out_buf,
                    use_f16.then_some(&x_half),
                    GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
                    0.0,
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                for c in [0usize, 7, 8, 15, 16] {
                    let g_row = dequant_row_f64(g_fmt, &raw_gate, 0, c, k);
                    let u_row = dequant_row_f64(u_fmt, &raw_up, 0, c, k);
                    for r in 0..m {
                        let mut g_dot = 0.0f64;
                        let mut u_dot = 0.0f64;
                        for j in 0..k {
                            let xv = if use_f16 {
                                f16_bits_to_f32(f32_to_f16_bits(x_f32[r * k + j])) as f64
                            } else {
                                x_f32[r * k + j] as f64
                            };
                            let gv = if use_f16 {
                                f16_bits_to_f32(f32_to_f16_bits(g_row[j] as f32)) as f64
                            } else {
                                g_row[j]
                            };
                            let uv = if use_f16 {
                                f16_bits_to_f32(f32_to_f16_bits(u_row[j] as f32)) as f64
                            } else {
                                u_row[j]
                            };
                            g_dot += xv * gv;
                            u_dot += xv * uv;
                        }
                        let want = eval_swiglu_act_f64(g_dot, u_dot, 0, 0.0);
                        let actual = got[r * n + c] as f64;
                        let tol = if use_f16 {
                            2.5e-2 + 2.0e-2 * want.abs()
                        } else {
                            5.0e-4 + 5.0e-4 * want.abs()
                        };
                        assert!(
                            (actual - want).abs() <= tol,
                            ">4GiB mixed ({g_fmt:?},{u_fmt:?}) M={m} ({r},{c}): got={actual} want={want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "GPU Roofline microbenchmark; run with cargo test --release -p metal --test test_ggml_linear bench_ggml_dense_metal4_vs_metal3 -- --ignored --nocapture"]
fn bench_ggml_dense_metal4_vs_metal3() {
    use std::time::Instant;

    let dev = open_ggml_device();
    assert!(
        dev.supports_ggml_linear_tensor(),
        "benchmark requires Apple10+ Metal 4 nn_ggml_linear_tensor"
    );

    const WARMUP: usize = 6;
    const ITERS: usize = 21;
    let k = 5120usize;
    let ns = [2304usize, 5120, 32768];
    let ms = [8usize, 16, 32, 64, 128, 320, 512, 1024];
    let w_tiled_scratch = dev.buffer(160 * 1024 * 1024).unwrap();

    println!(
        "{:<10} {:>6} {:>6} {:>6} | {:>10} {:>8} | {:>10} {:>8} | {:>8}",
        "fmt", "M", "N", "K", "M3_us", "M3_TF", "M4_us", "M4_TF", "speedup"
    );

    for &format in &GgmlWeightFormat::ALL {
        for &n in &ns {
            let raw_w = build_format_bytes(format, n, k, 0, 0xBEEF + n as u64);
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
            let weight = GgmlWeight::new(format, &w_buf, 0);

            for &m in &ms {
                let x_f32 = build_x_f32(m, k, 0x1234 + m as u64);
                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let shape = GgmlLinearShape::new(format, m, n, k).unwrap();

                let enc = dev.encode().unwrap();
                encode_ggml_f32_to_f16(&enc, m, k, &x_buf, &x_half).unwrap();
                enc.finish().unwrap();

                let time_median_us = |is_m4: bool, tile_m: GgmlTensorTileM| -> f64 {
                    let mut samples = Vec::with_capacity(ITERS);
                    for it in 0..(WARMUP + ITERS) {
                        let t0 = Instant::now();
                        let enc = dev.encode().unwrap();
                        if is_m4 {
                            encode_ggml_linear_tensor_f16(
                                &enc, shape, &x_half, weight, &out_buf, 0, n, tile_m,
                            )
                            .unwrap();
                        } else {
                            encode_ggml_linear_f16_metal3(
                                &enc,
                                shape,
                                &x_half,
                                weight,
                                &out_buf,
                                Some(&w_tiled_scratch),
                            )
                            .unwrap();
                        }
                        enc.finish().unwrap();
                        if it >= WARMUP {
                            samples.push(t0.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    samples.sort_by(|a, b| a.total_cmp(b));
                    samples[samples.len() / 2]
                };

                let tile = GgmlTensorTileM::for_rows(m);
                let m3_us = time_median_us(false, tile);
                let m4_us = time_median_us(true, tile);
                let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
                let m3_tf = flops / (m3_us * 1e6);
                let m4_tf = flops / (m4_us * 1e6);
                let speedup = m3_us / m4_us;
                println!(
                    "{:<10} {:>6} {:>6} {:>6} | {:>10.1} {:>8.2} | {:>10.1} {:>8.2} | {:>7.2}x",
                    format.as_str(),
                    m,
                    n,
                    k,
                    m3_us,
                    m3_tf,
                    m4_us,
                    m4_tf,
                    speedup
                );
            }
        }
    }
}
