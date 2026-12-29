//! Full-head folded-Hadamard `HqK4V3` 2D vector-quantized KV codec, codebooks,
//! shortlist LUTs, rotation parameter tables, and GPU constant-buffer structs.
//!
//! All primitives in this module are strictly model-agnostic and parameterized
//! by `(num_attn_layers, kv_heads, head_dim)` for `head_dim in {128, 256}`.
//!
//! Codec specification (empirically locked by Gate P0 real-weights ablations):
//! - **Rotation**: Per-`(attn_layer, kv_head)` deterministic SplitMix64
//!   Rademacher signs followed by full-head normalized Walsh-Hadamard `H_d`
//!   and per-pair `SO(2)` `2x2` Haar rotations (`Full-H_d + 2x2 Haar`).
//! - **Keys (`K4`)**: `256` 2D Gaussian Lloyd-Max `f16` centroids (`1,024 B`),
//!   uniform `128x128 tau=4` `uchar4` (`64 KiB`, `100.000%` exact coverage)
//!   shortlist LUT, 1-pass norm-correcting `Fp16` scale `s_nc = ||y|| / ||c_hat||`,
//!   packed `1 B` per 2D pair (`head_dim / 2` bytes/token/head).
//! - **Values (`V3`)**: `64` 2D Gaussian Lloyd-Max `f16` centroids (`256 B`),
//!   uniform `128x128 tau=4` `uchar4` (`64 KiB`, `100.000%` exact coverage)
//!   shortlist LUT, 1-pass norm-correcting `Fp16` scale `s_nc = ||y|| / ||c_hat||`,
//!   packed in SIMD-coalesced split-plane `4+2` chunks (`12 B` per 32 dims:
//!   `8 B` low nibbles + `4 B` high 2-bit crumbs -> `3 * head_dim / 8` bytes).

use std::fmt;
use std::mem::{align_of, size_of};

use crate::kv_pool::{KvFormat, KvPoolLayout};
use crate::nn::{Buffer, Device, Encoder, GpuError};

const HQ_SIMDGROUP_WIDTH: usize = 32;

/// Maximum tree verification width supported by `nn_hq_kv.metal`.
pub const HQ_TREE_MAX_WIDTH: usize = 32;

/// Metal library stem for universal Metal 3.1+ `HqK4V3` kernels (`nn_hq_kv.metal`).
pub const HQ_KV_KERNEL_STEM: &str = "nn_hq_kv";

pub const HQ_ROT_Q_F32_KERNEL: &str = "hq_rot_q_f32";
pub const HQ_INV_ROT_OUT_F32_KERNEL: &str = "hq_inv_rot_out_f32";
pub const HQ_INV_ROT_MUL_SIGMOID_F32_KERNEL: &str = "hq_inv_rot_mul_sigmoid_f32";
pub const ROPE_K_PAGED_HQK4V3_KERNEL: &str = "rope_k_paged_hqk4v3";
pub const MROPE_K_PAGED_HQK4V3_KERNEL: &str = "mrope_k_paged_hqk4v3";
pub const ROPE_K_PAGED_TREE_HQK4V3_KERNEL: &str = "rope_k_paged_tree_hqk4v3";
pub const CACHE_WRITE_V_PAGED_HQK4V3_KERNEL: &str = "cache_write_v_paged_hqk4v3";
pub const CACHE_WRITE_V_PAGED_STRIDED_HQK4V3_KERNEL: &str = "cache_write_v_paged_strided_hqk4v3";
pub const KV_COMPACT_TREE_PAGED_HQK4V3_KERNEL: &str = "kv_compact_tree_paged_hqk4v3";
pub const ATTENTION_PAGED_HQK4V3_KERNEL: &str = "attention_paged_hqk4v3";
pub const ATTENTION_SPLIT_ONLINE_PAGED_HQK4V3_KERNEL: &str = "attention_split_online_paged_hqk4v3";
pub const ATTENTION_PAGED_TREE_HQK4V3_KERNEL: &str = "attention_paged_tree_hqk4v3";

/// Every MSL entry point compiled from `nn_hq_kv.metal`.
pub const HQ_KV_KERNELS: &[&str] = &[
    HQ_ROT_Q_F32_KERNEL,
    HQ_INV_ROT_OUT_F32_KERNEL,
    HQ_INV_ROT_MUL_SIGMOID_F32_KERNEL,
    ROPE_K_PAGED_HQK4V3_KERNEL,
    MROPE_K_PAGED_HQK4V3_KERNEL,
    ROPE_K_PAGED_TREE_HQK4V3_KERNEL,
    CACHE_WRITE_V_PAGED_HQK4V3_KERNEL,
    CACHE_WRITE_V_PAGED_STRIDED_HQK4V3_KERNEL,
    KV_COMPACT_TREE_PAGED_HQK4V3_KERNEL,
    ATTENTION_PAGED_HQK4V3_KERNEL,
    ATTENTION_SPLIT_ONLINE_PAGED_HQK4V3_KERNEL,
    ATTENTION_PAGED_TREE_HQK4V3_KERNEL,
];

/// Canonical rotation mechanism identifier stamped into cache namespaces.
pub const HQ_KV_ROTATION_KIND: &str = "full_h_so2_haar";

/// Seed derivation schedule version stamped into cache namespaces.
pub const HQ_KV_SEED_SCHEDULE_VERSION: u32 = 1;

/// SplitMix64 base seed for deterministic per-`(attn_layer, kv_head)` rotations.
pub const HQ_KV_SEED_BASE: u64 = 0x517C_C1B7_2722_0A95;

/// Number of 2D centroids in the `K4` (`4` bits/coord = `8` bits/pair) codebook.
pub const HQ_K4_CENTROID_COUNT: usize = 256;

/// Number of 2D centroids in the `V3` (`3` bits/coord = `6` bits/pair) codebook.
pub const HQ_V3_CENTROID_COUNT: usize = 64;

/// Uniform shortlist grid side length (`128 x 128` cells over `[-5, 5]^2`).
pub const HQ_SHORTLIST_GRID_SIZE: usize = 128;

/// Number of candidate codeword indices per shortlist cell (`uchar4`, `100.000%` coverage).
pub const HQ_SHORTLIST_CANDIDATES: usize = 4;

/// Half-width of the symmetric 2D shortlist grid domain `[-HQ_SHORTLIST_BOUND, +HQ_SHORTLIST_BOUND]^2`.
pub const HQ_SHORTLIST_BOUND: f32 = 5.0;

/// Byte length of each `128 x 128 x 4` `uchar4` shortlist LUT (`64 KiB`).
pub const HQ_SHORTLIST_BYTES: usize =
    HQ_SHORTLIST_GRID_SIZE * HQ_SHORTLIST_GRID_SIZE * HQ_SHORTLIST_CANDIDATES;

/// Packed byte width of one 32-dim `V3` split-plane `4+2` chunk (`8 B` low nibbles + `4 B` high crumbs).
pub const HQ_V3_CHUNK32_BYTES: usize = 12;

/// Minimum vector/codeword norm below which a vector encodes to scale `0.0`.
pub const HQ_NORM_EPSILON: f32 = 1e-12;

/// Canonical `K4` (`256`-centroid) 2D `N(0, I_2)` Lloyd-Max codebook stored as IEEE-754 `f16` bits.
///
/// Fitted on 500k synthetic `N(0, I_2)` samples with companded spiral initialization
/// (`f16` per-coordinate MSE = `0.00777`, `cos_sim = 0.9961`).
#[rustfmt::skip]
pub const HQ_K4_CENTROIDS_F16: [[u16; 2]; HQ_K4_CENTROID_COUNT] = [
    [0x2e9b, 0x998c], [0xae83, 0x2c6c], [0xa46a, 0xb229], [0x2f9a, 0x32c6],
    [0xb439, 0xacbe], [0x33af, 0xb14b], [0xaf04, 0x34c8], [0x3525, 0x2d74],
    [0xb298, 0xb4ce], [0xb53c, 0x3138], [0x30cb, 0xb5ee], [0x2eb0, 0x36dc],
    [0x374c, 0xae99], [0x3598, 0x352c], [0xac5c, 0xb79b], [0xb6cd, 0xb384],
    [0xb82c, 0x20b8], [0xb514, 0x36a2], [0x3633, 0xb5d4], [0xaea5, 0x385b],
    [0x386f, 0x2fa9], [0xb567, 0xb79f], [0xb83d, 0x34a5], [0x308e, 0xb8b9],
    [0x3492, 0x3878], [0x38c5, 0xb460], [0xb912, 0xb383], [0x38d7, 0x3534],
    [0x35e6, 0xb8c0], [0x2f0e, 0x3986], [0xb313, 0xb95a], [0x39b3, 0xaa44],
    [0xb89b, 0xb772], [0x380d, 0x385c], [0xb4cd, 0x3980], [0xb9e0, 0x31d7],
    [0xb80e, 0x3884], [0x9eda, 0xba19], [0xba32, 0xac43], [0xae56, 0x3a72],
    [0x3910, 0xb820], [0xb9cd, 0x3716], [0xb797, 0xb9a7], [0x3aae, 0x3218],
    [0x33cc, 0xbaa6], [0x3a93, 0xb47f], [0x3619, 0x3a53], [0x3a28, 0x37ab],
    [0xbab7, 0xb5af], [0xb312, 0xbb44], [0x3847, 0xba25], [0x3036, 0x3b6e],
    [0x3bbe, 0xab17], [0xbbb7, 0x2e68], [0xba04, 0xb90b], [0xb7f6, 0x3ad0],
    [0x3949, 0x39e4], [0xb9b8, 0x39b3], [0x29d0, 0xbc14], [0xb4a7, 0x3be0],
    [0xbbbc, 0x3592], [0xbc10, 0xb12a], [0x3b29, 0xb831], [0xb78a, 0xbba3],
    [0x3c06, 0x3649], [0x36db, 0xbc00], [0x358b, 0x3c25], [0xab85, 0x3c69],
    [0x3a67, 0xba24], [0xbb86, 0x38bb], [0x3c51, 0xb4ea], [0xb9d3, 0xbb02],
    [0x3c86, 0x30b6], [0xbc08, 0xb86b], [0x3b5f, 0x3981], [0x38cc, 0x3beb],
    [0xb209, 0xbca1], [0x33da, 0xbcaf], [0xbccd, 0x2b8a], [0xbcb0, 0xb5e2],
    [0x397f, 0xbc15], [0xb9c8, 0x3c09], [0x31fe, 0x3ce9], [0x3d04, 0xaf55],
    [0xb7e5, 0x3ca3], [0xbce1, 0x350c], [0xbb84, 0x3ac2], [0x3c9c, 0xb86a],
    [0xb745, 0xbcc8], [0xbc02, 0xba70], [0x3b0d, 0x3b9d], [0x3ca4, 0x38cf],
    [0xb404, 0x3d31], [0x24a1, 0xbd4f], [0xbcce, 0x38c3], [0xbd57, 0xb091],
    [0x3c52, 0xba6b], [0x3d34, 0x35d7], [0x3801, 0x3d11], [0xb9da, 0xbc9d],
    [0x3811, 0xbd1b], [0x1fd7, 0x3db0], [0x3bb0, 0xbc43], [0x3d85, 0xb68c],
    [0x3dc5, 0x2ea3], [0xbd32, 0xb917], [0x3a54, 0x3ce6], [0xb4a6, 0xbdb8],
    [0x3cbd, 0x3b02], [0xbc08, 0xbc4f], [0xbde4, 0x3161], [0xbcc7, 0x3b21],
    [0x342c, 0xbde5], [0xba2a, 0x3d39], [0xbc0f, 0x3c86], [0xbde9, 0xb67a],
    [0x353d, 0x3dfe], [0x3a3e, 0xbd50], [0xb7f1, 0x3ddc], [0xbddf, 0x37d1],
    [0xb8f6, 0xbdbf], [0xbd1d, 0xbb47], [0x3d8f, 0xb9e5], [0x3e41, 0xb239],
    [0x3dc2, 0x393d], [0x3c70, 0x3ca0], [0xaae4, 0xbe84], [0xbe86, 0xad4d],
    [0xb2f1, 0x3e7f], [0x3e72, 0x35d3], [0x3d09, 0xbc4e], [0x3981, 0x3e18],
    [0xbb99, 0xbd8c], [0xbdda, 0x3aa4], [0x3835, 0xbe68], [0x2f25, 0x3ede],
    [0xb6b5, 0xbed9], [0x3f0e, 0x2c68], [0x3c59, 0xbd95], [0xbefc, 0x3502],
    [0x3ebe, 0xb899], [0xbe8e, 0xb999], [0xbd5f, 0x3cba], [0xbd20, 0xbd01],
    [0x3df7, 0x3bf1], [0x3c27, 0x3de1], [0xbc63, 0x3dc3], [0x3297, 0xbf34],
    [0xbf2f, 0xb58f], [0xba7d, 0x3e92], [0x380f, 0x3f23], [0x3e45, 0xbc0e],
    [0xbe41, 0xbc1e], [0x3aac, 0xbeb7], [0xbefe, 0x397c], [0xb808, 0x3f3d],
    [0x3f0b, 0x395d], [0xba73, 0xbed0], [0x3f77, 0xb495], [0x3d9a, 0x3d3f],
    [0xbfc2, 0x2ad4], [0xb187, 0xbfca], [0xb0cf, 0x3fd7], [0x3fdd, 0x3581],
    [0xbeb7, 0x3c6d], [0x3dc1, 0xbda8], [0xbce4, 0xbe74], [0x3b8e, 0x3f37],
    [0x3846, 0xbfdf], [0x3419, 0x4012], [0x3f90, 0xbadf], [0x403b, 0xaad2],
    [0x3f67, 0x3c1e], [0xc008, 0xb936], [0xc021, 0x37de], [0xb900, 0xc013],
    [0xbe13, 0x3dfc], [0x3cd2, 0xbf18], [0xbccd, 0x3f21], [0xbe92, 0xbd9c],
    [0xc051, 0xb408], [0x308a, 0xc05c], [0xbad3, 0x4006], [0x3d7e, 0x3ece],
    [0xbfb5, 0xbc37], [0x4050, 0xb86e], [0xb737, 0x4060], [0x3f55, 0xbd24],
    [0x39f7, 0x403b], [0xc013, 0x3b8f], [0x4050, 0x397a], [0xbc66, 0xbfef],
    [0x3b17, 0xc037], [0x3f14, 0x3dd0], [0xc09f, 0x31bc], [0xb4f0, 0xc0a4],
    [0x1c6a, 0x40b0], [0xbfc5, 0x3d92], [0x40cc, 0x346b], [0xbe61, 0xbf42],
    [0x3eaa, 0xbf0e], [0x372f, 0x40d3], [0x3cf9, 0x4051], [0x37d4, 0xc0e5],
    [0x407b, 0x3c86], [0xc0e9, 0xb8af], [0xbe90, 0x3faf], [0x4109, 0xb2ce],
    [0x4090, 0xbc66], [0xc0e4, 0x39f5], [0xbb2d, 0xc0d3], [0xbd14, 0x4085],
    [0xc03f, 0xbdfa], [0xc0c9, 0xbc21], [0x3d7c, 0xc070], [0xba6a, 0x4105],
    [0x3f07, 0x3ffe], [0xc158, 0xb1d8], [0x2872, 0xc160], [0xb4af, 0x4159],
    [0x4140, 0xb9cf], [0xbdcd, 0xc0a5], [0x4153, 0x39a6], [0x4067, 0xbea8],
    [0xc0e3, 0x3d37], [0x407b, 0x3e87], [0xc183, 0x35a0], [0x3b89, 0xc13c],
    [0x3b87, 0x413d], [0xb81f, 0xc18d], [0xc054, 0x3f5c], [0xc02b, 0xc00e],
    [0x34a6, 0x41e0], [0x3fb8, 0xc087], [0x4202, 0x2fa2], [0xc210, 0xbaf6],
    [0x41a8, 0x3dab], [0xbfd2, 0x40fd], [0x3ee2, 0x4160], [0x41c9, 0xbdcc],
    [0xbd3e, 0x41f2], [0xc19d, 0xbe98], [0x3848, 0xc26c], [0xbd2c, 0xc202],
    [0xc245, 0x3bc2], [0xb769, 0x4297], [0x40ee, 0x4079], [0x3e27, 0xc1eb],
    [0x4294, 0xb89f], [0xc2c6, 0xa8af], [0xc03c, 0xc16c], [0xb6cf, 0xc2dd],
    [0xc1f5, 0x3f8c], [0x42e5, 0x3a90], [0x3bc8, 0x42d3], [0x4162, 0xc0be],
];

/// Canonical `V3` (`64`-centroid) 2D `N(0, I_2)` Lloyd-Max codebook stored as IEEE-754 `f16` bits.
///
/// Fitted on 500k synthetic `N(0, I_2)` samples with companded spiral initialization
/// (`f16` per-coordinate MSE = `0.02978`, `cos_sim = 0.9850`).
#[rustfmt::skip]
pub const HQ_V3_CENTROIDS_F16: [[u16; 2]; HQ_V3_CENTROID_COUNT] = [
    [0xb120, 0x3215], [0x3406, 0x2a49], [0xa8ae, 0xb47f], [0xb7cd, 0xb0ac],
    [0x3444, 0x378a], [0x3793, 0xb4f6], [0xb1c1, 0x3947], [0xb8bc, 0x35ac],
    [0x398b, 0x3134], [0xb589, 0xb906], [0x3166, 0xb9a4], [0xbb99, 0x2771],
    [0x3444, 0x3b84], [0xbac1, 0xb806], [0x39f0, 0x3929], [0x3979, 0xb9bd],
    [0x3be9, 0xb365], [0xb92f, 0x3ae7], [0xb026, 0xbc73], [0xb26f, 0x3cb6],
    [0xbc50, 0x38ae], [0xb97d, 0xbc14], [0x3cd4, 0x34b4], [0x3663, 0xbcc8],
    [0x39c1, 0x3cc5], [0xbd73, 0xb58b], [0x3d08, 0xb977], [0xbdd1, 0x3344],
    [0x3b9f, 0xbcb7], [0x32d5, 0x3e10], [0x3d18, 0x3ada], [0xbcf5, 0xbba2],
    [0xb98f, 0x3da6], [0xb7af, 0xbe1c], [0x3e67, 0xb00a], [0xbd02, 0x3c83],
    [0x2f8f, 0xbee4], [0x3f72, 0x37c7], [0xbc7c, 0xbe49], [0x3cbe, 0x3e19],
    [0xb4cd, 0x3fb3], [0xbf30, 0x3a15], [0x3a37, 0xbf30], [0xbf43, 0xba41],
    [0xc001, 0xaa9a], [0x3f84, 0xb99c], [0x3900, 0x3fd1], [0x3e21, 0xbd86],
    [0xbce9, 0x3f49], [0xb7be, 0xc056], [0x3f57, 0x3d43], [0x4101, 0xb043],
    [0xbfdc, 0xbe6f], [0x34a8, 0xc13d], [0xc03e, 0x3e65], [0xc147, 0x3814],
    [0x33a3, 0x4164], [0xc144, 0xb9c2], [0x3de0, 0xc0a2], [0x3e2c, 0x40a0],
    [0xbd22, 0xc0f3], [0xbba5, 0x413d], [0x40f0, 0xbd5b], [0x4149, 0x3c19],
];

/// Errors returned by `HqK4V3` geometry validation or GPU table upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HqKvError {
    UnsupportedHeadDim(usize),
    InvalidDimensions { detail: String },
    Gpu(String),
}

impl fmt::Display for HqKvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedHeadDim(d) => {
                write!(f, "HqK4V3 requires head_dim in {{128, 256}}, got {d}")
            }
            Self::InvalidDimensions { detail } => write!(f, "HqK4V3 invalid dimensions: {detail}"),
            Self::Gpu(msg) => write!(f, "HqK4V3 GPU error: {msg}"),
        }
    }
}

impl std::error::Error for HqKvError {}

impl From<GpuError> for HqKvError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err.to_string())
    }
}

/// Validate that `head_dim` is supported by `HqK4V3` (`128` or `256`).
pub const fn is_supported_hq_head_dim(head_dim: usize) -> bool {
    head_dim == 128 || head_dim == 256
}

/// Packed `K4` payload bytes per token per KV head (`head_dim / 2`).
pub const fn hq_k4_row_bytes(head_dim: usize) -> usize {
    head_dim / 2
}

/// Packed `V3` split-plane `4+2` payload bytes per token per KV head (`3 * head_dim / 8`).
pub const fn hq_v3_row_bytes(head_dim: usize) -> usize {
    (head_dim / 32) * HQ_V3_CHUNK32_BYTES
}

/// Per-token per-KV-head `Fp16` scale bytes (`2` bytes).
pub const HQ_SCALE_BYTES: usize = size_of::<u16>();

/// Deterministic 64-bit FNV-1a digest over the canonical `K4`/`V3` codebooks and
/// rotation configuration, stamped into `PrefixCache` and `ColdTier` namespaces.
pub const fn hq_kv_codebook_digest() -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0000_0100_0000_01b3;

    // Mix rotation version, base seed, and grid parameters.
    let meta: [u64; 4] = [
        HQ_KV_SEED_SCHEDULE_VERSION as u64,
        HQ_KV_SEED_BASE,
        HQ_SHORTLIST_GRID_SIZE as u64,
        HQ_SHORTLIST_CANDIDATES as u64,
    ];
    let mut m = 0;
    while m < meta.len() {
        let mut x = meta[m];
        let mut b = 0;
        while b < 8 {
            hash ^= x & 0xff;
            hash = hash.wrapping_mul(prime);
            x >>= 8;
            b += 1;
        }
        m += 1;
    }

    let mut i = 0;
    while i < HQ_K4_CENTROID_COUNT {
        let pair = HQ_K4_CENTROIDS_F16[i];
        let mut c = 0;
        while c < 2 {
            let v = pair[c];
            hash ^= (v & 0xff) as u64;
            hash = hash.wrapping_mul(prime);
            hash ^= ((v >> 8) & 0xff) as u64;
            hash = hash.wrapping_mul(prime);
            c += 1;
        }
        i += 1;
    }

    let mut j = 0;
    while j < HQ_V3_CENTROID_COUNT {
        let pair = HQ_V3_CENTROIDS_F16[j];
        let mut c = 0;
        while c < 2 {
            let v = pair[c];
            hash ^= (v & 0xff) as u64;
            hash = hash.wrapping_mul(prime);
            hash ^= ((v >> 8) & 0xff) as u64;
            hash = hash.wrapping_mul(prime);
            c += 1;
        }
        j += 1;
    }
    hash
}

/// Canonical namespace identity token for `KvFormat::HqK4V3` (`PrefixCache` & `ColdTier`).
pub fn hq_kv_namespace_tag() -> String {
    format!(
        "hqk4v3:{HQ_KV_ROTATION_KIND}:v{HQ_KV_SEED_SCHEDULE_VERSION}:{:016x}",
        hq_kv_codebook_digest()
    )
}

/// Convert IEEE-754 binary16 bits (`u16`) to `f32` (exact for all normal/subnormal/zero/inf/NaN).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half: normalize into f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1f {
        let f_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Convert `f32` to IEEE-754 binary16 bits (`u16`) with round-to-nearest-even.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16);
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut h_mant = m >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }
    let mut h_mant = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            let new_exp = (h_exp + 1) as u16;
            if new_exp >= 0x1f {
                return sign | 0x7c00;
            }
            return sign | (new_exp << 10);
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic 64-bit seed for full-attention layer `attn_layer` and KV head `kv_head`.
#[inline]
pub fn hq_head_seed(attn_layer: usize, kv_head: usize) -> u64 {
    let key = HQ_KV_SEED_BASE
        ^ ((attn_layer as u64).wrapping_mul(0x0000_0100_0000_01b3))
        ^ ((kv_head as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    splitmix64(key)
}

/// Deterministic Rademacher sign words (`head_dim / 32` `u32` words) for one `(attn_layer, kv_head)`.
///
/// Bit convention: bit `j` of word `w` (`idx = w * 32 + j`) is `0 => +1.0`, `1 => -1.0`.
pub fn hq_sign_words_for_head(attn_layer: usize, kv_head: usize, head_dim: usize) -> Vec<u32> {
    debug_assert!(is_supported_hq_head_dim(head_dim));
    let n_words = head_dim / 32;
    let base = hq_head_seed(attn_layer, kv_head);
    let mut words = Vec::with_capacity(n_words);
    for w in 0..n_words {
        let mut word = 0u32;
        for b in 0..32 {
            let idx = (w * 32 + b) as u64;
            let h = splitmix64(base.wrapping_add(idx.wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            if (h & 1) != 0 {
                word |= 1u32 << b;
            }
        }
        words.push(word);
    }
    words
}

/// Deterministic per-pair `SO(2)` `2x2` Haar `(cos, sin)` pairs (`head_dim / 2` pairs) for one head.
pub fn hq_haar_pairs_for_head(attn_layer: usize, kv_head: usize, head_dim: usize) -> Vec<[f32; 2]> {
    debug_assert!(is_supported_hq_head_dim(head_dim));
    let n_pairs = head_dim / 2;
    let base = hq_head_seed(attn_layer, kv_head) ^ 0x5a5a_5a5a_a5a5_a5a5;
    let mut pairs = Vec::with_capacity(n_pairs);
    for m in 0..n_pairs {
        let h = splitmix64(base.wrapping_add((m as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)));
        // Uniform in [0, 1) with 53-bit mantissa precision.
        let u = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let theta = 2.0 * std::f64::consts::PI * u;
        pairs.push([theta.cos() as f32, theta.sin() as f32]);
    }
    pairs
}

/// Build a deterministic `128x128 tau=4` `uchar4` (`64 KiB`) shortlist LUT over `[-5, 5]^2`.
///
/// Each grid cell stores the `4` codebook indices nearest to its center, sorted by
/// Euclidean distance then ascending codeword index.
pub fn build_shortlist_128x4(centroids_f16: &[[u16; 2]]) -> Vec<u8> {
    assert!(centroids_f16.len() <= 256);
    let cb: Vec<[f32; 2]> = centroids_f16
        .iter()
        .map(|&[a, b]| [f16_bits_to_f32(a), f16_bits_to_f32(b)])
        .collect();
    let step = (2.0 * HQ_SHORTLIST_BOUND) / (HQ_SHORTLIST_GRID_SIZE as f32);
    let mut lut = vec![0u8; HQ_SHORTLIST_BYTES];

    for ix in 0..HQ_SHORTLIST_GRID_SIZE {
        let cx = -HQ_SHORTLIST_BOUND + (ix as f32 + 0.5) * step;
        for iy in 0..HQ_SHORTLIST_GRID_SIZE {
            let cy = -HQ_SHORTLIST_BOUND + (iy as f32 + 0.5) * step;
            let mut best_d = [f32::INFINITY; HQ_SHORTLIST_CANDIDATES];
            let mut best_i = [0u8; HQ_SHORTLIST_CANDIDATES];

            for (idx, &[px, py]) in cb.iter().enumerate() {
                let dx = cx - px;
                let dy = cy - py;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d[HQ_SHORTLIST_CANDIDATES - 1] {
                    let mut pos = HQ_SHORTLIST_CANDIDATES - 1;
                    while pos > 0 && d2 < best_d[pos - 1] {
                        best_d[pos] = best_d[pos - 1];
                        best_i[pos] = best_i[pos - 1];
                        pos -= 1;
                    }
                    best_d[pos] = d2;
                    best_i[pos] = idx as u8;
                }
            }

            let cell_off = (ix * HQ_SHORTLIST_GRID_SIZE + iy) * HQ_SHORTLIST_CANDIDATES;
            lut[cell_off..cell_off + HQ_SHORTLIST_CANDIDATES].copy_from_slice(&best_i);
        }
    }
    lut
}

/// Apply normalized full-head Walsh-Hadamard transform `H_d` in place (`d` power of 2).
pub fn fwht_full_inplace(v: &mut [f32]) {
    let d = v.len();
    debug_assert!(d.is_power_of_two() && d >= 2);
    let mut half = 1usize;
    while half < d {
        let stride = half << 1;
        let mut base = 0usize;
        while base < d {
            for j in 0..half {
                let a = v[base + j];
                let b = v[base + half + j];
                v[base + j] = a + b;
                v[base + half + j] = a - b;
            }
            base += stride;
        }
        half = stride;
    }
    let inv_sqrt = 1.0f32 / (d as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv_sqrt;
    }
}

/// Host reference forward rotation `y = bdiag(Q_m) H_d (sigma * x)`.
pub fn hq_rotate_forward(x: &[f32], sign_words: &[u32], haar_pairs: &[[f32; 2]], out: &mut [f32]) {
    let d = x.len();
    debug_assert_eq!(out.len(), d);
    debug_assert_eq!(sign_words.len(), d / 32);
    debug_assert_eq!(haar_pairs.len(), d / 2);

    for i in 0..d {
        let neg = ((sign_words[i >> 5] >> (i & 31)) & 1) != 0;
        out[i] = if neg { -x[i] } else { x[i] };
    }
    fwht_full_inplace(out);
    for (m, &[c, s]) in haar_pairs.iter().enumerate() {
        let u0 = out[2 * m];
        let u1 = out[2 * m + 1];
        out[2 * m] = c * u0 - s * u1;
        out[2 * m + 1] = s * u0 + c * u1;
    }
}

/// Host reference inverse rotation `x = sigma * (H_d (bdiag(Q_m^T) y))`.
pub fn hq_rotate_inverse(y: &[f32], sign_words: &[u32], haar_pairs: &[[f32; 2]], out: &mut [f32]) {
    let d = y.len();
    debug_assert_eq!(out.len(), d);
    debug_assert_eq!(sign_words.len(), d / 32);
    debug_assert_eq!(haar_pairs.len(), d / 2);

    for (m, &[c, s]) in haar_pairs.iter().enumerate() {
        let y0 = y[2 * m];
        let y1 = y[2 * m + 1];
        out[2 * m] = c * y0 + s * y1;
        out[2 * m + 1] = -s * y0 + c * y1;
    }
    fwht_full_inplace(out);
    for (i, v) in out.iter_mut().enumerate() {
        let neg = ((sign_words[i >> 5] >> (i & 31)) & 1) != 0;
        if neg {
            *v = -*v;
        }
    }
}

/// Assign one normalized 2D pair `(z0, z1)` via the `128x128 tau=4` shortlist LUT.
#[inline]
pub fn hq_assign_pair_shortlist(
    z0: f32,
    z1: f32,
    centroids_f32: &[[f32; 2]],
    lut_128x4: &[u8],
) -> u8 {
    let scale = (HQ_SHORTLIST_GRID_SIZE as f32) / (2.0 * HQ_SHORTLIST_BOUND);
    let max_idx = (HQ_SHORTLIST_GRID_SIZE - 1) as i32;
    let ix = ((z0 + HQ_SHORTLIST_BOUND) * scale).floor() as i32;
    let iy = ((z1 + HQ_SHORTLIST_BOUND) * scale).floor() as i32;
    let ix = ix.clamp(0, max_idx) as usize;
    let iy = iy.clamp(0, max_idx) as usize;
    let off = (ix * HQ_SHORTLIST_GRID_SIZE + iy) * HQ_SHORTLIST_CANDIDATES;

    let mut best_idx = lut_128x4[off];
    let mut best_d2 = f32::INFINITY;
    for k in 0..HQ_SHORTLIST_CANDIDATES {
        let cid = lut_128x4[off + k];
        let [cx, cy] = centroids_f32[cid as usize];
        let dx = z0 - cx;
        let dy = z1 - cy;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 || (d2 == best_d2 && cid < best_idx) {
            best_d2 = d2;
            best_idx = cid;
        }
    }
    best_idx
}

/// Pack `head_dim / 2` `V3` 6-bit indices (`0..64`) into SIMD-coalesced split-plane `4+2` bytes.
///
/// Layout per 32-dim chunk (`16` pairs -> `12` bytes):
/// - bytes `0..8`: low 4-bit nibbles (`2` pairs per byte: `(c_even & 0xF) | ((c_odd & 0xF) << 4)`)
/// - bytes `8..12`: high 2-bit crumbs (`4` pairs per byte: `((c0>>4)&3) | (((c1>>4)&3)<<2) | ...`)
pub fn pack_v3_split_plane(indices: &[u8], dst: &mut [u8]) {
    let n_pairs = indices.len();
    debug_assert!(n_pairs.is_multiple_of(16));
    let n_chunks = n_pairs / 16;
    debug_assert_eq!(dst.len(), n_chunks * HQ_V3_CHUNK32_BYTES);

    for chunk in 0..n_chunks {
        let src_base = chunk * 16;
        let dst_base = chunk * HQ_V3_CHUNK32_BYTES;
        for b in 0..8 {
            let c0 = indices[src_base + 2 * b] & 0x3f;
            let c1 = indices[src_base + 2 * b + 1] & 0x3f;
            dst[dst_base + b] = (c0 & 0x0f) | ((c1 & 0x0f) << 4);
        }
        for b in 0..4 {
            let c0 = (indices[src_base + 4 * b] >> 4) & 0x03;
            let c1 = (indices[src_base + 4 * b + 1] >> 4) & 0x03;
            let c2 = (indices[src_base + 4 * b + 2] >> 4) & 0x03;
            let c3 = (indices[src_base + 4 * b + 3] >> 4) & 0x03;
            dst[dst_base + 8 + b] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        }
    }
}

/// Unpack SIMD-coalesced split-plane `4+2` bytes back to `head_dim / 2` `V3` 6-bit indices.
pub fn unpack_v3_split_plane(src: &[u8], indices_out: &mut [u8]) {
    let n_pairs = indices_out.len();
    debug_assert!(n_pairs.is_multiple_of(16));
    let n_chunks = n_pairs / 16;
    debug_assert_eq!(src.len(), n_chunks * HQ_V3_CHUNK32_BYTES);

    for chunk in 0..n_chunks {
        let src_base = chunk * HQ_V3_CHUNK32_BYTES;
        let dst_base = chunk * 16;
        for p in 0..16 {
            let lo_byte = src[src_base + (p >> 1)];
            let lo = if (p & 1) == 0 {
                lo_byte & 0x0f
            } else {
                lo_byte >> 4
            };
            let hi_byte = src[src_base + 8 + (p >> 2)];
            let hi = (hi_byte >> (2 * (p & 3))) & 0x03;
            indices_out[dst_base + p] = lo | (hi << 4);
        }
    }
}

/// Host reference `HqK4V3` encoder/decoder holding the precomputed `f32` centroids and LUTs.
#[derive(Debug, Clone)]
pub struct HqHostCodec {
    pub k4_centroids: [[f32; 2]; HQ_K4_CENTROID_COUNT],
    pub v3_centroids: [[f32; 2]; HQ_V3_CENTROID_COUNT],
    pub k4_shortlist: Vec<u8>,
    pub v3_shortlist: Vec<u8>,
}

impl Default for HqHostCodec {
    fn default() -> Self {
        Self::new()
    }
}

static HOST_CODEC: std::sync::OnceLock<HqHostCodec> = std::sync::OnceLock::new();

impl HqHostCodec {
    /// Return a process-wide cached reference to the constant `HqHostCodec`
    /// tables without rebuilding the `128x128` shortlist LUTs.
    pub fn shared() -> &'static Self {
        HOST_CODEC.get_or_init(Self::build_uncached)
    }

    pub fn new() -> Self {
        Self::shared().clone()
    }

    fn build_uncached() -> Self {
        let mut k4_centroids = [[0.0f32; 2]; HQ_K4_CENTROID_COUNT];
        for (dst, &[a, b]) in k4_centroids.iter_mut().zip(HQ_K4_CENTROIDS_F16.iter()) {
            *dst = [f16_bits_to_f32(a), f16_bits_to_f32(b)];
        }
        let mut v3_centroids = [[0.0f32; 2]; HQ_V3_CENTROID_COUNT];
        for (dst, &[a, b]) in v3_centroids.iter_mut().zip(HQ_V3_CENTROIDS_F16.iter()) {
            *dst = [f16_bits_to_f32(a), f16_bits_to_f32(b)];
        }
        let k4_shortlist = build_shortlist_128x4(&HQ_K4_CENTROIDS_F16);
        let v3_shortlist = build_shortlist_128x4(&HQ_V3_CENTROIDS_F16);
        Self {
            k4_centroids,
            v3_centroids,
            k4_shortlist,
            v3_shortlist,
        }
    }

    /// Encode one already-rotated vector `y` into `K4` indices (`head_dim / 2` bytes) and `Fp16` `s_nc`.
    pub fn encode_k4_rotated(&self, y: &[f32], codes_out: &mut [u8]) -> u16 {
        let d = y.len();
        debug_assert_eq!(codes_out.len(), d / 2);
        let norm_y_sq: f32 = y.iter().map(|&v| v * v).sum();
        let norm_y = norm_y_sq.sqrt();
        if !norm_y.is_finite() || norm_y <= HQ_NORM_EPSILON {
            codes_out.fill(0);
            return 0;
        }
        let inv_s0 = (d as f32).sqrt() / norm_y;
        let mut norm_c_sq = 0.0f32;
        for m in 0..(d / 2) {
            let cid = hq_assign_pair_shortlist(
                y[2 * m] * inv_s0,
                y[2 * m + 1] * inv_s0,
                &self.k4_centroids,
                &self.k4_shortlist,
            );
            codes_out[m] = cid;
            let [cx, cy] = self.k4_centroids[cid as usize];
            norm_c_sq += cx * cx + cy * cy;
        }
        let norm_c = norm_c_sq.sqrt();
        if norm_c <= HQ_NORM_EPSILON {
            return 0;
        }
        f32_to_f16_bits(norm_y / norm_c)
    }

    /// Decode `K4` packed bytes + `Fp16` scale into rotated coordinates `y_hat`.
    pub fn decode_k4_rotated(&self, codes: &[u8], scale_f16: u16, y_out: &mut [f32]) {
        let d = y_out.len();
        debug_assert_eq!(codes.len(), d / 2);
        let s = f16_bits_to_f32(scale_f16);
        for (m, &cid) in codes.iter().enumerate() {
            let [cx, cy] = self.k4_centroids[cid as usize];
            y_out[2 * m] = s * cx;
            y_out[2 * m + 1] = s * cy;
        }
    }

    /// Encode one already-rotated vector `y` into `V3` split-plane `4+2` bytes and `Fp16` `s_nc`.
    pub fn encode_v3_rotated(&self, y: &[f32], packed_out: &mut [u8]) -> u16 {
        let d = y.len();
        debug_assert_eq!(packed_out.len(), hq_v3_row_bytes(d));
        let norm_y_sq: f32 = y.iter().map(|&v| v * v).sum();
        let norm_y = norm_y_sq.sqrt();
        if !norm_y.is_finite() || norm_y <= HQ_NORM_EPSILON {
            packed_out.fill(0);
            return 0;
        }
        let inv_s0 = (d as f32).sqrt() / norm_y;
        let mut idx = [0u8; 128]; // max head_dim/2 = 256/2 = 128
        let mut norm_c_sq = 0.0f32;
        for m in 0..(d / 2) {
            let cid = hq_assign_pair_shortlist(
                y[2 * m] * inv_s0,
                y[2 * m + 1] * inv_s0,
                &self.v3_centroids,
                &self.v3_shortlist,
            );
            idx[m] = cid;
            let [cx, cy] = self.v3_centroids[cid as usize];
            norm_c_sq += cx * cx + cy * cy;
        }
        pack_v3_split_plane(&idx[..(d / 2)], packed_out);
        let norm_c = norm_c_sq.sqrt();
        if norm_c <= HQ_NORM_EPSILON {
            return 0;
        }
        f32_to_f16_bits(norm_y / norm_c)
    }

    /// Decode `V3` split-plane `4+2` bytes + `Fp16` scale into rotated coordinates `y_hat`.
    pub fn decode_v3_rotated(&self, packed: &[u8], scale_f16: u16, y_out: &mut [f32]) {
        let d = y_out.len();
        debug_assert_eq!(packed.len(), hq_v3_row_bytes(d));
        let mut idx = [0u8; 128];
        unpack_v3_split_plane(packed, &mut idx[..(d / 2)]);
        let s = f16_bits_to_f32(scale_f16);
        for m in 0..(d / 2) {
            let [cx, cy] = self.v3_centroids[idx[m] as usize];
            y_out[2 * m] = s * cx;
            y_out[2 * m + 1] = s * cy;
        }
    }
}

/// Immutable Metal GPU buffers for `HqK4V3` codebooks, shortlist LUTs, and per-head rotations.
///
/// Allocated once per model/pool configuration and shared across all sessions.
pub struct HqCodebookTables {
    pub num_attn_layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `256 x half2` (`1,024 B`).
    pub k4_centroids: Buffer,
    /// `64 x half2` (`256 B`).
    pub v3_centroids: Buffer,
    /// `128 x 128 x uchar4` (`65,536 B`).
    pub k4_shortlist: Buffer,
    /// `128 x 128 x uchar4` (`65,536 B`).
    pub v3_shortlist: Buffer,
    /// `[num_attn_layers, kv_heads, head_dim / 32]` packed `u32` Rademacher sign words.
    pub sign_words: Buffer,
    /// `[num_attn_layers, kv_heads, head_dim / 2]` `float2(cos, sin)` `SO(2)` `2x2` Haar pairs.
    pub haar_pairs: Buffer,
}

impl HqCodebookTables {
    /// Upload deterministic `HqK4V3` codebooks, `128x128 tau=4` shortlists, and per-head
    /// rotation tables to `device`.
    pub fn new(
        device: &Device,
        num_attn_layers: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, HqKvError> {
        if !is_supported_hq_head_dim(head_dim) {
            return Err(HqKvError::UnsupportedHeadDim(head_dim));
        }
        if num_attn_layers == 0 || kv_heads == 0 {
            return Err(HqKvError::InvalidDimensions {
                detail: format!(
                    "num_attn_layers ({num_attn_layers}) and kv_heads ({kv_heads}) must be non-zero"
                ),
            });
        }

        let mut k4_bytes = Vec::with_capacity(HQ_K4_CENTROID_COUNT * size_of::<[u16; 2]>());
        for &[a, b] in &HQ_K4_CENTROIDS_F16 {
            k4_bytes.extend_from_slice(&a.to_le_bytes());
            k4_bytes.extend_from_slice(&b.to_le_bytes());
        }
        let mut v3_bytes = Vec::with_capacity(HQ_V3_CENTROID_COUNT * size_of::<[u16; 2]>());
        for &[a, b] in &HQ_V3_CENTROIDS_F16 {
            v3_bytes.extend_from_slice(&a.to_le_bytes());
            v3_bytes.extend_from_slice(&b.to_le_bytes());
        }
        let k4_lut = build_shortlist_128x4(&HQ_K4_CENTROIDS_F16);
        let v3_lut = build_shortlist_128x4(&HQ_V3_CENTROIDS_F16);

        let sign_words_per_head = head_dim / 32;
        let haar_pairs_per_head = head_dim / 2;
        let total_heads =
            num_attn_layers
                .checked_mul(kv_heads)
                .ok_or_else(|| HqKvError::InvalidDimensions {
                    detail: "num_attn_layers * kv_heads overflow".into(),
                })?;

        let mut sign_bytes =
            Vec::with_capacity(total_heads * sign_words_per_head * size_of::<u32>());
        let mut haar_bytes =
            Vec::with_capacity(total_heads * haar_pairs_per_head * size_of::<[f32; 2]>());
        for layer in 0..num_attn_layers {
            for h in 0..kv_heads {
                for word in hq_sign_words_for_head(layer, h, head_dim) {
                    sign_bytes.extend_from_slice(&word.to_le_bytes());
                }
                for [c, s] in hq_haar_pairs_for_head(layer, h, head_dim) {
                    haar_bytes.extend_from_slice(&c.to_le_bytes());
                    haar_bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
        }

        Ok(Self {
            num_attn_layers,
            kv_heads,
            head_dim,
            k4_centroids: device.buffer_from_bytes(&k4_bytes)?,
            v3_centroids: device.buffer_from_bytes(&v3_bytes)?,
            k4_shortlist: device.buffer_from_bytes(&k4_lut)?,
            v3_shortlist: device.buffer_from_bytes(&v3_lut)?,
            sign_words: device.buffer_from_bytes(&sign_bytes)?,
            haar_pairs: device.buffer_from_bytes(&haar_bytes)?,
        })
    }
}

// ---------------------------------------------------------------------------
// 1:1 #[repr(C)] Metal Constant-Buffer Parameter Structs (size_of::<T>())
// ---------------------------------------------------------------------------

metal_params! {
    /// Constant-buffer parameters for `hq_rot_q_f32`, `hq_inv_rot_out_f32`, and
    /// `hq_inv_rot_mul_sigmoid_f32` (`nn_hq_kv.metal`).
    #[derive(Debug, PartialEq, Eq)]
    pub struct HqRotParams {
        pub rows: u32,
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub attn_layer: u32,
        pub q_row_stride: u32,
        pub gate_row_stride: u32,
        pub out_row_stride: u32,
    }
}

metal_params! {
    /// Constant-buffer parameters for `rope_k_paged_hqk4v3` and `mrope_k_paged_hqk4v3`.
    #[derive(Debug, PartialEq)]
    pub struct HqWriteKPagedParams {
        pub tokens: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub rotary_dim: u32,
        pub start_pos: u32,
        pub rotary_angle: u32,
        pub page_size: u32,
        pub attn_layer: u32,
        pub slot_bytes: u32,
        pub k_data_offset: u32,
        pub k_scale_offset: u32,
        pub k_src_row_stride: u32,
        pub k_src_col_offset: u32,
        pub rope_theta: f32,
    }
}

metal_params! {
    /// Constant-buffer parameters for `rope_k_paged_tree_hqk4v3`.
    #[derive(Debug, PartialEq)]
    pub struct HqWriteKTreePagedParams {
        pub base: HqWriteKPagedParams,
        pub depths: [u32; HQ_TREE_MAX_WIDTH],
    }
}

metal_params! {
    /// Constant-buffer parameters for `cache_write_v_paged_hqk4v3` and
    /// `cache_write_v_paged_strided_hqk4v3`.
    #[derive(Debug, PartialEq, Eq)]
    pub struct HqWriteVPagedParams {
        pub tokens: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub start_pos: u32,
        pub page_size: u32,
        pub attn_layer: u32,
        pub slot_bytes: u32,
        pub v_data_offset: u32,
        pub v_scale_offset: u32,
        pub v_src_row_stride: u32,
        pub v_src_col_offset: u32,
        pub _pad0: u32,
    }
}

metal_params! {
    /// Constant-buffer parameters for `kv_compact_tree_paged_hqk4v3`.
    #[derive(Debug, PartialEq, Eq)]
    pub struct HqCompactTreePagedParams {
        pub slot_bytes: u32,
        pub layer_stride: u32,
        pub k_data_offset0: u32,
        pub k_scale_offset0: u32,
        pub v_data_offset0: u32,
        pub v_scale_offset0: u32,
        pub page_size: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub num_layers: u32,
        pub base_pos: u32,
        pub accepted_count: u32,
        pub accepted_rows: [u32; HQ_TREE_MAX_WIDTH],
    }
}

metal_params! {
    /// Constant-buffer parameters for Metal 3.1 and Apple10 Metal 4 dense paged `HqK4V3` attention.
    #[derive(Debug, PartialEq)]
    pub struct HqAttnPagedParams {
        pub tokens: u32,
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub offset: u32,
        pub page_size: u32,
        pub attn_layer: u32,
        pub slot_bytes: u32,
        pub k_data_offset: u32,
        pub k_scale_offset: u32,
        pub v_data_offset: u32,
        pub v_scale_offset: u32,
        pub splits: u32,
        pub chunk: u32,
        pub scale: f32,
        pub _pad0: u32,
    }
}

metal_params! {
    /// Constant-buffer parameters for `attention_paged_tree_hqk4v3`.
    #[derive(Debug, PartialEq)]
    pub struct HqAttnTreePagedParams {
        pub base: HqAttnPagedParams,
        pub anc_masks: [u32; HQ_TREE_MAX_WIDTH],
    }
}

const _: () = {
    assert!(size_of::<HqRotParams>() == size_of::<[u32; 8]>());
    assert!(align_of::<HqRotParams>() == align_of::<u32>());
    assert!(size_of::<HqWriteKPagedParams>() == size_of::<[u32; 14]>());
    assert!(align_of::<HqWriteKPagedParams>() == align_of::<u32>());
    assert!(size_of::<HqWriteKTreePagedParams>() == size_of::<[u32; 46]>());
    assert!(align_of::<HqWriteKTreePagedParams>() == align_of::<u32>());
    assert!(size_of::<HqWriteVPagedParams>() == size_of::<[u32; 12]>());
    assert!(align_of::<HqWriteVPagedParams>() == align_of::<u32>());
    assert!(size_of::<HqCompactTreePagedParams>() == size_of::<[u32; 44]>());
    assert!(align_of::<HqCompactTreePagedParams>() == align_of::<u32>());
    assert!(size_of::<HqAttnPagedParams>() == size_of::<[u32; 16]>());
    assert!(align_of::<HqAttnPagedParams>() == align_of::<u32>());
    assert!(size_of::<HqAttnTreePagedParams>() == size_of::<[u32; 48]>());
    assert!(align_of::<HqAttnTreePagedParams>() == align_of::<u32>());
};

fn validate_hq_layout_and_tables(
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
) -> Result<(), GpuError> {
    if layout.format != KvFormat::HqK4V3 {
        return Err(GpuError::Encode(format!(
            "HqK4V3 dispatch requires KvFormat::HqK4V3, got {}",
            layout.format
        )));
    }
    if layout.head_dim != tables.head_dim || layout.kv_heads != tables.kv_heads {
        return Err(GpuError::Encode(format!(
            "HqCodebookTables geometry (kv_heads={}, head_dim={}) mismatches KvPoolLayout (kv_heads={}, head_dim={})",
            tables.kv_heads, tables.head_dim, layout.kv_heads, layout.head_dim
        )));
    }
    if attn_layer >= tables.num_attn_layers || attn_layer >= layout.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "HqK4V3 attn_layer {attn_layer} out of range (tables={}, layout={})",
            tables.num_attn_layers, layout.num_attn_layers
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Universal Metal 3.1+ Host Dispatch Wrappers (`nn_hq_kv.metal`)
// ---------------------------------------------------------------------------

/// Forward-rotate queries `Q_rot = R_{kv_head}(Q)` into `q_out` (may alias `q_in`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hq_rot_q_f32(
    encoder: &Encoder<'_>,
    tables: &HqCodebookTables,
    attn_layer: usize,
    rows: usize,
    num_q_heads: usize,
    q_in: &Buffer,
    q_in_offset: usize,
    q_row_stride: usize,
    q_out: &Buffer,
    q_out_offset: usize,
    out_row_stride: usize,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if num_q_heads == 0 || !num_q_heads.is_multiple_of(tables.kv_heads) {
        return Err(GpuError::Encode(format!(
            "hq_rot_q_f32 requires num_q_heads ({num_q_heads}) divisible by kv_heads ({})",
            tables.kv_heads
        )));
    }
    if attn_layer >= tables.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "hq_rot_q_f32 attn_layer {attn_layer} >= {}",
            tables.num_attn_layers
        )));
    }
    let params = HqRotParams {
        rows: rows as u32,
        num_q_heads: num_q_heads as u32,
        num_kv_heads: tables.kv_heads as u32,
        head_dim: tables.head_dim as u32,
        attn_layer: attn_layer as u32,
        q_row_stride: q_row_stride as u32,
        gate_row_stride: 0,
        out_row_stride: out_row_stride as u32,
    };
    encoder.bind_at(0, q_in, q_in_offset);
    encoder.bind_at(1, q_out, q_out_offset);
    encoder.bind(2, &tables.sign_words);
    encoder.bind(3, &tables.haar_pairs);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(HQ_ROT_Q_F32_KERNEL, rows, num_q_heads, HQ_SIMDGROUP_WIDTH)
}

/// Inverse-rotate attention outputs `O = R_{kv_head}^T(O_rot)` into `o_out` (may alias `o_in`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hq_inv_rot_out_f32(
    encoder: &Encoder<'_>,
    tables: &HqCodebookTables,
    attn_layer: usize,
    rows: usize,
    num_q_heads: usize,
    o_in: &Buffer,
    o_in_offset: usize,
    in_row_stride: usize,
    o_out: &Buffer,
    o_out_offset: usize,
    out_row_stride: usize,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if num_q_heads == 0 || !num_q_heads.is_multiple_of(tables.kv_heads) {
        return Err(GpuError::Encode(format!(
            "hq_inv_rot_out_f32 requires num_q_heads ({num_q_heads}) divisible by kv_heads ({})",
            tables.kv_heads
        )));
    }
    if attn_layer >= tables.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "hq_inv_rot_out_f32 attn_layer {attn_layer} >= {}",
            tables.num_attn_layers
        )));
    }
    let params = HqRotParams {
        rows: rows as u32,
        num_q_heads: num_q_heads as u32,
        num_kv_heads: tables.kv_heads as u32,
        head_dim: tables.head_dim as u32,
        attn_layer: attn_layer as u32,
        q_row_stride: in_row_stride as u32,
        gate_row_stride: 0,
        out_row_stride: out_row_stride as u32,
    };
    encoder.bind_at(0, o_in, o_in_offset);
    encoder.bind_at(1, o_out, o_out_offset);
    encoder.bind(2, &tables.sign_words);
    encoder.bind(3, &tables.haar_pairs);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        HQ_INV_ROT_OUT_F32_KERNEL,
        rows,
        num_q_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Fused pre-gate inverse rotation `O = R_{kv_head}^T(O_rot) * sigmoid(gate)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hq_inv_rot_mul_sigmoid_f32(
    encoder: &Encoder<'_>,
    tables: &HqCodebookTables,
    attn_layer: usize,
    rows: usize,
    num_q_heads: usize,
    o_rot: &Buffer,
    o_rot_offset: usize,
    o_rot_row_stride: usize,
    gate: &Buffer,
    gate_offset: usize,
    gate_row_stride: usize,
    o_out: &Buffer,
    o_out_offset: usize,
    out_row_stride: usize,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if num_q_heads == 0 || !num_q_heads.is_multiple_of(tables.kv_heads) {
        return Err(GpuError::Encode(format!(
            "hq_inv_rot_mul_sigmoid_f32 requires num_q_heads ({num_q_heads}) divisible by kv_heads ({})",
            tables.kv_heads
        )));
    }
    if attn_layer >= tables.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "hq_inv_rot_mul_sigmoid_f32 attn_layer {attn_layer} >= {}",
            tables.num_attn_layers
        )));
    }
    let params = HqRotParams {
        rows: rows as u32,
        num_q_heads: num_q_heads as u32,
        num_kv_heads: tables.kv_heads as u32,
        head_dim: tables.head_dim as u32,
        attn_layer: attn_layer as u32,
        q_row_stride: o_rot_row_stride as u32,
        gate_row_stride: gate_row_stride as u32,
        out_row_stride: out_row_stride as u32,
    };
    encoder.bind_at(0, o_rot, o_rot_offset);
    encoder.bind_at(1, gate, gate_offset);
    encoder.bind_at(2, o_out, o_out_offset);
    encoder.bind(3, &tables.sign_words);
    encoder.bind(4, &tables.haar_pairs);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        HQ_INV_ROT_MUL_SIGMOID_F32_KERNEL,
        rows,
        num_q_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Fused scalar RoPE + `Full-H_d + SO(2) 2x2 Haar` + `K4` encode into paged `HqK4V3` pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_k_paged_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    k_input: &Buffer,
    k_source_offset: usize,
    k_src_row_stride: usize,
    k_src_col_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    rotary_dim: usize,
    rotary_angle: usize,
    theta_base: f32,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if tokens == 0 {
        return Ok(());
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let abort_buf = if let Some(af) = abort_flag {
        if af.len() < size_of::<u32>() {
            return Err(GpuError::Encode(format!(
                "rope_k_paged_hqk4v3 abort_flag buffer too small ({} < 4 bytes)",
                af.len()
            )));
        }
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = HqWriteKPagedParams {
        tokens: tokens as u32,
        num_kv_heads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        rotary_dim: rotary_dim as u32,
        start_pos: token_base as u32,
        rotary_angle: rotary_angle as u32,
        page_size: layout.page_size as u32,
        attn_layer: attn_layer as u32,
        slot_bytes: layout.slot_bytes() as u32,
        k_data_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        k_src_row_stride: k_src_row_stride as u32,
        k_src_col_offset: k_src_col_offset as u32,
        rope_theta: theta_base,
    };
    encoder.bind_at(0, k_input, k_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.k4_shortlist);
    encoder.bind(5, &tables.sign_words);
    encoder.bind(6, &tables.haar_pairs);
    encoder.set_bytes(7, params.as_bytes());
    encoder.bind(8, abort_buf);
    encoder.dispatch_threadgroups(
        ROPE_K_PAGED_HQK4V3_KERNEL,
        tokens,
        layout.kv_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Fused M-RoPE + `Full-H_d + SO(2) 2x2 Haar` + `K4` encode into paged `HqK4V3` pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_mrope_k_paged_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    k_input: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    rotary_dim: usize,
    theta_base: f32,
) -> Result<(), GpuError> {
    if tokens == 0 {
        return Ok(());
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let params = HqWriteKPagedParams {
        tokens: tokens as u32,
        num_kv_heads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        rotary_dim: rotary_dim as u32,
        start_pos: token_base as u32,
        rotary_angle: token_base as u32,
        page_size: layout.page_size as u32,
        attn_layer: attn_layer as u32,
        slot_bytes: layout.slot_bytes() as u32,
        k_data_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        k_src_row_stride: (layout.kv_heads * layout.head_dim) as u32,
        k_src_col_offset: 0,
        rope_theta: theta_base,
    };
    encoder.bind(0, k_input);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, pool);
    encoder.bind(4, page_table);
    encoder.bind(5, &tables.k4_centroids);
    encoder.bind(6, &tables.k4_shortlist);
    encoder.bind(7, &tables.sign_words);
    encoder.bind(8, &tables.haar_pairs);
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(
        MROPE_K_PAGED_HQK4V3_KERNEL,
        tokens,
        layout.kv_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Fused tree RoPE + `Full-H_d + SO(2) 2x2 Haar` + `K4` encode into paged `HqK4V3` pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_k_paged_tree_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    k_input: &Buffer,
    k_source_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    token_base: usize,
    rotary_dim: usize,
    rotary_angle: usize,
    theta_base: f32,
    depths: &[u32],
) -> Result<(), GpuError> {
    let tokens = depths.len();
    if tokens == 0 {
        return Ok(());
    }
    if tokens > HQ_TREE_MAX_WIDTH {
        return Err(GpuError::Encode(format!(
            "rope_k_paged_tree_hqk4v3 width {tokens} exceeds {HQ_TREE_MAX_WIDTH}"
        )));
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let mut depth_arr = [0u32; HQ_TREE_MAX_WIDTH];
    depth_arr[..tokens].copy_from_slice(depths);
    let params = HqWriteKTreePagedParams {
        base: HqWriteKPagedParams {
            tokens: tokens as u32,
            num_kv_heads: layout.kv_heads as u32,
            head_dim: layout.head_dim as u32,
            rotary_dim: rotary_dim as u32,
            start_pos: token_base as u32,
            rotary_angle: rotary_angle as u32,
            page_size: layout.page_size as u32,
            attn_layer: attn_layer as u32,
            slot_bytes: layout.slot_bytes() as u32,
            k_data_offset: layout.k_offset(attn_layer),
            k_scale_offset: layout.k_scale_offset(attn_layer),
            k_src_row_stride: (layout.kv_heads * layout.head_dim) as u32,
            k_src_col_offset: 0,
            rope_theta: theta_base,
        },
        depths: depth_arr,
    };
    encoder.bind_at(0, k_input, k_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.k4_shortlist);
    encoder.bind(5, &tables.sign_words);
    encoder.bind(6, &tables.haar_pairs);
    encoder.set_inline_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        ROPE_K_PAGED_TREE_HQK4V3_KERNEL,
        tokens,
        layout.kv_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Fused `Full-H_d + SO(2) 2x2 Haar` + `V3` split-plane `4+2` encode into paged `HqK4V3` pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_cache_write_v_paged_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    v_input: &Buffer,
    v_source_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
) -> Result<(), GpuError> {
    if tokens == 0 {
        return Ok(());
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let params = HqWriteVPagedParams {
        tokens: tokens as u32,
        num_kv_heads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        start_pos: token_base as u32,
        page_size: layout.page_size as u32,
        attn_layer: attn_layer as u32,
        slot_bytes: layout.slot_bytes() as u32,
        v_data_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        v_src_row_stride: (layout.kv_heads * layout.head_dim) as u32,
        v_src_col_offset: 0,
        _pad0: 0,
    };
    encoder.bind_at(0, v_input, v_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.v3_centroids);
    encoder.bind(4, &tables.v3_shortlist);
    encoder.bind(5, &tables.sign_words);
    encoder.bind(6, &tables.haar_pairs);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        CACHE_WRITE_V_PAGED_HQK4V3_KERNEL,
        tokens,
        layout.kv_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Strided, abort-predicated `V3` paged write into `HqK4V3` pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_cache_write_v_paged_strided_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    v_input: &Buffer,
    v_source_offset: usize,
    v_src_row_stride: usize,
    v_src_col_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if tokens == 0 {
        return Ok(());
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let abort_buf = if let Some(af) = abort_flag {
        if af.len() < size_of::<u32>() {
            return Err(GpuError::Encode(format!(
                "cache_write_v_paged_strided_hqk4v3 abort_flag buffer too small ({} < 4 bytes)",
                af.len()
            )));
        }
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = HqWriteVPagedParams {
        tokens: tokens as u32,
        num_kv_heads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        start_pos: token_base as u32,
        page_size: layout.page_size as u32,
        attn_layer: attn_layer as u32,
        slot_bytes: layout.slot_bytes() as u32,
        v_data_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        v_src_row_stride: v_src_row_stride as u32,
        v_src_col_offset: v_src_col_offset as u32,
        _pad0: 0,
    };
    encoder.bind_at(0, v_input, v_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.v3_centroids);
    encoder.bind(4, &tables.v3_shortlist);
    encoder.bind(5, &tables.sign_words);
    encoder.bind(6, &tables.haar_pairs);
    encoder.set_bytes(7, params.as_bytes());
    encoder.bind(8, abort_buf);
    encoder.dispatch_threadgroups(
        CACHE_WRITE_V_PAGED_STRIDED_HQK4V3_KERNEL,
        tokens,
        layout.kv_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Compact accepted speculative tree slots across all attention layers in an `HqK4V3` page pool.
pub fn encode_kv_compact_tree_paged_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    pool: &Buffer,
    page_table: &Buffer,
    base_pos: usize,
    accepted_rows: &[usize],
) -> Result<(), GpuError> {
    if layout.format != KvFormat::HqK4V3 {
        return Err(GpuError::Encode(format!(
            "kv_compact_tree_paged_hqk4v3 requires KvFormat::HqK4V3, got {}",
            layout.format
        )));
    }
    if accepted_rows.is_empty() || layout.num_attn_layers == 0 {
        return Ok(());
    }
    if accepted_rows.len() > HQ_TREE_MAX_WIDTH {
        return Err(GpuError::Encode(format!(
            "kv_compact_tree_paged_hqk4v3 accepted_rows ({}) exceeds {HQ_TREE_MAX_WIDTH}",
            accepted_rows.len()
        )));
    }
    if accepted_rows[0] != 0 || !accepted_rows.windows(2).all(|w| w[0] < w[1]) {
        return Err(GpuError::Encode(
            "kv_compact_tree_paged_hqk4v3 accepted_rows must start at 0 and be strictly ascending"
                .into(),
        ));
    }
    if accepted_rows.len() <= 1 {
        return Ok(());
    }
    let mut rows = [0u32; HQ_TREE_MAX_WIDTH];
    for (dst, &src) in rows.iter_mut().zip(accepted_rows.iter()) {
        *dst = src as u32;
    }
    let layer_stride = if layout.num_attn_layers > 1 {
        layout.k_offset(1) - layout.k_offset(0)
    } else {
        0
    };
    let params = HqCompactTreePagedParams {
        slot_bytes: layout.slot_bytes() as u32,
        layer_stride,
        k_data_offset0: layout.k_offset(0),
        k_scale_offset0: layout.k_scale_offset(0),
        v_data_offset0: layout.v_offset(0),
        v_scale_offset0: layout.v_scale_offset(0),
        page_size: layout.page_size as u32,
        num_kv_heads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        num_layers: layout.num_attn_layers as u32,
        base_pos: base_pos as u32,
        accepted_count: accepted_rows.len() as u32,
        accepted_rows: rows,
    };
    encoder.bind(0, pool);
    encoder.bind(1, page_table);
    encoder.set_inline_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(
        KV_COMPACT_TREE_PAGED_HQK4V3_KERNEL,
        layout.kv_heads,
        layout.num_attn_layers,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Universal Metal 3.1 dense paged causal `HqK4V3` attention (`q` and `out` in rotated space).
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_paged_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    tokens: usize,
    num_q_heads: usize,
    offset: usize,
    scale: f32,
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    out_rot: &Buffer,
    out_rot_offset: usize,
) -> Result<(), GpuError> {
    if tokens == 0 {
        return Ok(());
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let params = HqAttnPagedParams {
        tokens: tokens as u32,
        num_q_heads: num_q_heads as u32,
        num_kv_heads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        offset: offset as u32,
        page_size: layout.page_size as u32,
        attn_layer: attn_layer as u32,
        slot_bytes: layout.slot_bytes() as u32,
        k_data_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_data_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        splits: 1,
        chunk: 0,
        scale,
        _pad0: 0,
    };
    encoder.bind_at(0, q_rot, q_rot_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.v3_centroids);
    encoder.bind_at(5, out_rot, out_rot_offset);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTENTION_PAGED_HQK4V3_KERNEL,
        tokens,
        num_q_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Universal Metal 3.1 Split-KV online-softmax paged causal `HqK4V3` attention
/// (outputs `partial` & `meta` directly compatible with `attention_combine`).
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_split_online_paged_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    tokens: usize,
    num_q_heads: usize,
    offset: usize,
    splits: usize,
    scale: f32,
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || splits == 0 {
        return Ok(());
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let visible = offset + tokens;
    let chunk = visible.div_ceil(splits).max(1);
    let params = HqAttnPagedParams {
        tokens: tokens as u32,
        num_q_heads: num_q_heads as u32,
        num_kv_heads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        offset: offset as u32,
        page_size: layout.page_size as u32,
        attn_layer: attn_layer as u32,
        slot_bytes: layout.slot_bytes() as u32,
        k_data_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_data_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        splits: splits as u32,
        chunk: chunk as u32,
        scale,
        _pad0: 0,
    };
    encoder.bind_at(0, q_rot, q_rot_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.v3_centroids);
    encoder.bind(5, partial);
    encoder.bind(6, meta);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTENTION_SPLIT_ONLINE_PAGED_HQK4V3_KERNEL,
        splits,
        tokens * num_q_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}

/// Universal Metal 3.1 dense paged speculative-tree `HqK4V3` attention.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_paged_tree_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    num_q_heads: usize,
    offset: usize,
    scale: f32,
    anc_masks: &[u32],
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    out_rot: &Buffer,
    out_rot_offset: usize,
) -> Result<(), GpuError> {
    let tokens = anc_masks.len();
    if tokens == 0 {
        return Ok(());
    }
    if tokens > HQ_TREE_MAX_WIDTH {
        return Err(GpuError::Encode(format!(
            "attention_paged_tree_hqk4v3 width {tokens} exceeds {HQ_TREE_MAX_WIDTH}"
        )));
    }
    validate_hq_layout_and_tables(layout, tables, attn_layer)?;
    let mut masks = [0u32; HQ_TREE_MAX_WIDTH];
    masks[..tokens].copy_from_slice(anc_masks);
    let params = HqAttnTreePagedParams {
        base: HqAttnPagedParams {
            tokens: tokens as u32,
            num_q_heads: num_q_heads as u32,
            num_kv_heads: layout.kv_heads as u32,
            head_dim: layout.head_dim as u32,
            offset: offset as u32,
            page_size: layout.page_size as u32,
            attn_layer: attn_layer as u32,
            slot_bytes: layout.slot_bytes() as u32,
            k_data_offset: layout.k_offset(attn_layer),
            k_scale_offset: layout.k_scale_offset(attn_layer),
            v_data_offset: layout.v_offset(attn_layer),
            v_scale_offset: layout.v_scale_offset(attn_layer),
            splits: 1,
            chunk: 0,
            scale,
            _pad0: 0,
        },
        anc_masks: masks,
    };
    encoder.bind_at(0, q_rot, q_rot_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.v3_centroids);
    encoder.bind_at(5, out_rot, out_rot_offset);
    encoder.set_inline_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTENTION_PAGED_TREE_HQK4V3_KERNEL,
        tokens,
        num_q_heads,
        HQ_SIMDGROUP_WIDTH,
    )
}
