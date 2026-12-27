//! Model-agnostic host dispatch wrappers and shape validators for Absorbed
//! Multi-Head Latent Attention (MLA) and trailing interleaved-pair RoPE / 3D
//! MRoPE (`nn_mla.metal` and `nn_mla_tensor.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{Buffer, Encoder, GpuError, Q4_GROUP};

/// Library stem for universal Absorbed MLA kernels (`genie.metallib`).
pub const MLA_KERNEL_STEM: &str = "nn_mla";

/// Library stem for Apple10+ Metal 4 `matmul2d` MLA kernels (`genie-tensor.metallib`).
pub const MLA_TENSOR_KERNEL_STEM: &str = "nn_mla_tensor";

/// Canonical `mrope_section` `[t, h, w]` for 64-dim trailing interleaved 3D MRoPE (`32` pairs).
pub const DEFAULT_TRAILING_MROPE_SECTION_64: [u32; 3] = [12, 10, 10];

/// Maximum speculative verification tree nodes supported by `MlaTreeSpec`.
pub const MAX_MLA_TREE_NODES: usize = 8;

/// Fast-path `kv_lora` dimension for `BM = 16 x BN = 64` Flash-MLA / Tensor-MLA.
pub const MLA_FAST_KV_LORA: usize = 512;

/// Fast-path `qk_rope` dimension for `BM = 16 x BN = 64` Flash-MLA / Tensor-MLA.
pub const MLA_FAST_QK_ROPE: usize = 64;

/// Fast-path compressed KV row width (`512 + 64 = 576` FP16 elements).
pub const MLA_FAST_KV_ROW: usize = MLA_FAST_KV_LORA + MLA_FAST_QK_ROPE;

/// Per-split float stride in Split-K attention workspace (`{m, l, acc[512]}`).
pub const MLA_SPLITK_FLOAT_STRIDE: usize = MLA_FAST_KV_LORA + 2;

pub const ROPE_TRAILING_INTERLEAVED_F32_KERNEL: &str = "rope_trailing_interleaved_f32";
pub const ROPE_TRAILING_INTERLEAVED_F16_KERNEL: &str = "rope_trailing_interleaved_f16";
pub const MROPE_TRAILING_INTERLEAVED_F32_KERNEL: &str = "mrope_trailing_interleaved_f32";
pub const MROPE_TRAILING_INTERLEAVED_F16_KERNEL: &str = "mrope_trailing_interleaved_f16";

pub const ROPE_TRAILING_YARN_F32_KERNEL: &str = "rope_trailing_yarn_f32";
pub const ROPE_TRAILING_YARN_F16_KERNEL: &str = "rope_trailing_yarn_f16";
pub const KV_COMPRESS_GATED_POOL2_F32_KERNEL: &str = "kv_compress_gated_pool2_f32";
pub const KV_COMPRESS_GATED_POOL2_F16_KERNEL: &str = "kv_compress_gated_pool2_f16";
pub const KV_COMPRESS_SAVE_CARRY_F32_KERNEL: &str = "kv_compress_save_carry_f32";
pub const HYBRID_KV_ATTN_F16_KERNEL: &str = "hybrid_kv_attn_f16";
pub const HYBRID_KV_ATTN_F32_KERNEL: &str = "hybrid_kv_attn_f32";
pub const GROUPED_LINEAR_F32_KERNEL: &str = "grouped_linear_f32_f32";
pub const GROUPED_LINEAR_F16_KERNEL: &str = "grouped_linear_f16_f32";
pub const GROUPED_LINEAR_BF16_KERNEL: &str = "grouped_linear_bf16_f32";
pub const TRANSPOSE_TGD_TO_GTD_F32_KERNEL: &str = "transpose_tgd_to_gtd_f32";
pub const TRANSPOSE_GTD_TO_TGD_F32_KERNEL: &str = "transpose_gtd_to_tgd_f32";

/// Maximum `head_dim` supported by [`encode_hybrid_kv_attn`].
pub const MAX_HYBRID_KV_HEAD_DIM: usize = 512;

/// Maximum `head_dim` supported by [`encode_kv_compress_gated_pool2`].
pub const MAX_KV_COMPRESS_HEAD_DIM: usize = 1024;

pub const MLA_WRITE_KV_KERNEL: &str = "mla_write_kv_f16";
pub const MLA_WRITE_KV_TREE_KERNEL: &str = "mla_write_kv_tree_f16";
pub const MLA_WRITE_KV_MROPE_KERNEL: &str = "mla_write_kv_mrope_f16";
pub const MLA_COMPACT_KV_TREE_KERNEL: &str = "mla_compact_kv_tree_f16";

pub const MLA_ROPE_Q_TREE_KERNEL: &str = "mla_rope_q_tree_f16";
pub const MLA_ROPE_Q_MROPE_KERNEL: &str = "mla_rope_q_mrope_f16";

pub const MLA_PREP_Q_Q8_DECODE_KERNEL: &str = "mla_prep_q_q8_decode";
pub const MLA_PREP_Q_Q4_DECODE_KERNEL: &str = "mla_prep_q_q4_decode";
pub const MLA_PREP_Q_BF16_DECODE_KERNEL: &str = "mla_prep_q_bf16_decode";
pub const MLA_PREP_Q_Q8_MMA_KERNEL: &str = "mla_prep_q_q8_mma";
pub const MLA_PREP_Q_Q4_MMA_KERNEL: &str = "mla_prep_q_q4_mma";
pub const MLA_PREP_Q_BF16_MMA_KERNEL: &str = "mla_prep_q_bf16_mma";

pub const MLA_ATTEND_FLASH_BM16_KERNEL: &str = "mla_attend_flash_bm16_f16";
pub const MLA_ATTEND_FLASH_BM16_TREE_KERNEL: &str = "mla_attend_flash_bm16_tree_f16";
pub const MLA_ATTEND_FLASH_BM16_SPLITK_PART_KERNEL: &str = "mla_attend_flash_bm16_splitk_part_f16";
pub const MLA_ATTEND_FLASH_BM16_SPLITK_PART_TREE_KERNEL: &str =
    "mla_attend_flash_bm16_splitk_part_tree_f16";
pub const MLA_ATTEND_SPLITK_REDUCE_KERNEL: &str = "mla_attend_splitk_reduce_f16";
pub const MLA_ATTEND_GENERIC_KERNEL: &str = "mla_attend_generic_f16";

pub const MLA_VUP_GATE_Q8_DECODE_KERNEL: &str = "mla_vup_gate_q8_decode";
pub const MLA_VUP_GATE_Q4_DECODE_KERNEL: &str = "mla_vup_gate_q4_decode";
pub const MLA_VUP_GATE_BF16_DECODE_KERNEL: &str = "mla_vup_gate_bf16_decode";
pub const MLA_VUP_GATE_Q8_MMA_KERNEL: &str = "mla_vup_gate_q8_mma";
pub const MLA_VUP_GATE_Q4_MMA_KERNEL: &str = "mla_vup_gate_q4_mma";
pub const MLA_VUP_GATE_BF16_MMA_KERNEL: &str = "mla_vup_gate_bf16_mma";

pub const MLA_ATTEND_TENSOR_KERNEL: &str = "mla_attend_tensor_f16";
pub const MLA_ATTEND_TENSOR_TREE_KERNEL: &str = "mla_attend_tensor_tree_f16";
pub const MLA_ATTEND_TENSOR_SPLITK_PART_KERNEL: &str = "mla_attend_tensor_splitk_part_f16";
pub const MLA_ATTEND_TENSOR_SPLITK_PART_TREE_KERNEL: &str =
    "mla_attend_tensor_splitk_part_tree_f16";

pub const MLA_PREP_Q_Q8_TENSOR_KERNEL: &str = "mla_prep_q_q8_tensor";
pub const MLA_PREP_Q_Q4_TENSOR_KERNEL: &str = "mla_prep_q_q4_tensor";
pub const MLA_PREP_Q_BF16_TENSOR_KERNEL: &str = "mla_prep_q_bf16_tensor";

pub const MLA_VUP_GATE_Q8_TENSOR_KERNEL: &str = "mla_vup_gate_q8_tensor";
pub const MLA_VUP_GATE_Q4_TENSOR_KERNEL: &str = "mla_vup_gate_q4_tensor";
pub const MLA_VUP_GATE_BF16_TENSOR_KERNEL: &str = "mla_vup_gate_bf16_tensor";

/// Universal MLA entry points compiled into `genie.metallib` (`nn_mla.metal`).
pub const MLA_KERNELS: &[&str] = &[
    ROPE_TRAILING_INTERLEAVED_F32_KERNEL,
    ROPE_TRAILING_INTERLEAVED_F16_KERNEL,
    MROPE_TRAILING_INTERLEAVED_F32_KERNEL,
    MROPE_TRAILING_INTERLEAVED_F16_KERNEL,
    MLA_WRITE_KV_KERNEL,
    MLA_WRITE_KV_TREE_KERNEL,
    MLA_WRITE_KV_MROPE_KERNEL,
    MLA_COMPACT_KV_TREE_KERNEL,
    MLA_ROPE_Q_TREE_KERNEL,
    MLA_ROPE_Q_MROPE_KERNEL,
    MLA_PREP_Q_Q8_DECODE_KERNEL,
    MLA_PREP_Q_Q4_DECODE_KERNEL,
    MLA_PREP_Q_BF16_DECODE_KERNEL,
    MLA_PREP_Q_Q8_MMA_KERNEL,
    MLA_PREP_Q_Q4_MMA_KERNEL,
    MLA_PREP_Q_BF16_MMA_KERNEL,
    MLA_ATTEND_FLASH_BM16_KERNEL,
    MLA_ATTEND_FLASH_BM16_TREE_KERNEL,
    MLA_ATTEND_FLASH_BM16_SPLITK_PART_KERNEL,
    MLA_ATTEND_FLASH_BM16_SPLITK_PART_TREE_KERNEL,
    MLA_ATTEND_SPLITK_REDUCE_KERNEL,
    MLA_ATTEND_GENERIC_KERNEL,
    MLA_VUP_GATE_Q8_DECODE_KERNEL,
    MLA_VUP_GATE_Q4_DECODE_KERNEL,
    MLA_VUP_GATE_BF16_DECODE_KERNEL,
    MLA_VUP_GATE_Q8_MMA_KERNEL,
    MLA_VUP_GATE_Q4_MMA_KERNEL,
    MLA_VUP_GATE_BF16_MMA_KERNEL,
    ROPE_TRAILING_YARN_F32_KERNEL,
    ROPE_TRAILING_YARN_F16_KERNEL,
    KV_COMPRESS_GATED_POOL2_F32_KERNEL,
    KV_COMPRESS_GATED_POOL2_F16_KERNEL,
    KV_COMPRESS_SAVE_CARRY_F32_KERNEL,
    HYBRID_KV_ATTN_F16_KERNEL,
    HYBRID_KV_ATTN_F32_KERNEL,
    GROUPED_LINEAR_F32_KERNEL,
    GROUPED_LINEAR_F16_KERNEL,
    GROUPED_LINEAR_BF16_KERNEL,
    TRANSPOSE_TGD_TO_GTD_F32_KERNEL,
    TRANSPOSE_GTD_TO_TGD_F32_KERNEL,
];

/// Hybrid SWA + compressed KV + YaRN RoPE + grouped linear entry points in `nn_mla.metal`.
pub const HYBRID_KV_MLA_KERNELS: &[&str] = &[
    ROPE_TRAILING_YARN_F32_KERNEL,
    ROPE_TRAILING_YARN_F16_KERNEL,
    KV_COMPRESS_GATED_POOL2_F32_KERNEL,
    KV_COMPRESS_GATED_POOL2_F16_KERNEL,
    KV_COMPRESS_SAVE_CARRY_F32_KERNEL,
    HYBRID_KV_ATTN_F16_KERNEL,
    HYBRID_KV_ATTN_F32_KERNEL,
    GROUPED_LINEAR_F32_KERNEL,
    GROUPED_LINEAR_F16_KERNEL,
    GROUPED_LINEAR_BF16_KERNEL,
    TRANSPOSE_TGD_TO_GTD_F32_KERNEL,
    TRANSPOSE_GTD_TO_TGD_F32_KERNEL,
];

/// Apple10+ Metal 4 `matmul2d` MLA entry points compiled into `genie-tensor.metallib`
/// (`nn_mla_tensor.metal`).
pub const MLA_TENSOR_KERNELS: &[&str] = &[
    MLA_ATTEND_TENSOR_KERNEL,
    MLA_ATTEND_TENSOR_TREE_KERNEL,
    MLA_ATTEND_TENSOR_SPLITK_PART_KERNEL,
    MLA_ATTEND_TENSOR_SPLITK_PART_TREE_KERNEL,
    MLA_PREP_Q_Q8_TENSOR_KERNEL,
    MLA_PREP_Q_Q4_TENSOR_KERNEL,
    MLA_PREP_Q_BF16_TENSOR_KERNEL,
    MLA_VUP_GATE_Q8_TENSOR_KERNEL,
    MLA_VUP_GATE_Q4_TENSOR_KERNEL,
    MLA_VUP_GATE_BF16_TENSOR_KERNEL,
];

/// Collect all MLA kernels (universal + optional Apple10+ tensor kernels) for [`super::Device::open`].
pub fn required_mla_kernels() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(MLA_KERNELS.len() + MLA_TENSOR_KERNELS.len());
    out.extend_from_slice(MLA_KERNELS);
    out.extend_from_slice(MLA_TENSOR_KERNELS);
    out
}

/// Execution backend selection for MLA projections and Flash-MLA attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MlaBackend {
    /// Route to Apple10+ Metal 4 `matmul2d` when supported by the device, else universal MMA.
    #[default]
    Auto,
    /// Force universal `nn_mla.metal` (`simdgroup_half8x8` / decode) even on Apple10+.
    UniversalMma,
    /// Require Apple10+ Metal 4 `nn_mla_tensor.metal` (`matmul2d`), returning an error if absent.
    TensorOps,
}

/// Build the per-pair 3D `(t, h, w)` axis selector of length `rotary_dim / 2`
/// matching MLX's interleaved multi-axis rotary layout.
///
/// Axis `0` (`t`) is the default; axis `1` (`h`) claims indices `1, 4, 7, ...`
/// up to `min(mrope_section[1] * 3, freq_dim)` and axis `2` (`w`) claims indices
/// `2, 5, 8, ...` up to `min(mrope_section[2] * 3, freq_dim)`.
pub fn build_interleaved_mrope_selector(
    mrope_section: [u32; 3],
    rotary_dim: usize,
) -> Result<Vec<u8>, GpuError> {
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "trailing MRoPE requires a non-zero even rotary_dim, got {rotary_dim}"
        )));
    }
    let freq_dim = rotary_dim / 2;
    let sum =
        u64::from(mrope_section[0]) + u64::from(mrope_section[1]) + u64::from(mrope_section[2]);
    if sum != freq_dim as u64 {
        return Err(GpuError::Encode(format!(
            "mrope_section {mrope_section:?} sums to {sum}, expected rotary_dim / 2 = {freq_dim}"
        )));
    }
    let mut selector = vec![0u8; freq_dim];
    for (axis, count) in [(1u8, mrope_section[1]), (2u8, mrope_section[2])] {
        let bound = (count as usize)
            .checked_mul(3)
            .ok_or_else(|| GpuError::Encode("mrope_section overflow".to_owned()))?
            .min(freq_dim);
        let mut idx = axis as usize;
        while idx < bound {
            selector[idx] = axis;
            idx += 3;
        }
    }
    let mut realized = [0u32; 3];
    for &axis in &selector {
        realized[axis as usize] += 1;
    }
    if realized != mrope_section {
        return Err(GpuError::Encode(format!(
            "mrope_section {mrope_section:?} is unrealizable on freq_dim {freq_dim} (got {realized:?})"
        )));
    }
    Ok(selector)
}

metal_params! {
    /// Validated speculative Tree-8 topology descriptor (`1..=8` nodes).
    ///
    /// Mirrors `struct MlaTreeParams` in `crates/metal/kernels/nn_mla.metal` and
    /// `crates/metal/kernels/nn_mla_tensor.metal` (and `struct DsaTreeParams` in
    /// `crates/metal/kernels/nn_dsa_indexer.metal`).
    pub(crate) struct MlaTreeParams {
        num_nodes: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
        depth: [u8; MAX_MLA_TREE_NODES],
        ancestors: [[u8; MAX_MLA_TREE_NODES]; MAX_MLA_TREE_NODES],
    }
}

impl MlaTreeParams {
    const fn empty() -> Self {
        Self {
            num_nodes: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            depth: [0u8; MAX_MLA_TREE_NODES],
            ancestors: [[0u8; MAX_MLA_TREE_NODES]; MAX_MLA_TREE_NODES],
        }
    }
}

metal_params! {
    /// Mirrors `struct TrailingRopeParams` in `crates/metal/kernels/nn_mla.metal`.
    struct TrailingRopeParams {
        tokens: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos_offset: u32,
        theta: f32,
        head_stride: u32,
        token_stride: u32,
    }
}

metal_params! {
    /// Mirrors `struct MlaWriteKvParams` in `crates/metal/kernels/nn_mla.metal`.
    struct MlaWriteKvParams {
        tokens: u32,
        kv_lora: u32,
        qk_rope: u32,
        p0: u32,
        ring_capacity: u32,
        input_stride: u32,
        pos_row_offset: u32,
        theta: f32,
        eps: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct MlaCompactKvParams` in `crates/metal/kernels/nn_mla.metal`.
    struct MlaCompactKvParams {
        p0: u32,
        ring_capacity: u32,
        kv_row_dim: u32,
        accepted_len: u32,
        accepted_nodes: [u32; MAX_MLA_TREE_NODES],
    }
}

metal_params! {
    /// Mirrors `struct MlaPrepQParams` in `crates/metal/kernels/nn_mla.metal` and
    /// `crates/metal/kernels/nn_mla_tensor.metal`.
    struct MlaPrepQParams {
        tokens: u32,
        num_heads: u32,
        kv_lora: u32,
        qk_nope: u32,
        qk_rope: u32,
        p0: u32,
        q_nope_head_stride: u32,
        q_nope_token_stride: u32,
        q_pe_head_stride: u32,
        q_pe_token_stride: u32,
        pos_row_offset: u32,
        skip_rope: u32,
        theta: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct MlaAttendParams` in `crates/metal/kernels/nn_mla.metal` and
    /// `crates/metal/kernels/nn_mla_tensor.metal`.
    struct MlaAttendParams {
        tokens: u32,
        num_heads: u32,
        kv_lora: u32,
        qk_rope: u32,
        p0: u32,
        mode: u32,
        window_size: u32,
        ring_capacity: u32,
        max_keys: u32,
        cache_slots: u32,
        num_splits: u32,
        scale: f32,
    }
}

metal_params! {
    /// Mirrors `struct MlaVupGateParams` in `crates/metal/kernels/nn_mla.metal` and
    /// `crates/metal/kernels/nn_mla_tensor.metal`.
    struct MlaVupGateParams {
        tokens: u32,
        num_heads: u32,
        kv_lora: u32,
        v_head_dim: u32,
        gate_token_stride: u32,
        out_token_stride: u32,
        pad0: u32,
        pad1: u32,
    }
}

const _: () = {
    assert!(size_of::<MlaTreeParams>() == 88);
    assert!(size_of::<TrailingRopeParams>() == 32);
    assert!(size_of::<MlaWriteKvParams>() == 48);
    assert!(size_of::<MlaCompactKvParams>() == 48);
    assert!(size_of::<MlaPrepQParams>() == 64);
    assert!(size_of::<MlaAttendParams>() == 48);
    assert!(size_of::<MlaVupGateParams>() == 32);
};

/// Node `t` sits at logical position `p0 + depth[t]` and sees committed prefix
/// positions `< p0` plus its root-to-self ancestor chain
/// `p0 + ancestors[t][0..=depth[t]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaTreeSpec {
    num_nodes: usize,
    depth: [u8; MAX_MLA_TREE_NODES],
    ancestors: [[u8; MAX_MLA_TREE_NODES]; MAX_MLA_TREE_NODES],
}

impl MlaTreeSpec {
    /// Construct and validate a tree descriptor from parent indices (`-1` for root `0`,
    /// `0 <= parents[t] < t` for `t >= 1`).
    pub fn from_parents(parents: &[i8]) -> Result<Self, GpuError> {
        if parents.is_empty() || parents.len() > MAX_MLA_TREE_NODES {
            return Err(GpuError::Encode(format!(
                "MlaTreeSpec requires 1..={MAX_MLA_TREE_NODES} nodes, got {}",
                parents.len()
            )));
        }
        if parents[0] != -1 {
            return Err(GpuError::Encode(format!(
                "MlaTreeSpec root node 0 must have parent -1, got {}",
                parents[0]
            )));
        }
        let mut depth = [0u8; MAX_MLA_TREE_NODES];
        let mut ancestors = [[0u8; MAX_MLA_TREE_NODES]; MAX_MLA_TREE_NODES];
        ancestors[0][0] = 0;

        for t in 1..parents.len() {
            let p = parents[t];
            if p < 0 || (p as usize) >= t {
                return Err(GpuError::Encode(format!(
                    "MlaTreeSpec node {t} parent {p} must satisfy 0 <= parent < {t}"
                )));
            }
            let pu = p as usize;
            let d = depth[pu] as usize + 1;
            if d >= MAX_MLA_TREE_NODES {
                return Err(GpuError::Encode(format!(
                    "MlaTreeSpec node {t} depth {d} exceeds max {}",
                    MAX_MLA_TREE_NODES - 1
                )));
            }
            depth[t] = d as u8;
            let parent_ancestors = ancestors[pu];
            ancestors[t][..d].copy_from_slice(&parent_ancestors[..d]);
            ancestors[t][d] = t as u8;
        }
        Ok(Self {
            num_nodes: parents.len(),
            depth,
            ancestors,
        })
    }

    /// Number of candidate tree nodes (`1..=8`).
    pub const fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Per-node logical depth (`0..num_nodes`).
    pub const fn depths(&self) -> &[u8; MAX_MLA_TREE_NODES] {
        &self.depth
    }

    /// Maximum depth across all active nodes in this tree.
    pub fn max_depth(&self) -> usize {
        self.depth[..self.num_nodes]
            .iter()
            .copied()
            .max()
            .unwrap_or(0) as usize
    }

    /// Ancestor node index at `step` (`0 <= step <= depth[node]`).
    pub const fn ancestor(&self, node: usize, step: usize) -> u8 {
        self.ancestors[node][step]
    }

    pub(crate) const fn to_params(self) -> MlaTreeParams {
        MlaTreeParams {
            num_nodes: self.num_nodes as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            depth: self.depth,
            ancestors: self.ancestors,
        }
    }
}

/// Pre-split per-head MLA projection weight (`[num_heads, out_features, in_features]`).
#[derive(Clone, Copy)]
pub enum MlaQuantWeight<'a> {
    /// Affine 8-bit group-64 (`packed`: `[NH, out, in / 4]`, `scales`/`biases`: BF16 `[NH, out, in / 64]`).
    Q8G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    /// Affine 4-bit group-64 (`packed`: `[NH, out, in / 8]`, `scales`/`biases`: BF16 `[NH, out, in / 64]`).
    Q4G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    /// Dense BF16 (`weights`: `[NH, out, in]`).
    Bf16 { weights: &'a Buffer },
}

impl MlaQuantWeight<'_> {
    fn validate(
        &self,
        num_heads: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<(), GpuError> {
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "MLA projection requires in_features ({in_features}) to be a multiple of {Q4_GROUP}"
            )));
        }
        let rows = num_heads
            .checked_mul(out_features)
            .ok_or_else(|| GpuError::Encode("MLA weight row count overflow".to_owned()))?;
        let groups = in_features / Q4_GROUP;
        let sb_bytes = rows
            .checked_mul(groups)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| GpuError::Encode("MLA scale byte count overflow".to_owned()))?;

        match self {
            Self::Q8G64 {
                packed,
                scales,
                biases,
            } => {
                let packed_bytes = rows
                    .checked_mul(in_features)
                    .ok_or_else(|| GpuError::Encode("MLA Q8 weight byte overflow".to_owned()))?;
                check_min_bytes(packed, packed_bytes, "mla q8 packed")?;
                check_min_bytes(scales, sb_bytes, "mla q8 scales")?;
                check_min_bytes(biases, sb_bytes, "mla q8 biases")?;
            }
            Self::Q4G64 {
                packed,
                scales,
                biases,
            } => {
                let packed_bytes = rows
                    .checked_mul(in_features / 2)
                    .ok_or_else(|| GpuError::Encode("MLA Q4 weight byte overflow".to_owned()))?;
                check_min_bytes(packed, packed_bytes, "mla q4 packed")?;
                check_min_bytes(scales, sb_bytes, "mla q4 scales")?;
                check_min_bytes(biases, sb_bytes, "mla q4 biases")?;
            }
            Self::Bf16 { weights } => {
                let weight_bytes = rows
                    .checked_mul(in_features)
                    .and_then(|n| n.checked_mul(size_of::<u16>()))
                    .ok_or_else(|| GpuError::Encode("MLA BF16 weight byte overflow".to_owned()))?;
                check_min_bytes(weights, weight_bytes, "mla bf16 weights")?;
            }
        }
        Ok(())
    }
}

/// Shape descriptor for standalone trailing interleaved-pair RoPE & 3D MRoPE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailingRopeShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub pos_offset: usize,
    pub theta: f32,
    pub head_stride: usize,
    pub token_stride: usize,
}

impl TrailingRopeShape {
    /// Construct a contiguous `[tokens, num_heads, head_dim]` trailing rotary shape.
    pub fn contiguous(
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<Self, GpuError> {
        let token_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| GpuError::Encode("TrailingRopeShape stride overflow".to_owned()))?;
        let s = Self {
            tokens,
            num_heads,
            head_dim,
            rotary_dim,
            pos_offset,
            theta,
            head_stride: head_dim,
            token_stride,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return Err(GpuError::Encode(
                "TrailingRopeShape requires non-zero tokens, num_heads, and head_dim".to_owned(),
            ));
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
        {
            return Err(GpuError::Encode(format!(
                "TrailingRopeShape rotary_dim ({}) must be non-zero, even, and <= head_dim ({})",
                self.rotary_dim, self.head_dim
            )));
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return Err(GpuError::Encode(format!(
                "TrailingRopeShape theta must be positive finite, got {}",
                self.theta
            )));
        }
        if self.head_stride < self.head_dim || self.token_stride < self.num_heads * self.head_stride
        {
            return Err(GpuError::Encode(
                "TrailingRopeShape strides are smaller than logical extents".to_owned(),
            ));
        }
        Ok(())
    }

    fn required_elements(&self) -> Result<usize, GpuError> {
        (self.tokens - 1)
            .checked_mul(self.token_stride)
            .and_then(|v| v.checked_add((self.num_heads - 1) * self.head_stride + self.head_dim))
            .ok_or_else(|| GpuError::Encode("TrailingRopeShape element span overflow".to_owned()))
    }

    const fn to_params(self) -> TrailingRopeParams {
        TrailingRopeParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            head_dim: self.head_dim as u32,
            rotary_dim: self.rotary_dim as u32,
            pos_offset: self.pos_offset as u32,
            theta: self.theta,
            head_stride: self.head_stride as u32,
            token_stride: self.token_stride as u32,
        }
    }
}

/// Shape descriptor for `mla_write_kv*` single-head compressed KV cache writes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaWriteKvShape {
    pub tokens: usize,
    pub kv_lora: usize,
    pub qk_rope: usize,
    pub p0: usize,
    /// `0` for linear sparse-layer slots (`slot = p0 + t`); `> 0` for SWA ring slots (`(p0 + t) % ring_capacity`).
    pub ring_capacity: usize,
    pub input_stride: usize,
    pub pos_row_offset: usize,
    pub theta: f32,
    pub eps: f32,
}

impl MlaWriteKvShape {
    pub fn new(
        tokens: usize,
        kv_lora: usize,
        qk_rope: usize,
        p0: usize,
        ring_capacity: usize,
        theta: f32,
        eps: f32,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            kv_lora,
            qk_rope,
            p0,
            ring_capacity,
            input_stride: kv_lora + qk_rope,
            pos_row_offset: 0,
            theta,
            eps,
        };
        s.validate()?;
        Ok(s)
    }

    pub const fn with_pos_row_offset(mut self, pos_row_offset: usize) -> Self {
        self.pos_row_offset = pos_row_offset;
        self
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0
            || self.kv_lora == 0
            || self.qk_rope == 0
            || !self.qk_rope.is_multiple_of(2)
        {
            return Err(GpuError::Encode(format!(
                "MlaWriteKvShape invalid dims: tokens={}, kv_lora={}, qk_rope={}",
                self.tokens, self.kv_lora, self.qk_rope
            )));
        }
        if self.input_stride < self.kv_lora + self.qk_rope {
            return Err(GpuError::Encode(
                "MlaWriteKvShape input_stride smaller than kv_lora + qk_rope".to_owned(),
            ));
        }
        if !self.theta.is_finite() || self.theta <= 0.0 || !self.eps.is_finite() || self.eps <= 0.0
        {
            return Err(GpuError::Encode(
                "MlaWriteKvShape requires positive finite theta and eps".to_owned(),
            ));
        }
        Ok(())
    }

    const fn to_params(self) -> MlaWriteKvParams {
        MlaWriteKvParams {
            tokens: self.tokens as u32,
            kv_lora: self.kv_lora as u32,
            qk_rope: self.qk_rope as u32,
            p0: self.p0 as u32,
            ring_capacity: self.ring_capacity as u32,
            input_stride: self.input_stride as u32,
            pos_row_offset: self.pos_row_offset as u32,
            theta: self.theta,
            eps: self.eps,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

/// Shape descriptor for `mla_prep_q` (`q_nope` absorption + trailing interleaved RoPE `q_pe`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaPrepQShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub p0: usize,
    pub q_nope_head_stride: usize,
    pub q_nope_token_stride: usize,
    pub q_pe_head_stride: usize,
    pub q_pe_token_stride: usize,
    pub pos_row_offset: usize,
    pub theta: f32,
}

impl MlaPrepQShape {
    /// Construct for a fused `q_b` buffer of shape `[tokens, num_heads, qk_nope + qk_rope]`.
    pub fn from_interleaved_q_b(
        tokens: usize,
        num_heads: usize,
        kv_lora: usize,
        qk_nope: usize,
        qk_rope: usize,
        p0: usize,
        theta: f32,
    ) -> Result<Self, GpuError> {
        let head_dim = qk_nope + qk_rope;
        let token_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| GpuError::Encode("MlaPrepQShape token_stride overflow".to_owned()))?;
        let s = Self {
            tokens,
            num_heads,
            kv_lora,
            qk_nope,
            qk_rope,
            p0,
            q_nope_head_stride: head_dim,
            q_nope_token_stride: token_stride,
            q_pe_head_stride: head_dim,
            q_pe_token_stride: token_stride,
            pos_row_offset: 0,
            theta,
        };
        s.validate()?;
        Ok(s)
    }

    /// Construct for separate contiguous `q_nope [tokens, num_heads, qk_nope]`
    /// and `q_pe [tokens, num_heads, qk_rope]` buffers.
    pub fn from_split_q(
        tokens: usize,
        num_heads: usize,
        kv_lora: usize,
        qk_nope: usize,
        qk_rope: usize,
        p0: usize,
        theta: f32,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            num_heads,
            kv_lora,
            qk_nope,
            qk_rope,
            p0,
            q_nope_head_stride: qk_nope,
            q_nope_token_stride: num_heads * qk_nope,
            q_pe_head_stride: qk_rope,
            q_pe_token_stride: num_heads * qk_rope,
            pos_row_offset: 0,
            theta,
        };
        s.validate()?;
        Ok(s)
    }

    pub const fn with_pos_row_offset(mut self, pos_row_offset: usize) -> Self {
        self.pos_row_offset = pos_row_offset;
        self
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0 || self.num_heads == 0 || self.kv_lora == 0 {
            return Err(GpuError::Encode(
                "MlaPrepQShape requires non-zero tokens, num_heads, and kv_lora".to_owned(),
            ));
        }
        if self.qk_nope == 0 || !self.qk_nope.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "MlaPrepQShape qk_nope ({}) must be a non-zero multiple of {Q4_GROUP}",
                self.qk_nope
            )));
        }
        if self.qk_rope == 0 || !self.qk_rope.is_multiple_of(2) {
            return Err(GpuError::Encode(format!(
                "MlaPrepQShape qk_rope ({}) must be non-zero and even",
                self.qk_rope
            )));
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return Err(GpuError::Encode(
                "MlaPrepQShape requires positive finite theta".to_owned(),
            ));
        }
        Ok(())
    }

    const fn to_params(self, skip_rope: bool) -> MlaPrepQParams {
        MlaPrepQParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            kv_lora: self.kv_lora as u32,
            qk_nope: self.qk_nope as u32,
            qk_rope: self.qk_rope as u32,
            p0: self.p0 as u32,
            q_nope_head_stride: self.q_nope_head_stride as u32,
            q_nope_token_stride: self.q_nope_token_stride as u32,
            q_pe_head_stride: self.q_pe_head_stride as u32,
            q_pe_token_stride: self.q_pe_token_stride as u32,
            pos_row_offset: self.pos_row_offset as u32,
            skip_rope: if skip_rope { 1 } else { 0 },
            theta: self.theta,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

/// Masking & slot addressing mode for Absorbed MLA attention.
#[derive(Clone, Copy)]
pub enum MlaAttendMode<'a> {
    /// Full causal prefix `[0..=pos]` (`ring_capacity == 0` linear, or `> 0` modulo ring).
    Causal { ring_capacity: usize },
    /// Sliding-window causal `[max(0, pos - window_size + 1)..=pos]` over a ring of `ring_capacity >= window_size`.
    SwaRing {
        window_size: usize,
        ring_capacity: usize,
    },
    /// Explicit per-token key slot list (`key_indices [tokens, max_keys]` `i32`, `key_counts [tokens]` `i32`).
    SparseKeyList {
        key_indices: &'a Buffer,
        key_counts: &'a Buffer,
        max_keys: usize,
        ring_capacity: usize,
    },
}

/// Shape descriptor for `mla_attend*`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaAttendShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub kv_lora: usize,
    pub qk_rope: usize,
    pub p0: usize,
    pub scale: f32,
}

impl MlaAttendShape {
    pub fn new(
        tokens: usize,
        num_heads: usize,
        kv_lora: usize,
        qk_rope: usize,
        p0: usize,
        scale: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_heads == 0 || kv_lora == 0 || qk_rope == 0 || !scale.is_finite() {
            return Err(GpuError::Encode(format!(
                "MlaAttendShape invalid: tokens={tokens}, num_heads={num_heads}, kv_lora={kv_lora}, qk_rope={qk_rope}, scale={scale}"
            )));
        }
        Ok(Self {
            tokens,
            num_heads,
            kv_lora,
            qk_rope,
            p0,
            scale,
        })
    }

    pub const fn uses_fast_576(&self) -> bool {
        self.kv_lora == MLA_FAST_KV_LORA
            && self.qk_rope == MLA_FAST_QK_ROPE
            && self.num_heads.is_multiple_of(16)
    }
}

/// Minimum byte length for the optional Split-K MLA workspace (`[max_tokens, num_heads, max_splits, 514]` FP32).
pub const fn mla_splitk_workspace_bytes(
    max_tokens: usize,
    num_heads: usize,
    max_splits: usize,
) -> usize {
    max_tokens * num_heads * max_splits * MLA_SPLITK_FLOAT_STRIDE * size_of::<f32>()
}

/// Choose Split-K partition count for small-batch decode / Tree-8 verify (`tokens <= 8`).
pub fn choose_mla_splits(
    tokens: usize,
    num_heads: usize,
    max_visible_keys: usize,
    max_splits: usize,
) -> usize {
    if tokens > 8 || max_splits <= 1 || max_visible_keys <= 128 {
        return 1;
    }
    let ntiles = max_visible_keys.div_ceil(64);
    if ntiles <= 1 {
        return 1;
    }
    let head_tiles = (num_heads / 16).max(1);
    let target_tgs = 64usize;
    let desired = target_tgs.div_ceil(head_tiles * tokens.max(1));
    desired.clamp(1, ntiles.min(max_splits))
}

/// Shape descriptor for `mla_vup_gate` (`ctx @ unembed_out^T * sigmoid(linear_gate)` -> FP32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaVupGateShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub kv_lora: usize,
    pub v_head_dim: usize,
    pub gate_token_stride: usize,
    pub out_token_stride: usize,
}

impl MlaVupGateShape {
    pub fn contiguous(
        tokens: usize,
        num_heads: usize,
        kv_lora: usize,
        v_head_dim: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_heads == 0 || kv_lora == 0 || v_head_dim == 0 {
            return Err(GpuError::Encode(
                "MlaVupGateShape requires non-zero dimensions".to_owned(),
            ));
        }
        if !kv_lora.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "MlaVupGateShape kv_lora ({kv_lora}) must be a multiple of {Q4_GROUP}"
            )));
        }
        let width = num_heads
            .checked_mul(v_head_dim)
            .ok_or_else(|| GpuError::Encode("MlaVupGateShape stride overflow".to_owned()))?;
        Ok(Self {
            tokens,
            num_heads,
            kv_lora,
            v_head_dim,
            gate_token_stride: width,
            out_token_stride: width,
        })
    }

    const fn to_params(self) -> MlaVupGateParams {
        MlaVupGateParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            kv_lora: self.kv_lora as u32,
            v_head_dim: self.v_head_dim as u32,
            gate_token_stride: self.gate_token_stride as u32,
            out_token_stride: self.out_token_stride as u32,
            pad0: 0,
            pad1: 0,
        }
    }
}

fn check_min_bytes(buf: &Buffer, min_bytes: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < min_bytes {
        return Err(GpuError::Encode(format!(
            "{label} buffer holds {} bytes, need at least {min_bytes}",
            buf.len()
        )));
    }
    Ok(())
}

// ============================================================================
// Host Dispatch Wrappers
// ============================================================================

/// Apply trailing interleaved-pair `(2i, 2i+1)` RoPE (`offset = head_dim - rotary_dim`) on FP32 tensors.
pub fn encode_rope_trailing_interleaved_f32(
    encoder: &Encoder<'_>,
    shape: TrailingRopeShape,
    src: &Buffer,
    dst: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let elems = shape.required_elements()?;
    check_min_bytes(src, elems * size_of::<f32>(), "rope_trailing_f32 src")?;
    check_min_bytes(dst, elems * size_of::<f32>(), "rope_trailing_f32 dst")?;
    encoder.bind(0, src);
    encoder.bind(1, dst);
    let params = shape.to_params();
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_1d(
        ROPE_TRAILING_INTERLEAVED_F32_KERNEL,
        shape.tokens * shape.num_heads * shape.head_dim,
    )
}

/// Apply trailing interleaved-pair `(2i, 2i+1)` RoPE (`offset = head_dim - rotary_dim`) on FP16 tensors.
pub fn encode_rope_trailing_interleaved_f16(
    encoder: &Encoder<'_>,
    shape: TrailingRopeShape,
    src: &Buffer,
    dst: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let elems = shape.required_elements()?;
    check_min_bytes(src, elems * size_of::<u16>(), "rope_trailing_f16 src")?;
    check_min_bytes(dst, elems * size_of::<u16>(), "rope_trailing_f16 dst")?;
    encoder.bind(0, src);
    encoder.bind(1, dst);
    let params = shape.to_params();
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_1d(
        ROPE_TRAILING_INTERLEAVED_F16_KERNEL,
        shape.tokens * shape.num_heads * shape.head_dim,
    )
}

/// Apply trailing interleaved-pair 3D `(t, h, w)` MRoPE on FP32 tensors.
pub fn encode_mrope_trailing_interleaved_f32(
    encoder: &Encoder<'_>,
    shape: TrailingRopeShape,
    src: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    dst: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let elems = shape.required_elements()?;
    check_min_bytes(src, elems * size_of::<f32>(), "mrope_trailing_f32 src")?;
    check_min_bytes(dst, elems * size_of::<f32>(), "mrope_trailing_f32 dst")?;
    check_min_bytes(
        positions,
        (shape.pos_offset + shape.tokens) * 3 * size_of::<i32>(),
        "mrope_trailing_f32 positions",
    )?;
    check_min_bytes(
        selector,
        shape.rotary_dim / 2,
        "mrope_trailing_f32 selector",
    )?;
    encoder.bind(0, src);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, dst);
    let params = shape.to_params();
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_1d(
        MROPE_TRAILING_INTERLEAVED_F32_KERNEL,
        shape.tokens * shape.num_heads * shape.head_dim,
    )
}

/// Apply trailing interleaved-pair 3D `(t, h, w)` MRoPE on FP16 tensors.
pub fn encode_mrope_trailing_interleaved_f16(
    encoder: &Encoder<'_>,
    shape: TrailingRopeShape,
    src: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    dst: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let elems = shape.required_elements()?;
    check_min_bytes(src, elems * size_of::<u16>(), "mrope_trailing_f16 src")?;
    check_min_bytes(dst, elems * size_of::<u16>(), "mrope_trailing_f16 dst")?;
    check_min_bytes(
        positions,
        (shape.pos_offset + shape.tokens) * 3 * size_of::<i32>(),
        "mrope_trailing_f16 positions",
    )?;
    check_min_bytes(
        selector,
        shape.rotary_dim / 2,
        "mrope_trailing_f16 selector",
    )?;
    encoder.bind(0, src);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, dst);
    let params = shape.to_params();
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_1d(
        MROPE_TRAILING_INTERLEAVED_F16_KERNEL,
        shape.tokens * shape.num_heads * shape.head_dim,
    )
}

fn validate_write_kv_buffers(
    shape: MlaWriteKvShape,
    kv_a: &Buffer,
    kv_a_layernorm: &Buffer,
    kv_cache: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let in_elems = (shape.tokens - 1) * shape.input_stride + shape.kv_lora + shape.qk_rope;
    check_min_bytes(kv_a, in_elems * size_of::<f32>(), "mla_write_kv kv_a")?;
    check_min_bytes(
        kv_a_layernorm,
        shape.kv_lora * size_of::<f32>(),
        "mla_write_kv norm_w",
    )?;
    let min_slots = if shape.ring_capacity > 0 {
        shape.ring_capacity
    } else {
        shape.p0 + shape.tokens
    };
    let row_bytes = (shape.kv_lora + shape.qk_rope) * size_of::<u16>();
    check_min_bytes(kv_cache, min_slots * row_bytes, "mla_write_kv kv_cache")?;
    Ok(())
}

/// Write `[rms_norm(kv_cmpr, kv_a_layernorm) | interleaved_rope(k_pe)]` into compressed FP16 `kv_cache`.
pub fn encode_mla_write_kv(
    encoder: &Encoder<'_>,
    shape: MlaWriteKvShape,
    kv_a: &Buffer,
    kv_a_layernorm: &Buffer,
    kv_cache: &Buffer,
) -> Result<(), GpuError> {
    validate_write_kv_buffers(shape, kv_a, kv_a_layernorm, kv_cache)?;
    encoder.bind(0, kv_a);
    encoder.bind(1, kv_a_layernorm);
    encoder.bind(2, kv_cache);
    let params = shape.to_params();
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(MLA_WRITE_KV_KERNEL, shape.tokens, 1, 256)
}

/// Tree-8 variant of `mla_write_kv`: writes physical slots `(p0 + t) [% ring]` while rotating `k_pe` at `p0 + depth[t]`.
pub fn encode_mla_write_kv_tree(
    encoder: &Encoder<'_>,
    shape: MlaWriteKvShape,
    tree: MlaTreeSpec,
    kv_a: &Buffer,
    kv_a_layernorm: &Buffer,
    kv_cache: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens != tree.num_nodes() {
        return Err(GpuError::Encode(format!(
            "mla_write_kv_tree shape.tokens ({}) != tree.num_nodes ({})",
            shape.tokens,
            tree.num_nodes()
        )));
    }
    validate_write_kv_buffers(shape, kv_a, kv_a_layernorm, kv_cache)?;
    encoder.bind(0, kv_a);
    encoder.bind(1, kv_a_layernorm);
    encoder.bind(2, kv_cache);
    let params = shape.to_params();
    let tree_params = tree.to_params();
    encoder.set_bytes(3, params.as_bytes());
    encoder.set_bytes(4, tree_params.as_bytes());
    encoder.dispatch_threadgroups(MLA_WRITE_KV_TREE_KERNEL, shape.tokens, 1, 256)
}

/// 3D `(t, h, w)` MRoPE variant of `mla_write_kv`.
pub fn encode_mla_write_kv_mrope(
    encoder: &Encoder<'_>,
    shape: MlaWriteKvShape,
    kv_a: &Buffer,
    kv_a_layernorm: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    kv_cache: &Buffer,
) -> Result<(), GpuError> {
    validate_write_kv_buffers(shape, kv_a, kv_a_layernorm, kv_cache)?;
    check_min_bytes(
        positions,
        (shape.pos_row_offset + shape.tokens) * 3 * size_of::<i32>(),
        "mla_write_kv_mrope positions",
    )?;
    check_min_bytes(selector, shape.qk_rope / 2, "mla_write_kv_mrope selector")?;
    encoder.bind(0, kv_a);
    encoder.bind(1, kv_a_layernorm);
    encoder.bind(2, positions);
    encoder.bind(3, selector);
    encoder.bind(4, kv_cache);
    let params = shape.to_params();
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(MLA_WRITE_KV_MROPE_KERNEL, shape.tokens, 1, 256)
}

/// Compact accepted Tree-8 KV slots `(p0 + accepted_nodes[k]) [% ring] -> (p0 + k) [% ring]`.
pub fn encode_mla_compact_kv_tree(
    encoder: &Encoder<'_>,
    kv_cache: &Buffer,
    p0: usize,
    ring_capacity: usize,
    kv_row_dim: usize,
    accepted_nodes: &[u8],
) -> Result<(), GpuError> {
    if accepted_nodes.is_empty() || accepted_nodes.len() > MAX_MLA_TREE_NODES {
        return Err(GpuError::Encode(format!(
            "mla_compact_kv_tree requires 1..={MAX_MLA_TREE_NODES} accepted_nodes, got {}",
            accepted_nodes.len()
        )));
    }
    if kv_row_dim == 0 {
        return Err(GpuError::Encode(
            "mla_compact_kv_tree requires non-zero kv_row_dim".to_owned(),
        ));
    }
    let max_node = accepted_nodes.iter().copied().max().unwrap_or(0) as usize;
    let min_slots = if ring_capacity > 0 {
        ring_capacity
    } else {
        p0 + max_node.max(accepted_nodes.len() - 1) + 1
    };
    check_min_bytes(
        kv_cache,
        min_slots * kv_row_dim * size_of::<u16>(),
        "mla_compact_kv_tree kv_cache",
    )?;
    let mut nodes = [0u32; MAX_MLA_TREE_NODES];
    for (slot, &node) in nodes.iter_mut().zip(accepted_nodes.iter()) {
        *slot = u32::from(node);
    }
    let params = MlaCompactKvParams {
        p0: p0 as u32,
        ring_capacity: ring_capacity as u32,
        kv_row_dim: kv_row_dim as u32,
        accepted_len: accepted_nodes.len() as u32,
        accepted_nodes: nodes,
    };
    encoder.bind(0, kv_cache);
    encoder.set_bytes(1, params.as_bytes());
    encoder.dispatch_threadgroups(MLA_COMPACT_KV_TREE_KERNEL, 1, 1, 256)
}

#[allow(clippy::too_many_arguments)]
fn encode_mla_prep_q_core(
    encoder: &Encoder<'_>,
    shape: MlaPrepQShape,
    q_nope: &Buffer,
    q_nope_offset_bytes: usize,
    q_pe: &Buffer,
    q_pe_offset_bytes: usize,
    embed_q: MlaQuantWeight<'_>,
    qa_out: &Buffer,
    skip_rope: bool,
    backend: MlaBackend,
) -> Result<(), GpuError> {
    shape.validate()?;
    embed_q.validate(shape.num_heads, shape.kv_lora, shape.qk_nope)?;

    let nope_elems = (shape.tokens - 1) * shape.q_nope_token_stride
        + (shape.num_heads - 1) * shape.q_nope_head_stride
        + shape.qk_nope;
    let pe_elems = (shape.tokens - 1) * shape.q_pe_token_stride
        + (shape.num_heads - 1) * shape.q_pe_head_stride
        + shape.qk_rope;
    check_min_bytes(
        q_nope,
        q_nope_offset_bytes + nope_elems * size_of::<f32>(),
        "mla_prep_q q_nope",
    )?;
    check_min_bytes(
        q_pe,
        q_pe_offset_bytes + pe_elems * size_of::<f32>(),
        "mla_prep_q q_pe",
    )?;
    let qa_bytes =
        shape.tokens * shape.num_heads * (shape.kv_lora + shape.qk_rope) * size_of::<u16>();
    check_min_bytes(qa_out, qa_bytes, "mla_prep_q qa_out")?;

    let use_tensor = match backend {
        MlaBackend::Auto => shape.tokens > 8 && encoder.device().supports_mla_tensor(),
        MlaBackend::UniversalMma => false,
        MlaBackend::TensorOps => {
            if !encoder.device().supports_mla_tensor() {
                return Err(GpuError::MissingKernel(
                    MLA_PREP_Q_Q8_TENSOR_KERNEL.to_owned(),
                ));
            }
            true
        }
    };

    let params = shape.to_params(skip_rope);
    encoder.bind_at(0, q_nope, q_nope_offset_bytes);
    encoder.bind_at(1, q_pe, q_pe_offset_bytes);

    if shape.tokens <= 8 && !matches!(backend, MlaBackend::TensorOps) {
        let kernel = match embed_q {
            MlaQuantWeight::Q8G64 {
                packed,
                scales,
                biases,
            } => {
                encoder.bind(2, packed);
                encoder.bind(3, scales);
                encoder.bind(4, biases);
                encoder.bind(5, qa_out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_PREP_Q_Q8_DECODE_KERNEL
            }
            MlaQuantWeight::Q4G64 {
                packed,
                scales,
                biases,
            } => {
                encoder.bind(2, packed);
                encoder.bind(3, scales);
                encoder.bind(4, biases);
                encoder.bind(5, qa_out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_PREP_Q_Q4_DECODE_KERNEL
            }
            MlaQuantWeight::Bf16 { weights } => {
                encoder.bind(2, weights);
                encoder.bind(3, qa_out);
                encoder.set_bytes(4, params.as_bytes());
                MLA_PREP_Q_BF16_DECODE_KERNEL
            }
        };
        encoder.dispatch_threadgroups(kernel, shape.kv_lora.div_ceil(32), shape.num_heads, 256)
    } else {
        let kernel = match (embed_q, use_tensor) {
            (
                MlaQuantWeight::Q8G64 {
                    packed,
                    scales,
                    biases,
                },
                false,
            ) => {
                encoder.bind(2, packed);
                encoder.bind(3, scales);
                encoder.bind(4, biases);
                encoder.bind(5, qa_out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_PREP_Q_Q8_MMA_KERNEL
            }
            (
                MlaQuantWeight::Q8G64 {
                    packed,
                    scales,
                    biases,
                },
                true,
            ) => {
                encoder.bind(2, packed);
                encoder.bind(3, scales);
                encoder.bind(4, biases);
                encoder.bind(5, qa_out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_PREP_Q_Q8_TENSOR_KERNEL
            }
            (
                MlaQuantWeight::Q4G64 {
                    packed,
                    scales,
                    biases,
                },
                false,
            ) => {
                encoder.bind(2, packed);
                encoder.bind(3, scales);
                encoder.bind(4, biases);
                encoder.bind(5, qa_out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_PREP_Q_Q4_MMA_KERNEL
            }
            (
                MlaQuantWeight::Q4G64 {
                    packed,
                    scales,
                    biases,
                },
                true,
            ) => {
                encoder.bind(2, packed);
                encoder.bind(3, scales);
                encoder.bind(4, biases);
                encoder.bind(5, qa_out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_PREP_Q_Q4_TENSOR_KERNEL
            }
            (MlaQuantWeight::Bf16 { weights }, false) => {
                encoder.bind(2, weights);
                encoder.bind(3, qa_out);
                encoder.set_bytes(4, params.as_bytes());
                MLA_PREP_Q_BF16_MMA_KERNEL
            }
            (MlaQuantWeight::Bf16 { weights }, true) => {
                encoder.bind(2, weights);
                encoder.bind(3, qa_out);
                encoder.set_bytes(4, params.as_bytes());
                MLA_PREP_Q_BF16_TENSOR_KERNEL
            }
        };
        encoder.dispatch_threadgroups_3d(
            kernel,
            shape.kv_lora.div_ceil(64),
            shape.tokens.div_ceil(32),
            shape.num_heads,
            128,
        )
    }
}

/// Absorb `q_nope` against `embed_q` and concatenate 1D trailing interleaved-RoPE `q_pe` into `qa_out [T, NH, kv_lora + qk_rope]`.
///
/// When `q_b` is a fused `[T, NH, qk_nope + qk_rope]` buffer, pass `(q_b, 0)` for `q_nope`
/// and `(q_b, qk_nope * 4)` for `q_pe` (with `MlaPrepQShape::from_interleaved_q_b`).
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_prep_q(
    encoder: &Encoder<'_>,
    shape: MlaPrepQShape,
    q_nope: &Buffer,
    q_nope_offset_bytes: usize,
    q_pe: &Buffer,
    q_pe_offset_bytes: usize,
    embed_q: MlaQuantWeight<'_>,
    qa_out: &Buffer,
) -> Result<(), GpuError> {
    encode_mla_prep_q_core(
        encoder,
        shape,
        q_nope,
        q_nope_offset_bytes,
        q_pe,
        q_pe_offset_bytes,
        embed_q,
        qa_out,
        false,
        MlaBackend::Auto,
    )
}

/// Backend-explicit variant of [`encode_mla_prep_q`].
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_prep_q_with_backend(
    encoder: &Encoder<'_>,
    shape: MlaPrepQShape,
    q_nope: &Buffer,
    q_nope_offset_bytes: usize,
    q_pe: &Buffer,
    q_pe_offset_bytes: usize,
    embed_q: MlaQuantWeight<'_>,
    qa_out: &Buffer,
    backend: MlaBackend,
) -> Result<(), GpuError> {
    encode_mla_prep_q_core(
        encoder,
        shape,
        q_nope,
        q_nope_offset_bytes,
        q_pe,
        q_pe_offset_bytes,
        embed_q,
        qa_out,
        false,
        backend,
    )
}

/// Tree-8 variant of `mla_prep_q`: absorbs `q_nope` and rotates `q_pe` at `p0 + tree.depth[t]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_prep_q_tree(
    encoder: &Encoder<'_>,
    shape: MlaPrepQShape,
    tree: MlaTreeSpec,
    q_nope: &Buffer,
    q_nope_offset_bytes: usize,
    q_pe: &Buffer,
    q_pe_offset_bytes: usize,
    embed_q: MlaQuantWeight<'_>,
    qa_out: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens != tree.num_nodes() {
        return Err(GpuError::Encode(format!(
            "mla_prep_q_tree shape.tokens ({}) != tree.num_nodes ({})",
            shape.tokens,
            tree.num_nodes()
        )));
    }
    encode_mla_prep_q_core(
        encoder,
        shape,
        q_nope,
        q_nope_offset_bytes,
        q_pe,
        q_pe_offset_bytes,
        embed_q,
        qa_out,
        true,
        MlaBackend::Auto,
    )?;
    encoder.bind_at(0, q_pe, q_pe_offset_bytes);
    encoder.bind(1, qa_out);
    let params = shape.to_params(true);
    let tree_params = tree.to_params();
    encoder.set_bytes(2, params.as_bytes());
    encoder.set_bytes(3, tree_params.as_bytes());
    encoder.dispatch_threadgroups(MLA_ROPE_Q_TREE_KERNEL, shape.num_heads, shape.tokens, 32)
}

/// 3D `(t, h, w)` MRoPE variant of `mla_prep_q`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_prep_q_mrope(
    encoder: &Encoder<'_>,
    shape: MlaPrepQShape,
    q_nope: &Buffer,
    q_nope_offset_bytes: usize,
    q_pe: &Buffer,
    q_pe_offset_bytes: usize,
    positions: &Buffer,
    selector: &Buffer,
    embed_q: MlaQuantWeight<'_>,
    qa_out: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        positions,
        (shape.pos_row_offset + shape.tokens) * 3 * size_of::<i32>(),
        "mla_prep_q_mrope positions",
    )?;
    check_min_bytes(selector, shape.qk_rope / 2, "mla_prep_q_mrope selector")?;
    encode_mla_prep_q_core(
        encoder,
        shape,
        q_nope,
        q_nope_offset_bytes,
        q_pe,
        q_pe_offset_bytes,
        embed_q,
        qa_out,
        true,
        MlaBackend::Auto,
    )?;
    encoder.bind_at(0, q_pe, q_pe_offset_bytes);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, qa_out);
    let params = shape.to_params(true);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(MLA_ROPE_Q_MROPE_KERNEL, shape.num_heads, shape.tokens, 32)
}

#[allow(clippy::too_many_arguments)]
fn encode_mla_attend_core(
    encoder: &Encoder<'_>,
    shape: MlaAttendShape,
    mode: MlaAttendMode<'_>,
    tree: Option<MlaTreeSpec>,
    qa: &Buffer,
    kv_cache: &Buffer,
    sink_weights: &Buffer,
    splitk_workspace: Option<&Buffer>,
    out_ctx: &Buffer,
    backend: MlaBackend,
) -> Result<(), GpuError> {
    if let Some(tr) = tree {
        if shape.tokens != tr.num_nodes() {
            return Err(GpuError::Encode(format!(
                "mla_attend_tree shape.tokens ({}) != tree.num_nodes ({})",
                shape.tokens,
                tr.num_nodes()
            )));
        }
    }

    let kv_row = shape.kv_lora + shape.qk_rope;
    check_min_bytes(
        qa,
        shape.tokens * shape.num_heads * kv_row * size_of::<u16>(),
        "mla_attend qa",
    )?;
    check_min_bytes(
        sink_weights,
        shape.num_heads * size_of::<f32>(),
        "mla_attend sink_weights",
    )?;
    check_min_bytes(
        out_ctx,
        shape.tokens * shape.num_heads * shape.kv_lora * size_of::<u16>(),
        "mla_attend out_ctx",
    )?;

    let row_bytes = kv_row * size_of::<u16>();
    let cache_slots = kv_cache.len() / row_bytes;
    let max_pos = shape.p0 + tree.map_or(shape.tokens - 1, |tr| tr.max_depth());

    let (mode_code, window_size, ring_capacity, max_keys, keys_buf, counts_buf, max_visible) =
        match mode {
            MlaAttendMode::Causal { ring_capacity } => {
                let min_slots = if ring_capacity > 0 {
                    ring_capacity
                } else {
                    shape.p0 + shape.tokens
                };
                check_min_bytes(
                    kv_cache,
                    min_slots * row_bytes,
                    "mla_attend causal kv_cache",
                )?;
                (
                    0u32,
                    0usize,
                    ring_capacity,
                    0usize,
                    kv_cache,
                    kv_cache,
                    max_pos + 1,
                )
            }
            MlaAttendMode::SwaRing {
                window_size,
                ring_capacity,
            } => {
                if window_size == 0 || ring_capacity < window_size {
                    return Err(GpuError::Encode(format!(
                        "mla_attend SWA requires 0 < window_size ({window_size}) <= ring_capacity ({ring_capacity})"
                    )));
                }
                check_min_bytes(
                    kv_cache,
                    ring_capacity * row_bytes,
                    "mla_attend swa kv_cache",
                )?;
                (
                    1u32,
                    window_size,
                    ring_capacity,
                    0usize,
                    kv_cache,
                    kv_cache,
                    window_size.min(max_pos + 1),
                )
            }
            MlaAttendMode::SparseKeyList {
                key_indices,
                key_counts,
                max_keys,
                ring_capacity,
            } => {
                if max_keys == 0 {
                    return Err(GpuError::Encode(
                        "mla_attend SparseKeyList requires non-zero max_keys".to_owned(),
                    ));
                }
                check_min_bytes(
                    key_indices,
                    shape.tokens * max_keys * size_of::<i32>(),
                    "mla_attend key_indices",
                )?;
                check_min_bytes(
                    key_counts,
                    shape.tokens * size_of::<i32>(),
                    "mla_attend key_counts",
                )?;
                check_min_bytes(kv_cache, row_bytes, "mla_attend sparse kv_cache")?;
                (
                    2u32,
                    0usize,
                    ring_capacity,
                    max_keys,
                    key_indices,
                    key_counts,
                    max_keys.min(max_pos + 1),
                )
            }
        };

    if !shape.uses_fast_576() {
        if matches!(backend, MlaBackend::TensorOps) {
            return Err(GpuError::Encode(
                "mla_attend TensorOps requires kv_lora == 512, qk_rope == 64, and num_heads % 16 == 0"
                    .to_owned(),
            ));
        }
        if shape.kv_lora > 1024 {
            return Err(GpuError::Encode(format!(
                "mla_attend generic fallback supports kv_lora <= 1024, got {}",
                shape.kv_lora
            )));
        }
        let params = pack_attend_params(
            shape,
            mode_code,
            window_size,
            ring_capacity,
            max_keys,
            cache_slots,
            1,
        );
        let tree_params = tree.map_or_else(MlaTreeParams::empty, MlaTreeSpec::to_params);
        encoder.bind(0, qa);
        encoder.bind(1, kv_cache);
        encoder.bind(2, sink_weights);
        encoder.bind(3, out_ctx);
        encoder.set_bytes(4, params.as_bytes());
        encoder.bind(5, keys_buf);
        encoder.bind(6, counts_buf);
        encoder.set_bytes(7, tree_params.as_bytes());
        return encoder.dispatch_threadgroups(
            MLA_ATTEND_GENERIC_KERNEL,
            shape.num_heads,
            shape.tokens,
            256,
        );
    }

    let use_tensor = match backend {
        MlaBackend::Auto => encoder.device().supports_mla_tensor(),
        MlaBackend::UniversalMma => false,
        MlaBackend::TensorOps => {
            if !encoder.device().supports_mla_tensor() {
                return Err(GpuError::MissingKernel(MLA_ATTEND_TENSOR_KERNEL.to_owned()));
            }
            true
        }
    };

    let num_splits = if let Some(ws) = splitk_workspace {
        let cap_splits = ws.len()
            / (shape.tokens * shape.num_heads * MLA_SPLITK_FLOAT_STRIDE * size_of::<f32>()).max(1);
        choose_mla_splits(
            shape.tokens,
            shape.num_heads,
            max_visible,
            cap_splits.min(32),
        )
    } else {
        1
    };

    let params = pack_attend_params(
        shape,
        mode_code,
        window_size,
        ring_capacity,
        max_keys,
        cache_slots,
        num_splits,
    );
    let head_blocks = shape.num_heads / 16;

    if num_splits > 1 {
        let ws = splitk_workspace.expect("checked num_splits > 1 implies workspace is Some");
        check_min_bytes(
            ws,
            mla_splitk_workspace_bytes(shape.tokens, shape.num_heads, num_splits),
            "mla_attend splitk_workspace",
        )?;
        encoder.bind(0, qa);
        encoder.bind(1, kv_cache);
        encoder.bind(2, ws);
        encoder.set_bytes(3, params.as_bytes());
        encoder.bind(4, keys_buf);
        encoder.bind(5, counts_buf);
        if let Some(tr) = tree {
            let tree_params = tr.to_params();
            encoder.set_bytes(6, tree_params.as_bytes());
            let (part_k, threads) = if use_tensor {
                (MLA_ATTEND_TENSOR_SPLITK_PART_TREE_KERNEL, 128)
            } else {
                (MLA_ATTEND_FLASH_BM16_SPLITK_PART_TREE_KERNEL, 256)
            };
            encoder.dispatch_threadgroups_3d(
                part_k,
                head_blocks,
                num_splits,
                shape.tokens,
                threads,
            )?;
        } else {
            let (part_k, threads) = if use_tensor {
                (MLA_ATTEND_TENSOR_SPLITK_PART_KERNEL, 128)
            } else {
                (MLA_ATTEND_FLASH_BM16_SPLITK_PART_KERNEL, 256)
            };
            encoder.dispatch_threadgroups_3d(
                part_k,
                head_blocks,
                num_splits,
                shape.tokens,
                threads,
            )?;
        }

        encoder.bind(0, ws);
        encoder.bind(1, sink_weights);
        encoder.bind(2, out_ctx);
        encoder.set_bytes(3, params.as_bytes());
        encoder.dispatch_threadgroups(
            MLA_ATTEND_SPLITK_REDUCE_KERNEL,
            shape.num_heads,
            shape.tokens,
            256,
        )
    } else {
        encoder.bind(0, qa);
        encoder.bind(1, kv_cache);
        encoder.bind(2, sink_weights);
        encoder.bind(3, out_ctx);
        encoder.set_bytes(4, params.as_bytes());
        encoder.bind(5, keys_buf);
        encoder.bind(6, counts_buf);
        if let Some(tr) = tree {
            let tree_params = tr.to_params();
            encoder.set_bytes(7, tree_params.as_bytes());
            let (k_name, threads) = if use_tensor {
                (MLA_ATTEND_TENSOR_TREE_KERNEL, 128)
            } else {
                (MLA_ATTEND_FLASH_BM16_TREE_KERNEL, 256)
            };
            encoder.dispatch_threadgroups(k_name, head_blocks, shape.tokens, threads)
        } else {
            let (k_name, threads) = if use_tensor {
                (MLA_ATTEND_TENSOR_KERNEL, 128)
            } else {
                (MLA_ATTEND_FLASH_BM16_KERNEL, 256)
            };
            encoder.dispatch_threadgroups(k_name, head_blocks, shape.tokens, threads)
        }
    }
}

const fn pack_attend_params(
    shape: MlaAttendShape,
    mode: u32,
    window_size: usize,
    ring_capacity: usize,
    max_keys: usize,
    cache_slots: usize,
    num_splits: usize,
) -> MlaAttendParams {
    MlaAttendParams {
        tokens: shape.tokens as u32,
        num_heads: shape.num_heads as u32,
        kv_lora: shape.kv_lora as u32,
        qk_rope: shape.qk_rope as u32,
        p0: shape.p0 as u32,
        mode,
        window_size: window_size as u32,
        ring_capacity: ring_capacity as u32,
        max_keys: max_keys as u32,
        cache_slots: cache_slots as u32,
        num_splits: num_splits as u32,
        scale: shape.scale,
    }
}

/// Encode Absorbed MLA attention (causal, SWA-ring, or sparse key-list) with
/// deferred-sink FP32 online softmax (`sink_weights [NH]` FP32, zero V contribution).
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_attend(
    encoder: &Encoder<'_>,
    shape: MlaAttendShape,
    mode: MlaAttendMode<'_>,
    qa: &Buffer,
    kv_cache: &Buffer,
    sink_weights: &Buffer,
    splitk_workspace: Option<&Buffer>,
    out_ctx: &Buffer,
) -> Result<(), GpuError> {
    encode_mla_attend_core(
        encoder,
        shape,
        mode,
        None,
        qa,
        kv_cache,
        sink_weights,
        splitk_workspace,
        out_ctx,
        MlaBackend::Auto,
    )
}

/// Backend-explicit variant of [`encode_mla_attend`].
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_attend_with_backend(
    encoder: &Encoder<'_>,
    shape: MlaAttendShape,
    mode: MlaAttendMode<'_>,
    qa: &Buffer,
    kv_cache: &Buffer,
    sink_weights: &Buffer,
    splitk_workspace: Option<&Buffer>,
    out_ctx: &Buffer,
    backend: MlaBackend,
) -> Result<(), GpuError> {
    encode_mla_attend_core(
        encoder,
        shape,
        mode,
        None,
        qa,
        kv_cache,
        sink_weights,
        splitk_workspace,
        out_ctx,
        backend,
    )
}

/// Encode Tree-8 speculative verification MLA attention with ancestor masking.
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_attend_tree(
    encoder: &Encoder<'_>,
    shape: MlaAttendShape,
    mode: MlaAttendMode<'_>,
    tree: MlaTreeSpec,
    qa: &Buffer,
    kv_cache: &Buffer,
    sink_weights: &Buffer,
    splitk_workspace: Option<&Buffer>,
    out_ctx: &Buffer,
) -> Result<(), GpuError> {
    encode_mla_attend_core(
        encoder,
        shape,
        mode,
        Some(tree),
        qa,
        kv_cache,
        sink_weights,
        splitk_workspace,
        out_ctx,
        MlaBackend::Auto,
    )
}

/// Backend-explicit variant of [`encode_mla_attend_tree`].
#[allow(clippy::too_many_arguments)]
pub fn encode_mla_attend_tree_with_backend(
    encoder: &Encoder<'_>,
    shape: MlaAttendShape,
    mode: MlaAttendMode<'_>,
    tree: MlaTreeSpec,
    qa: &Buffer,
    kv_cache: &Buffer,
    sink_weights: &Buffer,
    splitk_workspace: Option<&Buffer>,
    out_ctx: &Buffer,
    backend: MlaBackend,
) -> Result<(), GpuError> {
    encode_mla_attend_core(
        encoder,
        shape,
        mode,
        Some(tree),
        qa,
        kv_cache,
        sink_weights,
        splitk_workspace,
        out_ctx,
        backend,
    )
}

/// Decompress `ctx [T, NH, kv_lora]` against `unembed_out [NH, v_head_dim, kv_lora]`
/// fused with `* sigmoid(linear_gate)` into FP32 `out [T, NH * v_head_dim]`.
pub fn encode_mla_vup_gate(
    encoder: &Encoder<'_>,
    shape: MlaVupGateShape,
    ctx: &Buffer,
    unembed_out: MlaQuantWeight<'_>,
    linear_gate: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_mla_vup_gate_with_backend(
        encoder,
        shape,
        ctx,
        unembed_out,
        linear_gate,
        out,
        MlaBackend::Auto,
    )
}

/// Backend-explicit variant of [`encode_mla_vup_gate`].
pub fn encode_mla_vup_gate_with_backend(
    encoder: &Encoder<'_>,
    shape: MlaVupGateShape,
    ctx: &Buffer,
    unembed_out: MlaQuantWeight<'_>,
    linear_gate: &Buffer,
    out: &Buffer,
    backend: MlaBackend,
) -> Result<(), GpuError> {
    if shape.tokens == 0 || shape.num_heads == 0 || shape.kv_lora == 0 || shape.v_head_dim == 0 {
        return Err(GpuError::Encode(
            "mla_vup_gate requires non-zero shape dimensions".to_owned(),
        ));
    }
    unembed_out.validate(shape.num_heads, shape.v_head_dim, shape.kv_lora)?;
    check_min_bytes(
        ctx,
        shape.tokens * shape.num_heads * shape.kv_lora * size_of::<u16>(),
        "mla_vup_gate ctx",
    )?;
    let width = shape.num_heads * shape.v_head_dim;
    let gate_elems = (shape.tokens - 1) * shape.gate_token_stride + width;
    let out_elems = (shape.tokens - 1) * shape.out_token_stride + width;
    check_min_bytes(
        linear_gate,
        gate_elems * size_of::<f32>(),
        "mla_vup_gate linear_gate",
    )?;
    check_min_bytes(out, out_elems * size_of::<f32>(), "mla_vup_gate out")?;

    let use_tensor = match backend {
        MlaBackend::Auto => shape.tokens > 8 && encoder.device().supports_mla_tensor(),
        MlaBackend::UniversalMma => false,
        MlaBackend::TensorOps => {
            if !encoder.device().supports_mla_tensor() {
                return Err(GpuError::MissingKernel(
                    MLA_VUP_GATE_Q8_TENSOR_KERNEL.to_owned(),
                ));
            }
            true
        }
    };

    let params = shape.to_params();
    encoder.bind(0, ctx);

    // On non-TensorOps (Apple8) devices, `mla_vup_gate_q8_mma` beats `_decode`
    // for `M = 4..=8` (`3.89 -> 3.01 ms/verify` across 42 layers), whereas
    // `mla_prep_q_q8_mma` regresses (`1.86 -> 2.35 ms/verify`) so `prep_q`
    // intentionally keeps `decode_cutoff = 8`.
    let decode_cutoff =
        if matches!(backend, MlaBackend::Auto) && encoder.device().supports_mla_tensor() {
            8
        } else {
            3
        };
    if shape.tokens <= decode_cutoff && !matches!(backend, MlaBackend::TensorOps) {
        let kernel = match unembed_out {
            MlaQuantWeight::Q8G64 {
                packed,
                scales,
                biases,
            } => {
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, linear_gate);
                encoder.bind(5, out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_VUP_GATE_Q8_DECODE_KERNEL
            }
            MlaQuantWeight::Q4G64 {
                packed,
                scales,
                biases,
            } => {
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, linear_gate);
                encoder.bind(5, out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_VUP_GATE_Q4_DECODE_KERNEL
            }
            MlaQuantWeight::Bf16 { weights } => {
                encoder.bind(1, weights);
                encoder.bind(2, linear_gate);
                encoder.bind(3, out);
                encoder.set_bytes(4, params.as_bytes());
                MLA_VUP_GATE_BF16_DECODE_KERNEL
            }
        };
        encoder.dispatch_threadgroups(kernel, shape.v_head_dim.div_ceil(8), shape.num_heads, 256)
    } else {
        let kernel = match (unembed_out, use_tensor) {
            (
                MlaQuantWeight::Q8G64 {
                    packed,
                    scales,
                    biases,
                },
                false,
            ) => {
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, linear_gate);
                encoder.bind(5, out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_VUP_GATE_Q8_MMA_KERNEL
            }
            (
                MlaQuantWeight::Q8G64 {
                    packed,
                    scales,
                    biases,
                },
                true,
            ) => {
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, linear_gate);
                encoder.bind(5, out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_VUP_GATE_Q8_TENSOR_KERNEL
            }
            (
                MlaQuantWeight::Q4G64 {
                    packed,
                    scales,
                    biases,
                },
                false,
            ) => {
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, linear_gate);
                encoder.bind(5, out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_VUP_GATE_Q4_MMA_KERNEL
            }
            (
                MlaQuantWeight::Q4G64 {
                    packed,
                    scales,
                    biases,
                },
                true,
            ) => {
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, linear_gate);
                encoder.bind(5, out);
                encoder.set_bytes(6, params.as_bytes());
                MLA_VUP_GATE_Q4_TENSOR_KERNEL
            }
            (MlaQuantWeight::Bf16 { weights }, false) => {
                encoder.bind(1, weights);
                encoder.bind(2, linear_gate);
                encoder.bind(3, out);
                encoder.set_bytes(4, params.as_bytes());
                MLA_VUP_GATE_BF16_MMA_KERNEL
            }
            (MlaQuantWeight::Bf16 { weights }, true) => {
                encoder.bind(1, weights);
                encoder.bind(2, linear_gate);
                encoder.bind(3, out);
                encoder.set_bytes(4, params.as_bytes());
                MLA_VUP_GATE_BF16_TENSOR_KERNEL
            }
        };
        encoder.dispatch_threadgroups_3d(
            kernel,
            shape.v_head_dim.div_ceil(64),
            shape.tokens.div_ceil(32),
            shape.num_heads,
            128,
        )
    }
}

// ============================================================================
// Trailing YaRN RoPE, Ratio-2 KV Compressor, Hybrid SWA+Compressed KV Attention,
// Batched Grouped Output Linear & [T, G, D] <-> [G, T, D] Transpose
// ============================================================================

/// Compute the YaRN `attn_factor` that cancels `1 + 0.1 * ln(1 / freq_scale)` so
/// effective `cos`/`sin` amplitude remains `1.0` (matching `dsv4_rope_attn_factor`).
pub fn yarn_cancel_mscale_attn_factor(freq_scale: f32, ext_factor: f32) -> f32 {
    if ext_factor == 0.0 || !freq_scale.is_finite() || freq_scale <= 0.0 {
        1.0
    } else {
        let denom = 1.0 + 0.1 * (1.0 / freq_scale).ln();
        if !denom.is_finite() || denom <= 1.0e-6 {
            1.0
        } else {
            1.0 / denom
        }
    }
}

/// YaRN / plain frequency scaling parameters for trailing interleaved RoPE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnRopeConfig {
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub orig_ctx: usize,
}

impl YarnRopeConfig {
    /// Plain RoPE configuration (`ext_factor = 0`, `freq_scale = 1`, `attn_factor = 1`).
    pub const fn plain(freq_base: f32) -> Self {
        Self {
            freq_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 0.0,
            beta_slow: 0.0,
            orig_ctx: 0,
        }
    }

    /// YaRN RoPE configuration with caller-supplied `attn_factor` (pass
    /// [`yarn_cancel_mscale_attn_factor`] to keep effective amplitude `1.0`).
    pub const fn yarn(
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        orig_ctx: usize,
    ) -> Self {
        Self {
            freq_base,
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast,
            beta_slow,
            orig_ctx,
        }
    }

    fn validate(&self) -> Result<(), GpuError> {
        if !self.freq_base.is_finite() || self.freq_base <= 1.0 {
            return Err(GpuError::Encode(format!(
                "YarnRopeConfig requires freq_base > 1.0, got {}",
                self.freq_base
            )));
        }
        if !self.freq_scale.is_finite() || self.freq_scale <= 0.0 {
            return Err(GpuError::Encode(format!(
                "YarnRopeConfig requires positive finite freq_scale, got {}",
                self.freq_scale
            )));
        }
        if !self.ext_factor.is_finite()
            || !self.attn_factor.is_finite()
            || !self.beta_fast.is_finite()
            || !self.beta_slow.is_finite()
        {
            return Err(GpuError::Encode(
                "YarnRopeConfig requires finite scaling parameters".to_owned(),
            ));
        }
        if self.ext_factor != 0.0
            && (self.orig_ctx == 0 || self.beta_fast <= 0.0 || self.beta_slow <= 0.0)
        {
            return Err(GpuError::Encode(
                "YarnRopeConfig with ext_factor != 0 requires orig_ctx > 0 and positive beta_fast/beta_slow"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Shape descriptor for trailing interleaved YaRN RoPE (forward or inverse).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailingYarnRopeShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub pos_offset: usize,
    pub head_stride: usize,
    pub token_stride: usize,
    pub inverse: bool,
    pub yarn: YarnRopeConfig,
}

impl TrailingYarnRopeShape {
    /// Construct a contiguous `[tokens, num_heads, head_dim]` trailing YaRN RoPE shape.
    pub fn contiguous(
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        inverse: bool,
        yarn: YarnRopeConfig,
    ) -> Result<Self, GpuError> {
        let token_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| GpuError::Encode("TrailingYarnRopeShape stride overflow".to_owned()))?;
        let s = Self {
            tokens,
            num_heads,
            head_dim,
            rotary_dim,
            pos_offset,
            head_stride: head_dim,
            token_stride,
            inverse,
            yarn,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return Err(GpuError::Encode(
                "TrailingYarnRopeShape requires non-zero tokens, num_heads, and head_dim"
                    .to_owned(),
            ));
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
        {
            return Err(GpuError::Encode(format!(
                "TrailingYarnRopeShape rotary_dim ({}) must be non-zero, even, and <= head_dim ({})",
                self.rotary_dim, self.head_dim
            )));
        }
        if self.head_stride < self.head_dim || self.token_stride < self.num_heads * self.head_stride
        {
            return Err(GpuError::Encode(
                "TrailingYarnRopeShape strides are smaller than logical extents".to_owned(),
            ));
        }
        self.yarn.validate()
    }

    fn required_elements(&self) -> Result<usize, GpuError> {
        (self.tokens - 1)
            .checked_mul(self.token_stride)
            .and_then(|v| v.checked_add((self.num_heads - 1) * self.head_stride + self.head_dim))
            .ok_or_else(|| {
                GpuError::Encode("TrailingYarnRopeShape element span overflow".to_owned())
            })
    }

    const fn to_params(self, use_positions: bool) -> TrailingYarnRopeParams {
        let flags = (self.inverse as u32) | ((use_positions as u32) << 1);
        TrailingYarnRopeParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            head_dim: self.head_dim as u32,
            rotary_dim: self.rotary_dim as u32,
            pos_offset: self.pos_offset as u32,
            head_stride: self.head_stride as u32,
            token_stride: self.token_stride as u32,
            flags,
            freq_base: self.yarn.freq_base,
            freq_scale: self.yarn.freq_scale,
            ext_factor: self.yarn.ext_factor,
            attn_factor: self.yarn.attn_factor,
            beta_fast: self.yarn.beta_fast,
            beta_slow: self.yarn.beta_slow,
            orig_ctx: self.yarn.orig_ctx as u32,
            pad0: 0,
        }
    }
}

/// KV cache element precision for compressed/hybrid single-head attention kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridKvDtype {
    F16,
    F32,
}

impl HybridKvDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
        }
    }
}

/// Shape descriptor for `ratio = 2` gated softmax KV compression + RMSNorm + optional YaRN RoPE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvCompressPool2Shape {
    pub tokens: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub has_carry: bool,
    pub pos_base: usize,
    pub dst_slot_base: usize,
    pub comp_row_stride: usize,
    pub eps: f32,
    pub yarn: YarnRopeConfig,
}

impl KvCompressPool2Shape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        head_dim: usize,
        rotary_dim: usize,
        has_carry: bool,
        pos_base: usize,
        dst_slot_base: usize,
        comp_row_stride: usize,
        eps: f32,
        yarn: YarnRopeConfig,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            head_dim,
            rotary_dim,
            has_carry,
            pos_base,
            dst_slot_base,
            comp_row_stride,
            eps,
            yarn,
        };
        s.validate()?;
        Ok(s)
    }

    /// Number of completed `ratio = 2` pairs produced by this call.
    pub const fn num_pairs(&self) -> usize {
        (self.tokens + (self.has_carry as usize)) / 2
    }

    /// Whether a trailing odd token remains and must be saved into carry-over buffers.
    pub const fn has_tail_carry(&self) -> bool {
        (self.tokens + (self.has_carry as usize)) % 2 == 1
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0 || self.head_dim == 0 || self.head_dim > MAX_KV_COMPRESS_HEAD_DIM {
            return Err(GpuError::Encode(format!(
                "KvCompressPool2Shape invalid tokens={} or head_dim={} (max {MAX_KV_COMPRESS_HEAD_DIM})",
                self.tokens, self.head_dim
            )));
        }
        if self.rotary_dim > self.head_dim || !self.rotary_dim.is_multiple_of(2) {
            return Err(GpuError::Encode(format!(
                "KvCompressPool2Shape rotary_dim ({}) must be even and <= head_dim ({})",
                self.rotary_dim, self.head_dim
            )));
        }
        if self.comp_row_stride < self.head_dim {
            return Err(GpuError::Encode(format!(
                "KvCompressPool2Shape comp_row_stride ({}) < head_dim ({})",
                self.comp_row_stride, self.head_dim
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(GpuError::Encode(format!(
                "KvCompressPool2Shape requires positive finite eps, got {}",
                self.eps
            )));
        }
        self.yarn.validate()
    }

    const fn to_params(self, write_roped_kv: bool) -> KvCompressPool2Params {
        KvCompressPool2Params {
            tokens: self.tokens as u32,
            head_dim: self.head_dim as u32,
            rotary_dim: self.rotary_dim as u32,
            has_carry: self.has_carry as u32,
            num_pairs: self.num_pairs() as u32,
            pos_base: self.pos_base as u32,
            dst_slot_base: self.dst_slot_base as u32,
            comp_row_stride: self.comp_row_stride as u32,
            flags: write_roped_kv as u32,
            eps: self.eps,
            freq_base: self.yarn.freq_base,
            freq_scale: self.yarn.freq_scale,
            ext_factor: self.yarn.ext_factor,
            attn_factor: self.yarn.attn_factor,
            beta_fast: self.yarn.beta_fast,
            beta_slow: self.yarn.beta_slow,
            orig_ctx: self.yarn.orig_ctx as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

/// Compressed KV attendance mode for [`encode_hybrid_kv_attn`].
#[derive(Clone, Copy)]
pub enum HybridKvAttnMode<'a> {
    /// Raw SWA window only (`ratio == 0`).
    SwaOnly,
    /// Simultaneous SWA window + all visible compressed entries `0..(pos_q + 1) / compress_ratio`.
    SwaPlusDenseComp {
        comp_kv: &'a Buffer,
        compress_ratio: usize,
        comp_capacity: usize,
        comp_row_stride: usize,
    },
    /// Simultaneous SWA window + sparse selected compressed indices `sel_indices[t, 0..sel_counts[t]]`.
    SwaPlusSparseComp {
        comp_kv: &'a Buffer,
        compress_ratio: usize,
        comp_capacity: usize,
        comp_row_stride: usize,
        sel_indices: &'a Buffer,
        sel_counts: &'a Buffer,
        sel_stride: usize,
    },
    /// Non-causal block-uniform SWA: every query `t in 0..tokens` attends over
    /// main-track SWA ring positions `[p0.saturating_sub(sliding_window), p0)` plus
    /// all `block_len` contiguous temporary block keys `[0..block_len)` in `block_kv`,
    /// without mutating the main-track SWA ring.
    BlockUniformSwa {
        block_kv: &'a Buffer,
        block_len: usize,
        block_row_stride: usize,
    },
}

/// Shape descriptor for simultaneous SWA + compressed KV single-head (`K == V`) attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridKvAttnShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub p0: usize,
    pub sliding_window: usize,
    pub raw_ring_capacity: usize,
    pub raw_row_stride: usize,
    pub scale: f32,
}

impl HybridKvAttnShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        p0: usize,
        sliding_window: usize,
        raw_ring_capacity: usize,
        raw_row_stride: usize,
        scale: f32,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            num_heads,
            head_dim,
            p0,
            sliding_window,
            raw_ring_capacity,
            raw_row_stride,
            scale,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0
            || self.num_heads == 0
            || self.head_dim == 0
            || self.head_dim > MAX_HYBRID_KV_HEAD_DIM
        {
            return Err(GpuError::Encode(format!(
                "HybridKvAttnShape invalid dims: tokens={}, num_heads={}, head_dim={} (max {MAX_HYBRID_KV_HEAD_DIM})",
                self.tokens, self.num_heads, self.head_dim
            )));
        }
        if self.sliding_window == 0 {
            return Err(GpuError::Encode(
                "HybridKvAttnShape requires non-zero sliding_window".to_owned(),
            ));
        }
        if self.raw_row_stride < self.head_dim {
            return Err(GpuError::Encode(format!(
                "HybridKvAttnShape raw_row_stride ({}) < head_dim ({})",
                self.raw_row_stride, self.head_dim
            )));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(GpuError::Encode(format!(
                "HybridKvAttnShape requires positive finite scale, got {}",
                self.scale
            )));
        }
        Ok(())
    }
}

/// Weight format for [`encode_grouped_linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupedLinearWeightDtype {
    F32,
    F16,
    Bf16,
}

impl GroupedLinearWeightDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => size_of::<f32>(),
            Self::F16 | Self::Bf16 => size_of::<u16>(),
        }
    }
}

/// Shape descriptor for batched grouped output linear `[T, G, group_in_dim] x [G, group_out_dim, group_in_dim] -> [T, G, group_out_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedLinearShape {
    pub tokens: usize,
    pub num_groups: usize,
    pub group_in_dim: usize,
    pub group_out_dim: usize,
}

impl GroupedLinearShape {
    pub fn new(
        tokens: usize,
        num_groups: usize,
        group_in_dim: usize,
        group_out_dim: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_groups == 0 || group_in_dim == 0 || group_out_dim == 0 {
            return Err(GpuError::Encode(
                "GroupedLinearShape requires non-zero dimensions".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_groups,
            group_in_dim,
            group_out_dim,
        })
    }
}

metal_params! {
    /// Mirrors `struct TrailingYarnRopeParams` in `crates/metal/kernels/nn_mla.metal`.
    struct TrailingYarnRopeParams {
        tokens: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos_offset: u32,
        head_stride: u32,
        token_stride: u32,
        flags: u32,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        orig_ctx: u32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct KvCompressPool2Params` in `crates/metal/kernels/nn_mla.metal`.
    struct KvCompressPool2Params {
        tokens: u32,
        head_dim: u32,
        rotary_dim: u32,
        has_carry: u32,
        num_pairs: u32,
        pos_base: u32,
        dst_slot_base: u32,
        comp_row_stride: u32,
        flags: u32,
        eps: f32,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        orig_ctx: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct KvCompressCarryParams` in `crates/metal/kernels/nn_mla.metal`.
    struct KvCompressCarryParams {
        src_token: u32,
        head_dim: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct HybridKvAttnParams` in `crates/metal/kernels/nn_mla.metal`.
    /// `flags`: bit 0 = explicit `positions`, bit 1 = in-TG 4-SG `splitk_decode`.
    struct HybridKvAttnParams {
        tokens: u32,
        num_heads: u32,
        head_dim: u32,
        p0: u32,
        mode: u32,
        sliding_window: u32,
        raw_ring_capacity: u32,
        raw_row_stride: u32,
        compress_ratio: u32,
        comp_capacity: u32,
        comp_row_stride: u32,
        sel_stride: u32,
        flags: u32,
        scale: f32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct GroupedLinearParams` in `crates/metal/kernels/nn_mla.metal`.
    struct GroupedLinearParams {
        tokens: u32,
        num_groups: u32,
        group_in_dim: u32,
        group_out_dim: u32,
    }
}

metal_params! {
    /// Mirrors `struct TransposeTgdParams` in `crates/metal/kernels/nn_mla.metal`.
    struct TransposeTgdParams {
        tokens: u32,
        num_groups: u32,
        dim: u32,
        pad0: u32,
    }
}

const _: () = {
    assert!(size_of::<TrailingYarnRopeParams>() == 64);
    assert!(size_of::<KvCompressPool2Params>() == 80);
    assert!(size_of::<KvCompressCarryParams>() == 16);
    assert!(size_of::<HybridKvAttnParams>() == 64);
    assert!(size_of::<GroupedLinearParams>() == 16);
    assert!(size_of::<TransposeTgdParams>() == 16);
};

/// Encode trailing interleaved YaRN RoPE (forward or inverse) on FP32 `[T, NH, head_dim]`.
///
/// Safe for in-place execution (`src == dst`). Pass `positions = Some(buf)` (`[T] i32`)
/// to supply explicit per-token positions, or `None` to use `shape.pos_offset + t`.
pub fn encode_rope_trailing_yarn_f32(
    encoder: &Encoder<'_>,
    shape: TrailingYarnRopeShape,
    src: &Buffer,
    positions: Option<&Buffer>,
    dst: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let min_bytes = shape.required_elements()? * size_of::<f32>();
    check_min_bytes(src, min_bytes, "rope_trailing_yarn_f32 src")?;
    check_min_bytes(dst, min_bytes, "rope_trailing_yarn_f32 dst")?;
    if let Some(pos) = positions {
        check_min_bytes(
            pos,
            shape.tokens * size_of::<i32>(),
            "rope_trailing_yarn_f32 positions",
        )?;
    }
    let pos_buf = positions.unwrap_or(src);
    let params = shape.to_params(positions.is_some());
    encoder.bind(0, src);
    encoder.bind(1, pos_buf);
    encoder.bind(2, dst);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_1d(
        ROPE_TRAILING_YARN_F32_KERNEL,
        shape.tokens * shape.num_heads * shape.head_dim,
    )
}

/// Encode trailing interleaved YaRN RoPE (forward or inverse) on FP16 `[T, NH, head_dim]`.
pub fn encode_rope_trailing_yarn_f16(
    encoder: &Encoder<'_>,
    shape: TrailingYarnRopeShape,
    src: &Buffer,
    positions: Option<&Buffer>,
    dst: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let min_bytes = shape.required_elements()? * size_of::<u16>();
    check_min_bytes(src, min_bytes, "rope_trailing_yarn_f16 src")?;
    check_min_bytes(dst, min_bytes, "rope_trailing_yarn_f16 dst")?;
    if let Some(pos) = positions {
        check_min_bytes(
            pos,
            shape.tokens * size_of::<i32>(),
            "rope_trailing_yarn_f16 positions",
        )?;
    }
    let pos_buf = positions.unwrap_or(src);
    let params = shape.to_params(positions.is_some());
    encoder.bind(0, src);
    encoder.bind(1, pos_buf);
    encoder.bind(2, dst);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_1d(
        ROPE_TRAILING_YARN_F16_KERNEL,
        shape.tokens * shape.num_heads * shape.head_dim,
    )
}

/// Encode `ratio = 2` gated softmax KV compression + RMSNorm + optional trailing YaRN RoPE
/// write + race-free odd-token carry-over update.
///
/// - Writes pre-RoPE normed latents to `comp_normed_out [num_pairs, head_dim]` (FP32).
/// - When `comp_kv_out = Some((buf, dtype))`, also writes post-YaRN-RoPE compressed KV rows
///   at `dst_slot_base + j` (`pos = pos_base + 2 * j`).
/// - When `(tokens + has_carry) % 2 == 1`, persists the trailing odd token into
///   `carry_kv` and `carry_score` in a serialized follow-up dispatch (zero CPU sync).
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_compress_gated_pool2(
    encoder: &Encoder<'_>,
    shape: KvCompressPool2Shape,
    comp_raw: &Buffer,
    gate_logits: &Buffer,
    carry_kv: &Buffer,
    carry_score: &Buffer,
    norm_w: &Buffer,
    comp_normed_out: &Buffer,
    comp_kv_out: Option<(&Buffer, HybridKvDtype)>,
) -> Result<(), GpuError> {
    shape.validate()?;
    let raw_bytes = shape.tokens * shape.head_dim * size_of::<f32>();
    let row_bytes = shape.head_dim * size_of::<f32>();
    check_min_bytes(comp_raw, raw_bytes, "kv_compress comp_raw")?;
    check_min_bytes(gate_logits, raw_bytes, "kv_compress gate_logits")?;
    check_min_bytes(carry_kv, row_bytes, "kv_compress carry_kv")?;
    check_min_bytes(carry_score, row_bytes, "kv_compress carry_score")?;
    check_min_bytes(norm_w, row_bytes, "kv_compress norm_w")?;

    let num_pairs = shape.num_pairs();
    if num_pairs > 0 {
        check_min_bytes(
            comp_normed_out,
            num_pairs * row_bytes,
            "kv_compress comp_normed_out",
        )?;
        let (kv_buf, kv_dtype, write_kv) = match comp_kv_out {
            Some((buf, dtype)) => {
                let min_slots = shape.dst_slot_base + num_pairs;
                check_min_bytes(
                    buf,
                    min_slots * shape.comp_row_stride * dtype.elem_bytes(),
                    "kv_compress comp_kv_out",
                )?;
                (buf, dtype, true)
            }
            None => (comp_normed_out, HybridKvDtype::F32, false),
        };
        let params = shape.to_params(write_kv);
        encoder.bind(0, comp_raw);
        encoder.bind(1, gate_logits);
        encoder.bind(2, carry_kv);
        encoder.bind(3, carry_score);
        encoder.bind(4, norm_w);
        encoder.bind(5, comp_normed_out);
        encoder.bind(6, kv_buf);
        encoder.set_bytes(7, params.as_bytes());
        let kernel = match kv_dtype {
            HybridKvDtype::F32 => KV_COMPRESS_GATED_POOL2_F32_KERNEL,
            HybridKvDtype::F16 => KV_COMPRESS_GATED_POOL2_F16_KERNEL,
        };
        encoder.dispatch_threadgroups(kernel, num_pairs, 1, 256)?;
    }

    if shape.has_tail_carry() {
        let carry_params = KvCompressCarryParams {
            src_token: (shape.tokens - 1) as u32,
            head_dim: shape.head_dim as u32,
            pad0: 0,
            pad1: 0,
        };
        encoder.bind(0, comp_raw);
        encoder.bind(1, gate_logits);
        encoder.bind(2, carry_kv);
        encoder.bind(3, carry_score);
        encoder.set_bytes(4, carry_params.as_bytes());
        encoder.dispatch_1d(KV_COMPRESS_SAVE_CARRY_F32_KERNEL, shape.head_dim)?;
    }

    Ok(())
}

/// Encode simultaneous SWA-ring + shared compressed KV single-head (`K == V`) attention
/// with FP32 per-query-head `attn_sinks`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hybrid_kv_attn(
    encoder: &Encoder<'_>,
    shape: HybridKvAttnShape,
    kv_dtype: HybridKvDtype,
    mode: HybridKvAttnMode<'_>,
    q_f32: &Buffer,
    raw_kv: &Buffer,
    attn_sinks_f32: &Buffer,
    positions: Option<&Buffer>,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let q_bytes = shape.tokens * shape.num_heads * shape.head_dim * size_of::<f32>();
    check_min_bytes(q_f32, q_bytes, "hybrid_kv_attn q_f32")?;
    check_min_bytes(out_f32, q_bytes, "hybrid_kv_attn out_f32")?;
    check_min_bytes(
        attn_sinks_f32,
        shape.num_heads * size_of::<f32>(),
        "hybrid_kv_attn attn_sinks_f32",
    )?;
    if let Some(pos) = positions {
        check_min_bytes(
            pos,
            shape.tokens * size_of::<i32>(),
            "hybrid_kv_attn positions",
        )?;
    }
    let min_raw_slots = if shape.raw_ring_capacity > 0 {
        shape.raw_ring_capacity
    } else if positions.is_none() {
        shape.p0 + shape.tokens
    } else {
        1
    };
    check_min_bytes(
        raw_kv,
        min_raw_slots * shape.raw_row_stride * kv_dtype.elem_bytes(),
        "hybrid_kv_attn raw_kv",
    )?;

    let (
        mode_id,
        comp_kv,
        compress_ratio,
        comp_capacity,
        comp_row_stride,
        sel_indices,
        sel_counts,
        sel_stride,
    ) = match mode {
        HybridKvAttnMode::SwaOnly => (
            0u32,
            raw_kv,
            0usize,
            0usize,
            shape.raw_row_stride,
            attn_sinks_f32,
            attn_sinks_f32,
            0usize,
        ),
        HybridKvAttnMode::SwaPlusDenseComp {
            comp_kv,
            compress_ratio,
            comp_capacity,
            comp_row_stride,
        } => {
            if compress_ratio == 0 || comp_row_stride < shape.head_dim {
                return Err(GpuError::Encode(
                    "hybrid_kv_attn dense comp requires compress_ratio > 0 and comp_row_stride >= head_dim"
                        .to_owned(),
                ));
            }
            if comp_capacity > 0 {
                check_min_bytes(
                    comp_kv,
                    comp_capacity * comp_row_stride * kv_dtype.elem_bytes(),
                    "hybrid_kv_attn comp_kv",
                )?;
            }
            (
                1u32,
                comp_kv,
                compress_ratio,
                comp_capacity,
                comp_row_stride,
                attn_sinks_f32,
                attn_sinks_f32,
                0usize,
            )
        }
        HybridKvAttnMode::SwaPlusSparseComp {
            comp_kv,
            compress_ratio,
            comp_capacity,
            comp_row_stride,
            sel_indices,
            sel_counts,
            sel_stride,
        } => {
            if compress_ratio == 0 || comp_row_stride < shape.head_dim || sel_stride == 0 {
                return Err(GpuError::Encode(
                    "hybrid_kv_attn sparse comp requires compress_ratio > 0, comp_row_stride >= head_dim, and sel_stride > 0"
                        .to_owned(),
                ));
            }
            if comp_capacity > 0 {
                check_min_bytes(
                    comp_kv,
                    comp_capacity * comp_row_stride * kv_dtype.elem_bytes(),
                    "hybrid_kv_attn comp_kv",
                )?;
            }
            check_min_bytes(
                sel_indices,
                shape.tokens * sel_stride * size_of::<i32>(),
                "hybrid_kv_attn sel_indices",
            )?;
            check_min_bytes(
                sel_counts,
                shape.tokens * size_of::<i32>(),
                "hybrid_kv_attn sel_counts",
            )?;
            (
                2u32,
                comp_kv,
                compress_ratio,
                comp_capacity,
                comp_row_stride,
                sel_indices,
                sel_counts,
                sel_stride,
            )
        }
        HybridKvAttnMode::BlockUniformSwa {
            block_kv,
            block_len,
            block_row_stride,
        } => {
            if positions.is_some() {
                return Err(GpuError::Encode(
                    "hybrid_kv_attn BlockUniformSwa does not support explicit positions".to_owned(),
                ));
            }
            if shape.raw_ring_capacity < shape.sliding_window {
                return Err(GpuError::Encode(format!(
                    "hybrid_kv_attn BlockUniformSwa requires raw_ring_capacity ({}) >= sliding_window ({})",
                    shape.raw_ring_capacity, shape.sliding_window
                )));
            }
            if block_len != shape.tokens || block_row_stride < shape.head_dim {
                return Err(GpuError::Encode(format!(
                    "hybrid_kv_attn BlockUniformSwa requires block_len ({block_len}) == tokens ({}) and block_row_stride ({block_row_stride}) >= head_dim ({})",
                    shape.tokens, shape.head_dim
                )));
            }
            check_min_bytes(
                block_kv,
                block_len * block_row_stride * kv_dtype.elem_bytes(),
                "hybrid_kv_attn block_kv",
            )?;
            (
                3u32,
                block_kv,
                0usize,
                block_len,
                block_row_stride,
                attn_sinks_f32,
                attn_sinks_f32,
                0usize,
            )
        }
    };

    let vec4_ok = shape.head_dim.is_multiple_of(4)
        && shape.raw_row_stride.is_multiple_of(4)
        && comp_row_stride.is_multiple_of(4);
    let splitk_decode = mode_id != 3 && vec4_ok && shape.tokens <= 2 && shape.num_heads >= 16;

    let pos_buf = positions.unwrap_or(attn_sinks_f32);
    let params = HybridKvAttnParams {
        tokens: shape.tokens as u32,
        num_heads: shape.num_heads as u32,
        head_dim: shape.head_dim as u32,
        p0: shape.p0 as u32,
        mode: mode_id,
        sliding_window: shape.sliding_window as u32,
        raw_ring_capacity: shape.raw_ring_capacity as u32,
        raw_row_stride: shape.raw_row_stride as u32,
        compress_ratio: compress_ratio as u32,
        comp_capacity: comp_capacity as u32,
        comp_row_stride: comp_row_stride as u32,
        sel_stride: sel_stride as u32,
        flags: u32::from(positions.is_some()) | (u32::from(splitk_decode) << 1),
        scale: shape.scale,
        pad0: 0,
        pad1: 0,
    };

    encoder.bind(0, q_f32);
    encoder.bind(1, raw_kv);
    encoder.bind(2, comp_kv);
    encoder.bind(3, attn_sinks_f32);
    encoder.bind(4, sel_indices);
    encoder.bind(5, sel_counts);
    encoder.bind(6, pos_buf);
    encoder.bind(7, out_f32);
    encoder.set_bytes(8, params.as_bytes());
    let kernel = match kv_dtype {
        HybridKvDtype::F16 => HYBRID_KV_ATTN_F16_KERNEL,
        HybridKvDtype::F32 => HYBRID_KV_ATTN_F32_KERNEL,
    };
    if splitk_decode {
        // In-TG 4-simdgroup Split-K decode dispatch: `64 TGs x 4 SGs = 256 SGs`
        // across 60 Apple8 cores (4.3 SGs/core) hiding L2 + exp() latency.
        encoder.dispatch_threadgroups(kernel, shape.num_heads, shape.tokens, 128)
    } else {
        encoder.dispatch_threadgroups(kernel, shape.num_heads.div_ceil(4), shape.tokens, 128)
    }
}

/// Encode batched grouped linear `out[t, g, o] = sum_k x[t, g, k] * w[g, o, k]`
/// for FP32, FP16, or BF16 weights (`[num_groups, group_out_dim, group_in_dim]`).
pub fn encode_grouped_linear(
    encoder: &Encoder<'_>,
    shape: GroupedLinearShape,
    weight_dtype: GroupedLinearWeightDtype,
    x_f32: &Buffer,
    weights: &Buffer,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens == 0
        || shape.num_groups == 0
        || shape.group_in_dim == 0
        || shape.group_out_dim == 0
    {
        return Err(GpuError::Encode(
            "encode_grouped_linear requires non-zero dimensions".to_owned(),
        ));
    }
    check_min_bytes(
        x_f32,
        shape.tokens * shape.num_groups * shape.group_in_dim * size_of::<f32>(),
        "grouped_linear x_f32",
    )?;
    check_min_bytes(
        weights,
        shape.num_groups * shape.group_out_dim * shape.group_in_dim * weight_dtype.elem_bytes(),
        "grouped_linear weights",
    )?;
    check_min_bytes(
        out_f32,
        shape.tokens * shape.num_groups * shape.group_out_dim * size_of::<f32>(),
        "grouped_linear out_f32",
    )?;

    let params = GroupedLinearParams {
        tokens: shape.tokens as u32,
        num_groups: shape.num_groups as u32,
        group_in_dim: shape.group_in_dim as u32,
        group_out_dim: shape.group_out_dim as u32,
    };
    encoder.bind(0, x_f32);
    encoder.bind(1, weights);
    encoder.bind(2, out_f32);
    encoder.set_bytes(3, params.as_bytes());
    let kernel = match weight_dtype {
        GroupedLinearWeightDtype::F32 => GROUPED_LINEAR_F32_KERNEL,
        GroupedLinearWeightDtype::F16 => GROUPED_LINEAR_F16_KERNEL,
        GroupedLinearWeightDtype::Bf16 => GROUPED_LINEAR_BF16_KERNEL,
    };
    encoder.dispatch_threadgroups_3d(
        kernel,
        shape.group_out_dim.div_ceil(8),
        shape.tokens.div_ceil(4),
        shape.num_groups,
        256,
    )
}

/// Transpose FP32 `[tokens, num_groups, dim]` into `[num_groups, tokens, dim]` so
/// per-group quantized linear ops can run on contiguous `[tokens, dim]` slices.
pub fn encode_transpose_tgd_to_gtd_f32(
    encoder: &Encoder<'_>,
    tokens: usize,
    num_groups: usize,
    dim: usize,
    src_f32: &Buffer,
    dst_f32: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || num_groups == 0 || dim == 0 {
        return Err(GpuError::Encode(
            "encode_transpose_tgd_to_gtd_f32 requires non-zero dimensions".to_owned(),
        ));
    }
    let total = tokens * num_groups * dim;
    let bytes = total * size_of::<f32>();
    check_min_bytes(src_f32, bytes, "transpose_tgd_to_gtd src_f32")?;
    check_min_bytes(dst_f32, bytes, "transpose_tgd_to_gtd dst_f32")?;
    let params = TransposeTgdParams {
        tokens: tokens as u32,
        num_groups: num_groups as u32,
        dim: dim as u32,
        pad0: 0,
    };
    encoder.bind(0, src_f32);
    encoder.bind(1, dst_f32);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_1d(TRANSPOSE_TGD_TO_GTD_F32_KERNEL, total)
}

/// Transpose FP32 `[num_groups, tokens, dim]` back into `[tokens, num_groups, dim]`.
pub fn encode_transpose_gtd_to_tgd_f32(
    encoder: &Encoder<'_>,
    tokens: usize,
    num_groups: usize,
    dim: usize,
    src_f32: &Buffer,
    dst_f32: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || num_groups == 0 || dim == 0 {
        return Err(GpuError::Encode(
            "encode_transpose_gtd_to_tgd_f32 requires non-zero dimensions".to_owned(),
        ));
    }
    let total = tokens * num_groups * dim;
    let bytes = total * size_of::<f32>();
    check_min_bytes(src_f32, bytes, "transpose_gtd_to_tgd src_f32")?;
    check_min_bytes(dst_f32, bytes, "transpose_gtd_to_tgd dst_f32")?;
    let params = TransposeTgdParams {
        tokens: tokens as u32,
        num_groups: num_groups as u32,
        dim: dim as u32,
        pad0: 0,
    };
    encoder.bind(0, src_f32);
    encoder.bind(1, dst_f32);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_1d(TRANSPOSE_GTD_TO_TGD_F32_KERNEL, total)
}
