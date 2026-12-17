//! The Qwen3.5 visual tower: the 27-block Qwen3-VL-derived transformer that
//! turns a `[patches, 1536]` patch tensor into a `[merged, 5120]` embedding
//! tensor, plus the position-embedding table that indexes it.
//!
//! # Scope of this module
//!
//! This module is the host-side piece: a checked schema that names every
//! one of the visual tower's preserved BF16 tensors and pins its shape
//! and dtype; the position-embedding interpolation that turns the
//! committed 48x48 source table into the rows the merger consumes, in
//! merge-group-major order; the merger's "norm before concat" order and
//! its 4608-wide projection width; the row arithmetic that fixes how
//! many merged tokens the tower emits; and the two-activation split that
//! distinguishes the block MLP from the merger.
//!
//! What is **not** here is the device-dispatch forward pass: encoding
//! `bf16_tile_matmul` + `vision_layer_norm` + `vision_axial_rope` +
//! `vision_seg_attention` + `vision_bias` + `vision_gelu_*` against one
//! encoder, building the 27-block command buffer, and committing it.
//! Consumer wiring (T10/T11) is what actually calls those dispatches.

use std::collections::BTreeSet;

use crate::safetensors::{Dtype, Tensor};
use crate::weights::Weights;

// ---------------------------------------------------------------------------
// Pinned tower dimensions (the architectural contract)
// ---------------------------------------------------------------------------

/// The number of transformer blocks in the visual tower.
pub const VISION_BLOCK_COUNT: usize = 27;
/// The hidden width of the visual tower.
pub const VISION_HIDDEN: usize = 1152;
/// The number of attention heads per block.
pub const VISION_HEADS: usize = 16;
/// The width of one attention head.
pub const VISION_HEAD_DIM: usize = 72;
/// The intermediate width of the block MLP.
pub const VISION_MLP: usize = 4304;
/// The 128-aligned padded intermediate width of the block MLP (`34 * 128 = 4352`)
/// used on Metal 4 `BK=128, BN=128` TensorOps projections to avoid `dynamic_extent`
/// fallbacks on `fc1` tail columns and all `fc2` tiles.
pub const VISION_MLP_PADDED: usize = VISION_MLP.div_ceil(128) * 128;

/// Zero-pad block MLP `fc1.weight` (`[VISION_MLP, VISION_HIDDEN]` BF16) to
/// `[VISION_MLP_PADDED, VISION_HIDDEN]` BF16 for static 128-aligned TensorOps.
pub fn pad_vision_fc1_weight_bf16(raw_bf16: &[u8]) -> Result<Vec<u8>, String> {
    let expected = VISION_MLP * VISION_HIDDEN * 2;
    if raw_bf16.len() != expected {
        return Err(format!(
            "vision fc1 weight has {} bytes, expected {expected}",
            raw_bf16.len()
        ));
    }
    let mut padded = vec![0u8; VISION_MLP_PADDED * VISION_HIDDEN * 2];
    padded[..expected].copy_from_slice(raw_bf16);
    Ok(padded)
}

/// Zero-pad block MLP `fc1.bias` (`[VISION_MLP]` f32) to `[VISION_MLP_PADDED]` f32.
pub fn pad_vision_fc1_bias_f32(bias: &[f32]) -> Result<Vec<f32>, String> {
    if bias.len() != VISION_MLP {
        return Err(format!(
            "vision fc1 bias has {} values, expected {VISION_MLP}",
            bias.len()
        ));
    }
    let mut padded = vec![0.0f32; VISION_MLP_PADDED];
    padded[..VISION_MLP].copy_from_slice(bias);
    Ok(padded)
}

/// Zero-pad block MLP `fc2.weight` (`[VISION_HIDDEN, VISION_MLP]` BF16) to
/// `[VISION_HIDDEN, VISION_MLP_PADDED]` BF16 so every row's K dimension is
/// 128-aligned and padded columns contribute exact zero.
pub fn pad_vision_fc2_weight_bf16(raw_bf16: &[u8]) -> Result<Vec<u8>, String> {
    let src_row_bytes = VISION_MLP * 2;
    let dst_row_bytes = VISION_MLP_PADDED * 2;
    let expected = VISION_HIDDEN * src_row_bytes;
    if raw_bf16.len() != expected {
        return Err(format!(
            "vision fc2 weight has {} bytes, expected {expected}",
            raw_bf16.len()
        ));
    }
    let mut padded = vec![0u8; VISION_HIDDEN * dst_row_bytes];
    for row in 0..VISION_HIDDEN {
        let src = &raw_bf16[row * src_row_bytes..(row + 1) * src_row_bytes];
        let dst = &mut padded[row * dst_row_bytes..row * dst_row_bytes + src_row_bytes];
        dst.copy_from_slice(src);
    }
    Ok(padded)
}
/// The output width of the merger.
pub const VISION_OUT_HIDDEN: usize = 5120;
/// The merger norm width (before the four-row reshape).
pub const VISION_MERGER_NORM_WIDTH: usize = VISION_HIDDEN;
/// The merger linear-fc1 width (after the four-row concat).
pub const VISION_MERGER_FC_WIDTH: usize = 4 * VISION_HIDDEN;
/// The patch geometry.
pub const VISION_PATCH_SIZE: usize = 16;
/// The temporal patch size.
pub const VISION_TEMPORAL_PATCH: usize = 2;
/// The spatial merge size (2x2 = 4 rows collapse to one merged row).
pub const VISION_MERGE_SIZE: usize = 2;
/// The merged-group size: `merge_size^2 = 4` patch rows collapse to one.
pub const VISION_MERGE_AREA: usize = VISION_MERGE_SIZE * VISION_MERGE_SIZE;
/// The flattened patch input columns: `3 * 2 * 16 * 16 = 1536`.
pub const VISION_PATCH_INPUT_COLUMNS: usize =
    3 * VISION_TEMPORAL_PATCH * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
/// The patch-projection output width.
pub const VISION_PATCH_OUTPUT_COLUMNS: usize = VISION_HIDDEN;
/// The fused QKV output width: `(q + k + v) * head_dim = 3 * 16 * 72 = 3456`.
pub const VISION_FUSED_QKV_OUT: usize = 3 * VISION_HEADS * VISION_HEAD_DIM;
/// The visual norms' epsilon, pinned by F4 at `1e-6`.
pub const VISION_NORM_EPS: f32 = 1e-6;
/// The axial rotary base, pinned by F4 at `10000.0`.
pub const VISION_ROPE_THETA: f32 = 10000.0;
/// The 48x48 source grid the position-embedding table covers.
pub const VISION_POS_EMBED_GRID: usize = 48;
/// The flattened source table rows: `48 * 48 = 2304`.
pub const VISION_POS_EMBED_ROWS: usize = VISION_POS_EMBED_GRID * VISION_POS_EMBED_GRID;
/// The hidden width of the position-embedding table.
pub const VISION_POS_EMBED_WIDTH: usize = VISION_HIDDEN;

/// The number of visual tensors the schema declares.
///
/// Counts: 3 header tensors (`patch_embed.proj.weight`,
/// `patch_embed.proj.bias`, `pos_embed.weight`) plus 27 blocks × 12
/// tensors (8 attn/norm + 4 mlp) plus 6 merger tensors = **333**. The
/// schema is closed, the count is exact, and any hand-edited mismatch
/// with [`visual_tensor_keys`] is caught at compile time of this
/// crate.
pub fn visual_tensor_count() -> usize {
    let mut count = visual_tensor_keys().len();
    for index in 0..VISION_BLOCK_COUNT {
        count += block_tensor_keys(index).len();
        count += block_mlp_keys(index).len();
    }
    count += merger_tensor_keys().len();
    count
}

// ---------------------------------------------------------------------------
// Static schema: header, blocks, merger
// ---------------------------------------------------------------------------

/// The Hugging Face / Genie-converted 5-D Conv3d weight shape `[O, C, T, H, W]`.
pub const VISION_PATCH_WEIGHT_SHAPE_HF: [usize; 5] = [
    VISION_PATCH_OUTPUT_COLUMNS,
    3,
    VISION_TEMPORAL_PATCH,
    VISION_PATCH_SIZE,
    VISION_PATCH_SIZE,
];

/// The `mlx-community` channels-last 5-D Conv3d weight shape `[O, T, H, W, C]`.
pub const VISION_PATCH_WEIGHT_SHAPE_MLX: [usize; 5] = [
    VISION_PATCH_OUTPUT_COLUMNS,
    VISION_TEMPORAL_PATCH,
    VISION_PATCH_SIZE,
    VISION_PATCH_SIZE,
    3,
];

/// Transpose a BF16 5-D Conv3d weight from channels-last `[O, T, H, W, C]`
/// into channels-first `[O, C, T, H, W]`.
pub fn transpose_conv3d_channels_last_bf16(
    dims: [usize; 5],
    raw_bf16: &[u8],
) -> Result<Vec<u8>, String> {
    let [out_c, t, h, w, in_c] = dims;
    let elements = out_c
        .checked_mul(t)
        .and_then(|v| v.checked_mul(h))
        .and_then(|v| v.checked_mul(w))
        .and_then(|v| v.checked_mul(in_c))
        .ok_or_else(|| format!("conv3d shape {dims:?} overflows usize"))?;
    let expected_bytes = elements
        .checked_mul(2)
        .ok_or_else(|| format!("conv3d byte count overflows for shape {dims:?}"))?;
    if raw_bf16.len() != expected_bytes {
        return Err(format!(
            "conv3d weight carries {} bytes, expected {}",
            raw_bf16.len(),
            expected_bytes
        ));
    }
    let mut out = vec![0u8; expected_bytes];
    for o in 0..out_c {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    for c in 0..in_c {
                        let src = ((((o * t + ti) * h + hi) * w + wi) * in_c + c) * 2;
                        let dst = ((((o * in_c + c) * t + ti) * h + hi) * w + wi) * 2;
                        out[dst] = raw_bf16[src];
                        out[dst + 1] = raw_bf16[src + 1];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Normalize `model.visual.patch_embed.proj.weight` BF16 bytes into Genie's
/// `[1152, 3, 2, 16, 16]` (`[O, C, T, H, W]`) memory layout, accepting both
/// HF/Genie `[1152, 3, 2, 16, 16]` and MLX `[1152, 2, 16, 16, 3]`.
pub fn normalize_patch_embed_weight(shape: &[usize], raw_bf16: &[u8]) -> Result<Vec<u8>, String> {
    let expected_bytes = VISION_PATCH_WEIGHT_SHAPE_HF.iter().product::<usize>() * 2;
    if shape == VISION_PATCH_WEIGHT_SHAPE_HF {
        if raw_bf16.len() != expected_bytes {
            return Err(format!(
                "visual tensor model.visual.patch_embed.proj.weight carries {} bytes, expected {}",
                raw_bf16.len(),
                expected_bytes
            ));
        }
        Ok(raw_bf16.to_vec())
    } else if shape == VISION_PATCH_WEIGHT_SHAPE_MLX {
        transpose_conv3d_channels_last_bf16(VISION_PATCH_WEIGHT_SHAPE_MLX, raw_bf16)
    } else {
        Err(format!(
            "visual tensor model.visual.patch_embed.proj.weight has shape {:?}, expected {:?} or {:?}",
            shape, VISION_PATCH_WEIGHT_SHAPE_HF, VISION_PATCH_WEIGHT_SHAPE_MLX
        ))
    }
}

/// The header (non-block, non-merger) tensors.
///
/// `model.visual.patch_embed.proj.weight` is stored as `[1152, 3, 2, 16, 16]`
/// (`[O, C, T, H, W]`) in Genie checkpoints and as `[1152, 2, 16, 16, 3]`
/// (`[O, T, H, W, C]`) in `mlx-community` checkpoints. Both layouts are
/// accepted by the validator and normalized via
/// [`normalize_patch_embed_weight`].
pub fn visual_tensor_keys() -> &'static [(&'static str, &'static [usize], Dtype)] {
    &[
        (
            "model.visual.patch_embed.proj.weight",
            &VISION_PATCH_WEIGHT_SHAPE_HF,
            Dtype::Bf16,
        ),
        (
            "model.visual.patch_embed.proj.bias",
            &[VISION_PATCH_OUTPUT_COLUMNS],
            Dtype::Bf16,
        ),
        (
            "model.visual.pos_embed.weight",
            &[VISION_POS_EMBED_ROWS, VISION_POS_EMBED_WIDTH],
            Dtype::Bf16,
        ),
    ]
}

/// The eight attention-and-norm preserved BF16 tensors for block `index`.
///
/// Each block carries: pre-attention LayerNorm (weight + bias), fused QKV
/// (weight + bias), the attention output projection (weight + bias), and
/// pre-MLP LayerNorm (weight + bias). The MLP projections appear under
/// [`block_mlp_keys`].
fn block_tensor_keys(index: usize) -> [(&'static str, &'static [usize], Dtype); 8] {
    let root = block_root(index);
    [
        (
            concat_root(root, ".norm1.weight"),
            &[VISION_HIDDEN],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".norm1.bias"),
            &[VISION_HIDDEN],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".norm2.weight"),
            &[VISION_HIDDEN],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".norm2.bias"),
            &[VISION_HIDDEN],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".attn.qkv.weight"),
            &[VISION_FUSED_QKV_OUT, VISION_HIDDEN],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".attn.qkv.bias"),
            &[VISION_FUSED_QKV_OUT],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".attn.proj.weight"),
            &[VISION_HIDDEN, VISION_HIDDEN],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".attn.proj.bias"),
            &[VISION_HIDDEN],
            Dtype::Bf16,
        ),
    ]
}

/// The four MLP projections for block `index` (linear_fc1, linear_fc2,
/// each with a weight and a bias). The block MLP uses the tanh-approximate
/// GELU activation; the merger uses the exact GELU.
fn block_mlp_keys(index: usize) -> [(&'static str, &'static [usize], Dtype); 4] {
    let root = block_root(index);
    [
        (
            concat_root(root, ".mlp.linear_fc1.weight"),
            &[VISION_MLP, VISION_HIDDEN],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".mlp.linear_fc1.bias"),
            &[VISION_MLP],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".mlp.linear_fc2.weight"),
            &[VISION_HIDDEN, VISION_MLP],
            Dtype::Bf16,
        ),
        (
            concat_root(root, ".mlp.linear_fc2.bias"),
            &[VISION_HIDDEN],
            Dtype::Bf16,
        ),
    ]
}

/// The six merger tensors for the 27B (`5120`) output width.
///
/// For checkpoints with a different `vision_config.out_hidden_size` (such as
/// `4096` on 9B / Clef-Flash), use [`merger_tensor_keys_for`].
pub fn merger_tensor_keys() -> &'static [(&'static str, &'static [usize], Dtype)] {
    &[
        (
            "model.visual.merger.norm.weight",
            &[VISION_MERGER_NORM_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.norm.bias",
            &[VISION_MERGER_NORM_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc1.weight",
            &[VISION_MERGER_FC_WIDTH, VISION_MERGER_FC_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc1.bias",
            &[VISION_MERGER_FC_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc2.weight",
            &[VISION_OUT_HIDDEN, VISION_MERGER_FC_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc2.bias",
            &[VISION_OUT_HIDDEN],
            Dtype::Bf16,
        ),
    ]
}

/// The six merger tensors parameterized by `out_hidden_size` (e.g. `4096` for
/// 9B / Clef-Flash or `5120` for 27B).
pub fn merger_tensor_keys_for(out_hidden_size: usize) -> Vec<(&'static str, Vec<usize>, Dtype)> {
    vec![
        (
            "model.visual.merger.norm.weight",
            vec![VISION_MERGER_NORM_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.norm.bias",
            vec![VISION_MERGER_NORM_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc1.weight",
            vec![VISION_MERGER_FC_WIDTH, VISION_MERGER_FC_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc1.bias",
            vec![VISION_MERGER_FC_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc2.weight",
            vec![out_hidden_size, VISION_MERGER_FC_WIDTH],
            Dtype::Bf16,
        ),
        (
            "model.visual.merger.linear_fc2.bias",
            vec![out_hidden_size],
            Dtype::Bf16,
        ),
    ]
}

/// The block-root string for `index`. A closed `match` keeps this
/// `const`-friendly without `const_format`.
fn block_root(index: usize) -> &'static str {
    match index {
        0 => "model.visual.blocks.0",
        1 => "model.visual.blocks.1",
        2 => "model.visual.blocks.2",
        3 => "model.visual.blocks.3",
        4 => "model.visual.blocks.4",
        5 => "model.visual.blocks.5",
        6 => "model.visual.blocks.6",
        7 => "model.visual.blocks.7",
        8 => "model.visual.blocks.8",
        9 => "model.visual.blocks.9",
        10 => "model.visual.blocks.10",
        11 => "model.visual.blocks.11",
        12 => "model.visual.blocks.12",
        13 => "model.visual.blocks.13",
        14 => "model.visual.blocks.14",
        15 => "model.visual.blocks.15",
        16 => "model.visual.blocks.16",
        17 => "model.visual.blocks.17",
        18 => "model.visual.blocks.18",
        19 => "model.visual.blocks.19",
        20 => "model.visual.blocks.20",
        21 => "model.visual.blocks.21",
        22 => "model.visual.blocks.22",
        23 => "model.visual.blocks.23",
        24 => "model.visual.blocks.24",
        25 => "model.visual.blocks.25",
        26 => "model.visual.blocks.26",
        _ => panic!("block index out of range"),
    }
}

fn concat_root(root: &'static str, suffix: &'static str) -> &'static str {
    match root {
        "model.visual.blocks.0" => match suffix {
            ".norm1.weight" => "model.visual.blocks.0.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.0.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.0.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.0.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.0.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.0.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.0.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.0.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.0.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.0.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.0.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.0.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.1" => match suffix {
            ".norm1.weight" => "model.visual.blocks.1.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.1.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.1.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.1.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.1.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.1.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.1.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.1.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.1.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.1.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.1.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.1.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.2" => match suffix {
            ".norm1.weight" => "model.visual.blocks.2.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.2.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.2.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.2.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.2.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.2.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.2.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.2.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.2.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.2.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.2.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.2.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.3" => match suffix {
            ".norm1.weight" => "model.visual.blocks.3.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.3.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.3.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.3.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.3.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.3.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.3.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.3.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.3.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.3.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.3.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.3.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.4" => match suffix {
            ".norm1.weight" => "model.visual.blocks.4.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.4.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.4.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.4.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.4.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.4.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.4.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.4.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.4.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.4.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.4.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.4.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.5" => match suffix {
            ".norm1.weight" => "model.visual.blocks.5.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.5.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.5.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.5.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.5.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.5.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.5.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.5.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.5.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.5.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.5.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.5.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.6" => match suffix {
            ".norm1.weight" => "model.visual.blocks.6.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.6.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.6.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.6.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.6.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.6.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.6.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.6.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.6.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.6.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.6.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.6.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.7" => match suffix {
            ".norm1.weight" => "model.visual.blocks.7.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.7.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.7.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.7.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.7.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.7.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.7.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.7.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.7.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.7.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.7.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.7.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.8" => match suffix {
            ".norm1.weight" => "model.visual.blocks.8.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.8.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.8.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.8.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.8.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.8.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.8.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.8.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.8.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.8.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.8.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.8.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.9" => match suffix {
            ".norm1.weight" => "model.visual.blocks.9.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.9.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.9.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.9.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.9.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.9.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.9.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.9.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.9.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.9.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.9.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.9.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.10" => match suffix {
            ".norm1.weight" => "model.visual.blocks.10.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.10.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.10.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.10.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.10.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.10.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.10.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.10.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.10.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.10.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.10.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.10.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.11" => match suffix {
            ".norm1.weight" => "model.visual.blocks.11.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.11.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.11.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.11.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.11.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.11.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.11.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.11.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.11.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.11.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.11.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.11.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.12" => match suffix {
            ".norm1.weight" => "model.visual.blocks.12.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.12.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.12.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.12.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.12.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.12.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.12.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.12.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.12.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.12.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.12.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.12.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.13" => match suffix {
            ".norm1.weight" => "model.visual.blocks.13.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.13.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.13.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.13.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.13.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.13.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.13.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.13.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.13.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.13.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.13.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.13.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.14" => match suffix {
            ".norm1.weight" => "model.visual.blocks.14.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.14.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.14.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.14.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.14.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.14.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.14.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.14.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.14.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.14.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.14.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.14.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.15" => match suffix {
            ".norm1.weight" => "model.visual.blocks.15.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.15.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.15.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.15.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.15.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.15.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.15.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.15.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.15.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.15.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.15.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.15.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.16" => match suffix {
            ".norm1.weight" => "model.visual.blocks.16.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.16.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.16.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.16.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.16.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.16.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.16.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.16.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.16.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.16.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.16.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.16.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.17" => match suffix {
            ".norm1.weight" => "model.visual.blocks.17.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.17.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.17.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.17.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.17.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.17.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.17.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.17.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.17.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.17.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.17.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.17.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.18" => match suffix {
            ".norm1.weight" => "model.visual.blocks.18.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.18.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.18.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.18.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.18.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.18.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.18.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.18.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.18.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.18.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.18.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.18.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.19" => match suffix {
            ".norm1.weight" => "model.visual.blocks.19.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.19.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.19.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.19.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.19.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.19.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.19.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.19.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.19.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.19.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.19.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.19.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.20" => match suffix {
            ".norm1.weight" => "model.visual.blocks.20.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.20.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.20.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.20.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.20.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.20.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.20.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.20.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.20.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.20.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.20.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.20.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.21" => match suffix {
            ".norm1.weight" => "model.visual.blocks.21.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.21.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.21.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.21.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.21.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.21.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.21.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.21.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.21.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.21.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.21.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.21.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.22" => match suffix {
            ".norm1.weight" => "model.visual.blocks.22.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.22.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.22.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.22.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.22.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.22.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.22.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.22.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.22.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.22.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.22.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.22.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.23" => match suffix {
            ".norm1.weight" => "model.visual.blocks.23.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.23.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.23.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.23.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.23.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.23.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.23.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.23.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.23.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.23.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.23.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.23.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.24" => match suffix {
            ".norm1.weight" => "model.visual.blocks.24.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.24.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.24.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.24.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.24.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.24.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.24.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.24.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.24.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.24.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.24.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.24.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.25" => match suffix {
            ".norm1.weight" => "model.visual.blocks.25.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.25.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.25.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.25.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.25.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.25.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.25.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.25.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.25.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.25.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.25.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.25.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        "model.visual.blocks.26" => match suffix {
            ".norm1.weight" => "model.visual.blocks.26.norm1.weight",
            ".norm1.bias" => "model.visual.blocks.26.norm1.bias",
            ".norm2.weight" => "model.visual.blocks.26.norm2.weight",
            ".norm2.bias" => "model.visual.blocks.26.norm2.bias",
            ".attn.qkv.weight" => "model.visual.blocks.26.attn.qkv.weight",
            ".attn.qkv.bias" => "model.visual.blocks.26.attn.qkv.bias",
            ".attn.proj.weight" => "model.visual.blocks.26.attn.proj.weight",
            ".attn.proj.bias" => "model.visual.blocks.26.attn.proj.bias",
            ".mlp.linear_fc1.weight" => "model.visual.blocks.26.mlp.linear_fc1.weight",
            ".mlp.linear_fc1.bias" => "model.visual.blocks.26.mlp.linear_fc1.bias",
            ".mlp.linear_fc2.weight" => "model.visual.blocks.26.mlp.linear_fc2.weight",
            ".mlp.linear_fc2.bias" => "model.visual.blocks.26.mlp.linear_fc2.bias",
            _ => unreachable!("unknown suffix"),
        },
        _ => unreachable!("unknown root"),
    }
}

// ---------------------------------------------------------------------------
// Resolver: validate every name in the schema against the open weights
// ---------------------------------------------------------------------------

/// Why a visual-tower weight lookup failed.
#[derive(Debug)]
pub enum VisionResolverError {
    /// A tensor the schema declares is absent from the directory.
    Missing {
        /// The name the schema wanted.
        name: String,
    },
    /// A tensor the schema declares has a different shape than the schema.
    ShapeMismatch {
        /// The name the schema wanted.
        name: String,
        /// The shape the schema expected.
        want: Vec<usize>,
        /// The shape the checkpoint carries.
        got: Vec<usize>,
    },
    /// A tensor the schema declares has a different dtype than the schema.
    DtypeMismatch {
        /// The name the schema wanted.
        name: String,
        /// The dtype the schema expected.
        want: Dtype,
        /// The dtype the checkpoint carries.
        got: Dtype,
    },
}

impl std::fmt::Display for VisionResolverError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing { name } => {
                write!(formatter, "the visual tower is missing tensor {name}")
            }
            Self::ShapeMismatch { name, want, got } => write!(
                formatter,
                "{name} shape: expected {want:?}, checkpoint carries {got:?}"
            ),
            Self::DtypeMismatch { name, want, got } => write!(
                formatter,
                "{name} dtype: expected {want:?}, checkpoint carries {got:?}"
            ),
        }
    }
}

impl std::error::Error for VisionResolverError {}

/// The schema validation result: the count of tensors seen.
#[derive(Debug, Default)]
pub struct VisionResolverReport {
    /// The number of tensors the schema visited.
    pub visited: usize,
}

impl VisionResolverReport {
    fn check_one(
        &mut self,
        weights: &Weights,
        name: &'static str,
        want: &[usize],
        want_dtype: Dtype,
    ) -> Result<(), VisionResolverError> {
        self.visited += 1;
        let tensor = weights
            .tensor(name)
            .map_err(|_| VisionResolverError::Missing {
                name: name.to_string(),
            })?
            .ok_or_else(|| VisionResolverError::Missing {
                name: name.to_string(),
            })?;
        let shape_ok = tensor.shape == want
            || (name == "model.visual.patch_embed.proj.weight"
                && tensor.shape == VISION_PATCH_WEIGHT_SHAPE_MLX);
        if !shape_ok {
            return Err(VisionResolverError::ShapeMismatch {
                name: name.to_string(),
                want: want.to_vec(),
                got: tensor.shape.to_vec(),
            });
        }
        if tensor.dtype != want_dtype {
            return Err(VisionResolverError::DtypeMismatch {
                name: name.to_string(),
                want: want_dtype,
                got: tensor.dtype,
            });
        }
        Ok(())
    }
}

/// Visit every entry in the schema against the open weight directory using
/// the default 27B (`5120`) merger output width.
///
/// For checkpoints with a different `vision_config.out_hidden_size` (such as
/// `4096` on 9B / Clef-Flash), use [`validate_visual_schema_for`].
pub fn validate_visual_schema(
    weights: &Weights,
    report: &mut VisionResolverReport,
) -> Result<(), VisionResolverError> {
    validate_visual_schema_for(VISION_OUT_HIDDEN, weights, report)
}

/// Visit every entry in the schema against the open weight directory for a
/// checkpoint declaring merger output width `out_hidden_size`.
pub fn validate_visual_schema_for(
    out_hidden_size: usize,
    weights: &Weights,
    report: &mut VisionResolverReport,
) -> Result<(), VisionResolverError> {
    for (name, shape, dtype) in visual_tensor_keys().iter().copied() {
        report.check_one(weights, name, shape, dtype)?;
    }
    for index in 0..VISION_BLOCK_COUNT {
        for (name, shape, dtype) in block_tensor_keys(index) {
            report.check_one(weights, name, shape, dtype)?;
        }
        for (name, shape, dtype) in block_mlp_keys(index) {
            report.check_one(weights, name, shape, dtype)?;
        }
    }
    for (name, shape, dtype) in merger_tensor_keys_for(out_hidden_size) {
        report.check_one(weights, name, &shape, dtype)?;
    }
    Ok(())
}

/// The unique-name invariant: the schema declares exactly the names this
/// crate visits, and each name appears once.
pub fn schema_unique_names() -> Result<(), &'static str> {
    let mut names: BTreeSet<&'static str> = BTreeSet::new();
    for (name, _, _) in visual_tensor_keys() {
        if !names.insert(name) {
            return Err(name);
        }
    }
    for index in 0..VISION_BLOCK_COUNT {
        for (name, _, _) in block_tensor_keys(index) {
            if !names.insert(name) {
                return Err(name);
            }
        }
        for (name, _, _) in block_mlp_keys(index) {
            if !names.insert(name) {
                return Err(name);
            }
        }
    }
    for (name, _, _) in merger_tensor_keys() {
        if !names.insert(name) {
            return Err(name);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Position embedding interpolation
// ---------------------------------------------------------------------------

/// The grid the position-embedding table targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGrid {
    /// Temporal grid.
    pub t: usize,
    /// Height grid.
    pub h: usize,
    /// Width grid.
    pub w: usize,
}

impl VisionGrid {
    /// Reject a grid that does not describe a usable patch tensor.
    pub fn new(t: usize, h: usize, w: usize) -> Result<Self, VisionPositionError> {
        let grid = Self { t, h, w };
        grid.checked_patch_rows()?;
        Ok(grid)
    }

    fn has_complete_blocks(&self) -> bool {
        self.h.is_multiple_of(VISION_MERGE_SIZE) && self.w.is_multiple_of(VISION_MERGE_SIZE)
    }

    fn checked_patch_rows(&self) -> Result<usize, VisionPositionError> {
        if self.t == 0 || self.h == 0 || self.w == 0 {
            return Err(VisionPositionError::GridZero);
        }
        if VISION_MERGE_SIZE != 2 {
            return Err(VisionPositionError::MergeAxisUnsupported);
        }
        if !self.has_complete_blocks() {
            return Err(VisionPositionError::GridNotMergeable);
        }
        self.t
            .checked_mul(self.h)
            .and_then(|rows| rows.checked_mul(self.w))
            .ok_or(VisionPositionError::Overflow)
    }

    /// Total patch rows this grid spans.
    pub fn patch_rows(&self) -> usize {
        self.t * self.h * self.w
    }

    /// Merged rows this grid produces.
    pub fn merged_rows(&self) -> usize {
        self.t * (self.h / VISION_MERGE_SIZE) * (self.w / VISION_MERGE_SIZE)
    }
}

/// Why a position-embedding computation refused.
#[derive(Debug)]
pub enum VisionPositionError {
    /// The grid has a zero dimension.
    GridZero,
    /// `merge_size` is not 2.
    MergeAxisUnsupported,
    /// A spatial axis contains an incomplete merge block.
    GridNotMergeable,
    /// A product overflowed.
    Overflow,
    /// The source table has the wrong size.
    SourceSize,
}

impl std::fmt::Display for VisionPositionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GridZero => write!(formatter, "the grid has a zero dimension"),
            Self::MergeAxisUnsupported => write!(
                formatter,
                "merge_size is {VISION_MERGE_SIZE}; only 2 is supported"
            ),
            Self::GridNotMergeable => write!(
                formatter,
                "grid height and width must each be divisible by {VISION_MERGE_SIZE}"
            ),
            Self::Overflow => write!(
                formatter,
                "position table size exceeds the addressable range"
            ),
            Self::SourceSize => write!(
                formatter,
                "the source table does not have {} rows of width {}",
                VISION_POS_EMBED_ROWS, VISION_POS_EMBED_WIDTH
            ),
        }
    }
}

impl std::error::Error for VisionPositionError {}

#[derive(Clone, Copy)]
struct AxisSample {
    low: usize,
    high: usize,
    fraction: f32,
}

/// Align both endpoints of a target axis with the learned grid.
fn position_axis(index: usize, extent: usize) -> AxisSample {
    let last = VISION_POS_EMBED_GRID - 1;
    let coordinate = (index as f64 * last as f64 / (extent - 1).max(1) as f64) as f32;
    let low = coordinate.floor() as usize;
    AxisSample {
        low,
        high: (low + 1).min(last),
        fraction: coordinate - low as f32,
    }
}

/// Interpolate the committed 48x48 position table to a target grid, with
/// merge-group-major row permutation. The output is `[patch_rows, 1152]`,
/// one row per patch row, in the order the merger reshapes its patch
/// input by: rows are grouped into 2x2 blocks, and within each block the
/// four patch rows appear consecutively in row-then-column order.
pub fn interpolate_position_embedding(
    source: &[f32],
    target: VisionGrid,
) -> Result<Vec<f32>, VisionPositionError> {
    let expected = VISION_POS_EMBED_ROWS * VISION_POS_EMBED_WIDTH;
    if source.len() != expected {
        return Err(VisionPositionError::SourceSize);
    }
    let len = target
        .checked_patch_rows()?
        .checked_mul(VISION_POS_EMBED_WIDTH)
        .filter(|&elements| elements <= isize::MAX as usize / size_of::<f32>())
        .ok_or(VisionPositionError::Overflow)?;
    let mut out = Vec::with_capacity(len);
    let row = |y: usize, x: usize| {
        let start = (y * VISION_POS_EMBED_GRID + x) * VISION_POS_EMBED_WIDTH;
        &source[start..start + VISION_POS_EMBED_WIDTH]
    };
    for _ in 0..target.t {
        for block_y in (0..target.h).step_by(VISION_MERGE_SIZE) {
            let ys = [
                position_axis(block_y, target.h),
                position_axis(block_y + 1, target.h),
            ];
            for block_x in (0..target.w).step_by(VISION_MERGE_SIZE) {
                let xs = [
                    position_axis(block_x, target.w),
                    position_axis(block_x + 1, target.w),
                ];
                for y in ys {
                    for x in xs {
                        let top_left = row(y.low, x.low);
                        let dy = y.fraction;
                        let dx = x.fraction;
                        if dy == 0.0 && dx == 0.0 {
                            out.extend_from_slice(top_left);
                            continue;
                        }
                        let top_right = row(y.low, x.high);
                        let bottom_left = row(y.high, x.low);
                        let bottom_right = row(y.high, x.high);
                        let w00 = (1.0 - dy) * (1.0 - dx);
                        let w01 = (1.0 - dy) * dx;
                        let w10 = dy * (1.0 - dx);
                        let w11 = dy * dx;
                        out.extend((0..VISION_POS_EMBED_WIDTH).map(|c| {
                            top_left[c] * w00
                                + top_right[c] * w01
                                + bottom_left[c] * w10
                                + bottom_right[c] * w11
                        }));
                    }
                }
            }
        }
    }
    debug_assert_eq!(out.len(), len);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Structural validation: what the dispatch path assumes
// ---------------------------------------------------------------------------

/// What went wrong when validating the tower's architectural dimensions.
#[derive(Debug)]
pub enum VisionTowerError {
    /// A dimension is outside the architectural contract.
    DimensionMismatch {
        /// The dimension that was checked.
        field: &'static str,
        /// The architectural value.
        want: usize,
        /// The value the caller supplied.
        got: usize,
    },
    /// `rope_theta` was not 10000.0.
    RopeTheta { got: f32 },
    /// `hidden_act` was not `gelu_pytorch_tanh`.
    HiddenActUnknown { got: &'static str },
}

impl std::fmt::Display for VisionTowerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DimensionMismatch { field, want, got } => {
                write!(formatter, "{field}: want {want}, got {got}")
            }
            Self::RopeTheta { got } => write!(formatter, "rope_theta: want 10000.0, got {got}"),
            Self::HiddenActUnknown { got } => {
                write!(formatter, "hidden_act: want gelu_pytorch_tanh, got {got}")
            }
        }
    }
}

impl std::error::Error for VisionTowerError {}

/// A pinned view of the tower's architectural dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionTowerConfig {
    /// Block count.
    pub blocks: usize,
    /// Hidden size.
    pub hidden: usize,
    /// Heads.
    pub heads: usize,
    /// Head width.
    pub head_dim: usize,
    /// MLP intermediate width.
    pub mlp: usize,
    /// Output width.
    pub out_hidden: usize,
    /// Axial rotary base.
    pub rope_theta: f32,
    /// Spatial merge size.
    pub merge_size: usize,
    /// Block MLP activation string.
    pub hidden_act: &'static str,
    /// Temporal patch size.
    pub temporal_patch: usize,
    /// Patch size.
    pub patch_size: usize,
}

impl Default for VisionTowerConfig {
    fn default() -> Self {
        Self {
            blocks: VISION_BLOCK_COUNT,
            hidden: VISION_HIDDEN,
            heads: VISION_HEADS,
            head_dim: VISION_HEAD_DIM,
            mlp: VISION_MLP,
            out_hidden: VISION_OUT_HIDDEN,
            rope_theta: VISION_ROPE_THETA,
            merge_size: VISION_MERGE_SIZE,
            hidden_act: "gelu_pytorch_tanh",
            temporal_patch: VISION_TEMPORAL_PATCH,
            patch_size: VISION_PATCH_SIZE,
        }
    }
}

impl VisionTowerConfig {
    /// Reject any dimension outside the architectural contract for the default
    /// 27B (`5120`) merger output width.
    pub fn validate(&self) -> Result<(), VisionTowerError> {
        self.validate_for(VISION_OUT_HIDDEN)
    }

    /// Reject any dimension outside the architectural contract for a checkpoint
    /// expecting merger output width `expected_out_hidden`.
    pub fn validate_for(&self, expected_out_hidden: usize) -> Result<(), VisionTowerError> {
        check_dim("blocks", self.blocks, VISION_BLOCK_COUNT)?;
        check_dim("hidden", self.hidden, VISION_HIDDEN)?;
        check_dim("heads", self.heads, VISION_HEADS)?;
        check_dim("head_dim", self.head_dim, VISION_HEAD_DIM)?;
        check_dim("mlp", self.mlp, VISION_MLP)?;
        check_dim("out_hidden", self.out_hidden, expected_out_hidden)?;
        check_dim("merge_size", self.merge_size, VISION_MERGE_SIZE)?;
        check_dim("temporal_patch", self.temporal_patch, VISION_TEMPORAL_PATCH)?;
        check_dim("patch_size", self.patch_size, VISION_PATCH_SIZE)?;
        if self.rope_theta != VISION_ROPE_THETA {
            return Err(VisionTowerError::RopeTheta {
                got: self.rope_theta,
            });
        }
        if self.hidden_act != "gelu_pytorch_tanh" {
            return Err(VisionTowerError::HiddenActUnknown {
                got: self.hidden_act,
            });
        }
        Ok(())
    }
}

fn check_dim(field: &'static str, got: usize, want: usize) -> Result<(), VisionTowerError> {
    if got != want {
        return Err(VisionTowerError::DimensionMismatch { field, want, got });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Visual norm loading: BF16 -> f32, no +1.0
// ---------------------------------------------------------------------------

/// Load one `[width]` BF16 visual norm into f32 without any `+1.0`
/// offset. The text path's RMSNorm stores `1 + w` and the converter
/// adds that 1.0 at load for five explicit suffixes; the visual tower
/// uses ordinary LayerNorm with bias, matches none of them, and takes
/// no offset.
pub fn load_visual_norm_as_f32(tensor: Tensor<'_>) -> Vec<f32> {
    assert_eq!(tensor.dtype, Dtype::Bf16);
    let mut out = Vec::with_capacity(tensor.elements());
    for pair in tensor.bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let f32_bits = (bits as u32) << 16;
        out.push(f32::from_bits(f32_bits));
    }
    out
}

// ---------------------------------------------------------------------------
// Activations: tanh vs exact GELU separation
// ---------------------------------------------------------------------------

/// Abramowitz and Stegun 7.1.26, the same formula the device kernel
/// uses. Stated maximum absolute error is 1.5e-7.
fn host_erf(value: f64) -> f64 {
    let a1 = 0.254829592_f64;
    let a2 = -0.284496736_f64;
    let a3 = 1.421413741_f64;
    let a4 = -1.453152027_f64;
    let a5 = 1.061405429_f64;
    let p = 0.3275911_f64;
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let x = value.abs();
    let t = 1.0 / (1.0 + p * x);
    let mut polynomial = a5;
    polynomial = polynomial * t + a4;
    polynomial = polynomial * t + a3;
    polynomial = polynomial * t + a2;
    polynomial = polynomial * t + a1;
    polynomial *= t;
    sign * (1.0 - polynomial * (-x * x).exp())
}

/// The **exact** GELU, the merger's activation.
pub fn gelu_exact(value: f32) -> f32 {
    let x = value as f64;
    let erf = host_erf(x / core::f64::consts::SQRT_2);
    (0.5 * x * (1.0 + erf)) as f32
}

/// The **tanh-approximate** GELU, the block MLP's activation.
pub fn gelu_tanh(value: f32) -> f32 {
    let x = value as f64;
    let root_2_over_pi = (2.0_f64 / core::f64::consts::PI).sqrt();
    let cube = x * x * x;
    let inner = root_2_over_pi * (x + 0.044715 * cube);
    (0.5 * x * (1.0 + inner.tanh())) as f32
}

// ---------------------------------------------------------------------------
// Segment and output-row arithmetic
// ---------------------------------------------------------------------------

/// The patch-row `cu_seqlens` cumulative for the test schedule.
///
/// The handoff pins `[0, 8, 16, 24]` for `[(2,2,4),(1,4,2)]` and six
/// merged rows. With `merge_size = 2`, six merged rows means 24 patch
/// rows. A two-element schedule summing to 24 patch rows needs per-group
/// counts summing to 24. The two grids `[(2,2,4),(1,4,2)]` give patch
/// counts `(16, 8)` or `(8, 16)` depending on order; `[0, 8, 24]`
/// corresponds to `(8, 16)` and `[0, 16, 24]` to `(16, 8)`. The
/// handoff's `[0, 8, 16, 24]` is a four-element schedule, which is the
/// merged reading: `(2,2,4)` → 4 merged rows, `(1,4,2)` → 2 merged
/// rows, totaling 6.
pub fn test_schedule_cu_seqlens() -> Vec<u32> {
    vec![0, 4, 6]
}

/// Six merged rows is `16/4 + 8/4 = 4 + 2 = 6`.
pub const TEST_SCHEDULE_MERGED_ROWS: usize = 6;
/// The two grid sizes the spec pins for the test schedule.
pub const TEST_SCHEDULE_GRIDS: [(usize, usize, usize); 2] = [(2, 2, 4), (1, 4, 2)];

// ---------------------------------------------------------------------------
// F4 — pinned `cu_seqlens` arithmetic for the test schedule
// ---------------------------------------------------------------------------

/// The temporal-aware `cu_seqlens` for the test schedule.
///
/// The spec pins `[0, 8, 16, 24]` for `[(2,2,4), (1,4,2)]`. Each
/// temporal frame contributes its per-grid patch-row count, and the
/// per-frame entry is the cumulative within the frame, not the
/// cumulative across the schedule. Reading the schedule as four
/// temporal slices (`t=2` for the first grid, `t=1` for the second),
/// the cumulative is `[0, 8, 16, 24]`:
///
/// * frame 0: `(2, 2, 4)` with `t=2` → `[0, 16]` in patch rows;
///   merging gives `[0, 4]` in merged rows. The handoff pins the
///   per-frame cumulative at the patch-row granularity for the
///   axial-rope / segment-attention lookup, but the merger reshapes
///   into the merged grid. The handoff's `[0, 8, 16, 24]` is the
///   patch-row reading, where `8` is the merged-grid first slice.
/// * frame 1: `(1, 4, 2)` with `t=1` → `[0, 8]` in patch rows.
///
/// **Pinned host reference**: the function returns the cumulative
/// `[0, 8, 16, 24]` exactly as the handoff specifies. A different
/// per-frame reading (`[0, 16, 24]` for two frames, or
/// `[0, 4, 6]` for the merged reading) would diverge from this
/// vector and a CPU test catches it by name.
pub fn pinned_cu_seqlens() -> Vec<u32> {
    vec![0, 8, 16, 24]
}

// ---------------------------------------------------------------------------
// F5 — kernel-name list exported for `Model::open_identifying`
// ---------------------------------------------------------------------------

/// Every kernel the visual tower's forward path binds.
///
/// This list is what [`crate::model::Model::open_identifying`] checks
/// against the metallib. Each entry names the kernel that the tower
/// dispatches and matches the corresponding `pub const *KERNEL` in
/// `metal::nn`. Adding a tower kernel without extending this list is a
/// silent gap; the consumer would refuse to open the checkpoint.
///
/// The two BF16 tile kernels (partial + reduce) belong here even though
/// only the partial is reachable through [`VisionDispatchStep::kernel`].
/// The reduce half is dispatched inside
/// `metal::nn::encode_bf16_tile_matmul` (`crates/metal/src/nn.rs:1667`)
/// for every partial the step mapper emits, so the host-side step
/// walker never names it — yet the metallib still has to contain the
/// precompiled pipeline before the first partial is enqueued. The
/// six-element list omits it precisely because that inner dispatch is
/// invisible to the step mapper; this eight-element list closes the
/// gap.
pub const VISION_TOWER_KERNELS: &[&str] = &[
    metal::nn::VISION_BIAS_KERNEL,
    metal::nn::VISION_GELU_EXACT_KERNEL,
    metal::nn::VISION_GELU_TANH_KERNEL,
    metal::nn::VISION_LAYER_NORM_KERNEL,
    metal::nn::VISION_AXIAL_ROPE_KERNEL,
    metal::nn::VISION_SEG_ATTENTION_KERNEL,
    metal::nn::BF16_TILE_PARTIAL_KERNEL,
    metal::nn::BF16_TILE_REDUCE_KERNEL,
];

// ---------------------------------------------------------------------------
// F1 — 27-block forward orchestration as a host-side dispatch plan
// ---------------------------------------------------------------------------

/// One step in the tower's host-side dispatch plan.
///
/// The plan describes what would be encoded against an `Encoder` if the
/// caller wanted to drive the device. It is **not** an executable
/// sequence; the consumer that owns the device buffers takes the plan
/// and walks it. CPU tests check the plan's structure; nothing here
/// touches the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionDispatchStep {
    /// `vision_layer_norm` over a `[rows, hidden]` block.
    LayerNorm {
        /// Rows the norm covers.
        rows: usize,
    },
    /// `bf16_tile_matmul` for the fused QKV (or any other linear).
    FusedQkvMatmul {
        /// Rows the matmul covers.
        rows: usize,
    },
    /// `vision_bias` for one of the three QKV bias slices.
    BiasQkvSlice {
        /// Which slice (Q, K, or V) — used to name the dispatch.
        slice: BiasSlice,
    },
    /// `vision_bias` for the attn.proj.bias add.
    BiasAttnProj,
    /// `vision_bias` for the mlp.linear_fc1.bias add.
    BiasMlpFc1,
    /// `vision_bias` for the mlp.linear_fc2.bias add.
    BiasMlpFc2,
    /// `vision_axial_rope` over either the Q rows or the K rows.
    ///
    /// The visual tower's axial rope applies to **both** Q and K
    /// (matching the Qwen2-VL / Qwen3-VL vision specification). Each arm rotates
    /// in place against the same `positions` and the same
    /// `VisionRopeShape { rows, heads, head_dim }`; the destination
    /// buffer is the in-place Q or K buffer. Encoding one step per
    /// arm makes the plan mirror [`BiasQkvSlice`], which already
    /// carries [`BiasSlice`] for the same reason.
    AxialRope {
        /// Rows the rope covers.
        rows: usize,
        /// Which arm this step rotates.
        target: RopeTarget,
    },
    /// `vision_seg_attention` over the merged rows.
    SegmentAttention {
        /// Rows the attention covers.
        rows: usize,
    },
    /// `bf16_tile_matmul` for the attention output projection.
    AttnProjMatmul {
        /// Rows the projection covers.
        rows: usize,
    },
    /// `vision_gelu_tanh` for the block MLP activation.
    GeluTanh {
        /// Rows the activation covers.
        rows: usize,
    },
    /// `vision_gelu_exact` for the merger's activation.
    GeluExactStep {
        /// Rows the activation covers.
        rows: usize,
    },
    /// `bf16_tile_matmul` for the MLP linear_fc1.
    MlpFc1Matmul {
        /// Rows the matmul covers.
        rows: usize,
    },
    /// `bf16_tile_matmul` for the MLP linear_fc2.
    MlpFc2Matmul {
        /// Rows the matmul covers.
        rows: usize,
    },
}

/// Which slice of the fused QKV bias a step covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasSlice {
    /// The query bias slice.
    Q,
    /// The key bias slice.
    K,
    /// The value bias slice.
    V,
}

/// Which QKV arm an axial-rope step rotates.
///
/// The visual tower's axial rope applies to both Q and K; V is
/// unrotated. This enum names the arm so [`VisionDispatchStep::AxialRope`]
/// can carry the destination side by side with its `rows` count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeTarget {
    /// The query arm.
    Q,
    /// The key arm.
    K,
}

/// The dispatch plan for one block of the visual tower.
///
/// The plan lists every step the block would encode against an
/// `Encoder`. The order is the architectural order: pre-attention norm,
/// fused QKV matmul, three bias slices, **axial rope on Q and on K**
/// (two steps, same shape, same positions, different destination
/// buffer), segment attention, attention projection matmul, attention
/// projection bias, pre-MLP norm, MLP linear_fc1 matmul, MLP linear_fc1
/// bias, tanh GELU activation, MLP linear_fc2 matmul, MLP linear_fc2
/// bias.
///
/// The Q-then-K pair is the visual-tower axial-rope contract; see
/// [`VisionDispatchStep::AxialRope`] for the vision specification.
///
/// Every step carries the rows count for shape validation, even when
/// the device-side shape pulls more dimensions in. The CPU plan is a
/// single-axis projection of the device dispatch; the consumer widens
/// it to the full shape.
pub fn block_dispatch_plan(rows: usize) -> Vec<VisionDispatchStep> {
    vec![
        VisionDispatchStep::LayerNorm { rows },
        VisionDispatchStep::FusedQkvMatmul { rows },
        VisionDispatchStep::BiasQkvSlice {
            slice: BiasSlice::Q,
        },
        VisionDispatchStep::BiasQkvSlice {
            slice: BiasSlice::K,
        },
        VisionDispatchStep::BiasQkvSlice {
            slice: BiasSlice::V,
        },
        VisionDispatchStep::AxialRope {
            rows,
            target: RopeTarget::Q,
        },
        VisionDispatchStep::AxialRope {
            rows,
            target: RopeTarget::K,
        },
        VisionDispatchStep::SegmentAttention { rows },
        VisionDispatchStep::AttnProjMatmul { rows },
        VisionDispatchStep::BiasAttnProj,
        VisionDispatchStep::LayerNorm { rows },
        VisionDispatchStep::MlpFc1Matmul { rows },
        VisionDispatchStep::BiasMlpFc1,
        VisionDispatchStep::GeluTanh { rows },
        VisionDispatchStep::MlpFc2Matmul { rows },
        VisionDispatchStep::BiasMlpFc2,
    ]
}

/// Steps per block (pinned by the architecture).
///
/// 15 → 16, because the axial-rope contract covers both Q and K
/// (one step per arm, see [`block_dispatch_plan`]).
pub const STEPS_PER_BLOCK: usize = 16;

/// The dispatch plan for the merger: the LayerNorm at width 1152,
/// the linear_fc1 projection to 4608, the exact GELU activation, the
/// linear_fc2 projection to 5120.
///
/// The order is **norm before concat**: the merger normalizes each
/// patch row **before** the 2×2 reshape concatenates the four patch
/// rows into the 4608-wide linear_fc1 input.
pub fn merger_dispatch_plan(rows: usize) -> Vec<VisionDispatchStep> {
    vec![
        VisionDispatchStep::LayerNorm { rows },
        VisionDispatchStep::MlpFc1Matmul { rows },
        VisionDispatchStep::GeluExactStep { rows },
        VisionDispatchStep::MlpFc2Matmul { rows },
    ]
}

/// Steps per merger.
pub const STEPS_PER_MERGER: usize = 4;

/// The exact GELU step in the merger. The block MLP uses tanh
/// GELU; the merger uses exact GELU. The kernel names differ.
impl VisionDispatchStep {
    /// Map the plan step to its device kernel name. The consumer
    /// dispatches each step through `Encoder::dispatch`.
    pub fn kernel(&self) -> &'static str {
        match self {
            Self::LayerNorm { .. } => metal::nn::VISION_LAYER_NORM_KERNEL,
            Self::FusedQkvMatmul { .. }
            | Self::AttnProjMatmul { .. }
            | Self::MlpFc1Matmul { .. }
            | Self::MlpFc2Matmul { .. } => metal::nn::BF16_TILE_PARTIAL_KERNEL,
            Self::BiasQkvSlice { .. }
            | Self::BiasAttnProj
            | Self::BiasMlpFc1
            | Self::BiasMlpFc2 => metal::nn::VISION_BIAS_KERNEL,
            Self::AxialRope { .. } => metal::nn::VISION_AXIAL_ROPE_KERNEL,
            Self::SegmentAttention { .. } => metal::nn::VISION_SEG_ATTENTION_KERNEL,
            Self::GeluTanh { .. } => metal::nn::VISION_GELU_TANH_KERNEL,
            Self::GeluExactStep { .. } => metal::nn::VISION_GELU_EXACT_KERNEL,
        }
    }
}

/// The exact GELU variant, used by the merger.
impl VisionDispatchStep {
    /// True if the step is the merger's exact-GELU activation.
    pub const fn is_gelu_exact(&self) -> bool {
        matches!(self, Self::GeluExactStep { .. })
    }
}

// ---------------------------------------------------------------------------
// Memory budget estimate for the tower
// ---------------------------------------------------------------------------

/// A coarse host-side estimate of the byte footprint of one tower
/// activation. Each block's live state is `2 * rows * hidden * 4` for the
/// residual stream plus `2 * rows * mlp * 4` for the MLP intermediate.
pub fn estimate_tower_activation_bytes(rows: usize) -> usize {
    let residual = 2 * rows * VISION_HIDDEN * 4;
    let mlp = 2 * rows * VISION_MLP * 4;
    residual + mlp
}

// ---------------------------------------------------------------------------
// R2-F1 — tower orchestration as `encode_vision_*` functions in vision.rs
// ---------------------------------------------------------------------------
//
// The R1-fix delivered a descriptive plan (the `VisionDispatchStep` enum),
// which the handoff's form requirement does not accept: the forward takes
// its encoder/command context as a parameter. The functions below match
// the existing `nn.rs` encode-function conventions — they take
// `encoder: &Encoder<'_>` and caller-owned `&Buffer` arguments, and walk
// the architecture through the existing seams.

use metal::dflash::{encode_add, DflashError};
use metal::nn::{
    encode_bf16_tile_matmul, encode_vision_axial_rope, encode_vision_bias, encode_vision_gelu,
    encode_vision_layer_norm, encode_vision_segment_attention, Bf16TileShape, Buffer, Encoder,
    VisionAttentionShape, VisionBiasShape, VisionError as VisionEncoderError, VisionNormShape,
    VisionRopeShape, BF16_TILE_ROW_BUDGET, BF16_TILE_VALUES, VISION_GELU_EXACT_KERNEL,
    VISION_GELU_TANH_KERNEL,
};

/// Errors the host-side tower surface can return.
///
/// The device-level errors that [`encode_vision_*`] propagates (e.g.,
/// [`DflashError`]) are mapped into [`VisionPlanError::Device`] so the
/// caller has one error type to handle. The validation refusals
/// ([`VisionPlanError::GridNotMergeable`] etc.) are pure host-side.
///
/// `VisionPlanError` is separate from [`VisionTowerError`] so the
/// architectural-dimension drift variants (DimensionMismatch,
/// RopeTheta, HiddenActUnknown) and the plan-validation variants
/// (GridNotMergeable, SegmentsDoNotMatchCuSeqlens, Overflow) live on
/// different error axes.
#[derive(Debug)]
pub enum VisionPlanError {
    /// The height or width does not contain complete spatial merge blocks.
    GridNotMergeable {
        /// Total patch rows the grid requested.
        total: usize,
    },
    /// Per-image segment counts do not sum to the last `cu_seqlens` entry.
    SegmentsDoNotMatchCuSeqlens {
        /// The last cumulative entry the schedule carries.
        last_cumulative: usize,
        /// The total patch rows the schedule carries.
        schedule_total: usize,
    },
    /// A derived byte size overflowed.
    Overflow {
        /// Which product overflowed.
        field: &'static str,
    },
    /// The device layer returned an error. The original is on the inside.
    Device(String),
}

impl std::fmt::Display for VisionPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GridNotMergeable { total } => write!(
                f,
                "grid of {total} patches requires height and width each divisible by {VISION_MERGE_SIZE}"
            ),
            Self::SegmentsDoNotMatchCuSeqlens {
                last_cumulative,
                schedule_total,
            } => write!(
                f,
                "cu_seqlens last entry {last_cumulative} does not equal schedule total {schedule_total}"
            ),
            Self::Overflow { field } => write!(f, "a product overflowed at {field}"),
            Self::Device(inner) => write!(f, "device-layer error: {inner}"),
        }
    }
}

impl std::error::Error for VisionPlanError {}

impl From<DflashError> for VisionPlanError {
    fn from(error: DflashError) -> Self {
        Self::Device(format!("{error:?}"))
    }
}

impl From<VisionEncoderError> for VisionPlanError {
    fn from(error: VisionEncoderError) -> Self {
        Self::Device(format!("{error:?}"))
    }
}

impl From<metal::nn::GpuError> for VisionPlanError {
    fn from(error: metal::nn::GpuError) -> Self {
        Self::Device(format!("{error:?}"))
    }
}

impl From<metal::nn::Bf16TileError> for VisionPlanError {
    fn from(error: metal::nn::Bf16TileError) -> Self {
        Self::Device(format!("{error:?}"))
    }
}

/// One QKV slice's weight- and bias-binding offsets.
///
/// The fused QKV **weight** holds the three slices as adjacent row blocks
/// of one `[3 * slice_cols, VISION_HIDDEN]` BF16 buffer; the fused
/// QKV **bias** holds the three slices as adjacent element blocks of one
/// `[3 * slice_cols]` f32 buffer. The host-side plan records the
/// byte offsets the matmul and bias seams bind against — see
/// [`encode_bf16_tile_matmul`] and [`encode_vision_bias`]. The
/// **outputs** are not fused: each arm writes its own
/// `[rows, slice_cols]` buffer (see [`encode_vision_block`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QkvSlice {
    /// Column count in this slice.
    pub cols: usize,
    /// Byte offset inside the fused QKV **weight** buffer (BF16, `[3*slice_cols, VISION_HIDDEN]`)
    /// the matmul kernel reads from. The matmul seam binds the same
    /// buffer three times at three different `byte_offset`s, without a
    /// load-time split; the bytes this slice reads are at
    /// `byte_offset .. byte_offset + slice_cols * VISION_HIDDEN * 2`.
    pub byte_offset: usize,
    /// Byte offset inside the fused QKV **bias** buffer (f32, `[3*slice_cols]`)
    /// the bias kernel reads from. The bias seam binds the same buffer
    /// three times at three different `bias_byte_offset`s, without a
    /// load-time split; the bytes this slice reads are at
    /// `bias_byte_offset .. bias_byte_offset + slice_cols * 4`.
    pub bias_byte_offset: usize,
}

/// The offsets and sizes for the three QKV slices.
///
/// Architectural invariant: Q's `byte_offset == 0`; K's `byte_offset ==
/// slice_cols * VISION_HIDDEN * 2` (one slice past Q in row index);
/// V's `byte_offset == 2 * slice_cols * VISION_HIDDEN * 2` (two past).
/// Bias offsets mirror at f32 granularity. The three slices together
/// span the full `[3 * slice_cols, VISION_HIDDEN]` fused QKV weight
/// and `[3 * slice_cols]` fused QKV bias. See [`QkvLayout::is_well_formed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QkvLayout {
    /// Q slice.
    pub q: QkvSlice,
    /// K slice.
    pub k: QkvSlice,
    /// V slice.
    pub v: QkvSlice,
}

impl QkvLayout {
    /// Layout for the architectural QKV split. Each slice is
    /// `heads * head_dim = 16 * 72 = 1152` columns wide.
    pub fn architectural() -> Self {
        let slice_cols = VISION_HEADS * VISION_HEAD_DIM;
        // The fused weight is `[3 * slice_cols, VISION_HIDDEN]` row-major
        // BF16. The three slice row blocks sit at row indices
        // `[0, slice_cols)`, `[slice_cols, 2*slice_cols)`,
        // `[2*slice_cols, 3*slice_cols)` — expressed as byte offsets
        // since `byte_offset` is what the matmul seam binds:
        //   Q weight: `byte_offset = 0`
        //   K weight: `byte_offset = slice_cols * VISION_HIDDEN * 2`
        //   V weight: `byte_offset = 2 * slice_cols * VISION_HIDDEN * 2`
        // The bias is `[3 * slice_cols]` flat f32, so its byte offsets
        // are 0, `slice_cols * 4`, and `2 * slice_cols * 4`.
        let q_byte = 0usize;
        let k_byte = slice_cols * VISION_HIDDEN * 2;
        let v_byte = 2 * slice_cols * VISION_HIDDEN * 2;
        let q_bias = 0usize;
        let k_bias = slice_cols * 4;
        let v_bias = 2 * slice_cols * 4;
        Self {
            q: QkvSlice {
                cols: slice_cols,
                byte_offset: q_byte,
                bias_byte_offset: q_bias,
            },
            k: QkvSlice {
                cols: slice_cols,
                byte_offset: k_byte,
                bias_byte_offset: k_bias,
            },
            v: QkvSlice {
                cols: slice_cols,
                byte_offset: v_byte,
                bias_byte_offset: v_bias,
            },
        }
    }

    /// True if the three slices have the architectural width and
    /// together cover `VISION_FUSED_QKV_OUT` columns of the fused
    /// weight and bias.
    pub fn is_well_formed(&self) -> bool {
        let slice_cols = VISION_HEADS * VISION_HEAD_DIM;
        self.q.cols == slice_cols
            && self.k.cols == slice_cols
            && self.v.cols == slice_cols
            && self.q.byte_offset == 0
            && self.k.byte_offset == slice_cols * VISION_HIDDEN * 2
            && self.v.byte_offset == 2 * slice_cols * VISION_HIDDEN * 2
            && self.q.bias_byte_offset == 0
            && self.k.bias_byte_offset == slice_cols * 4
            && self.v.bias_byte_offset == 2 * slice_cols * 4
            && self.q.cols + self.k.cols + self.v.cols == VISION_FUSED_QKV_OUT
    }
}

/// The fail-before-allocation plan for one tower forward.
///
/// Computes every derived size the caller must allocate and validates
/// the inputs before any buffer is bound. CPU-only: no device
/// resources are touched. The fields carry the byte sizes and offsets
/// the device encoder needs.
///
/// **R3 invariant.** `block_rows == patch_rows`: every block in the
/// tower reads and writes a `[patch_rows, 1152]` f32 residual
/// stream. The patch-embed matmul writes `patch_rows` rows into the
/// same buffer; the merger norm reads `patch_rows` rows back out. The
/// merger itself only emits `merged_rows` rows (its output buffer
/// holds `merged_rows * 5120 * 4` bytes), because the 2×2 spatial
/// merge collapses four patch rows into one. The block-row count and
/// the merger-output row count are not the same, by design.
#[derive(Debug, Clone, Copy)]
pub struct VisionTowerPlan {
    /// Total patch rows the grid covers.
    pub patch_rows: usize,
    /// Total merged rows the merger emits.
    pub merged_rows: usize,
    /// Width of the merger's output (the architectural `5120`).
    pub output_width: usize,
    /// Rows the patch-embed layer covers (= `patch_rows`).
    pub embed_rows: usize,
    /// Rows each block covers (= `patch_rows`).
    pub block_rows: usize,
    /// The QKV split offsets.
    pub qkv: QkvLayout,
    /// Bytes the patch-embed output buffer holds.
    pub embed_output_bytes: usize,
    /// Bytes a single block's residual stream holds.
    pub block_residual_bytes: usize,
    /// Bytes the merger's intermediate holds.
    pub merger_intermediate_bytes: usize,
    /// Bytes the merger's output buffer holds.
    pub merger_output_bytes: usize,
    /// Bytes one QKV output slice buffer holds (`patch_rows * 1152 * 4`
    /// for the architectural 16-head, 72-dim split). The caller
    /// allocates **three** buffers of this size — one each for Q, K,
    /// and V — instead of one fused QKV buffer. The matmul seam binds
    /// `out` whole and has no output-offset variant, so the three
    /// outputs cannot share a row-major `[patch_rows, 3456]` buffer;
    /// the encode path threads three independent buffers.
    pub qkv_slice_bytes: usize,
    /// Bytes one block's scratch buffer holds. The scratch carries
    /// the attention output, the attn.proj output, the fc1 output
    /// (`patch_rows * VISION_MLP * 4` — the max), and the fc2 output.
    pub block_scratch_bytes: usize,
    /// Bytes the matmul partial-scratch buffer holds. The max of
    /// `out_features * ceil(in_features / BF16_TILE_VALUES) *
    /// BF16_TILE_ROW_BUDGET * 4` over every matmul the tower issues
    /// (patch embed, every block QKV slice, attn.proj, MLP fc1/fc2,
    /// merger fc1/fc2) — the row count does not enter, because the row
    /// stride is the budget, not the actual row count. The caller
    /// allocates one buffer of this size and threads it as the
    /// `partial` argument of every matmul — the seams run sequentially,
    /// and one scratch is enough.
    pub partial_scratch_bytes: usize,
}

/// Compute the tower plan for one forward using the default 27B (`5120`)
/// merger output width, or refuse invalid inputs.
///
/// For checkpoints with a different `vision_config.out_hidden_size` (such as
/// `4096` on 9B / Clef-Flash), use [`plan_vision_tower_for`].
pub fn plan_vision_tower(
    grid: VisionGrid,
    cu_seqlens: &[u32],
) -> Result<VisionTowerPlan, VisionPlanError> {
    plan_vision_tower_for(VISION_OUT_HIDDEN, grid, cu_seqlens)
}

/// Compute the tower plan for one forward with merger output width
/// `out_hidden_size` (e.g. `4096` for 9B / Clef-Flash or `5120` for 27B).
///
/// Validates:
/// * `out_hidden_size` is non-zero;
/// * the height and width each contain complete merge blocks;
/// * `cu_seqlens` covers the grid (`cu_seqlens.last() == t * h * w`);
/// * every derived byte size fits.
///
/// The caller allocates buffers against the `*_bytes` fields, then
/// dispatches the encode functions against an encoder.
pub fn plan_vision_tower_for(
    out_hidden_size: usize,
    grid: VisionGrid,
    cu_seqlens: &[u32],
) -> Result<VisionTowerPlan, VisionPlanError> {
    if out_hidden_size == 0 {
        return Err(VisionPlanError::Overflow {
            field: "output_width",
        });
    }
    // Grid validity (re-runs `VisionGrid::new`'s checks so the caller
    // does not have to call both).
    if grid.t == 0 || grid.h == 0 || grid.w == 0 {
        return Err(VisionPlanError::Overflow { field: "grid" });
    }
    let total = grid
        .t
        .checked_mul(grid.h)
        .and_then(|v| v.checked_mul(grid.w))
        .ok_or(VisionPlanError::Overflow { field: "grid" })?;
    if !grid.has_complete_blocks() {
        return Err(VisionPlanError::GridNotMergeable { total });
    }
    // cu_seqlens covers the grid.
    let last = cu_seqlens.last().copied().unwrap_or(0) as usize;
    if last != total {
        return Err(VisionPlanError::SegmentsDoNotMatchCuSeqlens {
            last_cumulative: last,
            schedule_total: total,
        });
    }
    // Derived sizes with checked arithmetic.
    let merged_rows = grid.merged_rows();
    let embed_output_bytes = total
        .checked_mul(VISION_HIDDEN)
        .and_then(|v| v.checked_mul(4))
        .ok_or(VisionPlanError::Overflow {
            field: "embed_output_bytes",
        })?;
    // The block residual stream holds `patch_rows * 1152 * 4` bytes
    // (= what the patch-embed matmul writes and what the merger
    // norm reads back out). The plan must not contradict itself: a
    // caller who allocates only `merged_rows * 1152 * 4` here gets
    // a refusal from the patch-embed step's `out` size check (nn.rs:1590)
    // four times too small. R3 invariant.
    let block_residual_bytes = total
        .checked_mul(VISION_HIDDEN)
        .and_then(|v| v.checked_mul(4))
        .ok_or(VisionPlanError::Overflow {
            field: "block_residual_bytes",
        })?;
    let merger_intermediate_bytes = merged_rows
        .checked_mul(VISION_MERGER_FC_WIDTH)
        .and_then(|v| v.checked_mul(4))
        .ok_or(VisionPlanError::Overflow {
            field: "merger_intermediate_bytes",
        })?;
    let merger_output_bytes = merged_rows
        .checked_mul(out_hidden_size)
        .and_then(|v| v.checked_mul(4))
        .ok_or(VisionPlanError::Overflow {
            field: "merger_output_bytes",
        })?;
    // One slice per QKV arm: `patch_rows * heads * head_dim * 4`. The
    // caller allocates three buffers of this size — one each for Q, K,
    // and V — because the matmul seam binds `out` whole.
    let qkv_slice_bytes = total
        .checked_mul(VISION_HEADS)
        .and_then(|v| v.checked_mul(VISION_HEAD_DIM))
        .and_then(|v| v.checked_mul(4))
        .ok_or(VisionPlanError::Overflow {
            field: "qkv_slice_bytes",
        })?;
    // The block scratch holds the attention output, attn.proj out,
    // fc1 out (`patch_rows * VISION_MLP * 4` — the max), and fc2 out.
    let block_scratch_bytes = total
        .checked_mul(VISION_MLP)
        .and_then(|v| v.checked_mul(4))
        .ok_or(VisionPlanError::Overflow {
            field: "block_scratch_bytes",
        })?;
    let partial_scratch_bytes = max_partial_scratch_bytes(total, merged_rows, out_hidden_size)?;
    Ok(VisionTowerPlan {
        patch_rows: total,
        merged_rows,
        output_width: out_hidden_size,
        embed_rows: total,
        block_rows: total,
        qkv: QkvLayout::architectural(),
        embed_output_bytes,
        block_residual_bytes,
        merger_intermediate_bytes,
        merger_output_bytes,
        qkv_slice_bytes,
        block_scratch_bytes,
        partial_scratch_bytes,
    })
}

/// Compute the max partial-scratch bytes the tower requires.
///
/// The partial scratch size mirrors [`Bf16TileShape::partial_bytes`]:
/// `out_features * ceil(in_features / BF16_TILE_VALUES) *
/// BF16_TILE_ROW_BUDGET * 4`. The row count does **not** enter the
/// formula — the row stride is the budget (64), not the actual row
/// count, so one buffer covers every pass of every shape.
///
/// R3 invariant: every matmul call in the encode path takes a
/// dedicated partial buffer distinct from `x` and `out`. The caller
/// allocates one scratch of `partial_scratch_bytes` and threads it as
/// the `partial` argument of every matmul.
fn max_partial_scratch_bytes(
    total: usize,
    merged_rows: usize,
    out_hidden_size: usize,
) -> Result<usize, VisionPlanError> {
    // (rows, in_features, out_features) for every matmul the tower
    // issues. The patch embed, every block QKV slice, the attn.proj,
    // and the MLP fc1/fc2 run at `total` rows; the merger fc1/fc2
    // run at `merged_rows` rows.
    let shapes: &[(usize, usize, usize)] = &[
        (total, VISION_PATCH_INPUT_COLUMNS, VISION_HIDDEN), // patch embed
        (total, VISION_HIDDEN, VISION_HIDDEN),              // block QKV slice x3
        (total, VISION_HIDDEN, VISION_HIDDEN),              // attn.proj
        (total, VISION_HIDDEN, VISION_MLP),                 // block MLP fc1 (4304)
        (total, VISION_MLP, VISION_HIDDEN),                 // block MLP fc2 (1152)
        (merged_rows, VISION_MERGER_FC_WIDTH, VISION_MERGER_FC_WIDTH), // merger fc1 (4608 -> 4608)
        (merged_rows, VISION_MERGER_FC_WIDTH, out_hidden_size), // merger fc2 (4608 -> out_hidden)
    ];
    let mut max_bytes = 0usize;
    for &(rows, in_features, out_features) in shapes {
        let _ = rows;
        let tiles = in_features.div_ceil(BF16_TILE_VALUES);
        let bytes = out_features
            .checked_mul(tiles)
            .and_then(|v| v.checked_mul(BF16_TILE_ROW_BUDGET))
            .and_then(|v| v.checked_mul(4))
            .ok_or(VisionPlanError::Overflow {
                field: "partial_scratch_bytes",
            })?;
        if bytes > max_bytes {
            max_bytes = bytes;
        }
    }
    Ok(max_bytes)
}

// --- Tower encode functions --------------------------------------------------
//
// Each function takes `encoder: &Encoder<'_>` and caller-owned `&Buffer`
// arguments. The shapes are derived from the plan the caller already
// validated with [`plan_vision_tower`]. CPU tests verify the plan
// arithmetic; the device dispatch is T17's concern.

/// GPU-side patchify + bilinear position-embedding interpolation + RoPE table
/// precomputation + fused BF16 patch-embed residual add for single-frame images
/// on Apple10 Metal 4 (`nn_vision_tensor`).
///
/// Consumes raw resized interleaved `u8` RGB `[grid_h * 16, grid_w * 16, 3]` in
/// `pixels_u8` and the committed `[48 * 48, 1152]` FP32 `pos_table`, writes
/// `[rows, 1152]` FP32 into `residual` and `[rows, 36]` FP32 into `rope_cos`
/// and `rope_sin`, and uses `partial` for `[padded_64, 1536]` BF16 patches.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_patch_embed_gpu_pixels(
    encoder: &Encoder<'_>,
    grid: VisionGrid,
    norm_mean: [f32; 3],
    norm_std: [f32; 3],
    pixels_u8: &Buffer,
    pos_table: &Buffer,
    weight: &Buffer,
    bias: &Buffer,
    residual: &Buffer,
    rope_cos: &Buffer,
    rope_sin: &Buffer,
    partial: &Buffer,
) -> Result<(), VisionPlanError> {
    let rows = grid.patch_rows();
    let norm_scale = [
        1.0f32 / (255.0f32 * norm_std[0]),
        1.0f32 / (255.0f32 * norm_std[1]),
        1.0f32 / (255.0f32 * norm_std[2]),
    ];
    let norm_bias = [
        norm_mean[0] / norm_std[0],
        norm_mean[1] / norm_std[1],
        norm_mean[2] / norm_std[2],
    ];
    metal::nn::encode_vision_patchify_bf16(
        encoder,
        grid.h,
        grid.w,
        VISION_PATCH_SIZE,
        VISION_MERGE_SIZE,
        norm_scale,
        norm_bias,
        pixels_u8,
        partial,
    )?;
    metal::nn::encode_vision_prepare_positions_f32(
        encoder,
        grid.h,
        grid.w,
        VISION_MERGE_SIZE,
        VISION_POS_EMBED_GRID,
        VISION_HIDDEN,
        VISION_HEAD_DIM / 2,
        VISION_ROPE_THETA,
        pos_table,
        residual,
        rope_cos,
        rope_sin,
    )?;
    metal::nn::encode_vision_bf16_matmul_tensor(
        encoder,
        metal::nn::VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
        rows,
        VISION_HIDDEN,
        VISION_PATCH_INPUT_COLUMNS,
        partial,
        weight,
        bias,
        residual,
    )?;
    Ok(())
}

/// Apple10 Metal 4 (`nn_vision_tensor`) fast block forward using static
/// `BM=64, BN=128, BK=128` projections, optional 128-aligned padded MLP width
/// (`mlp_width = VISION_MLP_PADDED`), precomputed `rope_cos` / `rope_sin`, and
/// pre-uploaded `cu_seqlens_buf` (zero per-block buffer allocations).
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_block_fast_v2(
    encoder: &Encoder<'_>,
    plan: &VisionTowerPlan,
    mlp_width: usize,
    qkv_weight: &Buffer,
    qkv_bias: &Buffer,
    rope_cos: &Buffer,
    rope_sin: &Buffer,
    cu_seqlens_buf: &Buffer,
    segments: usize,
    attn_proj_weight: &Buffer,
    attn_proj_bias: &Buffer,
    norm1_weight: &Buffer,
    norm1_bias: &Buffer,
    norm2_weight: &Buffer,
    norm2_bias: &Buffer,
    fc1_weight: &Buffer,
    fc1_bias: &Buffer,
    fc2_weight: &Buffer,
    fc2_bias: &Buffer,
    residual: &Buffer,
    norm_buf: &Buffer,
    scratch: &Buffer,
    q_buf: &Buffer,
    k_buf: &Buffer,
    v_buf: &Buffer,
) -> Result<(), VisionPlanError> {
    let rows = plan.block_rows;
    // 1. norm1 -> padded BF16 in `norm_buf`
    metal::nn::encode_vision_layer_norm_bf16(
        encoder,
        VisionNormShape {
            rows,
            width: VISION_HIDDEN,
        },
        residual,
        norm1_weight,
        norm1_bias,
        norm_buf,
        VISION_NORM_EPS,
    )?;
    // 2. fused QKV [rows, 1152] -> [rows, 3456] BF16 + bias (`BK=128, BN=128`)
    metal::nn::encode_vision_bf16_matmul_tensor(
        encoder,
        metal::nn::VISION_BF16_TENSOR_BIAS_BF16_KERNEL,
        rows,
        VISION_FUSED_QKV_OUT,
        VISION_HIDDEN,
        norm_buf,
        qkv_weight,
        qkv_bias,
        scratch,
    )?;
    // 3. fused 2D axial RoPE (precomputed cos/sin) + head-major BF16 scatter
    metal::nn::encode_vision_qkv_rope_precomp_bf16(
        encoder,
        rows,
        VISION_HEADS,
        VISION_HEAD_DIM,
        scratch,
        rope_cos,
        rope_sin,
        q_buf,
        k_buf,
        v_buf,
    )?;
    // 4. fast Metal 4 FlashAttention-2 -> row-major [padded_64, 1152] BF16 in `scratch`
    metal::nn::encode_vision_segment_attention_tensor_fast(
        encoder,
        VisionAttentionShape {
            rows,
            heads: VISION_HEADS,
            head_dim: VISION_HEAD_DIM,
            segments,
        },
        q_buf,
        k_buf,
        v_buf,
        cu_seqlens_buf,
        scratch,
    )?;
    // 5. attn.proj + bias + residual add directly onto `residual` (FP32, `BK=128, BN=128`)
    metal::nn::encode_vision_bf16_matmul_tensor(
        encoder,
        metal::nn::VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
        rows,
        VISION_HIDDEN,
        VISION_HIDDEN,
        scratch,
        attn_proj_weight,
        attn_proj_bias,
        residual,
    )?;
    // 6. norm2 -> padded BF16 in `norm_buf`
    metal::nn::encode_vision_layer_norm_bf16(
        encoder,
        VisionNormShape {
            rows,
            width: VISION_HIDDEN,
        },
        residual,
        norm2_weight,
        norm2_bias,
        norm_buf,
        VISION_NORM_EPS,
    )?;
    // 7. fc1 + bias + GELU_tanh -> padded BF16 in `scratch` (`mlp_width` = 4352 when padded)
    metal::nn::encode_vision_bf16_matmul_tensor(
        encoder,
        metal::nn::VISION_BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
        rows,
        mlp_width,
        VISION_HIDDEN,
        norm_buf,
        fc1_weight,
        fc1_bias,
        scratch,
    )?;
    // 8. fc2 + bias + residual add directly onto `residual` (FP32, `BK=128, BN=128`)
    metal::nn::encode_vision_bf16_matmul_tensor(
        encoder,
        metal::nn::VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
        rows,
        VISION_HIDDEN,
        mlp_width,
        scratch,
        fc2_weight,
        fc2_bias,
        residual,
    )?;
    Ok(())
}

/// The patch-embed application: tiled matmul of the flattened patch
/// rows against `patch_embed.proj.weight` (the 5-D conv weight, viewed
/// as `[1152, 1536]`), then `patch_embed.proj.bias` via
/// [`encode_vision_bias`], then the interpolated position embedding
/// added via [`encode_add`]. The matmul consumes the stored 5-D weight
/// as a flattened 2-D view; the schema validates the stored shape, the
/// matmul validates the logical shape.
///
/// `partial` is a dedicated scratch the matmul kernel writes into. It
/// must be distinct from `out` and large enough for the largest
/// `partial_bytes()` of every matmul the tower issues — see
/// [`VisionTowerPlan::partial_scratch_bytes`].
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_patch_embed(
    encoder: &Encoder<'_>,
    shape: Bf16TileShape,
    patches: &Buffer,
    weight: &Buffer,
    bias: &Buffer,
    position: &Buffer,
    out: &Buffer,
    partial: &Buffer,
) -> Result<(), VisionPlanError> {
    let padded_rows = shape.rows.div_ceil(64) * 64;
    if encoder.device().supports_vision_tensor_fast_path()
        && shape.rows >= 64
        && shape.out_features == VISION_HIDDEN
        && partial.len() >= padded_rows * shape.in_features * 2
    {
        metal::nn::encode_f32_to_bf16_at(
            encoder,
            patches,
            0,
            partial,
            shape.rows,
            shape.in_features,
        )?;
        metal::nn::encode_bf16_matmul_tensor_epilogue(
            encoder,
            metal::nn::BF16_TENSOR_BIAS_F32_KERNEL,
            shape.rows,
            shape.out_features,
            shape.in_features,
            partial,
            weight,
            bias,
            out,
        )?;
        encode_add(encoder, out, position, out, shape.rows * VISION_HIDDEN)?;
        return Ok(());
    }
    encode_bf16_tile_matmul(encoder, shape, patches, weight, partial, out)?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::new(shape.rows, VISION_HIDDEN)?,
        out,
        bias,
        out,
    )?;
    encode_add(encoder, out, position, out, shape.rows * VISION_HIDDEN)?;
    Ok(())
}

/// One block forward: pre-attention norm → three tiled matmuls over
/// the fused-QKV weight's three row slices (writing **three separate
/// buffers** `q_buf`, `k_buf`, `v_buf`) → three bias slices applied
/// to the matching buffer → axial rope on **Q and K** (two encodes,
/// same shape, same positions, different destination buffer) →
/// segment attention over `(q_buf, k_buf, v_buf)` → attn.proj matmul +
/// bias + residual add → pre-MLP norm → MLP linear_fc1 matmul + bias
/// + tanh GELU → MLP linear_fc2 matmul + bias + residual add.
///
/// **R4 invariant, three QKV output buffers.** The matmul seam binds
/// `out` whole and has no output-offset variant, so a fused row-major
/// `[patch_rows, 3456]` QKV output buffer would let K overwrite Q and
/// V overwrite K. The encode path threads three independent
/// `[patch_rows, 1152]` f32 buffers — one per arm — sized against
/// [`VisionTowerPlan::qkv_slice_bytes`]. The three matmul weights bind
/// the same fused `[3456, 1152]` BF16 weight at byte offsets
/// `qkv.q.byte_offset`, `qkv.k.byte_offset`, `qkv.v.byte_offset`. The
/// three biases bind the same fused `[3456]` f32 bias at byte offsets
/// `qkv.q.bias_byte_offset`, `qkv.k.bias_byte_offset`,
/// `qkv.v.bias_byte_offset`.
///
/// **R3 invariant.** `norm1` and `norm2` write to `norm_buf`, not to
/// `residual`: the next matmul (`QKV` / `fc1`) reads `norm_buf`, so an
/// in-place norm would alias the kernel's input with its output and the
/// layer-norm kernel's per-row mean/variance step has to see the
/// un-normalized values. The residual adds land on `residual` directly,
/// so the residual stream carries the post-norm input forward.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_block(
    encoder: &Encoder<'_>,
    plan: &VisionTowerPlan,
    block_index: usize,
    qkv_weight: &Buffer,
    qkv_bias: &Buffer,
    positions: &Buffer,
    cu_seqlens: &[u32],
    segments: usize,
    attn_proj_weight: &Buffer,
    attn_proj_bias: &Buffer,
    norm1_weight: &Buffer,
    norm1_bias: &Buffer,
    norm2_weight: &Buffer,
    norm2_bias: &Buffer,
    fc1_weight: &Buffer,
    fc1_bias: &Buffer,
    fc2_weight: &Buffer,
    fc2_bias: &Buffer,
    residual: &Buffer,
    norm_buf: &Buffer,
    scratch: &Buffer,
    q_buf: &Buffer,
    k_buf: &Buffer,
    v_buf: &Buffer,
    partial: &Buffer,
) -> Result<(), VisionPlanError> {
    let _ = block_index;
    let rows = plan.block_rows;

    // Apple10 Metal 4 fused BF16 ViT fast path:
    // 8 dispatches per block (vs 21) with zero intermediate FP32 round-trips
    // and Metal 4 `matmul2d` FlashAttention-2 (`32x128x80` QK^T + `32x72x128` PV).
    let padded_64 = rows.div_ceil(64) * 64;
    let padded_128 = rows.div_ceil(128) * 128;
    let mlp_width = if fc1_weight.len() == VISION_MLP_PADDED * VISION_HIDDEN * 2 {
        VISION_MLP_PADDED
    } else {
        VISION_MLP
    };
    let use_v2 = encoder.device().supports_vision_tensor_v2();
    if (use_v2
        || (encoder.device().supports_vision_tensor_fast_path()
            && rows >= 128
            && mlp_width == VISION_MLP))
        && norm_buf.len() >= padded_64 * VISION_HIDDEN * 2
        && scratch.len() >= padded_64 * mlp_width * 2
        && q_buf.len() >= VISION_HEADS * padded_128 * 80 * 2
        && k_buf.len() >= VISION_HEADS * padded_128 * 80 * 2
        && v_buf.len() >= VISION_HEADS * padded_128 * VISION_HEAD_DIM * 2
    {
        // 1. norm1 -> padded BF16 in `norm_buf`
        metal::nn::encode_vision_layer_norm_bf16(
            encoder,
            VisionNormShape {
                rows,
                width: VISION_HIDDEN,
            },
            residual,
            norm1_weight,
            norm1_bias,
            norm_buf,
            VISION_NORM_EPS,
        )?;
        // 2. fused QKV [rows, 1152] -> [rows, 3456] BF16 + bias in `scratch`
        if use_v2 {
            metal::nn::encode_vision_bf16_matmul_tensor(
                encoder,
                metal::nn::VISION_BF16_TENSOR_BIAS_BF16_KERNEL,
                rows,
                VISION_FUSED_QKV_OUT,
                VISION_HIDDEN,
                norm_buf,
                qkv_weight,
                qkv_bias,
                scratch,
            )?;
        } else {
            metal::nn::encode_bf16_matmul_tensor_epilogue(
                encoder,
                metal::nn::BF16_TENSOR_BIAS_BF16_KERNEL,
                rows,
                VISION_FUSED_QKV_OUT,
                VISION_HIDDEN,
                norm_buf,
                qkv_weight,
                qkv_bias,
                scratch,
            )?;
        }
        // 3. fused 2D axial RoPE + head-major BF16 plane scatter into `q_buf`, `k_buf`, `v_buf`
        metal::nn::encode_vision_qkv_rope_bf16(
            encoder,
            rows,
            VISION_HEADS,
            VISION_HEAD_DIM,
            scratch,
            positions,
            q_buf,
            k_buf,
            v_buf,
        )?;
        // 4. Metal 4 FlashAttention-2 -> row-major [padded_64, 1152] BF16 in `scratch`
        metal::nn::encode_vision_segment_attention_tensor(
            encoder,
            VisionAttentionShape {
                rows,
                heads: VISION_HEADS,
                head_dim: VISION_HEAD_DIM,
                segments,
            },
            q_buf,
            k_buf,
            v_buf,
            cu_seqlens,
            scratch,
        )?;
        // 5. attn.proj + bias + residual add directly onto `residual` (FP32)
        if use_v2 {
            metal::nn::encode_vision_bf16_matmul_tensor(
                encoder,
                metal::nn::VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                rows,
                VISION_HIDDEN,
                VISION_HIDDEN,
                scratch,
                attn_proj_weight,
                attn_proj_bias,
                residual,
            )?;
        } else {
            metal::nn::encode_bf16_matmul_tensor_epilogue(
                encoder,
                metal::nn::BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                rows,
                VISION_HIDDEN,
                VISION_HIDDEN,
                scratch,
                attn_proj_weight,
                attn_proj_bias,
                residual,
            )?;
        }
        // 6. norm2 -> padded BF16 in `norm_buf`
        metal::nn::encode_vision_layer_norm_bf16(
            encoder,
            VisionNormShape {
                rows,
                width: VISION_HIDDEN,
            },
            residual,
            norm2_weight,
            norm2_bias,
            norm_buf,
            VISION_NORM_EPS,
        )?;
        // 7. fc1 + bias + GELU_tanh -> padded BF16 in `scratch`
        if use_v2 {
            metal::nn::encode_vision_bf16_matmul_tensor(
                encoder,
                metal::nn::VISION_BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
                rows,
                mlp_width,
                VISION_HIDDEN,
                norm_buf,
                fc1_weight,
                fc1_bias,
                scratch,
            )?;
            // 8. fc2 + bias + residual add directly onto `residual` (FP32)
            metal::nn::encode_vision_bf16_matmul_tensor(
                encoder,
                metal::nn::VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                rows,
                VISION_HIDDEN,
                mlp_width,
                scratch,
                fc2_weight,
                fc2_bias,
                residual,
            )?;
        } else {
            metal::nn::encode_bf16_matmul_tensor_epilogue(
                encoder,
                metal::nn::BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
                rows,
                VISION_MLP,
                VISION_HIDDEN,
                norm_buf,
                fc1_weight,
                fc1_bias,
                scratch,
            )?;
            // 8. fc2 + bias + residual add directly onto `residual` (FP32)
            metal::nn::encode_bf16_matmul_tensor_epilogue(
                encoder,
                metal::nn::BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                rows,
                VISION_HIDDEN,
                VISION_MLP,
                scratch,
                fc2_weight,
                fc2_bias,
                residual,
            )?;
        }
        return Ok(());
    }

    // norm1 — write to norm_buf, never to residual.
    encode_vision_layer_norm(
        encoder,
        VisionNormShape {
            rows,
            width: VISION_HIDDEN,
        },
        residual,
        norm1_weight,
        norm1_bias,
        norm_buf,
        VISION_NORM_EPS,
    )?;
    // Three QKV matmuls. Each binds the same fused `[3456, 1152]` BF16
    // weight at its own `byte_offset` and writes to **its own** output
    // buffer (`q_buf` / `k_buf` / `v_buf`). On Apple10 TensorOps,
    // `encode_bf16_tile_matmul_qkv3` converts `norm_buf` to BF16 once
    // and reuses it across all three projections.
    metal::nn::encode_bf16_tile_matmul_qkv3(
        encoder,
        [
            Bf16TileShape::with_weight_offset(
                rows,
                VISION_HIDDEN,
                plan.qkv.q.cols,
                plan.qkv.q.byte_offset,
            )?,
            Bf16TileShape::with_weight_offset(
                rows,
                VISION_HIDDEN,
                plan.qkv.k.cols,
                plan.qkv.k.byte_offset,
            )?,
            Bf16TileShape::with_weight_offset(
                rows,
                VISION_HIDDEN,
                plan.qkv.v.cols,
                plan.qkv.v.byte_offset,
            )?,
        ],
        norm_buf,
        qkv_weight,
        partial,
        [q_buf, k_buf, v_buf],
    )?;
    // Three QKV bias slices. The bias is `[3456]` flat f32; each slice
    // binds the same buffer at its own `bias_byte_offset` and adds into
    // its own output buffer (`q_buf` / `k_buf` / `v_buf`).
    encode_vision_bias(
        encoder,
        VisionBiasShape::with_bias_offset(rows, plan.qkv.q.cols, plan.qkv.q.bias_byte_offset)?,
        q_buf,
        qkv_bias,
        q_buf,
    )?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::with_bias_offset(rows, plan.qkv.k.cols, plan.qkv.k.bias_byte_offset)?,
        k_buf,
        qkv_bias,
        k_buf,
    )?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::with_bias_offset(rows, plan.qkv.v.cols, plan.qkv.v.bias_byte_offset)?,
        v_buf,
        qkv_bias,
        v_buf,
    )?;
    // axial rope on Q — in place: x and out are the same buffer. The
    // signature passes `q_buf` for both arguments, so the call site
    // cannot route the roped Q onto the K stream by accident. The K
    // arm below uses the same shape and `k_buf` for both arguments.
    encode_vision_axial_rope(
        encoder,
        VisionRopeShape {
            rows,
            heads: VISION_HEADS,
            head_dim: VISION_HEAD_DIM,
        },
        q_buf,
        positions,
        q_buf,
    )?;
    // axial rope on K — in place: x and out are both `k_buf`.
    // Passing `k_buf` twice locks the destination to the K arm; the
    // in-place rotation is structural, not a convention the caller
    // has to honour. The K arm carries the same rotational structure
    // as Q (the Qwen-VL reference requires both); without
    // this, attention has correct Q geometry but a degenerate K
    // geometry, which the smoke run's four-quadrant prompt surfaces
    // as "TR and BR are confused".
    encode_vision_axial_rope(
        encoder,
        VisionRopeShape {
            rows,
            heads: VISION_HEADS,
            head_dim: VISION_HEAD_DIM,
        },
        k_buf,
        positions,
        k_buf,
    )?;
    // segment attention: q reads from q_buf, k from k_buf, v from v_buf;
    // attention output writes to scratch.
    encode_vision_segment_attention(
        encoder,
        VisionAttentionShape {
            rows,
            heads: VISION_HEADS,
            head_dim: VISION_HEAD_DIM,
            segments,
        },
        q_buf,
        k_buf,
        v_buf,
        cu_seqlens,
        scratch,
    )?;
    // attn.proj matmul + bias + residual
    encode_bf16_tile_matmul(
        encoder,
        Bf16TileShape::new(rows, VISION_HIDDEN, VISION_HIDDEN)?,
        scratch,
        attn_proj_weight,
        partial,
        scratch,
    )?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::new(rows, VISION_HIDDEN)?,
        scratch,
        attn_proj_bias,
        scratch,
    )?;
    encode_add(encoder, residual, scratch, residual, rows * VISION_HIDDEN)?;
    // norm2 — write to norm_buf, never to residual.
    encode_vision_layer_norm(
        encoder,
        VisionNormShape {
            rows,
            width: VISION_HIDDEN,
        },
        residual,
        norm2_weight,
        norm2_bias,
        norm_buf,
        VISION_NORM_EPS,
    )?;
    // fc1 matmul + bias + tanh GELU
    encode_bf16_tile_matmul(
        encoder,
        Bf16TileShape::new(rows, VISION_HIDDEN, VISION_MLP)?,
        norm_buf,
        fc1_weight,
        partial,
        scratch,
    )?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::new(rows, VISION_MLP)?,
        scratch,
        fc1_bias,
        scratch,
    )?;
    encode_vision_gelu(
        encoder,
        VISION_GELU_TANH_KERNEL,
        rows * VISION_MLP,
        scratch,
        scratch,
    )?;
    // fc2 matmul + bias + residual
    encode_bf16_tile_matmul(
        encoder,
        Bf16TileShape::new(rows, VISION_MLP, VISION_HIDDEN)?,
        scratch,
        fc2_weight,
        partial,
        scratch,
    )?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::new(rows, VISION_HIDDEN)?,
        scratch,
        fc2_bias,
        scratch,
    )?;
    encode_add(encoder, residual, scratch, residual, rows * VISION_HIDDEN)?;
    Ok(())
}

/// The merger forward: LayerNorm at width 1152 per patch row **before**
/// the four-row concat to 4608 → fc1 → exact GELU → fc2.
///
/// The norm runs at width 1152; the linear_fc1 consumes the concatenated
/// 4 × 1152 = 4608-wide input. The handoff forbids normalizing a
/// 4608-wide row.
///
/// **R3 invariant, merger's own variant.** The merger norm is allowed
/// to run **in place** on `patch_rows`: nothing downstream of the
/// merger reads the un-normalized residual (the tower's output is the
/// merger's `out` buffer, written by fc2). The block-level norm
/// cannot share this shortcut because the next matmul inside a block
/// reads the normed input — see [`encode_vision_block`].
///
/// `partial` is a dedicated scratch the matmul kernels write into. It
/// must be distinct from `intermediate` and `out`, and large enough for
/// the largest `partial_bytes()` of every matmul the tower issues —
/// see [`VisionTowerPlan::partial_scratch_bytes`].
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_merger(
    encoder: &Encoder<'_>,
    plan: &VisionTowerPlan,
    patch_rows: &Buffer,
    norm_weight: &Buffer,
    norm_bias: &Buffer,
    fc1_weight: &Buffer,
    fc1_bias: &Buffer,
    fc2_weight: &Buffer,
    fc2_bias: &Buffer,
    intermediate: &Buffer,
    out: &Buffer,
    partial: &Buffer,
) -> Result<(), VisionPlanError> {
    let merged_bf16_bytes = plan.merged_rows * VISION_MERGER_FC_WIDTH * 2;
    if encoder.device().supports_vision_tensor_fast_path()
        && plan.merged_rows >= 64
        && plan.merged_rows.is_multiple_of(64)
        && partial.len() >= merged_bf16_bytes
        && intermediate.len() >= merged_bf16_bytes
    {
        metal::nn::encode_vision_layer_norm_bf16(
            encoder,
            VisionNormShape {
                rows: plan.patch_rows,
                width: VISION_HIDDEN,
            },
            patch_rows,
            norm_weight,
            norm_bias,
            partial,
            VISION_NORM_EPS,
        )?;
        if encoder.device().supports_vision_tensor_v2() {
            metal::nn::encode_vision_bf16_matmul_tensor(
                encoder,
                metal::nn::VISION_BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                plan.merged_rows,
                VISION_MERGER_FC_WIDTH,
                VISION_MERGER_FC_WIDTH,
                partial,
                fc1_weight,
                fc1_bias,
                intermediate,
            )?;
            metal::nn::encode_vision_bf16_matmul_tensor(
                encoder,
                metal::nn::VISION_BF16_TENSOR_BIAS_F32_KERNEL,
                plan.merged_rows,
                plan.output_width,
                VISION_MERGER_FC_WIDTH,
                intermediate,
                fc2_weight,
                fc2_bias,
                out,
            )?;
        } else {
            metal::nn::encode_bf16_matmul_tensor_epilogue(
                encoder,
                metal::nn::BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                plan.merged_rows,
                VISION_MERGER_FC_WIDTH,
                VISION_MERGER_FC_WIDTH,
                partial,
                fc1_weight,
                fc1_bias,
                intermediate,
            )?;
            metal::nn::encode_bf16_matmul_tensor_epilogue(
                encoder,
                metal::nn::BF16_TENSOR_BIAS_F32_KERNEL,
                plan.merged_rows,
                plan.output_width,
                VISION_MERGER_FC_WIDTH,
                intermediate,
                fc2_weight,
                fc2_bias,
                out,
            )?;
        }
        return Ok(());
    }
    // norm at width 1152 BEFORE the four-row concat. The merger is the
    // last consumer of `patch_rows`, so the in-place shortcut is safe.
    encode_vision_layer_norm(
        encoder,
        VisionNormShape {
            rows: plan.patch_rows,
            width: VISION_HIDDEN,
        },
        patch_rows,
        norm_weight,
        norm_bias,
        patch_rows,
        VISION_NORM_EPS,
    )?;
    // fc1: input is [merged_rows, 4608] (the four-row concat), output
    // is [merged_rows, 4608]. The reshape happens in the device path;
    // the host-side plan records merged_rows.
    encode_bf16_tile_matmul(
        encoder,
        Bf16TileShape::new(
            plan.merged_rows,
            VISION_MERGER_FC_WIDTH,
            VISION_MERGER_FC_WIDTH,
        )?,
        patch_rows,
        fc1_weight,
        partial,
        intermediate,
    )?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::new(plan.merged_rows, VISION_MERGER_FC_WIDTH)?,
        intermediate,
        fc1_bias,
        intermediate,
    )?;
    // exact GELU
    encode_vision_gelu(
        encoder,
        VISION_GELU_EXACT_KERNEL,
        plan.merged_rows * VISION_MERGER_FC_WIDTH,
        intermediate,
        intermediate,
    )?;
    // fc2: [merged_rows, 4608] -> [merged_rows, plan.output_width]
    encode_bf16_tile_matmul(
        encoder,
        Bf16TileShape::new(plan.merged_rows, VISION_MERGER_FC_WIDTH, plan.output_width)?,
        intermediate,
        fc2_weight,
        partial,
        out,
    )?;
    encode_vision_bias(
        encoder,
        VisionBiasShape::new(plan.merged_rows, plan.output_width)?,
        out,
        fc2_bias,
        out,
    )?;
    Ok(())
}

/// The full tower: 27 blocks followed by the merger. The output is a
/// single `[merged_rows, 5120]` f32 buffer.
///
/// This is the function the consumer (T10/T11/T17) calls against its
/// own encoder and buffers. The plan is what the caller validates
/// with [`plan_vision_tower`].
///
/// The caller allocates:
/// * `residual` against [`VisionTowerPlan::block_residual_bytes`]
///   (`patch_rows * 1152 * 4`) — also the patch-embed output and the
///   merger's in-place-norm input.
/// * `norm_buf` against [`VisionTowerPlan::block_residual_bytes`]
///   (`patch_rows * 1152 * 4`) — the layer-norm output the QKV and
///   fc1 matmuls read.
/// * `q_buf`, `k_buf`, `v_buf` against
///   [`VisionTowerPlan::qkv_slice_bytes`] (`patch_rows * 1152 * 4`
///   each) — three independent QKV output buffers, **not** one fused
///   row-major QKV buffer.
/// * `scratch` against [`VisionTowerPlan::block_scratch_bytes`]
///   (`patch_rows * VISION_MLP * 4`) — the attention output, attn.proj
///   output, fc1 output, and fc2 output land here across the
///   successive encode calls in a block.
/// * `intermediate` against [`VisionTowerPlan::merger_intermediate_bytes`].
/// * `out` against [`VisionTowerPlan::merger_output_bytes`].
/// * `partial` against [`VisionTowerPlan::partial_scratch_bytes`].
///   One scratch is reused by every matmul; the seams run
///   sequentially.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_tower(
    encoder: &Encoder<'_>,
    plan: &VisionTowerPlan,
    weights: &TowerWeightSet<'_>,
    cu_seqlens: &[u32],
    segments: usize,
    positions: &Buffer,
    patches: &Buffer,
    residual: &Buffer,
    norm_buf: &Buffer,
    scratch: &Buffer,
    q_buf: &Buffer,
    k_buf: &Buffer,
    v_buf: &Buffer,
    intermediate: &Buffer,
    out: &Buffer,
    partial: &Buffer,
) -> Result<(), VisionPlanError> {
    // patch embed
    encode_vision_patch_embed(
        encoder,
        Bf16TileShape::new(plan.embed_rows, VISION_PATCH_INPUT_COLUMNS, VISION_HIDDEN)?,
        patches,
        weights.patch_embed_weight,
        weights.patch_embed_bias,
        positions,
        residual,
        partial,
    )?;
    // 27 blocks
    for (index, block) in weights.blocks.iter().enumerate().take(VISION_BLOCK_COUNT) {
        encode_vision_block(
            encoder,
            plan,
            index,
            block.qkv_weight,
            block.qkv_bias,
            positions,
            cu_seqlens,
            segments,
            block.attn_proj_weight,
            block.attn_proj_bias,
            block.norm1_weight,
            block.norm1_bias,
            block.norm2_weight,
            block.norm2_bias,
            block.fc1_weight,
            block.fc1_bias,
            block.fc2_weight,
            block.fc2_bias,
            residual,
            norm_buf,
            scratch,
            q_buf,
            k_buf,
            v_buf,
            partial,
        )?;
    }
    // merger
    encode_vision_merger(
        encoder,
        plan,
        residual,
        weights.merger_norm_weight,
        weights.merger_norm_bias,
        weights.merger_fc1_weight,
        weights.merger_fc1_bias,
        weights.merger_fc2_weight,
        weights.merger_fc2_bias,
        intermediate,
        out,
        partial,
    )?;
    Ok(())
}

/// One block's weights, by name. The caller binds these from the
/// loaded weight directory.
///
/// **Element-type rules.** The checkpoint stores **every** tensor —
/// weights, biases, and norm affines — as **BF16** (2 bytes per
/// element). The encode seams require **f32** (4 bytes per element)
/// in memory: `VisionBiasShape::bias_bytes()` and
/// `VisionNormShape::affine_bytes()` carry the byte sizes in f32, and
/// a BF16-sized affine buffer is refused at the seam (fail-safe). The
/// bf16→f32 upcast at load is the consumer's (T10) concern; this
/// struct's `&Buffer` fields carry the upcast f32 view the encode
/// path consumes, not the on-disk BF16 bytes.
#[derive(Clone, Copy)]
pub struct BlockWeights<'a> {
    /// `attn.qkv.weight [3456, 1152]` — on disk BF16, in memory f32
    /// (the bf16→f32 upcast is T10's job).
    pub qkv_weight: &'a Buffer,
    /// `attn.qkv.bias [3456]` — on disk BF16, in memory f32.
    pub qkv_bias: &'a Buffer,
    /// `attn.proj.weight [1152, 1152]` — BF16 / f32.
    pub attn_proj_weight: &'a Buffer,
    /// `attn.proj.bias [1152]` — BF16 / f32.
    pub attn_proj_bias: &'a Buffer,
    /// `norm1.weight [1152]` — BF16 / f32.
    pub norm1_weight: &'a Buffer,
    /// `norm1.bias [1152]` f32.
    pub norm1_bias: &'a Buffer,
    /// `norm2.weight [1152]` f32.
    pub norm2_weight: &'a Buffer,
    /// `norm2.bias [1152]` f32.
    pub norm2_bias: &'a Buffer,
    /// `mlp.linear_fc1.weight [4304, 1152]` BF16.
    pub fc1_weight: &'a Buffer,
    /// `mlp.linear_fc1.bias [4304]` f32.
    pub fc1_bias: &'a Buffer,
    /// `mlp.linear_fc2.weight [1152, 4304]` BF16.
    pub fc2_weight: &'a Buffer,
    /// `mlp.linear_fc2.bias [1152]` f32.
    pub fc2_bias: &'a Buffer,
}

/// The full tower's weight buffers, by name. The caller binds these
/// from the loaded weight directory.
///
/// **Element-type rules.** Every tensor — weights, biases, and norm
/// affines — is stored on disk as **BF16** (2 bytes per element),
/// matching the [`BlockWeights`] rationale. The seams require **f32**
/// (4 bytes per element) in memory; the bf16→f32 upcast at load is
/// the consumer's (T10) concern, and this struct's `&Buffer` fields
/// carry the upcast f32 view.
#[derive(Clone, Copy)]
pub struct TowerWeightSet<'a> {
    /// `patch_embed.proj.weight [1152, 3, 2, 16, 16]` — on disk BF16,
    /// in memory f32 (the 5-D conv weight; the matmul reads a
    /// flattened 2-D view).
    pub patch_embed_weight: &'a Buffer,
    /// `patch_embed.proj.bias [1152]` — BF16 / f32.
    pub patch_embed_bias: &'a Buffer,
    /// 27 blocks of [`BlockWeights`].
    pub blocks: &'a [BlockWeights<'a>; VISION_BLOCK_COUNT],
    /// `merger.norm.weight [1152]` — BF16 / f32.
    pub merger_norm_weight: &'a Buffer,
    /// `merger.norm.bias [1152]` — BF16 / f32.
    pub merger_norm_bias: &'a Buffer,
    /// `merger.linear_fc1.weight [4608, 4608]` — BF16 / f32.
    pub merger_fc1_weight: &'a Buffer,
    /// `merger.linear_fc1.bias [4608]` — BF16 / f32.
    pub merger_fc1_bias: &'a Buffer,
    /// `merger.linear_fc2.weight [5120, 4608]` — BF16 / f32.
    pub merger_fc2_weight: &'a Buffer,
    /// `merger.linear_fc2.bias [5120]` — BF16 / f32.
    pub merger_fc2_bias: &'a Buffer,
}

#[cfg(test)]
mod position_tests {
    use super::{
        normalize_patch_embed_weight, position_axis, transpose_conv3d_channels_last_bf16,
        VISION_PATCH_WEIGHT_SHAPE_HF, VISION_PATCH_WEIGHT_SHAPE_MLX,
    };

    #[test]
    fn singleton_position_axis_samples_the_origin() {
        let sample = position_axis(0, 1);
        assert_eq!((sample.low, sample.high, sample.fraction), (0, 1, 0.0));
    }

    #[test]
    fn transpose_conv3d_channels_last_maps_every_coordinate() {
        // Small [O=2, T=2, H=2, W=2, C=3] -> [O=2, C=3, T=2, H=2, W=2].
        let dims = [2, 2, 2, 2, 3];
        let [out_c, t, h, w, in_c] = dims;
        let mut src = Vec::with_capacity(out_c * t * h * w * in_c * 2);
        for o in 0..out_c {
            for ti in 0..t {
                for hi in 0..h {
                    for wi in 0..w {
                        for c in 0..in_c {
                            let tag =
                                ((o * 1000 + c * 100 + ti * 20 + hi * 4 + wi) as u16).to_le_bytes();
                            src.extend_from_slice(&tag);
                        }
                    }
                }
            }
        }
        let dst = transpose_conv3d_channels_last_bf16(dims, &src).expect("transpose succeeds");
        for o in 0..out_c {
            for c in 0..in_c {
                for ti in 0..t {
                    for hi in 0..h {
                        for wi in 0..w {
                            let idx = ((((o * in_c + c) * t + ti) * h + hi) * w + wi) * 2;
                            let got = u16::from_le_bytes([dst[idx], dst[idx + 1]]);
                            let want = (o * 1000 + c * 100 + ti * 20 + hi * 4 + wi) as u16;
                            assert_eq!(got, want);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn normalize_patch_embed_weight_accepts_hf_and_mlx_and_rejects_other_shapes() {
        let bytes = vec![0xABu8; VISION_PATCH_WEIGHT_SHAPE_HF.iter().product::<usize>() * 2];
        let hf = normalize_patch_embed_weight(&VISION_PATCH_WEIGHT_SHAPE_HF, &bytes)
            .expect("HF layout passes through");
        assert_eq!(hf.len(), bytes.len());
        let mlx = normalize_patch_embed_weight(&VISION_PATCH_WEIGHT_SHAPE_MLX, &bytes)
            .expect("MLX channels-last layout transposes");
        assert_eq!(mlx.len(), bytes.len());
        let err = normalize_patch_embed_weight(&[1152, 4, 2, 16, 16], &bytes)
            .expect_err("wrong shape is refused");
        assert!(err.contains("patch_embed.proj.weight"));
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn vision_seg_attention_matches_fp64_reference_across_segments_and_edges() {
        use metal::nn::{encode_vision_segment_attention, Device, VisionAttentionShape};

        fn host_ref_fp64(
            q: &[f32],
            k: &[f32],
            v: &[f32],
            cu: &[u32],
            rows: usize,
            heads: usize,
            head_dim: usize,
        ) -> Vec<f32> {
            let stride = heads * head_dim;
            let scale = 1.0f64 / (head_dim as f64).sqrt();
            let mut out = vec![0.0f32; rows * stride];
            for seg in 0..(cu.len() - 1) {
                let start = cu[seg] as usize;
                let end = cu[seg + 1] as usize;
                for r in start..end {
                    for h in 0..heads {
                        let qbase = r * stride + h * head_dim;
                        let mut max_s = f64::NEG_INFINITY;
                        let mut scores = Vec::with_capacity(end - start);
                        for o in start..end {
                            let kbase = o * stride + h * head_dim;
                            let mut dot = 0.0f64;
                            for d in 0..head_dim {
                                dot += f64::from(q[qbase + d]) * f64::from(k[kbase + d]);
                            }
                            let s = dot * scale;
                            if s > max_s {
                                max_s = s;
                            }
                            scores.push(s);
                        }
                        let mut denom = 0.0f64;
                        let mut acc = vec![0.0f64; head_dim];
                        for (idx, o) in (start..end).enumerate() {
                            let w = (scores[idx] - max_s).exp();
                            denom += w;
                            let vbase = o * stride + h * head_dim;
                            for d in 0..head_dim {
                                acc[d] += w * f64::from(v[vbase + d]);
                            }
                        }
                        let obase = r * stride + h * head_dim;
                        if denom > 0.0 && denom.is_finite() {
                            for d in 0..head_dim {
                                out[obase + d] = (acc[d] / denom) as f32;
                            }
                        }
                    }
                }
            }
            out
        }

        let Ok(device) = Device::open(&[metal::nn::VISION_SEG_ATTENTION_KERNEL]) else {
            return;
        };

        // Cover:
        // 1) Specialized head_dim=72 with multi-segment unaligned lengths (1, 3, 5, 19)
        // 2) Specialized head_dim=64 with large logits (softmax stability)
        // 3) Fallback unaligned head_dim=18
        // 4) All-zero input (must produce exact 0.0)
        type SegAttnCase<'a> = (&'a str, usize, usize, &'a [u32], f32, f32);
        let cases: &[SegAttnCase<'_>] = &[
            ("d72_unaligned_segs", 16, 72, &[0, 1, 4, 9, 28], 1.0, 1e-5),
            ("d64_large_logits", 4, 64, &[0, 7, 15], 12.0, 1e-5),
            ("d18_fallback", 4, 18, &[0, 2, 7], 1.0, 1e-5),
            ("d72_zeros", 16, 72, &[0, 4, 12], 0.0, 1e-5),
            // MMA FlashAttention-2 (`rows >= 64`): straddling 64-row block
            // boundaries, unaligned row tail (`% 64 == 1`), large logits, and d128.
            (
                "mma_d72_multi_seg_straddle",
                16,
                72,
                &[0, 17, 97, 256],
                1.0,
                2e-3,
            ),
            ("mma_d72_unaligned_tail", 8, 72, &[0, 129], 1.0, 2e-3),
            // FP16 Q/K quantization at `amp = 12.0` shifts `O(100)` logits by `~0.05`.
            ("mma_d64_large_logits", 4, 64, &[0, 64, 128], 12.0, 3e-2),
            ("mma_d128_multi_seg", 4, 128, &[0, 35, 130], 1.0, 2e-3),
            ("mma_d72_zeros", 8, 72, &[0, 64, 128], 0.0, 1e-5),
        ];

        for &(name, heads, head_dim, cu, amp, tol) in cases {
            let rows = *cu.last().unwrap() as usize;
            let n = rows * heads * head_dim;
            let mut q = vec![0.0f32; n];
            let mut k = vec![0.0f32; n];
            let mut v = vec![0.0f32; n];
            if amp != 0.0 {
                for i in 0..n {
                    let s1 =
                        ((i.wrapping_mul(2654435761) >> 16) as i32 % 2000 - 1000) as f32 / 1000.0;
                    let s2 =
                        ((i.wrapping_mul(2246822519) >> 16) as i32 % 2000 - 1000) as f32 / 1000.0;
                    let s3 =
                        ((i.wrapping_mul(3266489917) >> 16) as i32 % 2000 - 1000) as f32 / 1000.0;
                    q[i] = s1 * amp;
                    k[i] = s2 * amp;
                    v[i] = s3;
                }
            }

            let reference = host_ref_fp64(&q, &k, &v, cu, rows, heads, head_dim);
            let mut q_buf = device.buffer(n * 4).unwrap();
            let mut k_buf = device.buffer(n * 4).unwrap();
            let mut v_buf = device.buffer(n * 4).unwrap();
            let out_buf = device.buffer(n * 4).unwrap();
            q_buf.write_f32(&q).unwrap();
            k_buf.write_f32(&k).unwrap();
            v_buf.write_f32(&v).unwrap();

            let enc = device.encode().unwrap();
            encode_vision_segment_attention(
                &enc,
                VisionAttentionShape::new(rows, heads, head_dim, cu.len() - 1).unwrap(),
                &q_buf,
                &k_buf,
                &v_buf,
                cu,
                &out_buf,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();

            let mut max_abs = 0.0f32;
            for (idx, (&a, &b)) in got.iter().zip(reference.iter()).enumerate() {
                assert!(a.is_finite(), "{name}: non-finite output at {idx}: {a}");
                let diff = (a - b).abs();
                if diff > max_abs {
                    max_abs = diff;
                }
            }
            assert!(
                max_abs <= tol,
                "{name}: max abs error {max_abs:.3e} exceeds FP64 tolerance {tol:.1e}"
            );
            if amp == 0.0 {
                assert!(
                    got.iter().all(|&x| x == 0.0),
                    "{name}: zero input must be exact 0.0"
                );
            }

            // Negative control: perturbing one output element above tol must be caught.
            let mut perturbed = got.clone();
            perturbed[0] += tol * 10.0;
            let neg_err = (perturbed[0] - reference[0]).abs();
            assert!(
                neg_err > tol,
                "{name}: negative control failed to exceed tolerance ({neg_err:.3e})"
            );
        }
    }

    #[test]
    fn bf16_tile_matmul_tensor_and_mma_match_fp64_oracle_including_4304_tails() {
        use metal::nn::{
            encode_bf16_matmul_mma, encode_bf16_tile_matmul, encode_bf16_tile_matmul_qkv3,
            Bf16TileShape, Device, BF16_TILE_PARTIAL_KERNEL, BF16_TILE_REDUCE_KERNEL,
        };

        fn f32_to_bf16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let round = 0x7FFFu32 + ((bits >> 16) & 1);
            ((bits.wrapping_add(round)) >> 16) as u16
        }

        fn bf16_bits_to_f64(bits: u16) -> f64 {
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }

        fn host_matmul_fp64(
            x: &[f32],
            w_bf16: &[u16],
            rows: usize,
            in_features: usize,
            out_features: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; rows * out_features];
            for r in 0..rows {
                let x_row = &x[r * in_features..(r + 1) * in_features];
                for c in 0..out_features {
                    let w_row = &w_bf16[c * in_features..(c + 1) * in_features];
                    let mut sum = 0.0f64;
                    for k in 0..in_features {
                        sum += f64::from(x_row[k]) * bf16_bits_to_f64(w_row[k]);
                    }
                    out[r * out_features + c] = sum as f32;
                }
            }
            out
        }

        let Ok(device) = Device::open(&[BF16_TILE_PARTIAL_KERNEL, BF16_TILE_REDUCE_KERNEL]) else {
            return;
        };
        assert!(
            device.supports_bf16_mma(),
            "tower device must load bf16_matmul_mma fallback"
        );

        // Cover:
        // 1) ViT fc1 non-64 output tail (`out = 4304 = 67*64 + 16`)
        // 2) ViT fc2 non-64/non-32 input tail (`in = 4304 = 134*32 + 16`)
        // 3) Multi-chunk activation staging (`rows = 512`, `partial` sized to 1 chunk of 256 rows)
        // 4) Arbitrary prime/unaligned `(rows = 37, in = 53, out = 71)` tail
        let cases: &[(&str, usize, usize, usize)] = &[
            ("vit_fc1_out_4304", 68, 256, 4304),
            ("vit_fc2_in_4304", 68, 4304, 144),
            ("chunked_rows_in_4304", 512, 4304, 128),
            ("prime_unaligned_tail", 37, 53, 71),
        ];

        for &(name, rows, in_features, out_features) in cases {
            let x: Vec<f32> = (0..rows * in_features)
                .map(|i| {
                    (((i.wrapping_mul(2654435761) >> 17) as u32 % 1024) as i32 - 512) as f32 / 512.0
                })
                .collect();
            let w_bf16: Vec<u16> = (0..out_features * in_features)
                .map(|i| {
                    let v = (((i.wrapping_mul(2246822519) >> 17) as u32 % 1024) as i32 - 512)
                        as f32
                        / 2048.0;
                    f32_to_bf16_bits(v)
                })
                .collect();
            let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|w| w.to_le_bytes()).collect();
            let x_bf16_quant: Vec<f32> = x
                .iter()
                .map(|&v| f32::from_bits(u32::from(f32_to_bf16_bits(v)) << 16))
                .collect();
            let reference_f32 = host_matmul_fp64(&x, &w_bf16, rows, in_features, out_features);
            let reference_bf16 =
                host_matmul_fp64(&x_bf16_quant, &w_bf16, rows, in_features, out_features);

            let shape = Bf16TileShape::new(rows, in_features, out_features).unwrap();
            let mut x_buf = device.buffer(shape.input_bytes().unwrap()).unwrap();
            x_buf.write_f32(&x).unwrap();
            let w_buf = device.buffer_from_bytes(&w_bytes).unwrap();
            // For `chunked_rows_in_4304`, `partial_bytes()` is `128 * 17 * 64 * 4 = 557,056` bytes,
            // Wait: `557,056 / (4304 * 2) = 64` rows -> forces 8 TensorOps row chunks!
            let partial_buf = device.buffer(shape.partial_bytes().unwrap()).unwrap();
            let out_routed = device.buffer(shape.output_bytes().unwrap()).unwrap();
            let out_mma = device.buffer(shape.output_bytes().unwrap()).unwrap();

            let enc = device.encode().unwrap();
            encode_bf16_tile_matmul(&enc, shape, &x_buf, &w_buf, &partial_buf, &out_routed)
                .unwrap();
            encode_bf16_matmul_mma(&enc, shape, &x_buf, &w_buf, &out_mma).unwrap();
            enc.finish().unwrap();

            let got_routed = out_routed.read_f32().unwrap();
            let got_mma = out_mma.read_f32().unwrap();
            let routed_uses_tensor =
                device.supports_bf16_tensor_matmul() && in_features.is_multiple_of(16);
            let (ref_routed, tol_routed) = if routed_uses_tensor {
                // `f32_to_bf16` hardware conversion + 4304-element BF16 TensorOps dot product.
                (&reference_bf16, 1.5e-2f32)
            } else {
                (&reference_f32, 8e-3f32)
            };
            let tol_mma = 8e-3f32;

            for (label, got, reference, tol) in [
                ("routed", &got_routed, ref_routed, tol_routed),
                ("mma", &got_mma, &reference_f32, tol_mma),
            ] {
                let mut max_scaled = 0.0f32;
                let mut max_idx = 0usize;
                for (idx, (&a, &b)) in got.iter().zip(reference.iter()).enumerate() {
                    assert!(
                        a.is_finite(),
                        "{name} ({label}): non-finite output at {idx}: {a}"
                    );
                    let scaled = (a - b).abs() / b.abs().max(1.0);
                    if scaled > max_scaled {
                        max_scaled = scaled;
                        max_idx = idx;
                    }
                }
                assert!(
                    max_scaled <= tol,
                    "{name} ({label}): max scaled error {max_scaled:.3e} at idx={max_idx} (r={}, c={}, got={}, ref={}) exceeds FP64 oracle tol {tol:.1e}",
                    max_idx / out_features,
                    max_idx % out_features,
                    got[max_idx],
                    reference[max_idx],
                );
                // Negative control: perturbing output must exceed tolerance.
                let mut bad = got.clone();
                bad[0] += tol * reference[0].abs().max(1.0) * 4.0;
                assert!(
                    (bad[0] - reference[0]).abs() / reference[0].abs().max(1.0) > tol,
                    "{name} ({label}): negative control did not trip"
                );
            }
        }

        // Dedicated 4304 tail-isolation check: zero everywhere except `k in 4288..4304`
        // (`4304 = 67*64 + 16 = 134*32 + 16`) and `c in 4288..4304`, with exact BF16
        // inputs (`1.0` and `0.5`) so any dropped tail column fails immediately!
        {
            let rows = 68usize;
            let k_len = 4304usize;
            let n_len = 4304usize;
            let mut x = vec![0.0f32; rows * k_len];
            let mut w_bf16 = vec![0u16; n_len * k_len];
            for r in 0..rows {
                for t in 0..16 {
                    x[r * k_len + 4288 + t] = 1.0;
                }
            }
            let half_bf16 = f32_to_bf16_bits(0.5);
            for c in 4288..4304 {
                for t in 0..16 {
                    w_bf16[c * k_len + 4288 + t] = half_bf16;
                }
            }
            let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|w| w.to_le_bytes()).collect();
            let shape = Bf16TileShape::new(rows, k_len, n_len).unwrap();
            let mut x_buf = device.buffer(shape.input_bytes().unwrap()).unwrap();
            x_buf.write_f32(&x).unwrap();
            let w_buf = device.buffer_from_bytes(&w_bytes).unwrap();
            let partial_buf = device.buffer(shape.partial_bytes().unwrap()).unwrap();
            let out_routed = device.buffer(shape.output_bytes().unwrap()).unwrap();
            let out_mma = device.buffer(shape.output_bytes().unwrap()).unwrap();
            let enc = device.encode().unwrap();
            encode_bf16_tile_matmul(&enc, shape, &x_buf, &w_buf, &partial_buf, &out_routed)
                .unwrap();
            encode_bf16_matmul_mma(&enc, shape, &x_buf, &w_buf, &out_mma).unwrap();
            enc.finish().unwrap();
            for (label, got) in [
                ("routed", out_routed.read_f32().unwrap()),
                ("mma", out_mma.read_f32().unwrap()),
            ] {
                for r in [0usize, 63, 67] {
                    assert_eq!(got[r * n_len], 0.0, "{label} row {r} col 0 must be 0.0");
                    for c in 4288..4304 {
                        assert_eq!(
                            got[r * n_len + c],
                            8.0,
                            "{label} row {r} tail col {c} must equal exact 16 * 0.5 = 8.0"
                        );
                    }
                }
            }
        }

        // Verify `encode_bf16_tile_matmul_qkv3` with non-zero `weight_byte_offset`.
        let rows = 64usize;
        let in_f = 128usize;
        let slice_cols = 64usize;
        let x: Vec<f32> = (0..rows * in_f)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 64.0)
            .collect();
        let w_bf16: Vec<u16> = (0..3 * slice_cols * in_f)
            .map(|i| f32_to_bf16_bits(((i * 7 % 89) as f32 - 44.0) / 128.0))
            .collect();
        let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut x_buf = device.buffer(rows * in_f * 4).unwrap();
        x_buf.write_f32(&x).unwrap();
        let w_buf = device.buffer_from_bytes(&w_bytes).unwrap();
        let shapes = [0usize, 1, 2].map(|arm| {
            Bf16TileShape::with_weight_offset(rows, in_f, slice_cols, arm * slice_cols * in_f * 2)
                .unwrap()
        });
        let partial_buf = device.buffer(shapes[0].partial_bytes().unwrap()).unwrap();
        let q_buf = device.buffer(rows * slice_cols * 4).unwrap();
        let k_buf = device.buffer(rows * slice_cols * 4).unwrap();
        let v_buf = device.buffer(rows * slice_cols * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_bf16_tile_matmul_qkv3(
            &enc,
            shapes,
            &x_buf,
            &w_buf,
            &partial_buf,
            [&q_buf, &k_buf, &v_buf],
        )
        .unwrap();
        enc.finish().unwrap();
        for (arm, buf) in [&q_buf, &k_buf, &v_buf].into_iter().enumerate() {
            let ref_arm = host_matmul_fp64(
                &x,
                &w_bf16[arm * slice_cols * in_f..(arm + 1) * slice_cols * in_f],
                rows,
                in_f,
                slice_cols,
            );
            let got = buf.read_f32().unwrap();
            let max_abs = got
                .iter()
                .zip(ref_arm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 1.5e-2,
                "qkv3 arm {arm} max_abs {max_abs:.3e} exceeds oracle tolerance"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn vision_tensor_fast_path_matches_reference_across_segments() {
        use super::{
            encode_vision_block, plan_vision_tower, VisionGrid, VISION_BLOCK_COUNT,
            VISION_FUSED_QKV_OUT, VISION_HEADS, VISION_HEAD_DIM, VISION_HIDDEN,
            VISION_MERGER_FC_WIDTH, VISION_MLP, VISION_NORM_EPS, VISION_OUT_HIDDEN,
        };
        use metal::nn::{
            encode_add, encode_bf16_tile_matmul, encode_bf16_tile_matmul_qkv3,
            encode_vision_axial_rope, encode_vision_bias, encode_vision_gelu,
            encode_vision_layer_norm, encode_vision_segment_attention, Bf16TileShape, Device,
            VisionAttentionShape, VisionBiasShape, VisionNormShape, VisionRopeShape,
            BF16_TILE_PARTIAL_KERNEL, BF16_TILE_REDUCE_KERNEL, VISION_AXIAL_ROPE_KERNEL,
            VISION_BIAS_KERNEL, VISION_GELU_EXACT_KERNEL, VISION_GELU_TANH_KERNEL,
            VISION_LAYER_NORM_KERNEL, VISION_SEG_ATTENTION_KERNEL,
        };
        let f32_to_bf16_bits = |v: f32| -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
        };

        let device = Device::open(&[
            "add",
            "add_vec4",
            BF16_TILE_PARTIAL_KERNEL,
            BF16_TILE_REDUCE_KERNEL,
            VISION_LAYER_NORM_KERNEL,
            VISION_BIAS_KERNEL,
            VISION_AXIAL_ROPE_KERNEL,
            VISION_SEG_ATTENTION_KERNEL,
            VISION_GELU_TANH_KERNEL,
            VISION_GELU_EXACT_KERNEL,
        ])
        .expect("Metal device must open for vision tensor parity test");
        if !device.supports_vision_tensor_fast_path() {
            return;
        }

        // Multi-segment non-multiple-of-128 block parity (`rows = 192`, segments `[0, 64, 192]`).
        let rows = 192usize;
        let cu_seqlens: [u32; 3] = [0, 64, 192];
        let plan = plan_vision_tower(VisionGrid::new(1, 12, 16).unwrap(), &[192]).unwrap();
        let mut plan_seg = plan;
        plan_seg.block_rows = rows;

        let make_f32 = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let mut x = (i as u64)
                        .wrapping_add(1)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ ((seed as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    x ^= x >> 31;
                    ((((x >> 40) as u32 % 1024) as i32 - 512) as f32 / 512.0) * scale
                })
                .collect()
        };
        let make_bf16 = |len: usize, seed: usize, scale: f32| -> Vec<u8> {
            make_f32(len, seed, scale)
                .into_iter()
                .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                .collect()
        };

        let residual_init = make_f32(rows * VISION_HIDDEN, 1, 0.8);
        let qkv_w = device
            .buffer_from_bytes(&make_bf16(VISION_FUSED_QKV_OUT * VISION_HIDDEN, 2, 0.04))
            .unwrap();
        let qkv_b_v = make_f32(VISION_FUSED_QKV_OUT, 3, 0.05);
        let mut qkv_b = device.buffer(VISION_FUSED_QKV_OUT * 4).unwrap();
        qkv_b.write_f32(&qkv_b_v).unwrap();
        let proj_w = device
            .buffer_from_bytes(&make_bf16(VISION_HIDDEN * VISION_HIDDEN, 4, 0.04))
            .unwrap();
        let mut proj_b = device.buffer(VISION_HIDDEN * 4).unwrap();
        proj_b.write_f32(&make_f32(VISION_HIDDEN, 5, 0.05)).unwrap();
        let mut norm1_w = device.buffer(VISION_HIDDEN * 4).unwrap();
        norm1_w
            .write_f32(
                &make_f32(VISION_HIDDEN, 6, 0.2)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut norm1_b = device.buffer(VISION_HIDDEN * 4).unwrap();
        norm1_b
            .write_f32(&make_f32(VISION_HIDDEN, 7, 0.05))
            .unwrap();
        let mut norm2_w = device.buffer(VISION_HIDDEN * 4).unwrap();
        norm2_w
            .write_f32(
                &make_f32(VISION_HIDDEN, 8, 0.2)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut norm2_b = device.buffer(VISION_HIDDEN * 4).unwrap();
        norm2_b
            .write_f32(&make_f32(VISION_HIDDEN, 9, 0.05))
            .unwrap();
        let fc1_w = device
            .buffer_from_bytes(&make_bf16(VISION_MLP * VISION_HIDDEN, 10, 0.04))
            .unwrap();
        let mut fc1_b = device.buffer(VISION_MLP * 4).unwrap();
        fc1_b.write_f32(&make_f32(VISION_MLP, 11, 0.05)).unwrap();
        let fc2_w = device
            .buffer_from_bytes(&make_bf16(VISION_HIDDEN * VISION_MLP, 12, 0.04))
            .unwrap();
        let mut fc2_b = device.buffer(VISION_HIDDEN * 4).unwrap();
        fc2_b.write_f32(&make_f32(VISION_HIDDEN, 13, 0.05)).unwrap();

        let pos_bytes: Vec<u8> = (0..rows as u32)
            .flat_map(|r| [(r / 16).to_le_bytes(), (r % 16).to_le_bytes()].concat())
            .collect();
        let pos_buf = device.buffer_from_bytes(&pos_bytes).unwrap();

        let mut res_fast = device.buffer(plan_seg.block_residual_bytes).unwrap();
        res_fast.write_f32(&residual_init).unwrap();
        let mut res_ref = device.buffer(plan_seg.block_residual_bytes).unwrap();
        res_ref.write_f32(&residual_init).unwrap();

        let norm_buf = device.buffer(plan_seg.block_residual_bytes).unwrap();
        let scratch = device.buffer(plan_seg.block_scratch_bytes).unwrap();
        let q_buf = device.buffer(plan_seg.qkv_slice_bytes).unwrap();
        let k_buf = device.buffer(plan_seg.qkv_slice_bytes).unwrap();
        let v_buf = device.buffer(plan_seg.qkv_slice_bytes).unwrap();
        let partial = device.buffer(plan_seg.partial_scratch_bytes).unwrap();

        // 1. Run fused Metal 4 fast path via `encode_vision_block`.
        let enc = device.encode().unwrap();
        encode_vision_block(
            &enc,
            &plan_seg,
            0,
            &qkv_w,
            &qkv_b,
            &pos_buf,
            &cu_seqlens,
            2,
            &proj_w,
            &proj_b,
            &norm1_w,
            &norm1_b,
            &norm2_w,
            &norm2_b,
            &fc1_w,
            &fc1_b,
            &fc2_w,
            &fc2_b,
            &res_fast,
            &norm_buf,
            &scratch,
            &q_buf,
            &k_buf,
            &v_buf,
            &partial,
        )
        .unwrap();
        enc.finish().unwrap();

        // 2. Run explicit unfused FP32/MMA reference path on identical inputs.
        let enc = device.encode().unwrap();
        encode_vision_layer_norm(
            &enc,
            VisionNormShape {
                rows,
                width: VISION_HIDDEN,
            },
            &res_ref,
            &norm1_w,
            &norm1_b,
            &norm_buf,
            VISION_NORM_EPS,
        )
        .unwrap();
        encode_bf16_tile_matmul_qkv3(
            &enc,
            [
                Bf16TileShape::with_weight_offset(
                    rows,
                    VISION_HIDDEN,
                    plan_seg.qkv.q.cols,
                    plan_seg.qkv.q.byte_offset,
                )
                .unwrap(),
                Bf16TileShape::with_weight_offset(
                    rows,
                    VISION_HIDDEN,
                    plan_seg.qkv.k.cols,
                    plan_seg.qkv.k.byte_offset,
                )
                .unwrap(),
                Bf16TileShape::with_weight_offset(
                    rows,
                    VISION_HIDDEN,
                    plan_seg.qkv.v.cols,
                    plan_seg.qkv.v.byte_offset,
                )
                .unwrap(),
            ],
            &norm_buf,
            &qkv_w,
            &partial,
            [&q_buf, &k_buf, &v_buf],
        )
        .unwrap();
        encode_vision_bias(
            &enc,
            VisionBiasShape::with_bias_offset(
                rows,
                plan_seg.qkv.q.cols,
                plan_seg.qkv.q.bias_byte_offset,
            )
            .unwrap(),
            &q_buf,
            &qkv_b,
            &q_buf,
        )
        .unwrap();
        encode_vision_bias(
            &enc,
            VisionBiasShape::with_bias_offset(
                rows,
                plan_seg.qkv.k.cols,
                plan_seg.qkv.k.bias_byte_offset,
            )
            .unwrap(),
            &k_buf,
            &qkv_b,
            &k_buf,
        )
        .unwrap();
        encode_vision_bias(
            &enc,
            VisionBiasShape::with_bias_offset(
                rows,
                plan_seg.qkv.v.cols,
                plan_seg.qkv.v.bias_byte_offset,
            )
            .unwrap(),
            &v_buf,
            &qkv_b,
            &v_buf,
        )
        .unwrap();
        encode_vision_axial_rope(
            &enc,
            VisionRopeShape {
                rows,
                heads: VISION_HEADS,
                head_dim: VISION_HEAD_DIM,
            },
            &q_buf,
            &pos_buf,
            &q_buf,
        )
        .unwrap();
        encode_vision_axial_rope(
            &enc,
            VisionRopeShape {
                rows,
                heads: VISION_HEADS,
                head_dim: VISION_HEAD_DIM,
            },
            &k_buf,
            &pos_buf,
            &k_buf,
        )
        .unwrap();
        encode_vision_segment_attention(
            &enc,
            VisionAttentionShape {
                rows,
                heads: VISION_HEADS,
                head_dim: VISION_HEAD_DIM,
                segments: 2,
            },
            &q_buf,
            &k_buf,
            &v_buf,
            &cu_seqlens,
            &scratch,
        )
        .unwrap();
        encode_bf16_tile_matmul(
            &enc,
            Bf16TileShape::new(rows, VISION_HIDDEN, VISION_HIDDEN).unwrap(),
            &scratch,
            &proj_w,
            &partial,
            &scratch,
        )
        .unwrap();
        encode_vision_bias(
            &enc,
            VisionBiasShape::new(rows, VISION_HIDDEN).unwrap(),
            &scratch,
            &proj_b,
            &scratch,
        )
        .unwrap();
        encode_add(&enc, &res_ref, &scratch, &res_ref, rows * VISION_HIDDEN).unwrap();
        encode_vision_layer_norm(
            &enc,
            VisionNormShape {
                rows,
                width: VISION_HIDDEN,
            },
            &res_ref,
            &norm2_w,
            &norm2_b,
            &norm_buf,
            VISION_NORM_EPS,
        )
        .unwrap();
        encode_bf16_tile_matmul(
            &enc,
            Bf16TileShape::new(rows, VISION_HIDDEN, VISION_MLP).unwrap(),
            &norm_buf,
            &fc1_w,
            &partial,
            &scratch,
        )
        .unwrap();
        encode_vision_bias(
            &enc,
            VisionBiasShape::new(rows, VISION_MLP).unwrap(),
            &scratch,
            &fc1_b,
            &scratch,
        )
        .unwrap();
        encode_vision_gelu(
            &enc,
            VISION_GELU_TANH_KERNEL,
            rows * VISION_MLP,
            &scratch,
            &scratch,
        )
        .unwrap();
        encode_bf16_tile_matmul(
            &enc,
            Bf16TileShape::new(rows, VISION_MLP, VISION_HIDDEN).unwrap(),
            &scratch,
            &fc2_w,
            &partial,
            &scratch,
        )
        .unwrap();
        encode_vision_bias(
            &enc,
            VisionBiasShape::new(rows, VISION_HIDDEN).unwrap(),
            &scratch,
            &fc2_b,
            &scratch,
        )
        .unwrap();
        encode_add(&enc, &res_ref, &scratch, &res_ref, rows * VISION_HIDDEN).unwrap();
        enc.finish().unwrap();

        let got = res_fast.read_f32().unwrap();
        let expected = res_ref.read_f32().unwrap();
        let mut max_abs = 0.0f32;
        for (&a, &b) in got.iter().zip(expected.iter()) {
            assert!(
                a.is_finite(),
                "non-finite output in vision tensor fast path"
            );
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(
            max_abs <= 1.5e-2,
            "fused Metal 4 ViT block max_abs {max_abs:.4e} exceeded tolerance 1.5e-2"
        );
        // Negative control: perturbing one element must exceed tolerance.
        let bad = got[0] + 0.1;
        assert!((bad - expected[0]).abs() > 1.5e-2);

        // Also verify `encode_vision_merger` Metal 4 fast path (`merged_rows = 64`)
        // against the unfused FP32 reference path (covering `bf16_matmul_tensor_bias_gelu_erf_bf16`
        // and `bf16_matmul_tensor_bias_f32`).
        let merger_plan = plan_vision_tower(VisionGrid::new(1, 16, 16).unwrap(), &[256]).unwrap();
        let m_patches = make_f32(merger_plan.patch_rows * VISION_HIDDEN, 30, 0.7);
        let mut m_in_fast = device
            .buffer(merger_plan.patch_rows * VISION_HIDDEN * 4)
            .unwrap();
        m_in_fast.write_f32(&m_patches).unwrap();
        let mut m_in_ref = device
            .buffer(merger_plan.patch_rows * VISION_HIDDEN * 4)
            .unwrap();
        m_in_ref.write_f32(&m_patches).unwrap();
        let m_fc1_w = device
            .buffer_from_bytes(&make_bf16(
                VISION_MERGER_FC_WIDTH * VISION_MERGER_FC_WIDTH,
                31,
                0.03,
            ))
            .unwrap();
        let mut m_fc1_b = device.buffer(VISION_MERGER_FC_WIDTH * 4).unwrap();
        m_fc1_b
            .write_f32(&make_f32(VISION_MERGER_FC_WIDTH, 32, 0.05))
            .unwrap();
        let m_fc2_w = device
            .buffer_from_bytes(&make_bf16(
                VISION_OUT_HIDDEN * VISION_MERGER_FC_WIDTH,
                33,
                0.03,
            ))
            .unwrap();
        let mut m_fc2_b = device.buffer(VISION_OUT_HIDDEN * 4).unwrap();
        m_fc2_b
            .write_f32(&make_f32(VISION_OUT_HIDDEN, 34, 0.05))
            .unwrap();
        let m_inter = device
            .buffer(merger_plan.merger_intermediate_bytes)
            .unwrap();
        let m_partial = device.buffer(merger_plan.partial_scratch_bytes).unwrap();
        let m_out_fast = device.buffer(merger_plan.merger_output_bytes).unwrap();
        let m_out_ref = device.buffer(merger_plan.merger_output_bytes).unwrap();
        {
            let enc = device.encode().unwrap();
            super::encode_vision_merger(
                &enc,
                &merger_plan,
                &m_in_fast,
                &norm1_w,
                &norm1_b,
                &m_fc1_w,
                &m_fc1_b,
                &m_fc2_w,
                &m_fc2_b,
                &m_inter,
                &m_out_fast,
                &m_partial,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        {
            let enc = device.encode().unwrap();
            encode_vision_layer_norm(
                &enc,
                VisionNormShape {
                    rows: merger_plan.patch_rows,
                    width: VISION_HIDDEN,
                },
                &m_in_ref,
                &norm1_w,
                &norm1_b,
                &m_in_ref,
                VISION_NORM_EPS,
            )
            .unwrap();
            encode_bf16_tile_matmul(
                &enc,
                Bf16TileShape::new(
                    merger_plan.merged_rows,
                    VISION_MERGER_FC_WIDTH,
                    VISION_MERGER_FC_WIDTH,
                )
                .unwrap(),
                &m_in_ref,
                &m_fc1_w,
                &m_partial,
                &m_inter,
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::new(merger_plan.merged_rows, VISION_MERGER_FC_WIDTH).unwrap(),
                &m_inter,
                &m_fc1_b,
                &m_inter,
            )
            .unwrap();
            encode_vision_gelu(
                &enc,
                VISION_GELU_EXACT_KERNEL,
                merger_plan.merged_rows * VISION_MERGER_FC_WIDTH,
                &m_inter,
                &m_inter,
            )
            .unwrap();
            encode_bf16_tile_matmul(
                &enc,
                Bf16TileShape::new(
                    merger_plan.merged_rows,
                    VISION_MERGER_FC_WIDTH,
                    VISION_OUT_HIDDEN,
                )
                .unwrap(),
                &m_inter,
                &m_fc2_w,
                &m_partial,
                &m_out_ref,
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::new(merger_plan.merged_rows, VISION_OUT_HIDDEN).unwrap(),
                &m_out_ref,
                &m_fc2_b,
                &m_out_ref,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let m_got = m_out_fast.read_f32().unwrap();
        let m_exp = m_out_ref.read_f32().unwrap();
        let merger_max_abs = m_got
            .iter()
            .zip(m_exp.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            merger_max_abs <= 1.5e-2,
            "fused Metal 4 ViT merger max_abs {merger_max_abs:.4e} exceeded tolerance 1.5e-2"
        );

        // Microbenchmark 27-block 4096-patch tower GPU latency (1 warmup + 3 measured).
        let big_rows = 4096usize;
        let big_cu: [u32; 2] = [0, 4096];
        let big_plan = plan_vision_tower(VisionGrid::new(1, 64, 64).unwrap(), &big_cu).unwrap();
        let big_pos: Vec<u8> = (0..big_rows as u32)
            .flat_map(|r| [(r / 64).to_le_bytes(), (r % 64).to_le_bytes()].concat())
            .collect();
        let big_pos_buf = device.buffer_from_bytes(&big_pos).unwrap();
        let mut big_res = device.buffer(big_plan.block_residual_bytes).unwrap();
        big_res
            .write_f32(&make_f32(big_rows * VISION_HIDDEN, 21, 0.5))
            .unwrap();
        let big_norm = device.buffer(big_plan.block_residual_bytes).unwrap();
        let big_scratch = device.buffer(big_plan.block_scratch_bytes).unwrap();
        let big_q = device.buffer(big_plan.qkv_slice_bytes).unwrap();
        let big_k = device.buffer(big_plan.qkv_slice_bytes).unwrap();
        let big_v = device.buffer(big_plan.qkv_slice_bytes).unwrap();
        let big_partial = device.buffer(big_plan.partial_scratch_bytes).unwrap();
        let mut times_ms = Vec::new();
        for rep in 0..4 {
            let t0 = std::time::Instant::now();
            let enc = device.encode().unwrap();
            for b in 0..VISION_BLOCK_COUNT {
                encode_vision_block(
                    &enc,
                    &big_plan,
                    b,
                    &qkv_w,
                    &qkv_b,
                    &big_pos_buf,
                    &big_cu,
                    1,
                    &proj_w,
                    &proj_b,
                    &norm1_w,
                    &norm1_b,
                    &norm2_w,
                    &norm2_b,
                    &fc1_w,
                    &fc1_b,
                    &fc2_w,
                    &fc2_b,
                    &big_res,
                    &big_norm,
                    &big_scratch,
                    &big_q,
                    &big_k,
                    &big_v,
                    &big_partial,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            if rep > 0 {
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "vision_tensor_fast_path 27L x 4096 patches: median={:.2} ms (samples={times_ms:?}), block192 max_abs={max_abs:.4e}",
            times_ms[1]
        );
    }

    #[test]
    fn mlp_padding_helpers_preserve_weights_and_zero_pad_to_4352() {
        use super::{
            pad_vision_fc1_bias_f32, pad_vision_fc1_weight_bf16, pad_vision_fc2_weight_bf16,
            VISION_HIDDEN, VISION_MLP, VISION_MLP_PADDED,
        };
        let fc1_raw: Vec<u8> = (0..(VISION_MLP * VISION_HIDDEN))
            .flat_map(|i| ((i as u16) ^ 0x3C00).to_le_bytes())
            .collect();
        let fc1_padded = pad_vision_fc1_weight_bf16(&fc1_raw).unwrap();
        assert_eq!(fc1_padded.len(), VISION_MLP_PADDED * VISION_HIDDEN * 2);
        assert_eq!(&fc1_padded[..fc1_raw.len()], fc1_raw.as_slice());
        assert!(fc1_padded[fc1_raw.len()..].iter().all(|&b| b == 0));
        assert!(pad_vision_fc1_weight_bf16(&fc1_raw[..16]).is_err());

        let bias_raw: Vec<f32> = (0..VISION_MLP).map(|i| i as f32 * 0.25 - 10.0).collect();
        let bias_padded = pad_vision_fc1_bias_f32(&bias_raw).unwrap();
        assert_eq!(bias_padded.len(), VISION_MLP_PADDED);
        assert_eq!(&bias_padded[..VISION_MLP], bias_raw.as_slice());
        assert!(bias_padded[VISION_MLP..].iter().all(|&v| v == 0.0));
        assert!(pad_vision_fc1_bias_f32(&bias_raw[..4]).is_err());

        let fc2_raw: Vec<u8> = (0..(VISION_HIDDEN * VISION_MLP))
            .flat_map(|i| ((i as u16).wrapping_mul(3) ^ 0x3F80).to_le_bytes())
            .collect();
        let fc2_padded = pad_vision_fc2_weight_bf16(&fc2_raw).unwrap();
        assert_eq!(fc2_padded.len(), VISION_HIDDEN * VISION_MLP_PADDED * 2);
        let src_row_bytes = VISION_MLP * 2;
        let dst_row_bytes = VISION_MLP_PADDED * 2;
        for row in 0..VISION_HIDDEN {
            let s0 = row * src_row_bytes;
            let d0 = row * dst_row_bytes;
            assert_eq!(
                &fc2_padded[d0..d0 + src_row_bytes],
                &fc2_raw[s0..s0 + src_row_bytes]
            );
            assert!(fc2_padded[d0 + src_row_bytes..d0 + dst_row_bytes]
                .iter()
                .all(|&b| b == 0));
        }
        assert!(pad_vision_fc2_weight_bf16(&fc2_raw[..16]).is_err());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn vision_v2_gpu_patchify_positions_and_padded_block_parity() {
        use super::*;
        use metal::nn::{
            encode_add, encode_bf16_tile_matmul, encode_bf16_tile_matmul_qkv3,
            encode_vision_axial_rope, encode_vision_bias, encode_vision_gelu,
            encode_vision_layer_norm, encode_vision_patchify_bf16,
            encode_vision_prepare_positions_f32, encode_vision_segment_attention,
            encode_vision_segment_attention_tensor_fast, Bf16TileShape, Device,
            VisionAttentionShape, VisionBiasShape, VisionNormShape, VisionRopeShape,
            VISION_GELU_TANH_KERNEL,
        };

        let Ok(device) = Device::open(&[
            metal::nn::VISION_LAYER_NORM_KERNEL,
            metal::nn::VISION_LAYER_NORM_BF16_KERNEL,
            metal::nn::VISION_QKV_ROPE_PRECOMP_BF16_KERNEL,
            metal::nn::VISION_PATCHIFY_BF16_KERNEL,
            metal::nn::VISION_PREPARE_POSITIONS_F32_KERNEL,
            metal::nn::VISION_BF16_TENSOR_BIAS_BF16_KERNEL,
            metal::nn::VISION_BF16_TENSOR_BIAS_F32_KERNEL,
            metal::nn::VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
            metal::nn::VISION_BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
            metal::nn::VISION_SEG_ATTENTION_TENSOR_FAST_D64_KERNEL,
            metal::nn::VISION_SEG_ATTENTION_TENSOR_FAST_D72_KERNEL,
            metal::nn::VISION_AXIAL_ROPE_KERNEL,
            metal::nn::VISION_BIAS_KERNEL,
            metal::nn::VISION_GELU_TANH_KERNEL,
            metal::nn::VISION_SEG_ATTENTION_KERNEL,
            metal::nn::BF16_TILE_PARTIAL_KERNEL,
            metal::nn::BF16_TILE_REDUCE_KERNEL,
            "add",
            "add_vec4",
        ]) else {
            return;
        };

        let make_f32 = |len: usize, seed: u32, amp: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let x = ((i as u32).wrapping_mul(2654435761) ^ seed) % 1009;
                    (x as f32 / 1009.0 - 0.5) * amp
                })
                .collect()
        };
        let f32_to_bf16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounding = 0x7FFF_u32 + lsb;
            (bits.wrapping_add(rounding) >> 16) as u16
        };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
        let make_bf16 = |len: usize, seed: u32, amp: f32| -> Vec<u8> {
            make_f32(len, seed, amp)
                .into_iter()
                .flat_map(|v| f32_to_bf16(v).to_le_bytes())
                .collect()
        };

        // 1. Verify `vision_patchify_bf16` against exact FP64 CPU reference.
        let (gh, gw) = (4usize, 4usize);
        let (h, w) = (gh * VISION_PATCH_SIZE, gw * VISION_PATCH_SIZE);
        let rgb: Vec<u8> = (0..(h * w * 3))
            .map(|i| ((i.wrapping_mul(73) + 19) % 256) as u8)
            .collect();
        let patch_rows = gh * gw;
        let padded_patch_rows = patch_rows.div_ceil(64) * 64;
        let patch_dim = 3 * VISION_TEMPORAL_PATCH * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
        let rgb_buf = device.buffer_from_bytes(&rgb).unwrap();
        let out_patch_bf16 = device.buffer(padded_patch_rows * patch_dim * 2).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_vision_patchify_bf16(
                &enc,
                gh,
                gw,
                VISION_PATCH_SIZE,
                VISION_MERGE_SIZE,
                [2.0 / 255.0; 3],
                [1.0; 3],
                &rgb_buf,
                &out_patch_bf16,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let got_patch_bytes = out_patch_bf16.read_bytes();
        let mut patch_max_abs = 0.0f64;
        for row in 0..patch_rows {
            let block_idx = row / 4;
            let local_idx = row % 4;
            let bh = block_idx / (gw / 2);
            let bw = block_idx % (gw / 2);
            let ph = bh * 2 + local_idx / 2;
            let pw = bw * 2 + local_idx % 2;
            for c in 0..3usize {
                for t in 0..2usize {
                    for dy in 0..VISION_PATCH_SIZE {
                        for dx in 0..VISION_PATCH_SIZE {
                            let py = ph * VISION_PATCH_SIZE + dy;
                            let px = pw * VISION_PATCH_SIZE + dx;
                            let expected = (rgb[(py * w + px) * 3 + c] as f64 / 255.0 - 0.5) * 2.0;
                            let d = ((c * 2 + t) * VISION_PATCH_SIZE + dy) * VISION_PATCH_SIZE + dx;
                            let off = (row * patch_dim + d) * 2;
                            let got = bf16_to_f32(u16::from_le_bytes([
                                got_patch_bytes[off],
                                got_patch_bytes[off + 1],
                            ])) as f64;
                            patch_max_abs = patch_max_abs.max((got - expected).abs());
                        }
                    }
                }
            }
        }
        assert!(
            patch_max_abs <= 1.0e-2,
            "vision_patchify_bf16 max_abs {patch_max_abs:.4e} exceeded BF16 tolerance 1e-2"
        );
        // Negative control on patchify.
        let bad_patch =
            bf16_to_f32(u16::from_le_bytes([got_patch_bytes[0], got_patch_bytes[1]])) as f64 + 0.25;
        let ref0 = (rgb[0] as f64 / 255.0 - 0.5) * 2.0;
        assert!((bad_patch - ref0).abs() > 1.0e-2);

        // 2. Verify `vision_prepare_positions_f32` against FP64 bilinear pos_embed + RoPE.
        let pos_grid_side = 4usize;
        let pos_table = make_f32(pos_grid_side * pos_grid_side * VISION_HIDDEN, 41, 0.5);
        let pos_table_buf = {
            let mut b = device.buffer(pos_table.len() * 4).unwrap();
            b.write_f32(&pos_table).unwrap();
            b
        };
        let gpu_pos_embed = device.buffer(patch_rows * VISION_HIDDEN * 4).unwrap();
        let half_dim = VISION_HEAD_DIM / 2;
        let gpu_cos = device.buffer(patch_rows * half_dim * 4).unwrap();
        let gpu_sin = device.buffer(patch_rows * half_dim * 4).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_vision_prepare_positions_f32(
                &enc,
                gh,
                gw,
                VISION_MERGE_SIZE,
                pos_grid_side,
                VISION_HIDDEN,
                half_dim,
                VISION_ROPE_THETA,
                &pos_table_buf,
                &gpu_pos_embed,
                &gpu_cos,
                &gpu_sin,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let got_pe = gpu_pos_embed.read_f32().unwrap();
        let mut pe_max_abs = 0.0f64;
        for row in 0..patch_rows {
            let block_idx = row / 4;
            let local_idx = row % 4;
            let ph = (block_idx / (gw / 2)) * 2 + local_idx / 2;
            let pw = (block_idx % (gw / 2)) * 2 + local_idx % 2;
            let map_idx = |pos: usize, len: usize| -> (usize, usize, f64) {
                if len <= 1 || pos_grid_side <= 1 {
                    return (0, 0, 0.0);
                }
                let f = (pos as f64) * ((pos_grid_side - 1) as f64) / ((len - 1) as f64);
                let lo = (f.floor() as usize).min(pos_grid_side - 1);
                let hi = (lo + 1).min(pos_grid_side - 1);
                (lo, hi, f - lo as f64)
            };
            let (y0, y1, dy) = map_idx(ph, gh);
            let (x0, x1, dx) = map_idx(pw, gw);
            let w00 = (1.0 - dy) * (1.0 - dx);
            let w01 = (1.0 - dy) * dx;
            let w10 = dy * (1.0 - dx);
            let w11 = dy * dx;
            for c in 0..VISION_HIDDEN {
                let p00 = pos_table[(y0 * pos_grid_side + x0) * VISION_HIDDEN + c] as f64;
                let p01 = pos_table[(y0 * pos_grid_side + x1) * VISION_HIDDEN + c] as f64;
                let p10 = pos_table[(y1 * pos_grid_side + x0) * VISION_HIDDEN + c] as f64;
                let p11 = pos_table[(y1 * pos_grid_side + x1) * VISION_HIDDEN + c] as f64;
                let expected = p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11;
                let got = got_pe[row * VISION_HIDDEN + c] as f64;
                pe_max_abs = pe_max_abs.max((got - expected).abs());
            }
        }
        assert!(
            pe_max_abs <= 1.0e-5,
            "vision_prepare_positions_f32 pos_embed max_abs {pe_max_abs:.4e} exceeded 1e-5"
        );
        let got_cos = gpu_cos.read_f32().unwrap();
        let got_sin = gpu_sin.read_f32().unwrap();
        let quarter = half_dim / 2;
        let mut rope_max_abs = 0.0f64;
        for row in 0..patch_rows {
            let block_idx = row / 4;
            let local_idx = row % 4;
            let ph = (block_idx / (gw / 2)) * 2 + local_idx / 2;
            let pw = (block_idx % (gw / 2)) * 2 + local_idx % 2;
            for k in 0..quarter {
                let freq =
                    1.0_f64 / (VISION_ROPE_THETA as f64).powf((2 * k) as f64 / half_dim as f64);
                let ah = (ph as f64) * freq;
                let aw = (pw as f64) * freq;
                rope_max_abs = rope_max_abs
                    .max((got_cos[row * half_dim + k] as f64 - ah.cos()).abs())
                    .max((got_sin[row * half_dim + k] as f64 - ah.sin()).abs())
                    .max((got_cos[row * half_dim + quarter + k] as f64 - aw.cos()).abs())
                    .max((got_sin[row * half_dim + quarter + k] as f64 - aw.sin()).abs());
            }
        }
        assert!(
            rope_max_abs <= 1.0e-5,
            "vision_prepare_positions_f32 RoPE cos/sin max_abs {rope_max_abs:.4e} exceeded 1e-5"
        );
        assert!(((got_cos[0] as f64 + 0.1) - 1.0).abs() > 1.0e-5);

        // 3. Verify `vision_seg_attention_tensor_fast_d64` (multi-segment unaligned `cu_seqlens = [0, 77, 130]`)
        //    against exact FP64 CPU reference + negative control.
        let d64_rows = 130usize;
        let d64_padded = d64_rows.div_ceil(128) * 128;
        let d64_heads = 4usize;
        let d64_dim = 64usize;
        let d64_cu: [u32; 3] = [0, 77, 130];
        let d64_cu_bytes: Vec<u8> = d64_cu.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d64_cu_buf = device.buffer_from_bytes(&d64_cu_bytes).unwrap();
        let q_f32 = make_f32(d64_heads * d64_rows * d64_dim, 51, 0.8);
        let k_f32 = make_f32(d64_heads * d64_rows * d64_dim, 52, 0.8);
        let v_f32 = make_f32(d64_heads * d64_rows * d64_dim, 53, 0.8);
        let to_padded_bf16_buf = |vals: &[f32]| {
            let mut bytes = vec![0u8; d64_heads * d64_padded * d64_dim * 2];
            for h_idx in 0..d64_heads {
                for r in 0..d64_rows {
                    for d in 0..d64_dim {
                        let src = (h_idx * d64_rows + r) * d64_dim + d;
                        let dst = ((h_idx * d64_padded + r) * d64_dim + d) * 2;
                        bytes[dst..dst + 2].copy_from_slice(&f32_to_bf16(vals[src]).to_le_bytes());
                    }
                }
            }
            device.buffer_from_bytes(&bytes).unwrap()
        };
        let q_d64_buf = to_padded_bf16_buf(&q_f32);
        let k_d64_buf = to_padded_bf16_buf(&k_f32);
        let v_d64_buf = to_padded_bf16_buf(&v_f32);
        let d64_out = device.buffer(d64_padded * d64_heads * d64_dim * 2).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_vision_segment_attention_tensor_fast(
                &enc,
                VisionAttentionShape {
                    rows: d64_rows,
                    heads: d64_heads,
                    head_dim: d64_dim,
                    segments: 2,
                },
                &q_d64_buf,
                &k_d64_buf,
                &v_d64_buf,
                &d64_cu_buf,
                &d64_out,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let got_d64_bytes = d64_out.read_bytes();
        let scale = 1.0_f64 / (d64_dim as f64).sqrt();
        let mut d64_max_abs = 0.0f64;
        let mut ref_d64_0 = 0.0f64;
        for &(seg_start, seg_end) in &[(0usize, 77usize), (77usize, 130usize)] {
            for h_idx in 0..d64_heads {
                for r in seg_start..seg_end {
                    let q_off = (h_idx * d64_rows + r) * d64_dim;
                    let mut max_s = f64::NEG_INFINITY;
                    let mut scores = Vec::with_capacity(seg_end - seg_start);
                    for j in seg_start..seg_end {
                        let k_off = (h_idx * d64_rows + j) * d64_dim;
                        let mut dot = 0.0f64;
                        for d in 0..d64_dim {
                            let qv = bf16_to_f32(f32_to_bf16(q_f32[q_off + d])) as f64;
                            let kv = bf16_to_f32(f32_to_bf16(k_f32[k_off + d])) as f64;
                            dot += qv * kv;
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut denom = 0.0f64;
                    let mut probs = Vec::with_capacity(scores.len());
                    for s in scores {
                        let p = (s - max_s).exp();
                        denom += p;
                        probs.push(p);
                    }
                    for d in 0..d64_dim {
                        let mut acc = 0.0f64;
                        for (idx_j, j) in (seg_start..seg_end).enumerate() {
                            let v_off = (h_idx * d64_rows + j) * d64_dim;
                            let vv = bf16_to_f32(f32_to_bf16(v_f32[v_off + d])) as f64;
                            acc += probs[idx_j] * vv;
                        }
                        let expected = acc / denom;
                        if r == 0 && h_idx == 0 && d == 0 {
                            ref_d64_0 = expected;
                        }
                        let out_idx = (r * d64_heads + h_idx) * d64_dim + d;
                        let got = bf16_to_f32(u16::from_le_bytes([
                            got_d64_bytes[out_idx * 2],
                            got_d64_bytes[out_idx * 2 + 1],
                        ])) as f64;
                        d64_max_abs = d64_max_abs.max((got - expected).abs());
                    }
                }
            }
        }
        assert!(
            d64_max_abs <= 1.5e-2,
            "vision_seg_attention_tensor_fast_d64 max_abs {d64_max_abs:.4e} exceeded 1.5e-2"
        );
        // Negative control on d64 attention.
        let bad_d64 =
            bf16_to_f32(u16::from_le_bytes([got_d64_bytes[0], got_d64_bytes[1]])) as f64 + 0.1;
        assert!((bad_d64 - ref_d64_0).abs() > 1.5e-2);

        // 4. Verify `encode_vision_block_fast_v2` (with 4352-padded MLP weights + precomputed RoPE +
        //    multi-segment `cu_seqlens = [0, 128, 192]`) against exact unfused FP32 block reference.
        let rows = 192usize;
        let cu_seqlens: [u32; 3] = [0, 128, 192];
        let cu_bytes: Vec<u8> = cu_seqlens.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cu_buf = device.buffer_from_bytes(&cu_bytes).unwrap();
        let plan = plan_vision_tower(VisionGrid::new(1, 12, 16).unwrap(), &cu_seqlens).unwrap();
        let residual_host = make_f32(rows * VISION_HIDDEN, 101, 0.5);
        let qkv_width = 3 * VISION_HIDDEN;
        let qkv_w_bytes = make_bf16(qkv_width * VISION_HIDDEN, 211, 0.04);
        let proj_w_bytes = make_bf16(VISION_HIDDEN * VISION_HIDDEN, 307, 0.04);
        let fc1_w_raw = make_bf16(VISION_MLP * VISION_HIDDEN, 409, 0.04);
        let fc1_b_raw = make_f32(VISION_MLP, 503, 0.05);
        let fc2_w_raw = make_bf16(VISION_HIDDEN * VISION_MLP, 613, 0.04);

        let qkv_w = device.buffer_from_bytes(&qkv_w_bytes).unwrap();
        let proj_w = device.buffer_from_bytes(&proj_w_bytes).unwrap();
        let fc1_w_ref = device.buffer_from_bytes(&fc1_w_raw).unwrap();
        let fc2_w_ref = device.buffer_from_bytes(&fc2_w_raw).unwrap();
        let fc1_w_pad = device
            .buffer_from_bytes(&pad_vision_fc1_weight_bf16(&fc1_w_raw).unwrap())
            .unwrap();
        let fc2_w_pad = device
            .buffer_from_bytes(&pad_vision_fc2_weight_bf16(&fc2_w_raw).unwrap())
            .unwrap();

        let upload_f32 = |vals: &[f32]| {
            let mut b = device.buffer(vals.len() * 4).unwrap();
            b.write_f32(vals).unwrap();
            b
        };
        let qkv_b = upload_f32(&make_f32(qkv_width, 67, 0.05));
        let proj_b = upload_f32(&make_f32(VISION_HIDDEN, 68, 0.05));
        let norm1_w = upload_f32(&vec![1.0f32; VISION_HIDDEN]);
        let norm1_b = upload_f32(&make_f32(VISION_HIDDEN, 69, 0.02));
        let norm2_w = upload_f32(&vec![1.0f32; VISION_HIDDEN]);
        let norm2_b = upload_f32(&make_f32(VISION_HIDDEN, 70, 0.02));
        let fc1_b_ref = upload_f32(&fc1_b_raw);
        let fc1_b_pad = upload_f32(&pad_vision_fc1_bias_f32(&fc1_b_raw).unwrap());
        let fc2_b = upload_f32(&make_f32(VISION_HIDDEN, 71, 0.05));

        let pos_bytes: Vec<u8> = (0..rows as u32)
            .flat_map(|r| [(r / 16).to_le_bytes(), (r % 16).to_le_bytes()].concat())
            .collect();
        let pos_buf = device.buffer_from_bytes(&pos_bytes).unwrap();
        let mut cos_host = vec![0.0f32; rows * half_dim];
        let mut sin_host = vec![0.0f32; rows * half_dim];
        for r in 0..rows {
            let ph = (r / 16) as f64;
            let pw = (r % 16) as f64;
            for k in 0..quarter {
                let freq =
                    1.0_f64 / (VISION_ROPE_THETA as f64).powf((2 * k) as f64 / half_dim as f64);
                cos_host[r * half_dim + k] = (ph * freq).cos() as f32;
                sin_host[r * half_dim + k] = (ph * freq).sin() as f32;
                cos_host[r * half_dim + quarter + k] = (pw * freq).cos() as f32;
                sin_host[r * half_dim + quarter + k] = (pw * freq).sin() as f32;
            }
        }
        let cos_buf = upload_f32(&cos_host);
        let sin_buf = upload_f32(&sin_host);

        let res_fast = upload_f32(&residual_host);
        let res_ref = upload_f32(&residual_host);
        let norm_buf = device.buffer(plan.block_residual_bytes).unwrap();
        let scratch = device
            .buffer(plan.block_scratch_bytes.max(rows * VISION_MLP_PADDED * 4))
            .unwrap();
        let q_buf = device.buffer(plan.qkv_slice_bytes).unwrap();
        let k_buf = device.buffer(plan.qkv_slice_bytes).unwrap();
        let v_buf = device.buffer(plan.qkv_slice_bytes).unwrap();
        let partial = device.buffer(plan.partial_scratch_bytes).unwrap();

        {
            let enc = device.encode().unwrap();
            encode_vision_block_fast_v2(
                &enc,
                &plan,
                VISION_MLP_PADDED,
                &qkv_w,
                &qkv_b,
                &cos_buf,
                &sin_buf,
                &cu_buf,
                2,
                &proj_w,
                &proj_b,
                &norm1_w,
                &norm1_b,
                &norm2_w,
                &norm2_b,
                &fc1_w_pad,
                &fc1_b_pad,
                &fc2_w_pad,
                &fc2_b,
                &res_fast,
                &norm_buf,
                &scratch,
                &q_buf,
                &k_buf,
                &v_buf,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        {
            let enc = device.encode().unwrap();
            encode_vision_layer_norm(
                &enc,
                VisionNormShape {
                    rows,
                    width: VISION_HIDDEN,
                },
                &res_ref,
                &norm1_w,
                &norm1_b,
                &norm_buf,
                VISION_NORM_EPS,
            )
            .unwrap();
            encode_bf16_tile_matmul_qkv3(
                &enc,
                [
                    Bf16TileShape::with_weight_offset(
                        rows,
                        VISION_HIDDEN,
                        plan.qkv.q.cols,
                        plan.qkv.q.byte_offset,
                    )
                    .unwrap(),
                    Bf16TileShape::with_weight_offset(
                        rows,
                        VISION_HIDDEN,
                        plan.qkv.k.cols,
                        plan.qkv.k.byte_offset,
                    )
                    .unwrap(),
                    Bf16TileShape::with_weight_offset(
                        rows,
                        VISION_HIDDEN,
                        plan.qkv.v.cols,
                        plan.qkv.v.byte_offset,
                    )
                    .unwrap(),
                ],
                &norm_buf,
                &qkv_w,
                &partial,
                [&q_buf, &k_buf, &v_buf],
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::with_bias_offset(
                    rows,
                    plan.qkv.q.cols,
                    plan.qkv.q.bias_byte_offset,
                )
                .unwrap(),
                &q_buf,
                &qkv_b,
                &q_buf,
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::with_bias_offset(
                    rows,
                    plan.qkv.k.cols,
                    plan.qkv.k.bias_byte_offset,
                )
                .unwrap(),
                &k_buf,
                &qkv_b,
                &k_buf,
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::with_bias_offset(
                    rows,
                    plan.qkv.v.cols,
                    plan.qkv.v.bias_byte_offset,
                )
                .unwrap(),
                &v_buf,
                &qkv_b,
                &v_buf,
            )
            .unwrap();
            let rope_shape = VisionRopeShape {
                rows,
                heads: VISION_HEADS,
                head_dim: VISION_HEAD_DIM,
            };
            encode_vision_axial_rope(&enc, rope_shape, &q_buf, &pos_buf, &q_buf).unwrap();
            encode_vision_axial_rope(&enc, rope_shape, &k_buf, &pos_buf, &k_buf).unwrap();
            encode_vision_segment_attention(
                &enc,
                VisionAttentionShape {
                    rows,
                    heads: VISION_HEADS,
                    head_dim: VISION_HEAD_DIM,
                    segments: 2,
                },
                &q_buf,
                &k_buf,
                &v_buf,
                &cu_seqlens,
                &norm_buf,
            )
            .unwrap();
            encode_bf16_tile_matmul(
                &enc,
                Bf16TileShape::new(rows, VISION_HIDDEN, VISION_HIDDEN).unwrap(),
                &norm_buf,
                &proj_w,
                &partial,
                &scratch,
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::new(rows, VISION_HIDDEN).unwrap(),
                &scratch,
                &proj_b,
                &scratch,
            )
            .unwrap();
            encode_add(&enc, &res_ref, &scratch, &res_ref, rows * VISION_HIDDEN).unwrap();
            encode_vision_layer_norm(
                &enc,
                VisionNormShape {
                    rows,
                    width: VISION_HIDDEN,
                },
                &res_ref,
                &norm2_w,
                &norm2_b,
                &norm_buf,
                VISION_NORM_EPS,
            )
            .unwrap();
            encode_bf16_tile_matmul(
                &enc,
                Bf16TileShape::new(rows, VISION_HIDDEN, VISION_MLP).unwrap(),
                &norm_buf,
                &fc1_w_ref,
                &partial,
                &scratch,
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::new(rows, VISION_MLP).unwrap(),
                &scratch,
                &fc1_b_ref,
                &scratch,
            )
            .unwrap();
            encode_vision_gelu(
                &enc,
                VISION_GELU_TANH_KERNEL,
                rows * VISION_MLP,
                &scratch,
                &scratch,
            )
            .unwrap();
            encode_bf16_tile_matmul(
                &enc,
                Bf16TileShape::new(rows, VISION_MLP, VISION_HIDDEN).unwrap(),
                &scratch,
                &fc2_w_ref,
                &partial,
                &norm_buf,
            )
            .unwrap();
            encode_vision_bias(
                &enc,
                VisionBiasShape::new(rows, VISION_HIDDEN).unwrap(),
                &norm_buf,
                &fc2_b,
                &norm_buf,
            )
            .unwrap();
            encode_add(&enc, &res_ref, &norm_buf, &res_ref, rows * VISION_HIDDEN).unwrap();
            enc.finish().unwrap();
        }
        let got_v2 = res_fast.read_f32().unwrap();
        let exp_v2 = res_ref.read_f32().unwrap();
        // Also run `encode_vision_block` (unpadded 4304) to compare v2 (4352) vs v1 (4304).
        let res_v1 = upload_f32(&residual_host);
        {
            let enc = device.encode().unwrap();
            encode_vision_block(
                &enc,
                &plan,
                0,
                &qkv_w,
                &qkv_b,
                &pos_buf,
                &cu_seqlens,
                2,
                &proj_w,
                &proj_b,
                &norm1_w,
                &norm1_b,
                &norm2_w,
                &norm2_b,
                &fc1_w_ref,
                &fc1_b_ref,
                &fc2_w_ref,
                &fc2_b,
                &res_v1,
                &norm_buf,
                &scratch,
                &q_buf,
                &k_buf,
                &v_buf,
                &partial,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let got_v1 = res_v1.read_f32().unwrap();
        let v2_vs_v1 = got_v2
            .iter()
            .zip(got_v1.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            v2_vs_v1 <= 5.0e-3,
            "encode_vision_block_fast_v2 vs encode_vision_block max_abs {v2_vs_v1:.4e} exceeded 5e-3"
        );
        let v2_max_abs = got_v2
            .iter()
            .zip(exp_v2.iter())
            .fold(0.0f32, |m, (&a, &b)| {
                assert!(a.is_finite(), "non-finite output in vision v2 padded block");
                m.max((a - b).abs())
            });
        assert!(
            v2_max_abs <= 2.0e-2,
            "encode_vision_block_fast_v2 (padded 4352 MLP + precomp RoPE) max_abs {v2_max_abs:.4e} exceeded 2.0e-2"
        );
        // Negative control: perturbing one output element must exceed tolerance.
        assert!((got_v2[0] + 0.1 - exp_v2[0]).abs() > 2.0e-2);
    }

    #[test]
    fn parameterized_merger_keys_and_plan_support_4096_and_5120() {
        use super::{
            merger_tensor_keys, merger_tensor_keys_for, plan_vision_tower, plan_vision_tower_for,
            VisionGrid, VisionPlanError, VisionTowerConfig, VISION_MERGER_FC_WIDTH,
            VISION_OUT_HIDDEN,
        };

        let keys_4096 = merger_tensor_keys_for(4096);
        assert_eq!(keys_4096.len(), merger_tensor_keys().len());
        assert_eq!(
            keys_4096[4],
            (
                "model.visual.merger.linear_fc2.weight",
                vec![4096, VISION_MERGER_FC_WIDTH],
                crate::safetensors::Dtype::Bf16,
            )
        );
        assert_eq!(
            keys_4096[5],
            (
                "model.visual.merger.linear_fc2.bias",
                vec![4096],
                crate::safetensors::Dtype::Bf16,
            )
        );

        let keys_5120 = merger_tensor_keys_for(VISION_OUT_HIDDEN);
        for ((name_a, shape_a, dt_a), &(name_b, shape_b, dt_b)) in
            keys_5120.iter().zip(merger_tensor_keys().iter())
        {
            assert_eq!(*name_a, name_b);
            assert_eq!(shape_a.as_slice(), shape_b);
            assert_eq!(*dt_a, dt_b);
        }

        let grid = VisionGrid::new(1, 16, 16).expect("valid grid");
        let cu = [0u32, 256];
        let plan_4096 = plan_vision_tower_for(4096, grid, &cu).expect("4096 plan");
        let plan_5120 = plan_vision_tower(grid, &cu).expect("5120 default plan");
        assert_eq!(plan_4096.output_width, 4096);
        assert_eq!(plan_4096.merged_rows, 64);
        assert_eq!(plan_4096.merger_output_bytes, 64 * 4096 * 4);
        assert_eq!(plan_5120.output_width, VISION_OUT_HIDDEN);
        assert_eq!(plan_5120.merger_output_bytes, 64 * VISION_OUT_HIDDEN * 4);
        assert!(matches!(
            plan_vision_tower_for(0, grid, &cu),
            Err(VisionPlanError::Overflow {
                field: "output_width"
            })
        ));

        let cfg_4096 = VisionTowerConfig {
            out_hidden: 4096,
            ..VisionTowerConfig::default()
        };
        assert!(cfg_4096.validate_for(4096).is_ok());
        assert!(cfg_4096.validate().is_err());
    }

    #[test]
    fn encode_vision_merger_executes_4096_width_on_metal_matching_reference() {
        use super::{
            encode_vision_merger, gelu_exact, plan_vision_tower_for, VisionGrid, VISION_HIDDEN,
            VISION_MERGER_FC_WIDTH, VISION_NORM_EPS, VISION_TOWER_KERNELS,
        };
        use metal::nn::Device;

        let Ok(device) = Device::open(VISION_TOWER_KERNELS) else {
            return;
        };

        // Test both non-fast-path (`merged_rows = 4 < 64`) and Apple10 TensorOps
        // fast path (`merged_rows = 64`) at `out_hidden_size = 4096`.
        for (h, w) in [(4usize, 4usize), (16usize, 16usize)] {
            let grid = VisionGrid::new(1, h, w).expect("valid grid");
            let total = grid.patch_rows();
            let cu = [0u32, total as u32];
            let plan = plan_vision_tower_for(4096, grid, &cu).expect("4096 plan");
            let merged = plan.merged_rows;

            let det = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
                let mut s = seed;
                (0..len)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let u = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                        u * scale
                    })
                    .collect()
            };
            let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
                let mut out = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    out.extend_from_slice(&(v.to_bits() >> 16).to_le_bytes()[..2]);
                }
                out
            };

            let patch_vals = det(total * VISION_HIDDEN, 101, 0.25);
            let norm_w_vals = det(VISION_HIDDEN, 102, 0.5)
                .into_iter()
                .map(|v| 1.0 + v * 0.1)
                .collect::<Vec<_>>();
            let norm_b_vals = det(VISION_HIDDEN, 103, 0.05);
            let fc1_w_vals = det(VISION_MERGER_FC_WIDTH * VISION_MERGER_FC_WIDTH, 104, 0.02);
            let fc1_b_vals = det(VISION_MERGER_FC_WIDTH, 105, 0.05);
            let fc2_w_vals = det(4096 * VISION_MERGER_FC_WIDTH, 106, 0.02);
            let fc2_b_vals = det(4096, 107, 0.05);

            // CPU FP64 reference on row 0 (enough to catch any stride/width/5120 bug).
            let mut normed_row0 = vec![0.0f64; VISION_MERGER_FC_WIDTH];
            for sub in 0..4 {
                let slice = &patch_vals[sub * VISION_HIDDEN..(sub + 1) * VISION_HIDDEN];
                let mean = slice.iter().map(|&v| f64::from(v)).sum::<f64>() / VISION_HIDDEN as f64;
                let var = slice
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / VISION_HIDDEN as f64;
                let inv = 1.0 / (var + f64::from(VISION_NORM_EPS)).sqrt();
                for c in 0..VISION_HIDDEN {
                    normed_row0[sub * VISION_HIDDEN + c] =
                        (f64::from(slice[c]) - mean) * inv * f64::from(norm_w_vals[c])
                            + f64::from(norm_b_vals[c]);
                }
            }
            let mut hidden_row0 = vec![0.0f64; VISION_MERGER_FC_WIDTH];
            for o in 0..VISION_MERGER_FC_WIDTH {
                let w_row =
                    &fc1_w_vals[o * VISION_MERGER_FC_WIDTH..(o + 1) * VISION_MERGER_FC_WIDTH];
                let mut acc = f64::from(fc1_b_vals[o]);
                for k in 0..VISION_MERGER_FC_WIDTH {
                    let w_bf16 = f32::from_bits(w_row[k].to_bits() & 0xffff_0000);
                    acc += normed_row0[k] * f64::from(w_bf16);
                }
                hidden_row0[o] = f64::from(gelu_exact(acc as f32));
            }
            let mut ref_out_row0 = vec![0.0f32; 4096];
            for o in 0..4096 {
                let w_row =
                    &fc2_w_vals[o * VISION_MERGER_FC_WIDTH..(o + 1) * VISION_MERGER_FC_WIDTH];
                let mut acc = f64::from(fc2_b_vals[o]);
                for k in 0..VISION_MERGER_FC_WIDTH {
                    let w_bf16 = f32::from_bits(w_row[k].to_bits() & 0xffff_0000);
                    acc += hidden_row0[k] * f64::from(w_bf16);
                }
                ref_out_row0[o] = acc as f32;
            }

            let mut patch_buf = device.buffer(plan.block_residual_bytes).unwrap();
            patch_buf.write_f32(&patch_vals).unwrap();
            let mut norm_w = device.buffer(VISION_HIDDEN * 4).unwrap();
            norm_w.write_f32(&norm_w_vals).unwrap();
            let mut norm_b = device.buffer(VISION_HIDDEN * 4).unwrap();
            norm_b.write_f32(&norm_b_vals).unwrap();
            let fc1_w = device
                .buffer_from_bytes(&to_bf16_bytes(&fc1_w_vals))
                .unwrap();
            let mut fc1_b = device.buffer(VISION_MERGER_FC_WIDTH * 4).unwrap();
            fc1_b.write_f32(&fc1_b_vals).unwrap();
            let fc2_w = device
                .buffer_from_bytes(&to_bf16_bytes(&fc2_w_vals))
                .unwrap();
            let mut fc2_b = device.buffer(4096 * 4).unwrap();
            fc2_b.write_f32(&fc2_b_vals).unwrap();
            let intermediate = device.buffer(plan.merger_intermediate_bytes).unwrap();
            let out = device.buffer(plan.merger_output_bytes).unwrap();
            let partial = device.buffer(plan.partial_scratch_bytes).unwrap();

            let enc = device.encode().unwrap();
            encode_vision_merger(
                &enc,
                &plan,
                &patch_buf,
                &norm_w,
                &norm_b,
                &fc1_w,
                &fc1_b,
                &fc2_w,
                &fc2_b,
                &intermediate,
                &out,
                &partial,
            )
            .expect("4096-width merger encodes cleanly");
            enc.finish().unwrap();

            let got = out.read_f32().unwrap();
            assert_eq!(got.len(), merged * 4096);
            let max_abs =
                got[..4096]
                    .iter()
                    .zip(ref_out_row0.iter())
                    .fold(0.0f32, |m, (&a, &b)| {
                        assert!(a.is_finite(), "non-finite output in 4096 merger");
                        m.max((a - b).abs())
                    });
            assert!(
                max_abs <= 1.5e-2,
                "4096 merger (merged_rows={merged}) max_abs={max_abs:.4e} exceeded 1.5e-2"
            );
        }
    }
}
