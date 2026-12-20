//! Host dispatch wrappers for model-agnostic weightless FP32 RMSNorm,
//! sandwich post-norm residual-add + fused next pre-norm, weightless per-head
//! Q/K RMSNorm + scalar scale + NeoX RoPE/NoPE (including paged `KvPagePool`
//! writes), and scaled logit softcapping (`nn_norm_qk.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{Buffer, Encoder, GpuError};
use crate::kv_pool::{KvFormat, KvPoolLayout};

// ---------------------------------------------------------------------------
// Kernel manifest
// ---------------------------------------------------------------------------

pub const NORM_QK_KERNEL_STEM: &str = "nn_norm_qk";
pub const RMSNORM_UNIT_F32_KERNEL: &str = "rmsnorm_unit_f32";
pub const RMSNORM_POST_ADD_F32_KERNEL: &str = "rmsnorm_post_add_f32";
pub const RMSNORM_POST_ADD_PRENORM_F32_KERNEL: &str = "rmsnorm_post_add_prenorm_f32";
pub const QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL: &str = "qk_rmsnorm_unit_scale_rope_f32";
pub const K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL: &str = "k_rmsnorm_unit_scale_rope_paged_f32";
pub const K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL: &str =
    "k_rmsnorm_unit_scale_rope_paged_bf16";
pub const K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL: &str = "k_rmsnorm_unit_scale_rope_paged_i8";
pub const LOGIT_SCALE_SOFTCAP_F32_KERNEL: &str = "logit_scale_softcap_f32";
pub const LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL: &str = "logit_scale_softcap_vec4_f32";

pub const NORM_QK_KERNELS: &[&str] = &[
    RMSNORM_UNIT_F32_KERNEL,
    RMSNORM_POST_ADD_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_F32_KERNEL,
    QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL,
    LOGIT_SCALE_SOFTCAP_F32_KERNEL,
    LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL,
];

/// Return all kernels required by the `nn_norm_qk` wrappers.
pub fn required_norm_qk_kernels() -> Vec<&'static str> {
    NORM_QK_KERNELS.to_vec()
}

// ---------------------------------------------------------------------------
// Flags & 1:1 #[repr(C)] constant-buffer structs
// ---------------------------------------------------------------------------

/// Round normalized (and scaled) Q/K elements to IEEE BF16 RNE before RoPE.
pub const QK_UNIT_NORM_FLAG_ROUND_BF16: u32 = 1 << 0;
/// Read per-token RoPE depths from `depths[t]` instead of contiguous `t`.
pub const QK_UNIT_NORM_FLAG_USE_DEPTHS: u32 = 1 << 1;

metal_params! {
    /// Mirrors `struct RmsNormUnitParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormUnitParams {
        pub width: u32,
        pub rows: u32,
        pub eps: f32,
        pub scale: f32,
    }
}
const _: () = assert!(size_of::<RmsNormUnitParams>() == 4 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct RmsNormPostAddParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormPostAddParams {
        pub width: u32,
        pub rows: u32,
        pub post_eps: f32,
        pub reserved: u32,
    }
}
const _: () = assert!(size_of::<RmsNormPostAddParams>() == 4 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct RmsNormPostAddPrenormParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormPostAddPrenormParams {
        pub width: u32,
        pub rows: u32,
        pub post_eps: f32,
        pub pre_eps: f32,
    }
}
const _: () = assert!(size_of::<RmsNormPostAddPrenormParams>() == 4 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct QkRmsNormUnitScaleRopeParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct QkRmsNormUnitScaleRopeParams {
        pub num_heads: u32,
        pub head_dim: u32,
        pub rotary_dim: u32,
        pub tokens: u32,
        pub row_stride: u32,
        pub pos_offset: u32,
        pub eps: f32,
        pub scale: f32,
        pub rope_theta: f32,
        pub flags: u32,
    }
}
const _: () = assert!(size_of::<QkRmsNormUnitScaleRopeParams>() == 10 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct PagedKRmsNormUnitScaleRopeParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    ///
    /// Targets Genie's slot-major `KvPagePool` layout (`slot_bytes`, `k_offset`,
    /// `k_scale_offset`, and per-`(in_page, kv_head)` FP32 INT8 scales).
    pub struct PagedKRmsNormUnitScaleRopeParams {
        pub slot_bytes: u64,
        pub k_offset: u32,
        pub k_scale_offset: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub rotary_dim: u32,
        pub tokens: u32,
        pub src_row_stride: u32,
        pub start_pos: u32,
        pub page_size: u32,
        pub eps: f32,
        pub scale: f32,
        pub rope_theta: f32,
        pub flags: u32,
        pub reserved: u32,
    }
}
const _: () = assert!(size_of::<PagedKRmsNormUnitScaleRopeParams>() == 16 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct LogitScaleSoftcapParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct LogitScaleSoftcapParams {
        pub count: u32,
        pub scale: f32,
        pub softcap: f32,
        pub reserved: u32,
    }
}
const _: () = assert!(size_of::<LogitScaleSoftcapParams>() == 4 * size_of::<u32>());

// ---------------------------------------------------------------------------
// Threadgroup sizing and validation helpers
// ---------------------------------------------------------------------------

fn norm_tg_threads(width: usize) -> usize {
    let vec_units = if width.is_multiple_of(4) {
        width / 4
    } else {
        width
    };
    let mut threads = 32usize;
    while threads < vec_units && threads < 1024 {
        threads *= 2;
    }
    threads.min(1024)
}

fn check_f32_len(buf: &Buffer, elems: usize, name: &str) -> Result<(), GpuError> {
    let need = elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode(format!("{name} byte size overflow")))?;
    if buf.len() < need {
        return Err(GpuError::Encode(format!(
            "{name} buffer too small ({} < {need} bytes)",
            buf.len()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Encoder wrappers
// ---------------------------------------------------------------------------

/// Dispatch weightless FP32 RMSNorm with scalar output multiplier `scale`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_unit_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    width: usize,
    rows: usize,
    eps: f32,
    scale: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if width == 0 {
        return Err(GpuError::Encode(
            "rmsnorm_unit_f32 requires width > 0".into(),
        ));
    }
    let elems = rows
        .checked_mul(width)
        .ok_or_else(|| GpuError::Encode("rmsnorm_unit_f32 element count overflow".into()))?;
    check_f32_len(src, elems, "src")?;
    check_f32_len(dst, elems, "dst")?;
    let params = RmsNormUnitParams {
        width: width as u32,
        rows: rows as u32,
        eps,
        scale,
    };
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(RMSNORM_UNIT_F32_KERNEL, rows, 1, norm_tg_threads(width))
}

/// Dispatch sandwich post-norm + FP32 in-place residual add:
/// `residual_x += rmsnorm(sub_out, post_eps) * post_weight`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_post_add_f32(
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    width: usize,
    rows: usize,
    post_eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if width == 0 {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_f32 requires width > 0".into(),
        ));
    }
    if residual_x.overlaps(sub_out) {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_f32 requires residual_x disjoint from sub_out".into(),
        ));
    }
    let elems = rows
        .checked_mul(width)
        .ok_or_else(|| GpuError::Encode("rmsnorm_post_add_f32 element count overflow".into()))?;
    check_f32_len(residual_x, elems, "residual_x")?;
    check_f32_len(sub_out, elems, "sub_out")?;
    check_f32_len(post_weight, width, "post_weight")?;
    let params = RmsNormPostAddParams {
        width: width as u32,
        rows: rows as u32,
        post_eps,
        reserved: 0,
    };
    encoder.bind(0, residual_x);
    encoder.bind(1, sub_out);
    encoder.bind(2, post_weight);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(RMSNORM_POST_ADD_F32_KERNEL, rows, 1, norm_tg_threads(width))
}

/// Dispatch fused sandwich post-norm + FP32 residual add + next pre-norm:
/// `residual_x += rmsnorm(sub_out, post_eps) * post_weight`,
/// `next_norm_out = rmsnorm(residual_x, pre_eps) * pre_weight`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_post_add_prenorm_f32(
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    pre_weight: &Buffer,
    next_norm_out: &Buffer,
    width: usize,
    rows: usize,
    post_eps: f32,
    pre_eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if width == 0 {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_prenorm_f32 requires width > 0".into(),
        ));
    }
    if residual_x.overlaps(sub_out) || residual_x.overlaps(next_norm_out) {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_prenorm_f32 requires residual_x disjoint from sub_out and next_norm_out"
                .into(),
        ));
    }
    let elems = rows.checked_mul(width).ok_or_else(|| {
        GpuError::Encode("rmsnorm_post_add_prenorm_f32 element count overflow".into())
    })?;
    check_f32_len(residual_x, elems, "residual_x")?;
    check_f32_len(sub_out, elems, "sub_out")?;
    check_f32_len(post_weight, width, "post_weight")?;
    check_f32_len(pre_weight, width, "pre_weight")?;
    check_f32_len(next_norm_out, elems, "next_norm_out")?;
    let params = RmsNormPostAddPrenormParams {
        width: width as u32,
        rows: rows as u32,
        post_eps,
        pre_eps,
    };
    encoder.bind(0, residual_x);
    encoder.bind(1, sub_out);
    encoder.bind(2, post_weight);
    encoder.bind(3, pre_weight);
    encoder.bind(4, next_norm_out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        RMSNORM_POST_ADD_PRENORM_F32_KERNEL,
        rows,
        1,
        norm_tg_threads(width),
    )
}

/// Dispatch in-place weightless per-head FP32 Q/K RMSNorm + scalar `scale` +
/// optional BF16 RNE rounding + NeoX RoPE (`rotary_dim > 0`) or NoPE (`rotary_dim == 0`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qk_rmsnorm_unit_scale_rope_f32(
    encoder: &Encoder<'_>,
    data: &Buffer,
    depths: Option<&Buffer>,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    tokens: usize,
    row_stride: usize,
    pos_offset: usize,
    eps: f32,
    scale: f32,
    rope_theta: f32,
    round_bf16: bool,
) -> Result<(), GpuError> {
    if tokens == 0 || num_heads == 0 {
        return Ok(());
    }
    if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(32) {
        return Err(GpuError::Encode(format!(
            "qk_rmsnorm_unit_scale_rope_f32 requires head_dim multiple of 32 in 32..=256 (got {head_dim})"
        )));
    }
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "qk_rmsnorm_unit_scale_rope_f32 requires even rotary_dim <= head_dim (got {rotary_dim}/{head_dim})"
        )));
    }
    let min_stride = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| GpuError::Encode("row_stride overflow".into()))?;
    if row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "row_stride {row_stride} < num_heads * head_dim ({min_stride})"
        )));
    }
    check_f32_len(data, tokens * row_stride, "data")?;
    let mut flags = 0u32;
    if round_bf16 {
        flags |= QK_UNIT_NORM_FLAG_ROUND_BF16;
    }
    if let Some(depth_buf) = depths {
        let need = tokens * size_of::<u32>();
        if depth_buf.len() < need {
            return Err(GpuError::Encode(format!(
                "depths buffer too small ({} < {need} bytes)",
                depth_buf.len()
            )));
        }
        flags |= QK_UNIT_NORM_FLAG_USE_DEPTHS;
    }
    let params = QkRmsNormUnitScaleRopeParams {
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        rotary_dim: rotary_dim as u32,
        tokens: tokens as u32,
        row_stride: row_stride as u32,
        pos_offset: pos_offset as u32,
        eps,
        scale,
        rope_theta,
        flags,
    };
    encoder.bind(0, data);
    // Bind `data` as placeholder when `depths` is absent so MTL_DEBUG_LAYER=1 sees a valid slot.
    encoder.bind(1, depths.unwrap_or(data));
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(
        QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL,
        num_heads,
        tokens,
        super::SIMDGROUP_WIDTH,
    )
}

/// Parameters for [`encode_k_rmsnorm_unit_scale_rope_paged`].
#[derive(Clone, Copy, Debug)]
pub struct PagedKUnitNormArgs {
    pub attn_layer: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub tokens: usize,
    pub src_row_stride: usize,
    pub start_pos: usize,
    pub eps: f32,
    pub scale: f32,
    pub rope_theta: f32,
    pub round_bf16: bool,
}

/// Dispatch weightless per-head FP32 K RMSNorm + scalar `scale` + optional BF16
/// RNE rounding + NeoX RoPE/NoPE, writing directly into Genie's slot-major `KvPagePool`.
pub fn encode_k_rmsnorm_unit_scale_rope_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    k_src: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    depths: Option<&Buffer>,
    args: PagedKUnitNormArgs,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_kv_heads == 0 {
        return Ok(());
    }
    if args.head_dim == 0 || args.head_dim > 256 || !args.head_dim.is_multiple_of(32) {
        return Err(GpuError::Encode(format!(
            "k_rmsnorm_unit_scale_rope_paged requires head_dim multiple of 32 in 32..=256 (got {})",
            args.head_dim
        )));
    }
    if args.rotary_dim > args.head_dim || !args.rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "k_rmsnorm_unit_scale_rope_paged requires even rotary_dim <= head_dim (got {}/{})",
            args.rotary_dim, args.head_dim
        )));
    }
    if layout.page_size == 0 {
        return Err(GpuError::Encode(
            "KvPoolLayout page_size must be > 0".into(),
        ));
    }
    let min_stride = args.num_kv_heads * args.head_dim;
    if args.src_row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "src_row_stride {} < num_kv_heads * head_dim ({min_stride})",
            args.src_row_stride
        )));
    }
    check_f32_len(k_src, args.tokens * args.src_row_stride, "k_src")?;
    let max_page = (args.start_pos + args.tokens - 1) / layout.page_size;
    let need_pages_bytes = (max_page + 1) * size_of::<u32>();
    if page_table.len() < need_pages_bytes {
        return Err(GpuError::Encode(format!(
            "page_table buffer too small ({} < {need_pages_bytes} bytes)",
            page_table.len()
        )));
    }
    let mut flags = 0u32;
    if args.round_bf16 {
        flags |= QK_UNIT_NORM_FLAG_ROUND_BF16;
    }
    if let Some(depth_buf) = depths {
        let need = args.tokens * size_of::<u32>();
        if depth_buf.len() < need {
            return Err(GpuError::Encode(format!(
                "depths buffer too small ({} < {need} bytes)",
                depth_buf.len()
            )));
        }
        flags |= QK_UNIT_NORM_FLAG_USE_DEPTHS;
    }
    let kernel = match layout.format {
        KvFormat::Fp32 => K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL,
        KvFormat::Bf16 => K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL,
        KvFormat::Int8 => K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL,
    };
    let params = PagedKRmsNormUnitScaleRopeParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(args.attn_layer),
        k_scale_offset: layout.k_scale_offset(args.attn_layer),
        num_kv_heads: args.num_kv_heads as u32,
        head_dim: args.head_dim as u32,
        rotary_dim: args.rotary_dim as u32,
        tokens: args.tokens as u32,
        src_row_stride: args.src_row_stride as u32,
        start_pos: args.start_pos as u32,
        page_size: layout.page_size as u32,
        eps: args.eps,
        scale: args.scale,
        rope_theta: args.rope_theta,
        flags,
        reserved: 0,
    };
    encoder.bind(0, k_src);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, depths.unwrap_or(page_table));
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        args.num_kv_heads,
        args.tokens,
        super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch output multiplier + final logit softcap:
/// `z = src[i] * scale; dst[i] = (softcap > 0) ? softcap * tanh(clamp(z / softcap, -15, 15)) : z`.
///
/// Selects `logit_scale_softcap_vec4_f32` when `count % 4 == 0` and buffers are 16-byte aligned.
pub fn encode_logit_scale_softcap_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
    scale: f32,
    softcap: f32,
) -> Result<(), GpuError> {
    if count == 0 {
        return Ok(());
    }
    check_f32_len(src, count, "src")?;
    check_f32_len(dst, count, "dst")?;
    let params = LogitScaleSoftcapParams {
        count: count as u32,
        scale,
        softcap,
        reserved: 0,
    };
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_bytes(2, params.as_bytes());
    let vec4_ok = count.is_multiple_of(4)
        && src.byte_offset().is_multiple_of(size_of::<[f32; 4]>())
        && dst.byte_offset().is_multiple_of(size_of::<[f32; 4]>());
    if vec4_ok {
        encoder.dispatch(LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL, count / 4, 1, 1)
    } else {
        encoder.dispatch(LOGIT_SCALE_SOFTCAP_F32_KERNEL, count, 1, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};
    use crate::nn::Device;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Smoke-test every `nn_norm_qk` encoder wrapper under `MTL_DEBUG_LAYER=1`
    /// so Metal API validation verifies every `#[repr(C)]` constant-buffer byte length.
    #[test]
    fn norm_qk_wrappers_validate_constant_buffers_on_device() {
        let Ok(device) = Device::open(NORM_QK_KERNELS) else {
            return;
        };
        let rows = 4usize;
        let width = 128usize;
        let src = device
            .buffer_from_bytes(&f32_bytes(&vec![0.5f32; rows * width]))
            .expect("src");
        let dst = device.buffer(rows * width * size_of::<f32>()).expect("dst");
        let res = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; rows * width]))
            .expect("res");
        let w = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; width]))
            .expect("w");
        let next = device
            .buffer(rows * width * size_of::<f32>())
            .expect("next");
        let qk = device
            .buffer_from_bytes(&f32_bytes(&vec![0.25f32; rows * 4 * 128]))
            .expect("qk");
        let depths = device
            .buffer_from_bytes(
                &[0u32, 1, 2, 3]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("depths");
        let page_table = device
            .buffer_from_bytes(
                &[0u32]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("page_table");
        let logits_in = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; 1027]))
            .expect("logits_in");
        let logits_out = device.buffer(1027 * size_of::<f32>()).expect("logits_out");

        let enc = device.encode().expect("encode");
        encode_rmsnorm_unit_f32(&enc, &src, &dst, width, rows, 1e-5, 1.0).expect("unit");
        encode_rmsnorm_post_add_f32(&enc, &res, &src, &w, width, rows, 1e-8).expect("post_add");
        encode_rmsnorm_post_add_prenorm_f32(
            &enc, &res, &src, &w, &w, &next, width, rows, 1e-8, 1e-5,
        )
        .expect("post_add_prenorm");
        encode_qk_rmsnorm_unit_scale_rope_f32(
            &enc,
            &qk,
            Some(&depths),
            4,
            128,
            128,
            rows,
            4 * 128,
            0,
            1e-5,
            3.87,
            500_000.0,
            true,
        )
        .expect("qk_norm");
        for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
            let layout = KvPoolLayout::new(fmt, 1, 32, 2, 128).expect("layout");
            let pool = KvPagePool::new(&device, layout, 1).expect("pool");
            encode_k_rmsnorm_unit_scale_rope_paged(
                &enc,
                layout,
                &qk,
                pool.buffer(),
                &page_table,
                None,
                PagedKUnitNormArgs {
                    attn_layer: 0,
                    num_kv_heads: 2,
                    head_dim: 128,
                    rotary_dim: 0,
                    tokens: rows,
                    src_row_stride: 4 * 128,
                    start_pos: 0,
                    eps: 1e-5,
                    scale: 1.0,
                    rope_theta: 0.0,
                    round_bf16: false,
                },
            )
            .expect("paged_k");
        }
        encode_logit_scale_softcap_f32(&enc, &logits_in, &logits_out, 1024, 0.2, 20.0)
            .expect("softcap_vec4");
        encode_logit_scale_softcap_f32(&enc, &logits_in, &logits_out, 1027, 0.2, 20.0)
            .expect("softcap_scalar");
        enc.finish().expect("finish");
    }
}
