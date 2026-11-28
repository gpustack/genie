//! Host dispatch wrappers for register-only Block-32 Walsh-Hadamard (FWHT32)
//! online incoherence transforms (`nn_fwht32.metal`).

use super::{
    check_skinny_f16_activation_buffers, check_w4a8_quant_buffers, q4_tensor_padded_rows,
    skinny_padded_rows, Buffer, Encoder, GpuError,
};

/// Block size of every Walsh-Hadamard transform in this module (matches one Apple SIMD group).
pub const FWHT32_BLOCK: usize = 32;

const FWHT32_TG_THREADS: usize = 128;
const FWHT32_SG_PER_TG: usize = 4;

pub const FWHT32_IN_F32_KERNEL: &str = "fwht32_in_f32";
pub const FWHT32_OUT_F32_KERNEL: &str = "fwht32_out_f32";
pub const FWHT32_OUT_ADD_F32_KERNEL: &str = "fwht32_out_add_f32";
pub const FWHT32_OUT_SPLIT_BA_F32_KERNEL: &str = "fwht32_out_split_ba_f32";
pub const FWHT32_IN_TO_F16_KERNEL: &str = "fwht32_in_to_f16";
pub const FWHT32_IN_TO_F16_ROWSUMS_KERNEL: &str = "fwht32_in_to_f16_rowsums";
pub const FWHT32_IN_TO_I8_G64_KERNEL: &str = "fwht32_in_to_i8_g64";
pub const FWHT32_SWIGLU_FWHT32_F32_KERNEL: &str = "fwht32_swiglu_fwht32_f32";
pub const FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL: &str = "fwht32_swiglu_fwht32_to_f16";
pub const FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL: &str = "fwht32_swiglu_fwht32_to_f16_rowsums";
pub const FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL: &str = "fwht32_bf16_swiglu_fwht32_to_i8_g64";
pub const MUL_SIGMOID_FWHT32_IN_TO_F16_ROWSUMS_KERNEL: &str =
    "mul_sigmoid_fwht32_in_to_f16_rowsums";
pub const MUL_SIGMOID_FWHT32_IN_TO_I8_G64_KERNEL: &str = "mul_sigmoid_fwht32_in_to_i8_g64";
pub const MUL_SIGMOID_FWHT32_IN_F32_KERNEL: &str = "mul_sigmoid_fwht32_in_f32";
pub const MUL_SIGMOID_FWHT32_IN_TO_F16_KERNEL: &str = "mul_sigmoid_fwht32_in_to_f16";
pub const GDN_NORM_GATE_FWHT32_IN_F32_KERNEL: &str = "gdn_norm_gate_fwht32_in_f32";
pub const GDN_NORM_GATE_FWHT32_IN_TO_F16_KERNEL: &str = "gdn_norm_gate_fwht32_in_to_f16";
pub const GDN_NORM_GATE_FWHT32_IN_TO_F16_ROWSUMS_KERNEL: &str =
    "gdn_norm_gate_fwht32_in_to_f16_rowsums";
pub const GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_KERNEL: &str = "gdn_norm_gate_fwht32_in_to_i8_g64";
pub const RMSNORM_FWHT32_IN_F32_KERNEL: &str = "rmsnorm_fwht32_in_f32";
pub const RMSNORM_FWHT32_IN_TO_F16_KERNEL: &str = "rmsnorm_fwht32_in_to_f16";
pub const RMSNORM_FWHT32_IN_TO_F16_ROWSUMS_KERNEL: &str = "rmsnorm_fwht32_in_to_f16_rowsums";
pub const RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL: &str = "rmsnorm_fwht32_in_to_i8_g64";
pub const FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_F32_KERNEL: &str =
    "fwht32_out_add_rmsnorm_fwht32_in_f32";
pub const FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_TO_F16_KERNEL: &str =
    "fwht32_out_add_rmsnorm_fwht32_in_to_f16";
pub const FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_TO_F16_ROWSUMS_KERNEL: &str =
    "fwht32_out_add_rmsnorm_fwht32_in_to_f16_rowsums";
pub const FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL: &str =
    "fwht32_out_add_rmsnorm_fwht32_in_to_i8_g64";
pub const FWHT32_OUT_SPLIT2_F32_KERNEL: &str = "fwht32_out_split2_f32";
pub const FWHT32_OUT_SPLIT3_F32_KERNEL: &str = "fwht32_out_split3_f32";
pub const FWHT32_OUT_QKV3_F32_KERNEL: &str = "fwht32_out_qkv3_f32";
pub const FWHT32_BF16_CONCAT_SWIGLU_FWHT32_TO_I8_G64_KERNEL: &str =
    "fwht32_bf16_concat_swiglu_fwht32_to_i8_g64";
pub const FWHT32_BF16_CONCAT_SWIGLU_FWHT32_TO_F16_KERNEL: &str =
    "fwht32_bf16_concat_swiglu_fwht32_to_f16";

/// Every MSL entry point compiled from `nn_fwht32.metal`.
pub const FWHT32_KERNELS: &[&str] = &[
    FWHT32_IN_F32_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    FWHT32_OUT_ADD_F32_KERNEL,
    FWHT32_OUT_SPLIT_BA_F32_KERNEL,
    FWHT32_IN_TO_F16_KERNEL,
    FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
    FWHT32_IN_TO_I8_G64_KERNEL,
    FWHT32_SWIGLU_FWHT32_F32_KERNEL,
    FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
    FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
    FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL,
    MUL_SIGMOID_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
    MUL_SIGMOID_FWHT32_IN_TO_I8_G64_KERNEL,
    MUL_SIGMOID_FWHT32_IN_F32_KERNEL,
    MUL_SIGMOID_FWHT32_IN_TO_F16_KERNEL,
    GDN_NORM_GATE_FWHT32_IN_F32_KERNEL,
    GDN_NORM_GATE_FWHT32_IN_TO_F16_KERNEL,
    GDN_NORM_GATE_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
    GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_KERNEL,
    RMSNORM_FWHT32_IN_F32_KERNEL,
    RMSNORM_FWHT32_IN_TO_F16_KERNEL,
    RMSNORM_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
    RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL,
    FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_F32_KERNEL,
    FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_TO_F16_KERNEL,
    FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
    FWHT32_OUT_ADD_RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL,
    FWHT32_OUT_SPLIT2_F32_KERNEL,
    FWHT32_OUT_SPLIT3_F32_KERNEL,
    FWHT32_OUT_QKV3_F32_KERNEL,
    FWHT32_BF16_CONCAT_SWIGLU_FWHT32_TO_I8_G64_KERNEL,
    FWHT32_BF16_CONCAT_SWIGLU_FWHT32_TO_F16_KERNEL,
];

fn check_fwht32_dims(kernel: &str, rows: usize, cols: usize) -> Result<(), GpuError> {
    if cols == 0 || !cols.is_multiple_of(FWHT32_BLOCK) {
        return Err(GpuError::Encode(format!(
            "{kernel}: cols ({cols}) must be a non-zero multiple of {FWHT32_BLOCK}"
        )));
    }
    if rows > u32::MAX as usize || cols > u32::MAX as usize {
        return Err(GpuError::Encode(format!(
            "{kernel}: shape ({rows}, {cols}) exceeds u32"
        )));
    }
    Ok(())
}

fn check_signs_buffer(
    kernel: &str,
    name: &str,
    signs: &Buffer,
    cols: usize,
) -> Result<(), GpuError> {
    let needed = (cols / FWHT32_BLOCK) * size_of::<u32>();
    if signs.len() < needed {
        return Err(GpuError::Encode(format!(
            "{kernel}: {name} buffer too small (len={}, needed={needed})",
            signs.len()
        )));
    }
    Ok(())
}

fn check_matrix_bytes(
    kernel: &str,
    name: &str,
    buf: &Buffer,
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> Result<(), GpuError> {
    let needed = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| GpuError::Encode(format!("{kernel}: {name} byte size overflow")))?;
    if buf.len() < needed {
        return Err(GpuError::Encode(format!(
            "{kernel}: {name} buffer too small (len={}, needed={needed})",
            buf.len()
        )));
    }
    Ok(())
}

/// Bit-pack `±1` signs into compact `u32` words (32 elements per word; bit `1` = `-1`, bit `0` = `+1`).
pub fn pack_fwht32_signs(signs: &[i32]) -> Result<Vec<u32>, GpuError> {
    if signs.is_empty() || !signs.len().is_multiple_of(FWHT32_BLOCK) {
        return Err(GpuError::Encode(format!(
            "fwht32 signs length ({}) must be a non-zero multiple of {FWHT32_BLOCK}",
            signs.len()
        )));
    }
    let mut words = Vec::with_capacity(signs.len() / FWHT32_BLOCK);
    for chunk in signs.as_chunks::<FWHT32_BLOCK>().0 {
        let mut word = 0u32;
        for (lane, &s) in chunk.iter().enumerate() {
            match s {
                1 => {}
                -1 => word |= 1u32 << lane,
                other => {
                    return Err(GpuError::Encode(format!(
                        "fwht32 sign must be +1 or -1, got {other}"
                    )));
                }
            }
        }
        words.push(word);
    }
    Ok(words)
}

/// Encode standalone input RHT: `out = H_32 * (input_signs ⊙ x)` (`f32 -> f32`).
/// Safe for both out-of-place and in-place (`x == out`).
pub fn encode_fwht32_in_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    signs: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    check_fwht32_dims(FWHT32_IN_F32_KERNEL, rows, cols)?;
    check_matrix_bytes(FWHT32_IN_F32_KERNEL, "x", x, rows, cols, size_of::<f32>())?;
    check_signs_buffer(FWHT32_IN_F32_KERNEL, "signs", signs, cols)?;
    check_matrix_bytes(
        FWHT32_IN_F32_KERNEL,
        "out",
        out,
        rows,
        cols,
        size_of::<f32>(),
    )?;

    encoder.bind(0, x);
    encoder.bind(1, signs);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [rows as u32, cols as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_IN_F32_KERNEL,
        (cols / FWHT32_BLOCK).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode standalone output RHT: `out = output_signs ⊙ (H_32 * x)` (`f32 -> f32`).
/// Safe for both out-of-place and in-place (`x == out`).
pub fn encode_fwht32_out_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    signs: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    check_fwht32_dims(FWHT32_OUT_F32_KERNEL, rows, cols)?;
    check_matrix_bytes(FWHT32_OUT_F32_KERNEL, "x", x, rows, cols, size_of::<f32>())?;
    check_signs_buffer(FWHT32_OUT_F32_KERNEL, "signs", signs, cols)?;
    check_matrix_bytes(
        FWHT32_OUT_F32_KERNEL,
        "out",
        out,
        rows,
        cols,
        size_of::<f32>(),
    )?;

    encoder.bind(0, x);
    encoder.bind(1, signs);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [rows as u32, cols as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_OUT_F32_KERNEL,
        (cols / FWHT32_BLOCK).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused output RHT + residual add: `residual += output_signs ⊙ (H_32 * projected)`.
pub fn encode_fwht32_out_add_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    projected: &Buffer,
    signs: &Buffer,
    residual: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    check_fwht32_dims(FWHT32_OUT_ADD_F32_KERNEL, rows, cols)?;
    check_matrix_bytes(
        FWHT32_OUT_ADD_F32_KERNEL,
        "projected",
        projected,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(FWHT32_OUT_ADD_F32_KERNEL, "signs", signs, cols)?;
    check_matrix_bytes(
        FWHT32_OUT_ADD_F32_KERNEL,
        "residual",
        residual,
        rows,
        cols,
        size_of::<f32>(),
    )?;

    encoder.bind(0, projected);
    encoder.bind(1, signs);
    encoder.bind(2, residual);
    encoder.set_u32x2(3, [rows as u32, cols as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_OUT_ADD_F32_KERNEL,
        (cols / FWHT32_BLOCK).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused DeltaNet `in_proj_ba` output RHT + split (`[rows, 2 * v_heads]` -> `gate_b`, `gate_a`).
pub fn encode_fwht32_out_split_ba_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    v_heads: usize,
    ba: &Buffer,
    signs: &Buffer,
    gate_b: &Buffer,
    gate_a: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let total_cols = v_heads
        .checked_mul(2)
        .ok_or_else(|| GpuError::Encode("fwht32_out_split_ba_f32 v_heads overflow".into()))?;
    check_fwht32_dims(FWHT32_OUT_SPLIT_BA_F32_KERNEL, rows, total_cols)?;
    check_matrix_bytes(
        FWHT32_OUT_SPLIT_BA_F32_KERNEL,
        "ba",
        ba,
        rows,
        total_cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(FWHT32_OUT_SPLIT_BA_F32_KERNEL, "signs", signs, total_cols)?;
    check_matrix_bytes(
        FWHT32_OUT_SPLIT_BA_F32_KERNEL,
        "gate_b",
        gate_b,
        rows,
        v_heads,
        size_of::<f32>(),
    )?;
    check_matrix_bytes(
        FWHT32_OUT_SPLIT_BA_F32_KERNEL,
        "gate_a",
        gate_a,
        rows,
        v_heads,
        size_of::<f32>(),
    )?;

    encoder.bind(0, ba);
    encoder.bind(1, signs);
    encoder.bind(2, gate_b);
    encoder.bind(3, gate_a);
    encoder.set_u32x2(4, [rows as u32, v_heads as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_OUT_SPLIT_BA_F32_KERNEL,
        (total_cols / FWHT32_BLOCK).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused input RHT -> zero-padded FP16 `[padded_rows, cols]` for TensorOps / wide HMMA.
pub fn encode_fwht32_in_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    x: &Buffer,
    signs: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let padded_rows = padded_rows.max(rows);
    check_fwht32_dims(FWHT32_IN_TO_F16_KERNEL, padded_rows, cols)?;
    check_matrix_bytes(
        FWHT32_IN_TO_F16_KERNEL,
        "x",
        x,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(FWHT32_IN_TO_F16_KERNEL, "signs", signs, cols)?;
    check_matrix_bytes(
        FWHT32_IN_TO_F16_KERNEL,
        "out_half",
        out_half,
        padded_rows,
        cols,
        size_of::<u16>(),
    )?;

    encoder.bind(0, x);
    encoder.bind(1, signs);
    encoder.bind(2, out_half);
    encoder.set_u32x3(3, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_IN_TO_F16_KERNEL,
        (cols / FWHT32_BLOCK).div_ceil(FWHT32_SG_PER_TG),
        padded_rows,
        FWHT32_TG_THREADS,
    )
}

/// Convenience wrapper padding `rows` with [`q4_tensor_padded_rows`] for Metal 4 TensorOps.
pub fn encode_fwht32_in_to_tensor_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    signs: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = q4_tensor_padded_rows(rows);
    encode_fwht32_in_to_f16(encoder, rows, cols, padded_rows, x, signs, out_half)
}

/// Encode fused input RHT -> padded FP16 + per-64-group FP32 `row_sums` for skinny QMM.
pub fn encode_fwht32_in_to_f16_rowsums(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    signs: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, cols, padded_rows, out_half, row_sums)?;
    check_matrix_bytes(
        FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
        "x",
        x,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(FWHT32_IN_TO_F16_ROWSUMS_KERNEL, "signs", signs, cols)?;

    encoder.bind(0, x);
    encoder.bind(1, signs);
    encoder.bind(2, out_half);
    encoder.bind(3, row_sums);
    encoder.set_u32x3(4, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
        (cols / 64).div_ceil(FWHT32_SG_PER_TG),
        padded_rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused input RHT -> pre-deinterleaved per-64-group INT8 `codes` + `scales` for W4A8.
pub fn encode_fwht32_in_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let storage_rows = check_w4a8_quant_buffers(
        FWHT32_IN_TO_I8_G64_KERNEL,
        rows,
        cols,
        size_of::<f32>(),
        &[(x, "x")],
        codes,
        scales,
    )?;
    check_signs_buffer(FWHT32_IN_TO_I8_G64_KERNEL, "signs", signs, cols)?;

    encoder.bind(0, x);
    encoder.bind(1, signs);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_IN_TO_I8_G64_KERNEL,
        (cols / 64).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused MLP bridge: `fwht32_in(SiLU(fwht32_out(gate)) * fwht32_out(up))` -> FP32.
#[allow(clippy::too_many_arguments)]
pub fn encode_fwht32_swiglu_fwht32_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate: &Buffer,
    up: &Buffer,
    gate_out_signs: &Buffer,
    up_out_signs: &Buffer,
    down_in_signs: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    check_fwht32_dims(FWHT32_SWIGLU_FWHT32_F32_KERNEL, rows, cols)?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_F32_KERNEL,
        "gate",
        gate,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_F32_KERNEL,
        "up",
        up,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_F32_KERNEL,
        "gate_out_signs",
        gate_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_F32_KERNEL,
        "up_out_signs",
        up_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_F32_KERNEL,
        "down_in_signs",
        down_in_signs,
        cols,
    )?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_F32_KERNEL,
        "out",
        out,
        rows,
        cols,
        size_of::<f32>(),
    )?;

    encoder.bind(0, gate);
    encoder.bind(1, up);
    encoder.bind(2, gate_out_signs);
    encoder.bind(3, up_out_signs);
    encoder.bind(4, down_in_signs);
    encoder.bind(5, out);
    encoder.set_u32x2(6, [rows as u32, cols as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_SWIGLU_FWHT32_F32_KERNEL,
        (cols / FWHT32_BLOCK).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused MLP bridge: `fwht32_in(SiLU(fwht32_out(gate)) * fwht32_out(up))` -> padded FP16.
#[allow(clippy::too_many_arguments)]
pub fn encode_fwht32_swiglu_fwht32_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    gate: &Buffer,
    up: &Buffer,
    gate_out_signs: &Buffer,
    up_out_signs: &Buffer,
    down_in_signs: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let padded_rows = padded_rows.max(rows);
    check_fwht32_dims(FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL, padded_rows, cols)?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
        "gate",
        gate,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
        "up",
        up,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
        "gate_out_signs",
        gate_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
        "up_out_signs",
        up_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
        "down_in_signs",
        down_in_signs,
        cols,
    )?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
        "out_half",
        out_half,
        padded_rows,
        cols,
        size_of::<u16>(),
    )?;

    encoder.bind(0, gate);
    encoder.bind(1, up);
    encoder.bind(2, gate_out_signs);
    encoder.bind(3, up_out_signs);
    encoder.bind(4, down_in_signs);
    encoder.bind(5, out_half);
    encoder.set_u32x3(6, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL,
        (cols / FWHT32_BLOCK).div_ceil(FWHT32_SG_PER_TG),
        padded_rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused MLP bridge -> padded FP16 + per-64-group FP32 `row_sums` for skinny QMM.
#[allow(clippy::too_many_arguments)]
pub fn encode_fwht32_swiglu_fwht32_to_f16_rowsums(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate: &Buffer,
    up: &Buffer,
    gate_out_signs: &Buffer,
    up_out_signs: &Buffer,
    down_in_signs: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, cols, padded_rows, out_half, row_sums)?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
        "gate",
        gate,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_matrix_bytes(
        FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
        "up",
        up,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
        "gate_out_signs",
        gate_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
        "up_out_signs",
        up_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
        "down_in_signs",
        down_in_signs,
        cols,
    )?;

    encoder.bind(0, gate);
    encoder.bind(1, up);
    encoder.bind(2, gate_out_signs);
    encoder.bind(3, up_out_signs);
    encoder.bind(4, down_in_signs);
    encoder.bind(5, out_half);
    encoder.bind(6, row_sums);
    encoder.set_u32x3(7, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
        (cols / 64).div_ceil(FWHT32_SG_PER_TG),
        padded_rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused MLP bridge (BF16 gate/up) -> W4A8 INT8 `codes` + `scales`.
#[allow(clippy::too_many_arguments)]
pub fn encode_fwht32_bf16_swiglu_fwht32_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_bf16: &Buffer,
    up_bf16: &Buffer,
    gate_out_signs: &Buffer,
    up_out_signs: &Buffer,
    down_in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let storage_rows = check_w4a8_quant_buffers(
        FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL,
        rows,
        cols,
        size_of::<u16>(),
        &[(gate_bf16, "gate_bf16"), (up_bf16, "up_bf16")],
        codes,
        scales,
    )?;
    check_signs_buffer(
        FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL,
        "gate_out_signs",
        gate_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL,
        "up_out_signs",
        up_out_signs,
        cols,
    )?;
    check_signs_buffer(
        FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL,
        "down_in_signs",
        down_in_signs,
        cols,
    )?;

    encoder.bind(0, gate_bf16);
    encoder.bind(1, up_bf16);
    encoder.bind(2, gate_out_signs);
    encoder.bind(3, up_out_signs);
    encoder.bind(4, down_in_signs);
    encoder.bind(5, codes);
    encoder.bind(6, scales);
    encoder.set_u32x3(7, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL,
        (cols / 64).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused `attn_out * sigmoid(output_gate)` + input RHT -> padded FP16 + `row_sums`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mul_sigmoid_fwht32_in_to_f16_rowsums(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    attn_out: &Buffer,
    output_gate: &Buffer,
    signs: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, cols, padded_rows, out_half, row_sums)?;
    check_matrix_bytes(
        MUL_SIGMOID_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
        "attn_out",
        attn_out,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_matrix_bytes(
        MUL_SIGMOID_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
        "output_gate",
        output_gate,
        rows,
        cols,
        size_of::<f32>(),
    )?;
    check_signs_buffer(
        MUL_SIGMOID_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
        "signs",
        signs,
        cols,
    )?;

    encoder.bind(0, attn_out);
    encoder.bind(1, output_gate);
    encoder.bind(2, signs);
    encoder.bind(3, out_half);
    encoder.bind(4, row_sums);
    encoder.set_u32x3(5, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
        (cols / 64).div_ceil(FWHT32_SG_PER_TG),
        padded_rows,
        FWHT32_TG_THREADS,
    )
}

/// Encode fused `attn_out * sigmoid(output_gate)` + input RHT -> W4A8 INT8 `codes` + `scales`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mul_sigmoid_fwht32_in_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    attn_out: &Buffer,
    output_gate: &Buffer,
    signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let storage_rows = check_w4a8_quant_buffers(
        MUL_SIGMOID_FWHT32_IN_TO_I8_G64_KERNEL,
        rows,
        cols,
        size_of::<f32>(),
        &[(attn_out, "attn_out"), (output_gate, "output_gate")],
        codes,
        scales,
    )?;
    check_signs_buffer(MUL_SIGMOID_FWHT32_IN_TO_I8_G64_KERNEL, "signs", signs, cols)?;

    encoder.bind(0, attn_out);
    encoder.bind(1, output_gate);
    encoder.bind(2, signs);
    encoder.bind(3, codes);
    encoder.bind(4, scales);
    encoder.set_u32x3(5, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_FWHT32_IN_TO_I8_G64_KERNEL,
        (cols / 64).div_ceil(FWHT32_SG_PER_TG),
        rows,
        FWHT32_TG_THREADS,
    )
}

#[cfg(all(test, feature = "device-tests"))]
mod device_tests {
    use super::*;
    use crate::nn::{w4a8_codes_bytes, w4a8_scales_bytes, w4a8_storage_rows, Device};

    fn cpu_fwht32(block: &mut [f32; 32]) {
        let mut h = 1usize;
        while h < 32 {
            for i in (0..32).step_by(h * 2) {
                for j in i..(i + h) {
                    let x = block[j];
                    let y = block[j + h];
                    block[j] = x + y;
                    block[j + h] = x - y;
                }
            }
            h *= 2;
        }
        let inv = (32.0f32).sqrt().recip();
        for v in block.iter_mut() {
            *v *= inv;
        }
    }

    #[test]
    fn fused_rmsnorm_fwht32_w4a8_and_split3_match_reference_for_unaligned_rows() {
        let Ok(device) = Device::open(FWHT32_KERNELS) else {
            return;
        };
        let rows = 37usize; // intentionally not a multiple of 16 (`storage_rows = 48`)
        let cols = 128usize;
        let storage_rows = w4a8_storage_rows(rows);
        assert_eq!(storage_rows, 48);

        let x_host: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i * 17 + 5) % 97) as f32 * 0.03 - 1.4)
            .collect();
        let w_host: Vec<f32> = (0..cols).map(|c| 0.75 + (c as f32) * 0.005).collect();
        let signs_words = [
            0xA5A5_5A5Au32,
            0x3C3C_C3C3u32,
            0xF00F_0FF0u32,
            0x1357_9BDFu32,
        ];
        let eps = 1e-6f32;

        let mut x_buf = device.buffer(rows * cols * 4).unwrap();
        let mut normed_ref = device.buffer(rows * cols * 4).unwrap();
        let mut w_buf = device.buffer(cols * 4).unwrap();
        let mut s_buf = device.buffer(signs_words.len() * 4).unwrap();
        x_buf.write_f32(&x_host).unwrap();
        w_buf.write_f32(&w_host).unwrap();
        s_buf.write_u32(&signs_words).unwrap();

        // CPU exact RMSNorm reference fed into `encode_fwht32_in_to_i8_g64`.
        let mut host_normed = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &x_host[r * cols..(r + 1) * cols];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
            let rrms = (ms + eps).sqrt().recip();
            for c in 0..cols {
                host_normed[r * cols + c] = row[c] * rrms * w_host[c];
            }
        }
        normed_ref.write_f32(&host_normed).unwrap();

        let ref_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
        let ref_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
        let got_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
        let got_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
        let dummy_f16 = device.buffer(64).unwrap();

        let enc = device.encode().unwrap();
        encode_fwht32_in_to_i8_g64(
            &enc,
            rows,
            cols,
            &normed_ref,
            &s_buf,
            &ref_codes,
            &ref_scales,
        )
        .unwrap();

        enc.bind(0, &x_buf);
        enc.bind(1, &w_buf);
        enc.bind(2, &s_buf);
        enc.bind(3, &got_codes);
        enc.bind(4, &got_scales);
        enc.bind(5, &dummy_f16);
        enc.set_u32x4(6, [rows as u32, cols as u32, storage_rows as u32, 0]);
        enc.set_f32(7, eps);
        enc.dispatch_threadgroups(RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL, rows, 1, 256)
            .unwrap();
        enc.finish().unwrap();

        let rc = ref_codes.read_bytes();
        let gc = got_codes.read_bytes();
        for (a, b) in rc.iter().zip(gc.iter()) {
            let diff = (*a as i8 as i32 - *b as i8 as i32).abs();
            assert!(
                diff <= 1,
                "INT8 code mismatch: {} vs {}",
                *a as i8,
                *b as i8
            );
        }
        let rs = ref_scales.read_f32().unwrap();
        let gs = got_scales.read_f32().unwrap();
        // Verify every active row across all groups at `storage_rows = 48` stride!
        for g in 0..(cols / 64) {
            for r in 0..rows {
                let idx = (g * storage_rows + r) * 2;
                assert!(
                    (rs[idx] - gs[idx]).abs() <= 1e-5 && (rs[idx + 1] - gs[idx + 1]).abs() <= 1e-4,
                    "scale/sum mismatch at g={g} r={r}: {:?} vs {:?}",
                    &rs[idx..idx + 2],
                    &gs[idx..idx + 2]
                );
            }
        }
        // Negative control: reading at wrong unpadded stride (`rows` instead of `storage_rows`)
        // must diverge on group 1!
        let wrong_idx = (rows) * 2;
        let right_idx = (storage_rows) * 2;
        assert!(
            (gs[wrong_idx] - rs[right_idx]).abs() > 1e-3,
            "negative control failed to detect wrong storage_rows stride"
        );

        // Also verify `fwht32_out_split3_f32` (`64 + 32 + 32 = 128`).
        let c0 = 64usize;
        let c1 = 32usize;
        let c2 = 32usize;
        let out0 = device.buffer(rows * c0 * 4).unwrap();
        let out1 = device.buffer(rows * c1 * 4).unwrap();
        let out2 = device.buffer(rows * c2 * 4).unwrap();
        let enc2 = device.encode().unwrap();
        enc2.bind(0, &x_buf);
        enc2.bind(1, &s_buf);
        enc2.bind(2, &out0);
        enc2.bind(3, &out1);
        enc2.bind(4, &out2);
        enc2.set_u32x4(5, [rows as u32, c0 as u32, c1 as u32, c2 as u32]);
        enc2.dispatch_threadgroups(FWHT32_OUT_SPLIT3_F32_KERNEL, 1, rows, 128)
            .unwrap();
        enc2.finish().unwrap();

        let g0 = out0.read_f32().unwrap();
        let g1 = out1.read_f32().unwrap();
        let g2 = out2.read_f32().unwrap();
        for r in 0..rows {
            let mut full = [0.0f32; 128];
            full.copy_from_slice(&x_host[r * cols..(r + 1) * cols]);
            for b in 0..4 {
                let mut blk = [0.0f32; 32];
                blk.copy_from_slice(&full[b * 32..(b + 1) * 32]);
                cpu_fwht32(&mut blk);
                for lane in 0..32 {
                    let sign = if ((signs_words[b] >> lane) & 1) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    full[b * 32 + lane] = blk[lane] * sign;
                }
            }
            for i in 0..c0 {
                assert!((g0[r * c0 + i] - full[i]).abs() <= 1e-5);
            }
            for i in 0..c1 {
                assert!((g1[r * c1 + i] - full[c0 + i]).abs() <= 1e-5);
            }
            for i in 0..c2 {
                assert!((g2[r * c2 + i] - full[c0 + c1 + i]).abs() <= 1e-5);
            }
        }
    }
}
