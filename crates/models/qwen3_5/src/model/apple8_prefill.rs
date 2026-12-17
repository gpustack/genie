//! Apple8 (`simdgroup_matrix`) prefill wide-GEMM scheduling helpers.
//!
//! Routes wide `Q4G64` prefill projections on non-TensorOps devices (`apple8`)
//! between:
//! - two-pass pre-tiled FP16 dequantization (`q4_dequant_f16_tiled` +
//!   `f16_matmul_mma_tiled[_bf16]`) at `rows >= Q4_TILED_WIDE_MIN_ROWS` (`320`),
//!   eliminating redundant per-M-tile Q4 nibble unpacking while preserving
//!   bitwise parity with `q4_matmul_mma_half`;
//! - fused `q4_matmul_mma_half_wide[_bf16]` for `64 <= rows < 320` or when
//!   the reusable tiled weight workspace is unavailable.

use crate::config::TextConfig;
use metal::nn::{
    self,
    cpu_coprefill::{CpuFfnBlock, CpuFfnCoordinator},
    Buffer, Encoder, GpuError, HalfMmaMatmulShape,
};

/// Maximum transient byte size needed for one pre-tiled FP16 weight matrix
/// across all wide Q4 projections in a Qwen3.5/3.8 text model.
pub(super) fn tiled_weight_scratch_bytes(config: &TextConfig) -> usize {
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let query_gate = config.query_dim() * 2;
    let kv = config.num_key_value_heads * config.head_dim;
    let conv = config.conv_dim();
    let value = config.value_dim();
    let max_elements = [
        hidden.saturating_mul(intermediate),
        intermediate.saturating_mul(hidden),
        query_gate.saturating_mul(hidden),
        kv.saturating_mul(hidden),
        hidden.saturating_mul(config.query_dim()),
        conv.saturating_mul(hidden),
        value.saturating_mul(hidden),
        hidden.saturating_mul(value),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    max_elements.saturating_mul(std::mem::size_of::<u16>())
}

/// Whether `shape` should take the two-pass pre-tiled FP16 weight schedule.
pub(super) fn uses_tiled_wide_gemm(
    rows: usize,
    out_features: usize,
    in_features: usize,
    tiled_weight_bytes: usize,
    offers_tiled: bool,
) -> bool {
    if !offers_tiled
        || rows < nn::Q4_TILED_WIDE_MIN_ROWS
        || !out_features.is_multiple_of(nn::Q4_HALF_MMA_OUT_PER_GROUP)
        || !in_features.is_multiple_of(nn::Q4_GROUP)
    {
        return false;
    }
    out_features
        .checked_mul(in_features)
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<u16>()))
        .is_some_and(|needed| tiled_weight_bytes >= needed)
}

/// Dispatch one Apple8 wide-M `Q4G64` projection from pre-converted FP16
/// activations into FP32 output, choosing pre-tiled dense FP16 GEMM at
/// `rows >= Q4_TILED_WIDE_MIN_ROWS` and fused `wide_gemm` below the crossover.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_wide_f16(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    tiled_weight_f16: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if uses_tiled_wide_gemm(
        shape.rows,
        shape.out_features,
        shape.in_features,
        tiled_weight_f16.len(),
        encoder.device().supports_tiled_wide_gemm(),
    ) {
        return nn::encode_q4_matmul_mma_half_wide_tiled_f16(
            encoder,
            shape,
            x_half,
            tiled_weight_f16,
            packed,
            scales,
            biases,
            out,
        );
    }
    nn::encode_q4_matmul_mma_half_wide_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dispatch one Apple8 wide-M `Q4G64` projection from pre-converted FP16
/// activations into BF16 output (`gate_proj` / `up_proj`).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_wide_f16_bf16_out(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    tiled_weight_f16: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    if uses_tiled_wide_gemm(
        shape.rows,
        shape.out_features,
        shape.in_features,
        tiled_weight_f16.len(),
        encoder.device().supports_tiled_wide_gemm(),
    ) {
        return nn::encode_q4_matmul_mma_half_wide_tiled_f16_bf16_out(
            encoder,
            shape,
            x_half,
            tiled_weight_f16,
            packed,
            scales,
            biases,
            out_bf16,
        );
    }
    nn::encode_q4_matmul_mma_half_wide_f16_bf16_out(
        encoder, shape, x_half, packed, scales, biases, out_bf16,
    )
}

/// Pre-convert `[rows, in_features]` FP32 activations into `x_half` and run
/// [`encode_wide_f16`].
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_wide(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x: &Buffer,
    x_half: &Buffer,
    tiled_weight_f16: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if shape
        .out_features
        .is_multiple_of(nn::Q4_HALF_MMA_OUT_PER_GROUP)
    {
        nn::encode_mma_f32_to_f16(encoder, shape.rows, shape.in_features, x, x_half)?;
        return encode_wide_f16(
            encoder,
            shape,
            x_half,
            tiled_weight_f16,
            packed,
            scales,
            biases,
            out,
        );
    }
    nn::encode_q4_matmul_mma_half_wide(encoder, shape, x, x_half, packed, scales, biases, out)
}

/// Dispatch one Apple8 wide-M `Q8G64` projection from pre-converted FP16
/// activations into FP32 output, choosing pre-tiled dense FP16 GEMM at
/// `rows >= APPLE8_TILED_DEQUANT_MIN_ROWS` (`320`) and fused
/// `q8_matmul_mma_half_wide` below the crossover.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_q8_wide_f16(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    tiled_weight_f16: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if uses_tiled_wide_gemm(
        shape.rows,
        shape.out_features,
        shape.in_features,
        tiled_weight_f16.len(),
        encoder.device().supports_q8_tiled_wide_gemm(),
    ) {
        return nn::encode_q8_matmul_mma_half_wide_tiled_f16(
            encoder,
            shape,
            x_half,
            tiled_weight_f16,
            packed,
            scales,
            biases,
            out,
        );
    }
    nn::encode_q8_matmul_mma_half_wide_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dispatch one Apple8 wide-M `Q8G64` projection from pre-converted FP16
/// activations into BF16 output (`gate_proj` / `up_proj`).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_q8_wide_f16_bf16_out(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    tiled_weight_f16: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    if uses_tiled_wide_gemm(
        shape.rows,
        shape.out_features,
        shape.in_features,
        tiled_weight_f16.len(),
        encoder.device().supports_q8_tiled_wide_gemm(),
    ) {
        return nn::encode_q8_matmul_mma_half_wide_tiled_f16_bf16_out(
            encoder,
            shape,
            x_half,
            tiled_weight_f16,
            packed,
            scales,
            biases,
            out_bf16,
        );
    }
    nn::encode_q8_matmul_mma_half_wide_f16_bf16_out(
        encoder, shape, x_half, packed, scales, biases, out_bf16,
    )
}

/// Pre-convert `[rows, in_features]` FP32 activations into `x_half` and run
/// [`encode_q8_wide_f16`].
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_q8_wide(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x: &Buffer,
    x_half: &Buffer,
    tiled_weight_f16: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    nn::encode_mma_f32_to_f16(encoder, shape.rows, shape.in_features, x, x_half)?;
    encode_q8_wide_f16(
        encoder,
        shape,
        x_half,
        tiled_weight_f16,
        packed,
        scales,
        biases,
        out,
    )
}

/// Resolve how many head rows of a wide prefill block should execute on CPU AMX
/// concurrently with the GPU MLP slice (`0` = pure GPU).
pub(super) fn resolve_cpu_coprefill_rows(
    coordinator: Option<&CpuFfnCoordinator>,
    device: &nn::Device,
    rows: usize,
    hidden: usize,
    intermediate: usize,
    ane_active: bool,
    exact_block: bool,
) -> usize {
    if ane_active || exact_block {
        return 0;
    }
    let Some(coordinator) = coordinator else {
        return 0;
    };
    coordinator.split_rows(device, rows, hidden, intermediate)
}

/// Encode one wide `Q4G64` MLP layer split across CPU AMX (`[0..rows_cpu]`) and
/// GPU (`[rows_cpu..rows]`), synchronized with a single `MTLSharedEvent` signal
/// before GPU FFN and a single inline wait before the FP32 residual `add`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_mlp_cpu_gpu_split(
    encoder: &Encoder<'_>,
    block: &CpuFfnBlock,
    rows: usize,
    rows_cpu: usize,
    hidden: usize,
    intermediate: usize,
    normed: &Buffer,
    half_activation: &Buffer,
    tiled_weight_f16: &Buffer,
    gate_buf: &Buffer,
    up_buf: &Buffer,
    projected: &Buffer,
    residual: &Buffer,
    gate_w: [&Buffer; 3],
    up_w: [&Buffer; 3],
    down_w: [&Buffer; 3],
) -> Result<(), GpuError> {
    let rows_gpu = rows.saturating_sub(rows_cpu);
    if rows_cpu == 0 || rows_gpu == 0 {
        return Err(GpuError::Encode(format!(
            "invalid CPU/GPU MLP split ({rows_cpu} / {rows_gpu}) for {rows} rows"
        )));
    }
    // 1. Signal CPU AMX worker as soon as `normed` is written by `rmsnorm`.
    block.record_and_signal(
        encoder,
        normed,
        projected,
        gate_w,
        up_w,
        down_w,
        rows_cpu,
        hidden,
        intermediate,
    )?;

    // 2. Encode GPU FFN on the disjoint tail slice `[rows_cpu..rows]`.
    let normed_gpu = normed.f32_rows(rows_cpu, rows_gpu, hidden)?;
    let projected_gpu = projected.f32_rows(rows_cpu, rows_gpu, hidden)?;
    let gate_shape = HalfMmaMatmulShape::new(rows_gpu, intermediate, hidden)?;
    let up_shape = HalfMmaMatmulShape::new(rows_gpu, intermediate, hidden)?;
    let down_shape = HalfMmaMatmulShape::new(rows_gpu, hidden, intermediate)?;

    nn::encode_mma_f32_to_f16(encoder, rows_gpu, hidden, &normed_gpu, half_activation)?;
    encode_wide_f16_bf16_out(
        encoder,
        gate_shape,
        half_activation,
        tiled_weight_f16,
        gate_w[0],
        gate_w[1],
        gate_w[2],
        gate_buf,
    )?;
    encode_wide_f16_bf16_out(
        encoder,
        up_shape,
        half_activation,
        tiled_weight_f16,
        up_w[0],
        up_w[1],
        up_w[2],
        up_buf,
    )?;
    nn::encode_swiglu_bf16_to_f16(
        encoder,
        rows_gpu,
        intermediate,
        rows_gpu,
        gate_buf,
        up_buf,
        half_activation,
    )?;
    encode_wide_f16(
        encoder,
        down_shape,
        half_activation,
        tiled_weight_f16,
        down_w[0],
        down_w[1],
        down_w[2],
        &projected_gpu,
    )?;

    // 3. Hardware-wait for CPU AMX to finish `projected[0..rows_cpu]`, then
    //    apply the full-block FP32 residual addition.
    block.encode_wait(encoder)?;
    nn::encode_add(encoder, residual, projected, residual, rows * hidden)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_wide_gemm_crossover_and_alignment_gates() {
        let scratch = 17408 * 5120 * 2;
        assert!(uses_tiled_wide_gemm(512, 17408, 5120, scratch, true));
        assert!(uses_tiled_wide_gemm(1024, 5120, 17408, scratch, true));
        assert!(uses_tiled_wide_gemm(320, 10240, 5120, scratch, true));
        // Below measured crossover stays on fused wide_gemm.
        assert!(!uses_tiled_wide_gemm(256, 17408, 5120, scratch, true));
        assert!(!uses_tiled_wide_gemm(64, 17408, 5120, scratch, true));
        // Narrow GDN gates (`out = 48`) are rejected.
        assert!(!uses_tiled_wide_gemm(1024, 48, 5120, scratch, true));
        // Insufficient scratch or non-Apple8 device falls back cleanly.
        assert!(!uses_tiled_wide_gemm(1024, 17408, 5120, scratch - 2, true));
        assert!(!uses_tiled_wide_gemm(1024, 17408, 5120, scratch, false));
    }

    #[test]
    fn tiled_wide_gemm_matches_half_mma_bit_for_bit_across_aligned_and_tail_rows() {
        let kernels = &[
            nn::MMA_F32_TO_F16_KERNEL,
            nn::Q4_HALF_MMA_KERNEL,
            nn::Q4_HALF_MMA_WIDE_KERNEL,
            nn::Q4_HALF_MMA_WIDE_BF16_KERNEL,
            nn::Q4_DEQUANT_F16_TILED_KERNEL,
            nn::F16_MATMUL_MMA_TILED_KERNEL,
            nn::F16_MATMUL_MMA_TILED_BF16_KERNEL,
        ];
        let Ok(device) = nn::Device::open(kernels) else {
            return;
        };
        let out_features = 192usize;
        let in_features = 256usize;
        let mut state = 0x51a7_9b3du64;
        let mut next_u32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as u32
        };
        let packed: Vec<u32> = (0..out_features * (in_features / 8))
            .map(|_| next_u32())
            .collect();
        let scales: Vec<u16> = (0..out_features * (in_features / 64))
            .map(|i| {
                let v = 0.05f32 + ((i % 13) as f32) * 0.015;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let biases: Vec<u16> = (0..out_features * (in_features / 64))
            .map(|i| {
                let v = -0.25f32 + ((i % 11) as f32) * 0.04;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let u32_bytes = |s: &[u32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let u16_bytes = |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let f32_bytes = |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let packed_buf = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
        let scales_buf = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
        let biases_buf = device.buffer_from_bytes(&u16_bytes(&biases)).unwrap();
        let tiled_buf = device.buffer(out_features * in_features * 2).unwrap();
        let guard_val = f32::from_bits(0x4cf1_2345);

        for rows in [1usize, 63, 64, 65, 320, 516] {
            let x: Vec<f32> = (0..rows * in_features)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.07)
                .collect();
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let x_half = device.buffer(rows * in_features * 2).unwrap();
            let ref_f32 = device.buffer(rows * out_features * 4).unwrap();
            let ref_bf16 = device.buffer(rows * out_features * 2).unwrap();
            let guarded = vec![guard_val; (rows + 2) * out_features];
            let tiled_f32_full = device.buffer_from_bytes(&f32_bytes(&guarded)).unwrap();
            let tiled_f32 = tiled_f32_full.f32_rows(1, rows, out_features).unwrap();
            let tiled_bf16 = device.buffer(rows * out_features * 2).unwrap();
            let shape = HalfMmaMatmulShape::new(rows, out_features, in_features).unwrap();

            let enc = device.encode().unwrap();
            nn::encode_mma_f32_to_f16(&enc, rows, in_features, &x_buf, &x_half).unwrap();
            nn::encode_q4_matmul_mma_half(
                &enc,
                shape,
                &x_buf,
                &packed_buf,
                &scales_buf,
                &biases_buf,
                &ref_f32,
            )
            .unwrap();
            nn::encode_q4_matmul_mma_half_wide_f16_bf16_out(
                &enc,
                shape,
                &x_half,
                &packed_buf,
                &scales_buf,
                &biases_buf,
                &ref_bf16,
            )
            .unwrap();
            nn::encode_q4_matmul_mma_half_wide_tiled_f16(
                &enc,
                shape,
                &x_half,
                &tiled_buf,
                &packed_buf,
                &scales_buf,
                &biases_buf,
                &tiled_f32,
            )
            .unwrap();
            nn::encode_q4_matmul_mma_half_wide_tiled_f16_bf16_out(
                &enc,
                shape,
                &x_half,
                &tiled_buf,
                &packed_buf,
                &scales_buf,
                &biases_buf,
                &tiled_bf16,
            )
            .unwrap();
            enc.finish().unwrap();

            assert_eq!(
                ref_f32.read_bytes(),
                tiled_f32.read_bytes(),
                "tiled FP32 output mismatch at rows={rows}"
            );
            assert_eq!(
                ref_bf16.read_bytes(),
                tiled_bf16.read_bytes(),
                "tiled BF16 output mismatch at rows={rows}"
            );
            let full = tiled_f32_full.read_f32().unwrap();
            assert!(
                full[..out_features]
                    .iter()
                    .chain(full[(rows + 1) * out_features..].iter())
                    .all(|v| v.to_bits() == guard_val.to_bits()),
                "tiled FP32 overwrote guard rows at rows={rows}"
            );
        }

        // Negative validation gates: reject undersized tiled workspace or unaligned out_features.
        let enc = device.encode().unwrap();
        let tiny = device.buffer(64).unwrap();
        let xh = device.buffer(64 * in_features * 2).unwrap();
        let out = device.buffer(64 * out_features * 4).unwrap();
        let ok_shape = HalfMmaMatmulShape::new(64, out_features, in_features).unwrap();
        assert!(nn::encode_q4_matmul_mma_half_wide_tiled_f16(
            &enc,
            ok_shape,
            &xh,
            &tiny,
            &packed_buf,
            &scales_buf,
            &biases_buf,
            &out,
        )
        .is_err());
        let narrow = HalfMmaMatmulShape::new(64, 48, in_features).unwrap();
        assert!(nn::encode_q4_matmul_mma_half_wide_tiled_f16(
            &enc,
            narrow,
            &xh,
            &tiled_buf,
            &packed_buf,
            &scales_buf,
            &biases_buf,
            &out,
        )
        .is_err());
        let _ = enc.finish();
    }
}
