//! Hardware-sensed cold-DRAM Roofline verification gate (`genie-verify roofline`).
//!
//! Measures live Read-Only `uint4` streaming UMA bandwidth (`B_meas`) and matrix
//! compute throughput (`T_meas`) on the active Metal GPU using
//! [`Device::encode_plain`] + [`Encoder::finish_timed`] over a `>= 256 MiB`
//! cold-DRAM buffer ring (capped at `device.recommended_max_working_set_bytes() / 4`),
//! then gates `Q4G64`, `Q5G64`, `Q6G64`, and `Q8G64` across `M ∈ {1, 8, 16, 512}`
//! plus narrow Split-K `m16_sk8_part` (`M = 14, N = 132, K = 8192`) via its
//! fused Hyper-Connection consumer.

use std::cmp::Ordering;
use std::fmt;
use std::mem::size_of;

use metal::bench::probe::{
    encode_stream_ro_uint4, FILL_KERNEL, STREAM_RO_UINT4_KERNEL, STREAM_RO_UINT4_TILE_BYTES,
};
use metal::identity::sha256_hex;
use metal::metallib::{KERNEL_METALLIB, TENSOR_METALLIB};
use metal::nn::moe::encode_q8_matmul_sg_tensor_m16_sk8_part_typed;
use metal::nn::quant_tensor::{
    encode_q6_repack_planar_g64, encode_q8_repack_planar_g64, planar_q6_layout, planar_q8_layout,
    PlanarQ6Weight, PlanarQ8Weight,
};
use metal::nn::{
    encode_hc_split_silu_inject_to_f16_splitk_into, encode_linear_typed, encode_q4_matmul_row,
    encode_q4_matmul_scalar, encode_q5_matmul_row, encode_q6_matmul_row, encode_q8_matmul_row,
    q4_decode_pair_kernel, q4_tensor_padded_rows, required_linear_kernels, skinny_row_sums_bytes,
    w4a8_codes_bytes, w4a8_scales_bytes, Buffer, Device, Encoder, F32Act, GpuError, HardwareTier,
    LinearInput, LinearParams, LinearScratch, LinearWeight, OutputFormat, RawBf16Act, RawF16Act,
    WeightFormat, HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
};
use serde::{Deserialize, Serialize};

/// Minimum cold-DRAM ring footprint (`256 MiB`) exceeding Apple Silicon SLC (`48–96 MiB`).
pub const MIN_COLD_RING_BYTES: usize = 256 * 1024 * 1024;

/// Maximum divisor of `device.recommended_max_working_set_bytes()` one cold-DRAM ring may use.
pub const WORKING_SET_RING_DIVISOR: u64 = 4;

/// Minimum batched dispatches per timed command buffer for standard probes.
pub const MIN_BATCH_DISPATCHES: usize = 16;

/// Minimum batched dispatches per timed command buffer for narrow Split-K `m16_sk8_part`.
pub const MIN_NARROW_SPLITK_DISPATCHES: usize = 64;

/// Maximum allowed `achieved_gb_s / b_meas_gb_s` ratio before flagging SLC cache inflation.
pub const MAX_SLC_INFLATION_RATIO: f64 = 1.05;

/// Sustained memory-bus & wave-occupancy utilization floor applied uniformly across all
/// memory-bound probes after accounting for exact tile fill and non-weight I/O traffic share.
const MEMORY_BOUND_UTILIZATION_FLOOR: f64 = 0.50;

/// Per-core warp-residency factor when `encode_q4_matmul_rows` selects 1-simdgroup (`32`-thread)
/// `q4_matmul_row` / `q4_matmul_row_group` (`q4_decode_pair_kernel(...).is_none()`) rather than
/// multi-simdgroup (`128`-thread) TGs.
const SINGLE_SIMDGROUP_TG_OCCUPANCY_FACTOR: f64 = 0.75;

/// Serialization factor for a 2-kernel Cross-TG Split-K producer (`m16_sk8_part`) + 1-simdgroup
/// barrier-reduction consumer (`hc_split_silu_inject_to_f16`) relative to a 1-kernel stream.
const TWO_STAGE_SPLITK_SERIALIZATION_FACTOR: f64 = 0.70;

/// Sustained matrix-unit utilization floor for quantized `M = 512` prefill relative to
/// zero-dequantization dense `BF16` `T_meas`.
const COMPUTE_BOUND_PREFILL_UTILIZATION_FLOOR: f64 = 0.40;

const WARMUP_COMMAND_BUFFERS: usize = 4;
const TIMED_COMMAND_BUFFERS: usize = 7;
const CALIBRATION_WARMUP_COMMAND_BUFFERS: usize = 6;

/// Per-slot payload (`16 MiB`) for the independent Read-Only `uint4` `B_meas` cold-DRAM ring.
const BW_PROBE_SLOT_BYTES: usize = 16 * 1024 * 1024;

const COMPUTE_PROBE_ROWS: usize = 512;
const COMPUTE_PROBE_OUT_FEATURES: usize = 4096;
const COMPUTE_PROBE_IN_FEATURES: usize = 4096;

const LINEAR_PROBE_OUT_FEATURES: usize = 4096;
const LINEAR_PROBE_IN_FEATURES: usize = 2048;

const NARROW_HC_ROWS: usize = 14;
const NARROW_HC_LOWRANK: usize = 128;
const NARROW_HC_NUM_STREAMS: usize = 4;
const NARROW_HC_OUT_FEATURES: usize = NARROW_HC_LOWRANK + NARROW_HC_NUM_STREAMS;
const NARROW_HC_OUT_STRIDE: usize = 136;
const NARROW_HC_IN_FEATURES: usize = 8192;
const NARROW_HC_K_SPLITS: usize = 8;

/// Canonical probe names registered in `genie-verify roofline`.
#[cfg_attr(not(test), allow(dead_code))]
pub const ROOFLINE_PROBES: &[&str] = &[
    "q4_g64_r1",
    "q4_g64_r8",
    "q4_g64_m16",
    "q4_g64_m512",
    "q5_g64_r1",
    "q5_g64_r8",
    "q5_g64_m16",
    "q5_g64_m512",
    "q6_g64_r1",
    "q6_g64_r8",
    "q6_g64_m16",
    "q6_g64_m512",
    "q8_g64_r1",
    "q8_g64_r8",
    "q8_g64_m16",
    "q8_g64_m512",
    "q6_g64_planar_m32",
    "q6_g64_planar_m64",
    "q6_g64_planar_m512",
    "q8_g64_planar_m32",
    "q8_g64_planar_m64",
    "q8_g64_planar_m512",
    "q8_g64_hc_m16_sk8_part_r14",
];

/// Fallible error type when the Roofline gate cannot initialize or execute on the GPU.
#[derive(Debug)]
pub enum RooflineError {
    /// Underlying Metal device, buffer, or command-encoding failure.
    Gpu(GpuError),
    /// Configuration or device-budget refusal before probe completion.
    Setup(String),
}

impl fmt::Display for RooflineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu(error) => write!(formatter, "{error}"),
            Self::Setup(reason) => write!(formatter, "{reason}"),
        }
    }
}

impl std::error::Error for RooflineError {}

impl From<GpuError> for RooflineError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// Full JSON report emitted by `genie-verify roofline`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RooflineReport {
    pub passed: bool,
    pub gpu: String,
    pub hardware_tier: String,
    pub metallib_digest: String,
    pub tensor_metallib_digest: String,
    pub cold_ring_cap_bytes: usize,
    pub b_meas_gb_s: f64,
    pub t_meas_tflops: f64,
    pub probes_run: usize,
    pub probes_failed: usize,
    pub probes_skipped: usize,
    pub results: Vec<RooflineProbeResult>,
}

/// Per-probe Roofline outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RooflineProbeResult {
    pub name: String,
    pub status: String,
    pub achieved_gb_s: f64,
    pub floor_gb_s: f64,
    pub roof_gb_s: f64,
    pub ratio: f64,
    pub elapsed_us: f64,
    pub failure: Option<String>,
}

struct AffineRingSlot {
    packed: Buffer,
    scales: Buffer,
    biases: Buffer,
}

enum PlanarRingSlot {
    Q6(PlanarQ6Weight),
    Q8(PlanarQ8Weight),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanarProbeFormat {
    Q6G64,
    Q8G64,
}

impl PlanarProbeFormat {
    const fn bits(self) -> usize {
        match self {
            Self::Q6G64 => 6,
            Self::Q8G64 => 8,
        }
    }

    const fn prefix(self) -> &'static str {
        match self {
            Self::Q6G64 => "q6_g64_planar",
            Self::Q8G64 => "q8_g64_planar",
        }
    }

    fn slot_bytes(self, out_features: usize, in_features: usize) -> Result<usize, RooflineError> {
        match self {
            Self::Q6G64 => Ok(planar_q6_layout(out_features, in_features)?.total_bytes),
            Self::Q8G64 => Ok(planar_q8_layout(out_features, in_features)?.total_bytes),
        }
    }
}

/// Geometry of a narrow 2D Split-K Hyper-Connection down-projection + fused SiLU-inject consumer.
#[derive(Debug, Clone, Copy)]
pub struct NarrowHcSplitkShape {
    pub rows: usize,
    pub lowrank: usize,
    pub num_streams: usize,
    pub out_stride: usize,
    pub in_features: usize,
    pub k_splits: usize,
}

struct ProbeContext<'a> {
    device: &'a Device,
    tier: HardwareTier,
    working_set_bytes: u64,
    b_meas_gb_s: f64,
    t_meas_tflops: f64,
    negative_control: bool,
}

/// Compute exact affine-G64 weight bytes (`packed + scales + biases`) for `(bits, out, in)`.
pub const fn affine_g64_weight_bytes(
    bits: usize,
    out_features: usize,
    in_features: usize,
) -> usize {
    let groups = in_features / 64;
    let group_bytes = bits * 8 + 4;
    out_features * groups * group_bytes
}

/// Compute exact OCP MXFP4 weight bytes (`packed + UE8M0 scales`, 17 B per 32-element group).
pub const fn mxfp4_weight_bytes(out_features: usize, in_features: usize) -> usize {
    let groups = in_features / 32;
    out_features * groups * 17
}

/// Compute exact weight bytes for `format` at `(out_features, in_features)`.
pub const fn linear_weight_bytes(
    format: WeightFormat,
    out_features: usize,
    in_features: usize,
) -> usize {
    match format {
        WeightFormat::Mxfp4 => mxfp4_weight_bytes(out_features, in_features),
        _ => affine_g64_weight_bytes(format_bits(format), out_features, in_features),
    }
}

const fn format_bits(format: WeightFormat) -> usize {
    match format {
        WeightFormat::Q4G64 | WeightFormat::Fwht32Q4G64 | WeightFormat::Mxfp4 => 4,
        WeightFormat::Q5G64 => 5,
        WeightFormat::Q6G64 => 6,
        WeightFormat::Q8G64 => 8,
        WeightFormat::Fp8E4M3 => 8,
        WeightFormat::Bf16 => 16,
        WeightFormat::F32 => 32,
    }
}

const fn tier_label(tier: HardwareTier) -> &'static str {
    match tier {
        HardwareTier::BaselineMma => "baseline_mma",
        HardwareTier::HalfMma => "half_mma",
        HardwareTier::TensorOps => "tensor_ops",
    }
}

/// Plan `(ring_slots, dispatches_per_cb)` for a cold-DRAM ring given one slot's byte size,
/// the device's `recommended_max_working_set_bytes()`, and a minimum dispatch batch count.
pub fn plan_cold_ring_slots(
    slot_bytes: usize,
    recommended_max_working_set_bytes: u64,
    min_dispatches: usize,
) -> Result<(usize, usize), RooflineError> {
    if slot_bytes == 0 || min_dispatches == 0 {
        return Err(RooflineError::Setup(
            "cold-DRAM ring requires non-zero slot_bytes and min_dispatches".to_owned(),
        ));
    }
    let cap_bytes = usize::try_from(recommended_max_working_set_bytes / WORKING_SET_RING_DIVISOR)
        .unwrap_or(usize::MAX);
    if cap_bytes < slot_bytes {
        return Err(RooflineError::Setup(format!(
            "slot_bytes ({slot_bytes}) exceeds working-set quarter cap ({cap_bytes} bytes)"
        )));
    }
    let max_slots = cap_bytes / slot_bytes;
    let desired_slots = if cap_bytes >= MIN_COLD_RING_BYTES {
        MIN_COLD_RING_BYTES
            .div_ceil(slot_bytes)
            .max(min_dispatches)
            .min(max_slots)
    } else {
        max_slots
    };
    if desired_slots == 0 {
        return Err(RooflineError::Setup(
            "cold-DRAM ring resolved zero slots".to_owned(),
        ));
    }
    let dispatches_per_cb = desired_slots.max(min_dispatches);
    Ok((desired_slots, dispatches_per_cb))
}

fn linear_non_weight_io_bytes(
    format: WeightFormat,
    tier: HardwareTier,
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> usize {
    let x_f32_bytes = rows * in_features * size_of::<f32>();
    let out_f32_bytes = rows * out_features * size_of::<f32>();
    if rows <= 1 {
        return x_f32_bytes + out_f32_bytes;
    }
    if format == WeightFormat::Q4G64 && rows <= 8 {
        let skinny_half = 8 * in_features * size_of::<u16>();
        let sums = skinny_row_sums_bytes(in_features);
        return x_f32_bytes + 2 * (skinny_half + sums) + out_f32_bytes;
    }
    match tier {
        HardwareTier::TensorOps => {
            let stage_write = q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
            let stage_read = if rows <= 32 {
                rows * in_features * size_of::<u16>()
            } else {
                stage_write
            };
            x_f32_bytes + stage_write + stage_read + out_f32_bytes
        }
        HardwareTier::HalfMma | HardwareTier::BaselineMma => x_f32_bytes + out_f32_bytes,
    }
}

/// Derive `(roof_gb_s, floor_gb_s)` for an affine-G64 linear probe from live
/// `(b_meas_gb_s, t_meas_tflops)` and exact tile/traffic geometry (zero chip constants).
pub fn derive_linear_roof_and_floor(
    format: WeightFormat,
    tier: HardwareTier,
    rows: usize,
    out_features: usize,
    in_features: usize,
    b_meas_gb_s: f64,
    t_meas_tflops: f64,
) -> (f64, f64) {
    let weight_bytes = linear_weight_bytes(format, out_features, in_features);
    let w_bytes_per_elem = weight_bytes as f64 / (out_features * in_features) as f64;
    let compute_ceiling_gb_s = (t_meas_tflops * 1000.0) * w_bytes_per_elem / (2.0 * rows as f64);
    let roof_gb_s = b_meas_gb_s.min(compute_ceiling_gb_s);

    if rows >= 64 {
        return (
            roof_gb_s,
            COMPUTE_BOUND_PREFILL_UTILIZATION_FLOOR * roof_gb_s,
        );
    }

    let tile_bm = if rows <= 1 {
        1usize
    } else if rows <= 8 {
        8usize
    } else {
        match tier {
            HardwareTier::TensorOps => 16usize,
            HardwareTier::HalfMma | HardwareTier::BaselineMma => 32usize,
        }
    };
    let active_bm_span = rows.div_ceil(tile_bm) * tile_bm;
    let tile_row_fill = rows as f64 / active_bm_span as f64;

    let tile_bn = if rows <= 1 {
        1usize
    } else if tier == HardwareTier::TensorOps && rows <= 32 {
        32usize
    } else {
        64usize
    };
    let active_bn_span = out_features.div_ceil(tile_bn) * tile_bn;
    let tile_col_fill = out_features as f64 / active_bn_span as f64;

    let non_weight_bytes =
        linear_non_weight_io_bytes(format, tier, rows, out_features, in_features);
    let weight_traffic_share = weight_bytes as f64 / (weight_bytes + non_weight_bytes) as f64;
    let warp_occupancy = if format == WeightFormat::Q4G64
        && rows == 1
        && q4_decode_pair_kernel(rows, out_features, in_features).is_none()
    {
        SINGLE_SIMDGROUP_TG_OCCUPANCY_FACTOR
    } else {
        1.0
    };

    let floor_gb_s = MEMORY_BOUND_UTILIZATION_FLOOR
        * warp_occupancy
        * tile_row_fill
        * tile_col_fill
        * weight_traffic_share
        * roof_gb_s;
    (roof_gb_s, floor_gb_s)
}

/// Derive `(roof_gb_s, floor_gb_s)` for a 64-col planar `Q6G64`/`Q8G64` probe
/// (`RawBf16Act` -> `OutputFormat::Bf16`) from live `(b_meas_gb_s, t_meas_tflops)`
/// and exact planar tile (`BM = 64` for `rows <= 64`, `BN = 64`) & traffic geometry.
pub fn derive_planar_linear_roof_and_floor(
    bits: usize,
    rows: usize,
    out_features: usize,
    in_features: usize,
    uses_int8_staging: bool,
    b_meas_gb_s: f64,
    t_meas_tflops: f64,
) -> (f64, f64) {
    let weight_bytes = match bits {
        6 => planar_q6_layout(out_features, in_features)
            .map(|l| l.total_bytes)
            .unwrap_or_else(|_| affine_g64_weight_bytes(6, out_features, in_features)),
        8 => planar_q8_layout(out_features, in_features)
            .map(|l| l.total_bytes)
            .unwrap_or_else(|_| affine_g64_weight_bytes(8, out_features, in_features)),
        other => affine_g64_weight_bytes(other, out_features, in_features),
    };
    let tile_bm = if rows <= 64 { 64usize } else { 128usize };
    let active_bm_span = rows.div_ceil(tile_bm) * tile_bm;
    let w_bytes_per_elem = weight_bytes as f64 / (out_features * in_features) as f64;
    let compute_ceiling_gb_s =
        (t_meas_tflops * 1000.0) * w_bytes_per_elem / (2.0 * active_bm_span as f64);
    let roof_gb_s = b_meas_gb_s.min(compute_ceiling_gb_s);

    if rows >= 64 {
        return (
            roof_gb_s,
            COMPUTE_BOUND_PREFILL_UTILIZATION_FLOOR * roof_gb_s,
        );
    }

    let tile_bn = 64usize;
    let tile_row_fill = rows as f64 / active_bm_span as f64;
    let tile_col_fill = out_features as f64 / (out_features.div_ceil(tile_bn) * tile_bn) as f64;

    let x_bf16_bytes = rows * in_features * size_of::<u16>();
    let out_bf16_bytes = rows * out_features * size_of::<u16>();
    let stage_bytes = if uses_int8_staging {
        2 * (w4a8_codes_bytes(rows, in_features) + w4a8_scales_bytes(rows, in_features))
    } else {
        0
    };
    let non_weight_bytes = x_bf16_bytes + out_bf16_bytes + stage_bytes;
    let weight_traffic_share = weight_bytes as f64 / (weight_bytes + non_weight_bytes) as f64;

    let floor_gb_s = MEMORY_BOUND_UTILIZATION_FLOOR
        * tile_row_fill
        * tile_col_fill
        * weight_traffic_share
        * roof_gb_s;
    (roof_gb_s, floor_gb_s)
}

/// Derive `(roof_gb_s, floor_gb_s)` for narrow Split-K `q8_matmul_sg_tensor_m16_sk8_part`
/// paired with `hc_split_silu_inject_to_f16`.
pub fn derive_narrow_hc_splitk_roof_and_floor(
    shape: NarrowHcSplitkShape,
    b_meas_gb_s: f64,
    t_meas_tflops: f64,
) -> (f64, f64) {
    let out_features = shape.lowrank + shape.num_streams;
    let weight_bytes = affine_g64_weight_bytes(8, out_features, shape.in_features);
    let w_bytes_per_elem = weight_bytes as f64 / (out_features * shape.in_features) as f64;
    let compute_ceiling_gb_s =
        (t_meas_tflops * 1000.0) * w_bytes_per_elem / (2.0 * shape.rows as f64);
    let roof_gb_s = b_meas_gb_s.min(compute_ceiling_gb_s);

    let tile_row_fill = shape.rows as f64 / (shape.rows.div_ceil(16) * 16) as f64;
    let tile_col_fill = out_features as f64 / (out_features.div_ceil(32) * 32) as f64;

    let x_half_bytes = shape.rows * shape.in_features * size_of::<u16>();
    let partial_bytes = shape.k_splits * shape.rows * shape.out_stride * size_of::<f32>();
    let down_half_bytes = shape.rows * shape.lowrank * size_of::<u16>();
    let inject_bytes = shape.rows * shape.num_streams * size_of::<f32>();
    let total_io_bytes =
        weight_bytes + x_half_bytes + 2 * partial_bytes + down_half_bytes + inject_bytes;
    let weight_traffic_share = weight_bytes as f64 / total_io_bytes as f64;

    let floor_gb_s = MEMORY_BOUND_UTILIZATION_FLOOR
        * TWO_STAGE_SPLITK_SERIALIZATION_FACTOR
        * tile_row_fill
        * tile_col_fill
        * weight_traffic_share
        * roof_gb_s;
    (roof_gb_s, floor_gb_s)
}

/// Evaluate one timed probe against `[floor_gb_s, MAX_SLC_INFLATION_RATIO * b_meas_gb_s]`.
pub fn evaluate_probe_outcome(
    name: &str,
    achieved_gb_s: f64,
    floor_gb_s: f64,
    roof_gb_s: f64,
    b_meas_gb_s: f64,
    elapsed_us: f64,
) -> RooflineProbeResult {
    let ratio = if roof_gb_s > 0.0 {
        achieved_gb_s / roof_gb_s
    } else {
        0.0
    };
    let slc_ceiling_gb_s = MAX_SLC_INFLATION_RATIO * b_meas_gb_s;
    let failure = if !achieved_gb_s.is_finite() || achieved_gb_s < floor_gb_s {
        Some(format!(
            "achieved {achieved_gb_s:.2} GB/s below floor {floor_gb_s:.2} GB/s (ratio {ratio:.3}, roof {roof_gb_s:.2} GB/s)"
        ))
    } else if achieved_gb_s > slc_ceiling_gb_s {
        Some(format!(
            "achieved {achieved_gb_s:.2} GB/s exceeds {:.2}x B_meas ({slc_ceiling_gb_s:.2} GB/s); cold-DRAM ring violated by SLC caching",
            MAX_SLC_INFLATION_RATIO
        ))
    } else {
        None
    };
    let status = if failure.is_none() {
        "passed"
    } else {
        "failed"
    };
    RooflineProbeResult {
        name: name.to_owned(),
        status: status.to_owned(),
        achieved_gb_s,
        floor_gb_s,
        roof_gb_s,
        ratio,
        elapsed_us,
        failure,
    }
}

fn skipped_probe_result(name: &str) -> RooflineProbeResult {
    RooflineProbeResult {
        name: name.to_owned(),
        status: "skipped".to_owned(),
        achieved_gb_s: 0.0,
        floor_gb_s: 0.0,
        roof_gb_s: 0.0,
        ratio: 0.0,
        elapsed_us: 0.0,
        failure: None,
    }
}

fn fill_u16_pattern_buffer(
    device: &Device,
    count: usize,
    value: u16,
) -> Result<Buffer, RooflineError> {
    let mut bytes = Vec::with_capacity(count * size_of::<u16>());
    let pair = value.to_le_bytes();
    for _ in 0..count {
        bytes.extend_from_slice(&pair);
    }
    Ok(device.buffer_from_bytes(&bytes)?)
}

fn allocate_affine_ring(
    device: &Device,
    bits: usize,
    out_features: usize,
    in_features: usize,
    ring_slots: usize,
    seed_base: u32,
) -> Result<Vec<AffineRingSlot>, RooflineError> {
    let groups = in_features / 64;
    let packed_bytes = out_features * groups * (bits * 8);
    let param_elems = out_features * groups;
    let scale_bf16 = (0.015f32.to_bits() >> 16) as u16;
    let bias_bf16 = ((-0.12f32).to_bits() >> 16) as u16;

    let mut scale_bytes = Vec::with_capacity(param_elems * size_of::<u16>());
    let mut bias_bytes = Vec::with_capacity(param_elems * size_of::<u16>());
    for _ in 0..param_elems {
        scale_bytes.extend_from_slice(&scale_bf16.to_le_bytes());
        bias_bytes.extend_from_slice(&bias_bf16.to_le_bytes());
    }

    let mut ring = Vec::with_capacity(ring_slots);
    for _ in 0..ring_slots {
        let packed = device.buffer(packed_bytes)?;
        let scales = device.buffer_from_bytes(&scale_bytes)?;
        let biases = device.buffer_from_bytes(&bias_bytes)?;
        ring.push(AffineRingSlot {
            packed,
            scales,
            biases,
        });
    }

    // Populate every packed weight buffer with distinct incompressible 32-bit words on GPU
    // in one attribution-free command buffer so physical DRAM pages are faulted and non-zero.
    let encoder = device.encode_plain()?;
    for (idx, slot) in ring.iter().enumerate() {
        encoder.bind(0, &slot.packed);
        encoder.set_u32(1, seed_base.wrapping_add(idx as u32));
        encoder.dispatch_1d(FILL_KERNEL, packed_bytes / size_of::<u32>())?;
    }
    let _ = encoder.finish_timed()?;
    Ok(ring)
}

fn allocate_planar_ring(
    device: &Device,
    format: PlanarProbeFormat,
    out_features: usize,
    in_features: usize,
    ring_slots: usize,
    seed_base: u32,
) -> Result<Vec<PlanarRingSlot>, RooflineError> {
    let bits = format.bits();
    let groups = in_features / 64;
    let packed_bytes = out_features * groups * (bits * 8);
    let param_elems = out_features * groups;
    let scale_bf16 = (0.015f32.to_bits() >> 16) as u16;
    let bias_bf16 = ((-0.12f32).to_bits() >> 16) as u16;

    let mut scale_bytes = Vec::with_capacity(param_elems * size_of::<u16>());
    let mut bias_bytes = Vec::with_capacity(param_elems * size_of::<u16>());
    for _ in 0..param_elems {
        scale_bytes.extend_from_slice(&scale_bf16.to_le_bytes());
        bias_bytes.extend_from_slice(&bias_bf16.to_le_bytes());
    }
    let src_packed = device.buffer(packed_bytes)?;
    let src_scales = device.buffer_from_bytes(&scale_bytes)?;
    let src_biases = device.buffer_from_bytes(&bias_bytes)?;

    let mut ring = Vec::with_capacity(ring_slots);
    for _ in 0..ring_slots {
        let slot = match format {
            PlanarProbeFormat::Q6G64 => {
                let layout = planar_q6_layout(out_features, in_features)?;
                let storage = device.buffer_private(layout.total_bytes)?;
                PlanarRingSlot::Q6(PlanarQ6Weight::new(
                    storage,
                    layout.lo_offset,
                    layout.hi_offset,
                    layout.meta_offset,
                    out_features,
                    in_features,
                )?)
            }
            PlanarProbeFormat::Q8G64 => {
                let layout = planar_q8_layout(out_features, in_features)?;
                let storage = device.buffer_private(layout.total_bytes)?;
                PlanarRingSlot::Q8(PlanarQ8Weight::new(
                    storage,
                    layout.plane_offset,
                    layout.meta_offset,
                    out_features,
                    in_features,
                )?)
            }
        };
        ring.push(slot);
    }

    // Fill and repack every private planar weight slot with distinct incompressible 32-bit
    // source words in one attribution-free command buffer.
    let encoder = device.encode_plain()?;
    for (idx, slot) in ring.iter().enumerate() {
        encoder.bind(0, &src_packed);
        encoder.set_u32(1, seed_base.wrapping_add(idx as u32));
        encoder.dispatch_1d(FILL_KERNEL, packed_bytes / size_of::<u32>())?;
        match slot {
            PlanarRingSlot::Q6(w) => encode_q6_repack_planar_g64(
                &encoder,
                out_features,
                in_features,
                64,
                &src_packed,
                &src_scales,
                &src_biases,
                w,
            )?,
            PlanarRingSlot::Q8(w) => encode_q8_repack_planar_g64(
                &encoder,
                out_features,
                in_features,
                64,
                &src_packed,
                &src_scales,
                &src_biases,
                w,
            )?,
        }
    }
    let _ = encoder.finish_timed()?;
    Ok(ring)
}

/// Time a batched workload using strictly `device.encode_plain()` + `finish_timed()`,
/// returning the best-of-N (`min`) per-dispatch GPU duration in seconds across warmed CBs.
fn measure_best_gpu_seconds_per_dispatch<F>(
    device: &Device,
    dispatches_per_cb: usize,
    warmup_cbs: usize,
    timed_cbs: usize,
    mut encode_one: F,
) -> Result<f64, RooflineError>
where
    F: FnMut(&Encoder<'_>, usize) -> Result<(), RooflineError>,
{
    if dispatches_per_cb == 0 || timed_cbs == 0 {
        return Err(RooflineError::Setup(
            "timed GPU measurement requires non-zero dispatches_per_cb and timed_cbs".to_owned(),
        ));
    }
    let mut ring_cursor = 0usize;
    for _ in 0..warmup_cbs {
        let encoder = device.encode_plain()?;
        for _ in 0..dispatches_per_cb {
            encode_one(&encoder, ring_cursor)?;
            ring_cursor = ring_cursor.wrapping_add(1);
        }
        let _ = encoder.finish_timed()?;
    }

    let mut best_cb_seconds = f64::INFINITY;
    for iter in 0..timed_cbs {
        let encoder = device.encode_plain()?;
        for _ in 0..dispatches_per_cb {
            encode_one(&encoder, ring_cursor)?;
            ring_cursor = ring_cursor.wrapping_add(1);
        }
        let timing = encoder.finish_timed()?;
        if timing
            .gpu_end_seconds
            .partial_cmp(&timing.gpu_start_seconds)
            != Some(Ordering::Greater)
        {
            return Err(RooflineError::Setup(format!(
                "timed command buffer {iter} reported invalid GPU interval [{}, {}]",
                timing.gpu_start_seconds, timing.gpu_end_seconds
            )));
        }
        let span = timing.gpu_end_seconds - timing.gpu_start_seconds;
        if span.is_finite() && span > 0.0 && span < best_cb_seconds {
            best_cb_seconds = span;
        }
    }

    if !best_cb_seconds.is_finite() {
        return Err(RooflineError::Setup(
            "no valid finite GPU timestamp interval recorded".to_owned(),
        ));
    }
    Ok(best_cb_seconds / dispatches_per_cb as f64)
}

fn measure_live_t_meas_tflops(device: &Device, tier: HardwareTier) -> Result<f64, RooflineError> {
    let bf16_val = (0.015f32.to_bits() >> 16) as u16;
    let weight_bf16 = fill_u16_pattern_buffer(
        device,
        COMPUTE_PROBE_OUT_FEATURES * COMPUTE_PROBE_IN_FEATURES,
        bf16_val,
    )?;
    let out_f32 =
        device.buffer(COMPUTE_PROBE_ROWS * COMPUTE_PROBE_OUT_FEATURES * size_of::<f32>())?;

    let per_dispatch_seconds =
        if tier == HardwareTier::TensorOps && device.supports_bf16_tensor_matmul() {
            let x_bf16_buf = fill_u16_pattern_buffer(
                device,
                COMPUTE_PROBE_ROWS * COMPUTE_PROBE_IN_FEATURES,
                bf16_val,
            )?;
            let bf16_act = RawBf16Act::new(
                x_bf16_buf,
                COMPUTE_PROBE_ROWS,
                COMPUTE_PROBE_ROWS,
                COMPUTE_PROBE_IN_FEATURES,
            )?;
            measure_best_gpu_seconds_per_dispatch(
                device,
                MIN_BATCH_DISPATCHES,
                CALIBRATION_WARMUP_COMMAND_BUFFERS,
                TIMED_COMMAND_BUFFERS,
                |encoder, _| {
                    let _ = encode_linear_typed(
                        encoder,
                        LinearParams::f32_out(
                            COMPUTE_PROBE_ROWS,
                            COMPUTE_PROBE_OUT_FEATURES,
                            COMPUTE_PROBE_IN_FEATURES,
                        ),
                        LinearInput::RawBf16(bf16_act.clone()),
                        LinearWeight::Bf16 {
                            weight: &weight_bf16,
                        },
                        &out_f32,
                        LinearScratch::new(),
                    )?;
                    Ok(())
                },
            )?
        } else {
            let x_f32_buf = device.buffer_from_bytes(&vec![
                0x3Cu8;
                COMPUTE_PROBE_ROWS
                    * COMPUTE_PROBE_IN_FEATURES
                    * size_of::<f32>()
            ])?;
            let f32_act = F32Act::new(x_f32_buf, COMPUTE_PROBE_ROWS, COMPUTE_PROBE_IN_FEATURES)?;
            measure_best_gpu_seconds_per_dispatch(
                device,
                MIN_BATCH_DISPATCHES,
                CALIBRATION_WARMUP_COMMAND_BUFFERS,
                TIMED_COMMAND_BUFFERS,
                |encoder, _| {
                    let _ = encode_linear_typed(
                        encoder,
                        LinearParams::f32_out(
                            COMPUTE_PROBE_ROWS,
                            COMPUTE_PROBE_OUT_FEATURES,
                            COMPUTE_PROBE_IN_FEATURES,
                        ),
                        LinearInput::F32(f32_act.clone()),
                        LinearWeight::Bf16 {
                            weight: &weight_bf16,
                        },
                        &out_f32,
                        LinearScratch::new(),
                    )?;
                    Ok(())
                },
            )?
        };

    let flops = 2.0
        * (COMPUTE_PROBE_ROWS as f64)
        * (COMPUTE_PROBE_OUT_FEATURES as f64)
        * (COMPUTE_PROBE_IN_FEATURES as f64);
    Ok((flops / per_dispatch_seconds) / 1.0e12)
}

fn measure_live_b_meas_gb_s(device: &Device, working_set_bytes: u64) -> Result<f64, RooflineError> {
    let slot_bytes = BW_PROBE_SLOT_BYTES;
    let (ring_slots, dispatches_per_cb) =
        plan_cold_ring_slots(slot_bytes, working_set_bytes, MIN_BATCH_DISPATCHES)?;
    let mut ring = Vec::with_capacity(ring_slots);
    for _ in 0..ring_slots {
        ring.push(device.buffer(slot_bytes)?);
    }

    // Fault physical DRAM pages across all cold-ring slots with distinct non-zero 32-bit words.
    let fill_encoder = device.encode_plain()?;
    for (idx, slot) in ring.iter().enumerate() {
        fill_encoder.bind(0, slot);
        fill_encoder.set_u32(1, 0x1000u32.wrapping_add(idx as u32));
        fill_encoder.dispatch_1d(FILL_KERNEL, slot_bytes / size_of::<u32>())?;
    }
    fill_encoder.finish()?;

    let num_tgs = slot_bytes / STREAM_RO_UINT4_TILE_BYTES;
    let sink = device.buffer(num_tgs * size_of::<u32>())?;

    let per_dispatch_seconds = measure_best_gpu_seconds_per_dispatch(
        device,
        dispatches_per_cb,
        CALIBRATION_WARMUP_COMMAND_BUFFERS,
        TIMED_COMMAND_BUFFERS,
        |encoder, cursor| {
            let slot = &ring[cursor % ring.len()];
            encode_stream_ro_uint4(encoder, slot, &sink)?;
            Ok(())
        },
    )?;

    Ok((slot_bytes as f64 / per_dispatch_seconds) / 1.0e9)
}

fn encode_negative_control_m16_row(
    encoder: &Encoder<'_>,
    format: WeightFormat,
    x_buf: &Buffer,
    slot: &AffineRingSlot,
    out_buf: &Buffer,
    out_features: usize,
    in_features: usize,
) -> Result<(), RooflineError> {
    let x_row_bytes = in_features * size_of::<f32>();
    let out_row_bytes = out_features * size_of::<f32>();
    for row in 0..16usize {
        let x_row = x_buf.byte_slice(row * x_row_bytes, x_row_bytes)?;
        let out_row = out_buf.byte_slice(row * out_row_bytes, out_row_bytes)?;
        match format {
            WeightFormat::Q4G64 => {
                // SLOW PATH (--negative-control M=16 perturbation): 1-row Q4 GEMV (1/16 weight-reuse ceiling).
                encode_q4_matmul_row(
                    encoder,
                    out_features,
                    in_features,
                    &x_row,
                    &slot.packed,
                    &slot.scales,
                    &slot.biases,
                    &out_row,
                )?;
            }
            WeightFormat::Q5G64 => {
                // SLOW PATH (--negative-control M=16 perturbation): 1-row Q5 GEMV (1/16 weight-reuse ceiling).
                encode_q5_matmul_row(
                    encoder,
                    1,
                    out_features,
                    in_features,
                    [&x_row, &slot.packed, &slot.scales, &slot.biases, &out_row],
                )?;
            }
            WeightFormat::Q6G64 => {
                // SLOW PATH (--negative-control M=16 perturbation): 1-row Q6 GEMV (1/16 weight-reuse ceiling).
                encode_q6_matmul_row(
                    encoder,
                    1,
                    out_features,
                    in_features,
                    [&x_row, &slot.packed, &slot.scales, &slot.biases, &out_row],
                )?;
            }
            WeightFormat::Q8G64 => {
                // SLOW PATH (--negative-control M=16 perturbation): 1-row Q8 GEMV (1/16 weight-reuse ceiling).
                encode_q8_matmul_row(
                    encoder,
                    1,
                    out_features,
                    in_features,
                    [&x_row, &slot.packed, &slot.scales, &slot.biases, &out_row],
                )?;
            }
            _ => {
                return Err(RooflineError::Setup(format!(
                    "unsupported negative-control format {}",
                    format.as_str()
                )));
            }
        }
    }
    Ok(())
}

fn run_format_linear_probes(
    ctx: &ProbeContext<'_>,
    format: WeightFormat,
    prefix: &str,
    seed_base: u32,
    results: &mut Vec<RooflineProbeResult>,
) -> Result<(), RooflineError> {
    let bits = format_bits(format);
    let slot_bytes =
        affine_g64_weight_bytes(bits, LINEAR_PROBE_OUT_FEATURES, LINEAR_PROBE_IN_FEATURES);
    let (ring_slots, ring_dispatches) =
        plan_cold_ring_slots(slot_bytes, ctx.working_set_bytes, MIN_BATCH_DISPATCHES)?;
    let ring = allocate_affine_ring(
        ctx.device,
        bits,
        LINEAR_PROBE_OUT_FEATURES,
        LINEAR_PROBE_IN_FEATURES,
        ring_slots,
        seed_base,
    )?;

    let max_rows = 512usize;
    let x_f32_full = ctx.device.buffer_from_bytes(&vec![
        0x3Cu8;
        max_rows
            * LINEAR_PROBE_IN_FEATURES
            * size_of::<f32>()
    ])?;
    let act_scratch = ctx
        .device
        .buffer(q4_tensor_padded_rows(max_rows) * LINEAR_PROBE_IN_FEATURES * size_of::<u16>())?;
    let skinny_sums = ctx
        .device
        .buffer(skinny_row_sums_bytes(LINEAR_PROBE_IN_FEATURES))?;
    let out_f32_full = ctx
        .device
        .buffer(max_rows * LINEAR_PROBE_OUT_FEATURES * size_of::<f32>())?;

    for &(rows, suffix) in &[(1usize, "r1"), (8, "r8"), (16, "m16"), (512, "m512")] {
        let probe_name = format!("{prefix}_{suffix}");
        let x_view =
            x_f32_full.byte_slice(0, rows * LINEAR_PROBE_IN_FEATURES * size_of::<f32>())?;
        let x_act = F32Act::new(x_view.clone(), rows, LINEAR_PROBE_IN_FEATURES)?;
        let out_view =
            out_f32_full.byte_slice(0, rows * LINEAR_PROBE_OUT_FEATURES * size_of::<f32>())?;
        let dispatches_per_cb = if rows == 512 {
            MIN_BATCH_DISPATCHES
        } else {
            ring_dispatches
        };
        let scratch = LinearScratch::new()
            .with_activation(Some(&act_scratch))
            .with_skinny_row_sums(Some(&skinny_sums));

        let per_dispatch_seconds = measure_best_gpu_seconds_per_dispatch(
            ctx.device,
            dispatches_per_cb,
            WARMUP_COMMAND_BUFFERS,
            TIMED_COMMAND_BUFFERS,
            |encoder, cursor| {
                let slot = &ring[cursor % ring.len()];
                if ctx.negative_control && rows == 1 && format == WeightFormat::Q4G64 {
                    // SLOW PATH (--negative-control M=1 perturbation): scalar Q4 fallback.
                    encode_q4_matmul_scalar(
                        encoder,
                        1,
                        LINEAR_PROBE_OUT_FEATURES,
                        LINEAR_PROBE_IN_FEATURES,
                        [&x_view, &slot.packed, &slot.scales, &slot.biases, &out_view],
                    )?;
                    return Ok(());
                }
                if ctx.negative_control && rows == 16 {
                    return encode_negative_control_m16_row(
                        encoder,
                        format,
                        &x_view,
                        slot,
                        &out_view,
                        LINEAR_PROBE_OUT_FEATURES,
                        LINEAR_PROBE_IN_FEATURES,
                    );
                }

                let weight = match format {
                    WeightFormat::Q4G64 => LinearWeight::Q4G64 {
                        packed: &slot.packed,
                        scales: &slot.scales,
                        biases: &slot.biases,
                    },
                    WeightFormat::Q5G64 => LinearWeight::Q5G64 {
                        packed: &slot.packed,
                        scales: &slot.scales,
                        biases: &slot.biases,
                    },
                    WeightFormat::Q6G64 => LinearWeight::Q6G64 {
                        packed: &slot.packed,
                        scales: &slot.scales,
                        biases: &slot.biases,
                    },
                    WeightFormat::Q8G64 => LinearWeight::Q8G64 {
                        packed: &slot.packed,
                        scales: &slot.scales,
                        biases: &slot.biases,
                    },
                    _ => {
                        return Err(RooflineError::Setup(format!(
                            "unexpected affine linear probe format {}",
                            format.as_str()
                        )));
                    }
                };
                let _ = encode_linear_typed(
                    encoder,
                    LinearParams::f32_out(
                        rows,
                        LINEAR_PROBE_OUT_FEATURES,
                        LINEAR_PROBE_IN_FEATURES,
                    ),
                    LinearInput::F32(x_act.clone()),
                    weight,
                    &out_view,
                    scratch,
                )?;
                Ok(())
            },
        )?;

        let achieved_gb_s = (slot_bytes as f64 / per_dispatch_seconds) / 1.0e9;
        let elapsed_us = per_dispatch_seconds * 1.0e6;
        let (roof_gb_s, floor_gb_s) = derive_linear_roof_and_floor(
            format,
            ctx.tier,
            rows,
            LINEAR_PROBE_OUT_FEATURES,
            LINEAR_PROBE_IN_FEATURES,
            ctx.b_meas_gb_s,
            ctx.t_meas_tflops,
        );
        results.push(evaluate_probe_outcome(
            &probe_name,
            achieved_gb_s,
            floor_gb_s,
            roof_gb_s,
            ctx.b_meas_gb_s,
            elapsed_us,
        ));
    }
    Ok(())
}

fn run_planar_linear_probes(
    ctx: &ProbeContext<'_>,
    format: PlanarProbeFormat,
    seed_base: u32,
    results: &mut Vec<RooflineProbeResult>,
) -> Result<(), RooflineError> {
    const SHAPES: &[(usize, &str, bool)] = &[
        (32usize, "m32", false),
        (64usize, "m64", true),
        (512usize, "m512", true),
    ];
    let prefix = format.prefix();
    if ctx.tier != HardwareTier::TensorOps || !ctx.device.supports_w4a8_mxu() {
        for &(_, suffix, _) in SHAPES {
            results.push(skipped_probe_result(&format!("{prefix}_{suffix}")));
        }
        return Ok(());
    }

    let slot_bytes = format.slot_bytes(LINEAR_PROBE_OUT_FEATURES, LINEAR_PROBE_IN_FEATURES)?;
    let (ring_slots, ring_dispatches) =
        plan_cold_ring_slots(slot_bytes, ctx.working_set_bytes, MIN_BATCH_DISPATCHES)?;
    let ring = allocate_planar_ring(
        ctx.device,
        format,
        LINEAR_PROBE_OUT_FEATURES,
        LINEAR_PROBE_IN_FEATURES,
        ring_slots,
        seed_base,
    )?;

    let max_rows = 512usize;
    let max_padded_rows = max_rows.div_ceil(64) * 64;
    let bf16_val = (0.015f32.to_bits() >> 16) as u16;
    let x_bf16_full = fill_u16_pattern_buffer(
        ctx.device,
        max_padded_rows * LINEAR_PROBE_IN_FEATURES,
        bf16_val,
    )?;
    let out_bf16_full = ctx
        .device
        .buffer(max_rows * LINEAR_PROBE_OUT_FEATURES * size_of::<u16>())?;
    let w4a8_codes = ctx
        .device
        .buffer(w4a8_codes_bytes(max_rows, LINEAR_PROBE_IN_FEATURES))?;
    let w4a8_scales = ctx
        .device
        .buffer(w4a8_scales_bytes(max_rows, LINEAR_PROBE_IN_FEATURES))?;

    for &(rows, suffix, prefer_w4a8) in SHAPES {
        let probe_name = format!("{prefix}_{suffix}");
        let padded_rows = rows.div_ceil(64) * 64;
        let x_bf16_view =
            x_bf16_full.byte_slice(0, padded_rows * LINEAR_PROBE_IN_FEATURES * size_of::<u16>())?;
        let x_bf16_act = RawBf16Act::new(
            x_bf16_view.clone(),
            rows,
            padded_rows,
            LINEAR_PROBE_IN_FEATURES,
        )?;
        let out_bf16_view =
            out_bf16_full.byte_slice(0, rows * LINEAR_PROBE_OUT_FEATURES * size_of::<u16>())?;
        let dispatches_per_cb = if rows == 512 {
            MIN_BATCH_DISPATCHES
        } else {
            ring_dispatches
        };
        let scratch = if prefer_w4a8 {
            LinearScratch::new()
                .with_w4a8_codes(Some(&w4a8_codes))
                .with_mxu_or_w4a8_scales(Some(&w4a8_scales))
        } else {
            LinearScratch::new()
        };

        let per_dispatch_seconds = measure_best_gpu_seconds_per_dispatch(
            ctx.device,
            dispatches_per_cb,
            WARMUP_COMMAND_BUFFERS,
            TIMED_COMMAND_BUFFERS,
            |encoder, cursor| {
                let slot = &ring[cursor % ring.len()];
                let weight = match slot {
                    PlanarRingSlot::Q6(w) => LinearWeight::Q6G64Planar(w),
                    PlanarRingSlot::Q8(w) => LinearWeight::Q8G64Planar(w),
                };
                if ctx.negative_control && rows == 64 {
                    // SLOW PATH (--negative-control planar perturbation): 1-row planar tile
                    // repeated 64 times (loses all BM=64 row reuse).
                    let x_one =
                        RawBf16Act::new(x_bf16_view.clone(), 1, 64, LINEAR_PROBE_IN_FEATURES)?;
                    let out_row_bytes = LINEAR_PROBE_OUT_FEATURES * size_of::<u16>();
                    for r in 0..rows {
                        let out_row = out_bf16_view.byte_slice(r * out_row_bytes, out_row_bytes)?;
                        let _ = encode_linear_typed(
                            encoder,
                            LinearParams {
                                rows: 1,
                                out_features: LINEAR_PROBE_OUT_FEATURES,
                                in_features: LINEAR_PROBE_IN_FEATURES,
                                output_format: OutputFormat::Bf16,
                                prefer_w4a8: false,
                            },
                            LinearInput::RawBf16(x_one.clone()),
                            weight,
                            &out_row,
                            LinearScratch::new(),
                        )?;
                    }
                    return Ok(());
                }
                let _ = encode_linear_typed(
                    encoder,
                    LinearParams {
                        rows,
                        out_features: LINEAR_PROBE_OUT_FEATURES,
                        in_features: LINEAR_PROBE_IN_FEATURES,
                        output_format: OutputFormat::Bf16,
                        prefer_w4a8,
                    },
                    LinearInput::RawBf16(x_bf16_act.clone()),
                    weight,
                    &out_bf16_view,
                    scratch,
                )?;
                Ok(())
            },
        )?;

        let achieved_gb_s = (slot_bytes as f64 / per_dispatch_seconds) / 1.0e9;
        let elapsed_us = per_dispatch_seconds * 1.0e6;
        let (roof_gb_s, floor_gb_s) = derive_planar_linear_roof_and_floor(
            format.bits(),
            rows,
            LINEAR_PROBE_OUT_FEATURES,
            LINEAR_PROBE_IN_FEATURES,
            prefer_w4a8 && rows > 32,
            ctx.b_meas_gb_s,
            ctx.t_meas_tflops,
        );
        results.push(evaluate_probe_outcome(
            &probe_name,
            achieved_gb_s,
            floor_gb_s,
            roof_gb_s,
            ctx.b_meas_gb_s,
            elapsed_us,
        ));
    }
    Ok(())
}

fn run_narrow_hc_splitk_probe(
    device: &Device,
    tier: HardwareTier,
    working_set_bytes: u64,
    b_meas_gb_s: f64,
    t_meas_tflops: f64,
) -> Result<RooflineProbeResult, RooflineError> {
    const NAME: &str = "q8_g64_hc_m16_sk8_part_r14";
    if tier != HardwareTier::TensorOps || !device.supports_tensor_matmul() {
        return Ok(skipped_probe_result(NAME));
    }

    let slot_bytes = affine_g64_weight_bytes(8, NARROW_HC_OUT_FEATURES, NARROW_HC_IN_FEATURES);
    let (ring_slots, dispatches_per_cb) =
        plan_cold_ring_slots(slot_bytes, working_set_bytes, MIN_NARROW_SPLITK_DISPATCHES)?;
    let ring = allocate_affine_ring(
        device,
        8,
        NARROW_HC_OUT_FEATURES,
        NARROW_HC_IN_FEATURES,
        ring_slots,
        0x9000,
    )?;

    let x_half_buf = fill_u16_pattern_buffer(
        device,
        NARROW_HC_ROWS * NARROW_HC_IN_FEATURES,
        0x3800, // 0.5 in FP16
    )?;
    let x_half_act = RawF16Act::unpadded(x_half_buf, NARROW_HC_ROWS, NARROW_HC_IN_FEATURES)?;
    let partials = device
        .buffer(NARROW_HC_K_SPLITS * NARROW_HC_ROWS * NARROW_HC_OUT_STRIDE * size_of::<f32>())?;
    let down_half = device.buffer(NARROW_HC_ROWS * NARROW_HC_LOWRANK * size_of::<u16>())?;
    let inject_out = device.buffer(NARROW_HC_ROWS * NARROW_HC_NUM_STREAMS * size_of::<f32>())?;

    let per_dispatch_seconds = measure_best_gpu_seconds_per_dispatch(
        device,
        dispatches_per_cb,
        WARMUP_COMMAND_BUFFERS,
        TIMED_COMMAND_BUFFERS,
        |encoder, cursor| {
            let slot = &ring[cursor % ring.len()];
            encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
                encoder,
                NARROW_HC_OUT_FEATURES,
                NARROW_HC_OUT_STRIDE,
                &x_half_act,
                &slot.packed,
                &slot.scales,
                &slot.biases,
                &partials,
            )?;
            let _ = encode_hc_split_silu_inject_to_f16_splitk_into(
                encoder,
                NARROW_HC_ROWS,
                NARROW_HC_LOWRANK,
                NARROW_HC_NUM_STREAMS,
                NARROW_HC_OUT_STRIDE,
                NARROW_HC_K_SPLITS,
                1.0,
                &partials,
                &down_half,
                Some(&inject_out),
            )?;
            Ok(())
        },
    )?;

    let achieved_gb_s = (slot_bytes as f64 / per_dispatch_seconds) / 1.0e9;
    let elapsed_us = per_dispatch_seconds * 1.0e6;
    let (roof_gb_s, floor_gb_s) = derive_narrow_hc_splitk_roof_and_floor(
        NarrowHcSplitkShape {
            rows: NARROW_HC_ROWS,
            lowrank: NARROW_HC_LOWRANK,
            num_streams: NARROW_HC_NUM_STREAMS,
            out_stride: NARROW_HC_OUT_STRIDE,
            in_features: NARROW_HC_IN_FEATURES,
            k_splits: NARROW_HC_K_SPLITS,
        },
        b_meas_gb_s,
        t_meas_tflops,
    );
    Ok(evaluate_probe_outcome(
        NAME,
        achieved_gb_s,
        floor_gb_s,
        roof_gb_s,
        b_meas_gb_s,
        elapsed_us,
    ))
}

/// Run the hardware-sensed cold-DRAM Roofline verification suite on the active Metal GPU.
pub fn run_roofline(negative_control: bool) -> Result<RooflineReport, RooflineError> {
    let probe_device = Device::open(&[])?;
    let tier = HardwareTier::from_device(&probe_device);
    drop(probe_device);

    let mut kernels = required_linear_kernels(
        &[
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G64,
            WeightFormat::Bf16,
        ],
        tier,
        tier == HardwareTier::TensorOps,
    );
    for extra in [
        FILL_KERNEL,
        STREAM_RO_UINT4_KERNEL,
        HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
    ] {
        if !kernels.contains(&extra) {
            kernels.push(extra);
        }
    }

    let device = Device::open(&kernels)?;
    let gpu = device.name();
    let working_set_bytes = device.recommended_max_working_set_bytes();
    let cold_ring_cap_bytes =
        usize::try_from(working_set_bytes / WORKING_SET_RING_DIVISOR).unwrap_or(usize::MAX);

    let metallib_digest = sha256_hex(KERNEL_METALLIB);
    let tensor_metallib_digest = sha256_hex(TENSOR_METALLIB);

    // Measure T_meas first to ramp GPU clocks to steady peak DVFS before cold-DRAM B_meas.
    let t_meas_tflops = measure_live_t_meas_tflops(&device, tier)?;
    let b_meas_gb_s = measure_live_b_meas_gb_s(&device, working_set_bytes)?;

    let ctx = ProbeContext {
        device: &device,
        tier,
        working_set_bytes,
        b_meas_gb_s,
        t_meas_tflops,
        negative_control,
    };
    let mut results = Vec::with_capacity(ROOFLINE_PROBES.len());
    for (format, prefix, seed_base) in [
        (WeightFormat::Q4G64, "q4_g64", 0x2000u32),
        (WeightFormat::Q5G64, "q5_g64", 0x3000u32),
        (WeightFormat::Q6G64, "q6_g64", 0x4000u32),
        (WeightFormat::Q8G64, "q8_g64", 0x5000u32),
    ] {
        run_format_linear_probes(&ctx, format, prefix, seed_base, &mut results)?;
    }
    for (format, seed_base) in [
        (PlanarProbeFormat::Q6G64, 0x6000u32),
        (PlanarProbeFormat::Q8G64, 0x7000u32),
    ] {
        run_planar_linear_probes(&ctx, format, seed_base, &mut results)?;
    }

    results.push(run_narrow_hc_splitk_probe(
        &device,
        tier,
        working_set_bytes,
        b_meas_gb_s,
        t_meas_tflops,
    )?);

    let probes_skipped = results.iter().filter(|r| r.status == "skipped").count();
    let probes_failed = results.iter().filter(|r| r.status == "failed").count();
    let probes_run = results.len() - probes_skipped;
    let passed = probes_failed == 0 && probes_run > 0;

    Ok(RooflineReport {
        passed,
        gpu,
        hardware_tier: tier_label(tier).to_owned(),
        metallib_digest,
        tensor_metallib_digest,
        cold_ring_cap_bytes,
        b_meas_gb_s,
        t_meas_tflops,
        probes_run,
        probes_failed,
        probes_skipped,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_names_forbid_ambiguous_small_m_tokens() {
        let forbidden = [
            "_m1", "_m2", "_m3", "_m4", "_m5", "_m6", "_m7", "_m8", "_m9", "_m10", "_m11", "_m12",
            "_m13", "_m14", "_m15",
        ];
        for &probe in ROOFLINE_PROBES {
            for token in forbidden {
                if let Some(pos) = probe.find(token) {
                    let next = probe.as_bytes().get(pos + token.len()).copied();
                    let is_exact_token = next.is_none_or(|b| !b.is_ascii_digit());
                    assert!(
                        !is_exact_token,
                        "probe '{probe}' contains ambiguous small-M token '{token}'; use '_r<rows>' for < 16"
                    );
                }
            }
        }
    }

    #[test]
    fn cold_ring_planner_enforces_256_mib_floor_and_working_set_cap() {
        // Q4G64 4096 x 2048 = 4,718,592 B (4.5 MiB) on a 64 GiB machine (cap = 16 GiB).
        let q4_bytes = affine_g64_weight_bytes(4, 4096, 2048);
        assert_eq!(q4_bytes, 4_718_592);
        let (slots, dispatches) =
            plan_cold_ring_slots(q4_bytes, 64 * 1024 * 1024 * 1024, MIN_BATCH_DISPATCHES)
                .expect("valid ring plan");
        assert!(slots * q4_bytes >= MIN_COLD_RING_BYTES);
        assert!(dispatches >= MIN_BATCH_DISPATCHES);
        assert_eq!(dispatches, slots);

        // Constrained working set (e.g., 512 MiB recommended -> 128 MiB cap < 256 MiB):
        // caps ring bytes at <= 128 MiB while still batching >= 16 dispatches across the ring.
        let (capped_slots, capped_dispatches) =
            plan_cold_ring_slots(q4_bytes, 512 * 1024 * 1024, MIN_BATCH_DISPATCHES)
                .expect("capped ring plan");
        assert!(capped_slots >= 1);
        assert!(capped_slots * q4_bytes <= 128 * 1024 * 1024);
        assert!(capped_dispatches >= MIN_BATCH_DISPATCHES);

        // Zero or impossible budget fails cleanly with RooflineError::Setup.
        assert!(plan_cold_ring_slots(q4_bytes, 4 * 1024 * 1024, MIN_BATCH_DISPATCHES).is_err());
    }

    #[test]
    fn physical_roof_and_floor_adapt_to_hardware_ridge_and_reject_slow_fallbacks() {
        // High-ridge Apple10 profile (B_meas = 540 GB/s, T_meas = 60 TFLOPS):
        // M = 16 is bandwidth-bound (roof == 540 GB/s) and rejects Row 1/16 reuse (33.75 GB/s)
        // as well as pre-T6 Q5 cooperative m64 fallback (115 GB/s).
        let (roof_q5_m16, floor_q5_m16) = derive_linear_roof_and_floor(
            WeightFormat::Q5G64,
            HardwareTier::TensorOps,
            16,
            4096,
            2048,
            540.0,
            60.0,
        );
        assert!((roof_q5_m16 - 540.0).abs() < 1e-6);
        assert!(floor_q5_m16 > 115.0 && floor_q5_m16 < 350.0);

        // Lower-ridge HalfMma / BaselineMma profile (e.g. B_meas = 700 GB/s, T_meas = 27 TFLOPS):
        // M = 16 Q4G64 bends down to compute ceiling (27000 * 0.5625 / 32 = 474.609375 GB/s < 700 GB/s)
        // and still rejects Row 1/16 reuse (700 / 16 = 43.75 GB/s) across HalfMma and BaselineMma.
        for tier in [HardwareTier::HalfMma, HardwareTier::BaselineMma] {
            let (roof_q4_m16, floor_q4_m16) = derive_linear_roof_and_floor(
                WeightFormat::Q4G64,
                tier,
                16,
                4096,
                2048,
                700.0,
                27.0,
            );
            assert!((roof_q4_m16 - 474.609_375).abs() < 1e-3);
            assert!(
                floor_q4_m16 > 700.0 / 16.0 * 2.0,
                "floor {floor_q4_m16} on {tier:?} must reject 1/16 Row fallback"
            );
        }

        // Compute-bound M = 512 scales proportionally with weight bytes per element.
        let (roof_q4_512, floor_q4_512) = derive_linear_roof_and_floor(
            WeightFormat::Q4G64,
            HardwareTier::TensorOps,
            512,
            4096,
            2048,
            540.0,
            60.0,
        );
        let (roof_q8_512, floor_q8_512) = derive_linear_roof_and_floor(
            WeightFormat::Q8G64,
            HardwareTier::TensorOps,
            512,
            4096,
            2048,
            540.0,
            60.0,
        );
        assert!(roof_q4_512 < 540.0 && roof_q8_512 > roof_q4_512);
        assert!(floor_q4_512 > 10.0 && floor_q8_512 > floor_q4_512);

        // Narrow Split-K m16_sk8_part + HC consumer rejects unsplit 1D 5-TG occupancy (~55 GB/s).
        let (roof_hc, floor_hc) = derive_narrow_hc_splitk_roof_and_floor(
            NarrowHcSplitkShape {
                rows: 14,
                lowrank: 128,
                num_streams: 4,
                out_stride: 136,
                in_features: 8192,
                k_splits: 8,
            },
            540.0,
            60.0,
        );
        assert!((roof_hc - 540.0).abs() < 1e-6);
        assert!(floor_hc > 100.0 && floor_hc < 220.0);

        // Planar Q6/Q8 probes use exact planar byte layout and BM=64 tile compute/fill at M=32,
        // and transition cleanly to compute-bound prefill at M=64 and M=512.
        let (roof_p6_32, floor_p6_32) =
            derive_planar_linear_roof_and_floor(6, 32, 4096, 2048, false, 540.0, 60.0);
        let (roof_p8_32, floor_p8_32) =
            derive_planar_linear_roof_and_floor(8, 32, 4096, 2048, false, 540.0, 60.0);
        assert!(roof_p6_32 < 540.0 && roof_p8_32 > roof_p6_32 && roof_p8_32 < 540.0);
        assert!(floor_p6_32 > 75.0 && floor_p6_32 < 120.0);
        assert!(floor_p8_32 > floor_p6_32 && floor_p8_32 < 150.0);

        let (roof_p6_512, floor_p6_512) =
            derive_planar_linear_roof_and_floor(6, 512, 4096, 2048, true, 540.0, 60.0);
        let (roof_p8_512, floor_p8_512) =
            derive_planar_linear_roof_and_floor(8, 512, 4096, 2048, true, 540.0, 60.0);
        assert!(roof_p6_512 < 540.0 && roof_p8_512 > roof_p6_512);
        assert!(floor_p6_512 > 15.0 && floor_p8_512 > floor_p6_512);
    }

    #[test]
    fn evaluate_probe_rejects_below_floor_and_slc_inflation() {
        let pass = evaluate_probe_outcome("q8_g64_m16", 465.0, 243.0, 540.0, 540.0, 18.3);
        assert_eq!(pass.status, "passed");
        assert!(pass.failure.is_none());

        let slow = evaluate_probe_outcome("q8_g64_m16", 32.0, 243.0, 540.0, 540.0, 265.0);
        assert_eq!(slow.status, "failed");
        assert!(slow
            .failure
            .as_deref()
            .unwrap_or("")
            .contains("below floor"));

        let inflated = evaluate_probe_outcome("q8_g64_r1", 590.0, 268.0, 540.0, 540.0, 14.4);
        assert_eq!(inflated.status, "failed");
        assert!(inflated.failure.as_deref().unwrap_or("").contains("1.05"));
    }

    #[test]
    fn encode_plain_is_immune_to_kernel_attribution() {
        const CHILD_ENV: &str = "GENIE_ROOFLINE_ATTR_IMMUNITY_CHILD";

        if std::env::var_os(CHILD_ENV).is_some() {
            assert_eq!(
                metal::attribution::split_mode(),
                metal::attribution::Split::Kernel,
                "child must observe GENIE_TRACE_ATTRIBUTION=kernel:..."
            );
            let inst = metal::attribution::instrument()
                .expect("child process must initialize global attribution instrument");
            let device =
                Device::open(&[FILL_KERNEL, STREAM_RO_UINT4_KERNEL]).expect("open Metal device");
            let src = device.buffer(STREAM_RO_UINT4_TILE_BYTES * 4).unwrap();
            let sink = device.buffer(4 * size_of::<u32>()).unwrap();

            // Multi-kernel encode_plain() batch must never register or split in attribution.
            let plain = device.encode_plain().unwrap();
            plain.bind(0, &src);
            plain.set_u32(1, 1);
            plain
                .dispatch_1d(FILL_KERNEL, (STREAM_RO_UINT4_TILE_BYTES * 4) / 4)
                .unwrap();
            encode_stream_ro_uint4(&plain, &src, &sink).unwrap();
            let plain_timing = plain.finish_timed().unwrap();
            let plain_secs = plain_timing.gpu_end_seconds - plain_timing.gpu_start_seconds;
            assert!(
                plain_secs.is_finite() && plain_secs > 0.0,
                "encode_plain().finish_timed() must report positive GPU seconds, got {plain_secs}"
            );
            assert!(
                inst.forwards().is_empty(),
                "encode_plain() must not record attribution forwards"
            );

            // Negative control: normal encode() under the same env var DOES split across kernels.
            let traced = device.encode().unwrap();
            traced.bind(0, &src);
            traced.set_u32(1, 2);
            traced
                .dispatch_1d(FILL_KERNEL, (STREAM_RO_UINT4_TILE_BYTES * 4) / 4)
                .unwrap();
            encode_stream_ro_uint4(&traced, &src, &sink).unwrap();
            traced.finish().unwrap();
            let recorded = inst.forwards();
            assert_eq!(
                recorded.len(),
                1,
                "negative control: encode() under GENIE_TRACE_ATTRIBUTION=kernel:... must record 1 forward"
            );
            assert!(
                recorded[0].command_buffers >= 2,
                "negative control: Split::Kernel must split distinct kernels into >= 2 command buffers, got {}",
                recorded[0].command_buffers
            );
            return;
        }

        let tmp = std::env::temp_dir().join(format!(
            "genie-roofline-attr-immunity-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let status = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .arg("--exact")
            .arg("roofline::tests::encode_plain_is_immune_to_kernel_attribution")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .env(
                metal::attribution::ATTRIBUTION_ENV,
                format!("kernel:{}", tmp.display()),
            )
            .status()
            .expect("spawn attribution immunity child test");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            status.success(),
            "encode_plain attribution-immunity child test failed: {status}"
        );
    }
}
