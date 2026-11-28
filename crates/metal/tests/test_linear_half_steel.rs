//! The direct-lane-load schedule's bitwise contract for the half-operand
//! affine 4-bit matmul.
//!
//! The shipped `q4_matmul_mma_half` schedule stages both operands as natural
//! row-major half tiles and reads every operand fragment as one `half2`
//! straight out of threadgroup memory, the way the MLX `steel` gemm and the
//! uzu engine do. It replaced a schedule that staged both operands as
//! eight-by-eight blocks and moved them with `simdgroup_load` and
//! `simdgroup_store`. The replacement was proven bit for bit against the
//! schedule it replaced on real operands, so this file pins what did not
//! move: **the arithmetic**.
//!
//! # The contract
//!
//! The kernel's arithmetic is exactly expressible on the host, and the
//! comparison is bitwise:
//!
//!   * the dequantised weight of one nibble is the half nearest
//!     `nibble * scale + bias`, where the scale and the bias are the float32
//!     values the committed bf16 bits carry,
//!   * the staged activation is the half nearest the float32 input,
//!   * the products are half times half in float32, which is exact, and
//!   * the fold adds the eight products of one eight-input step in ascending
//!     input order, and the steps and the chunks in ascending order too.
//!
//! The simdgroup matrix unit folds in that order, so the device output and
//! the host model agree bit for bit at every shape below. A schedule change
//! that reordered a column's terms, rounded the dequantisation differently,
//! or read a neighbouring nibble breaks the equality; the equality is the
//! gate. The per-build determinism contract for the same kernel is pinned in
//! `test_affine4_half.rs`, and the tolerance contract against the float32
//! reference is there too.
//!
//! # The bounds
//!
//! The dispatch rounds both tile dimensions up, so a short activation-row
//! tile and a short output-column tile are ordinary work for the kernel.
//! The wrapper serves whole output tiles only — a narrow width keeps exact
//! float32 operands, on the narrow multi-row kernel when several rows fold
//! together and on the scalar kernel when one row does, because the GDN
//! decay gates read those products exactly — so the short-column path is
//! defense in depth. This file drives that path through a raw dispatch of
//! the kernel and holds it to the same bitwise equality, with guard rows
//! around every output.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

use metal::nn::{
    encode_q4_matmul_mma_half, Device, GpuError, HalfMmaMatmulShape, Q4_HALF_MMA_KERNEL,
    Q4_HALF_MMA_LANES, Q4_HALF_MMA_OUT_PER_GROUP, Q4_HALF_MMA_ROWS_PER_GROUP,
};

/// The kernels this test needs.
const KERNELS: &[&str] = &["q4_matmul_mma_half"];

/// A guard value whose bit pattern no arithmetic of this kernel produces.
fn guard() -> f32 {
    f32::from_bits(0x4cf1_2345)
}

/// The shapes the whole-tile and short-row contract is pinned at.
///
/// The first two are whole tiles. The rest are short activation-row tiles:
/// one row, the rows just inside and past a whole tile, and the row counts
/// the model's prefill shapes land on. Every input width is a whole number
/// of groups of sixty-four.
const SHAPES: [(usize, usize, usize); 8] = [
    (64, 64, 64),
    (128, 128, 256),
    (1, 64, 128),
    (7, 64, 128),
    (46, 64, 128),
    (63, 128, 256),
    (65, 128, 256),
    (127, 64, 256),
];

/// The shapes the short-column path is pinned at.
///
/// The output width is not a whole number of output tiles, so the grid's
/// last column tile is short and the kernel's column bounds carry the
/// answer. The first keeps the activation rows whole, so only the column
/// bounds are exercised; the second shorts both directions at once. The
/// wrapper would route neither shape to this kernel, which is what makes
/// this a defense-in-depth check and not a routing one.
const PARTIAL_SHAPES: [(usize, usize, usize); 2] = [(64, 96, 128), (46, 96, 128)];

/// A deterministic set of values in the range the activation spans.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((state >> 33) as f32 / 2_147_483_648.0) - 0.5) * 2.0
        })
        .collect()
}

/// A deterministic affine 4-bit weight, spread over the whole range the
/// layout carries, so a kernel that read the wrong nibble would not agree.
fn weight(out_features: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let mut state = 0x5EED_1234_9ABC_DEF0u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state
    };
    let mut packed = Vec::with_capacity(out_features * (in_features / 8));
    for _ in 0..out_features * (in_features / 8) {
        packed.push((next() >> 32) as u32);
    }
    let mut scales = Vec::with_capacity(out_features * (in_features / 64));
    let mut biases = Vec::with_capacity(out_features * (in_features / 64));
    for _ in 0..out_features * (in_features / 64) {
        scales.push(bf16(0.75 + (next() % 512) as f32 / 1024.0));
        biases.push(bf16(-0.25 + (next() % 512) as f32 / 1024.0));
    }
    (packed, scales, biases)
}

/// The bfloat16 the committed layout carries.
fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// f32 to the half nearest it, round to nearest even.
///
/// The values this file converts stay far from the overflow and denormal
/// edges, and the conversion still handles them, because a half the model
/// gets wrong near an edge is a half the contract does not cover.
fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    if abs >= 0x7f80_0000 {
        // Infinity keeps its class; a NaN keeps a quiet bit.
        return sign | 0x7c00 | (u16::from(abs > 0x7f80_0000) << 9);
    }
    let exp = (abs >> 23) as i32 - 127;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -25 {
        return sign;
    }
    let mantissa = abs & 0x007f_ffff;
    let (exponent, fraction, round, sticky) = if exp >= -14 {
        (
            ((exp + 15) as u32) << 10,
            mantissa >> 13,
            (mantissa >> 12) & 1,
            mantissa & 0x0fff != 0,
        )
    } else {
        // Subnormal: the denormal field takes the mantissa's leading bits.
        let shift = (-14 - exp) as u32;
        let full = mantissa | 0x0080_0000;
        (
            0,
            full >> (13 + shift),
            (full >> (12 + shift)) & 1,
            full & ((1u32 << (12 + shift)) - 1) != 0,
        )
    };
    let mut half = exponent | fraction;
    if round == 1 && (sticky || half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// The half's exact float32 value.
fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits & 0x7c00) >> 10) as i32;
    let fraction = (bits & 0x03ff) as u32;
    if exponent == 0 {
        if fraction == 0 {
            return sign * 0.0;
        }
        return sign * fraction as f32 * 2.0f32.powi(-24);
    }
    if exponent == 31 {
        return sign * f32::INFINITY;
    }
    sign * (fraction | 0x400) as f32 * 2.0f32.powi(exponent - 25)
}

fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The exact host model of the kernel's fold.
///
/// The staged operands are the halves the kernel stages: the weight of one
/// nibble is the half nearest `nibble * scale + bias`, and the activation is
/// the half nearest the input. The products are half times half in float32,
/// which is exact. The fold adds the eight products of one eight-input step
/// in ascending input order, and the steps and the chunks in ascending order
/// too, which is the order the simdgroup matrix unit folds in.
fn reference_fold(
    x: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let chunk_inputs = 32;
    let mut out = vec![0.0f32; rows * out_features];
    for row in 0..rows {
        for col in 0..out_features {
            let mut total = 0.0f32;
            for chunk in (0..in_features).step_by(chunk_inputs) {
                let group = chunk / 64;
                let scale = f32::from_bits((scales[col * (in_features / 64) + group] as u32) << 16);
                let bias = f32::from_bits((biases[col * (in_features / 64) + group] as u32) << 16);
                for step in (0..chunk_inputs).step_by(8) {
                    for item in 0..8 {
                        let j = chunk + step + item;
                        let word = packed[col * (in_features / 8) + j / 8];
                        let nibble = ((word >> ((j % 8) * 4)) & 0xF) as f32;
                        let weight = half_value(half_bits(nibble * scale + bias));
                        let activation = half_value(half_bits(x[row * in_features + j]));
                        total += activation * weight;
                    }
                }
            }
            out[row * out_features + col] = total;
        }
    }
    out
}

/// Whether two outputs agree bit for bit.
fn outputs_agree(model: &[f32], device: &[f32]) -> bool {
    model.len() == device.len()
        && model
            .iter()
            .zip(device.iter())
            .all(|(expected, got)| expected.to_bits() == got.to_bits())
}

/// Whether a guarded output buffer's first and last rows still hold the
/// guard.
fn guards_hold(guard_bytes: &[u8], rows: usize, out_features: usize) -> bool {
    let stride = out_features * 4;
    let guards = guard().to_le_bytes();
    guard_bytes[..stride]
        .as_chunks::<4>()
        .0
        .iter()
        .all(|chunk| *chunk == guards)
        && guard_bytes[(rows + 1) * stride..]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|chunk| *chunk == guards)
}

/// The operands of one shape, deterministic in the shape.
struct Operands {
    x: Vec<f32>,
    packed: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
}

fn operands(rows: usize, out_features: usize, in_features: usize, seed: u64) -> Operands {
    let (packed, scales, biases) = weight(out_features, in_features);
    Operands {
        x: values(rows * in_features, seed + rows as u64),
        packed,
        scales,
        biases,
    }
}

/// The direct-lane-load schedule agrees with the exact host model bit for
/// bit, and nothing it writes lands outside the rows the projection owns.
#[test]
fn the_direct_lane_load_schedule_matches_the_host_model_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, out_features, in_features) in SHAPES {
        let ops = operands(rows, out_features, in_features, 23);
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&ops.x))?;
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&ops.packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&ops.scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&ops.biases))?;

        let out =
            device.buffer_from_bytes(&bytes_of_f32(&vec![guard(); (rows + 2) * out_features]))?;
        let out_view = out.f32_rows(1, rows, out_features)?;

        let encoder = device.encode()?;
        let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
        encode_q4_matmul_mma_half(
            &encoder,
            shape,
            &x_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
            &out_view,
        )?;
        encoder.finish()?;

        let model = reference_fold(
            &ops.x,
            &ops.packed,
            &ops.scales,
            &ops.biases,
            rows,
            out_features,
            in_features,
        );
        assert!(
            outputs_agree(&model, &out_view.read_f32()?),
            "the direct-lane-load schedule at {rows}x{out_features}x{in_features} disagrees with \
             the exact host model, so the arithmetic moved"
        );
        let guard_bytes = out.read_bytes();
        assert!(
            guards_hold(&guard_bytes, rows, out_features),
            "the direct-lane-load schedule at {rows}x{out_features}x{in_features} wrote outside \
             the rows the projection owns"
        );
    }
    Ok(())
}

/// The short-column path, driven by a raw dispatch of the kernel, agrees
/// with the exact host model bit for bit and stays inside its rows.
///
/// The grid rounds the output columns up to whole tiles, so a short column
/// tile's surplus columns stage as zero and the store's bounds drop them. A
/// real column's accumulator never sees a staged zero, because zero columns
/// stage into their own staged rows, so the real columns must equal the
/// model bit for bit, exactly as a whole tile's do.
#[test]
fn the_bounded_short_column_tile_matches_the_host_model_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, out_features, in_features) in PARTIAL_SHAPES {
        let ops = operands(rows, out_features, in_features, 41);
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&ops.x))?;
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&ops.packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&ops.scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&ops.biases))?;

        let out =
            device.buffer_from_bytes(&bytes_of_f32(&vec![guard(); (rows + 2) * out_features]))?;
        let out_view = out.f32_rows(1, rows, out_features)?;

        let columns = out_features.div_ceil(Q4_HALF_MMA_OUT_PER_GROUP);
        let row_tiles = rows.div_ceil(Q4_HALF_MMA_ROWS_PER_GROUP);
        let encoder = device.encode()?;
        encoder.bind(0, &x_buffer);
        encoder.bind(1, &packed_buffer);
        encoder.bind(2, &scale_buffer);
        encoder.bind(3, &bias_buffer);
        encoder.bind(4, &out_view);
        encoder.set_u32x4(5, [rows as u32, out_features as u32, in_features as u32, 0]);
        encoder.dispatch_threadgroups(Q4_HALF_MMA_KERNEL, columns, row_tiles, Q4_HALF_MMA_LANES)?;
        encoder.finish()?;

        let model = reference_fold(
            &ops.x,
            &ops.packed,
            &ops.scales,
            &ops.biases,
            rows,
            out_features,
            in_features,
        );
        assert!(
            outputs_agree(&model, &out_view.read_f32()?),
            "the bounded short-column tile at {rows}x{out_features}x{in_features} disagrees with \
             the exact host model, so the column bounds moved the arithmetic"
        );
        let guard_bytes = out.read_bytes();
        assert!(
            guards_hold(&guard_bytes, rows, out_features),
            "the bounded short-column tile at {rows}x{out_features}x{in_features} wrote outside \
             the rows the projection owns"
        );
    }
    Ok(())
}

/// The comparison rejects an answer that is wrong.
///
/// A comparison that no wrong answer can fail proves nothing. One output
/// value with one bit flipped must fail the equality.
#[test]
fn the_bitwise_comparison_rejects_a_wrong_answer() {
    let model = [1.5f32, -2.25, 0.5];
    let mut wrong = model.to_vec();
    wrong[1] = f32::from_bits(wrong[1].to_bits() ^ 1);
    assert!(
        !outputs_agree(&model, &wrong),
        "an output that differs in one bit passed the comparison, so the comparison is not a gate"
    );
}
