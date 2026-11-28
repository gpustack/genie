//! The narrow-column multi-row affine 4-bit matmul's bitwise contract.
//!
//! The decay gates' projections are `rows x 48` against a five-thousand-wide
//! input, and the recurrence reads those products exactly, so the projection
//! keeps exact float32 operands. The scalar kernel that served it gave one
//! lane to each (output row, token) and that lane read the whole activation
//! row alone: at a production prefill the block's activation traffic was the
//! projection width times the activations, and the weight was read once per
//! activation row.
//!
//! `q4_matmul_narrow` stages a threadgroup's activation rows in threadgroup
//! memory and folds every output column against the staged copy. The
//! contract this file pins is **bitwise**: every output element must be the
//! scalar kernel's own fold to the last bit, because the staged activations
//! are copies and the fold is the same expression in the same order. A tile
//! that split a reduction, reordered a column's terms, or rounded a
//! dequantised weight differently breaks the equality, and the equality is
//! the gate.
//!
//! The committed scalar kernel is compared against the frozen `887762b8`
//! library's own scalar kernel as well, so a rebuild that changed the
//! reference cannot pass the narrow kernel against a moved ruler.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

mod common;

use common::RawLibrary;
use metal::nn::{encode_q4_matmul_narrow, Device, GpuError, Q4_NARROW_COLS, Q4_NARROW_ROWS};

/// The frozen `887762b8` library, for the reference-stability check.
const GOLDEN: &[u8] = include_bytes!("fixtures/genie-887762b8.metallib");

/// The kernels the committed side of the comparisons needs.
const KERNELS: &[&str] = &["q4_matmul", "q4_matmul_narrow"];

/// A guard value whose bit pattern no arithmetic of this kernel produces.
fn guard() -> f32 {
    f32::from_bits(0x4cf1_2345)
}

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

/// Whether two buffers agree bit for bit.
fn agree(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len() && left == right
}

/// Whether a guarded buffer's first and last rows still hold the guard.
fn guards_hold(guarded: &[u8], rows: usize, width: usize) -> bool {
    let stride = width * 4;
    let guards = guard().to_le_bytes();
    guarded[..stride]
        .as_chunks::<4>()
        .0
        .iter()
        .all(|chunk| *chunk == guards)
        && guarded[(rows + 1) * stride..]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|chunk| *chunk == guards)
}

/// The shapes the bitwise contract is pinned at.
///
/// The first three are the prefill's own: the `2048 → 1` resident run's
/// 512-row chunks, its ragged 511-row landing, and the `47 → 128` guard's
/// 46-row prefill, all against the decay gates' forty-eight columns over a
/// five-thousand-wide input. The rest are the block's edges: the two-row
/// minimum, a short tail block, the whole-block boundaries, another input
/// width, a one-column projection, an odd output width, and the output width
/// exactly one threadgroup wide.
const SHAPES: [(usize, usize, usize); 11] = [
    (512, 48, 5120),
    (511, 48, 5120),
    (46, 48, 5120),
    (2, 48, 5120),
    (7, 48, 5120),
    (63, 48, 5120),
    (64, 48, 5120),
    (65, 48, 5120),
    (8, 48, 256),
    (2, 1, 64),
    (9, 17, 192),
];

/// The committed narrow kernel and the committed scalar kernel leave the
/// same bits, and nothing either writes lands outside the rows.
#[test]
fn the_narrow_kernel_matches_the_scalar_kernel_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, out_features, in_features) in SHAPES {
        assert!(
            metal::nn::q4_narrow_serves(rows, out_features, in_features),
            "the shape {rows}x{out_features}x{in_features} must take the narrow route, or this \
             pin pins nothing"
        );
        let (packed, scales, biases) = weight(out_features, in_features);
        let x = values(rows * in_features, 23 + rows as u64);
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;

        // The scalar kernel's own dispatch is the reference.
        let expected = device.buffer(rows * out_features * 4)?;
        let scalar_encoder = device.encode()?;
        scalar_encoder.bind(0, &x_buffer);
        scalar_encoder.bind(1, &packed_buffer);
        scalar_encoder.bind(2, &scale_buffer);
        scalar_encoder.bind(3, &bias_buffer);
        scalar_encoder.bind(4, &expected);
        scalar_encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
        scalar_encoder.dispatch("q4_matmul", out_features, rows, 1)?;
        scalar_encoder.finish()?;

        // The narrow kernel writes into a guarded view of its own buffer.
        let guarded = vec![guard(); (rows + 2) * out_features];
        let out = device.buffer_from_bytes(&bytes_of_f32(&guarded))?;
        let out_view = out.f32_rows(1, rows, out_features)?;
        let encoder = device.encode()?;
        encode_q4_matmul_narrow(
            &encoder,
            rows,
            out_features,
            in_features,
            [
                &x_buffer,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &out_view,
            ],
        )?;
        encoder.finish()?;

        assert_eq!(
            expected.read_bytes(),
            out_view.read_bytes(),
            "the narrow kernel at {rows}x{out_features}x{in_features} differs in a bit from the \
             scalar kernel's own fold, so the staged fold moved the arithmetic"
        );
        let actual = out.read_bytes();
        assert!(
            guards_hold(&actual, rows, out_features),
            "the narrow kernel at {rows}x{out_features}x{in_features} wrote outside the rows the \
             projection owns"
        );
        assert!(
            expected.read_f32()?.iter().all(|value| value.is_finite()),
            "the scalar reference at {rows}x{out_features}x{in_features} produced a non-finite \
             value, so the operands are bad and the pin proves nothing"
        );
    }
    Ok(())
}

/// The committed scalar kernel is still the frozen library's own, bit for
/// bit, and the narrow kernel matches that frozen fold too.
///
/// The scalar kernel is the ruler every narrow output is measured against,
/// so a rebuild that changed the scalar kernel's arithmetic would let the
/// narrow kernel and the ruler drift together. Both are compared against the
/// frozen `887762b8` library's scalar kernel here, at one shape, so the
/// ruler's own stability is on the record.
#[test]
fn the_scalar_ruler_is_still_the_frozen_librarys_own() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let golden = RawLibrary::open(GOLDEN, "q4_matmul");
    let (rows, out_features, in_features) = (8usize, 48, 256);
    let (packed, scales, biases) = weight(out_features, in_features);
    let x = values(rows * in_features, 31);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;

    let committed_scalar = device.buffer(rows * out_features * 4)?;
    let encoder = device.encode()?;
    encoder.bind(0, &x_buffer);
    encoder.bind(1, &packed_buffer);
    encoder.bind(2, &scale_buffer);
    encoder.bind(3, &bias_buffer);
    encoder.bind(4, &committed_scalar);
    encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch("q4_matmul", out_features, rows, 1)?;
    encoder.finish()?;

    let committed_narrow = device.buffer(rows * out_features * 4)?;
    let encoder = device.encode()?;
    encode_q4_matmul_narrow(
        &encoder,
        rows,
        out_features,
        in_features,
        [
            &x_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
            &committed_narrow,
        ],
    )?;
    encoder.finish()?;

    // The frozen dispatch shares the committed buffers and writes into its
    // own output.
    let frozen_scalar = device.buffer(rows * out_features * 4)?;
    let frozen_time = golden.dispatch_threadgroups(
        &[
            (&x_buffer, 0),
            (&packed_buffer, 0),
            (&scale_buffer, 0),
            (&bias_buffer, 0),
            (&frozen_scalar, 0),
        ],
        &[(
            5,
            u32x3_bytes([rows as u32, out_features as u32, in_features as u32]),
        )],
        // The frozen dispatch covers the output in whole sixty-four-lane
        // threadgroups, the way the classic dispatch does with its group
        // width; the kernel's own bounds drop the surplus lanes.
        out_features.div_ceil(64),
        rows,
        64,
    );
    assert!(
        frozen_time.0 > 0.0,
        "the frozen dispatch reported no GPU time, so it did not run"
    );

    let frozen = frozen_scalar.read_bytes();
    let scalar = committed_scalar.read_bytes();
    let narrow = committed_narrow.read_bytes();
    assert!(
        agree(&frozen, &scalar),
        "the committed scalar kernel differs in a bit from the frozen library's, so the ruler \
         this file measures with has moved"
    );
    assert!(
        agree(&frozen, &narrow),
        "the narrow kernel differs in a bit from the frozen library's scalar fold, so the \
         staged fold moved the arithmetic"
    );
    Ok(())
}

/// The narrow kernel is quicker than the scalar kernel at the production
/// shape.
///
/// The kernel exists because the scalar kernel's lane read the whole
/// activation row alone: the staging turns the block's activation traffic
/// from the projection width times the activations into the activations
/// themselves, and the weight's traffic from once per row into once per
/// block of four. This pin holds the kernel to that on the running device,
/// with the GPU's own timestamps for the answer.
#[test]
fn the_narrow_kernel_speeds_the_narrow_prefill_up() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let (rows, out_features, in_features) = (512usize, 48, 5120);
    let (packed, scales, biases) = weight(out_features, in_features);
    let x = values(rows * in_features, 37);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;

    let mut scalar_times = Vec::new();
    let mut narrow_times = Vec::new();
    for rep in 0..21 {
        let scalar_out = device.buffer(rows * out_features * 4)?;
        let scalar_encoder = device.encode()?;
        scalar_encoder.bind(0, &x_buffer);
        scalar_encoder.bind(1, &packed_buffer);
        scalar_encoder.bind(2, &scale_buffer);
        scalar_encoder.bind(3, &bias_buffer);
        scalar_encoder.bind(4, &scalar_out);
        scalar_encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
        scalar_encoder.dispatch("q4_matmul", out_features, rows, 1)?;
        let scalar_time = scalar_encoder.finish_timed()?;

        let narrow_out = device.buffer(rows * out_features * 4)?;
        let narrow_encoder = device.encode()?;
        encode_q4_matmul_narrow(
            &narrow_encoder,
            rows,
            out_features,
            in_features,
            [
                &x_buffer,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &narrow_out,
            ],
        )?;
        let narrow_time = narrow_encoder.finish_timed()?;

        // The first rep warms both pipelines; the rest measure.
        if rep > 0 {
            scalar_times.push(scalar_time.gpu_end_seconds - scalar_time.gpu_start_seconds);
            narrow_times.push(narrow_time.gpu_end_seconds - narrow_time.gpu_start_seconds);
        }
    }

    let scalar = median(&scalar_times);
    let narrow = median(&narrow_times);
    println!(
        "q4_matmul_narrow prefill, {rows} rows: scalar {:.3} ms, narrow {:.3} ms, speedup \
         {:.2}x",
        scalar * 1e3,
        narrow * 1e3,
        scalar / narrow
    );
    assert!(
        narrow < scalar / 5.0,
        "the narrow kernel took {:.3} ms against the scalar kernel's {:.3} ms, which is not the \
         speedup the staging pays for",
        narrow * 1e3,
        scalar * 1e3
    );
    Ok(())
}

/// The route serves exactly the shapes the kernel can fold.
#[test]
fn the_route_serves_the_shapes_the_kernel_can() {
    // A single row keeps the scalar kernel.
    assert!(!metal::nn::q4_narrow_serves(1, 48, 5120));
    // The production shape takes it.
    assert!(metal::nn::q4_narrow_serves(2, 48, 5120));
    assert!(metal::nn::q4_narrow_serves(512, 48, 5120));
    // An output width wider than one threadgroup does not.
    assert!(!metal::nn::q4_narrow_serves(8, Q4_NARROW_COLS + 1, 5120));
    assert!(metal::nn::q4_narrow_serves(8, Q4_NARROW_COLS, 5120));
    // A width that does not group into sixty-fours does not: the staged
    // columns would run past the row.
    assert!(!metal::nn::q4_narrow_serves(8, 48, 66));
    // Nothing is served by a zero dimension.
    assert!(!metal::nn::q4_narrow_serves(0, 48, 5120));
    assert!(!metal::nn::q4_narrow_serves(8, 0, 5120));
    // The block the grid folds is the constant both sides carry, and the
    // threadgroup's halves are the reason the rows ride two to a simdgroup.
    assert_eq!(Q4_NARROW_ROWS, 8);
    assert_eq!(metal::nn::Q4_NARROW_THREADS, 128);
}

/// The little-endian bytes of one `uint3` argument slot.
fn u32x3_bytes(value: [u32; 3]) -> Vec<u8> {
    value.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The median of a sample of seconds.
fn median(times: &[f64]) -> f64 {
    let mut times = times.to_vec();
    times.sort_by(|a, b| a.partial_cmp(b).expect("the GPU times are numbers"));
    times[times.len() / 2]
}
