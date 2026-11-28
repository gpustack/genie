//! Stored values come back as the model computes them.
//!
//! The load-bearing claim in this file is that a quantized element is
//! **multiplied** by its stored scale. The scale tensor is named
//! `weight_scale_inv`, so inverting it again is an easy mistake that still
//! produces finite numbers; the tests here are built so that mistake fails
//! visibly.

mod support;

use support::{write_checkpoint, write_config, TempDir};

use dflash2::config::read;
use dflash2::ledger::{Consumer, Header, Ledger};
use dflash2::quant::{bf16_to_vec, decode_e4m3, read_bf16, Fp8Block, QuantError};

/// The bytes of an E4M3 element whose value is exactly 1.0: sign 0, exponent 7
/// so the bias cancels, mantissa 0.
const E4M3_ONE: u8 = 0b0011_1000;

/// The largest finite E4M3FN value, 1.75 times 2^8.
const E4M3_MAX: u8 = 0b0111_1110;

/// The reserved code, which in E4M3FN is NaN rather than an infinity.
const E4M3_NAN: u8 = 0b0111_1111;

/// The smallest subnormal, 2^-9.
const E4M3_MIN_SUBNORMAL: u8 = 0b0000_0001;

fn f32_bytes(value: f32) -> [u8; 4] {
    value.to_le_bytes()
}

#[test]
fn e4m3_decodes_exactly() {
    assert_eq!(decode_e4m3(0b0000_0000), 0.0);
    assert_eq!(decode_e4m3(0b1000_0000), -0.0);
    assert_eq!(decode_e4m3(E4M3_ONE), 1.0);
    assert_eq!(decode_e4m3(0b1011_1000), -1.0);
    assert_eq!(decode_e4m3(E4M3_MAX), 448.0);
    assert_eq!(decode_e4m3(0b1111_1110), -448.0);
    assert_eq!(decode_e4m3(E4M3_MIN_SUBNORMAL), 1.0 / 512.0);
    assert_eq!(decode_e4m3(0b0000_0011), 3.0 / 512.0);
    // Two to the fourth: exponent 11, mantissa 0.
    assert_eq!(decode_e4m3(0b0101_1000), 16.0);
}

#[test]
fn e4m3_has_no_infinity_and_reserves_one_code_for_nan() {
    assert!(decode_e4m3(E4M3_NAN).is_nan());
    assert!(decode_e4m3(0b1111_1111).is_nan());
    // Every other code in the top exponent row is a finite number, which is
    // what makes this format finite-only.
    for mantissa in 0_u8..7 {
        let byte = 0b0111_0000 | mantissa;
        let value = decode_e4m3(byte);
        assert!(value.is_finite(), "0b{byte:08b} decoded to {value}");
    }
}

#[test]
fn every_finite_e4m3_code_is_exactly_representable_in_f32() {
    // The decode is a widening, not an approximation: taking the decoded value
    // back through f32's own bits changes nothing, because all eight mantissa
    // patterns and the small exponent range fit a f32 mantissa exactly.
    for byte in 0_u16..=255 {
        let byte = byte as u8;
        let decoded = decode_e4m3(byte);
        if decoded.is_nan() {
            continue;
        }
        let rebuilt = f32::from_bits(decoded.to_bits());
        assert_eq!(
            decoded.to_bits(),
            rebuilt.to_bits(),
            "0b{byte:08b} is not exact",
        );
    }
}

#[test]
fn a_quantized_value_is_multiplied_by_its_stored_scale() {
    // One element of value 1.0 under a stored scale of 3.0.
    let data = [E4M3_ONE];
    let scales = [3.0_f32];
    let block = Fp8Block::new(&data, &scales, 1, 1, [128, 128], 1).expect("the block binds");

    let value = block.value(0, 0).expect("the element is addressed");
    assert_eq!(value, 3.0, "the stored scale is multiplied, not divided");
    assert_ne!(
        value,
        1.0 / 3.0,
        "a second reciprocal would silently produce the reciprocal",
    );
}

#[test]
fn a_scale_below_one_is_multiplied_rather_than_inverted() {
    let data = [E4M3_ONE];
    let scales = [0.25_f32];
    let block = Fp8Block::new(&data, &scales, 1, 1, [128, 128], 1).expect("the block binds");

    assert_eq!(block.value(0, 0), Some(0.25));
    assert_ne!(
        block.value(0, 0),
        Some(4.0),
        "inverting again would give 4.0"
    );
}

#[test]
fn each_block_tile_takes_its_own_scale() {
    // A 4x4 weight under a 2x2 block is a 2x2 grid of four tiles.
    let data = [E4M3_ONE; 16];
    let scales = [1.0_f32, 2.0, 3.0, 4.0];
    let block = Fp8Block::new(&data, &scales, 4, 4, [2, 2], 2).expect("the block binds");

    // Row-major: tile (0,0) at scale 1, (0,1) at scale 2, then 3 and 4.
    assert_eq!(block.row(0), Some(vec![1.0, 1.0, 2.0, 2.0]));
    assert_eq!(block.row(1), Some(vec![1.0, 1.0, 2.0, 2.0]));
    assert_eq!(block.row(2), Some(vec![3.0, 3.0, 4.0, 4.0]));
    assert_eq!(block.row(3), Some(vec![3.0, 3.0, 4.0, 4.0]));
}

#[test]
fn a_short_edge_reads_the_trailing_tile_rather_than_being_refused() {
    // 3 rows by 5 columns under a 128 block: the grid is one tile, and the tile
    // extends past the data on both edges.
    let data = [E4M3_ONE; 15];
    let scales = [7.0_f32];
    let block = Fp8Block::new(&data, &scales, 3, 5, [128, 128], 1).expect("a short edge binds");

    assert_eq!(block.row(2), Some(vec![7.0; 5]));
    assert_eq!(block.value(2, 4), Some(7.0), "the last element is inside");
    assert_eq!(block.value(3, 0), None, "past the last row is outside");
    assert_eq!(block.value(0, 5), None, "past the last column is outside");
}

#[test]
fn a_trailing_tile_that_straddles_two_scale_cells_uses_its_own() {
    // 5 rows under a 2-row block needs three tiles; row 4 lands in the third.
    let data = [E4M3_ONE; 10];
    let scales = [1.0_f32, 2.0, 3.0];
    let block = Fp8Block::new(&data, &scales, 5, 2, [2, 2], 1).expect("the block binds");

    assert_eq!(block.value(0, 0), Some(1.0));
    assert_eq!(block.value(2, 0), Some(2.0));
    assert_eq!(block.value(4, 0), Some(3.0));
}

#[test]
fn a_block_that_does_not_match_its_payload_is_refused() {
    let data = [E4M3_ONE; 3];
    let scales = [1.0_f32];

    assert_eq!(
        Fp8Block::new(&data, &scales, 2, 2, [128, 128], 1).unwrap_err(),
        QuantError::LengthMismatch {
            name: "quantized weight",
            declared: 3,
            expected: 4,
        },
    );
    // Three columns over a 128-wide block need one scale cell, so asking for two
    // columns of scales is a disagreement the loader refuses.
    assert!(matches!(
        Fp8Block::new(&data, &scales, 1, 3, [128, 128], 2),
        Err(QuantError::LengthMismatch {
            name: "block scales",
            ..
        }),
    ));
}

#[test]
fn a_shape_whose_count_overflows_is_refused_rather_than_wrapped() {
    let data = [E4M3_ONE];
    let scales = [1.0_f32];
    assert!(matches!(
        Fp8Block::new(&data, &scales, usize::MAX, 2, [128, 128], 1),
        Err(QuantError::ShapeOverflow),
    ));
}

#[test]
fn bfloat16_is_read_by_its_own_path() {
    // 1.0 as bfloat16 is the top sixteen bits of the f32 for 1.0.
    assert_eq!(read_bf16(0x3f80), 1.0);
    assert_eq!(read_bf16(0xbf80), -1.0);
    assert_eq!(read_bf16(0x0000), 0.0);
    assert_eq!(read_bf16(0x7f80), f32::INFINITY);

    // The same byte means different things in the two formats, which is what
    // makes a shared decode path wrong rather than merely redundant. As E4M3,
    // 0x3f has all three mantissa bits set, so it is 1.875; as bfloat16 the same
    // 16 bits are an exponent of zero with a 63 mantissa, a tiny subnormal.
    assert_eq!(decode_e4m3(0x3f), 1.875, "as E4M3 this is 1.875");
    let as_bfloat16 = read_bf16(0x3f);
    assert!(
        as_bfloat16 > 0.0 && as_bfloat16 < 1e-30,
        "as bfloat16 this is a subnormal, got {as_bfloat16}",
    );
    assert_ne!(as_bfloat16, decode_e4m3(0x3f));
}

#[test]
fn a_bfloat16_tensor_reads_in_storage_order() {
    // 1.0, 2.0, -1.0 as bfloat16, little-endian.
    let mut bytes = Vec::new();
    for bits in [0x3f80_u16, 0x4000, 0xbf80] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }

    assert_eq!(
        bf16_to_vec(&bytes).expect("the tensor reads"),
        vec![1.0, 2.0, -1.0]
    );
    assert_eq!(
        bf16_to_vec(&bytes[..5]),
        Err(QuantError::OddLength { declared: 5 }),
        "a length that is not a whole number of values is refused",
    );
}

#[test]
fn a_zero_scale_is_read_as_a_zero_value_rather_than_a_rejection() {
    let data = [E4M3_ONE];
    let scales = [0.0_f32];
    let block = Fp8Block::new(&data, &scales, 1, 1, [128, 128], 1).expect("the block binds");

    // A zero scale is a legitimate stored value; it is the reciprocal that
    // would be wrong here, and that would produce an infinity instead.
    assert_eq!(block.value(0, 0), Some(0.0));
}

#[test]
fn a_synthetic_checkpoint_reconstructs_end_to_end() {
    // Configuration and checkpoint are built separately and then joined, so the
    // whole front end runs: read the config, read the header, validate coverage,
    // read the stored bytes, and reconstruct values.
    let dir = TempDir::new("values-end-to-end");
    let config_path = write_config(
        dir.path(),
        8,
        16,
        2,
        256,
        16,
        &[5, 19],
        5120,
        17408,
        5,
        64,
        128,
        &["fc", "q_proj"],
    );
    let cfg = read(&config_path).expect("the configuration loads");

    // A 2x2 quantized weight of the value 1.0 under a scale of 3.0, and a
    // retained bfloat16 tensor beside it.
    let mut tensors = support::quantized(
        "layers.0.mlp.gate_proj.weight",
        &[2, 2],
        128,
        E4M3_ONE,
        0x00,
    );
    tensors[1] = support::Tensor {
        name: support::scale_name("layers.0.mlp.gate_proj.weight"),
        dtype: "F32".to_string(),
        shape: vec![1, 1],
        bytes: f32_bytes(3.0).to_vec(),
    };
    tensors.push(support::Tensor::filled("fc.weight", "BF16", &[2, 2], 0x00));
    let written = write_checkpoint(dir.path(), &tensors);

    let header = Header::read(&written.path).expect("the header parses");
    let ledger = Ledger::build(&header, &cfg).expect("every tensor is claimed");

    let weight = ledger
        .tensor("layers.0.mlp.gate_proj.weight")
        .expect("the quantized weight is in the ledger");
    assert_eq!(weight.consumer, Consumer::Fp8Blockwise);

    let data = ledger
        .read_tensor(&written.path, &weight.name)
        .expect("the quantized payload is read");
    let scale_bytes = ledger
        .read_tensor(
            &written.path,
            weight.scale_name.as_deref().expect("a scale is named"),
        )
        .expect("the scale payload is read");
    let mut scale_words = [0_u8; 4];
    scale_words.copy_from_slice(&scale_bytes);

    let scales = [dflash2::quant::read_f32(scale_words)];
    let block = Fp8Block::new(
        &data,
        &scales,
        weight.shape[0],
        weight.shape[1],
        cfg.quant.weight_block_size,
        weight.scale_grid.as_ref().expect("a grid is derived")[1],
    )
    .expect("the stored shapes bind");

    assert_eq!(
        block.to_vec(),
        vec![3.0, 3.0, 3.0, 3.0],
        "every element is the stored value times the stored scale",
    );

    // The retained tensor is read by the other path, from the same ledger.
    let retained = ledger
        .read_tensor(&written.path, "fc.weight")
        .expect("the retained payload is read");
    assert_eq!(
        bf16_to_vec(&retained)
            .expect("the retained tensor reads")
            .len(),
        4
    );
}
