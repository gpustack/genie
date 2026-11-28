//! The negative controls the first code review asked for.
//!
//! Three Low findings, each with the refusal it exists for, and each fed an
//! input that must produce that refusal rather than something else:
//!
//! * A zero quantization block edge must be refused on both axes before the
//!   tiling division that would divide by zero.
//! * A zero `conv_group_size` must be refused by naming that field, not by
//!   reporting the `hidden_size` that failed the divisibility check it feeds.
//! * A checkpoint whose file is not exactly as long as its header declares must
//!   be refused before any payload byte is read, in both directions.
//!
//! Everything here builds its own tiny fixture. No test in this file opens a
//! real checkpoint's payload, and none touches a device.

mod support;

use support::{grid, quantized, scale_name, write_checkpoint, write_config_value, Tensor};

use dflash2::config::ConfigError;
use dflash2::ledger::{Header, Ledger, LedgerError};
use dflash2::quant::Fp8Block;
use dflash2::quant::QuantError;
use dflash2::Drafter;
use serde_json::json;

/// A weight the block reader accepts, so the refusal under test is the only
/// thing that can be wrong with the call.
fn accepted() -> (Vec<u8>, Vec<f32>, usize, usize, [usize; 2], usize) {
    let rows = 4;
    let columns = 8;
    let block = [2, 2];
    let scale_columns = grid(&[rows, columns], block[1])[1];
    let data = vec![0x38u8; rows * columns];
    let scales = vec![1.0f32; grid(&[rows, columns], block[0])[0] * scale_columns];
    (data, scales, rows, columns, block, scale_columns)
}

#[test]
fn a_zero_block_edge_is_refused_on_the_row_axis() {
    let (data, scales, rows, columns, mut block, scale_columns) = accepted();
    block[0] = 0;
    let error = Fp8Block::new(&data, &scales, rows, columns, block, scale_columns)
        .expect_err("a zero row block edge must be refused");
    assert!(
        matches!(error, QuantError::ZeroBlockEdge { field } if field.ends_with("[0]")),
        "the refusal must name the row axis: got {error:?}"
    );
}

#[test]
fn a_zero_block_edge_is_refused_on_the_column_axis() {
    let (data, scales, rows, columns, mut block, scale_columns) = accepted();
    block[1] = 0;
    let error = Fp8Block::new(&data, &scales, rows, columns, block, scale_columns)
        .expect_err("a zero column block edge must be refused");
    assert!(
        matches!(error, QuantError::ZeroBlockEdge { field } if field.ends_with("[1]")),
        "the refusal must name the column axis: got {error:?}"
    );
}

#[test]
fn a_partial_trailing_tile_is_still_accepted() {
    // The zero-edge refusal must not have been bought by tightening the shape
    // rules: a row count that is not a whole number of block rows still has a
    // valid trailing tile and must keep working.
    let rows = 5;
    let columns = 8;
    let block = [2, 2];
    let scale_columns = grid(&[rows, columns], block[1])[1];
    let data = vec![0x38u8; rows * columns];
    let scales = vec![1.0f32; grid(&[rows, columns], block[0])[0] * scale_columns];
    assert!(
        Fp8Block::new(&data, &scales, rows, columns, block, scale_columns).is_ok(),
        "five rows over a block of two leaves a partial tile that is legal"
    );
}

#[test]
fn a_zero_conv_group_size_names_that_field() {
    let dir = support::TempDir::new("w2-conv-group");
    let mut value = support::default_config_value();
    value["dflash_config"]["conv_group_size"] = json!(0);
    write_config_value(dir.path(), &value);
    let error = dflash2::config::read(&dir.path().join("config.json"))
        .expect_err("a zero conv_group_size must be refused");
    assert!(
        matches!(
            error,
            ConfigError::Invalid { field, .. } if field == "conv_group_size"
        ),
        "the refusal must name conv_group_size, not hidden_size: got {error:?}"
    );
}

#[test]
fn a_zero_conv_kernel_size_names_that_field() {
    let dir = support::TempDir::new("w2-conv-kernel");
    let mut value = support::default_config_value();
    value["dflash_config"]["conv_kernel_size"] = json!(0);
    write_config_value(dir.path(), &value);
    let error = dflash2::config::read(&dir.path().join("config.json"))
        .expect_err("a zero conv_kernel_size must be refused");
    assert!(
        matches!(
            error,
            ConfigError::Invalid { field, .. } if field == "conv_kernel_size"
        ),
        "the refusal must name conv_kernel_size: got {error:?}"
    );
}

/// A tiny checkpoint that a drafter can be opened against.
///
/// One quantized linear with its scale, sized so the fixture stays a few hundred
/// bytes and nothing here reads a real payload.
fn tiny_checkpoint(dir: &std::path::Path) -> std::path::PathBuf {
    let shape = [4, 8];
    let mut value = support::default_config_value();
    // Keep the capture projection's width a whole number of captured layers so
    // the configuration check is not what fails here.
    // A whole number of conv groups, so the configuration parses and the only
    // thing under test is the file length.
    value["hidden_size"] = json!(16);
    value["intermediate_size"] = json!(16);
    value["num_hidden_layers"] = json!(1);
    write_config_value(dir, &value);
    // The scale grid is built with the same block edge the configuration
    // declares, so the ledger's own grid check passes and the file length is
    // the only thing under test. A `[4, 8]` weight over a `[128, 128]` block is
    // also a legal partial tile, which is worth being true here.
    let tensors = quantized(
        "layers.0.mlp.up_proj",
        &shape,
        support::default_config_value()["quantization_config"]["weight_block_size"][0]
            .as_u64()
            .expect("the block edge is a number") as usize,
        0x38,
        0x00,
    );
    write_checkpoint(dir, &tensors).path
}

#[test]
fn a_checkpoint_whose_file_matches_its_header_is_accepted() {
    let dir = support::TempDir::new("m1-exact");
    let path = tiny_checkpoint(dir.path());
    let header = Header::read(&path).expect("the header parses");
    let config = dflash2::config::read(&dir.path().join("config.json")).expect("the config parses");
    let ledger = Ledger::build(&header, &config).expect("the ledger builds");
    assert!(
        ledger.verify_file_size(&path, header.header_bytes).is_ok(),
        "a file that is exactly as long as its header declares must pass"
    );
}

#[test]
fn a_truncated_checkpoint_is_refused_with_both_lengths() {
    let dir = support::TempDir::new("m1-truncated");
    let path = tiny_checkpoint(dir.path());
    let original = std::fs::metadata(&path).expect("the fixture exists").len();
    assert!(
        original > 9,
        "the premise of this case is a file to truncate"
    );

    // Drop the last byte so the payload is one short of what the header says.
    let bytes = std::fs::read(&path).expect("the fixture reads");
    let truncated = &bytes[..bytes.len() - 1];
    use std::io::Write;
    let mut file = std::fs::File::create(&path).expect("the fixture rewrites");
    file.write_all(truncated).expect("the fixture truncates");
    file.flush().expect("the fixture flushes");
    drop(file);

    let header = Header::read(&path).expect("the header still parses");
    let config = dflash2::config::read(&dir.path().join("config.json")).expect("the config parses");
    let ledger = Ledger::build(&header, &config).expect("the ledger builds");
    let error = ledger
        .verify_file_size(&path, header.header_bytes)
        .expect_err("a payload one byte short must be refused");
    match error {
        LedgerError::FileSizeMismatch {
            expected, found, ..
        } => {
            assert_eq!(found, original - 1, "the refusal names what the file is");
            assert_eq!(expected, original, "the refusal names what the header says");
        }
        other => panic!("expected a file size mismatch, got {other:?}"),
    }
}

#[test]
fn a_checkpoint_with_trailing_bytes_is_refused() {
    let dir = support::TempDir::new("m1-extra");
    let path = tiny_checkpoint(dir.path());
    let original = std::fs::metadata(&path).expect("the fixture exists").len();

    let mut bytes = std::fs::read(&path).expect("the fixture reads");
    bytes.extend_from_slice(b"trailing");
    std::fs::write(&path, &bytes).expect("the fixture grows");

    let header = Header::read(&path).expect("the header still parses");
    let config = dflash2::config::read(&dir.path().join("config.json")).expect("the config parses");
    let ledger = Ledger::build(&header, &config).expect("the ledger builds");
    let error = ledger
        .verify_file_size(&path, header.header_bytes)
        .expect_err("a file longer than its header declares must be refused");
    match error {
        LedgerError::FileSizeMismatch {
            expected, found, ..
        } => {
            assert_eq!(expected, original, "the header is unchanged");
            assert_eq!(found, original + 8, "the file grew by the trailing bytes");
        }
        other => panic!("expected a file size mismatch, got {other:?}"),
    }
}

#[test]
fn a_drafter_refuses_a_truncated_checkpoint_before_it_loads_anything() {
    // The check runs inside `open`, so a caller cannot reach an upload with a
    // checkpoint whose payload does not exist. This is the property M1 asked
    // for, and it is only observable through the public constructor.
    let dir = support::TempDir::new("m1-open");
    let path = tiny_checkpoint(dir.path());
    let bytes = std::fs::read(&path).expect("the fixture reads");
    std::fs::write(&path, &bytes[..bytes.len() - 2]).expect("the fixture truncates");

    let error = Drafter::open(dir.path()).expect_err("a truncated checkpoint must be refused");
    assert!(
        matches!(
            error,
            dflash2::DrafterError::Ledger(LedgerError::FileSizeMismatch { .. })
        ),
        "the refusal must come from the file length check: got {error:?}"
    );
}

#[test]
fn a_header_parsed_from_bytes_alone_does_not_claim_the_file_was_checked() {
    // `from_bytes` has no file behind it, so it must not report a length check
    // it could not have made. It accepts a header region; the file check is a
    // separate call on the ledger that does have the path.
    let dir = support::TempDir::new("m1-bytes-only");
    let path = tiny_checkpoint(dir.path());
    let bytes = std::fs::read(&path).expect("the fixture reads");
    let header_len =
        u64::from_le_bytes(bytes[..8].try_into().expect("an eight byte prefix")) as usize;
    let header = Header::from_bytes(&bytes[8..8 + header_len]).expect("the header parses");
    assert!(!header.tensors.is_empty());
    assert!(
        header.header_bytes > 0,
        "the header still reports its own length"
    );
    // The scale-name pairing is what T1's ledger proves, and it needs no file.
    let config = dflash2::config::read(&dir.path().join("config.json")).expect("the config parses");
    let ledger = Ledger::build(&header, &config).expect("the ledger builds from a header region");
    assert!(
        ledger
            .tensor(&scale_name("layers.0.mlp.up_proj.weight"))
            .is_some(),
        "a header region is enough to pair a weight with its scale"
    );
    // The helper this file imports but does not otherwise call.
    let _ = Tensor::filled("x", "BF16", &[1], 0);
}
