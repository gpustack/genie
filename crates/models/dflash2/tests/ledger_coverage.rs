//! The ledger claims every header tensor, pairs every quantized weight with
//! exactly one scale of the grid its shape implies, and refuses any range that
//! disagrees with the header or with another range.
//!
//! Every fixture is tiny and synthetic. Nothing here reads a real checkpoint's
//! payload.

mod support;

use support::{
    quantized, scale_name, write_checkpoint, write_config, write_declared, Declared, TempDir,
};

use dflash2::config::read;
use dflash2::ledger::{Consumer, Dtype, Header, Ledger, LedgerError};
use dflash2::DflashConfig;

/// The retained-module list the fixtures share: the producer kept the query and
/// key projections, the capture projection and the selector projection out of
/// quantization, and excluded both convolution projections by dotted suffix.
const RETAINED: [&str; 6] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "fc",
    "candidate_selector.hidden_projection",
    ".attention_conv.kernel_projection",
];

fn config(dir: &TempDir, block_edge: usize) -> DflashConfig {
    let path = write_config(
        dir.path(),
        8,   // block_size
        16,  // conv_group_size
        2,   // conv_kernel_size
        256, // selector_rank
        16,  // selector_top_k
        &[5, 19, 33, 47, 61],
        5120,  // hidden_size
        17408, // intermediate_size
        5,     // num_hidden_layers
        64,    // num_target_layers
        block_edge,
        &RETAINED,
    );
    read(&path).expect("the fixture configuration loads")
}

/// A consistent drafter-shaped checkpoint: two quantized linears with their
/// scales, two retained projections, the capture projection, a convolution base
/// kernel and its dynamic projection, both codebooks, and two norms.
fn valid_tensors(edge: usize) -> Vec<support::Tensor> {
    let mut tensors = Vec::new();
    tensors.extend(quantized(
        "layers.0.mlp.gate_proj.weight",
        &[256, 512],
        edge,
        0x38,
        0x00,
    ));
    tensors.extend(quantized(
        "layers.0.mlp.down_proj.weight",
        &[512, 256],
        edge,
        0x38,
        0x00,
    ));
    tensors.extend(quantized(
        "layers.0.self_attn.o_proj.weight",
        &[128, 256],
        edge,
        0x38,
        0x00,
    ));
    tensors.extend(quantized(
        "layers.1.mlp.gate_proj.weight",
        &[256, 512],
        edge,
        0x38,
        0x00,
    ));
    tensors.extend(quantized(
        "layers.1.mlp.down_proj.weight",
        &[512, 256],
        edge,
        0x38,
        0x00,
    ));
    tensors.extend(quantized(
        "layers.1.self_attn.o_proj.weight",
        &[128, 256],
        edge,
        0x38,
        0x00,
    ));
    // Retained, so bfloat16 by configuration.
    tensors.push(support::Tensor::filled(
        "layers.0.self_attn.q_proj.weight",
        "BF16",
        &[256, 512],
        0x00,
    ));
    tensors.push(support::Tensor::filled(
        "layers.0.self_attn.k_proj.weight",
        "BF16",
        &[128, 512],
        0x00,
    ));
    tensors.push(support::Tensor::filled(
        "fc.weight",
        "BF16",
        &[512, 25600],
        0x00,
    ));
    tensors.push(support::Tensor::filled(
        "candidate_selector.hidden_projection.weight",
        "BF16",
        &[256, 512],
        0x00,
    ));
    tensors.push(support::Tensor::filled(
        "layers.0.attention_conv.base_kernel",
        "BF16",
        &[2, 2, 512],
        0x00,
    ));
    tensors.push(support::Tensor::filled(
        "layers.0.attention_conv.kernel_projection.weight",
        "BF16",
        &[1280, 512],
        0x00,
    ));
    // The codebooks are shrunk here so the fixture keeps the real checkpoint's
    // relationship: the bfloat16 capture projection is the largest single
    // tensor, well above every quantized line.
    tensors.push(support::Tensor::filled(
        "candidate_selector.predecessor_codebook",
        "BF16",
        &[64, 256],
        0x00,
    ));
    tensors.push(support::Tensor::filled(
        "candidate_selector.successor_codebook",
        "BF16",
        &[64, 256],
        0x00,
    ));
    tensors.push(support::Tensor::filled("norm.weight", "BF16", &[512], 0x00));
    tensors
}

#[test]
fn a_consistent_checkpoint_builds_a_covered_ledger() {
    let dir = TempDir::new("ledger-ok");
    let cfg = config(&dir, 128);
    let written = write_checkpoint(dir.path(), &valid_tensors(128));
    let header = Header::read(&written.path).expect("the header parses");
    let ledger = Ledger::build(&header, &cfg).expect("every tensor is claimed");

    assert_eq!(ledger.entries().len(), header.tensors.len());
    assert_eq!(ledger.payload_bytes(), written.payload_bytes);
    assert_eq!(
        ledger.resident_weight_bytes(),
        written.payload_bytes,
        "every byte of the payload belongs to exactly one tensor"
    );
}

#[test]
fn each_tensor_is_classified_by_its_stored_representation() {
    let dir = TempDir::new("ledger-classify");
    let cfg = config(&dir, 128);
    let written = write_checkpoint(dir.path(), &valid_tensors(128));
    let header = Header::read(&written.path).expect("the header parses");
    let ledger = Ledger::build(&header, &cfg).expect("every tensor is claimed");

    let quantized_entry = ledger
        .tensor("layers.0.mlp.gate_proj.weight")
        .expect("the quantized weight is in the ledger");
    assert_eq!(quantized_entry.dtype, Dtype::F8E4M3);
    assert_eq!(quantized_entry.consumer, Consumer::Fp8Blockwise);
    assert_eq!(quantized_entry.scale_grid, Some(vec![2, 4]));
    assert_eq!(
        quantized_entry.scale_name.as_deref(),
        Some(scale_name("layers.0.mlp.gate_proj.weight").as_str()),
        "the pairing is derived from the name, not from a list"
    );

    let retained_entry = ledger
        .tensor("fc.weight")
        .expect("the retained projection is in the ledger");
    assert_eq!(retained_entry.dtype, Dtype::Bf16);
    assert_eq!(retained_entry.consumer, Consumer::Bf16);
    assert_eq!(retained_entry.scale_grid, None);
    assert_eq!(retained_entry.scale_name, None);
}

#[test]
fn a_sibling_checkpoint_whose_shapes_do_not_divide_the_block_still_loads() {
    let dir = TempDir::new("ledger-nondiv");
    // A 130-wide edge under a 128 block leaves a partial trailing tile.
    let cfg = config(&dir, 128);
    let written = write_checkpoint(dir.path(), &valid_tensors(128));
    let header = Header::read(&written.path).expect("the header parses");
    assert!(Ledger::build(&header, &cfg).is_ok());

    let short = TempDir::new("ledger-short");
    let cfg = config(&short, 128);
    let mut tensors = quantized("layers.0.mlp.gate_proj.weight", &[130, 65], 128, 0x38, 0x00);
    tensors.push(support::Tensor::filled(
        "fc.weight",
        "BF16",
        &[65, 640],
        0x00,
    ));
    let written = write_checkpoint(short.path(), &tensors);
    let header = Header::read(&written.path).expect("the header parses");

    let ledger = Ledger::build(&header, &cfg).expect("a short edge is not refused");
    let entry = ledger
        .tensor("layers.0.mlp.gate_proj.weight")
        .expect("the quantized weight is in the ledger");
    assert_eq!(
        entry.scale_grid,
        Some(vec![2, 1]),
        "a short edge still gets a whole trailing tile"
    );
}

#[test]
fn the_largest_tensor_is_the_one_staging_must_hold() {
    let dir = TempDir::new("ledger-largest");
    let cfg = config(&dir, 128);
    let written = write_checkpoint(dir.path(), &valid_tensors(128));
    let header = Header::read(&written.path).expect("the header parses");
    let ledger = Ledger::build(&header, &cfg).expect("every tensor is claimed");

    // The capture projection is bfloat16 and far larger than any quantized
    // linear, which is why staging cannot be sized from the FP8 tensors alone.
    let largest = ledger.largest_tensor().expect("there are tensors");
    assert_eq!(largest.name, "fc.weight");
    assert_eq!(largest.length, 512 * 25600 * 2);
    let largest_fp8 = ledger
        .entries()
        .iter()
        .filter(|entry| entry.dtype == Dtype::F8E4M3)
        .map(|entry| entry.length)
        .max()
        .expect("there are quantized tensors");
    assert!(
        largest.length > largest_fp8,
        "staging is bounded by the bfloat16 projection, not by a quantized one"
    );
}

#[test]
fn a_tensor_can_be_read_back_within_its_own_range() {
    let dir = TempDir::new("ledger-read");
    let cfg = config(&dir, 128);
    let written = write_checkpoint(dir.path(), &valid_tensors(128));
    let header = Header::read(&written.path).expect("the header parses");
    let ledger = Ledger::build(&header, &cfg).expect("every tensor is claimed");

    let bytes = ledger
        .read_tensor(&written.path, "fc.weight")
        .expect("the tensor is read");
    assert_eq!(bytes.len(), 512 * 25600 * 2);

    assert!(matches!(
        ledger.read_tensor(&written.path, "not_a_tensor"),
        Err(LedgerError::UnknownTensor { .. })
    ));
}

#[test]
fn a_quantized_weight_without_its_scale_is_refused() {
    let dir = TempDir::new("ledger-missing-scale");
    let cfg = config(&dir, 128);
    let tensors = vec![support::Tensor::filled(
        "layers.0.mlp.gate_proj.weight",
        "F8_E4M3",
        &[256, 512],
        0x38,
    )];
    let written = write_checkpoint(dir.path(), &tensors);
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::MissingScale { name, scale }) => {
            assert_eq!(name, "layers.0.mlp.gate_proj.weight");
            assert_eq!(scale, "layers.0.mlp.gate_proj.weight_scale_inv");
        }
        other => panic!("a missing scale is refused, got {other:?}"),
    }
}

#[test]
fn a_scale_nothing_claims_is_refused() {
    let dir = TempDir::new("ledger-orphan-scale");
    let cfg = config(&dir, 128);
    let tensors = vec![
        support::Tensor::filled("fc.weight", "BF16", &[512, 640], 0x00),
        support::Tensor::filled("fc.weight_scale_inv", "F32", &[4, 5], 0x00),
    ];
    let written = write_checkpoint(dir.path(), &tensors);
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::OrphanScale { name }) => assert_eq!(name, "fc.weight_scale_inv"),
        other => panic!("an orphan scale is refused, got {other:?}"),
    }
}

#[test]
fn a_scale_whose_grid_does_not_match_the_block_is_refused() {
    let dir = TempDir::new("ledger-grid");
    let cfg = config(&dir, 128);
    // The weight is [256, 512], which under a 128 block needs a [2, 4] scale.
    let tensors = vec![
        support::Tensor::filled(
            "layers.0.mlp.gate_proj.weight",
            "F8_E4M3",
            &[256, 512],
            0x38,
        ),
        support::Tensor::filled(
            "layers.0.mlp.gate_proj.weight_scale_inv",
            "F32",
            &[2, 8],
            0x00,
        ),
    ];
    let written = write_checkpoint(dir.path(), &tensors);
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::WrongGrid {
            want, found, block, ..
        }) => {
            assert_eq!(
                want,
                vec![2, 4],
                "the message cites the block from the config"
            );
            assert_eq!(found, vec![2, 8]);
            assert_eq!(block, [128, 128]);
        }
        other => panic!("a wrong-grid scale is refused, got {other:?}"),
    }
}

#[test]
fn a_wrong_block_size_in_the_configuration_is_refused_against_the_header() {
    let dir = TempDir::new("ledger-block-mismatch");
    // The checkpoint was written against a 64 block, but the configuration says
    // 128, so the scales it carries no longer tile the weights.
    let cfg = config(&dir, 128);
    let written = write_checkpoint(dir.path(), &valid_tensors(64));
    let header = Header::read(&written.path).expect("the header parses");

    assert!(
        matches!(
            Ledger::build(&header, &cfg),
            Err(LedgerError::WrongGrid { .. })
        ),
        "a configuration whose block disagrees with the checkpoint is refused"
    );
}

#[test]
fn a_retained_module_that_arrived_quantized_is_refused() {
    let dir = TempDir::new("ledger-retained-quantized");
    let cfg = config(&dir, 128);
    let tensors = quantized("fc.weight", &[512, 640], 128, 0x38, 0x00);
    let written = write_checkpoint(dir.path(), &tensors);
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::RetainedTensorQuantized { name }) => assert_eq!(name, "fc.weight"),
        other => panic!("a retained tensor that is quantized is refused, got {other:?}"),
    }
}

#[test]
fn a_scale_carried_in_the_wrong_element_type_is_refused() {
    let dir = TempDir::new("ledger-scale-dtype");
    let cfg = config(&dir, 128);
    let tensors = vec![
        support::Tensor::filled(
            "layers.0.mlp.gate_proj.weight",
            "F8_E4M3",
            &[256, 512],
            0x38,
        ),
        support::Tensor::filled(
            "layers.0.mlp.gate_proj.weight_scale_inv",
            "BF16",
            &[2, 4],
            0x00,
        ),
    ];
    let written = write_checkpoint(dir.path(), &tensors);
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::ScaleDtype { name, found }) => {
            assert_eq!(name, "layers.0.mlp.gate_proj.weight_scale_inv");
            assert_eq!(found, Dtype::Bf16);
        }
        other => panic!("a scale in the wrong element type is refused, got {other:?}"),
    }
}

#[test]
fn an_ordinary_weight_in_an_unexpected_element_type_is_refused() {
    let dir = TempDir::new("ledger-ordinary-dtype");
    let cfg = config(&dir, 128);
    // A float32 ordinary weight is neither a quantized weight nor bfloat16, and
    // it is not named as a scale, so nothing would claim it.
    let tensors = vec![support::Tensor::filled(
        "layers.0.mlp.something",
        "F32",
        &[4],
        0x00,
    )];
    let written = write_checkpoint(dir.path(), &tensors);
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::UnexpectedDtype { name, found }) => {
            assert_eq!(name, "layers.0.mlp.something");
            assert_eq!(found, Dtype::F32);
        }
        other => panic!("an unexpected element type is refused, got {other:?}"),
    }
}

#[test]
fn an_element_type_this_crate_cannot_read_is_refused_by_name() {
    let dir = TempDir::new("ledger-unknown-dtype");
    // No configuration is written: this fault is refused by the header reader
    // before any geometry is consulted.
    let written = write_declared(
        dir.path(),
        &[Declared::new(
            "layers.0.mlp.gate_proj.weight",
            "F8_E5M2",
            &[4, 4],
            0,
            4,
        )],
    );
    // An element type this crate cannot read is refused at the header level too.
    match Header::read(&written.path) {
        Err(LedgerError::UnknownDtype { name, found }) => {
            assert_eq!(name, "layers.0.mlp.gate_proj.weight");
            assert_eq!(found, "F8_E5M2");
        }
        other => panic!("an unreadable element type is refused, got {other:?}"),
    }
}

#[test]
fn a_declared_length_that_disagrees_with_its_shape_is_refused() {
    let dir = TempDir::new("ledger-length");
    let cfg = config(&dir, 128);
    // [256, 512] of E4M3 needs 131072 bytes; declare 100.
    let written = write_declared(
        dir.path(),
        &[Declared::new(
            "layers.0.mlp.gate_proj.weight",
            "F8_E4M3",
            &[256, 512],
            0,
            100,
        )],
    );
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::LengthDisagreement {
            name,
            declared,
            expected,
        }) => {
            assert_eq!(name, "layers.0.mlp.gate_proj.weight");
            assert_eq!(declared, 100);
            assert_eq!(expected, 256 * 512);
        }
        other => panic!("a length that disagrees with its shape is refused, got {other:?}"),
    }
}

#[test]
fn an_element_count_that_overflows_is_refused_rather_than_wrapping() {
    let dir = TempDir::new("ledger-overflow");
    let cfg = config(&dir, 128);
    // Two edges whose product overflows a 64-bit count must be refused, not
    // silently wrapped to a small number that would pass a bounds check.
    let written = write_declared(
        dir.path(),
        &[Declared::new("fc.weight", "BF16", &[usize::MAX, 4], 0, 8)],
    );
    let header = Header::read(&written.path).expect("the header parses");

    assert!(
        matches!(
            Ledger::build(&header, &cfg),
            Err(LedgerError::ShapeOverflow { .. })
        ),
        "an overflowing element count is refused"
    );
}

#[test]
fn two_tensors_claiming_the_same_bytes_are_refused() {
    let dir = TempDir::new("ledger-overlap");
    let cfg = config(&dir, 128);
    // fc.weight occupies [0, 1024) and norm.weight needs 1024 bytes of its own
    // but is declared from 512, so the two ranges share [512, 1024).
    let written = write_declared(
        dir.path(),
        &[
            Declared::new("fc.weight", "BF16", &[512, 1], 0, 1024),
            Declared::new("norm.weight", "BF16", &[256, 2], 512, 1536),
        ],
    );
    let header = Header::read(&written.path).expect("the header parses");

    match Ledger::build(&header, &cfg) {
        Err(LedgerError::OverlappingRanges { first, second }) => {
            assert_eq!(first, "fc.weight");
            assert_eq!(second, "norm.weight");
        }
        other => panic!("overlapping ranges are refused, got {other:?}"),
    }
}

#[test]
fn a_range_that_ends_before_it_starts_is_refused() {
    let dir = TempDir::new("ledger-reversed");
    // No configuration is written: this fault is refused by the header reader
    // before any geometry is consulted.
    let written = write_declared(
        dir.path(),
        &[Declared::new("fc.weight", "BF16", &[512, 1], 1024, 0)],
    );
    // A range that ends before it starts is malformed at the header level, so
    // it is refused before any ledger is built.
    assert!(matches!(
        Header::read(&written.path),
        Err(LedgerError::ReversedRange { .. })
    ));
}

#[test]
fn a_header_length_over_the_cap_is_refused_before_any_allocation() {
    let dir = TempDir::new("ledger-cap");
    let path = dir.path().join("model.safetensors");
    // Declare a header far larger than this crate will read, and supply no
    // header bytes at all: the cap must stop it before the read.
    std::fs::write(&path, u64::MAX.to_le_bytes()).expect("the stub is written");

    match Header::read(&path) {
        Err(LedgerError::HeaderTooLarge { declared }) => assert_eq!(declared, u64::MAX),
        other => panic!("an oversized header is refused, got {other:?}"),
    }
}

#[test]
fn a_header_that_is_not_json_is_refused() {
    let dir = TempDir::new("ledger-malformed");
    let path = dir.path().join("model.safetensors");
    let junk = b"this is not a header";
    let mut file: Vec<u8> = Vec::new();
    file.extend_from_slice(&(junk.len() as u64).to_le_bytes());
    file.extend_from_slice(junk);
    file.extend_from_slice(b"\0\0\0\0");
    std::fs::write(&path, file).expect("the stub is written");

    assert!(matches!(
        Header::read(&path),
        Err(LedgerError::MalformedHeader { .. })
    ));
}
