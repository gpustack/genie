//! Norm tensors are bfloat16, one axis long. There are two widths:
//!
//! * **Per-row norms** carry `[hidden_size]` bfloat16, one row per token
//!   dimension. These are the layer's `input_layernorm` and
//!   `post_attention_layernorm`, plus the two whole-model norms (`hidden_norm`
//!   for the capture context, `norm` for the final output).
//! * **Per-head norms** carry `[head_dim]` bfloat16, one per attention head.
//!   These are the layer's `q_norm` and `k_norm` (Qwen3-style RMS on the
//!   query and key activations, computed head-by-head rather than row-wide).
//!
//! The configuration declares `hidden_size` (real checkpoint: 5120) and
//! `head_dim` is derived from the projection widths (`query_dim /
//! query_heads`, real checkpoint: 4096 / 32 = 128). The 2-D path the
//! projections ride refuses anything but a `[out, in]` shape, so the plan
//! must carry norm tensors through a path that recognises a 1-D shape, and
//! a norm whose length disagrees with the geometry must be refused at parse
//! time rather than at upload time with `[usize::MAX, usize::MAX]` as the
//! wanted value.
//!
//! Tests pin both kinds of contract:
//!
//! * Real-config-shaped norms (per-row: `[hidden_size]`, per-head:
//!   `[head_dim]`) let `Drafter::open` build the geometry with
//!   `hidden == hidden_size`.
//! * A norm of the wrong length — `[hidden_size]` where `[head_dim]` is
//!   wanted, or `[head_dim]` where `[hidden_size]` is wanted — is refused
//!   before any device is touched.
//!
//! All run without a GPU. One test reads the same fixture through
//! `Ledger::build` and pins that the ledger reports the per-row and per-head
//! shapes, because the geometry build and the upload path both consume them
//! from there.

mod support;

use support::{write_checkpoint, write_config, TempDir, Tensor};

use dflash2::Drafter;

/// Per-row norms (length `[hidden_size]`).
const PER_ROW_NORMS: [&str; 4] = [
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "hidden_norm.weight",
    "norm.weight",
];

/// Per-head norms (length `[head_dim]`).
const PER_HEAD_NORMS: [&str; 2] = [
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.k_norm.weight",
];

/// The retained-module list the fixtures share, transcribed from the real
/// configuration so the producer's own quantisation decisions are honoured.
const RETAINED: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "fc",
    "candidate_selector.hidden_projection",
    ".attention_conv.kernel_projection",
    ".mlp_conv.kernel_projection",
];

/// The compiled kernel split the projection widths imply.
const QUERY_DIM: usize = 4096;
const KV_DIM: usize = 1024;
const NUM_QUERY_HEADS: usize = 32;
const HEAD_DIM: usize = QUERY_DIM / NUM_QUERY_HEADS;

/// Build a directory holding a single-layer drafter. `hidden_size` is the
/// geometry's width; `row_norm_len` overrides the per-row norms' length and
/// `head_norm_len` overrides the per-head norms' length, so a test can
/// introduce exactly one disagreement (e.g. per-row norms at `[hidden_size]`
/// and per-head norms at `[hidden_size]`) and know nothing else moved.
#[allow(clippy::too_many_arguments)]
fn write_drafter(dir: &TempDir, hidden_size: usize, row_norm_len: usize, head_norm_len: usize) {
    write_config(
        dir.path(),
        8,   // block_size
        16,  // conv_group_size
        2,   // conv_kernel_size
        256, // selector_rank
        16,  // selector_top_k
        &[5, 19, 33, 47, 61],
        hidden_size,
        17408, // intermediate_size
        1,     // num_hidden_layers — single-layer keeps `attention_split`'s loop small
        64,
        128, // block_edge
        &RETAINED,
    );
    let mut tensors = vec![
        // q_proj / k_proj are the projections `attention_split` reads; their
        // widths imply `head_dim = query_dim / query_heads`.
        Tensor::filled(
            "layers.0.self_attn.q_proj.weight",
            "BF16",
            &[QUERY_DIM, hidden_size],
            0x00,
        ),
        Tensor::filled(
            "layers.0.self_attn.k_proj.weight",
            "BF16",
            &[KV_DIM, hidden_size],
            0x00,
        ),
        // Capture projection: 5 captured layers at `hidden_size` each.
        Tensor::filled("fc.weight", "BF16", &[512, 5 * hidden_size], 0x00),
    ];
    // Per-row norms: `[hidden_size]` by contract; the test may write a
    // different length to introduce one disagreement.
    for name in PER_ROW_NORMS {
        tensors.push(Tensor::filled(name, "BF16", &[row_norm_len], 0x00));
    }
    // Per-head norms: `[head_dim]` by contract; the test may write a
    // different length to introduce one disagreement.
    for name in PER_HEAD_NORMS {
        tensors.push(Tensor::filled(name, "BF16", &[head_norm_len], 0x00));
    }
    write_checkpoint(dir.path(), &tensors);
}

#[test]
fn drafter_open_with_real_config_norm_shapes_succeeds() {
    let dir = TempDir::new("norm-shape-real");
    write_drafter(&dir, 5120, 5120, HEAD_DIM);
    let drafter = Drafter::open(dir.path())
        .expect("a real-config-shaped drafter with per-row [hidden] and per-head [head_dim] norms must open");
    assert_eq!(
        drafter.geometry().hidden,
        5120,
        "real-config hidden_size=5120 must produce geometry.hidden=5120, not a MAX sentinel"
    );
}

#[test]
fn drafter_open_with_a_per_row_norm_tensor_of_the_wrong_length_is_refused() {
    let dir = TempDir::new("norm-shape-wrong-row");
    // hidden_size = 5120, but per-row norms written at 2560. The per-head
    // norms are still correct. A fix that does not separately validate the
    // per-row length would accept this fixture.
    write_drafter(&dir, 5120, 2560, HEAD_DIM);
    let error = Drafter::open(dir.path())
        .expect_err("a per-row norm whose length is not `hidden_size` must be refused");
    let message = error.to_string();
    assert!(
        message.contains("norm") || message.contains("Norm"),
        "the refusal must name the failing class — got: {message}"
    );
}

#[test]
fn drafter_open_with_a_per_head_norm_tensor_of_the_wrong_length_is_refused() {
    let dir = TempDir::new("norm-shape-wrong-head");
    // Per-head norms at `[hidden_size]` is wrong: they should be
    // `[head_dim] = [128]`. A fix that lumps per-head norms in with per-row
    // ones would accept this fixture; the contract is that `q_norm` and
    // `k_norm` carry `[head_dim]`.
    write_drafter(&dir, 5120, 5120, 5120);
    let error = Drafter::open(dir.path())
        .expect_err("a per-head norm whose length is not `head_dim` must be refused");
    let message = error.to_string();
    assert!(
        message.contains("norm") || message.contains("Norm"),
        "the refusal must name the failing class — got: {message}"
    );
}

#[test]
fn the_ledger_records_the_one_dimensional_shape_of_each_norm_tensor() {
    let dir = TempDir::new("norm-ledger");
    write_drafter(&dir, 5120, 5120, HEAD_DIM);
    let header =
        dflash2::Header::read(&dir.path().join("model.safetensors")).expect("the header parses");
    let config =
        dflash2::config::read(&dir.path().join("config.json")).expect("the configuration loads");
    let ledger = dflash2::Ledger::build(&header, &config).expect("every tensor is claimed");
    for name in PER_ROW_NORMS {
        let entry = ledger
            .tensor(name)
            .unwrap_or_else(|| panic!("the ledger should hold {name}"));
        assert_eq!(
            entry.shape,
            vec![5120_usize],
            "{name} is per-row 1-D [hidden_size]; the ledger must report that shape"
        );
    }
    for name in PER_HEAD_NORMS {
        let entry = ledger
            .tensor(name)
            .unwrap_or_else(|| panic!("the ledger should hold {name}"));
        assert_eq!(
            entry.shape,
            vec![HEAD_DIM],
            "{name} is per-head 1-D [head_dim]; the ledger must report that shape"
        );
    }
}
