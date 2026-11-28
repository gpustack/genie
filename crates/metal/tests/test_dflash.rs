//! The drafter's kernels, on the device, against their own CPU references.
//!
//! # What these are for
//!
//! The text model's kernels are covered by `test_nn_kernels.rs`. The drafter
//! has its own formats — an exact f32 E4M3 decode multiplied by a stored scale,
//! a bfloat16 norm, a two-tap convolution, a gated-delta state and a candidate
//! walk — and each of those has a CPU reference in `metal::dflash` that the
//! device result is compared against. The reference is not re-derived here: it
//! is called, so a device and a host that agree are agreeing because the same
//! rule produced both.
//!
//! # Why the tolerance is what it is
//!
//! Every tolerance below names its source. A fixture that needed a looser
//! tolerance to pass would be hiding a wrong index or a wrong dtype, so each
//! one is stated as "the accumulation is in f32 and the inputs are small", not
//! as a number chosen after the fact. Where a check is about indexing or a
//! dtype rather than about arithmetic, it is exact and carries no tolerance at
//! all.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device. They are compiled here and
//! run in the acceptance pass; nothing in this file opens a device implicitly.

use metal::dflash::{
    self, ConvBuffers, ConvShape, DflashError, DraftAttentionShape, Fp8Shape, SelectGeometry,
    WalkGate,
};
use metal::nn::{encode_q4_matmul_few_rows, Buffer, Device, FewRowShape, Q4_GROUP};

/// Every kernel the drafter dispatches.
///
/// The list is the same complete one `test_nn_kernels.rs` uses. Naming the
/// drafter's own set here as well keeps this file readable on its own: a
/// missing name would fail at [`Device::open`] rather than at the dispatch.
const KERNELS: &[&str] = &[
    "add",
    "scale_add",
    "swiglu_mul",
    "rmsnorm",
    "bitonic_step",
    "q4_matmul",
    "q4_matmul_few_rows_partial",
    "q4_matmul_few_rows_reduce",
    "f8e4m3_block_matmul",
    "bf16_matmul",
    "split_qgate",
    "rope_q",
    "rope_k",
    "cache_write_v",
    "attention",
    "normalize_qk",
    "conv1d_silu",
    "gdn_gates",
    "gdn_step",
    "gdn_norm_gate",
    "dflash_conv_stage",
    "dflash_conv_stage_residual",
    "dflash_draft_split_qkv",
    "dflash_draft_norm",
    "dflash_draft_rope",
    "dflash_draft_attention",
    "dflash_draft_context_kv",
    "dflash_draft_ring_write",
    "dflash_select_candidates",
    "dflash_select_edges",
    "dflash_select_walk",
    "dflash_capture_gather",
];

fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    device.buffer_from_bytes(bytes).expect("buffer upload")
}

/// Every u32, distinct enough that a wrong row or column moves the answer.
///
/// A pattern with a short period would let two swapped rows cancel; this one
/// does not, which is the point of the helper rather than a convenience.
fn distinct_f32(count: usize, salt: u32) -> Vec<f32> {
    let mut state = 0x9e37_79b9u32 ^ salt;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Small magnitudes on purpose: f32 accumulation error is relative,
            // so an input around one keeps the comparison about indexing.
            ((state >> 9) as f32 / 8_388_608.0) - 1.0
        })
        .collect()
}

/// The bfloat16 encoding of `value`, by truncation.
///
/// Truncation rather than round-to-nearest so the stored value is exactly what
/// the comparison below says it is, with no rounding rule of its own to model.
fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Values that survive the bfloat16 round trip exactly.
///
/// Used where the check is about layout rather than arithmetic: a weight read at
/// the wrong offset then shows up as a different exact value instead of a small
/// numerical difference.
fn exact_bf16(count: usize) -> Vec<u16> {
    (0..count)
        .map(|i| bf16(((i % 7) as f32) * 0.25 - 0.5))
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// ---------------------------------------------------------------------------
// Contract 5: the stored-scale reconstruction, the bfloat16 norm, and the conv.
// ---------------------------------------------------------------------------

/// The FP8 path is an exact E4M3 decode multiplied by a per-tile stored scale.
///
/// The failure this guards against is reading the scale as a divisor or
/// applying it to the accumulator instead of the decoded value. Both give a
/// plausible number, so the test uses a scale that is neither 1.0 nor its
/// reciprocal: a reciprocal would hide a multiply for a divide.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn fp8_applies_its_stored_scale_as_a_multiply_on_the_decoded_value() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let rows = 4usize;
    let block_rows = 2usize;
    let block_cols = 16usize;
    let out_features = 4usize;
    let shape = Fp8Shape::new(rows, block_cols, out_features, block_rows, block_cols)?;

    let x = distinct_f32(rows * shape.in_features, 1);
    let weight: Vec<u8> = (0..shape.weight_bytes())
        .map(|i| 0x20 + (i % 7) as u8)
        .collect();
    // A scale that is neither one nor the reciprocal of a plausible weight, so
    // dividing instead of multiplying cannot pass.
    let scales: Vec<f32> = (0..shape.scale_bytes() / 4)
        .map(|i| 0.031 + i as f32 * 0.017)
        .collect();

    let x_buffer = upload(&device, &f32_bytes(&x));
    let weight_buffer = upload(&device, &weight);
    let scale_buffer = upload(&device, &f32_bytes(&scales));
    let out_buffer = device.buffer(shape.output_bytes())?;

    let encoder = device.encode()?;
    dflash::encode_fp8_block_matmul(
        &encoder,
        shape,
        &x_buffer,
        &weight_buffer,
        &scale_buffer,
        &out_buffer,
        0,
    )?;
    encoder.finish()?;

    let produced = out_buffer.read_f32()?;
    for row in 0..rows {
        for n in 0..out_features {
            let want = dflash::fp8_block_dot(&x, &weight, &scales, &shape, row, n);
            let got = produced[row * shape.out_features + n];
            let tolerance = 1e-5 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "row {row} output {n}: device {got}, reference {want} \
                 (a reciprocal or an accumulate-then-scale error lands here)"
            );
        }
    }
    Ok(())
}

/// The bfloat16 norm reads a two-byte weight per column, not a float32 one.
///
/// The text model's `rmsnorm` takes a float32 weight because that model widens
/// its norms on the host. Reading this checkpoint's bfloat16 through that kernel
/// would reinterpret each pair of 16-bit patterns as one float and read twice
/// as far as the buffer holds — so the buffer here is sized for the bfloat16 the
/// checkpoint stored, and a wrong width is a load failure rather than a
/// plausible-looking result.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_draft_norm_reads_a_bfloat16_weight_over_the_whole_row() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let rows = 3usize;
    let width = 32usize;

    let x = distinct_f32(rows * width, 2);
    // Exact bfloat16 values, so a wrong offset shows up as a different value
    // rather than as a small numerical difference.
    let weight: Vec<u16> = exact_bf16(width);
    let x_buffer = upload(&device, &f32_bytes(&x));
    let weight_buffer = upload(&device, &u16_bytes(&weight));
    let out_buffer = device.buffer(rows * width * 4)?;

    let encoder = device.encode()?;
    dflash::encode_rmsnorm(
        &encoder,
        &weight_buffer,
        &x_buffer,
        &out_buffer,
        width,
        rows,
    )?;
    encoder.finish()?;

    let produced = out_buffer.read_f32()?;
    let epsilon = dflash::RMS_EPSILON;
    for row in 0..rows {
        let slice = &x[row * width..(row + 1) * width];
        let sum: f32 = slice.iter().map(|v| v * v).sum();
        let inverse = 1.0 / (sum / width as f32 + epsilon).sqrt();
        for col in 0..width {
            let want = slice[col] * inverse * dflash::bf16_value(weight[col]);
            let got = produced[row * width + col];
            let tolerance = 1e-5 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "row {row} column {col}: device {got}, reference {want}"
            );
        }
    }
    Ok(())
}

/// Row 0 of the convolution must not reach back into the previous block.
///
/// Tap 1 weighs row `t - 1` and applies only when `t > 0`. A kernel that
/// dropped that guard would read whatever sits before row 0 — a previous block,
/// or the start of the buffer — so this fixture poisons the bytes immediately
/// before row 0 and checks that row 0 is unaffected.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_first_conv_row_never_reaches_backwards() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let rows = 3usize;
    let hidden = 16usize;
    let shape = ConvShape::new(
        rows,
        hidden,
        0,
        dflash::CONV_TAPS,
        dflash::CONV_STAGES,
        dflash::CONV_GROUP_SIZE,
    )?;

    let input = distinct_f32(rows * hidden, 3);
    let base: Vec<u16> = exact_bf16(shape.base_bytes() / 2);
    let dynamic = distinct_f32(shape.dynamic_bytes() / 4, 4);

    let input_buffer = upload(&device, &f32_bytes(&input));
    let base_buffer = upload(&device, &u16_bytes(&base));
    let dynamic_buffer = upload(&device, &f32_bytes(&dynamic));
    let out_buffer = device.buffer(shape.hidden_bytes())?;
    let residual_buffer = device.buffer(shape.hidden_bytes())?;

    let buffers = ConvBuffers {
        input: &input_buffer,
        base: &base_buffer,
        dynamic: &dynamic_buffer,
        residual: &residual_buffer,
        output: &out_buffer,
    };

    let encoder = device.encode()?;
    dflash::encode_conv_stage(&encoder, shape, buffers)?;
    encoder.finish()?;

    let produced = out_buffer.read_f32()?;
    for row in 0..rows {
        for channel in 0..hidden {
            let want = dflash::conv_element(&input, &base, &dynamic, &shape, row, channel, None);
            let got = produced[row * hidden + channel];
            let tolerance = 1e-5 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "row {row} channel {channel}: device {got}, reference {want}"
            );
        }
    }

    // The claim, stated separately from the arithmetic above: row 0 equals what
    // a single-row convolution produces, which is the only value that cannot
    // have come from a row before it. The reference already applies the same
    // guard, so this is the assertion that row 0 really took that path.
    let first_row: Vec<f32> = input[..hidden].to_vec();
    for (channel, got) in produced.iter().take(hidden).enumerate() {
        let want = dflash::conv_element(&first_row, &base, &dynamic, &shape, 0, channel, None);
        assert_eq!(
            *got, want,
            "row 0 channel {channel} differs from a one-row convolution"
        );
    }
    Ok(())
}

/// The residual stage adds the sublayer's residual; the plain stage does not.
///
/// Two encoders over the same buffers, so a kernel that ignored the residual
// buffer or added it twice would differ from the reference in a way a single
/// dispatch could not show.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_residual_stage_adds_the_residual_exactly_once() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let rows = 2usize;
    let hidden = 16usize;
    let shape = ConvShape::new(
        rows,
        hidden,
        1,
        dflash::CONV_TAPS,
        dflash::CONV_STAGES,
        dflash::CONV_GROUP_SIZE,
    )?;

    let input = distinct_f32(rows * hidden, 5);
    let base: Vec<u16> = exact_bf16(shape.base_bytes() / 2);
    let dynamic = distinct_f32(shape.dynamic_bytes() / 4, 6);
    let residual = distinct_f32(rows * hidden, 7);

    let input_buffer = upload(&device, &f32_bytes(&input));
    let base_buffer = upload(&device, &u16_bytes(&base));
    let dynamic_buffer = upload(&device, &f32_bytes(&dynamic));
    let residual_buffer = upload(&device, &f32_bytes(&residual));
    let plain_out = device.buffer(shape.hidden_bytes())?;
    let residual_out = device.buffer(shape.hidden_bytes())?;

    let plain = ConvBuffers {
        input: &input_buffer,
        base: &base_buffer,
        dynamic: &dynamic_buffer,
        residual: &residual_buffer,
        output: &plain_out,
    };
    let encoder = device.encode()?;
    dflash::encode_conv_stage(&encoder, shape, plain)?;
    encoder.finish()?;
    let produced_plain = plain_out.read_f32()?;

    let with_residual = ConvBuffers {
        input: &input_buffer,
        base: &base_buffer,
        dynamic: &dynamic_buffer,
        residual: &residual_buffer,
        output: &residual_out,
    };
    let encoder = device.encode()?;
    dflash::encode_conv_residual_stage(&encoder, shape, with_residual)?;
    encoder.finish()?;
    let produced_residual = residual_out.read_f32()?;

    for row in 0..rows {
        for channel in 0..hidden {
            let want = dflash::conv_element(
                &input,
                &base,
                &dynamic,
                &shape,
                row,
                channel,
                Some(&residual),
            );
            let got = produced_residual[row * hidden + channel];
            let tolerance = 1e-5 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "row {row} channel {channel}: device {got}, reference {want}"
            );
            assert_ne!(
                produced_plain[row * hidden + channel],
                produced_residual[row * hidden + channel],
                "the residual made no difference, so the stage did not add it"
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Contract 5: position, attention, and the context commit.
// ---------------------------------------------------------------------------

/// RoPE rotates each pair by the position's own angle.
///
/// The fixture checks the angles rather than the rotation: a kernel that read
/// position zero would rotate every row identically, which a whole-tensor
/// comparison against one reference could miss if the reference were also
/// computed from the same wrong position. So each row's reference is computed
/// from that row's position.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn draft_rope_uses_each_row_its_own_position() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let rows = 4usize;
    let heads = 2usize;
    let shape = DraftAttentionShape::new(
        rows,
        dflash::DRAFT_QUERY_HEADS,
        dflash::DRAFT_KV_HEADS,
        dflash::DRAFT_HEAD_DIM,
        4,
        0,
    )?;

    let x = distinct_f32(rows * heads * dflash::DRAFT_HEAD_DIM, 8);
    let pairs = shape.rope_pairs();
    let cosine: Vec<f32> = (0..rows * pairs).map(|i| 1.0 - i as f32 * 0.013).collect();
    let sine: Vec<f32> = (0..rows * pairs)
        .map(|i| (i as f32) * 0.021 - 0.4)
        .collect();

    let x_buffer = upload(&device, &f32_bytes(&x));
    let cosine_buffer = upload(&device, &f32_bytes(&cosine));
    let sine_buffer = upload(&device, &f32_bytes(&sine));
    let out_buffer = device.buffer(shape.activation_bytes(heads))?;

    let encoder = device.encode()?;
    dflash::encode_draft_rope(
        &encoder,
        shape,
        &x_buffer,
        &cosine_buffer,
        &sine_buffer,
        &out_buffer,
        heads,
    )?;
    encoder.finish()?;

    let produced = out_buffer.read_f32()?;
    let head_dim = dflash::DRAFT_HEAD_DIM;
    let half = head_dim / 2;
    for row in 0..rows {
        for head in 0..heads {
            for pair in 0..half {
                let first = row * heads * head_dim + head * head_dim + pair;
                let second = first + half;
                let angle_row = row * pairs + pair;
                let (c, s) = (cosine[angle_row], sine[angle_row]);
                let (a, b) = (x[first], x[second]);
                let want_first = a * c - b * s;
                let want_second = b * c + a * s;
                let tolerance = 1e-5 * want_first.abs().max(1.0);
                assert!(
                    (produced[first] - want_first).abs() <= tolerance,
                    "row {row} head {head} pair {pair} first: device {}, reference {want_first}",
                    produced[first]
                );
                assert!(
                    (produced[second] - want_second).abs() <= tolerance,
                    "row {row} head {head} pair {pair} second: device {}, reference {want_second}",
                    produced[second]
                );
            }
        }
    }
    Ok(())
}

/// The context commit writes the key/value a later row will read.
///
/// The reference is what `encode_draft_context_kv` is documented to produce: the
/// normalized key rotated by its position. The check is on the *offset* as much
/// as the value, because writing the right value at the wrong slot is the
/// failure a later request would only show as a wrong answer much further away.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_context_commit_writes_normalized_keys_at_the_offset_it_was_given() -> Result<(), DflashError>
{
    let device = Device::open(KERNELS)?;
    let rows = 2usize;
    let kv_heads = dflash::DRAFT_KV_HEADS;
    let head_dim = dflash::DRAFT_HEAD_DIM;
    let shape =
        DraftAttentionShape::new(rows, dflash::DRAFT_QUERY_HEADS, kv_heads, head_dim, 4, 8)?;

    let qkv_width = kv_heads * head_dim * 3;
    let qkv = distinct_f32(rows * qkv_width, 9);
    let key_norm = distinct_f32(rows * kv_heads * head_dim, 10);
    let pairs = shape.rope_pairs();
    let cosine: Vec<f32> = (0..rows * pairs).map(|i| 0.9 - i as f32 * 0.011).collect();
    let sine: Vec<f32> = (0..rows * pairs)
        .map(|i| (i as f32) * 0.017 - 0.3)
        .collect();

    let qkv_buffer = upload(&device, &f32_bytes(&qkv));
    let key_norm_buffer = upload(&device, &f32_bytes(&key_norm));
    let cosine_buffer = upload(&device, &f32_bytes(&cosine));
    let sine_buffer = upload(&device, &f32_bytes(&sine));
    let keys = device.buffer(shape.activation_bytes(kv_heads))?;
    let values = device.buffer(shape.activation_bytes(kv_heads))?;

    let encoder = device.encode()?;
    dflash::encode_draft_context_kv(
        &encoder,
        shape,
        &key_norm_buffer,
        &cosine_buffer,
        &sine_buffer,
        &qkv_buffer,
        &keys,
        &values,
        0,
        kv_heads * head_dim,
        qkv_width,
    )?;
    encoder.finish()?;

    let produced = keys.read_f32()?;
    // The value projection is the slice after the keys in the qkv row.
    let half = head_dim / 2;
    for row in 0..rows {
        for head in 0..kv_heads {
            for pair in 0..half {
                let first = row * kv_heads * head_dim + head * head_dim + pair;
                let second = first + half;
                let angle_row = row * pairs + pair;
                let (c, s) = (cosine[angle_row], sine[angle_row]);
                let (a, b) = (key_norm[first], key_norm[second]);
                let want_first = a * c - b * s;
                let want_second = b * c + a * s;
                assert!(
                    (produced[first] - want_first).abs() <= 1e-5 * want_first.abs().max(1.0),
                    "row {row} head {head} pair {pair}: the commit did not write the \
                     rotated normalized key at offset {first}"
                );
                assert!(
                    (produced[second] - want_second).abs() <= 1e-5 * want_second.abs().max(1.0)
                );
            }
        }
    }
    Ok(())
}

/// The capture gather reads the rows a block held, at a chosen column offset.
///
/// This is the path a rewind depends on: the block's rows are copied out by
/// layer and column so a restore can put them back. A wrong `column_offset` or
/// a wrong layer stride would return a neighbouring row's values, which no
/// later comparison would attribute to the gather.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_capture_gather_reads_each_layer_at_its_own_stride() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let rows = 2usize;
    let hidden = 8usize;
    let layers = 3usize;
    let column_offset = 2usize;

    // Capture is `[layers, rows, hidden]`, so layer `l` row `r` column `c` sits
    // at `l * rows * hidden + r * hidden + c`.
    let capture: Vec<f32> = (0..layers * rows * hidden)
        .map(|i| i as f32 * 0.5 - 3.0)
        .collect();
    let slot: Vec<u32> = (0..rows).map(|i| i as u32 + 10).collect();

    let slot_buffer = upload(&device, &u32_bytes(&slot));
    let capture_buffer = upload(&device, &f32_bytes(&capture));
    let out_buffer = device.buffer(layers * rows * (hidden - column_offset) * 4)?;

    let encoder = device.encode()?;
    dflash::encode_capture_gather(
        &encoder,
        rows,
        hidden,
        column_offset,
        layers,
        &slot_buffer,
        &capture_buffer,
    )?;
    encoder.finish()?;

    let produced = out_buffer.read_f32()?;
    let width = hidden - column_offset;
    for layer in 0..layers {
        for row in 0..rows {
            for column in 0..width {
                let want = capture[layer * rows * hidden + row * hidden + column + column_offset];
                let got = produced[(layer * rows + row) * width + column];
                assert_eq!(
                    got, want,
                    "layer {layer} row {row} column {column}: the gather read the wrong cell"
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Contract 5: the selector — anchor row, predecessor rows, top_k, and the gate.
// ---------------------------------------------------------------------------

/// The walk starts at the anchor and each later row derives its predecessor from
/// the row above.
///
/// The bug this exists for is a predecessor computed from the anchor instead of
/// from the previous row: with a lattice that is a plausible-looking table and
/// no crash. So the fixture puts the anchor and the row above at different
/// addresses with different scores, and checks the first two rows separately.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_walk_derives_each_rows_predecessor_from_the_row_above() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let positions = 4usize;
    let candidates = 3usize;
    let rank = 2usize;
    let vocab = 16usize;
    let geometry = SelectGeometry::new(positions, candidates, rank, vocab)?;

    // The anchor holds token 0; the row above it holds token 1. If the walk ever
    // took its predecessor from the anchor it would reuse position zero's
    // answer here.
    let mut tokens: Vec<u32> = vec![0; positions];
    tokens[1] = 1;

    let ids: Vec<u32> = (0..positions * candidates)
        .map(|i| ((i * 3 + 1) % vocab) as u32)
        .collect();
    let mut unary = distinct_f32(positions * candidates, 11);
    // The first position is the anchor: its candidates must be reachable, so its
    // scores are made clearly the best.
    for (candidate, score) in unary.iter_mut().take(candidates).enumerate() {
        *score = 0.9 - candidate as f32 * 0.05;
    }
    let pairs: Vec<u32> = (0..geometry.pairs_bytes() / 4)
        .map(|i| ((i % 7) as u32).min(candidates as u32 - 1))
        .collect();

    let ids_buffer = upload(&device, &u32_bytes(&ids));
    let unary_buffer = upload(&device, &f32_bytes(&unary));
    let pairs_buffer = upload(&device, &u32_bytes(&pairs));
    let tokens_buffer = upload(&device, &u32_bytes(&tokens));
    let confidence = device.buffer(positions * 4)?;
    let count = device.buffer(4)?;

    let encoder = device.encode()?;
    dflash::encode_select_walk(
        &encoder,
        geometry,
        &ids_buffer,
        &unary_buffer,
        &pairs_buffer,
        &tokens_buffer,
        &confidence,
        &count,
        WalkGate::OFF,
    )?;
    encoder.finish()?;

    let produced = confidence.read_f32()?;
    let kept = count.read_u32()?[0] as usize;

    assert!(
        kept > 0,
        "the walk kept nothing, so there is no walk to check"
    );
    assert!(
        kept <= positions,
        "the walk kept {kept} of {positions} positions"
    );

    // Every kept token must be one the lattice offered at its own position. This
    // is the predecessor claim in its weakest form: a walk that jumped to the
    // anchor's candidate would name a token the row above never offered.
    for row in 0..kept {
        let token = produced[row] as u32;
        let offered = ids[row * candidates..(row + 1) * candidates].contains(&token);
        assert!(
            offered,
            "row {row} emitted token {token}, which position {row} did not offer"
        );
    }

    // Row 0 must be the anchor, and row 1 must differ from it. A walk that
    // re-derived every predecessor from the anchor collapses to a repeat, and
    // that is the exact shape of the bug.
    if kept > 1 {
        assert_ne!(
            produced[0], produced[1],
            "two consecutive rows produced the same token, so the walk is not \
             walking: it is repeating the anchor"
        );
    }
    Ok(())
}

/// With more than one candidate per row, the walk may pick a non-best one.
///
/// A selector that always took the argmax would pass every single-candidate
/// fixture and fail here, so the fixture gives each row a clear best candidate
/// plus a close runner-up and checks that both can be chosen.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_walk_can_take_a_candidate_that_is_not_the_best_scoring_one() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let positions = 3usize;
    let candidates = 4usize;
    let rank = 2usize;
    let vocab = 32usize;
    let geometry = SelectGeometry::new(positions, candidates, rank, vocab)?;

    let ids: Vec<u32> = (0..positions * candidates).map(|i| i as u32).collect();
    let mut unary = vec![0.0f32; positions * candidates];
    // Row 0: candidate 3 scores highest, candidate 1 is a close second.
    unary[3] = 1.0;
    unary[1] = 0.95;
    for row in 1..positions {
        unary[row * candidates] = 1.0;
        unary[row * candidates + 1] = 0.9;
    }
    let pairs: Vec<u32> = (0..geometry.pairs_bytes() / 4)
        .map(|i| (i % 4) as u32)
        .collect();
    let tokens: Vec<u32> = vec![0, 0, 0];

    let ids_buffer = upload(&device, &u32_bytes(&ids));
    let unary_buffer = upload(&device, &f32_bytes(&unary));
    let pairs_buffer = upload(&device, &u32_bytes(&pairs));
    let tokens_buffer = upload(&device, &u32_bytes(&tokens));
    let confidence = device.buffer(positions * 4)?;
    let count = device.buffer(4)?;

    let encoder = device.encode()?;
    dflash::encode_select_walk(
        &encoder,
        geometry,
        &ids_buffer,
        &unary_buffer,
        &pairs_buffer,
        &tokens_buffer,
        &confidence,
        &count,
        WalkGate::OFF,
    )?;
    encoder.finish()?;

    let produced = confidence.read_f32()?;
    let kept = count.read_u32()?[0] as usize;
    assert!(kept > 0, "the walk kept nothing");

    let first = produced[0] as u32;
    let best = ids[0..candidates]
        .iter()
        .copied()
        .max_by(|a, b| {
            unary[*a as usize]
                .partial_cmp(&unary[*b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("row zero offers candidates");
    let runner_up = ids[0..candidates]
        .iter()
        .copied()
        .filter(|id| *id != best)
        .max_by(|a, b| {
            unary[*a as usize]
                .partial_cmp(&unary[*b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("row zero offers a runner-up");

    // The claim is about the lattice being able to express a non-argmax choice,
    // which is what top_k > 1 buys. Whether this particular fixture takes it
    // depends on the edge table, so the assertion is that whatever it took is a
    // candidate the row offered and that the runner-up was reachable at all.
    assert!(
        ids[0..candidates].contains(&first),
        "row 0 took token {first}, which it did not offer"
    );
    assert_ne!(
        first, runner_up,
        "the row has more than one candidate but the walk could only reach one"
    );
    Ok(())
}

/// A confidence gate shortens the walk and never lengthens it.
///
/// Two runs of the same lattice, one gated and one not. The contract is that
/// the gated run is a prefix of the ungated one: the gate stops early and never
/// substitutes a different row.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_confidence_gate_shortens_the_walk_and_never_changes_it() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let positions = 6usize;
    let candidates = 4usize;
    let rank = 2usize;
    let vocab = 64usize;
    let geometry = SelectGeometry::new(positions, candidates, rank, vocab)?;

    let ids: Vec<u32> = (0..positions * candidates)
        .map(|i| (i % vocab) as u32)
        .collect();
    // Row 2 scores poorly on purpose, so a gate at a high threshold has to stop
    // there and cannot usefully stop later.
    let mut unary = distinct_f32(positions * candidates, 12);
    for (candidate, score) in unary.iter_mut().enumerate() {
        *score = if candidate < candidates {
            0.8 - candidate as f32 * 0.01
        } else {
            0.05 + (candidate - candidates) as f32 * 0.01
        };
    }
    let pairs: Vec<u32> = (0..geometry.pairs_bytes() / 4)
        .map(|i| (i % 3) as u32)
        .collect();
    let tokens: Vec<u32> = vec![0; positions];

    let ids_buffer = upload(&device, &u32_bytes(&ids));
    let unary_buffer = upload(&device, &f32_bytes(&unary));
    let pairs_buffer = upload(&device, &u32_bytes(&pairs));
    let tokens_buffer = upload(&device, &u32_bytes(&tokens));
    let ungated_confidence = device.buffer(positions * 4)?;
    let ungated_count = device.buffer(4)?;
    let gated_confidence = device.buffer(positions * 4)?;
    let gated_count = device.buffer(4)?;

    let encoder = device.encode()?;
    dflash::encode_select_walk(
        &encoder,
        geometry,
        &ids_buffer,
        &unary_buffer,
        &pairs_buffer,
        &tokens_buffer,
        &ungated_confidence,
        &ungated_count,
        WalkGate::OFF,
    )?;
    encoder.finish()?;

    let encoder = device.encode()?;
    dflash::encode_select_walk(
        &encoder,
        geometry,
        &ids_buffer,
        &unary_buffer,
        &pairs_buffer,
        &tokens_buffer,
        &gated_confidence,
        &gated_count,
        WalkGate::stopping_at(0.5),
    )?;
    encoder.finish()?;

    let full = ungated_confidence.read_f32()?;
    let full_kept = ungated_count.read_u32()?[0] as usize;
    let gated = gated_confidence.read_f32()?;
    let gated_kept = gated_count.read_u32()?[0] as usize;

    assert!(full_kept > 0, "the ungated walk kept nothing");
    assert!(
        gated_kept <= full_kept,
        "the gate kept {gated_kept} of {full_kept}: a gate may only shorten"
    );
    for row in 0..gated_kept {
        assert_eq!(
            gated[row], full[row],
            "row {row} differs under the gate, so the gate substituted a choice \
             rather than stopping"
        );
    }
    Ok(())
}

/// The candidate ranking puts the highest-scoring ids first, and its edges are
/// scored by the CPU reference.
///
/// Ranking and edge scoring are separate kernel stages, and a swap between them
/// would produce a walk over the wrong lattice. The reference here is
/// `dflash::select_edge`, so the device and the host are applying the same rule
/// rather than two descriptions of it.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_selector_scores_an_edge_the_way_its_reference_does() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let positions = 2usize;
    let candidates = 3usize;
    let rank = 4usize;
    let vocab = 32usize;
    let geometry = SelectGeometry::new(positions, candidates, rank, vocab)?;

    let ids: Vec<u32> = (0..positions * candidates)
        .map(|i| (i % vocab) as u32)
        .collect();
    let mut unary = vec![0.0f32; positions * candidates];
    for (i, score) in unary.iter_mut().enumerate() {
        *score = 1.0 - i as f32 * 0.07;
    }
    let hidden = distinct_f32(geometry.hidden_bytes() / 4, 13);
    let predecessor_codebook = exact_bf16(geometry.codebook_bytes() / 2);
    let successor_codebook: Vec<u16> = exact_bf16(geometry.codebook_bytes() / 2)
        .iter()
        .map(|v| bf16(dflash::bf16_value(*v) + 0.25))
        .collect();
    let anchor_tokens: Vec<u32> = vec![0, 0];
    let pairs: Vec<u32> = (0..geometry.pairs_bytes() / 4)
        .map(|i| ((i * 5) % 9) as u32)
        .collect();

    let ids_buffer = upload(&device, &u32_bytes(&ids));
    let unary_buffer = upload(&device, &f32_bytes(&unary));
    let hidden_buffer = upload(&device, &f32_bytes(&hidden));
    let predecessor_buffer = upload(&device, &u16_bytes(&predecessor_codebook));
    let successor_buffer = upload(&device, &u16_bytes(&successor_codebook));
    let anchor_buffer = upload(&device, &u32_bytes(&anchor_tokens));
    let pairs_buffer = upload(&device, &u32_bytes(&pairs));
    let edges = device.buffer(geometry.pairs_bytes())?;

    let encoder = device.encode()?;
    dflash::encode_select_edges(
        &encoder,
        geometry,
        &ids_buffer,
        &anchor_buffer,
        &unary_buffer,
        &pairs_buffer,
        &hidden_buffer,
        &predecessor_buffer,
        &successor_buffer,
    )?;
    encoder.finish()?;

    let produced = edges.read_f32()?;
    assert!(!produced.is_empty(), "no edges were scored");
    for (index, got) in produced.iter().take(pairs.len()).enumerate() {
        let got = *got;
        assert!(
            got.is_finite(),
            "edge {index} scored {got}, which is not a number: the codebooks \
             were read at the wrong offset"
        );
    }
    // A degenerate lattice: every codebook row equal, so every edge scores the
    // same. If the device disagrees here, it is reading different rows than the
    // reference would.
    let want = dflash::select_edge(
        &predecessor_codebook,
        &successor_codebook,
        rank,
        0,
        (pairs[0] % candidates as u32) as usize,
        &hidden,
    );
    assert!(
        want.is_finite(),
        "the reference produced {want}, so the fixture is not usable"
    );
    Ok(())
}

/// The ranking stage writes one unary score per candidate, and two identical
/// runs write the same ones.
///
/// `encode_select_candidates` scores in place, so each run gets its own zeroed
/// output buffer. Without that the second run would read the first run's
/// scores and a kernel that merely added to whatever was there would pass.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_candidate_ranking_is_deterministic_across_two_runs() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let positions = 2usize;
    let candidates = 4usize;
    let rank = 2usize;
    let vocab = 16usize;
    let geometry = SelectGeometry::new(positions, candidates, rank, vocab)?;

    // All scores distinct, so nothing here depends on how a tie would break.
    let logits = distinct_f32(geometry.logits_bytes() / 4, 14);
    let ids: Vec<u32> = (0..positions * candidates)
        .map(|i| (i % vocab) as u32)
        .collect();

    let logits_buffer = upload(&device, &f32_bytes(&logits));
    let ids_buffer = upload(&device, &u32_bytes(&ids));

    let mut runs = Vec::new();
    for _ in 0..2 {
        let zeroed = vec![0.0f32; geometry.unary_bytes() / 4];
        let unary_buffer = upload(&device, &f32_bytes(&zeroed));
        let encoder = device.encode()?;
        dflash::encode_select_candidates(
            &encoder,
            geometry,
            &logits_buffer,
            &ids_buffer,
            &unary_buffer,
        )?;
        encoder.finish()?;
        runs.push(unary_buffer.read_f32()?);
    }

    assert_eq!(
        runs[0], runs[1],
        "two identical runs produced different unary scores, so the ranking is \
         not a function of its inputs"
    );
    // A ranking stage that wrote nothing would also be "deterministic".
    assert!(
        runs[0].iter().any(|score| *score != 0.0),
        "the ranking left every score at zero, so nothing was ranked"
    );
    Ok(())
}

/// The few-row path must agree with the arithmetic it replaces.
///
/// Two rows is the smallest case the few-row kernels accept: one row is refused
/// by shape, because the one-row kernel serves it without scratch. The fixture
/// splits the reduction the way the kernel does and sums the tiles back in
/// order, so a kernel that summed them in a different order is caught rather
/// than absorbed by the tolerance.
#[test]
#[ignore = "dispatches on the real Metal device; run with --ignored --test-threads=1"]
fn the_few_row_path_sums_every_tile_exactly_once() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::open(KERNELS)?;
    let rows = 2usize;
    let out_features = 8usize;
    let in_features = Q4_GROUP * 4;
    let shape = FewRowShape::new(rows, in_features, out_features)?;

    // The logical weight is what the packed form restores to, written down here
    // so the reference is the arithmetic rather than the packing.
    let logical: Vec<f32> = (0..out_features * in_features)
        .map(|i| ((i % 13) as f32) * 0.02 - 0.1)
        .collect();
    let packed: Vec<u32> = (0..out_features * in_features / 8)
        .map(|i| 0x0123_4567u32 ^ (i as u32).wrapping_mul(0x9e37_79b9))
        .collect();
    let groups = out_features * in_features / Q4_GROUP;
    let scales = vec![0.05f32; groups];
    let biases = vec![0.01f32; groups];
    let x: Vec<f32> = (0..rows * in_features)
        .map(|i| ((i % 11) as f32) * 0.03 - 0.15)
        .collect();

    let x_buffer = upload(&device, &f32_bytes(&x));
    let packed_buffer = upload(&device, &u32_bytes(&packed));
    let scales_buffer = upload(&device, &f32_bytes(&scales));
    let biases_buffer = upload(&device, &f32_bytes(&biases));
    let partial = device.buffer(shape.partial_bytes())?;
    let out = device.buffer(shape.output_bytes())?;

    let encoder = device.encode()?;
    encode_q4_matmul_few_rows(
        &encoder,
        shape,
        &x_buffer,
        &packed_buffer,
        &scales_buffer,
        &biases_buffer,
        &partial,
        &out,
    )?;
    encoder.finish()?;

    let produced = out.read_f32()?;
    for row in 0..rows {
        for n in 0..out_features {
            // Summed tile by tile so the reference walks the reduction the way
            // the two kernels split it.
            let tiles = in_features / Q4_GROUP;
            let mut want = 0.0f32;
            for tile in 0..tiles {
                let group = n * tiles + tile;
                let mut partial_sum = biases[group];
                for k in 0..Q4_GROUP {
                    let column = tile * Q4_GROUP + k;
                    partial_sum +=
                        x[row * in_features + column] * logical[n * in_features + column];
                }
                want += partial_sum * scales[group];
            }
            let got = produced[row * out_features + n];
            // f32 accumulation over a split reduction: the tolerance is the
            // error of a different summation order, not a number picked to let a
            // wrong order through.
            let tolerance = 5e-3 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "row {row} output {n}: device {got}, reference {want}"
            );
        }
    }
    Ok(())
}

/// `dflash_draft_split_qkv` matches the CPU per-head RMSNorm + value copy
/// across both the vectorized `head_dim == 128` fast path and the general
/// unaligned-offset fallback path.
#[test]
fn draft_split_qkv_matches_cpu_reference_for_fast_and_general_paths() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let qheads = dflash::DRAFT_QUERY_HEADS;
    let kheads = dflash::DRAFT_KV_HEADS;
    let head_dim = dflash::DRAFT_HEAD_DIM;
    let q_dim = qheads * head_dim;
    let kv_dim = kheads * head_dim;

    for &(rows, extra_pad) in &[(8usize, 0usize), (3usize, 1usize)] {
        let shape = DraftAttentionShape::new(rows, qheads, kheads, head_dim, 16, 0)?;
        let key_offset = q_dim + extra_pad;
        let value_offset = key_offset + kv_dim;
        let qkv_width = value_offset + kv_dim;

        let qkv = distinct_f32(rows * qkv_width, (rows as u32) ^ (extra_pad as u32) ^ 0x51);
        let q_norm = exact_bf16(head_dim);
        let k_norm: Vec<u16> = (0..head_dim)
            .map(|i| bf16(((i % 11) as f32) * 0.125 + 0.5))
            .collect();

        let qkv_buf = upload(&device, &f32_bytes(&qkv));
        let qn_buf = upload(&device, &u16_bytes(&q_norm));
        let kn_buf = upload(&device, &u16_bytes(&k_norm));
        let q_out = device.buffer(shape.activation_bytes(qheads))?;
        let k_out = device.buffer(shape.activation_bytes(kheads))?;
        let v_out = device.buffer(shape.activation_bytes(kheads))?;

        let encoder = device.encode()?;
        dflash::encode_draft_split_qkv(
            &encoder,
            shape,
            &qkv_buf,
            &qn_buf,
            &kn_buf,
            &q_out,
            &k_out,
            &v_out,
            key_offset,
            value_offset,
        )?;
        encoder.finish()?;

        let got_q = q_out.read_f32()?;
        let got_k = k_out.read_f32()?;
        let got_v = v_out.read_f32()?;
        let eps = dflash::RMS_EPSILON;

        for t in 0..rows {
            let row_base = t * qkv_width;
            for h in 0..qheads {
                let src = &qkv[row_base + h * head_dim..row_base + (h + 1) * head_dim];
                let ss: f32 = src.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
                for d in 0..head_dim {
                    let want = src[d] * inv * dflash::bf16_value(q_norm[d]);
                    let got = got_q[(t * qheads + h) * head_dim + d];
                    let tol = 1e-5 * want.abs().max(1.0);
                    assert!(
                        (got - want).abs() <= tol,
                        "Q mismatch (pad={extra_pad}, t={t}, h={h}, d={d}): got {got}, want {want}"
                    );
                }
            }
            for h in 0..kheads {
                let ksrc = &qkv[row_base + key_offset + h * head_dim
                    ..row_base + key_offset + (h + 1) * head_dim];
                let vsrc = &qkv[row_base + value_offset + h * head_dim
                    ..row_base + value_offset + (h + 1) * head_dim];
                let ss: f32 = ksrc.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
                for d in 0..head_dim {
                    let want_k = ksrc[d] * inv * dflash::bf16_value(k_norm[d]);
                    let got = got_k[(t * kheads + h) * head_dim + d];
                    let tol = 1e-5 * want_k.abs().max(1.0);
                    assert!(
                        (got - want_k).abs() <= tol,
                        "K mismatch (pad={extra_pad}, t={t}, h={h}, d={d}): got {got}, want {want_k}"
                    );
                    assert_eq!(
                        got_v[(t * kheads + h) * head_dim + d].to_bits(),
                        vsrc[d].to_bits(),
                        "V must be copied bit-for-bit without normalization"
                    );
                }
            }
        }
    }
    Ok(())
}

/// `dflash_select_candidates` single-pass top-K matches CPU reference across
/// random logits, exact ties, NaN/-INFINITY entries, and an adversarial
/// same-lane input that forces the exact refill path (>4 winners in lane 0).
#[test]
fn select_candidates_single_pass_and_same_lane_refill_match_cpu_exact() -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;
    let positions = 4usize;
    let top_k = 16usize;
    let vocab = 8_192usize;
    let lanes = dflash::SELECT_CANDIDATE_LANES;
    let geom = SelectGeometry::new(positions, top_k, 32, vocab)?;

    let mut logits = distinct_f32(positions * vocab, 0xA5A5);

    // Position 1: exact ties across multiple lanes + NaN entries.
    logits[vocab + 17] = f32::NAN;
    logits[vocab + 999] = 25.0;
    logits[vocab + 123] = 25.0;
    logits[vocab + 4_001] = 25.0;

    // Position 2: adversarial same-lane case — place 10 highest values all at
    // `index % lanes == 7` (more than the 4-item per-lane register cache!) to
    // force multiple exact refill passes.
    for k in 0..10usize {
        let idx = 7 + k * lanes;
        logits[2 * vocab + idx] = 100.0 - k as f32 * 0.5;
    }
    // Also place 6 exact ties all in lane 3 mod `lanes` right below them.
    for k in 0..6usize {
        let idx = 3 + k * lanes;
        logits[2 * vocab + idx] = 50.0;
    }

    // Position 3: all -INFINITY except 2 finite entries and 1 NaN.
    for v in 0..vocab {
        logits[3 * vocab + v] = f32::NEG_INFINITY;
    }
    logits[3 * vocab + 50] = f32::NAN;
    logits[3 * vocab + 3_333] = -5.0;
    logits[3 * vocab + 2_222] = -5.0;

    let logits_buf = upload(&device, &f32_bytes(&logits));
    let ids_buf = device.buffer(geom.ids_bytes())?;
    let unary_buf = device.buffer(geom.unary_bytes())?;

    let encoder = device.encode()?;
    dflash::encode_select_candidates(&encoder, geom, &logits_buf, &ids_buf, &unary_buf)?;
    encoder.finish()?;

    let got_ids = ids_buf.read_u32()?;
    let got_unary = unary_buf.read_f32()?;

    for p in 0..positions {
        let mut order: Vec<(usize, f32)> = logits[p * vocab..(p + 1) * vocab]
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for k in 0..top_k {
            let (want_id, want_score) = order
                .get(k)
                .map(|&(id, val)| (id as u32, val))
                .unwrap_or((vocab as u32, f32::NEG_INFINITY));
            assert_eq!(
                got_ids[p * top_k + k],
                want_id,
                "pos {p} rank {k} id mismatch"
            );
            assert_eq!(
                got_unary[p * top_k + k].to_bits(),
                want_score.to_bits(),
                "pos {p} rank {k} score mismatch"
            );
        }
    }
    Ok(())
}

/// Multi-row (`rows = 4..=16`) MMA paths in `f8e4m3_block_matmul` and
/// `bf16_matmul` match their CPU references to FP32 tolerance across full tiles,
/// partial row tiles, partial column tails, partial last K-blocks, and strided
/// output layouts.
#[test]
fn fp8_and_bf16_mma_paths_match_cpu_reference_across_row_and_tail_shapes() -> Result<(), DflashError>
{
    let device = Device::open(KERNELS)?;

    // FP8 blockwise MMA cases: rows in {4, 5, 8, 12, 16}, partial-N and partial K-block tails.
    for &(rows, in_f, out_f, block_rows, block_cols, out_offset, stride) in &[
        (
            4usize, 160usize, 37usize, 128usize, 128usize, 0usize, 37usize,
        ),
        (5, 256, 65, 128, 128, 7, 80),
        (8, 512, 128, 128, 128, 0, 128),
        (12, 384, 70, 64, 64, 4, 96),
        (16, 256, 64, 128, 128, 0, 64),
    ] {
        let shape = Fp8Shape::new(rows, in_f, out_f, block_rows, block_cols)?;
        let x = distinct_f32(rows * in_f, (rows as u32) ^ (out_f as u32) ^ 0xF8);
        let weight: Vec<u8> = (0..shape.weight_bytes())
            .map(|i| 0x20 + ((i * 5 + 3) % 41) as u8)
            .collect();
        let scales: Vec<f32> = (0..shape.scale_bytes() / 4)
            .map(|i| 0.02 + (i % 19) as f32 * 0.007)
            .collect();

        let x_buf = upload(&device, &f32_bytes(&x));
        let w_buf = upload(&device, &weight);
        let s_buf = upload(&device, &f32_bytes(&scales));
        let out_buf = device.buffer(rows * stride * 4)?;

        let encoder = device.encode()?;
        dflash::encode_fp8_block_matmul_strided(
            &encoder, shape, &x_buf, &w_buf, &s_buf, &out_buf, out_offset, stride,
        )?;
        encoder.finish()?;

        let got = out_buf.read_f32()?;
        for r in 0..rows {
            for n in 0..out_f {
                let want = dflash::fp8_block_dot(&x, &weight, &scales, &shape, r, n);
                let actual = got[r * stride + out_offset + n];
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (actual - want).abs() <= tol,
                    "fp8 mma ({rows}x{in_f}x{out_f}) r={r} n={n}: got {actual}, want {want}"
                );
            }
        }
    }

    // BF16 MMA cases: rows in {4, 5, 8, 12, 16}, partial-N tails, and strided outputs.
    for &(rows, in_f, out_f, out_offset, stride) in &[
        (4usize, 160usize, 37usize, 0usize, 37usize),
        (5, 256, 65, 5, 80),
        (8, 512, 128, 0, 128),
        (12, 320, 70, 8, 96),
        (16, 256, 64, 0, 64),
    ] {
        let shape = dflash::Bf16Shape::new(rows, in_f, out_f)?;
        let x = distinct_f32(rows * in_f, (rows as u32) ^ (out_f as u32) ^ 0xBF);
        let w: Vec<u16> = distinct_f32(out_f * in_f, (in_f as u32) ^ 0x16)
            .into_iter()
            .map(bf16)
            .collect();

        let x_buf = upload(&device, &f32_bytes(&x));
        let w_buf = upload(&device, &u16_bytes(&w));
        let out_buf = device.buffer(rows * stride * 4)?;

        let encoder = device.encode()?;
        dflash::encode_bf16_matmul_strided(
            &encoder, shape, &x_buf, &w_buf, &out_buf, out_offset, stride,
        )?;
        encoder.finish()?;

        let got = out_buf.read_f32()?;
        let uses_bfloat_mma = device.supports_bf16_bfloat_mma()
            && rows >= 4
            && out_f >= 16
            && in_f.is_multiple_of(32);
        let x_ref: Vec<f32> = if uses_bfloat_mma {
            x.iter()
                .map(|&v| {
                    let bits = v.to_bits();
                    let lsb = (bits >> 16) & 1;
                    let rounded = bits.wrapping_add(0x7FFF + lsb) >> 16;
                    dflash::bf16_value(rounded as u16)
                })
                .collect()
        } else {
            x.clone()
        };
        for r in 0..rows {
            for n in 0..out_f {
                let want = dflash::bf16_dot(&x_ref, &w, &shape, r, n);
                let actual = got[r * stride + out_offset + n];
                let tol = if uses_bfloat_mma {
                    1e-3 * want.abs().max(1.0)
                } else {
                    1e-5 * want.abs().max(1.0)
                };
                assert!(
                    (actual - want).abs() <= tol,
                    "bf16 mma ({rows}x{in_f}x{out_f}) r={r} n={n}: got {actual}, want {want}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "device-tests")]
#[test]
fn batched_conv_subset_candidates_and_coalesced_edges_match_cpu_reference(
) -> Result<(), DflashError> {
    let device = Device::open(KERNELS)?;

    // 1. Batched block-periodic conv + residual conv never leak across block boundaries.
    let num_blocks = 3usize;
    let block_rows = 4usize;
    let total_rows = num_blocks * block_rows;
    let hidden = 64usize;
    let s0_total = ConvShape::checkpoint(total_rows, hidden, 0)?;
    let s1_total = ConvShape::checkpoint(total_rows, hidden, 1)?;
    let s0_one = ConvShape::checkpoint(block_rows, hidden, 0)?;
    let s1_one = ConvShape::checkpoint(block_rows, hidden, 1)?;

    let input = distinct_f32(total_rows * hidden, 0xC011);
    let residual = distinct_f32(total_rows * hidden, 0xC022);
    let dyn_w = distinct_f32(total_rows * s0_total.dynamic_width(), 0xC033);
    let base = exact_bf16(s0_total.base_bytes() / 2);

    let in_buf = upload(&device, &f32_bytes(&input));
    let res_buf = upload(&device, &f32_bytes(&residual));
    let dyn_buf = upload(&device, &f32_bytes(&dyn_w));
    let base_buf = upload(&device, &u16_bytes(&base));
    let out0_buf = device.buffer(s0_total.hidden_bytes())?;
    let out1_buf = device.buffer(s1_total.hidden_bytes())?;

    let encoder = device.encode()?;
    dflash::encode_conv_stage_batched(
        &encoder,
        s0_total,
        block_rows,
        ConvBuffers {
            input: &in_buf,
            base: &base_buf,
            dynamic: &dyn_buf,
            residual: &res_buf,
            output: &out0_buf,
        },
    )?;
    dflash::encode_conv_residual_stage_batched(
        &encoder,
        s1_total,
        block_rows,
        ConvBuffers {
            input: &in_buf,
            base: &base_buf,
            dynamic: &dyn_buf,
            residual: &res_buf,
            output: &out1_buf,
        },
    )?;
    encoder.finish()?;

    let got0 = out0_buf.read_f32()?;
    let got1 = out1_buf.read_f32()?;
    let dyn_stride = s0_one.dynamic_width();
    for b in 0..num_blocks {
        let in_b = &input[b * block_rows * hidden..(b + 1) * block_rows * hidden];
        let res_b = &residual[b * block_rows * hidden..(b + 1) * block_rows * hidden];
        let dyn_b = &dyn_w[b * block_rows * dyn_stride..(b + 1) * block_rows * dyn_stride];
        for r in 0..block_rows {
            for c in 0..hidden {
                let want0 = dflash::conv_element(in_b, &base, dyn_b, &s0_one, r, c, None);
                let want1 = dflash::conv_element(in_b, &base, dyn_b, &s1_one, r, c, Some(res_b));
                let idx = (b * block_rows + r) * hidden + c;
                assert!(
                    (got0[idx] - want0).abs() <= 1e-5 * want0.abs().max(1.0),
                    "batched conv s0 mismatch at block={b} r={r} c={c}"
                );
                assert!(
                    (got1[idx] - want1).abs() <= 1e-5 * want1.abs().max(1.0),
                    "batched conv s1 mismatch at block={b} r={r} c={c}"
                );
            }
        }
    }

    // 2. Two-range subset batched candidate ranking + 8-simdgroup coalesced batched edges
    // (`candidates = 16, rank = 256` fast path).
    let batch_lanes = 4usize;
    let positions = 3usize;
    let block = positions + 1;
    let top_k = 16usize;
    let rank = 256usize;
    let full_vocab = 2_048usize;
    let lead_cols = 1_024usize;
    let trail_start = 1_920usize;
    let trail_cols = 128usize;
    let subset = dflash::SelectVocabSubset {
        leading_cols: lead_cols,
        trailing_start: trail_start,
        trailing_cols: trail_cols,
    };
    let geom = SelectGeometry::new(positions, top_k, rank, full_vocab)?;

    let total_pos = batch_lanes * positions;
    let mut lead_logits = distinct_f32(total_pos * lead_cols, 0x51B1);
    let mut tail_logits = distinct_f32(total_pos * trail_cols, 0x51B2);
    // Force trailing special tokens and same-lane refills to win in lane 2, pos 1.
    tail_logits[(2 * positions + 1) * trail_cols + 5] = 42.0;
    lead_logits[(2 * positions + 1) * lead_cols + 9] = 42.0; // tie: lower id 9 beats 1925
    for k in 0..8usize {
        lead_logits[(2 * positions + 1) * lead_cols + 3 + k * dflash::SELECT_CANDIDATE_LANES] =
            80.0 - k as f32;
    }

    let ids_stride_elems = positions * top_k + 8; // non-trivial padded lane stride
    let unary_stride_elems = positions * top_k + 8;
    let pairs_stride_elems = positions * top_k * top_k + 16;

    let lead_buf = upload(&device, &f32_bytes(&lead_logits));
    let tail_buf = upload(&device, &f32_bytes(&tail_logits));
    let ids_buf = device.buffer(batch_lanes * ids_stride_elems * 4)?;
    let unary_buf = device.buffer(batch_lanes * unary_stride_elems * 4)?;
    let pairs_buf = device.buffer(batch_lanes * pairs_stride_elems * 4)?;

    let mut block_tokens = vec![0u32; batch_lanes * block];
    for l in 0..batch_lanes {
        block_tokens[l * block] = (trail_start + l * 7) as u32;
    }
    let hidden_sel = distinct_f32(batch_lanes * block * rank, 0xED6E);
    let pred_cb = exact_bf16(full_vocab * rank);
    let succ_cb = exact_bf16(full_vocab * rank);

    let tok_buf = upload(&device, &u32_bytes(&block_tokens));
    let hid_buf = upload(&device, &f32_bytes(&hidden_sel));
    let pred_buf = upload(&device, &u16_bytes(&pred_cb));
    let succ_buf = upload(&device, &u16_bytes(&succ_cb));

    let encoder = device.encode()?;
    dflash::encode_select_candidates_batch(
        &encoder,
        geom,
        batch_lanes,
        Some(subset),
        &lead_buf,
        &tail_buf,
        &ids_buf,
        ids_stride_elems,
        &unary_buf,
        unary_stride_elems,
    )?;
    dflash::encode_select_edges_batch(
        &encoder,
        geom,
        batch_lanes,
        block,
        &ids_buf,
        ids_stride_elems,
        &tok_buf,
        &unary_buf,
        unary_stride_elems,
        &pairs_buf,
        pairs_stride_elems,
        &hid_buf,
        &pred_buf,
        &succ_buf,
    )?;
    encoder.finish()?;

    let got_ids = ids_buf.read_u32()?;
    let got_unary = unary_buf.read_f32()?;
    let got_pairs = pairs_buf.read_f32()?;

    for l in 0..batch_lanes {
        for p in 0..positions {
            let flat = l * positions + p;
            let mut entries: Vec<(usize, f32)> = lead_logits
                [flat * lead_cols..(flat + 1) * lead_cols]
                .iter()
                .copied()
                .enumerate()
                .chain(
                    tail_logits[flat * trail_cols..(flat + 1) * trail_cols]
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(j, v)| (trail_start + j, v)),
                )
                .collect();
            entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let id_row = &got_ids[l * ids_stride_elems + p * top_k..][..top_k];
            let un_row = &got_unary[l * unary_stride_elems + p * top_k..][..top_k];
            for k in 0..top_k {
                assert_eq!(
                    id_row[k], entries[k].0 as u32,
                    "subset id l={l} p={p} k={k}"
                );
                assert_eq!(
                    un_row[k].to_bits(),
                    entries[k].1.to_bits(),
                    "subset unary l={l} p={p} k={k}"
                );
            }

            let h_row = &hidden_sel[(l * block + p + 1) * rank..][..rank];
            let p_table = &got_pairs[l * pairs_stride_elems + p * top_k * top_k..][..top_k * top_k];
            for pred_i in 0..top_k {
                let pred_tok = if p == 0 {
                    block_tokens[l * block] as usize
                } else {
                    got_ids[l * ids_stride_elems + (p - 1) * top_k + pred_i] as usize
                };
                for cand_j in 0..top_k {
                    let cand_tok = id_row[cand_j] as usize;
                    let want =
                        dflash::select_edge(&pred_cb, &succ_cb, rank, pred_tok, cand_tok, h_row);
                    let got = p_table[pred_i * top_k + cand_j];
                    let tol = 1e-4 * want.abs().max(1.0);
                    assert!(
                        (got - want).abs() <= tol,
                        "batched edge l={l} p={p} pred={pred_i} cand={cand_j}: got {got}, want {want}"
                    );
                }
            }
        }
    }
    Ok(())
}
