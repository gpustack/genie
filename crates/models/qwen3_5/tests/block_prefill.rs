//! The block prefill against the one-token prefill.
//!
//! The text prefill feeds the prompt in row blocks, so the projections read
//! their weight once for the block instead of once per token. The block has to
//! compute what the one-token path computed, and the comparison the acceptance
//! machinery makes is an equality of the emitted sequence at temperature zero.
//! A token is an argmax over the logits, so one ulp of difference in a logit
//! is a different token at the boundary, and a tolerance is not the contract.
//!
//! The fixture is the tiny model with the real architecture: a gated delta
//! layer, a full attention layer, a gated query projection and a quantized
//! embedding. Running a prefill both ways against it exercises the same kernel
//! sequence the 27B directory does, in milliseconds.

// Every test in this file reaches a real Metal device, so the whole file is
// behind the device-test feature. A host without a device compiles it out
// rather than failing it.
#![cfg(feature = "device-tests")]
use std::path::{Path, PathBuf};

use qwen3_5::model::Model;

/// The committed fixture directory.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4")
}

/// The prompt both paths are compared on.
const PROMPT: [u32; 8] = [11, 22, 33, 44, 55, 66, 77, 88];

#[test]
fn text_after_a_visual_block_preserves_visual_keys_and_pairs_the_new_kv_row() {
    let mut model = Model::open(&fixture(), 8).unwrap();
    let dim = model.config().head_dim;
    let width = model.config().num_key_value_heads * dim;
    let half = model.config().rotary_dim() / 2;
    let theta = f64::from(model.config().rope_theta());
    let features: Vec<f32> = (0..4 * model.config().hidden_size)
        .map(|i| (i % 23) as f32 / 23.0)
        .collect();
    let mut visual = model.device().buffer(features.len() * 4).unwrap();
    visual.write_f32(&features).unwrap();
    let mut step = |delta| {
        model.reset();
        model
            .forward_visual_block(
                &[260; 4],
                &[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]],
                &visual,
                0,
                |_, _| Ok(()),
            )
            .unwrap();
        let (keys, values) = model.read_attention_kv_f32(3).unwrap();
        let before = [keys[..4 * width].to_vec(), values[..4 * width].to_vec()];
        model.set_rotary_offset(delta);
        model.step(11).unwrap();
        assert_eq!(model.position(), 5);
        let (keys, values) = model.read_attention_kv_f32(3).unwrap();
        assert_eq!(
            [keys[..4 * width].to_vec(), values[..4 * width].to_vec()],
            before
        );
        [
            keys[4 * width..5 * width].to_vec(),
            values[4 * width..5 * width].to_vec(),
        ]
    };
    // The inputs to the first full attention layer agree in both runs.
    // Rotate its equal-coordinate K by -2 more positions as an FP64 oracle.
    let [equal, equal_v] = step(0);
    let [compact, compact_v] = step(-2);
    assert!(equal_v.iter().any(|&v| v != 0.0));
    assert_eq!(compact_v, equal_v);
    assert_ne!(compact, equal);
    for (src, dst) in equal.chunks_exact(dim).zip(compact.chunks_exact(dim)) {
        for i in 0..half {
            let (sin, cos) = (-2.0 * theta.powf(-(i as f64) / half as f64)).sin_cos();
            let (x, y) = (f64::from(src[i]), f64::from(src[i + half]));
            for (got, want) in [
                (dst[i], x * cos - y * sin),
                (dst[i + half], x * sin + y * cos),
            ] {
                assert!((f64::from(got) - want).abs() <= 1e-5 + 1e-5 * want.abs());
            }
        }
        assert_eq!(&dst[2 * half..], &src[2 * half..]);
    }
}

/// Every value of the model's own state, layer by layer.
///
/// The state is the attention layers' key and value caches and the gated delta
/// layers' convolution and recurrent buffers. A prefill writes all of it, so
/// two prefills that agree here agree on the whole forward and not only on its
/// last number.
fn state_of(model: &Model) -> Vec<(usize, Vec<f32>)> {
    let mut state = Vec::new();
    for layer in 0..model.config().num_hidden_layers {
        if let Some((keys, values)) = model.read_attention_kv_f32(layer) {
            state.push((layer, keys));
            state.push((layer, values));
        }
        if let Some((conv, recurrent)) = model.gated_delta_cache(layer) {
            state.push((layer, conv.read_f32().expect("the convolution reads back")));
            state.push((
                layer,
                recurrent.read_f32().expect("the recurrence reads back"),
            ));
        }
    }
    state
}

/// The one-token prefill: a forward per prompt token.
fn prefill_one_token_at_a_time(model: &mut Model) {
    for token in &PROMPT {
        model
            .forward(*token, |_, _| Ok(()))
            .expect("the one-token forward completes");
    }
}

/// The block prefill: one forward for the whole prompt.
fn prefill_in_one_block(model: &mut Model) {
    model
        .forward_block(&PROMPT, |_, _| Ok(()))
        .expect("the block forward completes");
}

/// Whether `model`'s default block prefill path runs pure FP32 matrix
/// projections (bit-exact against single-token `forward()`) rather than
/// FP16-operand matrix units (`nn_linear_half` on Apple8 or
/// `nn_linear_tensor` on Apple10).
fn block_prefill_is_bit_exact(model: &Model) -> bool {
    !model.device().supports_tensor_matmul() && !model.device().supports_half_mma()
}

/// Assert that `actual` agrees with `reference`: bit-for-bit when `exact` is
/// true, or within `max_scaled` relative to the largest magnitude in
/// `reference` when FP16-operand matrix kernels are active.
fn assert_f32_matches(
    exact: bool,
    label: &str,
    reference: &[f32],
    actual: &[f32],
    max_scaled: f32,
) {
    assert_eq!(reference.len(), actual.len(), "{label}: length mismatch");
    if exact {
        for (index, (one, block)) in reference.iter().zip(actual.iter()).enumerate() {
            assert_eq!(
                one.to_bits(),
                block.to_bits(),
                "{label} value {index}: the block wrote {block} and the one-token path wrote {one}"
            );
        }
        return;
    }
    let max_ref = reference.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let mut worst_abs = 0.0f32;
    let mut worst_idx = 0usize;
    for (index, (&one, &block)) in reference.iter().zip(actual.iter()).enumerate() {
        assert!(
            one.is_finite() && block.is_finite(),
            "{label} value {index}: non-finite value (one={one}, block={block})"
        );
        let err = (one - block).abs();
        if err > worst_abs {
            worst_abs = err;
            worst_idx = index;
        }
    }
    let scaled = if max_ref > 0.0 {
        worst_abs / max_ref
    } else {
        worst_abs
    };
    assert!(
        scaled <= max_scaled,
        "{label}: max scaled error {scaled} > {max_scaled} (abs={worst_abs} at index {worst_idx}: \
         one={}, block={})",
        reference[worst_idx],
        actual[worst_idx]
    );
}

#[test]
fn a_block_prefill_writes_the_same_state_as_a_one_token_prefill() {
    let mut model = Model::open(&fixture(), 64).expect("the fixture model opens");
    let exact = block_prefill_is_bit_exact(&model);

    prefill_one_token_at_a_time(&mut model);
    let unbatched = state_of(&model);

    model.reset();
    prefill_in_one_block(&mut model);
    let batched = state_of(&model);

    assert_eq!(
        unbatched.len(),
        batched.len(),
        "both paths write the same layers and the same buffers"
    );
    for (index, ((layer, left), (_, right))) in unbatched.iter().zip(batched.iter()).enumerate() {
        assert_f32_matches(
            exact,
            &format!("layer {layer} buffer {index}"),
            left,
            right,
            5.0e-3,
        );
    }
}

#[test]
fn a_block_prefill_produces_the_same_logits_as_a_one_token_prefill() {
    let mut model = Model::open(&fixture(), 64).expect("the fixture model opens");
    let exact = block_prefill_is_bit_exact(&model);

    // The one-token path leaves the prompt's last row's logits in the
    // single-token scratch, where `last_logits` reads them.
    prefill_one_token_at_a_time(&mut model);
    let unbatched = model.last_logits().expect("the logits read back");

    model.reset();
    model
        .forward_block(&PROMPT, |_, _| Ok(()))
        .expect("the block forward completes");

    // The block's logits are read after the forward returns, not from inside
    // the tail: the tail runs before the encoder is finished, so a readback
    // there would read a buffer the device has not written yet.
    let mut batched = model
        .block_logits()
        .expect("the block kept its logits")
        .read_f32()
        .expect("the block logits read back");

    // The block holds a row per prompt token, so the row the one-token path
    // ended on is the block's last row. The scratch may hold more rows than
    // this block used, so the rows past the prompt are dropped.
    let vocab = model.config().vocab_size;
    batched.truncate(PROMPT.len() * vocab);
    let last_row = &batched[(PROMPT.len() - 1) * vocab..];
    assert_f32_matches(exact, "last-row logits", &unbatched, last_row, 5.0e-3);
    let argmax = |slice: &[f32]| {
        slice
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
    };
    assert_eq!(
        argmax(&unbatched),
        argmax(last_row),
        "the block prefill and one-token prefill must select the same greedy token"
    );
}

#[test]
fn a_block_prefill_emits_the_same_sequence_as_a_one_token_prefill() {
    let mut model = Model::open(&fixture(), 64).expect("the fixture model opens");

    // The first generated token is the one the prompt's last row produces, so
    // the two paths are compared on what they would emit next.
    prefill_one_token_at_a_time(&mut model);
    let unbatched = model.step(5).expect("the one-token path steps");

    model.reset();
    prefill_in_one_block(&mut model);
    let batched = model.step(5).expect("the block path steps");

    assert_eq!(
        unbatched, batched,
        "the block prefill emits the token the one-token prefill emits"
    );
}

#[test]
fn a_block_prefill_with_a_final_single_token_emits_the_same_token_as_a_one_token_prefill() {
    let mut model = Model::open(&fixture(), 64).expect("the fixture model opens");

    // This is the shape the command line's `generate` uses: the prompt's
    // blocks are fed first and the last prompt token is fed by the step whose
    // prediction is the first generated token. The one-token path feeds every
    // prompt token by a step, so the last step's prediction is the first
    // generated token there too.
    let mut unbatched = 0;
    for token in &PROMPT {
        unbatched = model.step(*token).expect("the one-token path steps");
    }

    model.reset();
    model
        .forward_block(&PROMPT[..PROMPT.len() - 1], |_, _| Ok(()))
        .expect("the block forward completes");
    let batched = model
        .step(PROMPT[PROMPT.len() - 1])
        .expect("the last prompt token steps");

    assert_eq!(
        unbatched, batched,
        "the block prefill and the last prompt token's step emit the token the one-token path emits"
    );
}

#[test]
fn block_prefill_matches_single_token_step_across_aligned_and_tail_row_counts() {
    let mut model = Model::open(&fixture(), 512).expect("the fixture model opens");
    let vocab = model.config().vocab_size;

    // 1..=63 stay below the fixture's unsplit-attention limit (`head_dim = 32`
    // cannot enter the 128-wide split-attention kernel triggered at `visible >= 64`
    // on single-token steps), so compare `forward_block` directly against
    // single-token `forward()`.
    for &rows in &[1usize, 17, 63] {
        let prompt: Vec<u32> = (0..rows).map(|i| ((i * 37 + 11) % vocab) as u32).collect();

        model.reset();
        for &token in &prompt {
            model
                .forward(token, |_, _| Ok(()))
                .expect("one-token forward completes");
        }
        let ref_logits = model.last_logits().expect("reference logits read back");

        model.reset();
        model
            .forward_block(&prompt, |_, _| Ok(()))
            .expect("block forward completes");
        let mut blk_logits = model
            .block_logits()
            .expect("block kept its logits")
            .read_f32()
            .expect("block logits read back");
        blk_logits.truncate(rows * vocab);
        let blk_last = &blk_logits[(rows - 1) * vocab..];

        let max_ref = ref_logits.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let mut worst_abs = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&r, &b)) in ref_logits.iter().zip(blk_last.iter()).enumerate() {
            let err = (r - b).abs();
            if err > worst_abs || !b.is_finite() {
                worst_abs = err;
                worst_idx = i;
            }
        }
        let scaled = if max_ref > 0.0 {
            worst_abs / max_ref
        } else {
            0.0
        };
        assert!(
            scaled <= 1.0e-2 && worst_abs.is_finite(),
            "rows={rows}: block prefill last-row logits diverged from single-token forward(): \
             scaled={scaled}, abs={worst_abs} at vocab={worst_idx} \
             (ref={}, block={})",
            ref_logits[worst_idx],
            blk_last[worst_idx]
        );
    }

    // 64..=437 span multiple `TENSOR_ROWS = 128` / `MMA_HALF_BM = 64` tiles
    // (including non-64-aligned tails 65, 127, 129, 255, 295, 403, 437).
    // Compare a single `forward_block(&prompt)` against feeding the exact same
    // prompt in 32-token chunks (`grid.y == 0` per chunk, multi-row unsplit
    // attention).
    for &rows in &[64usize, 65, 127, 128, 129, 255, 295, 403, 437] {
        let prompt: Vec<u32> = (0..rows).map(|i| ((i * 37 + 11) % vocab) as u32).collect();

        model.reset();
        let mut chunked_last = Vec::new();
        let mut cursor = 0usize;
        while cursor < rows {
            let rem = rows - cursor;
            // Keep each chunk in 2..=32 rows so every chunk stays within tile 0
            // (`grid.y == 0`) while avoiding a 1-row chunk past the fixture's
            // `head_dim = 32` unsplit-attention limit.
            let take = if rem <= 32 {
                rem
            } else if rem == 33 {
                17
            } else {
                32
            };
            let chunk = &prompt[cursor..cursor + take];
            model
                .forward_block(chunk, |_, _| Ok(()))
                .expect("chunked block forward completes");
            let mut logits = model
                .block_logits()
                .expect("chunked block kept its logits")
                .read_f32()
                .expect("chunked block logits read back");
            logits.truncate(chunk.len() * vocab);
            chunked_last = logits[(chunk.len() - 1) * vocab..].to_vec();
            cursor += take;
        }

        model.reset();
        model
            .forward_block(&prompt, |_, _| Ok(()))
            .expect("full block forward completes");
        let mut full_logits = model
            .block_logits()
            .expect("full block kept its logits")
            .read_f32()
            .expect("full block logits read back");
        full_logits.truncate(rows * vocab);
        let full_last = &full_logits[(rows - 1) * vocab..];

        let max_ref = chunked_last.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let mut worst_abs = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&r, &b)) in chunked_last.iter().zip(full_last.iter()).enumerate() {
            let err = (r - b).abs();
            if err > worst_abs || !b.is_finite() {
                worst_abs = err;
                worst_idx = i;
            }
        }
        let scaled = if max_ref > 0.0 {
            worst_abs / max_ref
        } else {
            0.0
        };
        // Full blocks (`rows >= 64`) on Apple8 enter `wide_gemm` with BF16 MLP
        // intermediates while 32-row chunks retain FP32 MLP intermediates; allow
        // 2% scaled tolerance across 4 layers and up to 437 GDN recurrence steps.
        assert!(
            scaled <= 2.0e-2 && worst_abs.is_finite(),
            "rows={rows}: full forward_block last-row logits diverged from 32-row chunked prefill: \
             scaled={scaled}, abs={worst_abs} at vocab={worst_idx} \
             (chunked={}, full={})",
            chunked_last[worst_idx],
            full_last[worst_idx]
        );
    }
}
