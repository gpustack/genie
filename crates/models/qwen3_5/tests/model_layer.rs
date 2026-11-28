//! The model layer against a real quantized directory on disk.
//!
//! The fixture is a tiny Qwen3.5 text model written in the same format the
//! converter emits: a packed U32 weight beside BF16 scales and biases, 64-byte
//! alignment with indexed padding, and an `index.json` naming the owner of
//! every tensor. `hack/fixtures/make_fixture.py` regenerates it.

use std::path::{Path, PathBuf};

use qwen3_5::config::Config;
use qwen3_5::safetensors::{Dtype, PAD_PREFIX};
use qwen3_5::weights::Weights;

/// The committed fixture directory.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4")
}

fn read_config() -> String {
    std::fs::read_to_string(fixture().join("config.json")).expect("the fixture config is readable")
}

#[test]
fn reads_the_architecture_from_the_config() {
    let config = Config::from_json(&read_config()).expect("the fixture config parses");
    assert_eq!(config.architectures, ["Qwen3_5ForConditionalGeneration"]);
    assert_eq!(config.model_type, "qwen3_5");
}

#[test]
fn derives_every_dimension_the_kernels_need() {
    let config = Config::from_json(&read_config()).expect("the fixture config parses");
    let text = &config.text;

    assert_eq!(
        text.key_dim(),
        text.linear_num_key_heads * text.linear_key_head_dim
    );
    assert_eq!(
        text.value_dim(),
        text.linear_num_value_heads * text.linear_value_head_dim
    );
    assert_eq!(text.conv_dim(), text.key_dim() * 2 + text.value_dim());

    // The output gate doubles the query projection and nothing else.
    assert_eq!(
        text.query_dim(),
        text.num_attention_heads * text.head_dim * 2
    );

    // The rotary extent is even, and no wider than a head.
    assert_eq!(text.rotary_dim() % 2, 0);
    assert!(text.rotary_dim() <= text.head_dim);

    assert_eq!(text.full_attention_count(), text.num_hidden_layers / 4);
}

#[test]
fn the_layer_schedule_matches_the_interval() {
    let config = Config::from_json(&read_config()).expect("the fixture config parses");
    let text = &config.text;
    for index in 0..text.num_hidden_layers {
        let expected = (index + 1) % text.full_attention_interval != 0;
        assert_eq!(text.is_linear_layer(index), expected, "layer {index}");
    }
}

#[test]
fn refuses_a_foreign_architecture() {
    let document = read_config().replace("Qwen3_5ForConditionalGeneration", "LlamaForCausalLM");
    let error = Config::from_json(&document).expect_err("a foreign architecture is refused");
    assert!(
        error.to_string().contains("LlamaForCausalLM"),
        "the error names what it saw: {error}"
    );
}

#[test]
fn refuses_an_unsupported_rope_type() {
    let document = read_config().replace("\"default\"", "\"llama3\"");
    let error = Config::from_json(&document).expect_err("a scaling rope type is refused");
    assert!(
        error.to_string().contains("llama3"),
        "the error names what it saw: {error}"
    );
}

#[test]
fn opens_every_shard_the_index_names() {
    let weights = Weights::open(&fixture()).expect("the fixture weight directory opens");
    assert!(!weights.is_empty(), "the index declares tensors");
    assert_eq!(
        weights.index().metadata.quantization.mode,
        "affine",
        "the index records the mode the engine implements"
    );
    assert_eq!(weights.index().metadata.quantization.bits, 4);
    assert_eq!(weights.index().metadata.quantization.group_size, 64);
}

#[test]
fn resolves_a_quantized_projection_to_its_three_tensors() {
    let weights = Weights::open(&fixture()).expect("the fixture weight directory opens");
    let config = Config::from_json(&read_config()).expect("the fixture config parses");

    let base = "model.language_model.layers.3.self_attn.q_proj.weight";
    let module = weights
        .quantized(base)
        .expect("a full attention projection resolves");

    assert_eq!(module.packed.dtype, Dtype::U32);
    assert_eq!(module.scales.dtype, Dtype::Bf16);
    assert_eq!(module.biases.dtype, Dtype::Bf16);

    let (out, in_features) = module.shape;
    assert_eq!(out, config.text.query_dim());
    assert_eq!(in_features, config.text.hidden_size);

    // Eight 4-bit values fill one packed word, and one scale and one bias
    // cover each group of 64 values.
    assert_eq!(module.packed.shape, [out, in_features / 8]);
    assert_eq!(module.scales.shape, [out, in_features / 64]);
    assert_eq!(module.biases.shape, [out, in_features / 64]);
}

#[test]
fn refuses_a_module_missing_one_of_its_three_tensors() {
    let weights = Weights::open(&fixture()).expect("the fixture weight directory opens");
    let error = weights
        .quantized("model.language_model.layers.3.self_attn.k_proj.biases")
        .expect_err("a module without a packed weight is refused");
    assert!(error.to_string().contains("weight"), "{error}");
}

#[test]
fn reads_a_preserved_norm_as_float32() {
    let weights = Weights::open(&fixture()).expect("the fixture weight directory opens");
    let config = Config::from_json(&read_config()).expect("the fixture config parses");
    let key = "model.language_model.layers.0.input_layernorm.weight";

    let tensor = weights
        .preserved(key, &[config.text.hidden_size])
        .expect("the input norm is one row per hidden unit");
    let values = weights.read_f32(tensor);
    assert_eq!(values.len(), config.text.hidden_size);
    assert!(
        values.iter().all(|value| (value - 1.0).abs() < 1e-3),
        "the fixture initializes every norm to one"
    );
}

#[test]
fn padding_entries_are_visible_and_separate() {
    let weights = Weights::open(&fixture()).expect("the fixture weight directory opens");
    assert!(
        !weights.index().padding_map.is_empty(),
        "the converter indexes its alignment padding"
    );
    // The converter keys padding by the shard that carries it, and lists the
    // names under it.
    for (shard, names) in &weights.index().padding_map {
        assert!(
            !names.is_empty(),
            "{shard} indexes at least one padding run"
        );
        for name in names {
            assert!(name.starts_with(PAD_PREFIX), "{name} is a padding name");
            assert!(
                !weights.index().weight_map.contains_key(name),
                "{name} is padding and is not also a real tensor"
            );
        }
    }
}

#[test]
fn reports_a_missing_tensor_by_name() {
    let weights = Weights::open(&fixture()).expect("the fixture weight directory opens");
    let absent = weights
        .tensor("model.language_model.layers.0.does_not_exist")
        .expect("an absent name is not an error to look up");
    assert!(absent.is_none(), "an absent tensor is never invented");
}

// ---- the rotary separation (T11) -----------------------------------------
//
// The decode counter and the rotary coordinate are two different numbers.
// The counter is the cache row base and the ring position; the coordinate
// is what the rotary pair reads. They differ whenever the request carries
// a signed rotary offset, and the two are restored together or not at all.
//
// These are CPU tests: they build no model, open no device and dispatch no
// kernel. What they pin is the arithmetic the engine and the model share.

/// The rotary coordinate is the counter plus the signed offset.
#[test]
fn the_rotary_coordinate_is_the_counter_plus_the_offset() {
    let state = qwen3_5::model::RotaryOffset::new(30, -5);
    assert_eq!(state.counter(), 30, "the counter is the cache row base");
    assert_eq!(state.offset(), -5, "the offset is the request's own");
    assert_eq!(
        state
            .checked_scalar()
            .expect("the coordinate is computable"),
        25,
        "the coordinate is the counter plus the offset"
    );
}

/// The offset does not move the counter.
#[test]
fn the_counter_is_unchanged_by_a_rotary_offset() {
    let state = qwen3_5::model::RotaryOffset::new(30, -5);
    assert_eq!(
        state.counter(),
        30,
        "a rotary offset changes the coordinate, not the counter"
    );
    assert_eq!(
        state.counter(),
        qwen3_5::model::RotaryOffset::text_only(30).counter(),
        "the counter does not depend on the offset"
    );
}

/// A negative coordinate is refused rather than clamped.
#[test]
fn a_negative_rotary_coordinate_is_refused_rather_than_clamped() {
    let state = qwen3_5::model::RotaryOffset::new(3, -10);
    assert!(
        state.checked_scalar().is_err(),
        "a negative coordinate must be refused by name, never clamped to 0"
    );
    assert!(
        state.checked_row_at(2).is_err(),
        "a negative per-row coordinate must be refused by name too"
    );
}

/// The per-row coordinate is the row plus the offset.
#[test]
fn the_per_row_coordinate_is_the_row_plus_the_offset() {
    let state = qwen3_5::model::RotaryOffset::new(0, 4);
    assert_eq!(
        state
            .checked_row_at(6)
            .expect("the row coordinate is computable"),
        10,
        "the per-row coordinate is the row plus the offset"
    );
}

/// A restore moves both domains together.
#[test]
fn seek_rotary_restores_the_counter_and_the_offset_together() {
    let mut state = qwen3_5::model::RotaryOffset::new(15, -4);
    state.seek_rotary(0, 0);
    assert_eq!(state.counter(), 0, "the counter was restored");
    assert_eq!(state.offset(), 0, "the offset was restored with it");
}

/// A counter move leaves the offset alone.
#[test]
fn a_rewind_moves_the_counter_and_leaves_the_offset_alone() {
    // The offset is a prefill-time constant. A rollback that moved it
    // would change the rotary coordinate of every row that follows, so
    // the counter moves and the offset does not.
    let mut state = qwen3_5::model::RotaryOffset::new(15, -4);
    state.seek(10);
    assert_eq!(state.counter(), 10);
    assert_eq!(state.offset(), -4, "the offset survives the counter move");
    assert_eq!(
        state
            .checked_scalar()
            .expect("the coordinate is computable"),
        6,
        "the coordinate follows the counter back"
    );
}

/// A rollback restores both domains.
#[test]
fn a_rollback_restores_both_domains() {
    // The rollback moves the counter back and the offset stays where the
    // request put it, so the rotary coordinate of the rows that follow
    // is the one the request asked for. A rollback that dropped the
    // offset would silently move every row that follows.
    let mut state = qwen3_5::model::RotaryOffset::new(40, -6);
    state.seek(12);
    assert_eq!(state.counter(), 12, "the counter went back");
    assert_eq!(state.offset(), -6, "the offset is still the request's");
    assert_eq!(
        state
            .checked_scalar()
            .expect("the coordinate is computable"),
        6,
        "the coordinate is back where the resumed rows expect it"
    );
}

mod vision_position {
    use qwen3_5::vision::{
        interpolate_position_embedding, plan_vision_tower, VisionGrid, VisionPositionError,
        VISION_POS_EMBED_GRID as SIDE, VISION_POS_EMBED_WIDTH as WIDTH,
    };

    fn blank_table() -> Vec<f32> {
        vec![0.0; SIDE * SIDE * WIDTH]
    }

    #[test]
    fn fractional_position_preserves_four_weights_in_merge_and_time_order() {
        // In a 4x6 target, (1,1) maps to (15 + 2/3, 9 + 2/5).
        // Each of the four neighbors contributes to a different channel.
        let mut source = blank_table();
        for (y, x, channel) in [(15, 9, 0), (15, 10, 1), (16, 9, 2), (16, 10, 3)] {
            source[(y * SIDE + x) * WIDTH + channel] = 1.0;
        }
        // Tag every integral source position to check the full traversal.
        for (index, row) in source.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            row[WIDTH - 2] = (index / SIDE) as f32;
            row[WIDTH - 1] = (index % SIDE) as f32;
        }
        let output =
            interpolate_position_embedding(&source, VisionGrid::new(2, 4, 6).unwrap()).unwrap();
        assert_eq!(output.len(), 2 * 24 * WIDTH);
        assert_eq!(output[..24 * WIDTH], output[24 * WIDTH..]);
        let expected_weights = [3.0 / 15.0, 2.0 / 15.0, 6.0 / 15.0, 4.0 / 15.0];
        for (&got, expected) in output[3 * WIDTH..][..4].iter().zip(expected_weights) {
            assert!((got - expected).abs() < 1e-6, "weight {got} vs {expected}");
        }

        // Raster index of each patch in merge order, for one temporal slice.
        let raster = [
            0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11, 12, 13, 18, 19, 14, 15, 20, 21, 16, 17, 22, 23,
        ];
        for (row, index) in output.as_chunks::<WIDTH>().0.iter().zip(raster) {
            let y = (index / 6 * 47) as f32 / 3.0;
            let x = (index % 6 * 47) as f32 / 5.0;
            assert!((row[WIDTH - 2] - y).abs() <= 5e-6);
            assert!((row[WIDTH - 1] - x).abs() <= 5e-6);
        }
    }

    #[test]
    fn integer_positions_copy_exact_rows_at_corners_and_original_size() {
        let mut source = blank_table();
        for (index, value) in source.iter_mut().enumerate() {
            *value = index as f32;
        }
        for extent in [2, SIDE] {
            let grid = VisionGrid::new(1, extent, extent).unwrap();
            let output = interpolate_position_embedding(&source, grid).unwrap();
            let step = (SIDE - 1) / (extent - 1);
            assert_eq!(output.len(), extent * extent * WIDTH);
            for (row_index, row) in output.as_chunks::<WIDTH>().0.iter().enumerate() {
                let block = row_index / 4;
                let y = (2 * (block / (extent / 2)) + row_index % 4 / 2) * step;
                let x = (2 * (block % (extent / 2)) + row_index % 2) * step;
                let offset = (y * SIDE + x) * WIDTH;
                assert_eq!(row, &source[offset..offset + WIDTH]);
            }
        }
    }

    #[test]
    fn upsampling_clamps_the_right_endpoint() {
        let mut source = blank_table();
        for row in source.as_chunks_mut::<{ SIDE * WIDTH }>().0 {
            row[(SIDE - 1) * WIDTH] = 1.0;
        }
        let output =
            interpolate_position_embedding(&source, VisionGrid::new(1, 2, 50).unwrap()).unwrap();
        assert_eq!(output.len(), 100 * WIDTH);
        // The last block holds columns 48,49. Source x at 48 is 46 + 2/49.
        for rows in output[96 * WIDTH..].as_chunks::<{ 2 * WIDTH }>().0 {
            assert!((rows[0] - 2.0 / 49.0).abs() <= 2e-6);
            assert_eq!(rows[WIDTH], 1.0);
        }
    }

    #[test]
    fn every_grid_entry_point_rejects_incomplete_spatial_blocks() {
        let source = blank_table();
        for (t, h, w) in [(1, 1, 4), (2, 2, 3), (1, 3, 4), (1, 4, 1)] {
            let grid = VisionGrid { t, h, w };
            assert!(
                matches!(
                    VisionGrid::new(t, h, w),
                    Err(VisionPositionError::GridNotMergeable)
                ),
                "{grid:?}"
            );
            assert!(
                matches!(
                    interpolate_position_embedding(&source, grid),
                    Err(VisionPositionError::GridNotMergeable)
                ),
                "{grid:?}"
            );
            let plan_error = plan_vision_tower(grid, &[0, (t * h * w) as u32]).unwrap_err();
            assert!(matches!(
                plan_error,
                qwen3_5::vision::VisionPlanError::GridNotMergeable { .. }
            ));
            assert!(
                plan_error.to_string().contains("height and width"),
                "{plan_error}"
            );
        }
    }

    #[test]
    fn interpolation_refuses_overflow_and_malformed_source() {
        let source = blank_table();
        for grid in [
            VisionGrid { t: 0, h: 2, w: 2 },
            VisionGrid { t: 1, h: 0, w: 2 },
            VisionGrid { t: 1, h: 2, w: 0 },
        ] {
            assert!(matches!(
                VisionGrid::new(grid.t, grid.h, grid.w),
                Err(VisionPositionError::GridZero)
            ));
            assert!(plan_vision_tower(grid, &[0]).is_err());
            assert!(matches!(
                interpolate_position_embedding(&source, grid),
                Err(VisionPositionError::GridZero)
            ));
        }
        let oversized = VisionGrid {
            t: usize::MAX,
            h: 2,
            w: 2,
        };
        assert!(matches!(
            VisionGrid::new(oversized.t, oversized.h, oversized.w),
            Err(VisionPositionError::Overflow)
        ));
        assert!(matches!(
            plan_vision_tower(oversized, &[0]),
            Err(qwen3_5::vision::VisionPlanError::Overflow { .. })
        ));
        let mut grid = VisionGrid::new(1, 2, 2).unwrap();
        assert!(matches!(
            interpolate_position_embedding(&source[1..], grid),
            Err(VisionPositionError::SourceSize)
        ));
        for t in [
            usize::MAX,
            usize::MAX / 4,
            isize::MAX as usize / (4 * WIDTH),
        ] {
            grid.t = t;
            assert!(matches!(
                interpolate_position_embedding(&source, grid),
                Err(VisionPositionError::Overflow)
            ));
        }
    }
}
