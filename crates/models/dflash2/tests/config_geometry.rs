//! Geometry is derived from the checkpoint's own configuration, and a
//! configuration this front end cannot honour is refused at read time.

mod support;

use support::{write_config, TempDir};

use dflash2::config::{read, ConfigError};
use dflash2::DflashConfig;

/// The geometry every other test starts from. Individual tests override one
/// value so a failure points at that value.
fn defaults(dir: &support::TempDir) -> std::path::PathBuf {
    write_config(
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
        128,   // block_edge
        &[
            "q_proj",
            "k_proj",
            "v_proj",
            "fc",
            "candidate_selector.hidden_projection",
            ".attention_conv.kernel_projection",
            ".mlp_conv.kernel_projection",
        ],
    )
}

fn load(dir: &support::TempDir) -> Result<DflashConfig, ConfigError> {
    read(&defaults(dir))
}

#[test]
fn geometry_comes_from_the_configuration() {
    let dir = TempDir::new("config-basic");
    let config = load(&dir).expect("a supported configuration loads");

    assert_eq!(config.block_size, 8);
    assert_eq!(config.selector_rank, 256);
    assert_eq!(config.selector_top_k, 16);
    assert_eq!(config.target_layer_ids, vec![5, 19, 33, 47, 61]);
    assert_eq!(config.conv_group_size, 16);
    assert_eq!(config.conv_kernel_size, 2);
    assert_eq!(config.num_hidden_layers, 5);
    assert_eq!(config.num_target_layers, 64);
    assert!(
        !config.is_causal,
        "the reference declares a non-causal block"
    );
    assert_eq!(config.quant.weight_block_size, [128, 128]);
}

#[test]
fn block_size_is_the_anchor_plus_its_proposals() {
    let dir = TempDir::new("config-block");
    let config = load(&dir).expect("a supported configuration loads");

    // One anchor and at most block_size - 1 proposals, so the rows the target
    // verifies for one block equal the block size.
    assert_eq!(config.max_proposals(), 7);
    assert_eq!(config.verify_rows(), 8);
    assert_eq!(config.max_proposals() + 1, config.verify_rows());
}

#[test]
fn a_block_of_one_row_has_no_proposals() {
    let dir = TempDir::new("config-block-one");
    let path = write_config(
        dir.path(),
        1, // block_size
        16,
        2,
        256,
        16,
        &[3],
        5120,
        17408,
        5,
        64,
        128,
        &["fc"],
    );
    let config = read(&path).expect("a block of one row is a legal configuration");

    assert_eq!(config.block_size, 1);
    assert_eq!(config.max_proposals(), 0);
    assert_eq!(config.verify_rows(), 1);
}

#[test]
fn a_sibling_configuration_loads_without_a_code_change() {
    let dir = TempDir::new("config-sibling");
    // Different layer count, different block size, different hidden and
    // intermediate widths, different capture list, and a smaller block edge.
    let path = write_config(
        dir.path(),
        4,  // block_size
        8,  // conv_group_size
        4,  // conv_kernel_size
        64, // selector_rank
        8,  // selector_top_k
        &[1, 9],
        1024, // hidden_size
        2816, // intermediate_size
        3,    // num_hidden_layers
        12,   // num_target_layers
        32,   // block_edge
        &[".attention_conv.kernel_projection"],
    );
    let config = read(&path).expect("a sibling configuration loads unchanged");

    assert_eq!(config.block_size, 4);
    assert_eq!(config.max_proposals(), 3);
    assert_eq!(config.target_layer_ids, vec![1, 9]);
    assert_eq!(config.hidden_size, 1024);
    assert_eq!(config.num_hidden_layers, 3);
    assert_eq!(config.num_target_layers, 12);
    assert_eq!(config.quant.weight_block_size, [32, 32]);
}

#[test]
fn the_scale_grid_is_a_ceiling_per_dimension() {
    let dir = TempDir::new("config-grid");
    let config = load(&dir).expect("a supported configuration loads");

    assert_eq!(config.quant.grid_for(&[17408, 5120]), vec![136, 40]);
    assert_eq!(config.quant.grid_for(&[5120, 4096]), vec![40, 32]);
    // A short edge still gets a whole trailing tile; the extra lanes are simply
    // never addressed. This is the case a hard-coded division would refuse.
    assert_eq!(config.quant.grid_for(&[5, 3]), vec![1, 1]);
    assert_eq!(config.quant.grid_for(&[256, 130]), vec![2, 2]);
}

#[test]
fn retained_modules_are_matched_by_name_or_dotted_suffix() {
    let dir = TempDir::new("config-retained");
    let config = load(&dir).expect("a supported configuration loads");

    assert!(config.quant.retains("fc.weight"));
    assert!(config
        .quant
        .retains("candidate_selector.hidden_projection.weight"));
    // The dotted entries in the retained list are suffix families, so they
    // cover every layer without naming each one.
    assert!(config
        .quant
        .retains("layers.3.attention_conv.kernel_projection.weight"));
    assert!(!config.quant.retains("layers.3.mlp_proj.weight"));
}

#[test]
fn a_zero_block_size_is_refused() {
    let dir = TempDir::new("config-zero-block");
    let path = write_config(
        dir.path(),
        0,
        16,
        2,
        256,
        16,
        &[3],
        5120,
        17408,
        5,
        64,
        128,
        &["fc"],
    );

    match read(&path) {
        Err(ConfigError::Invalid { field, value, .. }) => {
            assert_eq!(field, "block_size");
            assert_eq!(value, "0", "the message names the value found");
        }
        other => panic!("a zero block size is refused, got {other:?}"),
    }
}

#[test]
fn a_capture_layer_outside_the_target_is_refused() {
    let dir = TempDir::new("config-capture-range");
    let path = write_config(
        dir.path(),
        8,
        16,
        2,
        256,
        16,
        &[3, 99],
        5120,
        17408,
        5,
        64,
        128,
        &["fc"],
    );

    match read(&path) {
        Err(ConfigError::CaptureOutOfRange {
            id,
            num_target_layers,
        }) => {
            assert_eq!(id, 99);
            assert_eq!(num_target_layers, 64, "the message cites the configuration");
        }
        other => panic!("an out-of-range capture layer is refused, got {other:?}"),
    }
}

#[test]
fn a_repeated_capture_layer_is_refused() {
    let dir = TempDir::new("config-capture-dup");
    let path = write_config(
        dir.path(),
        8,
        16,
        2,
        256,
        16,
        &[3, 9, 3],
        5120,
        17408,
        5,
        64,
        128,
        &["fc"],
    );

    match read(&path) {
        Err(ConfigError::DuplicateCapture { id }) => assert_eq!(id, 3),
        other => panic!("a repeated capture layer is refused, got {other:?}"),
    }
}

#[test]
fn an_empty_capture_list_is_refused() {
    let dir = TempDir::new("config-capture-empty");
    let path = write_config(
        dir.path(),
        8,
        16,
        2,
        256,
        16,
        &[],
        5120,
        17408,
        5,
        64,
        128,
        &["fc"],
    );

    match read(&path) {
        Err(ConfigError::Invalid { field, .. }) => assert_eq!(field, "target_layer_ids"),
        other => panic!("an empty capture list is refused, got {other:?}"),
    }
}

#[test]
fn a_hidden_size_that_does_not_divide_into_conv_groups_is_refused() {
    let dir = TempDir::new("config-conv-groups");
    // 100 is not a whole number of groups of 16.
    let path = write_config(
        dir.path(),
        8,
        16,
        2,
        256,
        16,
        &[3],
        100,
        17408,
        5,
        64,
        128,
        &["fc"],
    );

    match read(&path) {
        Err(ConfigError::Invalid { field, .. }) => assert_eq!(field, "hidden_size"),
        other => panic!("an indivisible hidden size is refused, got {other:?}"),
    }
}

#[test]
fn an_unsupported_quantization_format_is_refused_and_names_what_it_found() {
    let dir = TempDir::new("config-fmt");
    let mut value = support::default_config_value();
    let quantization = value
        .get_mut("quantization_config")
        .and_then(serde_json::Value::as_object_mut)
        .expect("the default carries quantization_config");
    quantization.insert("fmt".into(), serde_json::json!("fp8_e5m2"));
    quantization.insert("quant_method".into(), serde_json::json!("int8"));
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Unsupported { field, found }) => {
            assert_eq!(field, "quantization_config.fmt");
            assert_eq!(found, "fp8_e5m2", "the message names the value found");
        }
        other => panic!("an unsupported format is refused, got {other:?}"),
    }
}

#[test]
fn an_unsupported_quantization_method_is_refused() {
    let dir = TempDir::new("config-method");
    let mut value = support::default_config_value();
    value["quantization_config"]["quant_method"] = serde_json::json!("int8");
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Unsupported { field, found }) => {
            assert_eq!(field, "quantization_config.quant_method");
            assert_eq!(found, "int8");
        }
        other => panic!("an unsupported method is refused, got {other:?}"),
    }
}

#[test]
fn a_scale_format_this_crate_cannot_read_is_refused() {
    let dir = TempDir::new("config-scale-fmt");
    let mut value = support::default_config_value();
    value["quantization_config"]["scale_fmt"] = serde_json::json!("bfloat16");
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Unsupported { field, found }) => {
            assert_eq!(field, "quantization_config.scale_fmt");
            assert_eq!(found, "bfloat16");
        }
        other => panic!("an unsupported scale format is refused, got {other:?}"),
    }
}

#[test]
fn a_block_that_is_not_a_pair_is_refused() {
    let dir = TempDir::new("config-block-shape");
    let mut value = support::default_config_value();
    value["quantization_config"]["weight_block_size"] = serde_json::json!([128]);
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Invalid { field, .. }) => {
            assert_eq!(field, "quantization_config.weight_block_size")
        }
        other => panic!("a block that is not a pair is refused, got {other:?}"),
    }
}

#[test]
fn a_zero_block_edge_is_refused_by_the_axis_that_declares_it() {
    let dir = TempDir::new("config-block-zero");
    let mut value = support::default_config_value();
    value["quantization_config"]["weight_block_size"] = serde_json::json!([128, 0]);
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Invalid {
            field,
            value: found,
            ..
        }) => {
            assert_eq!(field, "quantization_config.weight_block_size[1]");
            assert_eq!(found, "0");
        }
        other => panic!("a zero block edge is refused, got {other:?}"),
    }
}

#[test]
fn a_missing_field_is_refused_by_name() {
    let dir = TempDir::new("config-missing");
    let mut value = support::default_config_value();
    value["dflash_config"]
        .as_object_mut()
        .expect("dflash_config is an object")
        .remove("selector_top_k");
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Parse { message, .. }) => {
            assert!(message.contains("selector_top_k"), "message was {message}")
        }
        other => panic!("a missing field is refused, got {other:?}"),
    }
}

#[test]
fn an_unquantized_bf16_checkpoint_loads_without_quantization_config() {
    let dir = TempDir::new("config-unquantized-bf16");
    let mut value = support::default_config_value();
    value
        .as_object_mut()
        .expect("config is an object")
        .remove("quantization_config");
    let path = support::write_config_value(dir.path(), &value);

    let config = read(&path).expect("unquantized BF16 DFlash2 config should load");
    assert!(config.quant.is_unquantized());
    assert_eq!(config.quant.weight_block_size, [0, 0]);
    assert!(config.quant.retained_modules.is_empty());
}

#[test]
fn unknown_fields_are_ignored_so_a_producer_revision_does_not_break_the_load() {
    let dir = TempDir::new("config-unknown");
    let mut value = support::default_config_value();
    value["a_field_this_crate_never_reads"] = serde_json::json!({"nested": [1, 2, 3]});
    value["dflash_config"]["a_nested_unknown"] = serde_json::json!("ignored");
    let path = support::write_config_value(dir.path(), &value);

    assert!(
        read(&path).is_ok(),
        "an unknown field does not stop the load"
    );
}

#[test]
fn the_capture_projection_width_is_a_whole_number_of_captured_layers() {
    let dir = TempDir::new("config-capture-width");
    let config = load(&dir).expect("a supported configuration loads");

    // Five captured layers mixing to 25600 leaves 5120 each.
    assert_eq!(config.capture_width(25600).expect("divides"), 5120);
    assert!(matches!(
        config.capture_width(25601),
        Err(ConfigError::CaptureWidth {
            projection_input: 25601,
            capture_layers: 5
        })
    ));
}

#[test]
fn the_attention_rope_and_mask_fields_are_read_not_assumed() {
    let dir = TempDir::new("config-attention-fields");
    let config = load(&dir).expect("a supported configuration loads");

    assert_eq!(config.rope_theta, 10_000_000.0, "the angle base is read");
    assert_eq!(config.sliding_window, 2048, "the window is read");
    assert_eq!(config.mask_token_id, 248_070, "the mask token is read");
    assert_eq!(config.attention_heads.query, 32, "query heads are read");
    assert_eq!(config.attention_heads.kv, 8, "key-value heads are read");
}

#[test]
fn a_row_position_is_the_anchor_plus_its_offset() {
    let dir = TempDir::new("config-row-position");
    let config = load(&dir).expect("a supported configuration loads");

    assert_eq!(config.row_position(100, 0), 100, "the anchor sits at it");
    assert_eq!(
        config.row_position(100, 1),
        101,
        "the first proposal follows"
    );
    assert_eq!(
        config.row_position(100, config.max_proposals()),
        107,
        "the last of seven proposals follows the anchor"
    );
}

#[test]
fn a_checkpoint_without_a_rotary_embedding_is_refused_by_name() {
    let dir = TempDir::new("config-no-rope");
    let mut value = support::default_config_value();
    value
        .as_object_mut()
        .expect("the default is an object")
        .remove("rope_parameters");
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Missing { field, .. }) => {
            assert_eq!(field, "rope_parameters", "the field is named")
        }
        other => panic!("a missing rotary embedding is refused, got {other:?}"),
    }
}

#[test]
fn a_flat_rope_theta_is_read_for_a_checkpoint_that_states_one() {
    let dir = TempDir::new("config-flat-rope");
    let mut value = support::default_config_value();
    let object = value.as_object_mut().expect("the default is an object");
    object.remove("rope_parameters");
    object.insert("rope_theta".to_string(), serde_json::json!(500_000.0));
    let path = support::write_config_value(dir.path(), &value);

    let config = read(&path).expect("the older flat form still loads");
    assert_eq!(config.rope_theta, 500_000.0);
}

#[test]
fn a_scaled_rotary_embedding_is_refused_rather_than_run_as_the_default() {
    let dir = TempDir::new("config-scaled-rope");
    let mut value = support::default_config_value();
    value["rope_parameters"]["rope_type"] = serde_json::json!("yarn");
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Unsupported { field, found }) => {
            assert_eq!(field, "rope_parameters.rope_type");
            assert_eq!(found, "yarn");
        }
        other => panic!("a scaled rotation is refused, got {other:?}"),
    }
}

#[test]
fn a_zero_angle_base_is_refused() {
    let dir = TempDir::new("config-rope-zero");
    let mut value = support::default_config_value();
    value["rope_parameters"]["rope_theta"] = serde_json::json!(0.0);
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Invalid { field, .. }) => {
            assert_eq!(field, "rope_parameters.rope_theta")
        }
        other => panic!("a zero angle base is refused, got {other:?}"),
    }
}

#[test]
fn a_mask_token_outside_the_vocabulary_is_refused() {
    let dir = TempDir::new("config-mask-range");
    let mut value = support::default_config_value();
    value["dflash_config"]["mask_token_id"] = serde_json::json!(248_320_u64);
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::MaskTokenOutOfRange { id, vocab_size }) => {
            assert_eq!(id, 248_320);
            assert_eq!(vocab_size, 248_320);
        }
        other => panic!("an out-of-vocabulary mask token is refused, got {other:?}"),
    }
}

#[test]
fn a_missing_mask_token_is_refused_by_name() {
    let dir = TempDir::new("config-no-mask");
    let mut value = support::default_config_value();
    value["dflash_config"]
        .as_object_mut()
        .expect("the default carries dflash_config")
        .remove("mask_token_id");
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Missing { field, .. }) => {
            assert_eq!(field, "dflash_config.mask_token_id")
        }
        other => panic!("a missing mask token is refused, got {other:?}"),
    }
}

#[test]
fn a_zero_head_count_is_refused() {
    let dir = TempDir::new("config-zero-heads");
    let mut value = support::default_config_value();
    value["num_key_value_heads"] = serde_json::json!(0);
    let path = support::write_config_value(dir.path(), &value);

    match read(&path) {
        Err(ConfigError::Invalid { field, .. }) => {
            assert_eq!(field, "num_key_value_heads")
        }
        other => panic!("a zero head count is refused, got {other:?}"),
    }
}

#[test]
fn a_sibling_checkpoint_carries_its_own_rope_and_window() {
    let dir = TempDir::new("config-sibling");
    let mut value = support::default_config_value();
    value["sliding_window"] = serde_json::json!(4096);
    value["rope_parameters"]["rope_theta"] = serde_json::json!(1_000_000.0);
    value["dflash_config"]["mask_token_id"] = serde_json::json!(7_u64);
    value["num_attention_heads"] = serde_json::json!(16);
    value["num_key_value_heads"] = serde_json::json!(4);
    let path = support::write_config_value(dir.path(), &value);

    let config = read(&path).expect("a sibling configuration loads");
    assert_eq!(config.sliding_window, 4096);
    assert_eq!(config.rope_theta, 1_000_000.0);
    assert_eq!(config.mask_token_id, 7);
    assert_eq!(config.attention_heads.query, 16);
    assert_eq!(config.attention_heads.kv, 4);
}

#[test]
fn the_rotary_pair_count_follows_the_head_dimension() {
    let dir = TempDir::new("config-rope-pairs");
    let config = load(&dir).expect("a supported configuration loads");

    assert_eq!(config.rope_pairs(128).expect("128 is a whole number"), 64);
    assert!(
        matches!(
            config.rope_pairs(127),
            Err(ConfigError::Invalid {
                field: "head_dim",
                ..
            })
        ),
        "an odd head dimension is not a whole number of rotary pairs"
    );
}

#[test]
fn inkling_post_final_norm_capture_and_after_correction_softcap_load_cleanly() {
    let dir = TempDir::new("config-inkling-dflash2");
    let mut value = support::default_config_value();
    value["hidden_size"] = serde_json::json!(2304);
    value["intermediate_size"] = serde_json::json!(6912);
    value["num_target_layers"] = serde_json::json!(48);
    value["vocab_size"] = serde_json::json!(201024);
    value["rope_parameters"]["rope_theta"] = serde_json::json!(10000.0);
    value.as_object_mut().unwrap().remove("quantization_config");
    value["dflash_config"]["mask_token_id"] = serde_json::json!(200056_u64);
    value["dflash_config"]["target_layer_ids"] = serde_json::json!([5, 23, 41, 48]);
    value["dflash_config"]["final_logit_softcapping"] = serde_json::json!(30.0);
    value["dflash_config"]["selector_softcap_mode"] = serde_json::json!("after_correction");
    let path = support::write_config_value(dir.path(), &value);

    let config = read(&path).expect("Inkling-2-Mini DFlash2 configuration loads");
    assert_eq!(config.target_layer_ids, vec![5, 23, 41, 48]);
    assert_eq!(config.final_logit_softcapping, Some(30.0));
    assert_eq!(
        config.selector_softcap_mode,
        dflash2::SelectorSoftcapMode::AfterCorrection
    );

    // Out-of-bounds `49 > num_target_layers (48)` is still refused:
    let mut bad_layer = value.clone();
    bad_layer["dflash_config"]["target_layer_ids"] = serde_json::json!([5, 23, 41, 49]);
    let bad_layer_path = support::write_config_value(dir.path(), &bad_layer);
    assert!(matches!(
        read(&bad_layer_path),
        Err(ConfigError::CaptureOutOfRange {
            id: 49,
            num_target_layers: 48
        })
    ));

    // Invalid softcap mode and non-positive softcap scale are refused:
    let mut bad_mode = value.clone();
    bad_mode["dflash_config"]["selector_softcap_mode"] = serde_json::json!("unknown_mode");
    let bad_mode_path = support::write_config_value(dir.path(), &bad_mode);
    assert!(matches!(
        read(&bad_mode_path),
        Err(ConfigError::Unsupported {
            field: "dflash_config.selector_softcap_mode",
            ..
        })
    ));

    let mut bad_cap = value;
    bad_cap["dflash_config"]["final_logit_softcapping"] = serde_json::json!(0.0);
    let bad_cap_path = support::write_config_value(dir.path(), &bad_cap);
    assert!(matches!(
        read(&bad_cap_path),
        Err(ConfigError::Invalid {
            field: "dflash_config.final_logit_softcapping",
            ..
        })
    ));

    // Verify `before_correction` vs `after_correction` selector scoring arithmetic:
    let unary = [45.0f32, 10.0];
    let pairs = [-20.0f32, 20.0, 0.0, 0.0];
    let after = dflash2::combine_selector_scores_with_softcap(
        &unary,
        &pairs,
        1,
        2,
        Some(30.0),
        dflash2::SelectorSoftcapMode::AfterCorrection,
    );
    let before = dflash2::combine_selector_scores_with_softcap(
        &unary,
        &pairs,
        1,
        2,
        Some(30.0),
        dflash2::SelectorSoftcapMode::BeforeCorrection,
    );
    let want_after_0 = 30.0f32 * (25.0f32 / 30.0).tanh();
    let want_before_0 = 30.0f32 * (45.0f32 / 30.0).tanh() - 20.0;
    assert!((after[0] - want_after_0).abs() < 1e-6);
    assert!((before[0] - want_before_0).abs() < 1e-6);
    assert!(
        (after[0] - before[0]).abs() > 1.0,
        "after_correction and before_correction produce distinct scores under large pair terms"
    );
}

#[test]
fn null_num_target_layers_derives_from_capture_list_and_preserves_causal_gqa8() {
    let dir = TempDir::new("config-qwen4-dflash2");
    let mut value = support::default_config_value();
    value["hidden_size"] = serde_json::json!(2048);
    value["intermediate_size"] = serde_json::json!(6144);
    value["num_attention_heads"] = serde_json::json!(16);
    value["num_key_value_heads"] = serde_json::json!(2);
    value["num_target_layers"] = serde_json::Value::Null;
    value["is_causal"] = serde_json::json!(true);
    value.as_object_mut().unwrap().remove("quantization_config");
    value["dflash_config"]["num_target_layers"] = serde_json::Value::Null;
    value["dflash_config"]["mask_token_id"] = serde_json::json!(248_077_u64);
    value["dflash_config"]["target_layer_ids"] = serde_json::json!([19, 23, 27, 31, 35]);
    let path = support::write_config_value(dir.path(), &value);

    let config = read(&path).expect("null num_target_layers and GQA-8 causal config loads");
    assert_eq!(config.num_target_layers, 36);
    assert!(config.is_causal);
    assert_eq!(config.attention_heads.query, 16);
    assert_eq!(config.attention_heads.kv, 2);
    assert_eq!(config.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(config.mask_token_id, 248_077);
}

#[test]
fn muse_glimmer_assistant_geometry_loads_as_unquantized_bf16() {
    let dir = TempDir::new("config-muse-glimmer-dflash2");
    let mut value = support::default_config_value();
    value["hidden_size"] = serde_json::json!(6656);
    value["intermediate_size"] = serde_json::json!(19968);
    value["num_hidden_layers"] = serde_json::json!(5);
    value["num_attention_heads"] = serde_json::json!(32);
    value["num_key_value_heads"] = serde_json::json!(8);
    value["num_target_layers"] = serde_json::json!(52);
    value["sliding_window"] = serde_json::json!(2048);
    value["vocab_size"] = serde_json::json!(202_048);
    value
        .as_object_mut()
        .expect("config is an object")
        .remove("quantization_config");
    value["dflash_config"]["block_size"] = serde_json::json!(16);
    value["dflash_config"]["conv_group_size"] = serde_json::json!(16);
    value["dflash_config"]["conv_kernel_size"] = serde_json::json!(2);
    value["dflash_config"]["mask_token_id"] = serde_json::json!(201_818_u64);
    value["dflash_config"]["selector_rank"] = serde_json::json!(256);
    value["dflash_config"]["selector_top_k"] = serde_json::json!(16);
    value["dflash_config"]["target_layer_ids"] = serde_json::json!([1, 13, 25, 37, 49]);
    let path = support::write_config_value(dir.path(), &value);

    let config = read(&path).expect("Muse-Glimmer-1.5-30B-assistant config loads");
    assert_eq!(config.hidden_size, 6656);
    assert_eq!(config.intermediate_size, 19968);
    assert_eq!(config.num_hidden_layers, 5);
    assert_eq!(config.attention_heads.query, 32);
    assert_eq!(config.attention_heads.kv, 8);
    assert_eq!(config.num_target_layers, 52);
    assert_eq!(config.sliding_window, 2048);
    assert_eq!(config.vocab_size, 202_048);
    assert_eq!(config.block_size, 16);
    assert_eq!(config.max_proposals(), 15);
    assert_eq!(config.conv_group_size, 16);
    assert_eq!(config.conv_kernel_size, 2);
    assert_eq!(config.mask_token_id, 201_818);
    assert_eq!(config.selector_rank, 256);
    assert_eq!(config.selector_top_k, 16);
    assert_eq!(config.target_layer_ids, vec![1, 13, 25, 37, 49]);
    assert!(config.quant.is_unquantized());
    assert_eq!(config.final_logit_softcapping, None);
    assert_eq!(
        config.selector_softcap_mode,
        dflash2::SelectorSoftcapMode::BeforeCorrection
    );
}

#[test]
fn unsupported_or_mismatched_scoring_keys_fail_closed() {
    let dir = TempDir::new("config-fail-closed-scoring");
    let base = support::default_config_value();

    // Multiplicative identity keys: any non-1.0 value must be rejected.
    let multiplicative_keys = [
        "output_multiplier",
        "logit_scale",
        "qk_scale_factor",
        "embedding_scale",
        "embed_scale",
        "output_scale",
    ];
    for key in multiplicative_keys {
        for bad in [
            serde_json::json!(0.196_116_14),
            serde_json::json!(3.87),
            serde_json::json!(0.0),
            serde_json::json!(-1.0),
        ] {
            let mut top = base.clone();
            top[key] = bad.clone();
            let path = support::write_config_value(dir.path(), &top);
            assert!(
                matches!(read(&path), Err(ConfigError::Unsupported { field, .. }) if field == key),
                "top-level {key}={bad} must fail closed"
            );

            let mut nested = base.clone();
            nested["dflash_config"][key] = bad.clone();
            let path = support::write_config_value(dir.path(), &nested);
            let want_field = format!("dflash_config.{key}");
            assert!(
                matches!(read(&path), Err(ConfigError::Unsupported { field, .. }) if field == want_field),
                "dflash_config.{key}={bad} must fail closed"
            );
        }
    }

    // Top-level final_logit_softcapping and attn softcapping keys fail closed for any non-null value.
    for (field_name, top_only) in [
        ("final_logit_softcapping", true),
        ("attn_logit_softcapping", false),
        ("attention_logit_softcapping", false),
    ] {
        for bad in [serde_json::json!(20.0), serde_json::json!(0.0)] {
            let mut top = base.clone();
            top[field_name] = bad.clone();
            let path = support::write_config_value(dir.path(), &top);
            assert!(
                matches!(read(&path), Err(ConfigError::Unsupported { field, .. }) if field == field_name),
                "top-level {field_name}={bad} must fail closed"
            );

            if !top_only {
                let mut nested = base.clone();
                nested["dflash_config"][field_name] = bad.clone();
                let path = support::write_config_value(dir.path(), &nested);
                let want_field = format!("dflash_config.{field_name}");
                assert!(
                    matches!(read(&path), Err(ConfigError::Unsupported { field, .. }) if field == want_field),
                    "dflash_config.{field_name}={bad} must fail closed"
                );
            }
        }
    }

    // Boolean scaling/norm flags must reject `true`.
    for key in ["scale_embeddings", "embedding_norm", "draft_embedding_norm"] {
        let mut top = base.clone();
        top[key] = serde_json::json!(true);
        let path = support::write_config_value(dir.path(), &top);
        assert!(
            matches!(read(&path), Err(ConfigError::Unsupported { field, .. }) if field == key),
            "top-level {key}=true must fail closed"
        );

        let mut nested = base.clone();
        nested["dflash_config"][key] = serde_json::json!(true);
        let path = support::write_config_value(dir.path(), &nested);
        let want_field = format!("dflash_config.{key}");
        assert!(
            matches!(read(&path), Err(ConfigError::Unsupported { field, .. }) if field == want_field),
            "dflash_config.{key}=true must fail closed"
        );
    }

    // Misplaced top-level selector_softcap_mode must fail closed.
    let mut misplaced = base.clone();
    misplaced["selector_softcap_mode"] = serde_json::json!("after_correction");
    let path = support::write_config_value(dir.path(), &misplaced);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Unsupported {
                field: "selector_softcap_mode",
                ..
            })
        ),
        "top-level selector_softcap_mode must fail closed"
    );
}

#[test]
fn neutral_and_null_scoring_keys_are_accepted() {
    let dir = TempDir::new("config-neutral-scoring");
    let mut value = support::default_config_value();
    value["output_multiplier"] = serde_json::json!(1.0);
    value["logit_scale"] = serde_json::json!(1.0);
    value["qk_scale_factor"] = serde_json::json!(1.0);
    value["embedding_scale"] = serde_json::json!(1.0);
    value["embed_scale"] = serde_json::json!(1.0);
    value["output_scale"] = serde_json::json!(1.0);
    value["final_logit_softcapping"] = serde_json::Value::Null;
    value["attn_logit_softcapping"] = serde_json::Value::Null;
    value["attention_logit_softcapping"] = serde_json::Value::Null;
    value["scale_embeddings"] = serde_json::json!(false);
    value["embedding_norm"] = serde_json::json!(false);
    value["draft_embedding_norm"] = serde_json::json!(false);
    value["selector_softcap_mode"] = serde_json::Value::Null;
    value["dflash_config"]["output_multiplier"] = serde_json::json!(1.0);
    value["dflash_config"]["qk_scale_factor"] = serde_json::json!(1.0);
    value["dflash_config"]["attn_logit_softcapping"] = serde_json::Value::Null;
    value["dflash_config"]["scale_embeddings"] = serde_json::json!(false);
    value["dflash_config"]["embedding_norm"] = serde_json::json!(false);
    value["dflash_config"]["draft_embedding_norm"] = serde_json::json!(false);
    let path = support::write_config_value(dir.path(), &value);

    read(&path).expect("neutral/null scoring keys must be accepted");
}

#[test]
fn mixed_layer_types_no_rope_layers_and_block_readout_tap_mode_parse_and_validate() {
    let dir = TempDir::new("config-mixed-nope-tap");
    let mut value = support::default_config_value();
    value["num_hidden_layers"] = serde_json::json!(5);
    value["num_attention_heads"] = serde_json::json!(24);
    value["num_key_value_heads"] = serde_json::json!(8);
    value["sliding_window"] = serde_json::json!(4096);
    value["layer_types"] = serde_json::json!([
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention"
    ]);
    value["no_rope_layers"] = serde_json::json!([4]);
    value["dflash_config"]["block_size"] = serde_json::json!(16);
    value["dflash_config"]["conv_kernel_size"] = serde_json::json!(4);
    value["dflash_config"]["mask_token_id"] = serde_json::json!(999);
    value["dflash_config"]["target_layer_ids"] = serde_json::json!([0, 10, 19, 29, 39]);
    value["dflash_config"]["tap_mode"] = serde_json::json!("block_readout");

    let path = support::write_config_value(dir.path(), &value);
    let cfg = read(&path).expect("mixed layer_types + no_rope_layers + block_readout must parse");

    assert_eq!(cfg.tap_mode(), dflash2::DflashTapMode::BlockReadout);
    assert_eq!(cfg.target_layer_ids(), &[0, 10, 19, 29, 39]);
    assert_eq!(cfg.mask_token_id(), 999);
    assert!(cfg.has_full_attention_layers());
    for l in 0..4 {
        assert!(cfg.layer_uses_rope(l), "layer {l} must use RoPE");
        assert!(
            !cfg.layer_is_full_attention(l),
            "layer {l} must be sliding_attention"
        );
    }
    assert!(!cfg.layer_uses_rope(4), "layer 4 must skip RoPE (NoPE)");
    assert!(
        cfg.layer_is_full_attention(4),
        "layer 4 must be full_attention"
    );
    assert_eq!(
        cfg.layer_types,
        Some(vec![
            dflash2::DflashLayerType::SlidingAttention,
            dflash2::DflashLayerType::SlidingAttention,
            dflash2::DflashLayerType::SlidingAttention,
            dflash2::DflashLayerType::SlidingAttention,
            dflash2::DflashLayerType::FullAttention,
        ])
    );
    assert_eq!(cfg.no_rope_layers, vec![4]);
}

#[test]
fn omitted_layer_types_no_rope_and_tap_mode_preserve_defaults() {
    let dir = TempDir::new("config-mixed-defaults");
    let cfg = load(&dir).expect("default config must parse");
    assert_eq!(cfg.tap_mode(), dflash2::DflashTapMode::Default);
    assert!(!cfg.has_full_attention_layers());
    assert!(cfg.layer_types.is_none());
    assert!(cfg.no_rope_layers.is_empty());
    for l in 0..cfg.num_hidden_layers {
        assert!(cfg.layer_uses_rope(l));
        assert!(!cfg.layer_is_full_attention(l));
    }
}

#[test]
fn mixed_config_fields_fail_closed_on_invalid_values() {
    let dir = TempDir::new("config-mixed-fail-closed");
    let base = support::default_config_value();

    // 1. Unknown tap_mode (both inside dflash_config and top-level).
    let mut bad_tap = base.clone();
    bad_tap["dflash_config"]["tap_mode"] = serde_json::json!("unknown_tap");
    let path = support::write_config_value(dir.path(), &bad_tap);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Unsupported {
                field: "dflash_config.tap_mode",
                ..
            })
        ),
        "unknown dflash_config.tap_mode must fail closed"
    );

    let mut bad_top_tap = base.clone();
    bad_top_tap["tap_mode"] = serde_json::json!("residual_magic");
    let path = support::write_config_value(dir.path(), &bad_top_tap);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Unsupported {
                field: "dflash_config.tap_mode",
                ..
            })
        ),
        "unknown top-level tap_mode must fail closed"
    );

    // 2. Out-of-range no_rope_layers (>= num_hidden_layers).
    for bad_idx in [5usize, 99usize] {
        let mut bad_nope = base.clone();
        bad_nope["no_rope_layers"] = serde_json::json!([bad_idx]);
        let path = support::write_config_value(dir.path(), &bad_nope);
        assert!(
            matches!(
                read(&path),
                Err(ConfigError::Invalid {
                    field: "no_rope_layers",
                    ..
                })
            ),
            "out-of-range no_rope_layers=[{bad_idx}] must fail closed"
        );
    }

    // 3. Unknown layer_types entry.
    let mut bad_type = base.clone();
    bad_type["layer_types"] = serde_json::json!([
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "linear_attention"
    ]);
    let path = support::write_config_value(dir.path(), &bad_type);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Unsupported {
                field: "layer_types",
                ..
            })
        ),
        "unknown layer_types entry must fail closed"
    );

    // 4. Wrong layer_types length (!= num_hidden_layers).
    for wrong in [
        serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention"
        ]),
        serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ]),
    ] {
        let mut bad_len = base.clone();
        bad_len["layer_types"] = wrong;
        let path = support::write_config_value(dir.path(), &bad_len);
        assert!(
            matches!(
                read(&path),
                Err(ConfigError::Invalid {
                    field: "layer_types",
                    ..
                })
            ),
            "layer_types length != num_hidden_layers must fail closed"
        );
    }
}

#[test]
fn dual_location_mixed_config_keys_reject_conflicts_and_shadowed_invalids() {
    let dir = TempDir::new("config-dual-location-conflicts");
    let base = support::default_config_value();

    // 1. Conflicting top-level vs dflash_config.layer_types must fail closed.
    let mut conflict_lt = base.clone();
    conflict_lt["layer_types"] = serde_json::json!([
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention"
    ]);
    conflict_lt["dflash_config"]["layer_types"] = serde_json::json!([
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention"
    ]);
    let path = support::write_config_value(dir.path(), &conflict_lt);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Invalid {
                field: "layer_types",
                ..
            })
        ),
        "conflicting top-level and dflash_config.layer_types must fail closed"
    );

    // 2. Shadowed invalid nested layer_types must NOT be silently ignored.
    let mut shadowed_lt = base.clone();
    shadowed_lt["layer_types"] = serde_json::json!([
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention"
    ]);
    shadowed_lt["dflash_config"]["layer_types"] = serde_json::json!(["bogus"]);
    let path = support::write_config_value(dir.path(), &shadowed_lt);
    assert!(
        read(&path).is_err(),
        "invalid nested dflash_config.layer_types must not be shadowed by valid top-level"
    );

    // 3. Conflicting top-level vs dflash_config.no_rope_layers must fail closed.
    let mut conflict_nope = base.clone();
    conflict_nope["no_rope_layers"] = serde_json::json!([4]);
    conflict_nope["dflash_config"]["no_rope_layers"] = serde_json::json!([3]);
    let path = support::write_config_value(dir.path(), &conflict_nope);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Invalid {
                field: "no_rope_layers",
                ..
            })
        ),
        "conflicting top-level and dflash_config.no_rope_layers must fail closed"
    );

    // 4. Shadowed invalid nested no_rope_layers must fail closed.
    let mut shadowed_nope = base.clone();
    shadowed_nope["no_rope_layers"] = serde_json::json!([4]);
    shadowed_nope["dflash_config"]["no_rope_layers"] = serde_json::json!([99]);
    let path = support::write_config_value(dir.path(), &shadowed_nope);
    assert!(
        read(&path).is_err(),
        "out-of-range nested dflash_config.no_rope_layers must not be shadowed"
    );

    // 5. Conflicting top-level vs dflash_config.tap_mode must fail closed.
    let mut conflict_tap = base.clone();
    conflict_tap["tap_mode"] = serde_json::json!("default");
    conflict_tap["dflash_config"]["tap_mode"] = serde_json::json!("block_readout");
    let path = support::write_config_value(dir.path(), &conflict_tap);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Invalid {
                field: "dflash_config.tap_mode",
                ..
            })
        ),
        "conflicting top-level and dflash_config.tap_mode must fail closed"
    );

    // 6. Shadowed invalid top-level tap_mode must fail closed.
    let mut shadowed_tap = base.clone();
    shadowed_tap["tap_mode"] = serde_json::json!("bogus_tap");
    shadowed_tap["dflash_config"]["tap_mode"] = serde_json::json!("block_readout");
    let path = support::write_config_value(dir.path(), &shadowed_tap);
    assert!(
        matches!(
            read(&path),
            Err(ConfigError::Unsupported {
                field: "dflash_config.tap_mode",
                ..
            })
        ),
        "invalid top-level tap_mode must not be shadowed by valid dflash_config.tap_mode"
    );

    // 7. Identical dual-location values must succeed.
    let mut identical = base.clone();
    identical["layer_types"] = serde_json::json!([
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention"
    ]);
    identical["dflash_config"]["layer_types"] = identical["layer_types"].clone();
    identical["no_rope_layers"] = serde_json::json!([4]);
    identical["dflash_config"]["no_rope_layers"] = serde_json::json!([4]);
    identical["tap_mode"] = serde_json::json!("block_readout");
    identical["dflash_config"]["tap_mode"] = serde_json::json!("block_readout");
    let path = support::write_config_value(dir.path(), &identical);
    let cfg = read(&path).expect("identical dual-location keys must be accepted");
    assert_eq!(cfg.tap_mode(), dflash2::DflashTapMode::BlockReadout);
    assert_eq!(cfg.no_rope_layers, vec![4]);
    assert!(cfg.layer_is_full_attention(4));
}
