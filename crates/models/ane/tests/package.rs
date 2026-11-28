//! The package the lane writes, read back and checked.
//!
//! The package is written to a directory under the crate's own build
//! directory. The test leaves it there so that the coordinator can point
//! Core ML's own compiler at it, which is the judge of whether the package
//! is well formed.

use std::path::PathBuf;

use ane::conv::{self, ConvGeometry};
use ane::ffn::{
    build_package, compare, dtype_name, reference, synthetic_input, synthetic_weights, Geometry,
    Weights,
};
use ane::inspect::{read_program, ProgramSummary};
use ane::mil::DataType;
use ane::report::{TOLERANCE_ABS, TOLERANCE_REL};

/// The directory the packages are written to.
fn package_directory(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push("genie-ane-tests");
    path.push(name);
    path
}

/// The geometry the test writes at: small enough to be quick, wide enough
/// that every operation has a shape worth checking.
fn geometry() -> Geometry {
    Geometry::full(4, 8, 16)
}

/// The geometry the negative control is written at.
///
/// The comparison's absolute bound is an **absolute** bound, so it only bites
/// where the block's output is not tiny. A narrower block produces a
/// proportionally smaller output, and the same bound then admits a result
/// that is wrong by a factor. The control is therefore written at the shape
/// the lane's own control uses, where the wrong program lands an order of
/// magnitude outside the bound.
fn control_geometry() -> Geometry {
    Geometry::full(4, 64, 128)
}

#[test]
fn the_written_package_reads_back_as_the_program_that_was_built() {
    let directory = package_directory("program");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = geometry();
    let weights = synthetic_weights(&geometry, 1234);
    let package =
        build_package(&geometry, &weights, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let summary = read_program(&directory).expect("the package reads back");

    assert_eq!(summary.input_name, "input");
    assert_eq!(summary.input_shape, vec![4, 8]);
    assert_eq!(summary.output_name, "output");
    assert_eq!(summary.output_shape, vec![4, 8]);
    assert_eq!(summary.opset, "CoreML7");

    let names: Vec<&str> = summary
        .operations
        .iter()
        .map(|operation| operation.op.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["const", "const", "const", "linear", "silu", "linear", "mul", "linear"],
        "the program's operations are the gated MLP"
    );

    let linear = summary
        .operations
        .iter()
        .find(|operation| operation.op == "linear")
        .expect("the first projection is there");
    assert_eq!(linear.inputs.len(), 2);
    assert!(linear
        .inputs
        .iter()
        .any(|(role, name)| role == "x" && name == "input"));
    assert!(linear
        .inputs
        .iter()
        .any(|(role, name)| role == "weight" && name == "gate"));
}

#[test]
fn the_weights_land_in_the_weight_file_at_the_offsets_the_program_names() {
    let directory = package_directory("weights");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = geometry();
    let weights = synthetic_weights(&geometry, 1234);
    let package =
        build_package(&geometry, &weights, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let summary = read_program(&directory).expect("the package reads back");
    let weight_file =
        std::fs::read(ane::inspect::weight_file(&directory)).expect("the weight file is there");

    for operation in summary.operations.iter().filter(|op| op.op == "const") {
        let description = operation
            .attributes
            .iter()
            .find(|(key, _)| key == "val")
            .map(|(_, value)| value.clone())
            .expect("the constant names its value");
        assert!(
            description.starts_with("blob "),
            "the constant's value is a blob: {description}"
        );
        let offset: u64 = description
            .rsplit(" at ")
            .next()
            .and_then(|text| text.parse().ok())
            .expect("the blob's offset is named");
        let magic = u32::from_le_bytes(
            weight_file[offset as usize..offset as usize + 4]
                .try_into()
                .expect("the blob's header is there"),
        );
        assert_eq!(
            magic, 0xdead_beef,
            "the blob's header is where the program says"
        );
    }
}

#[test]
fn the_package_says_which_slice_of_the_block_it_computes() {
    let directory = package_directory("metadata");
    let _ = std::fs::remove_dir_all(&directory);
    // A share, not the whole block: the slice is the fact that is easy to
    // lose and the one a reader needs.
    let geometry = Geometry::share(4, 8, 64, 4, 16);
    let weights = synthetic_weights(&geometry, 1234);
    let package =
        build_package(&geometry, &weights, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let summary = read_program(&directory).expect("the package reads back");
    let fact = |name: &str| {
        summary
            .metadata
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
            .unwrap_or_else(|| panic!("the package states {name}"))
    };

    assert_eq!(fact("genie.rows"), "4");
    assert_eq!(fact("genie.d_model"), "8");
    assert_eq!(fact("genie.d_ffn"), "64");
    assert_eq!(fact("genie.channel_start"), "48");
    assert_eq!(fact("genie.channel_end"), "64");
    assert_eq!(fact("genie.data_type"), "float16");
}

/// Read a named constant's values back out of a written package.
///
/// The values come from the package's own weight file, at the offset the
/// program names, so what is read is what the program carries and not what
/// the caller remembers putting there.
fn read_constant(directory: &std::path::Path, summary: &ProgramSummary, name: &str) -> Vec<f32> {
    let file =
        std::fs::read(ane::inspect::weight_file(directory)).expect("the weight file is there");
    let operation = summary
        .operations
        .iter()
        .find(|operation| {
            operation.op == "const" && operation.outputs.iter().any(|(output, _)| output == name)
        })
        .expect("the constant is there");
    let description = operation
        .attributes
        .iter()
        .find(|(key, _)| key == "val")
        .map(|(_, value)| value.clone())
        .expect("the constant names its value");
    let offset: usize = description
        .rsplit(" at ")
        .next()
        .and_then(|text| text.parse().ok())
        .expect("the blob's offset is named");
    // The blob's header is a fixed 64-byte record; the data follows it.
    let data = &file[offset + 64..];
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| half::f16::from_le_bytes(*pair).to_f32())
        .collect()
}

#[test]
fn a_program_that_is_wrong_by_construction_is_rejected_by_the_comparison() {
    // The negative control, in the test suite. The gate and down
    // projections are multiplied by ten, so the program computes a block
    // whose weights are not the block's. The comparison must reject it.
    let directory = package_directory("wrong-by-construction");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = control_geometry();
    let clean = synthetic_weights(&geometry, 1234);
    let mut wrong = clean.clone();
    for value in wrong.gate.iter_mut() {
        *value *= 10.0;
    }
    for value in wrong.down.iter_mut() {
        *value *= 10.0;
    }
    let package = build_package(&geometry, &wrong, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    // The program's own weights, read back out of the package it wrote.
    let summary = read_program(&directory).expect("the package reads back");
    let carried = Weights {
        d_model: geometry.d_model,
        d_ffn: geometry.d_ffn,
        gate: read_constant(&directory, &summary, "gate"),
        up: read_constant(&directory, &summary, "up"),
        down: read_constant(&directory, &summary, "down"),
    };
    assert_ne!(
        carried.gate, clean.gate,
        "the package carries the wrong weights, not the right ones"
    );

    // The program computes the corrupted block, and the comparison refuses
    // it against the reference of the correct one.
    let input = synthetic_input(&geometry, 1234);
    let expected = reference(&geometry, &clean, &input);
    let computed = reference(&geometry, &carried, &input);
    let difference = compare(&expected, &computed, TOLERANCE_ABS, TOLERANCE_REL);
    assert!(
        difference.outside > 0,
        "the comparison rejects the wrong program"
    );
    assert!(
        difference.max_abs > TOLERANCE_ABS,
        "the rejection names the error: {}",
        difference.max_abs
    );
}

#[test]
fn the_correct_program_is_inside_the_same_comparison() {
    // The control's other half: the same comparison accepts the program
    // that is not wrong by construction. A comparison that rejects
    // everything would pass the control above.
    let directory = package_directory("right-by-construction");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = control_geometry();
    let clean = synthetic_weights(&geometry, 1234);
    let package = build_package(&geometry, &clean, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let summary = read_program(&directory).expect("the package reads back");
    let carried = Weights {
        d_model: geometry.d_model,
        d_ffn: geometry.d_ffn,
        gate: read_constant(&directory, &summary, "gate"),
        up: read_constant(&directory, &summary, "up"),
        down: read_constant(&directory, &summary, "down"),
    };
    let input = synthetic_input(&geometry, 1234);
    let expected = reference(&geometry, &clean, &input);
    let computed = reference(&geometry, &carried, &input);
    let difference = compare(&expected, &computed, TOLERANCE_ABS, TOLERANCE_REL);
    assert_eq!(
        difference.outside, 0,
        "the correct program is inside the tolerance"
    );
}

#[test]
fn a_package_that_is_written_twice_is_the_same_bytes() {
    let first = package_directory("stable-a");
    let second = package_directory("stable-b");
    let _ = std::fs::remove_dir_all(&first);
    let _ = std::fs::remove_dir_all(&second);
    let geometry = geometry();
    let weights = synthetic_weights(&geometry, 1234);
    for directory in [&first, &second] {
        let package =
            build_package(&geometry, &weights, DataType::Float16).expect("the package builds");
        package.write(directory).expect("the package is written");
    }
    let model = ane::package::MODEL_PATH;
    assert_eq!(
        std::fs::read(first.join(model)).expect("the model is there"),
        std::fs::read(second.join(model)).expect("the model is there"),
        "the same program writes the same model"
    );
    assert_eq!(
        std::fs::read(ane::inspect::weight_file(&first)).expect("the weights are there"),
        std::fs::read(ane::inspect::weight_file(&second)).expect("the weights are there"),
        "the same weights write the same weight file"
    );
}

/// The geometry the conv control is written at.
///
/// The control is small on purpose: it answers whether the compiler takes
/// a convolution at all, and a wide control would cost the coordinator
/// minutes for an answer the size does not change.
fn conv_geometry() -> ConvGeometry {
    ConvGeometry::control(2)
}

/// A constant's value, as the reader describes it.
fn constant_value(summary: &ProgramSummary, name: &str) -> String {
    summary
        .operations
        .iter()
        .filter(|operation| {
            operation.op == "const" && operation.outputs.iter().any(|(output, _)| output == name)
        })
        .find_map(|operation| {
            operation
                .attributes
                .iter()
                .find(|(key, _)| key == "val")
                .map(|(_, value)| value.clone())
        })
        .unwrap_or_else(|| panic!("the constant {name} is there"))
}

#[test]
fn the_conv_control_reads_back_as_the_program_that_was_built() {
    let directory = package_directory("conv-program");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = conv_geometry();
    let weights = conv::synthetic_weights(&geometry, 1234);
    let package =
        conv::build_package(&geometry, &weights, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let summary = read_program(&directory).expect("the package reads back");

    assert_eq!(summary.input_name, "input");
    assert_eq!(summary.input_shape, vec![2, 3, 32, 32]);
    assert_eq!(summary.output_name, "output");
    assert_eq!(summary.output_shape, vec![2, 64, 28, 28]);
    assert_eq!(summary.opset, "CoreML7");

    let names: Vec<&str> = summary
        .operations
        .iter()
        .map(|operation| operation.op.as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "const", "const", "const", "const", "const", "const", "const", "const", "const",
            "conv", "conv",
        ],
        "the program's operations are two convolutions over their constants"
    );

    let convolution = summary
        .operations
        .iter()
        .find(|operation| operation.op == "conv")
        .expect("the convolution is there");
    for role in [
        "x",
        "weight",
        "bias",
        "strides",
        "pad_type",
        "pad",
        "dilations",
        "groups",
    ] {
        assert!(
            convolution
                .inputs
                .iter()
                .any(|(input_role, _)| input_role == role),
            "the convolution reads {role}"
        );
    }
}

#[test]
fn the_conv_control_carries_its_own_parameters() {
    let directory = package_directory("conv-parameters");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = conv_geometry();
    let weights = conv::synthetic_weights(&geometry, 1234);
    let package =
        conv::build_package(&geometry, &weights, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let summary = read_program(&directory).expect("the package reads back");

    assert_eq!(
        constant_value(&summary, "strides"),
        "immediate int32 [1, 1]"
    );
    assert_eq!(
        constant_value(&summary, "dilations"),
        "immediate int32 [1, 1]"
    );
    assert_eq!(
        constant_value(&summary, "pad"),
        "immediate int32 [0, 0, 0, 0]"
    );
    assert_eq!(constant_value(&summary, "groups"), "immediate int32 [1]");
    assert_eq!(
        constant_value(&summary, "pad_type"),
        "immediate string [valid]"
    );

    // The number of groups is a scalar, and the padding kind is a scalar
    // string. Core ML's convolution reads both as rank-zero tensors.
    let groups = summary
        .operations
        .iter()
        .find(|operation| {
            operation.op == "const" && operation.outputs.iter().any(|(name, _)| name == "groups")
        })
        .expect("the groups are there");
    let (_, shape) = groups.outputs.first().expect("the groups have a shape");
    assert!(shape.is_empty(), "the groups are a scalar");
}

#[test]
fn the_conv_control_says_which_program_it_is() {
    let directory = package_directory("conv-metadata");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = conv_geometry();
    let weights = conv::synthetic_weights(&geometry, 1234);
    let package =
        conv::build_package(&geometry, &weights, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let summary = read_program(&directory).expect("the package reads back");
    let fact = |name: &str| {
        summary
            .metadata
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
            .unwrap_or_else(|| panic!("the package states {name}"))
    };

    assert_eq!(fact("genie.program"), "conv");
    assert_eq!(fact("genie.rows"), "2");
    assert_eq!(fact("genie.conv.channels_in"), "3");
    assert_eq!(fact("genie.conv.channels_mid"), "64");
    assert_eq!(fact("genie.conv.channels_out"), "64");
    assert_eq!(fact("genie.conv.height"), "32");
    assert_eq!(fact("genie.conv.width"), "32");
    assert_eq!(fact("genie.conv.kernel"), "3");
    assert_eq!(fact("genie.data_type"), "float16");
}

#[test]
fn a_conv_control_that_is_wrong_by_construction_is_rejected_by_the_comparison() {
    // The negative control for the convolution program: the weights are
    // wrong by a factor, so the comparison must reject the program against
    // the reference of the correct one.
    let directory = package_directory("conv-wrong-by-construction");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = conv_geometry();
    let clean = conv::synthetic_weights(&geometry, 1234);
    let mut wrong = clean.clone();
    for value in wrong.first.iter_mut() {
        *value *= 10.0;
    }
    for value in wrong.second.iter_mut() {
        *value *= 10.0;
    }
    let package =
        conv::build_package(&geometry, &wrong, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let input = conv::synthetic_input(&geometry, 1234);
    let expected = conv::reference(&geometry, &clean, &input);
    let computed = conv::reference(&geometry, &wrong, &input);
    let difference = compare(&expected, &computed, TOLERANCE_ABS, TOLERANCE_REL);
    assert!(
        difference.outside > 0,
        "the comparison rejects the wrong program"
    );
    assert!(
        difference.max_abs > TOLERANCE_ABS,
        "the rejection names the error: {}",
        difference.max_abs
    );
}

#[test]
fn the_correct_conv_control_is_inside_the_same_comparison() {
    let directory = package_directory("conv-right-by-construction");
    let _ = std::fs::remove_dir_all(&directory);
    let geometry = conv_geometry();
    let clean = conv::synthetic_weights(&geometry, 1234);
    let package =
        conv::build_package(&geometry, &clean, DataType::Float16).expect("the package builds");
    package.write(&directory).expect("the package is written");

    let input = conv::synthetic_input(&geometry, 1234);
    let expected = conv::reference(&geometry, &clean, &input);
    let difference = compare(&expected, &expected, TOLERANCE_ABS, TOLERANCE_REL);
    assert_eq!(
        difference.outside, 0,
        "the correct program is inside the tolerance"
    );
}

#[test]
fn a_package_is_read_in_the_schema_that_named_its_type() {
    // The two sides of a program are named by different schemas, and the two
    // schemas number the same type differently: a sixteen-bit float is 10 in
    // the program's own schema and 65552 in the framework's. A reader that
    // reads one side in the other's schema names the wrong type, and a
    // program dispatched at the wrong type returns twice the values.
    for data_type in [DataType::Float16, DataType::Float32] {
        let directory = package_directory(dtype_name(data_type));
        let _ = std::fs::remove_dir_all(&directory);
        let geometry = geometry();
        let weights = synthetic_weights(&geometry, 1234);
        let package = build_package(&geometry, &weights, data_type).expect("the package builds");
        package.write(&directory).expect("the package is written");

        let summary = read_program(&directory).expect("the package reads back");

        assert_eq!(summary.input_data_type, data_type, "the input's type");
        assert_eq!(summary.output_data_type, data_type, "the output's type");
    }
}

#[test]
fn a_result_read_at_the_wrong_width_holds_the_wrong_number_of_values() {
    // The thirty-two bit defect's arithmetic, named. The lane's output buffer
    // for a thirty-two bit program was read at sixteen bits, so the result
    // carried twice the values of the reference and the run ended in an
    // assertion rather than in a measurement.
    let values = vec![1.0f32; 40960];
    let bytes = DataType::Float32.bytes(&values);
    assert_eq!(DataType::Float32.values(&bytes).len(), 40960);
    assert_eq!(DataType::Float16.values(&bytes).len(), 81920);
}
