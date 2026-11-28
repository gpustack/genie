//! Reading a written package back.
//!
//! The lane writes a Core ML package from Rust, and Core ML's own compiler
//! is the judge of whether the package is well formed. That judge is a
//! device-side tool, so the crate also carries a reader of its own: the
//! coordinator can confirm that the package on disk says what the harness
//! meant to write, and a test can check the writer against the reader
//! without a device.
//!
//! The reader understands the same subset of the MIL schema the writer
//! produces. It refuses a package that carries something it does not
//! understand rather than guessing.

use std::fs;
use std::path::{Path, PathBuf};

use crate::mil::DataType;
use crate::package::{MODEL_PATH, WEIGHT_DIRECTORY, WEIGHT_FILENAME};
use crate::proto::{fields as read_fields, first, packed_i32, repeated, DecodeError, Value};

/// A package that could not be read.
#[derive(Debug)]
pub enum InspectError {
    /// The package directory does not hold the parts a package holds.
    Missing {
        /// The path that was not there.
        path: PathBuf,
    },
    /// A part of the package could not be read.
    Io {
        /// The path that could not be read.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// A part of the package was not a message this reader understands.
    Malformed {
        /// Which part was malformed.
        part: String,
        /// What was wrong with it.
        cause: DecodeError,
    },
    /// A part of the package named an element type this reader does not know.
    ///
    /// The two schemas that carry a data type number them on their own
    /// scales, and a number from one of them names no type in the other. A
    /// reader that cannot say which type a program carries says so rather
    /// than guessing one, because a guess is read as a dispatch at the wrong
    /// precision.
    UnknownDataType {
        /// Which part named the type.
        part: String,
        /// The number that named it.
        code: i32,
    },
}

impl std::fmt::Display for InspectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing { path } => write!(f, "{} is not there", path.display()),
            Self::Io { path, cause } => write!(f, "{}: {cause}", path.display()),
            Self::Malformed { part, cause } => write!(f, "{part}: {cause}"),
            Self::UnknownDataType { part, code } => {
                write!(
                    f,
                    "{part} names the data type {code}, which is not one this reader knows"
                )
            }
        }
    }
}

impl std::error::Error for InspectError {}

/// One operation, as the package carries it.
#[derive(Debug, Clone, PartialEq)]
pub struct OperationSummary {
    /// The MIL operation name.
    pub op: String,
    /// The operation's inputs, as role and value name.
    pub inputs: Vec<(String, String)>,
    /// The operation's outputs, as name and shape.
    pub outputs: Vec<(String, Vec<u64>)>,
    /// The operation's attributes, as name and a short description.
    pub attributes: Vec<(String, String)>,
}

/// The program, as the package carries it.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgramSummary {
    /// The program's input name.
    pub input_name: String,
    /// The program's input shape.
    pub input_shape: Vec<u64>,
    /// The program's input element type.
    ///
    /// The program's own type is written in the MIL schema's code space, and
    /// the reader resolves it there. The reader refuses a code it does not
    /// know rather than naming a type it guessed.
    pub input_data_type: DataType,
    /// The program's output name.
    pub output_name: String,
    /// The program's output shape.
    pub output_shape: Vec<u64>,
    /// The program's output element type.
    ///
    /// The framework's own description of the output is written in the
    /// feature schema's code space, and the reader resolves it there. The
    /// two code spaces are different, and a program read in the wrong one
    /// is dispatched at the wrong precision.
    pub output_data_type: DataType,
    /// The opset the program is written against.
    pub opset: String,
    /// The operations, in order.
    pub operations: Vec<OperationSummary>,
    /// The facts about the program that are not in the graph.
    pub metadata: Vec<(String, String)>,
}

/// Read a package and describe the program it carries.
pub fn read_program(path: &Path) -> Result<ProgramSummary, InspectError> {
    let model_path = path.join(MODEL_PATH);
    let model = fs::read(&model_path).map_err(|cause| {
        if cause.kind() == std::io::ErrorKind::NotFound {
            InspectError::Missing {
                path: model_path.clone(),
            }
        } else {
            InspectError::Io {
                path: model_path.clone(),
                cause,
            }
        }
    })?;
    read_model(&model)
}

/// Read a model specification's bytes and describe the program it carries.
pub fn read_model(model: &[u8]) -> Result<ProgramSummary, InspectError> {
    let malformed = |cause: DecodeError| InspectError::Malformed {
        part: "the model specification".to_string(),
        cause,
    };
    let top = read_fields(model).map_err(malformed)?;
    let program =
        first(&top, 502)
            .and_then(Value::as_bytes)
            .ok_or_else(|| InspectError::Malformed {
                part: "the model specification carries no program".to_string(),
                cause: DecodeError::Truncated,
            })?;

    let program_fields = read_fields(program).map_err(malformed)?;

    // The program's functions are a map: each entry holds the function's
    // name and the function itself.
    let entry = repeated(&program_fields, 2)
        .first()
        .copied()
        .and_then(Value::as_bytes)
        .ok_or_else(|| InspectError::Malformed {
            part: "the program carries no function".to_string(),
            cause: DecodeError::Truncated,
        })?;
    let entry = read_fields(entry).map_err(malformed)?;
    let function =
        first(&entry, 2)
            .and_then(Value::as_bytes)
            .ok_or_else(|| InspectError::Malformed {
                part: "the function entry carries no function".to_string(),
                cause: DecodeError::Truncated,
            })?;
    let function_fields = read_fields(function).map_err(malformed)?;

    let input = first(&function_fields, 1)
        .and_then(Value::as_bytes)
        .ok_or_else(|| InspectError::Malformed {
            part: "the function carries no input".to_string(),
            cause: DecodeError::Truncated,
        })?;
    let input_fields = read_fields(input).map_err(malformed)?;
    let input_name = first(&input_fields, 1)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let (input_shape, input_data_type) = read_tensor_type(&input_fields)?;

    let opset = first(&function_fields, 2)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    // The function's blocks are a map too: each entry holds the opset and
    // the block for it.
    let entry = repeated(&function_fields, 3)
        .first()
        .copied()
        .and_then(Value::as_bytes)
        .ok_or_else(|| InspectError::Malformed {
            part: "the function carries no block".to_string(),
            cause: DecodeError::Truncated,
        })?;
    let entry = read_fields(entry).map_err(malformed)?;
    let block =
        first(&entry, 2)
            .and_then(Value::as_bytes)
            .ok_or_else(|| InspectError::Malformed {
                part: "the block entry carries no block".to_string(),
                cause: DecodeError::Truncated,
            })?;
    let block_fields = read_fields(block).map_err(malformed)?;
    let output_name = first(&block_fields, 2)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let mut operations = Vec::new();
    for operation in repeated(&block_fields, 3) {
        let operation = operation
            .as_bytes()
            .ok_or_else(|| InspectError::Malformed {
                part: "an operation is not a message".to_string(),
                cause: DecodeError::Truncated,
            })?;
        operations.push(read_operation(operation)?);
    }

    // The output's type is the model specification's own description of it,
    // which is what the framework reads the shape from.
    let (output_shape, output_data_type) = read_description_output(&top)?;

    Ok(ProgramSummary {
        metadata: read_metadata(&top)?,
        input_name,
        input_shape,
        input_data_type,
        output_name,
        output_shape,
        output_data_type,
        opset,
        operations,
    })
}

/// Read the model's own metadata.
fn read_metadata(top: &[crate::proto::Field]) -> Result<Vec<(String, String)>, InspectError> {
    let malformed = |cause: DecodeError| InspectError::Malformed {
        part: "the model specification's metadata".to_string(),
        cause,
    };
    let description = match first(top, 2).and_then(Value::as_bytes) {
        Some(description) => description,
        None => return Ok(Vec::new()),
    };
    let description = read_fields(description).map_err(malformed)?;
    let metadata = match first(&description, 100).and_then(Value::as_bytes) {
        Some(metadata) => metadata,
        None => return Ok(Vec::new()),
    };
    let metadata = read_fields(metadata).map_err(malformed)?;
    let mut facts = Vec::new();
    for entry in repeated(&metadata, 100) {
        let entry = match entry.as_bytes() {
            Some(entry) => entry,
            None => continue,
        };
        let entry = read_fields(entry).map_err(malformed)?;
        let key = first(&entry, 1).and_then(Value::as_str).unwrap_or_default();
        let value = first(&entry, 2).and_then(Value::as_str).unwrap_or_default();
        facts.push((key.to_string(), value.to_string()));
    }
    Ok(facts)
}

/// Read the model's own description of its output.
///
/// The description is the framework's own account of the output, and it
/// numbers the element type in the feature schema's scale. The program's own
/// tensors are numbered in the MIL schema's scale, and the two are not the
/// same numbers: a sixteen-bit float is 10 in one and 65552 in the other.
fn read_description_output(
    top: &[crate::proto::Field],
) -> Result<(Vec<u64>, DataType), InspectError> {
    let malformed = |cause: DecodeError| InspectError::Malformed {
        part: "the model specification's description".to_string(),
        cause,
    };
    let description =
        first(top, 2)
            .and_then(Value::as_bytes)
            .ok_or_else(|| InspectError::Malformed {
                part: "the model specification carries no description".to_string(),
                cause: DecodeError::Truncated,
            })?;
    let description = read_fields(description).map_err(malformed)?;
    let output = first(&description, 10)
        .and_then(Value::as_bytes)
        .ok_or_else(|| InspectError::Malformed {
            part: "the description names no output".to_string(),
            cause: DecodeError::Truncated,
        })?;
    let output = read_fields(output).map_err(malformed)?;
    let feature =
        first(&output, 3)
            .and_then(Value::as_bytes)
            .ok_or_else(|| InspectError::Malformed {
                part: "the output carries no type".to_string(),
                cause: DecodeError::Truncated,
            })?;
    let feature = read_fields(feature).map_err(malformed)?;
    let array = first(&feature, 5)
        .and_then(Value::as_bytes)
        .ok_or_else(|| InspectError::Malformed {
            part: "the output's type is not an array".to_string(),
            cause: DecodeError::Truncated,
        })?;
    let array = read_fields(array).map_err(malformed)?;
    let mut shape = Vec::new();
    for dimension in repeated(&array, 1) {
        shape.push(dimension.as_u64().unwrap_or_default());
    }
    let code = first(&array, 2).and_then(Value::as_u64).unwrap_or_default() as i32;
    let data_type =
        DataType::from_feature_code(code).ok_or_else(|| InspectError::UnknownDataType {
            part: "the description's output".to_string(),
            code,
        })?;
    Ok((shape, data_type))
}

fn read_operation(operation: &[u8]) -> Result<OperationSummary, InspectError> {
    let malformed = |cause: DecodeError| InspectError::Malformed {
        part: "an operation".to_string(),
        cause,
    };
    let fields = read_fields(operation).map_err(malformed)?;
    let op = first(&fields, 1)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let mut inputs = Vec::new();
    for entry in repeated(&fields, 2) {
        let entry = entry.as_bytes().ok_or_else(|| InspectError::Malformed {
            part: "an operation input".to_string(),
            cause: DecodeError::Truncated,
        })?;
        let entry = read_fields(entry).map_err(malformed)?;
        let role = first(&entry, 1).and_then(Value::as_str).unwrap_or_default();
        let binding = first(&entry, 2)
            .and_then(Value::as_bytes)
            .and_then(|value| read_fields(value).ok())
            .and_then(|bindings| {
                repeated(&bindings, 1)
                    .first()
                    .copied()
                    .and_then(Value::as_bytes)
                    .map(|bytes| bytes.to_vec())
            });
        let name = binding
            .and_then(|binding| read_fields(&binding).ok())
            .and_then(|binding| {
                first(&binding, 1)
                    .and_then(Value::as_str)
                    .map(|name| name.to_string())
            })
            .unwrap_or_default();
        inputs.push((role.to_string(), name));
    }

    let mut outputs = Vec::new();
    for output in repeated(&fields, 3) {
        let output = output.as_bytes().ok_or_else(|| InspectError::Malformed {
            part: "an operation output".to_string(),
            cause: DecodeError::Truncated,
        })?;
        let output = read_fields(output).map_err(malformed)?;
        let name = first(&output, 1)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let (shape, _) = read_tensor_type(&output)?;
        outputs.push((name, shape));
    }

    let mut attributes = Vec::new();
    for entry in repeated(&fields, 5) {
        let entry = entry.as_bytes().ok_or_else(|| InspectError::Malformed {
            part: "an operation attribute".to_string(),
            cause: DecodeError::Truncated,
        })?;
        let entry = read_fields(entry).map_err(malformed)?;
        let key = first(&entry, 1).and_then(Value::as_str).unwrap_or_default();
        let value = first(&entry, 2).and_then(Value::as_bytes);
        attributes.push((key.to_string(), describe_attribute(value)));
    }

    Ok(OperationSummary {
        op,
        inputs,
        outputs,
        attributes,
    })
}

fn describe_attribute(value: Option<&[u8]>) -> String {
    let Some(value) = value else {
        return "missing".to_string();
    };
    let Ok(fields) = read_fields(value) else {
        return "unreadable".to_string();
    };
    if let Some(blob) = first(&fields, 5).and_then(Value::as_bytes) {
        if let Ok(blob) = read_fields(blob) {
            let file = first(&blob, 1).and_then(Value::as_str).unwrap_or_default();
            let offset = first(&blob, 2).and_then(Value::as_u64).unwrap_or_default();
            return format!("blob {file} at {offset}");
        }
    }
    if first(&fields, 3).is_some() {
        return match immediate_values(first(&fields, 3).and_then(Value::as_bytes)) {
            Some(values) => format!("immediate {values}"),
            None => "immediate".to_string(),
        };
    }
    "empty".to_string()
}

/// The values an immediate tensor value carries.
///
/// The MIL schema keeps the integers of an integer tensor apart from the
/// strings of a string tensor, so the reader names which one it found and
/// what it holds.
fn immediate_values(value: Option<&[u8]>) -> Option<String> {
    let value = value?;
    let immediate = read_fields(value).ok()?;
    let tensor = first(&immediate, 1).and_then(Value::as_bytes)?;
    let tensor = read_fields(tensor).ok()?;
    if let Some(ints) = first(&tensor, 2).and_then(Value::as_bytes) {
        let ints = read_fields(ints).ok()?;
        let run = first(&ints, 1).and_then(Value::as_bytes)?;
        let values = packed_i32(run).ok()?;
        let values: Vec<String> = values.iter().map(|value| value.to_string()).collect();
        return Some(format!("int32 [{}]", values.join(", ")));
    }
    if let Some(strings) = first(&tensor, 4).and_then(Value::as_bytes) {
        let strings = read_fields(strings).ok()?;
        let values: Vec<String> = repeated(&strings, 1)
            .iter()
            .filter_map(|value| value.as_str())
            .map(|value| value.to_string())
            .collect();
        return Some(format!("string [{}]", values.join(", ")));
    }
    None
}

/// Read a tensor type out of a message that carries one.
///
/// A tensor inside the program is numbered in the MIL schema's scale, and a
/// code that names no type there is refused.
fn read_tensor_type(message: &[crate::proto::Field]) -> Result<(Vec<u64>, DataType), InspectError> {
    let malformed = |cause: DecodeError| InspectError::Malformed {
        part: "a tensor type".to_string(),
        cause,
    };
    let named = first(message, 2).and_then(Value::as_bytes);
    let value_type = named.or_else(|| first(message, 1).and_then(Value::as_bytes));
    let value_type = value_type.ok_or_else(|| InspectError::Malformed {
        part: "a tensor type carries no value type".to_string(),
        cause: DecodeError::Truncated,
    })?;
    let value_type = read_fields(value_type).map_err(malformed)?;
    let tensor = first(&value_type, 1)
        .and_then(Value::as_bytes)
        .ok_or_else(|| InspectError::Malformed {
            part: "a value type carries no tensor type".to_string(),
            cause: DecodeError::Truncated,
        })?;
    let tensor = read_fields(tensor).map_err(malformed)?;
    let code = first(&tensor, 1)
        .and_then(Value::as_u64)
        .unwrap_or_default() as i32;
    let data_type = DataType::from_mil_code(code).ok_or_else(|| InspectError::UnknownDataType {
        part: "a tensor of the program".to_string(),
        code,
    })?;
    let mut shape = Vec::new();
    for dimension in repeated(&tensor, 3) {
        let dimension = dimension
            .as_bytes()
            .ok_or_else(|| InspectError::Malformed {
                part: "a dimension".to_string(),
                cause: DecodeError::Truncated,
            })?;
        let dimension = read_fields(dimension).map_err(malformed)?;
        let constant = first(&dimension, 1)
            .and_then(Value::as_bytes)
            .ok_or_else(|| InspectError::Malformed {
                part: "a dimension carries no constant".to_string(),
                cause: DecodeError::Truncated,
            })?;
        let constant = read_fields(constant).map_err(malformed)?;
        shape.push(
            first(&constant, 1)
                .and_then(Value::as_u64)
                .unwrap_or_default(),
        );
    }
    Ok((shape, data_type))
}

/// The weight file's path inside a package.
pub fn weight_file(path: &Path) -> PathBuf {
    path.join(WEIGHT_DIRECTORY).join(WEIGHT_FILENAME)
}
