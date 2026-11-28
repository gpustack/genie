//! The MLProgram (MIL) encoding.
//!
//! Core ML's MLProgram is a protobuf that describes a small dataflow graph.
//! This module writes the subset a gated feed-forward block needs: one
//! function, one block, a sequence of operations, and the tensors they
//! carry.
//!
//! The field numbers here are the ones Apple's own converter writes. They
//! were read out of a package that converter produced, and the crate checks
//! its own output against that package rather than against these numbers.

use crate::proto::Writer;

/// A tensor's element type, as Core ML's MIL schema names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    /// A string element.
    String,
    /// A 16-bit IEEE float.
    Float16,
    /// A 32-bit IEEE float.
    Float32,
    /// A 32-bit signed integer.
    Int32,
}

impl DataType {
    /// The number the MIL schema gives this type.
    pub fn code(self) -> i32 {
        match self {
            Self::String => 2,
            Self::Float16 => 10,
            Self::Float32 => 11,
            Self::Int32 => 23,
        }
    }

    /// The width of one element in bytes.
    pub fn width(self) -> usize {
        match self {
            Self::String => 1,
            Self::Float16 => 2,
            Self::Float32 => 4,
            Self::Int32 => 4,
        }
    }

    /// The number Core ML's feature schema gives this type.
    pub fn feature_code(self) -> i32 {
        match self {
            Self::String => 0,
            Self::Float16 => 65552,
            Self::Float32 => 65568,
            Self::Int32 => 131104,
        }
    }

    /// The type the MIL schema names by this number.
    ///
    /// The MIL schema numbers a tensor's element type on its own scale. A
    /// number that is not on it names no type, and the reader says so rather
    /// than guessing.
    pub fn from_mil_code(code: i32) -> Option<Self> {
        match code {
            2 => Some(Self::String),
            10 => Some(Self::Float16),
            11 => Some(Self::Float32),
            23 => Some(Self::Int32),
            _ => None,
        }
    }

    /// The type Core ML's feature schema names by this number.
    ///
    /// The feature schema numbers an element type on its own scale, and it
    /// is not the MIL schema's scale: a sixteen-bit float is 10 in the MIL
    /// schema and 65552 here. A number that is not on it names no type.
    pub fn from_feature_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::String),
            65552 => Some(Self::Float16),
            65568 => Some(Self::Float32),
            131104 => Some(Self::Int32),
            _ => None,
        }
    }

    /// The bytes the values hold, in this type.
    ///
    /// The bytes are little-endian, which is the order Core ML's multi-array
    /// reads them in. A weight tensor and a dispatch's input are both written
    /// this way, so the two cannot disagree about a value's bytes.
    pub fn bytes(self, values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * self.width());
        for value in values {
            match self {
                Self::Float16 => {
                    bytes.extend_from_slice(&half::f16::from_f32(*value).to_le_bytes())
                }
                Self::Float32 => bytes.extend_from_slice(&value.to_le_bytes()),
                Self::String | Self::Int32 => {
                    unreachable!("a value is never a string or an integer")
                }
            }
        }
        bytes
    }

    /// The values the bytes hold, read back in this type.
    ///
    /// The width is this type's own, so the number of values a buffer holds
    /// follows the type it is read at: a thirty-two bit buffer read at
    /// sixteen bits holds twice the values. That is the arithmetic behind
    /// the lane's thirty-two bit defect, and it is why the type a result is
    /// read at has to be the type the program declares.
    pub fn values(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::Float16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| half::f16::from_le_bytes([pair[0], pair[1]]).to_f32())
                .collect(),
            Self::Float32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
                .collect(),
            Self::String | Self::Int32 => Vec::new(),
        }
    }
}

/// A tensor's shape and element type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorType {
    /// The element type.
    pub data_type: DataType,
    /// The size of each dimension, outermost first.
    pub dims: Vec<u64>,
}

impl TensorType {
    /// A tensor type with the given element type and shape.
    pub fn new(data_type: DataType, dims: impl IntoIterator<Item = u64>) -> Self {
        Self {
            data_type,
            dims: dims.into_iter().collect(),
        }
    }

    /// The number of elements this type describes.
    pub fn elements(&self) -> u64 {
        self.dims.iter().copied().product()
    }

    /// The number of bytes one element of this type occupies.
    pub fn byte_width(&self) -> u64 {
        self.data_type.width() as u64
    }

    /// The number of bytes a tensor of this type occupies.
    pub fn byte_len(&self) -> u64 {
        self.elements() * self.byte_width()
    }
}

/// Where a tensor's bytes live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Storage {
    /// The bytes are written inside the program's own message.
    Inline(Vec<u8>),
    /// The integers are written inside the program's own message.
    ///
    /// The MIL schema keeps the integers of an integer tensor apart from the
    /// bytes of a byte tensor, so an integer tensor carries its values here
    /// rather than as bytes.
    Ints(Vec<i32>),
    /// The strings are written inside the program's own message.
    Strings(Vec<String>),
    /// The bytes are written to the package's weight file at this offset.
    Blob {
        /// The file the bytes live in, as the package names it.
        file: String,
        /// The offset of the blob's header in that file.
        offset: u64,
    },
}

/// A tensor and its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    /// The tensor's shape and element type.
    pub tensor: TensorType,
    /// Where the bytes live.
    pub storage: Storage,
}

impl Value {
    /// A tensor whose bytes are written inside the program's own message.
    pub fn inline(tensor: TensorType, bytes: Vec<u8>) -> Self {
        Self {
            tensor,
            storage: Storage::Inline(bytes),
        }
    }

    /// A tensor of integers whose values are written inside the program's own
    /// message.
    pub fn ints(tensor: TensorType, values: Vec<i32>) -> Self {
        Self {
            tensor,
            storage: Storage::Ints(values),
        }
    }

    /// A tensor of strings whose values are written inside the program's own
    /// message.
    pub fn strings(tensor: TensorType, values: Vec<String>) -> Self {
        Self {
            tensor,
            storage: Storage::Strings(values),
        }
    }

    /// A tensor whose bytes live in the package's weight file.
    pub fn blob(tensor: TensorType, file: impl Into<String>, offset: u64) -> Self {
        Self {
            tensor,
            storage: Storage::Blob {
                file: file.into(),
                offset,
            },
        }
    }
}

/// An operation's attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Attribute {
    /// A name: a one-element string tensor.
    Name(String),
    /// A tensor attribute, as a `const` carries its value.
    Value(Value),
}

/// One operation in the program's block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Operation {
    /// The MIL operation name, such as `linear` or `silu`.
    pub op: String,
    /// The operation's inputs, as role and value name.
    pub inputs: Vec<(String, String)>,
    /// The operation's outputs, as name and type.
    pub outputs: Vec<(String, TensorType)>,
    /// The operation's attributes.
    pub attributes: Vec<(String, Attribute)>,
}

impl Operation {
    /// An operation with no inputs, outputs, or attributes yet.
    pub fn new(op: impl Into<String>) -> Self {
        Self {
            op: op.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            attributes: Vec::new(),
        }
    }

    /// Add an input, given the role the operation reads it under.
    pub fn with_input(mut self, role: impl Into<String>, value: impl Into<String>) -> Self {
        self.inputs.push((role.into(), value.into()));
        self
    }

    /// Add an output.
    pub fn with_output(mut self, name: impl Into<String>, tensor: TensorType) -> Self {
        self.outputs.push((name.into(), tensor));
        self
    }

    /// Add an attribute.
    pub fn with_attribute(mut self, key: impl Into<String>, attribute: Attribute) -> Self {
        self.attributes.push((key.into(), attribute));
        self
    }
}

/// The program: one function, one block, one input, one output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    /// The name of the program's input.
    pub input_name: String,
    /// The type of the program's input.
    pub input: TensorType,
    /// The name of the program's output.
    pub output_name: String,
    /// The type of the program's output.
    pub output: TensorType,
    /// The MIL opset the program is written against.
    pub opset: String,
    /// The operations, in the order the block runs them.
    pub operations: Vec<Operation>,
    /// The facts about the program that are not in the graph.
    ///
    /// A Core ML program says what it computes, but not which slice of a
    /// larger block it computes. The lane's geometry is carried here, so
    /// that a package says on its own what it is.
    pub metadata: Vec<(String, String)>,
}

/// The MIL opset this crate writes.
///
/// The version is the one that carries `silu`, which the 27B's gated
/// feed-forward block needs. A program written against a newer opset is not
/// accepted by an older system, and this lane runs on machines whose
/// operating system is older than the newest one available.
pub const OPSET: &str = "CoreML7";

// ---------------------------------------------------------------------------
// The MIL schema's field numbers
// ---------------------------------------------------------------------------

mod field {
    // Program
    pub const PROGRAM_VERSION: u32 = 1;
    pub const PROGRAM_FUNCTIONS: u32 = 2;
    // Function
    pub const FUNCTION_INPUTS: u32 = 1;
    pub const FUNCTION_OPSET: u32 = 2;
    pub const FUNCTION_BLOCKS: u32 = 3;
    // Block
    pub const BLOCK_OUTPUTS: u32 = 2;
    pub const BLOCK_OPERATIONS: u32 = 3;
    // Operation
    pub const OPERATION_TYPE: u32 = 1;
    pub const OPERATION_INPUTS: u32 = 2;
    pub const OPERATION_OUTPUTS: u32 = 3;
    pub const OPERATION_ATTRIBUTES: u32 = 5;
    // Argument and its binding
    pub const ARGUMENT_BINDINGS: u32 = 1;
    pub const BINDING_NAME: u32 = 1;
    // NamedValueType
    pub const NAMED_NAME: u32 = 1;
    pub const NAMED_TYPE: u32 = 2;
    // ValueType
    pub const VALUETYPE_TENSOR: u32 = 1;
    // TensorType
    pub const TENSOR_DATA_TYPE: u32 = 1;
    pub const TENSOR_RANK: u32 = 2;
    pub const TENSOR_DIMENSIONS: u32 = 3;
    // Dimension
    pub const DIMENSION_CONSTANT: u32 = 1;
    pub const CONSTANT_SIZE: u32 = 1;
    // Value
    pub const VALUE_TYPE: u32 = 2;
    pub const VALUE_IMMEDIATE: u32 = 3;
    pub const VALUE_BLOB: u32 = 5;
    // ImmediateValue
    pub const IMMEDIATE_TENSOR: u32 = 1;
    // TensorValue
    pub const TENSORVALUE_INTS: u32 = 2;
    pub const TENSORVALUE_STRINGS: u32 = 4;
    pub const TENSORVALUE_BYTES: u32 = 7;
    // Repeated values
    pub const REPEATED_VALUES: u32 = 1;
    // BlobFileValue
    pub const BLOB_FILE_NAME: u32 = 1;
    pub const BLOB_OFFSET: u32 = 2;
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

fn write_mil_tensor_type(writer: &mut Writer, tensor: &TensorType) {
    writer.int32(field::TENSOR_DATA_TYPE, tensor.data_type.code());
    // A rank of zero is the schema's default, and Core ML's own writer leaves
    // it out. The two spellings read the same, but the writer matches the
    // bytes it was read from.
    if !tensor.dims.is_empty() {
        writer.int64(field::TENSOR_RANK, tensor.dims.len() as i64);
    }
    for dim in &tensor.dims {
        writer.message(field::TENSOR_DIMENSIONS, |dimension| {
            dimension.message(field::DIMENSION_CONSTANT, |constant| {
                constant.uint64(field::CONSTANT_SIZE, *dim);
            });
        });
    }
}

fn write_value_type(writer: &mut Writer, tensor: &TensorType) {
    writer.message(field::VALUETYPE_TENSOR, |inner| {
        write_mil_tensor_type(inner, tensor);
    });
}

fn write_named_value_type(writer: &mut Writer, name: &str, tensor: &TensorType) {
    writer.string(field::NAMED_NAME, name);
    writer.message(field::NAMED_TYPE, |inner| {
        write_value_type(inner, tensor);
    });
}

/// Write a string value: a scalar string tensor.
///
/// The MIL schema has no string type of its own, so a string is a tensor of
/// the string element type with no dimensions. An operation's name and a
/// constant's string value are both written this way, and Apple's own writer
/// writes them the same way.
fn write_string_value(writer: &mut Writer, tensor: &TensorType, values: &[String]) {
    writer.message(field::VALUE_TYPE, |value_type| {
        write_value_type(value_type, tensor);
    });
    writer.message(field::VALUE_IMMEDIATE, |immediate| {
        immediate.message(field::IMMEDIATE_TENSOR, |tensor_value| {
            tensor_value.message(field::TENSORVALUE_STRINGS, |strings| {
                for value in values {
                    strings.string(field::REPEATED_VALUES, value);
                }
            });
        });
    });
}

fn write_attribute(writer: &mut Writer, attribute: &Attribute) {
    match attribute {
        Attribute::Name(name) => {
            write_string_value(
                writer,
                &TensorType::new(DataType::String, []),
                std::slice::from_ref(name),
            );
        }
        Attribute::Value(value) => match &value.storage {
            Storage::Inline(bytes) => {
                writer.message(field::VALUE_TYPE, |value_type| {
                    write_value_type(value_type, &value.tensor);
                });
                writer.message(field::VALUE_IMMEDIATE, |immediate| {
                    immediate.message(field::IMMEDIATE_TENSOR, |tensor_value| {
                        tensor_value.message(field::TENSORVALUE_BYTES, |repeated| {
                            repeated.bytes(field::REPEATED_VALUES, bytes);
                        });
                    });
                });
            }
            Storage::Ints(values) => {
                writer.message(field::VALUE_TYPE, |value_type| {
                    write_value_type(value_type, &value.tensor);
                });
                writer.message(field::VALUE_IMMEDIATE, |immediate| {
                    immediate.message(field::IMMEDIATE_TENSOR, |tensor_value| {
                        tensor_value.message(field::TENSORVALUE_INTS, |repeated| {
                            repeated.repeated_i32(field::REPEATED_VALUES, values);
                        });
                    });
                });
            }
            Storage::Strings(values) => write_string_value(writer, &value.tensor, values),
            Storage::Blob { file, offset } => {
                writer.message(field::VALUE_TYPE, |value_type| {
                    write_value_type(value_type, &value.tensor);
                });
                writer.message(field::VALUE_BLOB, |blob| {
                    blob.string(field::BLOB_FILE_NAME, file);
                    blob.uint64(field::BLOB_OFFSET, *offset);
                });
            }
        },
    }
}

fn write_operation(writer: &mut Writer, operation: &Operation) {
    writer.string(field::OPERATION_TYPE, &operation.op);
    for (role, value) in &operation.inputs {
        writer.map_entry(field::OPERATION_INPUTS, role, |argument| {
            argument.message(field::ARGUMENT_BINDINGS, |bindings| {
                bindings.string(field::BINDING_NAME, value);
            });
        });
    }
    for (name, tensor) in &operation.outputs {
        writer.message(field::OPERATION_OUTPUTS, |output| {
            write_named_value_type(output, name, tensor);
        });
    }
    for (key, attribute) in &operation.attributes {
        writer.map_entry(field::OPERATION_ATTRIBUTES, key, |value| {
            write_attribute(value, attribute);
        });
    }
}

/// Write the MIL program: the `mlProgram` field of a model specification.
pub fn write_program(program: &Program) -> Vec<u8> {
    let mut writer = Writer::new();
    writer.int64(field::PROGRAM_VERSION, 1);
    writer.map_entry(field::PROGRAM_FUNCTIONS, "main", |function| {
        function.message(field::FUNCTION_INPUTS, |input| {
            write_named_value_type(input, &program.input_name, &program.input);
        });
        function.string(field::FUNCTION_OPSET, &program.opset);
        function.map_entry(field::FUNCTION_BLOCKS, &program.opset, |block| {
            block.string(field::BLOCK_OUTPUTS, &program.output_name);
            for operation in &program.operations {
                block.message(field::BLOCK_OPERATIONS, |encoded| {
                    write_operation(encoded, operation);
                });
            }
        });
    });
    writer.into_bytes()
}

/// Write the model specification that carries the program.
///
/// The specification version is the one that carries `mlProgram`. A model
/// that declares a lower version is read as a neural network, and a program
/// written into it would be ignored.
pub fn write_model(program: &Program) -> Vec<u8> {
    let mut writer = Writer::new();
    writer.int32(1, 8);
    writer.message(2, |description| {
        description.message(1, |input| {
            input.string(1, &program.input_name);
            input.message(3, |feature_type| {
                feature_type.message(5, |array| {
                    for dim in &program.input.dims {
                        array.int64(1, *dim as i64);
                    }
                    array.int32(2, program.input.data_type.feature_code());
                });
            });
        });
        description.message(10, |output| {
            output.string(1, &program.output_name);
            output.message(3, |feature_type| {
                feature_type.message(5, |array| {
                    for dim in &program.output.dims {
                        array.int64(1, *dim as i64);
                    }
                    array.int32(2, program.output.data_type.feature_code());
                });
            });
        });
        description.message(100, |metadata| {
            metadata.string(1, "Genie Neural Engine experiment lane");
            metadata.string(2, "0.0.0");
            metadata.string(3, "Genie Authors");
            metadata.string(4, "MIT");
            for (key, value) in &program.metadata {
                metadata.map_string_entry(100, key, value);
            }
        });
    });
    // The `mlProgram` field holds the program itself. It is not wrapped in
    // another message: the field's value is the program's own body.
    writer.bytes(502, &write_program(program));
    writer.into_bytes()
}
