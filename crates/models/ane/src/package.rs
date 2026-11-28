//! The Core ML package on disk.
//!
//! A package is a directory, not a file. Core ML reads three things from
//! it: the manifest that names the parts, the model specification that
//! carries the program, and the weight file that holds the tensors too
//! large to sit in the program's own bytes.
//!
//! The weight file's layout was read out of a package Apple's own converter
//! produced, and the crate checks its own output against that package. The
//! layout is:
//!
//! ```text
//! offset 0    the file header: a blob count, a format marker, and padding
//! offset 64   a blob header: a magic, a version, the byte length, and the
//!             offset the data is written at
//! offset 128  the blob's data, in the tensor's own element order
//! ```
//!
//! Every blob starts on a 64-byte boundary, and so does every blob's data.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::mil::{Program, TensorType, Value};

/// The path a weight blob names, relative to the package's data directory.
///
/// The name is the one Core ML resolves inside the package. A weight file
/// that is not at this path is not found.
pub const WEIGHT_FILE: &str = "@model_path/weights/weight.bin";

/// The directory the weight file lives in, relative to the package root.
pub const WEIGHT_DIRECTORY: &str = "Data/com.apple.CoreML/weights";

/// The file the weight file is named, relative to the package root.
pub const WEIGHT_FILENAME: &str = "weight.bin";

/// The model specification's path, relative to the package root.
pub const MODEL_PATH: &str = "Data/com.apple.CoreML/model.mlmodel";

/// The manifest's path, relative to the package root.
pub const MANIFEST_PATH: &str = "Manifest.json";

/// The magic that starts every blob header.
const BLOB_MAGIC: u32 = 0xdead_beef;

/// The version every blob header carries.
const BLOB_VERSION: u32 = 1;

/// The format marker the weight file's header carries.
const FILE_FORMAT: u32 = 2;

/// The alignment every blob and every blob's data starts on.
const ALIGNMENT: u64 = 64;

/// The size of a blob header.
const BLOB_HEADER: u64 = 64;

/// The size of the weight file's header.
const FILE_HEADER: u64 = 64;

/// A weight that is too large to sit in the program's own bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blob {
    /// The tensor's shape and element type.
    pub tensor: TensorType,
    /// The tensor's bytes, in the tensor's own element order.
    pub bytes: Vec<u8>,
}

impl Blob {
    /// A weight.
    ///
    /// The byte count must match the shape the tensor claims, because a
    /// weight whose bytes do not match its shape produces a program that
    /// reads past the end of its own data.
    pub fn new(name: &str, tensor: TensorType, bytes: Vec<u8>) -> Result<Self, PackageError> {
        let expected = tensor.byte_len() as usize;
        if bytes.len() != expected {
            return Err(PackageError::WeightLength {
                name: name.to_string(),
                expected,
                found: bytes.len(),
            });
        }
        Ok(Self { tensor, bytes })
    }
}

/// A package that could not be written.
#[derive(Debug)]
pub enum PackageError {
    /// The package was written without a program.
    NoProgram,
    /// A weight's byte count did not match the shape it claimed.
    WeightLength {
        /// The weight's name, when it had one.
        name: String,
        /// The byte count the shape implies.
        expected: usize,
        /// The byte count the weight carried.
        found: usize,
    },
    /// The package could not be written to disk.
    Io {
        /// The path that could not be written.
        path: PathBuf,
        /// What the operating system said.
        cause: io::Error,
    },
}

impl std::fmt::Display for PackageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoProgram => write!(f, "the package has no program"),
            Self::WeightLength {
                name,
                expected,
                found,
            } => {
                let label = if name.is_empty() {
                    "a weight"
                } else {
                    name.as_str()
                };
                write!(
                    f,
                    "{label} carries {found} bytes but its shape implies {expected}"
                )
            }
            Self::Io { path, cause } => {
                write!(f, "{}: {cause}", path.display())
            }
        }
    }
}

impl std::error::Error for PackageError {}

/// The weights a program carries, and where they are written.
#[derive(Debug, Default)]
struct WeightFile {
    blobs: Vec<Blob>,
    placements: Vec<BlobPlacement>,
}

/// Where one blob landed in the weight file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlobPlacement {
    /// The offset of the blob's header in the weight file.
    pub offset: u64,
    /// The number of bytes the blob's data occupies.
    pub len: u64,
}

/// Plan where each blob lands in the weight file.
///
/// The layout is the one Core ML's own writer produces: the file header,
/// then each blob's header on a 64-byte boundary, then the blob's data on
/// the next 64-byte boundary.
fn plan(blobs: &[Blob]) -> Vec<BlobPlacement> {
    let mut placements = Vec::with_capacity(blobs.len());
    let mut cursor = FILE_HEADER;
    for blob in blobs {
        let offset = align_up(cursor, ALIGNMENT);
        let len = blob.bytes.len() as u64;
        placements.push(BlobPlacement { offset, len });
        cursor = offset + BLOB_HEADER + len;
    }
    placements
}

/// Lay the blobs out in the weight file, and return the file's bytes.
fn lay_out(blobs: &[Blob], placements: &[BlobPlacement]) -> Vec<u8> {
    let mut file = vec![0u8; FILE_HEADER as usize];
    file[0..4].copy_from_slice(&(blobs.len() as u32).to_le_bytes());
    file[4..8].copy_from_slice(&FILE_FORMAT.to_le_bytes());

    for (blob, placement) in blobs.iter().zip(placements.iter()) {
        let offset = placement.offset;
        let data_offset = offset + BLOB_HEADER;
        let len = blob.bytes.len() as u64;

        // The blob header is not a protobuf message. It is a fixed-width
        // little-endian record: a magic, a version, the data's byte length,
        // a reserved word, and the offset the data is written at.
        let mut header = Vec::with_capacity(BLOB_HEADER as usize);
        header.extend_from_slice(&BLOB_MAGIC.to_le_bytes());
        header.extend_from_slice(&BLOB_VERSION.to_le_bytes());
        header.extend_from_slice(&(len as u32).to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(&data_offset.to_le_bytes());
        header.resize(BLOB_HEADER as usize, 0);

        file.resize(offset as usize + BLOB_HEADER as usize, 0);
        file[offset as usize..offset as usize + header.len()].copy_from_slice(&header);
        file.resize(data_offset as usize + blob.bytes.len(), 0);
        file[data_offset as usize..data_offset as usize + blob.bytes.len()]
            .copy_from_slice(&blob.bytes);
    }
    file
}

fn align_up(value: u64, alignment: u64) -> u64 {
    let remainder = value % alignment;
    if remainder == 0 {
        value
    } else {
        value + (alignment - remainder)
    }
}

/// A Core ML package, held in memory before it is written.
#[derive(Debug, Default)]
pub struct Package {
    program: Option<Program>,
    weights: WeightFile,
}

/// A package that is written to disk.
impl Package {
    /// Start an empty package.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the program the package carries.
    ///
    /// The program is set after the weights are added, because a program
    /// refers to its weights by the offsets the weight file gave them.
    pub fn set_program(&mut self, program: Program) {
        self.program = Some(program);
    }

    /// The program this package carries, if it has one.
    pub fn program(&self) -> Option<&Program> {
        self.program.as_ref()
    }

    /// Add a weight, and return the value that names it.
    ///
    /// The weight is written to the package's weight file, and the returned
    /// value refers to it by offset. The offset is known as soon as the
    /// weight is added, because the weight file is laid out in the order the
    /// weights are added.
    pub fn add_weight(
        &mut self,
        name: &str,
        tensor: TensorType,
        bytes: Vec<u8>,
    ) -> Result<Value, PackageError> {
        let blob = Blob::new(name, tensor.clone(), bytes)?;
        self.weights.blobs.push(blob);
        self.weights.placements = plan(&self.weights.blobs);
        let offset = self
            .weights
            .placements
            .last()
            .expect("a blob was added")
            .offset;
        Ok(Value::blob(tensor, WEIGHT_FILE, offset))
    }

    /// Lay out the weights and write the package to `path`.
    ///
    /// The path is the package directory itself, not a file inside it.
    pub fn write(&self, path: &Path) -> Result<(), PackageError> {
        let program = self.program.as_ref().ok_or(PackageError::NoProgram)?;
        let weight_file = lay_out(&self.weights.blobs, &self.weights.placements);

        fs::create_dir_all(path).map_err(|cause| PackageError::Io {
            path: path.to_path_buf(),
            cause,
        })?;

        let model = crate::mil::write_model(program);
        let model_path = path.join(MODEL_PATH);
        write_file(&model_path, &model)?;

        let weight_path = path.join(WEIGHT_DIRECTORY).join(WEIGHT_FILENAME);
        write_file(&weight_path, &weight_file)?;

        let manifest = self.manifest(&model);
        write_file(&path.join(MANIFEST_PATH), manifest.as_bytes())?;

        Ok(())
    }

    /// The manifest that names the package's parts.
    fn manifest(&self, model: &[u8]) -> String {
        let model_id = identifier(b"model.mlmodel", model);
        let weights_id = identifier(b"weights", &self.weights.blobs.len().to_le_bytes());
        format!(
            concat!(
                "{{\n",
                "    \"fileFormatVersion\": \"1.0.0\",\n",
                "    \"itemInfoEntries\": {{\n",
                "        \"{model_id}\": {{\n",
                "            \"author\": \"com.apple.CoreML\",\n",
                "            \"description\": \"CoreML Model Specification\",\n",
                "            \"name\": \"model.mlmodel\",\n",
                "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n",
                "        }},\n",
                "        \"{weights_id}\": {{\n",
                "            \"author\": \"com.apple.CoreML\",\n",
                "            \"description\": \"CoreML Model Weights\",\n",
                "            \"name\": \"weights\",\n",
                "            \"path\": \"com.apple.CoreML/weights\"\n",
                "        }}\n",
                "    }},\n",
                "    \"rootModelIdentifier\": \"{model_id}\"\n",
                "}}\n"
            ),
            model_id = model_id,
            weights_id = weights_id,
        )
    }
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), PackageError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|cause| PackageError::Io {
            path: parent.to_path_buf(),
            cause,
        })?;
    }
    fs::write(path, bytes).map_err(|cause| PackageError::Io {
        path: path.to_path_buf(),
        cause,
    })
}

/// A stable identifier in the shape Core ML's manifest uses.
///
/// The manifest's keys are identifiers, and the root model identifier has to
/// match the entry that names the model. A digest of the content makes the
/// package reproducible: writing the same program twice gives the same
/// manifest, so two packages can be compared byte for byte.
fn identifier(label: &[u8], content: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in label.iter().chain(content.iter()) {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut bytes = hash.to_le_bytes().to_vec();
    bytes.extend_from_slice(&hash.rotate_left(32).to_le_bytes());
    // Shape the digest as a version 4 identifier, because a manifest's keys
    // are read as identifiers and one that is not shaped like one is
    // refused by a reader that checks.
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes[..16]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mil::DataType;

    fn blob(dims: [u64; 2]) -> Blob {
        let tensor = TensorType::new(DataType::Float16, dims);
        let bytes = vec![0u8; tensor.byte_len() as usize];
        Blob::new("w", tensor, bytes).unwrap()
    }

    #[test]
    fn the_weight_file_header_names_the_blob_count() {
        let blobs = vec![blob([2, 3]), blob([4, 1])];
        let placements = plan(&blobs);
        let file = lay_out(&blobs, &placements);
        assert_eq!(u32::from_le_bytes(file[0..4].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(file[4..8].try_into().unwrap()),
            FILE_FORMAT
        );
    }

    #[test]
    fn every_blob_starts_on_the_alignment() {
        let blobs = vec![blob([2, 3]), blob([4, 1])];
        let placements = plan(&blobs);
        let file = lay_out(&blobs, &placements);
        for placement in &placements {
            assert_eq!(placement.offset % ALIGNMENT, 0);
            let magic = u32::from_le_bytes(
                file[placement.offset as usize..placement.offset as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(magic, BLOB_MAGIC);
        }
    }

    #[test]
    fn a_blob_header_names_the_data_offset() {
        let blobs = vec![blob([2, 3])];
        let placements = plan(&blobs);
        let file = lay_out(&blobs, &placements);
        let placement = placements[0];
        let data_offset = u64::from_le_bytes(
            file[(placement.offset as usize + 16)..(placement.offset as usize + 24)]
                .try_into()
                .unwrap(),
        );
        assert_eq!(data_offset, placement.offset + BLOB_HEADER);
        assert_eq!(
            u64::from(u32::from_le_bytes(
                file[(placement.offset as usize + 8)..(placement.offset as usize + 12)]
                    .try_into()
                    .unwrap(),
            )),
            placement.len
        );
    }

    #[test]
    fn the_file_ends_after_the_last_blob() {
        let blobs = vec![blob([2, 3]), blob([7, 5])];
        let placements = plan(&blobs);
        let file = lay_out(&blobs, &placements);
        let last = placements.last().expect("a blob was planned");
        let expected = last.offset + BLOB_HEADER + last.len;
        assert_eq!(file.len() as u64, expected);
    }

    #[test]
    fn a_weight_whose_bytes_do_not_match_its_shape_is_refused() {
        let error = Blob::new("w", TensorType::new(DataType::Float16, [2, 3]), vec![0; 10])
            .expect_err("a short weight is refused");
        match error {
            PackageError::WeightLength {
                name,
                expected,
                found,
            } => {
                assert_eq!(name, "w");
                assert_eq!(expected, 12);
                assert_eq!(found, 10);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn an_identifier_is_shaped_like_one() {
        let id = identifier(b"model", b"content");
        assert_eq!(id.len(), 36);
        let parts: Vec<&str> = id.split('-').collect();
        assert_eq!(
            parts.iter().map(|part| part.len()).collect::<Vec<_>>(),
            vec![8, 4, 4, 4, 12]
        );
        assert!(id.chars().all(|c| c.is_ascii_hexdigit() || c == '-'));
    }
}
