//! Pipeline identity: what makes two compiled compute pipelines different.
//!
//! The namespace that isolates compiled binaries is the tuple
//! `(metallib identity, kernel function, function constants, OS build, GPU
//! identity)`. Two requests that agree on all five may reuse one pipeline
//! state. Two that differ on any one of them are different pipelines, because
//! Metal compiles a different program for them.
//!
//! Every field here is read from something real: the metallib digest covers
//! the committed bytes this crate embeds, the function name is the MSL entry
//! point as declared in the committed `.metal` source, the constants are the
//! typed values the caller will specialize on, the OS build comes from the
//! bounded helper in [`crate::os`], and the GPU identity comes from the device
//! that will run the pipeline. Nothing here is a placeholder a caller is
//! expected to fill in later.
//!
//! The key has one canonical encoding. That string is what the compute
//! pipeline descriptor label carries, and the key's digest is the SHA256 of
//! that same string. One encoding serves both roles so a label can never
//! describe a different key than the one that was digested.

use std::fmt;

use mtl::prelude::ProtocolObject;
use mtl::{MTLDataType, MTLDevice, MTLDeviceExt, MTLGPUFamily};
use sha2::{Digest, Sha256};

use crate::metallib::KERNEL_METALLIB;

/// The tag that opens every canonical key encoding.
///
/// The version lives inside the encoding so a key from a later rule can never
/// collide with one from this rule.
const KEY_ENCODING_VERSION: &str = "genie.pipeline-key/1";

/// The committed kernels: selection-table stem to real MSL function name.
///
/// The generated selection table names kernels by their file stem, which is
/// not what Metal calls the entry point: `scale.metal` defines `scale_add`,
/// and `pattern.metal` defines `write_pattern`. This is the seam between the
/// two names. Only the committed kernels are listed, because only those have
/// committed sources and family sidecars; the table itself is a generated
/// artifact and is not rewritten or duplicated here.
pub const COMMITTED_KERNEL_FUNCTIONS: &[(&str, &str)] =
    &[("pattern", "write_pattern"), ("scale", "scale_add")];

/// The MSL function name the committed kernel `stem` defines.
///
/// Returns `None` for a stem that no committed kernel declares. An unknown
/// stem is refused rather than passed through, because a name Metal does not
/// define would fail later at a point that cannot say why.
pub fn function_name_for_stem(stem: &str) -> Option<&'static str> {
    COMMITTED_KERNEL_FUNCTIONS
        .iter()
        .find_map(|(committed, function)| (*committed == stem).then_some(*function))
}

/// A Metal GPU family this crate can name.
///
/// The family variants Metal deprecated are not reproduced here. Every variant
/// below is a live `MTLGPUFamily` the binding accepts, so naming a family in
/// the key never depends on a deprecated spelling.
///
/// The live families fall into two kinds. The `Apple` families name the chip's
/// own generation, and the `Metal` families name the Metal version the device
/// runs. Metal deprecated the `Mac`, `Common` and `MacCatalyst` families, and
/// each of them is documented as a replacement for an older `Apple` family, so
/// a device that reports one of them reports that `Apple` family too. They
/// carry no fact about the chip, and this crate does not name them.
///
/// The list stops at `Apple10` because that is the newest architecture family
/// the Metal binding this crate uses can ask about. A device on a newer
/// architecture reports every older family as well, so it reads as the newest
/// one this crate can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuFamily {
    Apple1,
    Apple2,
    Apple3,
    Apple4,
    Apple5,
    Apple6,
    Apple7,
    Apple8,
    Apple9,
    Apple10,
    Metal3,
    Metal4,
}

impl GpuFamily {
    /// Every family this crate can name, from lowest to highest.
    ///
    /// The order is what makes "the highest reported family" well defined: the
    /// identity takes the last family in this list the device reports.
    pub const ASCENDING: [GpuFamily; 12] = [
        GpuFamily::Apple1,
        GpuFamily::Apple2,
        GpuFamily::Apple3,
        GpuFamily::Apple4,
        GpuFamily::Apple5,
        GpuFamily::Apple6,
        GpuFamily::Apple7,
        GpuFamily::Apple8,
        GpuFamily::Apple9,
        GpuFamily::Apple10,
        GpuFamily::Metal3,
        GpuFamily::Metal4,
    ];

    /// The architecture families, from lowest to highest.
    ///
    /// These name the chip. A device reports its own generation and every
    /// older one, so the last family in this list the device reports is the
    /// chip it is.
    pub const ARCHITECTURES: [GpuFamily; 10] = [
        GpuFamily::Apple1,
        GpuFamily::Apple2,
        GpuFamily::Apple3,
        GpuFamily::Apple4,
        GpuFamily::Apple5,
        GpuFamily::Apple6,
        GpuFamily::Apple7,
        GpuFamily::Apple8,
        GpuFamily::Apple9,
        GpuFamily::Apple10,
    ];

    /// The Metal version families, from lowest to highest.
    ///
    /// These name the Metal version the device runs, which is a fact about the
    /// software stack rather than about the chip.
    pub const METAL_VERSIONS: [GpuFamily; 2] = [GpuFamily::Metal3, GpuFamily::Metal4];

    /// Whether this family names a chip architecture.
    pub fn is_architecture(self) -> bool {
        GpuFamily::ARCHITECTURES.contains(&self)
    }

    /// Whether this family names a Metal version.
    pub fn is_metal_version(self) -> bool {
        GpuFamily::METAL_VERSIONS.contains(&self)
    }

    /// The family this name names, when the name names one the crate can name.
    ///
    /// The names the committed tables and sidecars use are the same names
    /// [`GpuFamily::name`] writes, so a name read out of a table resolves back
    /// to the family it names. A name the crate cannot name is refused rather
    /// than guessed at.
    pub fn from_name(name: &str) -> Option<GpuFamily> {
        GpuFamily::ASCENDING
            .iter()
            .copied()
            .find(|family| family.name() == name)
    }

    /// The name this family is written under in a canonical key encoding.
    pub fn name(self) -> &'static str {
        match self {
            GpuFamily::Apple1 => "apple1",
            GpuFamily::Apple2 => "apple2",
            GpuFamily::Apple3 => "apple3",
            GpuFamily::Apple4 => "apple4",
            GpuFamily::Apple5 => "apple5",
            GpuFamily::Apple6 => "apple6",
            GpuFamily::Apple7 => "apple7",
            GpuFamily::Apple8 => "apple8",
            GpuFamily::Apple9 => "apple9",
            GpuFamily::Apple10 => "apple10",
            GpuFamily::Metal3 => "metal3",
            GpuFamily::Metal4 => "metal4",
        }
    }

    /// The binding type this family maps to.
    fn as_mtl(self) -> MTLGPUFamily {
        match self {
            GpuFamily::Apple1 => MTLGPUFamily::Apple1,
            GpuFamily::Apple2 => MTLGPUFamily::Apple2,
            GpuFamily::Apple3 => MTLGPUFamily::Apple3,
            GpuFamily::Apple4 => MTLGPUFamily::Apple4,
            GpuFamily::Apple5 => MTLGPUFamily::Apple5,
            GpuFamily::Apple6 => MTLGPUFamily::Apple6,
            GpuFamily::Apple7 => MTLGPUFamily::Apple7,
            GpuFamily::Apple8 => MTLGPUFamily::Apple8,
            GpuFamily::Apple9 => MTLGPUFamily::Apple9,
            GpuFamily::Apple10 => MTLGPUFamily::Apple10,
            GpuFamily::Metal3 => MTLGPUFamily::Metal3,
            GpuFamily::Metal4 => MTLGPUFamily::Metal4,
        }
    }
}

/// Which GPU this pipeline is compiled for.
///
/// The device name and the registry ID come from the device itself. The family
/// is the highest family the device reports through `supports_family`, which
/// is a property of the device rather than a name string someone chose.
///
/// The architecture and the Metal version are read from the same place, and
/// they are separate facts. The architecture names the chip's generation and
/// the Metal version names the software stack the device runs. The routing
/// asks both questions, because a kernel that needs the M5's matrix units
/// needs the Metal version that carries them and a chip that has them.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GpuIdentity {
    name: String,
    registry_id: u64,
    family: GpuFamily,
    architecture: Option<GpuFamily>,
    metal_version: Option<GpuFamily>,
}

impl GpuIdentity {
    /// Read the identity from a real device.
    ///
    /// Fails when the device reports no family at all. A key that guessed a
    /// family would file a compiled pipeline under an identity that does not
    /// describe the machine running it, which is the same failure the OS-build
    /// helper refuses.
    pub fn from_device(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, IdentityError> {
        // `ASCENDING` runs from lowest to highest, so the last family the
        // device reports is the highest one it has.
        let family = GpuFamily::ASCENDING
            .iter()
            .copied()
            .rfind(|candidate| device.supports_family(candidate.as_mtl()))
            .ok_or(IdentityError::NoReportedGpuFamily)?;

        Ok(Self {
            name: device.name(),
            registry_id: device.registry_id(),
            family,
            architecture: highest_reported(device, &GpuFamily::ARCHITECTURES),
            metal_version: highest_reported(device, &GpuFamily::METAL_VERSIONS),
        })
    }

    /// Build an identity from values already known.
    ///
    /// Used by tests that need a key for a GPU other than the one they run on,
    /// and by callers that received these values from somewhere else.
    ///
    /// The device is taken to report this one family and nothing else, so the
    /// architecture or the Metal version is set only when the family names one
    /// of them.
    pub fn new(name: impl Into<String>, registry_id: u64, family: GpuFamily) -> Self {
        Self {
            name: name.into(),
            registry_id,
            family,
            architecture: family.is_architecture().then_some(family),
            metal_version: family.is_metal_version().then_some(family),
        }
    }

    /// The device name Metal reports.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The device registry ID Metal reports.
    pub fn registry_id(&self) -> u64 {
        self.registry_id
    }

    /// The highest family the device reported.
    pub fn family(&self) -> GpuFamily {
        self.family
    }

    /// The chip's generation, when the device reported one.
    ///
    /// This is the highest architecture family the device reports, which is the
    /// chip it is. It is absent when the device reports no architecture family,
    /// and a routing that needs the chip cannot be answered for such a device.
    pub fn architecture(&self) -> Option<GpuFamily> {
        self.architecture
    }

    /// The Metal version the device runs, when it reported one.
    pub fn metal_version(&self) -> Option<GpuFamily> {
        self.metal_version
    }
}

/// The highest family in `candidates` the device reports.
///
/// The list runs from lowest to highest, so the last candidate the device
/// reports is the highest one it has.
fn highest_reported(
    device: &ProtocolObject<dyn MTLDevice>,
    candidates: &[GpuFamily],
) -> Option<GpuFamily> {
    candidates
        .iter()
        .copied()
        .rfind(|candidate| device.supports_family(candidate.as_mtl()))
}

/// One specialized function-constant value.
///
/// The type is part of the value rather than a separate attribute, because the
/// same index carrying a different type is a different specialization and
/// must produce a different key.
///
/// Equality and hashing are over the raw bits, not over the number. `0.0` and
/// `-0.0` compare equal as floats but are different bit patterns, and they
/// specialize different bytes, so they are different keys here. Deriving
/// `PartialEq` would instead make them one key while `Hash` separated them,
/// and the two would disagree.
#[derive(Debug, Clone, Copy)]
pub enum ConstantValue {
    Float(f32),
    Int(i32),
    UInt(u32),
    Bool(bool),
}

impl ConstantValue {
    /// The name this type is written under in a canonical key encoding.
    pub fn type_name(self) -> &'static str {
        match self {
            ConstantValue::Float(_) => "float",
            ConstantValue::Int(_) => "int",
            ConstantValue::UInt(_) => "uint",
            ConstantValue::Bool(_) => "bool",
        }
    }

    /// The binding type this value is handed to Metal as.
    pub fn as_mtl(self) -> MTLDataType {
        match self {
            ConstantValue::Float(_) => MTLDataType::Float,
            ConstantValue::Int(_) => MTLDataType::Int,
            ConstantValue::UInt(_) => MTLDataType::UInt,
            ConstantValue::Bool(_) => MTLDataType::Bool,
        }
    }

    /// The value's bytes, in the representation Metal reads for its type.
    ///
    /// The bytes go into the key rather than a rounded decimal rendering, so a
    /// value that prints the same but differs in its bits is still a different
    /// key.
    fn to_bytes(self) -> Vec<u8> {
        match self {
            ConstantValue::Float(value) => value.to_bits().to_be_bytes().to_vec(),
            ConstantValue::Int(value) => value.to_be_bytes().to_vec(),
            ConstantValue::UInt(value) => value.to_be_bytes().to_vec(),
            ConstantValue::Bool(value) => vec![u8::from(value)],
        }
    }

    /// The canonical text for this value: its type name and its raw bytes.
    fn canonical(self) -> String {
        format!("{}:{}", self.type_name(), hex_encode(&self.to_bytes()))
    }
}

impl PartialEq for ConstantValue {
    fn eq(&self, other: &Self) -> bool {
        self.type_name() == other.type_name() && self.to_bytes() == other.to_bytes()
    }
}

impl Eq for ConstantValue {}

impl std::hash::Hash for ConstantValue {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // The same two facts `PartialEq` compares, and nothing else, so two
        // values that compare equal always hash the same way.
        self.type_name().hash(state);
        self.to_bytes().hash(state);
    }
}

/// One function constant: the index it specializes and the value it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FunctionConstant {
    index: u32,
    value: ConstantValue,
}

impl FunctionConstant {
    /// A constant at `index` carrying `value`.
    pub const fn new(index: u32, value: ConstantValue) -> Self {
        Self { index, value }
    }

    /// The index this constant specializes.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The typed value.
    pub fn value(&self) -> ConstantValue {
        self.value
    }
}

/// The index of the scale constant `scale_add` specializes on.
///
/// The committed `scale.metal` declares `constant float kScale
/// [[function_constant(0)]]`, so the scale is the constant at index zero.
pub const SCALE_CONSTANT_INDEX: u32 = 0;

/// The scale `scale_add` runs with when nothing else is stated.
///
/// This is the value the validation gate's reference computes with, so a
/// pipeline built on it and that reference describe the same arithmetic.
pub const DEFAULT_SCALE: f32 = 0.5;

/// The function constants each committed function specializes on.
///
/// A function that declares a function constant cannot have a pipeline state
/// built from it until that constant has a value. Metal refuses the pipeline
/// outright rather than reporting an error, and the refusal ends the process,
/// so a kernel that declares one is specialized before its pipeline is built.
///
/// The values here are the ones a pipeline runs with when nothing else is
/// stated, so the eager pipeline a device opens and the validation gate's
/// reference agree on the arithmetic.
pub const COMMITTED_FUNCTION_CONSTANTS: &[(&str, &[FunctionConstant])] = &[(
    "scale_add",
    &[FunctionConstant::new(
        SCALE_CONSTANT_INDEX,
        ConstantValue::Float(DEFAULT_SCALE),
    )],
)];

/// The constants the committed function `name` specializes on.
///
/// Returns `None` for a function that declares none. A kernel with no
/// function constant needs no specialization, and a caller that specialized it
/// anyway would build a pipeline other than the committed one.
pub fn constants_for(name: &str) -> Option<&'static [FunctionConstant]> {
    COMMITTED_FUNCTION_CONSTANTS
        .iter()
        .find_map(|(function, constants)| (*function == name).then_some(*constants))
}

/// The identity one compiled compute pipeline is filed under.
///
/// A key is built from real values and is never assembled from a label. The
/// label Metal looks a pipeline up by is derived from this key, not the other
/// way round, so editing a label cannot create or separate a real key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    metallib_digest: [u8; 32],
    function_name: String,
    constants: Vec<FunctionConstant>,
    os_build: String,
    gpu: GpuIdentity,
}

impl PipelineKey {
    /// Build a key over the committed metallib this crate embeds.
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError::DuplicateConstantIndex`] when two constants
    /// name the same index. Metal would read one of them and discard the
    /// other, so the key would describe a specialization that cannot be
    /// requested twice.
    pub fn new(
        function_name: impl Into<String>,
        constants: Vec<FunctionConstant>,
        os_build: impl Into<String>,
        gpu: GpuIdentity,
    ) -> Result<Self, IdentityError> {
        let mut constants = constants;
        constants.sort_by_key(FunctionConstant::index);
        for pair in constants.windows(2) {
            if pair[0].index() == pair[1].index() {
                return Err(IdentityError::DuplicateConstantIndex(pair[0].index()));
            }
        }

        Ok(Self {
            metallib_digest: metallib_digest(),
            function_name: function_name.into(),
            constants,
            os_build: os_build.into(),
            gpu,
        })
    }

    /// Build a key for one of the committed kernels, by selection-table stem.
    ///
    /// This is where the stem seam is applied: the caller names the kernel the
    /// way the selection table does, and the key carries the MSL function name
    /// Metal actually calls.
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError::UnknownKernelStem`] for a stem no committed
    /// kernel declares, and [`IdentityError::DuplicateConstantIndex`] for
    /// repeated indices.
    pub fn for_committed_stem(
        stem: &str,
        constants: Vec<FunctionConstant>,
        os_build: impl Into<String>,
        gpu: GpuIdentity,
    ) -> Result<Self, IdentityError> {
        let function_name = function_name_for_stem(stem)
            .ok_or_else(|| IdentityError::UnknownKernelStem(stem.to_owned()))?;
        Self::new(function_name, constants, os_build, gpu)
    }

    /// The SHA256 digest of the committed metallib bytes.
    ///
    /// This is the metallib identity: it changes exactly when the embedded
    /// bytes change.
    pub fn metallib_digest(&self) -> [u8; 32] {
        self.metallib_digest
    }

    /// The MSL function name this key specializes.
    pub fn function_name(&self) -> &str {
        &self.function_name
    }

    /// The typed function constants, ordered by index.
    pub fn constants(&self) -> &[FunctionConstant] {
        &self.constants
    }

    /// The OS build this pipeline is compiled under.
    pub fn os_build(&self) -> &str {
        &self.os_build
    }

    /// The GPU this pipeline is compiled for.
    pub fn gpu(&self) -> &GpuIdentity {
        &self.gpu
    }

    /// The canonical encoding of this key.
    ///
    /// Every field is written as its byte length, a colon, then its value. A
    /// reader therefore knows exactly how many bytes each field occupies, so no
    /// two different keys can produce the same string by moving a delimiter
    /// from one field into the next. The encoding is total: every key has
    /// exactly one.
    pub fn canonical_encoding(&self) -> String {
        let constants = self
            .constants
            .iter()
            .map(|constant| format!("{}={}", constant.index(), constant.value().canonical()))
            .collect::<Vec<_>>()
            .join(";");

        // The rendered fields are bound to names first, because the encoding
        // borrows from them and a temporary in the array literal would be
        // dropped before the loop that writes it runs.
        let metallib_hex = hex_encode(&self.metallib_digest);
        let registry_id = self.gpu().registry_id().to_string();
        let fields = [
            KEY_ENCODING_VERSION,
            metallib_hex.as_str(),
            self.function_name(),
            constants.as_str(),
            self.os_build(),
            self.gpu().name(),
            registry_id.as_str(),
            self.gpu().family().name(),
        ];

        let mut encoding = String::new();
        for field in fields {
            encoding.push_str(&field.len().to_string());
            encoding.push(':');
            encoding.push_str(field);
            encoding.push(' ');
        }
        encoding.pop();
        encoding
    }

    /// The label the compute pipeline descriptor carries for this key.
    ///
    /// The Metal 4 pipeline descriptor documents this label as the name a
    /// caller looks a pipeline state up by in a binary archive, so it is the
    /// whole canonical encoding rather than a short prefix of it.
    pub fn descriptor_label(&self) -> String {
        self.canonical_encoding()
    }

    /// The SHA256 digest of this key's canonical encoding.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(self.canonical_encoding().as_bytes());
        hasher.finalize().into()
    }
}

/// The SHA256 digest of the committed metallib bytes this crate embeds.
pub fn metallib_digest() -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(KERNEL_METALLIB);
    hasher.finalize().into()
}

/// The lowercase hexadecimal SHA256 digest of some bytes.
///
/// This is the same digest the key uses, exposed so a caller that has to record
/// the integrity of a real file — an archive it just wrote, for instance — can
/// do so with the crate's one hashing rule rather than a second one.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest: [u8; 32] = hasher.finalize().into();
    digest_hex(&digest)
}

/// How many bytes one chunk of a streaming digest holds at a time.
///
/// The chunk is a stack array, not an allocation, and it is the only buffer the
/// streaming digest needs. A caller digesting a multi-gigabyte mapped file
/// never holds more than this many of its bytes at once.
pub const STREAM_CHUNK_BYTES: usize = 1 << 20;

/// A SHA-256 digest fed one bounded chunk at a time.
///
/// Splitting an input into pieces does not change its digest: SHA-256 consumes
/// a byte stream, not a buffer, so the result over the same bytes in the same
/// order is the same digest whether they arrive in one call or in a million.
/// This type exists so a caller that must not hold a whole large input in
/// memory can still digest it under the crate's one hashing rule.
///
/// The pieces have to arrive **in order**. A caller feeding a mapped file
/// hands over the mapping's own slices in address order, which is the order the
/// bytes have.
#[derive(Debug, Clone)]
pub struct StreamingDigest {
    hasher: Sha256,
}

impl StreamingDigest {
    /// Start a digest over an empty stream.
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
        }
    }

    /// Feed the next piece of the stream.
    pub fn update(&mut self, bytes: &[u8]) {
        self.hasher.update(bytes);
    }

    /// Feed the next piece of a framed field: its byte length first, then its
    /// bytes.
    ///
    /// The length is written as eight big-endian bytes, so a field's declared
    /// length and its value cannot be confused for one another: two different
    /// pairs of fields cannot produce one stream by moving a boundary between
    /// them. This is the same framing rule the pipeline key encodes in text, for
    /// the same reason.
    pub fn update_framed(&mut self, bytes: &[u8]) {
        let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        self.hasher.update(length.to_be_bytes());
        self.hasher.update(bytes);
    }

    /// Finish the stream and return the lowercase hexadecimal digest.
    pub fn finish_hex(self) -> String {
        let digest: [u8; 32] = self.hasher.finalize().into();
        digest_hex(&digest)
    }

    /// Finish the stream and return the raw digest.
    pub fn finish_raw(self) -> [u8; 32] {
        self.hasher.finalize().into()
    }
}

impl Default for StreamingDigest {
    fn default() -> Self {
        Self::new()
    }
}

/// Digest a reader in bounded chunks, without buffering its whole input.
///
/// The scratch buffer is a fixed stack array of [`STREAM_CHUNK_BYTES`], so the
/// peak memory this costs is the same whether the reader holds four bytes or
/// four gigabytes.
///
/// # Errors
///
/// Returns the reader's error unchanged, at the point it produced one.
pub fn sha256_reader(reader: &mut impl std::io::Read) -> std::io::Result<String> {
    let mut digest = StreamingDigest::new();
    let mut chunk = [0u8; STREAM_CHUNK_BYTES];
    loop {
        let read = reader.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        digest.update(&chunk[..read]);
    }
    Ok(digest.finish_hex())
}

/// The lowercase hexadecimal form of a digest that was already computed.
///
/// Writing the digest out is a different operation from hashing it again. A
/// caller comparing a pinned digest must use this one: hashing the 32 digest
/// bytes would produce a second, unrelated hash and compare nothing.
pub fn digest_hex(digest: &[u8]) -> String {
    hex_encode(digest)
}

/// Why a pipeline identity could not be built.
#[derive(Debug)]
pub enum IdentityError {
    /// No committed kernel declares this selection-table stem.
    UnknownKernelStem(String),
    /// Two constants specialize the same index.
    DuplicateConstantIndex(u32),
    /// The device reported no GPU family.
    NoReportedGpuFamily,
}

impl fmt::Display for IdentityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownKernelStem(stem) => write!(
                formatter,
                "no committed kernel declares the selection-table stem {stem:?}"
            ),
            Self::DuplicateConstantIndex(index) => {
                write!(formatter, "function constant index {index} appears twice")
            }
            Self::NoReportedGpuFamily => formatter.write_str("the device reported no GPU family"),
        }
    }
}

impl std::error::Error for IdentityError {}

/// Lowercase hexadecimal, written here so the key encoding has no dependency on
/// a formatting crate for six lines of code.
fn hex_encode(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(DIGITS[usize::from(byte >> 4)] as char);
        encoded.push(DIGITS[usize::from(byte & 0x0f)] as char);
    }
    encoded
}

#[cfg(test)]
mod stream_tests {
    use super::{sha256_hex, sha256_reader, StreamingDigest};

    /// The property that makes chunked digesting safe: the split changes how
    /// the bytes are handed over, never which bytes are digested. Without this,
    /// a bounded reader would be a different digest and nothing built on it
    /// could claim to agree with `sha256_hex`.
    #[test]
    fn chunking_produces_the_same_digest_as_one_buffer() {
        let payload: Vec<u8> = (0..=255u8).cycle().take(9_973).collect();
        let one_shot = sha256_hex(&payload);

        for chunk in [1usize, 7, 64, 1_000, 4_096] {
            let mut digest = StreamingDigest::new();
            for piece in payload.chunks(chunk) {
                digest.update(piece);
            }
            assert_eq!(
                digest.finish_hex(),
                one_shot,
                "a {chunk} byte split changed the digest"
            );
        }
    }

    /// A reader over the same bytes agrees with the buffer rule. This is the
    /// path a mapped weight file takes, so its agreement is what lets the
    /// weight identity claim to cover the bytes that are actually uploaded.
    #[test]
    fn a_reader_agrees_with_the_buffer_rule() {
        let payload: Vec<u8> = (0..=255u8).cycle().take(70_003).collect();
        let mut reader = std::io::Cursor::new(payload.clone());
        assert_eq!(
            sha256_reader(&mut reader).expect("the cursor reads"),
            sha256_hex(&payload)
        );
    }

    /// An empty stream still has a digest, and it is the digest of no bytes.
    /// A caller digesting a zero-length file must get a real answer rather than
    /// a special case it has to invent.
    #[test]
    fn an_empty_stream_digests_to_the_empty_digest() {
        assert_eq!(
            StreamingDigest::new().finish_hex(),
            sha256_hex(b""),
            "an empty stream must agree with an empty buffer"
        );
        let mut empty = std::io::Cursor::new(Vec::new());
        assert_eq!(
            sha256_reader(&mut empty).expect("an empty cursor reads"),
            sha256_hex(b"")
        );
    }

    /// The same length with different content must change the digest. This is
    /// the case a manifest-and-sizes identity cannot catch: a file edited in
    /// place, byte for byte, keeping its length.
    #[test]
    fn equal_length_different_content_digests_differently() {
        let mut left = StreamingDigest::new();
        left.update(b"weights-bytes-aaaa");
        let mut right = StreamingDigest::new();
        right.update(b"weights-bytes-bbbb");

        let left_hex = left.finish_hex();
        let right_hex = right.finish_hex();
        assert_eq!(left_hex.len(), right_hex.len(), "hex length is fixed");
        assert_ne!(
            left_hex, right_hex,
            "a same-length content change must change the digest"
        );
    }

    /// Framing a field by its length keeps two different field splits from
    /// producing one stream. Without the length, concatenating `ab` and `c` is
    /// indistinguishable from concatenating `a` and `bc`, and a caller
    /// assembling an identity from several parts could not claim the parts are
    /// unambiguous.
    #[test]
    fn framing_by_length_separates_different_splits() {
        let mut split_a = StreamingDigest::new();
        split_a.update_framed(b"ab");
        split_a.update_framed(b"c");

        let mut split_b = StreamingDigest::new();
        split_b.update_framed(b"a");
        split_b.update_framed(b"bc");

        assert_ne!(
            split_a.finish_hex(),
            split_b.finish_hex(),
            "the framed length has to keep the two splits apart"
        );
    }

    /// Framing is stable, so the same fields always digest the same way. An
    /// identity that changed between two runs of one machine would silently
    /// discard every cached page.
    #[test]
    fn framing_is_stable_across_runs() {
        let mut first = StreamingDigest::new();
        first.update_framed(b"q4g64");
        first.update_framed(b"model-00001-of-00001-q4g64.safetensors");

        let mut second = StreamingDigest::new();
        second.update_framed(b"q4g64");
        second.update_framed(b"model-00001-of-00001-q4g64.safetensors");

        assert_eq!(first.finish_hex(), second.finish_hex());
    }

    /// An empty field is still framed, so it cannot be confused with an absent
    /// one.
    #[test]
    fn an_empty_field_still_carries_its_length() {
        let mut with_empty = StreamingDigest::new();
        with_empty.update_framed(b"");
        with_empty.update_framed(b"present");

        let mut with_nothing = StreamingDigest::new();
        with_nothing.update_framed(b"present");

        assert_ne!(
            with_empty.finish_hex(),
            with_nothing.finish_hex(),
            "an empty field must not digest like an absent one"
        );
    }
}
