//! The key a validated candidate's compiled pipeline is filed under.
//!
//! A compiled pipeline may only be reused by a request that agrees with it on
//! every fact that changes the compiled program. The facts are the
//! candidate's source, the function it specializes, the constants it
//! specializes on, the options it was compiled with, the shapes and dtypes it
//! serves, the GPU family it was compiled for, the SDK it was built against,
//! the OS build it was compiled under, and the layout of the state it keeps.
//!
//! The last one is why a key also carries a namespace. Two candidates whose
//! state layouts differ cannot share a cache namespace even when everything
//! else agrees: the compiled bytes of one are not the compiled bytes of the
//! other, and the state one produced is not the state the other expects.

use std::fmt;

use crate::identity::{sha256_hex, ConstantValue, FunctionConstant, GpuFamily};
use crate::validation::stateful::StateLayout;
use crate::validation::types::{KernelDtype, KernelShape};

/// The tag that opens every validation key encoding.
const KEY_ENCODING_VERSION: &str = "genie.validation-key/1";

/// The Metal SDK a candidate was built against.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SdkIdentity {
    name: String,
    version: String,
}

impl SdkIdentity {
    /// The SDK with the given name and version.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
        }
    }

    /// The SDK's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The SDK's version.
    pub fn version(&self) -> &str {
        &self.version
    }
}

impl fmt::Display for SdkIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.name, self.version)
    }
}

/// The options a candidate was compiled with.
///
/// The options are held as sorted pairs so that two callers that state the
/// same options in a different order produce the same key.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CandidateOptions {
    entries: Vec<(String, String)>,
}

impl CandidateOptions {
    /// No options.
    pub fn new() -> Self {
        Self::default()
    }

    /// An option added to the set.
    pub fn with(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        let key = key.into();
        let value = value.into();
        match self
            .entries
            .binary_search_by(|(existing, _)| existing.cmp(&key))
        {
            Ok(index) => self.entries[index] = (key, value),
            Err(index) => self.entries.insert(index, (key, value)),
        }
        self
    }

    /// The options, in key order.
    pub fn entries(&self) -> &[(String, String)] {
        &self.entries
    }

    /// Whether an option is present.
    pub fn contains(&self, key: &str) -> bool {
        self.entries.iter().any(|(existing, _)| existing == key)
    }
}

/// The identity of the candidate itself.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CandidateIdentity {
    name: String,
    source_digest: String,
    function: String,
    options: CandidateOptions,
    shapes: Vec<KernelShape>,
    dtypes: Vec<KernelDtype>,
    constants: Vec<FunctionConstant>,
}

impl CandidateIdentity {
    /// A candidate with every fact stated.
    ///
    /// The source digest is the digest of the candidate's kernel source. It is
    /// what says *which* program this is, so it cannot be left out and it
    /// cannot be a placeholder.
    pub fn new(
        name: impl Into<String>,
        source_digest: impl Into<String>,
        function: impl Into<String>,
        options: CandidateOptions,
        shapes: Vec<KernelShape>,
        dtypes: Vec<KernelDtype>,
        constants: Vec<FunctionConstant>,
    ) -> Self {
        let mut constants = constants;
        constants.sort_by_key(FunctionConstant::index);
        Self {
            name: name.into(),
            source_digest: source_digest.into(),
            function: function.into(),
            options,
            shapes,
            dtypes,
            constants,
        }
    }

    /// The candidate's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The digest of the candidate's kernel source.
    pub fn source_digest(&self) -> &str {
        &self.source_digest
    }

    /// The MSL function the candidate implements.
    pub fn function(&self) -> &str {
        &self.function
    }

    /// The options the candidate was compiled with.
    pub fn options(&self) -> &CandidateOptions {
        &self.options
    }

    /// The shapes the candidate serves.
    pub fn shapes(&self) -> &[KernelShape] {
        &self.shapes
    }

    /// The dtypes the candidate serves.
    pub fn dtypes(&self) -> &[KernelDtype] {
        &self.dtypes
    }

    /// The function constants the candidate specializes on.
    pub fn constants(&self) -> &[FunctionConstant] {
        &self.constants
    }
}

/// The key one validated candidate's compiled pipeline is filed under.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValidationKey {
    candidate: CandidateIdentity,
    gpu_family: GpuFamily,
    gpu_name: String,
    sdk: SdkIdentity,
    os_build: String,
    state_layout: StateLayout,
}

impl ValidationKey {
    /// A key with every fact stated.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        candidate: CandidateIdentity,
        gpu_family: GpuFamily,
        gpu_name: impl Into<String>,
        sdk: SdkIdentity,
        os_build: impl Into<String>,
        state_layout: StateLayout,
    ) -> Self {
        Self {
            candidate,
            gpu_family,
            gpu_name: gpu_name.into(),
            sdk,
            os_build: os_build.into(),
            state_layout,
        }
    }

    /// The candidate this key names.
    pub fn candidate(&self) -> &CandidateIdentity {
        &self.candidate
    }

    /// The GPU family the pipeline is compiled for.
    pub fn gpu_family(&self) -> GpuFamily {
        self.gpu_family
    }

    /// The device name the pipeline is compiled for.
    pub fn gpu_name(&self) -> &str {
        &self.gpu_name
    }

    /// The SDK the pipeline is built against.
    pub fn sdk(&self) -> &SdkIdentity {
        &self.sdk
    }

    /// The OS build the pipeline is compiled under.
    pub fn os_build(&self) -> &str {
        &self.os_build
    }

    /// The layout of the state the pipeline keeps.
    pub fn state_layout(&self) -> &StateLayout {
        &self.state_layout
    }

    /// The canonical encoding of this key.
    ///
    /// Every field is written as its byte length, a colon, then its value, so
    /// a reader knows exactly how many bytes each field occupies and no two
    /// different keys can produce the same string by moving a delimiter from
    /// one field into the next.
    pub fn canonical_encoding(&self) -> String {
        let fields: Vec<String> = vec![
            KEY_ENCODING_VERSION.to_owned(),
            self.candidate.name().to_owned(),
            self.candidate.source_digest().to_owned(),
            self.candidate.function().to_owned(),
            self.constants_encoding(),
            self.options_encoding(),
            self.shapes_encoding(),
            self.dtypes_encoding(),
            self.gpu_family.name().to_owned(),
            self.gpu_name.to_owned(),
            self.sdk.to_string(),
            self.os_build.to_owned(),
            self.state_layout.namespace(),
        ];

        let mut encoding = String::new();
        for field in &fields {
            encoding.push_str(&field.len().to_string());
            encoding.push(':');
            encoding.push_str(field);
            encoding.push(' ');
        }
        encoding.pop();
        encoding
    }

    /// The digest of this key.
    pub fn digest(&self) -> String {
        sha256_hex(self.canonical_encoding().as_bytes())
    }

    /// The cache namespace this key's pipeline is filed under.
    pub fn namespace(&self) -> ValidationNamespace {
        ValidationNamespace {
            key_digest: self.digest(),
            layout_namespace: self.state_layout.namespace(),
        }
    }

    /// The canonical encoding of the function constants.
    fn constants_encoding(&self) -> String {
        self.candidate
            .constants()
            .iter()
            .map(constant_canonical)
            .collect::<Vec<_>>()
            .join(";")
    }

    /// The canonical encoding of the options.
    fn options_encoding(&self) -> String {
        self.candidate
            .options()
            .entries()
            .iter()
            .map(|(key, value)| format!("{key}={value}"))
            .collect::<Vec<_>>()
            .join(";")
    }

    /// The canonical encoding of the shapes.
    fn shapes_encoding(&self) -> String {
        self.candidate
            .shapes()
            .iter()
            .map(|shape| format!("{}x{}x{}", shape.rows(), shape.cols(), shape.tile()))
            .collect::<Vec<_>>()
            .join(";")
    }

    /// The canonical encoding of the dtypes.
    fn dtypes_encoding(&self) -> String {
        self.candidate
            .dtypes()
            .iter()
            .map(|dtype| dtype.name())
            .collect::<Vec<_>>()
            .join(";")
    }
}

/// The canonical encoding of one function constant.
///
/// The value is written as its raw bits rather than as a decimal, so a value
/// that prints the same but differs in its bits is still a different
/// constant.
fn constant_canonical(constant: &FunctionConstant) -> String {
    let value = match constant.value() {
        ConstantValue::Float(value) => format!("float:{:08x}", value.to_bits()),
        ConstantValue::Int(value) => format!("int:{:08x}", value as u32),
        ConstantValue::UInt(value) => format!("uint:{:08x}", value),
        ConstantValue::Bool(value) => format!("bool:{:x}", u8::from(value)),
    };
    format!("{}={}", constant.index(), value)
}

/// The cache namespace a validated candidate's pipeline is filed under.
///
/// The namespace carries the whole key's digest and, separately, the digest of
/// the state layout alone. The two are kept apart because they answer two
/// different questions: the first says "is this the same compiled program",
/// and the second says "can these two share state".
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValidationNamespace {
    key_digest: String,
    layout_namespace: String,
}

impl ValidationNamespace {
    /// The digest of the whole key.
    pub fn key_digest(&self) -> &str {
        &self.key_digest
    }

    /// The canonical encoding of the state layout.
    pub fn layout_namespace(&self) -> &str {
        &self.layout_namespace
    }

    /// Whether two namespaces can hold each other's state.
    ///
    /// Two namespaces are compatible when their state layouts agree. A
    /// candidate whose layout is not compatible with the baseline's lands in
    /// a new namespace rather than beside an incompatible one.
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        self.layout_namespace == other.layout_namespace
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> CandidateIdentity {
        CandidateIdentity::new(
            "scale_add_fast",
            "abc123",
            "scale_add",
            CandidateOptions::new().with("threads", "64"),
            vec![KernelShape::new(4, 64, 32)],
            vec![KernelDtype::F32],
            vec![FunctionConstant::new(0, ConstantValue::Float(0.5))],
        )
    }

    fn key() -> ValidationKey {
        ValidationKey::new(
            identity(),
            GpuFamily::Metal4,
            "Test Device",
            SdkIdentity::new("macosx", "15.5"),
            "24A335",
            StateLayout::none(),
        )
    }

    #[test]
    fn the_same_key_produces_the_same_digest() {
        assert_eq!(key().digest(), key().digest());
    }

    #[test]
    fn a_changed_source_digest_changes_the_key() {
        let mut candidate = identity();
        let other = CandidateIdentity::new(
            "scale_add_fast",
            "def456",
            "scale_add",
            candidate.options.clone(),
            candidate.shapes.clone(),
            candidate.dtypes.clone(),
            candidate.constants.clone(),
        );
        candidate = other;
        let changed = ValidationKey::new(
            candidate,
            GpuFamily::Metal4,
            "Test Device",
            SdkIdentity::new("macosx", "15.5"),
            "24A335",
            StateLayout::none(),
        );
        assert_ne!(key().digest(), changed.digest());
    }

    #[test]
    fn a_changed_state_layout_produces_a_new_namespace() {
        let base = key();
        let other = ValidationKey::new(
            identity(),
            GpuFamily::Metal4,
            "Test Device",
            SdkIdentity::new("macosx", "15.5"),
            "24A335",
            StateLayout::new(3, 16, 4, KernelDtype::F32, 0),
        );
        assert_ne!(base.namespace(), other.namespace());
        assert!(!base.namespace().is_compatible_with(&other.namespace()));
    }

    #[test]
    fn the_options_do_not_depend_on_the_order_they_were_stated_in() {
        let one = CandidateOptions::new().with("a", "1").with("b", "2");
        let other = CandidateOptions::new().with("b", "2").with("a", "1");
        assert_eq!(one, other);
    }
}
