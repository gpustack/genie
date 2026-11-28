//! The published view and the per-capture ownership record.
//!
//! Two records live here, and they are not the same kind of thing.
//!
//! The **catalog** is the published view: a schema version, a monotonic
//! generation, and per namespace the full identity, the pin flag, the
//! last-used sequence, and the capture list. It is replaced by atomic rename
//! and never rewritten in place.
//!
//! The **ownership record** is what binds a file on disk to a capture. It
//! names the capture id, carries a known schema version and the full namespace
//! identity, records the archive's byte size and digest, and records the two
//! paths that archive is allowed to occupy: the managed path and the one
//! temporary path the writer serialized it to before renaming it.
//!
//! That combination is the whole point. The digest and size describe bytes; on
//! their own they bind nothing, because an unrelated file whose bytes happen to
//! equal a legitimate archive sits at a path no record claimed. It is the
//! recorded path relationship together with the digest and size that binds a
//! file, and a record that fails any one of those checks binds nothing at all.
//!
//! Records are stored relative to the cache root, so a cache directory keeps
//! meaning after it is copied to another machine.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::identity::PipelineKey;

/// The schema version this crate writes and accepts for the catalog.
///
/// A catalog carrying any other version is refused rather than guessed at:
/// reading a future record with today's rules would silently misreport what the
/// cache holds.
pub const CATALOG_SCHEMA_VERSION: u32 = 1;

/// The schema version this crate writes and accepts for an ownership record.
pub const OWNERSHIP_SCHEMA_VERSION: u32 = 1;

/// The directory every managed capture file lives in, as recorded in a path.
const CAPTURES_DIRECTORY: &str = "captures";

/// The namespace a compiled pipeline is filed under.
///
/// This is the part of a key that says which machine and which metallib
/// compiled the bytes. Every field is carried explicitly rather than derived
/// from a file name or a capture id, because the namespace a file belongs to
/// is decided by its ownership record and by nothing else.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NamespaceIdentity {
    /// The SHA256 digest of the embedded metallib bytes, in hex.
    pub metallib_digest: String,
    /// The OS build the pipelines were compiled under.
    pub os_build: String,
    /// The device name Metal reports.
    pub gpu_name: String,
    /// The device registry ID Metal reports.
    pub gpu_registry_id: u64,
    /// The highest GPU family the device reported.
    pub gpu_family: String,
}

impl NamespaceIdentity {
    /// Build an identity from its fields.
    pub fn new(
        metallib_digest: impl Into<String>,
        os_build: impl Into<String>,
        gpu_name: impl Into<String>,
        gpu_registry_id: u64,
        gpu_family: impl Into<String>,
    ) -> Self {
        Self {
            metallib_digest: metallib_digest.into(),
            os_build: os_build.into(),
            gpu_name: gpu_name.into(),
            gpu_registry_id,
            gpu_family: gpu_family.into(),
        }
    }

    /// The namespace a pipeline key's compiled binaries belong to.
    pub fn of_key(key: &PipelineKey) -> Self {
        let gpu = key.gpu();
        Self::new(
            crate::identity::digest_hex(&key.metallib_digest()),
            key.os_build(),
            gpu.name(),
            gpu.registry_id(),
            gpu.family().name(),
        )
    }
}

/// One namespace's entry in the published view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceEntry {
    /// The namespace this entry describes.
    pub identity: NamespaceIdentity,
    /// Whether an operator pinned this namespace, which keeps it published.
    pub pinned: bool,
    /// The use sequence of the last acquire batch that touched it.
    ///
    /// Least-recently-used ordering reads this, and it advances once per batch
    /// rather than once per capture, so a batch cannot reorder its own
    /// namespaces.
    pub last_used_sequence: u64,
    /// The captures this namespace owns.
    pub captures: Vec<String>,
}

impl NamespaceEntry {
    /// An entry for `identity` with the given pin flag, sequence, and captures.
    pub fn new(
        identity: NamespaceIdentity,
        pinned: bool,
        last_used_sequence: u64,
        captures: Vec<String>,
    ) -> Self {
        Self {
            identity,
            pinned,
            last_used_sequence,
            captures,
        }
    }
}

/// The published view: the one catalog every reader resolves against.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Catalog {
    /// The schema version these namespaces are written under.
    pub schema_version: u32,
    /// The generation, which only ever rises.
    pub generation: u64,
    /// The namespaces this view publishes.
    pub namespaces: Vec<NamespaceEntry>,
}

impl Catalog {
    /// An empty catalog at generation zero.
    pub fn new(namespaces: Vec<NamespaceEntry>) -> Self {
        Self {
            schema_version: CATALOG_SCHEMA_VERSION,
            generation: 0,
            namespaces,
        }
    }

    /// The generation after this one.
    ///
    /// The generation is monotonic by construction, so a reader can tell a
    /// newer view from an older one without comparing timestamps.
    pub fn next_generation(&self) -> u64 {
        self.generation + 1
    }

    /// Serialize this catalog.
    pub fn to_json(&self) -> Result<String, SchemaError> {
        serde_json::to_string(self).map_err(|error| SchemaError::Encode(error.to_string()))
    }

    /// Parse a catalog, refusing a schema version this crate does not know.
    pub fn from_json(json: &str) -> Result<Self, SchemaError> {
        let catalog: Self = serde_json::from_str(json)
            .map_err(|error| SchemaError::Malformed(error.to_string()))?;
        if catalog.schema_version != CATALOG_SCHEMA_VERSION {
            return Err(SchemaError::UnknownSchemaVersion {
                found: catalog.schema_version,
                supported: CATALOG_SCHEMA_VERSION,
            });
        }
        Ok(catalog)
    }

    /// Read and parse the catalog at `path`.
    pub fn read(path: &Path) -> Result<Self, SchemaError> {
        let json = std::fs::read_to_string(path).map_err(SchemaError::Io)?;
        Self::from_json(&json)
    }
}

/// What binds a capture's files on disk to that capture.
///
/// The record is written and made durable before the catalog ever references
/// its capture, so a reference never exists for a capture the cache cannot
/// describe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnershipRecord {
    /// The schema version this record is written under.
    pub schema_version: u32,
    /// The capture id this record speaks for.
    pub capture_id: String,
    /// The full namespace identity this capture's pipelines belong to.
    pub namespace: NamespaceIdentity,
    /// The managed path this capture's archive may occupy.
    pub managed_archive_path: String,
    /// The one temporary path the writer serialized that archive to.
    pub temporary_archive_path: String,
    /// The SHA256 digest of the archive bytes, in hex.
    pub digest: String,
    /// The archive's byte size.
    pub byte_size: u64,
}

impl OwnershipRecord {
    /// A record for one capture.
    ///
    /// Both archive paths are stored relative to the cache root, which is the
    /// directory above `captures/`, so the record keeps meaning when the cache
    /// directory is copied elsewhere.
    pub fn for_capture(
        capture_id: impl Into<String>,
        namespace: NamespaceIdentity,
        managed_archive_path: &Path,
        temporary_archive_path: &Path,
        digest: impl Into<String>,
        byte_size: u64,
    ) -> Self {
        Self {
            schema_version: OWNERSHIP_SCHEMA_VERSION,
            capture_id: capture_id.into(),
            namespace,
            managed_archive_path: root_relative(managed_archive_path),
            temporary_archive_path: root_relative(temporary_archive_path),
            digest: digest.into(),
            byte_size,
        }
    }

    /// Whether this record claims `relative_path` as one of its two legal
    /// archive paths.
    ///
    /// A legal path is a claim about identity, not proof of it: the caller must
    /// still check the bytes at that path against the recorded digest and byte
    /// size before anything is bound.
    pub fn names_path(&self, relative_path: &Path) -> bool {
        let candidate = relative_path.to_string_lossy();
        candidate == self.managed_archive_path || candidate == self.temporary_archive_path
    }

    /// Serialize this record.
    pub fn to_json(&self) -> Result<String, SchemaError> {
        serde_json::to_string(self).map_err(|error| SchemaError::Encode(error.to_string()))
    }

    /// Parse an ownership record, refusing an unknown schema version.
    ///
    /// A record that cannot be parsed, or that names a version this crate does
    /// not know, binds nothing: it is not evidence of anything.
    pub fn from_json(json: &str) -> Result<Self, SchemaError> {
        let record: Self = serde_json::from_str(json)
            .map_err(|error| SchemaError::Malformed(error.to_string()))?;
        if record.schema_version != OWNERSHIP_SCHEMA_VERSION {
            return Err(SchemaError::UnknownSchemaVersion {
                found: record.schema_version,
                supported: OWNERSHIP_SCHEMA_VERSION,
            });
        }
        Ok(record)
    }

    /// Read and parse the ownership record at `path`.
    pub fn read(path: &Path) -> Result<Self, SchemaError> {
        let json = std::fs::read_to_string(path).map_err(SchemaError::Io)?;
        Self::from_json(&json)
    }
}

/// Why a record could not be produced or understood.
#[derive(Debug)]
pub enum SchemaError {
    /// The record parses but names a schema version this crate does not know.
    UnknownSchemaVersion { found: u32, supported: u32 },
    /// The bytes are not the JSON this schema describes.
    Malformed(String),
    /// The record could not be serialized.
    Encode(String),
    /// The file could not be read.
    Io(io::Error),
}

impl fmt::Display for SchemaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSchemaVersion { found, supported } => write!(
                formatter,
                "unknown schema version {found}; this crate supports {supported}"
            ),
            Self::Malformed(detail) => write!(formatter, "malformed record: {detail}"),
            Self::Encode(detail) => write!(formatter, "could not encode record: {detail}"),
            Self::Io(error) => write!(formatter, "could not read record: {error}"),
        }
    }
}

impl std::error::Error for SchemaError {}

/// Express `path` relative to the cache root.
///
/// The root is the directory above `captures/`, which is where every managed
/// capture file lives. A path with no `captures/` component is already
/// relative and is returned unchanged.
fn root_relative(path: &Path) -> String {
    let components: Vec<_> = path.components().collect();
    match components
        .iter()
        .position(|part| part.as_os_str() == CAPTURES_DIRECTORY)
    {
        Some(index) => components[index..]
            .iter()
            .map(|part| part.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/"),
        None => path.to_string_lossy().into_owned(),
    }
}

/// The root-relative path of an absolute path under it.
///
/// Returns `None` for a path that is not below the root, which keeps a file
/// outside the cache from being compared against a recorded path.
pub(crate) fn relative_to(root: &Path, path: &Path) -> Option<PathBuf> {
    path.strip_prefix(root).ok().map(Path::to_path_buf)
}
