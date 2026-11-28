//! Ownership verification and publication evidence over a cache on disk.
//!
//! Everything here answers about files. This module takes no lock, runs no
//! reader, and publishes nothing; the lock responsibility for a publish belongs
//! to T11 and for reclaim to T12.
//!
//! **Ownership is attested by a record, never inferred.** A file is bound to a
//! capture only when every one of these holds: a record for that capture parses,
//! carries a known schema version, records the full namespace identity and that
//! capture id, names that file's own current path as one of the capture's two
//! legal archive paths, and the file's actual bytes hash to the recorded digest
//! and match the recorded byte size. A record failing any one of those checks
//! binds nothing at all.
//!
//! **Content identity is not ownership.** An unrelated file whose bytes happen
//! to equal a legitimate archive sits at a path no record claimed, so it stays
//! unbound. That case is never deleted, and neither is any other unbound file:
//! an unbound file is kept on disk, kept out of every catalog, and counted
//! against the byte budget as one conservative unit of its own.
//!
//! The binding rule itself lives in [`crate::cache::measure`], so a verdict here
//! and a measurement there cannot drift apart.

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::measure::{measure, Ownership};
use super::schema::{OwnershipRecord, OWNERSHIP_SCHEMA_VERSION};
use super::CacheLayout;

/// The publication schema version this crate writes and accepts.
pub const RECEIPT_SCHEMA_VERSION: u32 = 1;

/// The revocation schema version this crate writes and accepts.
pub const REVOCATION_SCHEMA_VERSION: u32 = 1;

/// Why a capture cannot be served.
///
/// The three per-capture corruption modes named by the acceptance are separate
/// cases, because each names a different fact about the files: the bytes are
/// short, the bytes no longer match what was recorded, or the record itself is
/// unusable. A lookup reports "not available" for all of them and never returns
/// a capture over corrupt bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotAvailable {
    /// Nothing for that capture id is on disk.
    Missing,
    /// The archive's byte size does not match its record.
    Truncated { expected: u64, found: u64 },
    /// The archive's bytes do not hash to its recorded digest.
    DigestMismatch { expected: String },
    /// The archive hashes correctly but is larger than the record says.
    SizeMismatch { expected: u64, found: u64 },
    /// The ownership record is absent, unparseable, or of an unknown schema.
    UnusableMetadata { reason: String },
    /// No record claims the path the archive actually occupies.
    PathNotClaimed { path: String },
    /// No record names this capture at all.
    NoOwnershipRecord,
}

/// What a lookup found for one capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lookup {
    /// The archive is present and its complete binding holds.
    Available {
        capture_id: String,
        archive_path: PathBuf,
    },
    /// The capture cannot be served, for a named reason.
    NotAvailable(NotAvailable),
}

impl Lookup {
    /// Whether this lookup can be served.
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }
}

/// A publication receipt: the durable evidence that a catalog named a capture.
///
/// A digest proves content integrity, not publication. A capture that passed
/// validation was still not published until a catalog named it, so the receipt
/// is a separate fact from the ownership record and a capture is never
/// published on digest evidence alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptRecord {
    /// The schema version this receipt is written under.
    pub schema_version: u32,
    /// The capture id this receipt speaks for.
    pub capture_id: String,
    /// The namespace identity, which must agree with the ownership record.
    pub namespace: super::schema::NamespaceIdentity,
    /// The archive digest, which must agree with the ownership record.
    pub digest: String,
    /// The archive byte size, which must agree with the ownership record.
    pub byte_size: u64,
    /// The catalog generation at which the capture became referenced.
    pub generation: u64,
}

impl ReceiptRecord {
    /// A receipt for one capture.
    pub fn for_capture(
        capture_id: impl Into<String>,
        namespace: super::schema::NamespaceIdentity,
        digest: impl Into<String>,
        byte_size: u64,
        generation: u64,
    ) -> Self {
        Self {
            schema_version: RECEIPT_SCHEMA_VERSION,
            capture_id: capture_id.into(),
            namespace,
            digest: digest.into(),
            byte_size,
            generation,
        }
    }

    /// Serialize this receipt.
    pub fn to_json(&self) -> Result<String, record::Error> {
        serde_json::to_string(self).map_err(|error| record::Error::Encode(error.to_string()))
    }

    /// Parse a receipt, refusing an unknown schema version.
    pub fn from_json(json: &str) -> Result<Self, record::Error> {
        let receipt: Self = serde_json::from_str(json)
            .map_err(|error| record::Error::Malformed(error.to_string()))?;
        if receipt.schema_version != RECEIPT_SCHEMA_VERSION {
            return Err(record::Error::UnknownSchemaVersion {
                found: receipt.schema_version,
                supported: RECEIPT_SCHEMA_VERSION,
            });
        }
        Ok(receipt)
    }

    /// Whether this receipt agrees with `record` on namespace, digest, and size.
    ///
    /// A receipt that disagrees with the ownership record proves nothing, and
    /// the capture it names is quarantined rather than restored.
    pub fn agrees_with(&self, record: &OwnershipRecord) -> bool {
        self.namespace == record.namespace
            && self.digest == record.digest
            && self.byte_size == record.byte_size
    }
}

/// A revocation: the durable record that a capture was deliberately excluded.
///
/// A receipt outlives the catalog that created it, so excluding a capture is
/// itself a durable step. A revocation record suppresses that capture's receipt
/// so a crash between the excluding catalog rename and the deletion cannot let a
/// surviving receipt republish it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevocationRecord {
    /// The schema version this revocation is written under.
    pub schema_version: u32,
    /// The capture id this revocation suppresses.
    pub capture_id: String,
}

impl RevocationRecord {
    /// A revocation for one capture.
    pub fn for_capture(capture_id: impl Into<String>) -> Self {
        Self {
            schema_version: REVOCATION_SCHEMA_VERSION,
            capture_id: capture_id.into(),
        }
    }

    /// Serialize this revocation.
    pub fn to_json(&self) -> Result<String, record::Error> {
        serde_json::to_string(self).map_err(|error| record::Error::Encode(error.to_string()))
    }

    /// Parse a revocation, refusing an unknown schema version.
    pub fn from_json(json: &str) -> Result<Self, record::Error> {
        let record: Self = serde_json::from_str(json)
            .map_err(|error| record::Error::Malformed(error.to_string()))?;
        if record.schema_version != REVOCATION_SCHEMA_VERSION {
            return Err(record::Error::UnknownSchemaVersion {
                found: record.schema_version,
                supported: REVOCATION_SCHEMA_VERSION,
            });
        }
        Ok(record)
    }
}

/// What the ownership metadata for one capture turned out to be.
///
/// The three cases stay apart because each names a different fact about the
/// files: there is no record at all, there is a record this crate cannot
/// interpret, or there is a record that can be read. Collapsing the middle case
/// into either neighbour loses the reason a capture could not be served, and
/// the two reasons point an operator at different places.
enum Metadata {
    /// No record for that capture id is on disk.
    Absent,
    /// A record is there but cannot be understood: it does not parse, or it
    /// names a schema version this crate does not know.
    Unusable { reason: String },
    /// A record this crate can act on.
    Readable(OwnershipRecord),
}

/// Read the ownership metadata for `capture_id`, keeping the three causes apart.
fn read_metadata(layout: &CacheLayout, capture_id: &str) -> io::Result<Metadata> {
    let path = layout.ownership_path(capture_id);
    if !path.exists() {
        return Ok(Metadata::Absent);
    }
    let json = fs::read_to_string(&path)?;
    Ok(match OwnershipRecord::from_json(&json) {
        Ok(record) => Metadata::Readable(record),
        // The bytes are there and this crate cannot read them. That binds
        // nothing, exactly as an absent record binds nothing, but it is a
        // different fact and a lookup reports it as one.
        Err(error) => Metadata::Unusable {
            reason: error.to_string(),
        },
    })
}

/// Read the ownership record for `capture_id`.
///
/// A record that is absent, unparseable, or of an unknown schema version yields
/// `None`, which binds nothing. That is deliberately the same outcome as "no
/// record exists": neither one authorises anything. A caller that needs to tell
/// those causes apart uses the lookup, which reports them separately.
pub fn ownership_record(
    layout: &CacheLayout,
    capture_id: &str,
) -> io::Result<Option<OwnershipRecord>> {
    Ok(match read_metadata(layout, capture_id)? {
        Metadata::Readable(record) => Some(record),
        Metadata::Absent | Metadata::Unusable { .. } => None,
    })
}

/// Read the publication receipt for `capture_id`, if a parseable one survives.
pub fn receipt(layout: &CacheLayout, capture_id: &str) -> io::Result<Option<ReceiptRecord>> {
    let path = layout.receipt_path(capture_id);
    if !path.exists() {
        return Ok(None);
    }
    let json = fs::read_to_string(&path)?;
    Ok(ReceiptRecord::from_json(&json).ok())
}

/// Whether a revocation record survives for `capture_id`.
pub fn revoked(layout: &CacheLayout, capture_id: &str) -> io::Result<bool> {
    let path = layout.revocation_path(capture_id);
    if !path.exists() {
        return Ok(false);
    }
    let json = fs::read_to_string(&path)?;
    Ok(RevocationRecord::from_json(&json).is_ok())
}

/// Look one capture up, answering about files only.
///
/// The three per-capture corruption modes each produce [`Lookup::NotAvailable`]:
/// a truncated archive, an archive whose bytes no longer match its recorded
/// digest, and unusable capture metadata. No outcome here ever returns a
/// capture over bytes that do not verify.
pub fn lookup(layout: &CacheLayout, capture_id: &str) -> io::Result<Lookup> {
    let archive = layout.archive_path(capture_id);
    let record = match read_metadata(layout, capture_id)? {
        Metadata::Readable(record) => record,
        // The record is there and this crate cannot read it. That is not the
        // same fact as there being no record, so it says so with its own cause.
        Metadata::Unusable { reason } => {
            return Ok(Lookup::NotAvailable(NotAvailable::UnusableMetadata {
                reason,
            }))
        }
        Metadata::Absent => {
            return Ok(Lookup::NotAvailable(if archive.exists() {
                NotAvailable::NoOwnershipRecord
            } else {
                NotAvailable::Missing
            }))
        }
    };

    if !archive.exists() {
        return Ok(Lookup::NotAvailable(NotAvailable::Missing));
    }

    // The complete binding. The record must claim the path the archive
    // actually occupies, and the bytes at that path must match what it records.
    let archive_relative = relative_under(layout.root(), &archive);
    if !record.names_path(&archive_relative) {
        return Ok(Lookup::NotAvailable(NotAvailable::PathNotClaimed {
            path: archive_relative.to_string_lossy().into_owned(),
        }));
    }

    let actual_size = fs::metadata(&archive)?.len();
    let actual_digest = crate::identity::sha256_hex(&fs::read(&archive)?);
    if actual_digest != record.digest {
        // A legal path is a claim about identity, not proof of it. Bytes that do
        // not match the recorded digest bind nothing, so the mode that matters
        // to a caller is a digest mismatch even when the size also differs.
        return Ok(Lookup::NotAvailable(if actual_size < record.byte_size {
            NotAvailable::Truncated {
                expected: record.byte_size,
                found: actual_size,
            }
        } else {
            NotAvailable::DigestMismatch {
                expected: record.digest,
            }
        }));
    }
    if actual_size != record.byte_size {
        return Ok(Lookup::NotAvailable(NotAvailable::SizeMismatch {
            expected: record.byte_size,
            found: actual_size,
        }));
    }

    Ok(Lookup::Available {
        capture_id: capture_id.to_owned(),
        archive_path: archive,
    })
}

/// The files one capture may be reclaimed as, and whether it may be.
///
/// A capture whose complete binding holds is reclaimed as its archive plus its
/// ownership record together. A capture whose binding does not hold is
/// quarantined instead: its files stay on disk, stay out of every catalog, and
/// stay inside the byte budget, because the cache keeps them and cannot prove
/// they are its own.
///
/// Nothing here removes anything. This module answers; T12 removes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReclaimVerdict {
    /// The capture id this verdict is about.
    pub capture_id: String,
    /// Whether the complete binding holds.
    pub bound: bool,
    /// The files that belong to this capture as one group.
    pub files: Vec<PathBuf>,
}

impl ReclaimVerdict {
    /// Whether this capture may be reclaimed as a group rather than quarantined.
    pub fn may_reclaim(&self) -> bool {
        self.bound
    }

    /// Whether this capture must instead be quarantined and kept.
    pub fn must_quarantine(&self) -> bool {
        !self.bound
    }
}

/// Decide whether one capture's files may be reclaimed as a group.
///
/// The verdict reuses [`crate::cache::measure`] for the binding rule itself, so
/// a capture bound here is exactly a capture whose files measure as verified.
pub fn reclaim_verdict(layout: &CacheLayout, capture_id: &str) -> io::Result<ReclaimVerdict> {
    let archive = layout.archive_path(capture_id);
    let record_path = layout.ownership_path(capture_id);
    let mut files = Vec::new();
    for path in [&archive, &record_path] {
        if path.exists() {
            files.push(path.clone());
        }
    }

    let Some(record) = ownership_record(layout, capture_id)? else {
        return Ok(ReclaimVerdict {
            capture_id: capture_id.to_owned(),
            bound: false,
            files,
        });
    };
    if record.capture_id != capture_id {
        return Ok(ReclaimVerdict {
            capture_id: capture_id.to_owned(),
            bound: false,
            files,
        });
    }

    let measured = measure(layout.root())?;
    let archive_relative = relative_under(layout.root(), &archive);
    let archive_bound = measured.files.iter().any(|file| {
        file.relative_path == archive_relative && matches!(file.status, Ownership::Verified(_))
    });

    Ok(ReclaimVerdict {
        capture_id: capture_id.to_owned(),
        bound: archive_bound,
        files,
    })
}

/// Every unbound managed file below the root: residue the cache keeps.
///
/// These files are the quarantined set. They are never deleted, because
/// deleting them would mean guessing that this cache owns them.
pub fn unbound_files(layout: &CacheLayout) -> io::Result<Vec<PathBuf>> {
    let measured = measure(layout.root())?;
    Ok(measured
        .files
        .iter()
        .filter(|file| matches!(file.status, Ownership::Unverified))
        .map(|file| layout.root().join(&file.relative_path))
        .collect())
}

/// A path relative to the cache root, using `/` separators.
///
/// The root-relative form is what an ownership record names, so a record and the
/// file it is checked against have to be expressed the same way before they can
/// be compared.
pub fn relative_under(root: &Path, path: &Path) -> PathBuf {
    let relative = path.strip_prefix(root).unwrap_or(path);
    // Components are joined into one string so the result uses exactly the
    // separators an ownership record stores. Pushing a separator as its own
    // path component would produce a doubled separator and never compare equal.
    let joined = relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/");
    PathBuf::from(joined)
}

/// Why an evidence record could not be produced or understood.
pub mod record {
    use super::*;

    /// The schema version a record this crate reads must carry.
    pub const REQUIRED_SCHEMA_VERSION: u32 = OWNERSHIP_SCHEMA_VERSION;

    /// Why a publication or revocation record could not be read.
    #[derive(Debug)]
    pub enum Error {
        /// The record parses but names a schema version this crate does not know.
        UnknownSchemaVersion { found: u32, supported: u32 },
        /// The bytes are not the JSON this schema describes.
        Malformed(String),
        /// The record could not be serialized.
        Encode(String),
        /// The file could not be read.
        Io(io::Error),
    }

    impl fmt::Display for Error {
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

    impl std::error::Error for Error {}

    /// Convert an evidence error into an I/O error for callers that propagate
    /// both through one channel.
    impl From<Error> for io::Error {
        fn from(error: Error) -> Self {
            match error {
                Error::Io(error) => error,
                other => io::Error::new(io::ErrorKind::InvalidData, other.to_string()),
            }
        }
    }
}
