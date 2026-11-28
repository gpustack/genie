//! The managed set on disk: every byte the byte budget counts, and every
//! namespace the count budget counts.
//!
//! **Which files are metered.** Every regular file below the cache root, except
//! exactly two things: `catalog.json` and everything under `locks/`. Those two
//! are excluded because they are not per-capture data and hold no pipeline
//! data. Nothing else is exempt. A temporary file is metered from the moment it
//! is written and stops being metered only when it is unlinked, so a writer's
//! in-progress bytes already count. Renaming a temporary file into a managed
//! name changes a path and nothing else, so a measurement before and after
//! that rename is the same number. Quarantined files, publication receipts, and
//! residue the cache cannot attribute are all still on disk, and all still
//! counted.
//!
//! **Which namespaces are counted.** A namespace identity comes from a
//! *verified* ownership record, never from a file name and never from a capture
//! id. Two verified captures of one namespace are one identity, and one capture
//! contributes exactly one identity however many files it owns.
//!
//! Verification is the complete binding, and all of it is required: the record
//! parses, carries a known schema version, records the full namespace identity
//! and that capture id, names the file's own current path as one of that
//! capture's two legal archive paths, and the bytes actually at that path hash
//! to the recorded digest and match the recorded byte size. A record failing
//! any one of those checks binds nothing.
//!
//! Records are found by content rather than by file name. S4 writes a record
//! into a `tmp-` name and only S5 renames it, so the X1 mixed state leaves the
//! one record that binds a landed archive under a temporary name; a suffix
//! test would never see it. Probing streams and never holds a whole archive in
//! memory, and a file that is not a record simply binds nothing.
//!
//! A file whose record is absent, unusable, or of an unknown schema version has
//! no verifiable identity at all, so it counts as one conservative namespace
//! unit of its own. That is deliberately the expensive direction: unattributable
//! bytes can make a publish skip, whereas a wrong deletion cannot be undone.
//! Nothing here ever removes a file.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::schema::{relative_to, NamespaceIdentity, OwnershipRecord, OWNERSHIP_SCHEMA_VERSION};

/// The one file below the root that the byte budget excludes.
const CATALOG_FILE: &str = "catalog.json";

/// The one directory below the root whose contents the byte budget excludes.
const LOCKS_DIRECTORY: &str = "locks";

/// The directory holding one capture's two files.
const CAPTURES_DIRECTORY: &str = "captures";

/// The suffix that marks a file as an ownership record.
const OWNERSHIP_SUFFIX: &str = ".meta.json";

/// The suffix that marks a file as a capture archive.
const ARCHIVE_SUFFIX: &str = ".archive";

/// How much of a file to read at a time when digesting it.
const DIGEST_CHUNK: usize = 64 * 1024;

/// How much of a file to read at a time while probing it for a record.
const RECORD_PROBE_CHUNK: usize = 8 * 1024;

/// What the cache could establish about one managed file's ownership.
///
/// The variants are not a label a file keeps: a file moves from
/// [`Ownership::Unverified`] to [`Ownership::Verified`] the moment a complete
/// binding is found for it. That transition is the only thing that establishes
/// ownership, and a matching digest alone never performs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ownership {
    /// A complete binding was found, naming this namespace.
    Verified(NamespaceIdentity),
    /// No complete binding was found, so nothing is claimed about this file.
    Unverified,
}

/// One metered file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedFile {
    /// The file's path relative to the cache root, with `/` separators.
    pub relative_path: PathBuf,
    /// The file's byte size.
    pub byte_size: u64,
    /// What the cache could establish about this file's ownership.
    pub status: Ownership,
}

/// The managed set, as the budgets see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedSet {
    /// Every metered file, in a stable order.
    pub files: Vec<ManagedFile>,
    /// The total metered byte count.
    pub total_bytes: u64,
    /// The namespace unit count: one per distinct verified identity, plus one
    /// conservative unit per file that has no verified identity.
    pub namespace_units: usize,
}

/// Enumerate the managed set below `root`.
///
/// Enumeration is recursive and follows no symlink out of the root: a link
/// pointing at the operator's real cache would otherwise let a measurement
/// count bytes the cache does not own.
pub fn measure(root: &Path) -> io::Result<ManagedSet> {
    let candidates = enumerate(root)?;

    // A record is found by what it says, not by what it is called. S4 writes
    // the record into a `tmp-` name and only S5 renames it to `<id>.meta.json`,
    // so the X1 mixed state leaves the one record that can bind a landed
    // archive sitting under a temporary name. A file name is not an identity
    // and cannot be one here either, so every managed file is probed and a
    // record proves itself by parsing. The probe streams through a bounded
    // reader rather than slurping, so discovering records never pulls a whole
    // archive into memory, and anything that is not a record binds nothing.
    let mut records: Vec<(PathBuf, OwnershipRecord)> = Vec::new();
    for (relative, absolute) in &candidates {
        if let Some(record) = probe_record(absolute) {
            records.push((relative.clone(), record));
        }
    }

    let mut files = Vec::with_capacity(candidates.len());
    let mut total_bytes = 0_u64;
    let mut identities: HashSet<NamespaceIdentity> = HashSet::new();
    let mut conservative_units = 0_usize;

    for (relative, absolute) in &candidates {
        let byte_size = fs::metadata(absolute)?.len();
        total_bytes += byte_size;

        let status = bind(root, relative, absolute, &records);
        match &status {
            Ownership::Verified(identity) => {
                identities.insert(identity.clone());
            }
            Ownership::Unverified => conservative_units += 1,
        }
        files.push(ManagedFile {
            relative_path: relative.clone(),
            byte_size,
            status,
        });
    }

    files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));

    Ok(ManagedSet {
        files,
        total_bytes,
        namespace_units: identities.len() + conservative_units,
    })
}

/// Decide whether one file is bound to a capture, and to which namespace.
///
/// The order of these checks is the order of the ownership rules.
///
/// A record binds itself first. A record at its own managed name speaks for
/// that capture from its id alone. A record anywhere else — the temporary name
/// S4 left it at — is attributed to a namespace only once the archive it names
/// is fully bound to it, so an unattributed record cannot invent an identity.
///
/// Everything else has to be claimed by a record, claimed under a capture id
/// that agrees with the path, and then matched byte for byte. A legal path is a
/// claim about identity rather than proof of it, and a digest match on its own
/// proves only what a file contains.
fn bind(
    root: &Path,
    relative: &Path,
    absolute: &Path,
    records: &[(PathBuf, OwnershipRecord)],
) -> Ownership {
    if let Some((_, record)) = records.iter().find(|(path, _)| path == relative) {
        // The record a capture owns sits at its own managed name, and a record
        // whose id does not match that name describes some other capture.
        if let Some(capture_id) = capture_id_of(relative) {
            if record.capture_id == capture_id {
                return Ownership::Verified(record.namespace.clone());
            }
        } else if record_binds_its_archive(root, record) {
            return Ownership::Verified(record.namespace.clone());
        }
        return Ownership::Unverified;
    }

    for (_, record) in records {
        if !record.names_path(relative) {
            continue;
        }
        // The managed capture id has to agree with the path before anything
        // else is weighed. A record that names one capture's archive while
        // recording a different capture's id describes no capture at all, so
        // neither its path nor a matching digest can make it own these bytes.
        if !names_its_own_capture(record) {
            continue;
        }
        if let Some(capture_id) = managed_capture_id_of(relative) {
            if capture_id != record.capture_id {
                continue;
            }
        }
        if bytes_match(absolute, record) {
            return Ownership::Verified(record.namespace.clone());
        }
    }

    Ownership::Unverified
}

/// Read one file as an ownership record, or as nothing at all.
///
/// The probe streams rather than slurping, so a large archive is never held in
/// memory while the managed set is discovered.
///
/// Deserializing is not enough on its own: `Deserialize` is derived, so it
/// accepts whatever version the bytes carry, and only
/// [`OwnershipRecord::from_json`] refuses an unknown one. A record speaking a
/// schema version this crate does not know is not evidence of anything, so the
/// version is compared here rather than assumed. Without this gate a record at
/// a version this crate cannot interpret would bind a capture exactly like a
/// current one.
fn probe_record(absolute: &Path) -> Option<OwnershipRecord> {
    let file = fs::File::open(absolute).ok()?;
    let reader = BufReader::with_capacity(RECORD_PROBE_CHUNK, file);
    let record: OwnershipRecord = serde_json::from_reader(reader).ok()?;
    if record.schema_version != OWNERSHIP_SCHEMA_VERSION {
        return None;
    }
    Some(record)
}

/// Whether the archive this record describes is fully bound to it.
///
/// This is the complete binding checked end to end: the record names its own
/// capture's managed path, and one of its two legal archive paths really holds
/// exactly the digest and byte size the record wrote down. Only then may a
/// record still sitting at a temporary name be attributed to that namespace.
fn record_binds_its_archive(root: &Path, record: &OwnershipRecord) -> bool {
    if !names_its_own_capture(record) {
        return false;
    }
    [&record.managed_archive_path, &record.temporary_archive_path]
        .into_iter()
        .any(|claimed| {
            let relative = Path::new(claimed);
            managed_capture_id_of(relative).is_none_or(|capture_id| capture_id == record.capture_id)
                && bytes_match(&root.join(relative), record)
        })
}

/// Whether a record describes the capture whose id it records.
///
/// A record's managed archive path is fixed by its capture id, so a record
/// whose two paths do not sit under that capture describes nothing this cache
/// can act on.
fn names_its_own_capture(record: &OwnershipRecord) -> bool {
    record.managed_archive_path == managed_archive_name(&record.capture_id)
}

/// The one managed archive path a capture id may own.
fn managed_archive_name(capture_id: &str) -> String {
    format!("{CAPTURES_DIRECTORY}/{capture_id}{ARCHIVE_SUFFIX}")
}

/// The capture id a managed archive path carries, when it carries one.
fn managed_capture_id_of(relative: &Path) -> Option<&str> {
    if relative.parent() != Some(Path::new(CAPTURES_DIRECTORY)) {
        return None;
    }
    relative.file_name()?.to_str()?.strip_suffix(ARCHIVE_SUFFIX)
}

/// Whether the bytes at `absolute` are exactly what `record` recorded.
fn bytes_match(absolute: &Path, record: &OwnershipRecord) -> bool {
    let Ok(metadata) = fs::metadata(absolute) else {
        return false;
    };
    if metadata.len() != record.byte_size {
        return false;
    }
    matches!(digest_of(absolute), Ok(actual) if actual == record.digest)
}

/// Every regular file below `root` that the budget counts.
fn enumerate(root: &Path) -> io::Result<Vec<(PathBuf, PathBuf)>> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_path_buf()];

    while let Some(directory) = pending.pop() {
        let entries = fs::read_dir(&directory)?;
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            let absolute = entry.path();

            if file_type.is_dir() {
                let Some(relative) = relative_to(root, &absolute) else {
                    continue;
                };
                if relative == Path::new(LOCKS_DIRECTORY) {
                    continue;
                }
                pending.push(absolute);
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            let Some(relative) = relative_to(root, &absolute) else {
                continue;
            };
            if relative == Path::new(CATALOG_FILE) || relative.starts_with(LOCKS_DIRECTORY) {
                continue;
            }
            found.push((relative, absolute));
        }
    }

    Ok(found)
}

/// The capture id a managed file name carries, when it carries one.
///
/// Only a managed record name is read as an id. A capture id is never used as
/// a namespace identity, so reading one here can never manufacture an identity
/// out of a file name.
fn capture_id_of(relative: &Path) -> Option<String> {
    relative
        .file_name()?
        .to_str()?
        .strip_suffix(OWNERSHIP_SUFFIX)
        .map(str::to_owned)
}

/// The SHA256 digest of a file's bytes, in lowercase hex.
///
/// The file is read in chunks so a large archive is never held in memory
/// whole.
fn digest_of(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; DIGEST_CHUNK];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Ok(crate::identity::digest_hex(&digest))
}

/// Every distinct namespace identity the set verifies, for a caller that needs
/// them by name rather than by count.
pub fn verified_identities(set: &ManagedSet) -> BTreeMap<NamespaceIdentity, Vec<PathBuf>> {
    let mut grouped: BTreeMap<NamespaceIdentity, Vec<PathBuf>> = BTreeMap::new();
    for file in &set.files {
        if let Ownership::Verified(identity) = &file.status {
            grouped
                .entry(identity.clone())
                .or_default()
                .push(file.relative_path.clone());
        }
    }
    grouped
}
