//! What the published view is after a crash, and which captures that view names.
//!
//! Recovery answers about files and takes no lock. The startup episode and the
//! receipt backfill are T11's, and the unlink that reclaim performs is T12's.
//!
//! **Two proofs of publication, and neither proof missing is not the same as
//! never published.** A crash between the catalog rename and the receipt write
//! leaves a capture a catalog named but that has no receipt. A valid catalog
//! proves publication on its own, so recovery must not read the missing receipt
//! as proof the capture was never published. Recovery therefore accepts either
//! proof: a surviving valid catalog that names the capture, or a durable
//! receipt for it.
//!
//! **The catalog is the authority and is consulted first.** A valid catalog
//! means schema-valid *and* reference-complete, and a catalog that merely parses
//! proves neither, so recovery checks both. A durable receipt restores a
//! capture on its own only when no valid catalog survives.
//!
//! **A revocation suppresses a receipt.** Excluding a capture is itself a
//! durable step, so a revocation stops a surviving receipt from republishing a
//! capture that was deliberately excluded. A revocation for a capture a valid
//! surviving catalog still names is **stale**: the catalog is the authority on
//! what is currently published, so such a record is cleaned up rather than
//! honoured. It never overrides the catalog in the other direction either.
//!
//! **Verification is never publication.** A capture whose archive and metadata
//! both verify but that no catalog ever named stays an orphan. That is what
//! stops digest evidence alone from publishing anything.

use std::fs;
use std::io;

use super::evidence;
use super::schema::{Catalog, NamespaceIdentity};
use super::CacheLayout;

/// How the published view on disk compares to what it must be.
///
/// Schema validity and reference completeness are separate criteria. A catalog
/// that parses proves neither of them, so recovery checks both and reports
/// which one failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogState {
    /// Schema-valid and reference-complete: every capture it names exists and
    /// matches its recorded digest. This is the authority.
    Valid(Box<Catalog>),
    /// It parses under a known schema version, but at least one capture it
    /// names is missing or no longer matches its digest.
    ReferenceIncomplete { missing: Vec<String> },
    /// It does not parse under a known schema version.
    SchemaInvalid { reason: String },
    /// There is no catalog on disk.
    Absent,
}

impl CatalogState {
    /// Whether this catalog may be treated as the published view.
    pub fn is_valid(&self) -> bool {
        matches!(self, Self::Valid(_))
    }

    /// The catalog, when it is the authority.
    pub fn catalog(&self) -> Option<&Catalog> {
        match self {
            Self::Valid(catalog) => Some(catalog),
            _ => None,
        }
    }
}

/// What recovery concluded about one capture on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureVerdict {
    /// A valid catalog names it and it verifies.
    Published {
        capture_id: String,
        namespace: NamespaceIdentity,
    },
    /// No valid catalog survived, but a durable receipt restores it and its
    /// archive still verifies against both the receipt and the ownership
    /// record.
    RestoredFromReceipt {
        capture_id: String,
        namespace: NamespaceIdentity,
    },
    /// It verifies but carries no publication evidence at all. It stays an
    /// orphan: not published, and counted against the byte budget.
    Orphan { capture_id: String },
    /// A revocation record suppresses it.
    Revoked { capture_id: String },
    /// A revocation names it but a valid catalog still names it too, so the
    /// revocation is stale and is cleaned up rather than honoured.
    StaleRevocation { capture_id: String },
    /// It is on disk but cannot be verified, so it is quarantined rather than
    /// deleted and never published.
    Quarantined { capture_id: String, reason: String },
    /// Nothing for that capture id is on disk.
    Absent,
}

/// The whole recovery answer for one cache root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryReport {
    /// How the published view on disk compares to what it must be.
    pub catalog_state: CatalogState,
    /// Every capture found on disk, in capture-id order.
    pub verdicts: Vec<CaptureVerdict>,
}

impl RecoveryReport {
    /// The captures this report would publish or restore.
    pub fn published(&self) -> Vec<&CaptureVerdict> {
        self.verdicts
            .iter()
            .filter(|verdict| {
                matches!(
                    verdict,
                    CaptureVerdict::Published { .. } | CaptureVerdict::RestoredFromReceipt { .. }
                )
            })
            .collect()
    }

    /// The captures that stay unpublished because nothing proves they were
    /// published.
    pub fn orphans(&self) -> Vec<&CaptureVerdict> {
        self.verdicts
            .iter()
            .filter(|verdict| matches!(verdict, CaptureVerdict::Orphan { .. }))
            .collect()
    }
}

/// Assess the published view on disk.
///
/// Both criteria are checked: the catalog must parse under a known schema
/// version, and every capture it names must exist and match its recorded digest.
pub fn assess_catalog(layout: &CacheLayout) -> CatalogState {
    let path = layout.catalog_path();
    if !path.exists() {
        return CatalogState::Absent;
    }
    // The reason a catalog is not the authority has to survive, because a read
    // failure and a content failure are different facts. "Could not be read"
    // says the bytes may be perfectly good and merely unreachable, which is
    // what an operator needs to be told; reporting that as a parse failure
    // blames the file for something the filesystem did. Both outcomes are the
    // same conservative no-valid-catalog path, so neither is ever published.
    let catalog = match fs::read_to_string(&path) {
        Ok(json) => match Catalog::from_json(&json) {
            Ok(catalog) => catalog,
            Err(error) => {
                return CatalogState::SchemaInvalid {
                    reason: format!(
                        "the catalog does not parse under a known schema version: {error}"
                    ),
                }
            }
        },
        Err(error) => {
            return CatalogState::SchemaInvalid {
                reason: format!("the catalog could not be read: {error}"),
            }
        }
    };

    // Reference completeness: every capture the catalog names must exist and
    // still match its recorded digest.
    let mut missing = Vec::new();
    for entry in &catalog.namespaces {
        for capture_id in &entry.captures {
            match evidence::lookup(layout, capture_id) {
                Ok(evidence::Lookup::Available { .. }) => {}
                _ => missing.push(capture_id.clone()),
            }
        }
    }
    if missing.is_empty() {
        CatalogState::Valid(Box::new(catalog))
    } else {
        CatalogState::ReferenceIncomplete { missing }
    }
}

/// Work out what the published view is after a crash.
pub fn recover(layout: &CacheLayout) -> io::Result<RecoveryReport> {
    let catalog_state = assess_catalog(layout);
    let catalog = catalog_state.catalog();
    let mut verdicts = Vec::new();

    for capture_id in capture_ids_on_disk(layout)? {
        let named_by_catalog = catalog.is_some_and(|catalog| {
            catalog
                .namespaces
                .iter()
                .any(|entry| entry.captures.iter().any(|id| id == &capture_id))
        });

        // A capture a valid catalog does not name is never restored, whatever
        // else survives on disk.
        if catalog.is_some() && !named_by_catalog {
            verdicts.push(if evidence::revoked(layout, &capture_id)? {
                CaptureVerdict::Revoked {
                    capture_id: capture_id.clone(),
                }
            } else {
                CaptureVerdict::Orphan {
                    capture_id: capture_id.clone(),
                }
            });
            continue;
        }

        // The archive has to verify before anything can be published for it.
        let lookup = evidence::lookup(layout, &capture_id)?;
        let available = match &lookup {
            evidence::Lookup::Available { .. } => true,
            evidence::Lookup::NotAvailable(reason) => {
                verdicts.push(CaptureVerdict::Quarantined {
                    capture_id,
                    reason: format!("{reason:?}"),
                });
                continue;
            }
        };
        debug_assert!(available);

        let Some(record) = evidence::ownership_record(layout, &capture_id)? else {
            verdicts.push(CaptureVerdict::Quarantined {
                capture_id,
                reason: "no parseable ownership record".to_owned(),
            });
            continue;
        };

        if evidence::revoked(layout, &capture_id)? {
            if named_by_catalog {
                // The catalog still names it, so the revocation is stale. The
                // catalog is the authority and the record is cleaned up, not
                // honoured.
                verdicts.push(CaptureVerdict::StaleRevocation { capture_id });
            } else {
                verdicts.push(CaptureVerdict::Revoked { capture_id });
            }
            continue;
        }

        if named_by_catalog {
            // A valid catalog names it and it verifies: the catalog is the
            // proof, and a missing receipt never removes it.
            verdicts.push(CaptureVerdict::Published {
                capture_id,
                namespace: record.namespace,
            });
            continue;
        }

        // No valid catalog survived, so a durable receipt may restore it on its
        // own. It has to agree with the ownership record, or it proves nothing.
        let restored = evidence::receipt(layout, &capture_id)?
            .filter(|receipt| receipt.agrees_with(&record))
            .map(|receipt| receipt.namespace);
        match restored {
            Some(namespace) => verdicts.push(CaptureVerdict::RestoredFromReceipt {
                capture_id,
                namespace,
            }),
            None => verdicts.push(CaptureVerdict::Orphan { capture_id }),
        }
    }

    Ok(RecoveryReport {
        catalog_state,
        verdicts,
    })
}

/// Every capture id the cache has files for, in a stable order.
///
/// The set comes from the archives on disk rather than from any one record, so
/// a capture whose metadata is unusable still appears and is judged rather than
/// quietly dropped.
fn capture_ids_on_disk(layout: &CacheLayout) -> io::Result<Vec<String>> {
    let mut ids = Vec::new();
    let entries = match fs::read_dir(layout.captures_path()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(ids),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(id) = name.strip_suffix(".archive") else {
            continue;
        };
        ids.push(id.to_owned());
    }
    ids.sort();
    ids.dedup();
    Ok(ids)
}
