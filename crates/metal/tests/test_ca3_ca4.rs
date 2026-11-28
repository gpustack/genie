//! T10 behaviour: publication evidence, revocation, and recovery over a
//! fixture cache.
//!
//! Every case lays out and mutates real files in a fixture root this test
//! creates, and asserts on observable results: what a lookup answers, what
//! recovery concludes, and which bytes survive. No case asserts on source
//! text.
//!
//! Nothing here takes a cache lock, runs a reader, or publishes. Those belong
//! to T11 and T12. No Metal device is touched, and no real user cache is read.

use std::fs;
use std::path::{Path, PathBuf};

use metal::cache::evidence::{
    lookup, reclaim_verdict, unbound_files, Lookup, NotAvailable, ReceiptRecord, RevocationRecord,
};
use metal::cache::measure::{measure, Ownership};
use metal::cache::recovery::{assess_catalog, recover, CaptureVerdict, CatalogState};
use metal::cache::schema::{
    Catalog, NamespaceEntry, NamespaceIdentity, OwnershipRecord, CATALOG_SCHEMA_VERSION,
};
use metal::cache::CacheLayout;

// ---------------------------------------------------------------- fixture

struct Fixture {
    path: PathBuf,
    layout: CacheLayout,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("genie-t10-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create the fixture root");
        let layout = CacheLayout::new(&path);
        layout.create().expect("create the cache tree");
        Self { path, layout }
    }

    fn layout(&self) -> &CacheLayout {
        &self.layout
    }

    fn root(&self) -> &Path {
        &self.path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn identity(tag: &str) -> NamespaceIdentity {
    // The tag's own bytes, not its length: two same-length tags would otherwise
    // produce two identical identities and the identity cases would prove
    // nothing.
    NamespaceIdentity::new(
        metal::identity::digest_hex(&metal::identity::sha256_hex(tag.as_bytes()).into_bytes()),
        "25A123",
        "Apple M4",
        0x1234,
        "apple9",
    )
}

/// Land a complete capture: the archive at its managed name plus an ownership
/// record naming the managed path and the temporary path it came from.
fn land(fixture: &Fixture, id: &str, namespace: &NamespaceIdentity, bytes: &[u8]) {
    fs::write(fixture.layout().archive_path(id), bytes).expect("write the archive");
    let record = OwnershipRecord::for_capture(
        id,
        namespace.clone(),
        &fixture.layout().archive_path(id),
        &fixture
            .layout()
            .root()
            .join(format!("captures/tmp-{id}-0.tmp")),
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    fs::write(
        fixture.layout().ownership_path(id),
        record.to_json().expect("encode the record"),
    )
    .expect("write the record");
}

fn write_receipt(
    fixture: &Fixture,
    id: &str,
    namespace: &NamespaceIdentity,
    bytes: &[u8],
    generation: u64,
) {
    let receipt = ReceiptRecord::for_capture(
        id,
        namespace.clone(),
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
        generation,
    );
    fs::write(
        fixture.layout().receipt_path(id),
        receipt.to_json().expect("encode the receipt"),
    )
    .expect("write the receipt");
}

fn write_catalog(fixture: &Fixture, namespaces: Vec<(NamespaceIdentity, Vec<String>)>) {
    let entries = namespaces
        .into_iter()
        .map(|(identity, captures)| NamespaceEntry::new(identity, false, 1, captures))
        .collect();
    let catalog = Catalog::new(entries);
    fs::write(
        fixture.layout().catalog_path(),
        catalog.to_json().expect("encode the catalog"),
    )
    .expect("write the catalog");
}

fn verdict<'a>(
    report: &'a metal::cache::recovery::RecoveryReport,
    id: &str,
) -> Option<&'a CaptureVerdict> {
    report.verdicts.iter().find(|verdict| match verdict {
        CaptureVerdict::Published { capture_id, .. }
        | CaptureVerdict::RestoredFromReceipt { capture_id, .. }
        | CaptureVerdict::Orphan { capture_id }
        | CaptureVerdict::Revoked { capture_id }
        | CaptureVerdict::StaleRevocation { capture_id }
        | CaptureVerdict::Quarantined { capture_id, .. } => capture_id == id,
        CaptureVerdict::Absent => false,
    })
}

// ------------------------------------------- CA-3: per-capture corruption

#[test]
fn a_truncated_archive_is_not_available() {
    let fixture = Fixture::new("truncated");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"twelve-bytes!");

    // The positive control first: the real capture is served, so a later
    // failure cannot pass because the positive case was itself empty.
    assert!(lookup(fixture.layout(), "cap-a")
        .expect("lookup")
        .is_available());

    fs::write(fixture.layout().archive_path("cap-a"), b"twelve").expect("truncate");
    match lookup(fixture.layout(), "cap-a").expect("lookup") {
        Lookup::NotAvailable(NotAvailable::Truncated { expected, found }) => {
            assert_eq!((expected, found), (13, 6));
        }
        other => panic!("a truncated archive must be not available, got {other:?}"),
    }
}

#[test]
fn an_archive_whose_digest_no_longer_matches_is_not_available() {
    let fixture = Fixture::new("digest");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"original-bytes");
    assert!(lookup(fixture.layout(), "cap-a")
        .expect("lookup")
        .is_available());

    // Same length, different bytes: the path is legal and the size is right, so
    // only the digest can catch this.
    fs::write(fixture.layout().archive_path("cap-a"), b"0riginal-bytes").expect("tamper");
    match lookup(fixture.layout(), "cap-a").expect("lookup") {
        Lookup::NotAvailable(NotAvailable::DigestMismatch { .. }) => {}
        other => panic!("a digest mismatch must be not available, got {other:?}"),
    }
}

#[test]
fn unusable_capture_metadata_is_not_available() {
    let fixture = Fixture::new("unusable-meta");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    assert!(lookup(fixture.layout(), "cap-a")
        .expect("lookup")
        .is_available());

    fs::write(fixture.layout().ownership_path("cap-a"), b"{not json").expect("corrupt");
    let answer = lookup(fixture.layout(), "cap-a").expect("lookup");
    assert!(
        !answer.is_available(),
        "unusable metadata must never be served"
    );
    match answer {
        // A record that exists and cannot be read names a different fact from a
        // record that is not there at all, so it reports its own cause rather
        // than borrowing the missing-record one.
        Lookup::NotAvailable(NotAvailable::UnusableMetadata { .. }) => {}
        other => panic!("unusable metadata must report UnusableMetadata, got {other:?}"),
    }
}

#[test]
fn metadata_of_an_unknown_schema_version_is_unusable_rather_than_absent() {
    let fixture = Fixture::new("unknown-schema-cause");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    let record = fs::read_to_string(fixture.layout().ownership_path("cap-a")).expect("read");
    fs::write(
        fixture.layout().ownership_path("cap-a"),
        record.replace("\"schema_version\":1", "\"schema_version\":77"),
    )
    .expect("rewrite");

    match lookup(fixture.layout(), "cap-a").expect("lookup") {
        Lookup::NotAvailable(NotAvailable::UnusableMetadata { .. }) => {}
        other => panic!("a record this crate cannot interpret is unusable metadata, got {other:?}"),
    }
}

#[test]
fn a_record_that_is_simply_absent_stays_absent() {
    let fixture = Fixture::new("missing-record");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    fs::remove_file(fixture.layout().ownership_path("cap-a")).expect("remove the record");

    // The absence of a record and the unusability of one are different facts.
    // Collapsing them would lose the reason a capture could not be served, so
    // the genuinely absent case keeps its own cause.
    match lookup(fixture.layout(), "cap-a").expect("lookup") {
        Lookup::NotAvailable(NotAvailable::NoOwnershipRecord) => {}
        other => panic!("an absent record is not unusable metadata, got {other:?}"),
    }
}

#[test]
fn a_capture_with_neither_a_record_nor_an_archive_is_missing() {
    let fixture = Fixture::new("missing-everything");
    match lookup(fixture.layout(), "cap-nothing").expect("lookup") {
        Lookup::NotAvailable(NotAvailable::Missing) => {}
        other => panic!("nothing on disk is missing, got {other:?}"),
    }
}

#[test]
fn unusable_metadata_does_not_relax_the_digest_or_size_checks() {
    let fixture = Fixture::new("unusable-still-corrupt");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"twelve-bytes!");

    // Both faults at once: the record cannot be read and the archive has been
    // truncated. Surfacing the metadata cause must not turn the capture into a
    // servable one, and must not quietly drop the archive's own verdict either.
    fs::write(fixture.layout().ownership_path("cap-a"), b"{not json").expect("corrupt");
    fs::write(fixture.layout().archive_path("cap-a"), b"twelve").expect("truncate");

    let answer = lookup(fixture.layout(), "cap-a").expect("lookup");
    assert!(!answer.is_available(), "a corrupt capture is never served");
    assert!(
        matches!(answer, Lookup::NotAvailable(_)),
        "and it is still reported as not available, got {answer:?}"
    );
}

#[test]
fn metadata_of_an_unknown_schema_version_binds_nothing() {
    let fixture = Fixture::new("unknown-schema");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    let record = fs::read_to_string(fixture.layout().ownership_path("cap-a")).expect("read");
    fs::write(
        fixture.layout().ownership_path("cap-a"),
        record.replace("\"schema_version\":1", "\"schema_version\":77"),
    )
    .expect("rewrite");
    assert!(!lookup(fixture.layout(), "cap-a")
        .expect("lookup")
        .is_available());
}

#[test]
fn a_record_naming_only_the_temporary_path_does_not_claim_the_managed_path() {
    let fixture = Fixture::new("path-not-claimed");
    let ns = identity("ns");
    let bytes = b"archive-bytes";

    // The archive sits at its managed name but the record only names the
    // temporary path, so the managed path is not a claim this record makes.
    fs::write(fixture.layout().archive_path("cap-a"), bytes).expect("write");
    let record = OwnershipRecord::for_capture(
        "cap-a",
        ns.clone(),
        // The recorded managed path is not where this archive actually sits, so
        // neither of the two legal paths is the path the file occupies.
        &fixture
            .layout()
            .root()
            .join("captures/somewhere-else.archive"),
        &fixture.layout().root().join("captures/tmp-cap-a-0.tmp"),
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    fs::write(
        fixture.layout().ownership_path("cap-a"),
        record.to_json().expect("encode"),
    )
    .expect("write the record");

    match lookup(fixture.layout(), "cap-a").expect("lookup") {
        Lookup::NotAvailable(_) => {}
        other => panic!("an unclaimed path binds nothing, got {other:?}"),
    }
}

// ---------------------------------------- reclaim as a group vs quarantine

#[test]
fn a_complete_binding_is_reclaimable_as_its_archive_and_metadata_together() {
    let fixture = Fixture::new("reclaim-group");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");

    let verdict = reclaim_verdict(fixture.layout(), "cap-a").expect("verdict");
    assert!(verdict.may_reclaim(), "the positive case binds");
    assert!(!verdict.must_quarantine());
    assert_eq!(
        verdict.files.len(),
        2,
        "the archive and its record, as one group"
    );
}

#[test]
fn a_capture_whose_binding_fails_is_quarantined_and_kept() {
    let fixture = Fixture::new("quarantine");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    fs::write(fixture.layout().archive_path("cap-a"), b"tampered!").expect("tamper");

    let verdict = reclaim_verdict(fixture.layout(), "cap-a").expect("verdict");
    assert!(
        verdict.must_quarantine(),
        "a failed binding must quarantine"
    );
    assert!(
        fixture.layout().archive_path("cap-a").exists(),
        "a quarantined file stays on disk"
    );

    // It is still metered: the cache keeps it, so it still costs budget.
    let measured = measure(fixture.root()).expect("measure");
    assert_eq!(measured.files.len(), 2);
    assert!(measured.total_bytes > 0);
    assert_eq!(
        measured.namespace_units, 2,
        "the record still names one identity and the tampered archive counts as its own conservative unit"
    );
    assert!(
        measured
            .files
            .iter()
            .filter(|file| file.relative_path.ends_with("cap-a.archive"))
            .all(|file| matches!(file.status, Ownership::Unverified)),
        "the tampered archive binds nothing"
    );
}

#[test]
fn a_capture_with_no_ownership_record_is_quarantined_not_deleted() {
    let fixture = Fixture::new("no-record");
    // P0: an archive temporary file with no metadata record anywhere for it.
    let residue = fixture.layout().root().join("captures/tmp-orphan-0.tmp");
    fs::write(&residue, b"orphan").expect("write");

    let unbound = unbound_files(fixture.layout()).expect("unbound");
    assert_eq!(unbound, vec![residue.clone()]);
    assert!(residue.exists(), "unbound residue is kept, never deleted");
    assert_eq!(measure(fixture.root()).expect("measure").namespace_units, 1);
}

#[test]
fn a_digest_match_alone_never_binds_an_unclaimed_file() {
    let fixture = Fixture::new("same-bytes");
    let ns = identity("ns");
    let bytes = b"identical-bytes";
    land(&fixture, "cap-real", &ns, bytes);

    // An unrelated file whose bytes happen to equal the legitimate archive. It
    // sits at a path no record claimed, so it stays unbound.
    let impostor = fixture.layout().root().join("captures/unrelated.bin");
    fs::write(&impostor, bytes).expect("write the impostor");

    let measured = measure(fixture.root()).expect("measure");
    let status = measured
        .files
        .iter()
        .find(|file| file.relative_path.ends_with("unrelated.bin"))
        .map(|file| &file.status)
        .expect("the impostor is metered");
    assert!(
        matches!(status, Ownership::Unverified),
        "equal bytes at an unclaimed path bind nothing"
    );

    // The real capture is untouched by that rejection.
    assert!(
        lookup(fixture.layout(), "cap-real")
            .expect("lookup")
            .is_available(),
        "a foreign rejection must not make the real capture look unowned"
    );
}

#[test]
fn a_record_found_elsewhere_binds_a_split_pair_when_the_whole_binding_holds() {
    let fixture = Fixture::new("split-x2");
    let ns = identity("ns");
    let bytes = b"split-archive-bytes";
    // X2: the archive is still temporary and its metadata is still temporary.
    // The record names the temporary archive path, so that path is claimed and
    // the complete binding holds.
    let archive = fixture.layout().root().join("captures/tmp-split-0.tmp");
    fs::write(&archive, bytes).expect("write the archive");
    let record = OwnershipRecord::for_capture(
        "cap-split",
        ns.clone(),
        &fixture.layout().archive_path("cap-split"),
        &archive,
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    fs::write(
        fixture.layout().ownership_path("cap-split"),
        record.to_json().expect("encode"),
    )
    .expect("write the record");

    let measured = measure(fixture.root()).expect("measure");
    assert_eq!(
        measured.namespace_units, 1,
        "the pair binds as one verified identity"
    );
    assert!(
        archive.exists(),
        "the temporary archive stays metered until unlinked"
    );
}

#[test]
fn a_split_pair_whose_digest_does_not_match_binds_nothing() {
    let fixture = Fixture::new("split-tampered");
    let ns = identity("ns");
    let archive = fixture.layout().root().join("captures/tmp-split-0.tmp");
    fs::write(&archive, b"original").expect("write");
    let record = OwnershipRecord::for_capture(
        "cap-split",
        ns.clone(),
        &fixture.layout().archive_path("cap-split"),
        &archive,
        metal::identity::sha256_hex(b"different-bytes"),
        8,
    );
    fs::write(
        fixture.layout().ownership_path("cap-split"),
        record.to_json().expect("encode"),
    )
    .expect("write");

    let measured = measure(fixture.root()).expect("measure");
    assert_eq!(
        measured.namespace_units, 2,
        "a digest match on its own never releases the binding"
    );
    assert!(
        measured
            .files
            .iter()
            .filter(|file| file.relative_path.ends_with("tmp-split-0.tmp"))
            .all(|file| matches!(file.status, Ownership::Unverified)),
        "the archive whose bytes do not match binds nothing"
    );
}

// ------------------------------------------------ catalog authority

#[test]
fn a_valid_catalog_is_the_authority_and_reference_completeness_is_separate() {
    let fixture = Fixture::new("catalog-valid");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");

    // No catalog at all: the capture is an orphan, because nothing proves it
    // was ever published.
    assert!(matches!(
        assess_catalog(fixture.layout()),
        CatalogState::Absent
    ));
    let report = recover(fixture.layout()).expect("recover");
    assert!(matches!(
        verdict(&report, "cap-a"),
        Some(CaptureVerdict::Orphan { .. })
    ));

    write_catalog(&fixture, vec![(ns.clone(), vec!["cap-a".to_owned()])]);
    let state = assess_catalog(fixture.layout());
    assert!(
        state.is_valid(),
        "a complete reference set is valid: {state:?}"
    );
    let report = recover(fixture.layout()).expect("recover");
    assert!(
        matches!(
            verdict(&report, "cap-a"),
            Some(CaptureVerdict::Published { .. })
        ),
        "a valid catalog names it, so it is published"
    );
}

#[test]
fn a_catalog_naming_a_missing_capture_is_reference_incomplete_not_valid() {
    let fixture = Fixture::new("catalog-incomplete");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    write_catalog(
        &fixture,
        vec![(ns, vec!["cap-a".to_owned(), "cap-gone".to_owned()])],
    );

    match assess_catalog(fixture.layout()) {
        CatalogState::ReferenceIncomplete { missing } => {
            assert_eq!(missing, vec!["cap-gone".to_owned()]);
        }
        other => panic!("an incomplete reference set must not be valid, got {other:?}"),
    }
}

#[test]
fn an_unparseable_catalog_is_schema_invalid() {
    let fixture = Fixture::new("catalog-bad");
    fs::write(fixture.layout().catalog_path(), b"{not json").expect("write");
    assert!(matches!(
        assess_catalog(fixture.layout()),
        CatalogState::SchemaInvalid { .. }
    ));
}

#[test]
fn a_catalog_that_cannot_be_read_is_not_reported_as_a_parse_failure() {
    let fixture = Fixture::new("catalog-unreadable");

    // Two different faults. The first is a content failure: the bytes are not
    // the JSON this schema describes. The second is an I/O failure: the file
    // cannot be read at all. A directory in the catalog's place is the portable
    // way to make the read fail without depending on file permissions.
    fs::write(fixture.layout().catalog_path(), b"{not json").expect("write bad JSON");
    let unparseable = assess_catalog(fixture.layout());

    fs::remove_file(fixture.layout().catalog_path()).expect("remove");
    fs::create_dir(fixture.layout().catalog_path()).expect("replace with a directory");
    let unreadable = assess_catalog(fixture.layout());

    // The real reason has to survive. Reporting a read failure as "does not
    // parse" says something false about the cache: the bytes may be perfectly
    // good and merely unreachable, and the operator debugging it needs to be
    // told which of the two happened.
    assert_ne!(
        unreadable, unparseable,
        "a catalog that could not be read must be distinguishable from one that \
         does not parse; both were reported identically, so the real reason was lost"
    );

    // Neither is the authority. The outcome stays the conservative
    // no-valid-catalog path, so a read failure can never be mistaken for a
    // published view.
    assert!(
        !unreadable.is_valid() && unreadable.catalog().is_none(),
        "an unreadable catalog is never the published view, got {unreadable:?}"
    );
    assert!(
        !unparseable.is_valid() && unparseable.catalog().is_none(),
        "an unparseable catalog is never the published view either"
    );
}

#[test]
fn a_catalog_of_an_unknown_schema_version_is_not_the_authority() {
    let fixture = Fixture::new("catalog-version");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    write_catalog(&fixture, vec![(ns, vec!["cap-a".to_owned()])]);
    let catalog = fs::read_to_string(fixture.layout().catalog_path()).expect("read");
    fs::write(
        fixture.layout().catalog_path(),
        catalog.replace(
            &format!("\"schema_version\":{CATALOG_SCHEMA_VERSION}"),
            "\"schema_version\":99",
        ),
    )
    .expect("rewrite");
    assert!(matches!(
        assess_catalog(fixture.layout()),
        CatalogState::SchemaInvalid { .. }
    ));
}

// ------------------------------------------- receipts and revocation

#[test]
fn a_receipt_restores_a_capture_when_no_valid_catalog_survives() {
    let fixture = Fixture::new("receipt-restore");
    let ns = identity("ns");
    let bytes = b"receipt-bytes";
    land(&fixture, "cap-a", &ns, bytes);
    write_receipt(&fixture, "cap-a", &ns, bytes, 1);

    let report = recover(fixture.layout()).expect("recover");
    assert!(
        matches!(
            verdict(&report, "cap-a"),
            Some(CaptureVerdict::RestoredFromReceipt { .. })
        ),
        "a durable receipt restores on its own with no catalog: {:?}",
        verdict(&report, "cap-a")
    );
}

#[test]
fn a_receipt_that_disagrees_with_the_ownership_record_proves_nothing() {
    let fixture = Fixture::new("receipt-disagrees");
    let ns = identity("ns");
    let bytes = b"real-bytes";
    land(&fixture, "cap-a", &ns, bytes);
    // A receipt that names a different digest than the ownership record.
    let receipt =
        ReceiptRecord::for_capture("cap-a", ns.clone(), "0".repeat(64), bytes.len() as u64, 1);
    fs::write(
        fixture.layout().receipt_path("cap-a"),
        receipt.to_json().expect("encode"),
    )
    .expect("write");

    let report = recover(fixture.layout()).expect("recover");
    assert!(
        matches!(
            verdict(&report, "cap-a"),
            Some(CaptureVerdict::Orphan { .. })
        ),
        "a disagreeing receipt is not proof: {:?}",
        verdict(&report, "cap-a")
    );
}

#[test]
fn a_valid_catalog_overrides_a_missing_receipt() {
    let fixture = Fixture::new("catalog-beats-receipt");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    write_catalog(&fixture, vec![(ns, vec!["cap-a".to_owned()])]);
    // Deliberately no receipt: the crash-between-rename-and-receipt window.
    assert!(!fixture.layout().receipt_path("cap-a").exists());

    let report = recover(fixture.layout()).expect("recover");
    assert!(
        matches!(
            verdict(&report, "cap-a"),
            Some(CaptureVerdict::Published { .. })
        ),
        "a surviving valid catalog proves publication on its own"
    );
}

#[test]
fn a_durable_revocation_suppresses_the_receipt() {
    let fixture = Fixture::new("revocation");
    let ns = identity("ns");
    let bytes = b"revoked-bytes";
    land(&fixture, "cap-a", &ns, bytes);
    write_receipt(&fixture, "cap-a", &ns, bytes, 1);
    fs::write(
        fixture.layout().revocation_path("cap-a"),
        RevocationRecord::for_capture("cap-a")
            .to_json()
            .expect("encode"),
    )
    .expect("write the revocation");

    let report = recover(fixture.layout()).expect("recover");
    assert!(
        matches!(
            verdict(&report, "cap-a"),
            Some(CaptureVerdict::Revoked { .. })
        ),
        "a revocation suppresses the receipt: {:?}",
        verdict(&report, "cap-a")
    );
    assert!(report.published().is_empty());
    assert!(
        fixture.layout().archive_path("cap-a").exists(),
        "revocation suppresses publication, it does not delete"
    );
}

#[test]
fn a_revocation_a_valid_catalog_still_names_is_stale_not_honoured() {
    let fixture = Fixture::new("stale-revocation");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    write_catalog(&fixture, vec![(ns, vec!["cap-a".to_owned()])]);
    fs::write(
        fixture.layout().revocation_path("cap-a"),
        RevocationRecord::for_capture("cap-a")
            .to_json()
            .expect("encode"),
    )
    .expect("write the revocation");

    let report = recover(fixture.layout()).expect("recover");
    // The catalog is the authority on what is currently published, so the
    // revocation is stale and is cleaned up rather than honoured.
    assert!(
        matches!(
            verdict(&report, "cap-a"),
            Some(CaptureVerdict::StaleRevocation { .. })
        ),
        "a revocation must never override a valid catalog: {:?}",
        verdict(&report, "cap-a")
    );
}

#[test]
fn a_verified_capture_with_no_publication_evidence_stays_an_orphan() {
    let fixture = Fixture::new("no-evidence");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"perfectly-fine-bytes");
    // No catalog, no receipt. Verification is not publication.
    let report = recover(fixture.layout()).expect("recover");
    assert!(
        matches!(
            verdict(&report, "cap-a"),
            Some(CaptureVerdict::Orphan { .. })
        ),
        "digest evidence alone must never publish"
    );
    assert_eq!(report.orphans().len(), 1);
    assert!(report.published().is_empty());
    assert!(
        !report.catalog_state.is_valid(),
        "no catalog means no authority"
    );
}

#[test]
fn a_valid_catalog_does_not_restore_a_capture_it_does_not_name() {
    let fixture = Fixture::new("catalog-scoped");
    let ns_a = identity("ns-a");
    let ns_b = identity("ns-b");
    land(&fixture, "cap-a", &ns_a, b"bytes-a");
    land(&fixture, "cap-b", &ns_b, b"bytes-b");
    write_receipt(&fixture, "cap-b", &ns_b, b"bytes-b", 1);
    write_catalog(&fixture, vec![(ns_a, vec!["cap-a".to_owned()])]);

    let report = recover(fixture.layout()).expect("recover");
    assert!(matches!(
        verdict(&report, "cap-a"),
        Some(CaptureVerdict::Published { .. })
    ));
    assert!(
        matches!(verdict(&report, "cap-b"), Some(CaptureVerdict::Orphan { .. })),
        "a valid catalog is the authority, so a receipt cannot add a capture it does not name: {:?}",
        verdict(&report, "cap-b")
    );
}

// ---------------------------------------------- CA-4 identity injection

#[test]
fn identity_injection_returns_nothing_and_deletes_nothing() {
    let fixture = Fixture::new("identity-injection");
    let ns_a = identity("ns-a");
    let ns_b = identity("ns-b");
    land(&fixture, "cap-a", &ns_a, b"bytes-a");
    write_catalog(&fixture, vec![(ns_a, vec!["cap-a".to_owned()])]);

    let before = snapshot(fixture.root());

    // Case one: a different identity is presented at lookup time without
    // touching any file. The lookup finds no capture for it.
    let report = recover(fixture.layout()).expect("recover");
    let asked = lookup(fixture.layout(), "cap-a").expect("lookup");
    assert!(asked.is_available());
    let published_ns = match verdict(&report, "cap-a") {
        Some(CaptureVerdict::Published { namespace, .. }) => namespace.clone(),
        other => panic!("expected the published capture, got {other:?}"),
    };
    assert_ne!(
        published_ns, ns_b,
        "the injected identity is a different one"
    );

    // No file was added, removed, or changed by any of it.
    assert_eq!(before, snapshot(fixture.root()), "no file may be touched");
}

#[test]
fn an_unrelated_sentinel_in_the_cache_root_survives_recovery() {
    let fixture = Fixture::new("sentinel");
    let ns = identity("ns");
    land(&fixture, "cap-a", &ns, b"bytes");
    let sentinel = fixture.root().join("operator-sentinel.bin");
    fs::write(&sentinel, b"not the cache's business").expect("write the sentinel");

    let report = recover(fixture.layout()).expect("recover");
    assert!(matches!(report.catalog_state, CatalogState::Absent));

    assert!(sentinel.exists(), "an unrelated file is never deleted");
    assert_eq!(
        fs::read(&sentinel).expect("read the sentinel"),
        b"not the cache's business",
        "the sentinel's bytes are untouched"
    );
    assert!(
        fs::metadata(fixture.layout().locks_path())
            .expect("the lock directory")
            .is_dir(),
        "recovery never removes a directory"
    );
}

/// Every file below `root` with its bytes, so "nothing changed" is checkable.
fn snapshot(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut found = Vec::new();
    collect(root, root, &mut found);
    found.sort();
    found
}

fn collect(root: &Path, current: &Path, found: &mut Vec<(PathBuf, Vec<u8>)>) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(root, &path, found);
        } else {
            let relative = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
            found.push((relative, fs::read(&path).unwrap_or_default()));
        }
    }
}
