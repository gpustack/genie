//! T7 behaviour: cache root resolution, the on-disk layout, reserved capture
//! identity, the catalog schema, and the managed-set measure.
//!
//! Every test here drives the real filesystem through a fixture root the test
//! creates itself. No test reads the operator's real cache, no test reads a
//! model, and no test touches a Metal device.
//!
//! Cache root resolution is exercised through an injected variable lookup
//! rather than through the process environment. `set_var` mutates process-wide
//! state, so a test that set a variable and another that ran in parallel would
//! see each other's values; the injected lookup keeps every case private to its
//! own test.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use metal::cache::measure::{measure, Ownership};
use metal::cache::schema::{
    Catalog, NamespaceEntry, NamespaceIdentity, OwnershipRecord, SchemaError,
    CATALOG_SCHEMA_VERSION, OWNERSHIP_SCHEMA_VERSION,
};
use metal::cache::{resolve_cache_root_with, temporary_file_name, CacheLayout, HomeCacheStyle};

// ---------------------------------------------------------------- fixtures

/// A throwaway cache root. Dropping it removes the tree.
struct Fixture {
    path: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        // The parent is a per-process directory, so two test binaries running at
        // once cannot pick the same fixture root.
        let unique = format!("genie-cache-schema-{}-{name}", std::process::id());
        let path = std::env::temp_dir().join(unique);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create fixture parent");
        Self { path }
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

/// Variables for a resolution case, as a plain map.
///
/// An empty value is deliberately distinct from an absent one: the resolver
/// must skip a variable that is present but empty rather than build a relative
/// path out of it.
fn vars(entries: &[(&str, &str)]) -> BTreeMap<String, String> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect()
}

fn resolve(map: &BTreeMap<String, String>, style: HomeCacheStyle) -> PathBuf {
    resolve_cache_root_with(|key| map.get(key).cloned(), style).expect("cache root resolves")
}

// ------------------------------------------------- cache root resolution

#[test]
fn genie_cache_dir_wins_over_every_other_source() {
    let home = "/Users/example";
    let map = vars(&[
        ("GENIE_CACHE_DIR", "/explicit/genie-root"),
        ("XDG_CACHE_HOME", "/xdg"),
        ("HOME", home),
    ]);
    assert_eq!(
        resolve(&map, HomeCacheStyle::MacOs),
        PathBuf::from("/explicit/genie-root")
    );
    assert_eq!(
        resolve(&map, HomeCacheStyle::Portable),
        PathBuf::from("/explicit/genie-root")
    );
}

#[test]
fn xdg_cache_home_wins_over_both_home_paths() {
    let map = vars(&[("XDG_CACHE_HOME", "/xdg"), ("HOME", "/Users/example")]);
    assert_eq!(
        resolve(&map, HomeCacheStyle::MacOs),
        PathBuf::from("/xdg/genie/pipelines")
    );
    assert_eq!(
        resolve(&map, HomeCacheStyle::Portable),
        PathBuf::from("/xdg/genie/pipelines")
    );
}

#[test]
fn home_supplies_the_root_when_no_explicit_cache_dir_is_set() {
    let map = vars(&[("HOME", "/Users/example")]);
    assert_eq!(
        resolve(&map, HomeCacheStyle::MacOs),
        PathBuf::from("/Users/example/Library/Caches/genie/pipelines")
    );
    assert_eq!(
        resolve(&map, HomeCacheStyle::Portable),
        PathBuf::from("/Users/example/.cache/genie/pipelines")
    );
}

#[test]
fn an_empty_variable_is_skipped_rather_than_built_into_a_relative_path() {
    // `GENIE_CACHE_DIR=""` is present but names nothing. Resolving it would
    // produce a path relative to the process working directory, which would
    // put the cache somewhere nobody chose.
    let map = vars(&[
        ("GENIE_CACHE_DIR", ""),
        ("XDG_CACHE_HOME", ""),
        ("HOME", "/Users/example"),
    ]);
    assert_eq!(
        resolve(&map, HomeCacheStyle::MacOs),
        PathBuf::from("/Users/example/Library/Caches/genie/pipelines")
    );
}

#[test]
fn the_three_low_priority_sources_are_tried_in_the_documented_order() {
    // Both home styles are exercised explicitly rather than through the host,
    // because the host is macOS and would otherwise only ever prove one of the
    // two home paths.
    let map = vars(&[("HOME", "/Users/example")]);
    let macos = resolve(&map, HomeCacheStyle::MacOs);
    let portable = resolve(&map, HomeCacheStyle::Portable);
    assert_ne!(macos, portable);
    assert!(macos.starts_with("/Users/example"));
    assert!(portable.starts_with("/Users/example"));
}

#[test]
fn no_home_and_no_cache_dir_is_an_error_rather_than_a_guess() {
    let map = vars(&[]);
    assert!(resolve_cache_root_with(|key| map.get(key).cloned(), HomeCacheStyle::MacOs).is_err());
}

// ------------------------------------------------------------ the layout

#[test]
fn creating_the_layout_produces_the_contract_tree_and_nothing_else() {
    let fixture = Fixture::new("layout");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // The two directories and the stable lock paths are created up front. A
    // lock path is never unlinked, so two holders of one name could otherwise
    // sit at two inodes and not exclude each other.
    for expected in [
        "captures",
        "locks",
        "locks/writes.lock",
        "locks/catalog.lock",
    ] {
        assert!(
            layout.root().join(expected).exists(),
            "the layout must contain {expected}"
        );
    }

    // The published view is not fabricated. `catalog.json` is the view the
    // cache actually published, and writing an empty one at creation time would
    // claim a view nothing ever published; it appears when a first publish
    // renames it into place.
    assert!(
        !layout.catalog_path().exists(),
        "create() must not fabricate a published view"
    );

    // The tree carries the contract's file kinds and exactly one added entry,
    // `locks/writes.lock`. Nothing else is created.
    let created = relative_regular_files(layout.root());
    assert_eq!(
        created,
        vec![
            "locks/catalog.lock".to_owned(),
            "locks/writes.lock".to_owned(),
        ],
        "the layout must be the contract tree plus locks/writes.lock"
    );
}

#[test]
fn the_layout_creates_no_capacity_reservation_file() {
    let fixture = Fixture::new("no-reservation");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    for name in relative_all_files(fixture.root()) {
        let lowered = name.to_ascii_lowercase();
        assert!(
            !lowered.contains("reserv") && !lowered.contains("quota"),
            "no capacity reservation file may exist, found {name}"
        );
    }
}

#[test]
fn a_temporary_name_matches_no_managed_capture_name() {
    let managed = [
        "c-1.archive",
        "c-1.meta.json",
        "c-1.published.json",
        "c-1.revoked.json",
    ];
    for name in managed {
        assert!(
            !name.starts_with("tmp-"),
            "{name} must not read as temporary"
        );
    }
    assert!(temporary_file_name("s7", 3).starts_with("tmp-"));
}

#[test]
fn the_layout_exposes_the_stable_paths_later_tasks_lock_and_measure() {
    let fixture = Fixture::new("paths");
    let layout = CacheLayout::new(fixture.root().join("root"));
    assert_eq!(
        layout.catalog_path(),
        fixture.root().join("root/catalog.json")
    );
    assert_eq!(layout.captures_path(), fixture.root().join("root/captures"));
    assert_eq!(layout.locks_path(), fixture.root().join("root/locks"));
    assert_eq!(
        layout.capture_lock_path("abc"),
        fixture.root().join("root/locks/capture-abc.lock")
    );
    assert_eq!(
        layout.archive_path("abc"),
        fixture.root().join("root/captures/abc.archive")
    );
    assert_eq!(
        layout.ownership_path("abc"),
        fixture.root().join("root/captures/abc.meta.json")
    );
}

// ------------------------------------------------- reserved capture id

#[test]
fn a_capture_id_is_reserved_before_any_archive_byte_is_written() {
    let fixture = Fixture::new("reserve-first");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let reservation = layout
        .reserve_capture_id("seed-for-the-only-capture")
        .expect("reserve a capture id");

    // The reservation is the lock file, and it exists on its own: no archive,
    // no metadata, nothing else.
    assert!(reservation.path().exists(), "the lock file must be created");
    assert!(!layout.archive_path(reservation.id()).exists());
    assert!(!layout.ownership_path(reservation.id()).exists());

    let captures: Vec<_> = read_dir_names(&layout.captures_path());
    assert!(
        captures.is_empty(),
        "reserving an id must not create a capture file, found {captures:?}"
    );
}

#[test]
fn a_name_already_in_use_yields_a_different_id_and_preserves_the_old_one() {
    let fixture = Fixture::new("id-conflict");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let first = layout
        .reserve_capture_id("the-same-seed-twice")
        .expect("reserve the first id");
    let first_bytes = fs::read(first.path()).expect("read the first lock file");

    // The same seed is derived again. The name is taken, so the reservation
    // must yield a different id rather than overwrite, quarantine, or delete.
    let second = layout
        .reserve_capture_id("the-same-seed-twice")
        .expect("reserve a second id");

    assert_ne!(
        first.id(),
        second.id(),
        "a taken name must produce a different id"
    );
    assert!(first.path().exists(), "the first lock file must survive");
    assert!(second.path().exists(), "the second lock file must exist");
    assert_eq!(
        fs::read(first.path()).expect("re-read the first lock file"),
        first_bytes,
        "the existing entry must be preserved byte for byte"
    );
    assert_ne!(
        fs::metadata(first.path()).expect("stat first").ino(),
        fs::metadata(second.path()).expect("stat second").ino(),
        "the two ids must be two files, not one reused inode"
    );
}

#[test]
fn a_reservation_names_a_capture_no_catalog_or_generation_depends_on_yet() {
    let fixture = Fixture::new("reservation-independent");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let reservation = layout.reserve_capture_id("independent").expect("reserve");
    let id = reservation.id().to_owned();

    // The published view does not exist and no generation has been fixed, yet
    // the id is already reserved: the id cannot depend on a generation that is
    // only decided later, inside the catalog lock.
    assert!(!layout.catalog_path().exists());
    drop(reservation);
    assert!(layout.capture_lock_path(&id).exists());
}

#[test]
fn reserving_the_same_seed_many_times_yields_that_many_distinct_live_ids() {
    let fixture = Fixture::new("many-ids");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let mut ids = Vec::new();
    for _ in 0..8 {
        let reservation = layout.reserve_capture_id("crowded").expect("reserve");
        ids.push(reservation.id().to_owned());
        // Each reservation is held for its episode, exactly as a writer holds
        // its own capture lock.
        assert!(reservation.path().exists());
    }
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 8, "every reservation must be a distinct id");
}

// ------------------------------------------------------------- the schema

#[test]
fn a_catalog_round_trips_with_its_schema_version_generation_and_namespace_fields() {
    let identity = sample_identity("ns-alpha");
    let catalog = Catalog::new(vec![NamespaceEntry::new(
        identity.clone(),
        true,
        42,
        vec!["capture-1".to_owned(), "capture-2".to_owned()],
    )]);

    assert_eq!(catalog.schema_version, CATALOG_SCHEMA_VERSION);
    assert_eq!(catalog.generation, 0);
    assert_eq!(catalog.namespaces.len(), 1);
    assert!(catalog.namespaces[0].pinned);
    assert_eq!(catalog.namespaces[0].last_used_sequence, 42);
    assert_eq!(catalog.namespaces[0].captures.len(), 2);

    let encoded = catalog.to_json().expect("encode the catalog");
    let decoded = Catalog::from_json(&encoded).expect("decode the catalog");
    assert_eq!(decoded.schema_version, catalog.schema_version);
    assert_eq!(decoded.generation, catalog.generation);
    assert_eq!(decoded.namespaces[0].identity, identity);
    assert_eq!(
        decoded.namespaces[0].captures,
        catalog.namespaces[0].captures
    );
}

#[test]
fn the_generation_is_monotonic() {
    let mut catalog = Catalog::new(Vec::new());
    let first = catalog.generation;
    catalog.generation = catalog.next_generation();
    assert!(catalog.generation > first);
    let second = catalog.generation;
    catalog.generation = catalog.next_generation();
    assert!(catalog.generation > second);
}

#[test]
fn a_catalog_of_an_unknown_schema_version_is_rejected() {
    let fixture = Fixture::new("bad-catalog-version");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let value = serde_json_lite_catalog(9999);
    assert!(value.contains("\"schema_version\":9999"));
    fs::write(layout.catalog_path(), &value).expect("write the catalog");

    let decoded = Catalog::read(&layout.catalog_path());
    assert!(
        matches!(decoded, Err(SchemaError::UnknownSchemaVersion { .. })),
        "an unknown schema version must be refused, got {decoded:?}"
    );
    assert!(matches!(
        Catalog::from_json(&value),
        Err(SchemaError::UnknownSchemaVersion { .. })
    ));
}

#[test]
fn an_ownership_record_carries_its_capture_id_namespace_digest_size_and_both_paths() {
    let layout = CacheLayout::new(PathBuf::from("/cache"));
    let record = OwnershipRecord::for_capture(
        "cap-7",
        sample_identity("ns-beta"),
        &layout.archive_path("cap-7"),
        Path::new("/cache/captures/tmp-s1-0.tmp"),
        "a".repeat(64),
        4096,
    );

    assert_eq!(record.schema_version, OWNERSHIP_SCHEMA_VERSION);
    assert_eq!(record.capture_id, "cap-7");
    assert_eq!(record.namespace, sample_identity("ns-beta"));
    assert_eq!(record.digest, "a".repeat(64));
    assert_eq!(record.byte_size, 4096);

    // Both legal archive paths are part of the record. Ownership is the
    // combination, not the digest alone.
    assert_eq!(record.managed_archive_path, "captures/cap-7.archive");
    assert_eq!(record.temporary_archive_path, "captures/tmp-s1-0.tmp");
    assert!(record.names_path(Path::new("captures/cap-7.archive")));
    assert!(record.names_path(Path::new("captures/tmp-s1-0.tmp")));
    assert!(!record.names_path(Path::new("captures/cap-8.archive")));

    let encoded = record.to_json().expect("encode the record");
    let decoded = OwnershipRecord::from_json(&encoded).expect("decode the record");
    assert_eq!(decoded, record);
}

// ------------------------------------------------------------- the measure

#[test]
fn measurement_counts_every_managed_file_kind_and_excludes_only_the_catalog_and_locks() {
    let fixture = Fixture::new("measure-kinds");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // Four managed kinds, of which two are bound by a real ownership record.
    land_capture(
        &layout,
        "cap-a",
        sample_identity("ns-one"),
        b"archive-bytes-a",
    );
    land_capture(
        &layout,
        "cap-b",
        sample_identity("ns-two"),
        b"archive-bytes-b",
    );
    // A live writer's temporary file and a quarantined receipt, neither bound.
    fs::write(layout.root().join("captures/tmp-s9-0.tmp"), b"tmp-bytes").expect("write tmp");
    fs::write(
        layout.root().join("captures/quarantine-thing.bin"),
        b"unknown-residue",
    )
    .expect("write residue");
    fs::write(layout.catalog_path(), b"{\"schema_version\":1}").expect("write catalog");
    fs::write(layout.locks_path().join("writes.lock"), b"x").expect("write lock bytes");

    let measured = measure(layout.root()).expect("measure the managed set");

    let archive_a = b"archive-bytes-a".len() as u64;
    let archive_b = b"archive-bytes-b".len() as u64;
    let meta_a = fs::metadata(layout.ownership_path("cap-a"))
        .expect("stat")
        .len();
    let meta_b = fs::metadata(layout.ownership_path("cap-b"))
        .expect("stat")
        .len();
    let temporary = b"tmp-bytes".len() as u64;
    let residue = b"unknown-residue".len() as u64;
    let expected_bytes = archive_a + archive_b + meta_a + meta_b + temporary + residue;

    assert_eq!(
        measured.total_bytes, expected_bytes,
        "the catalog and locks/ are excluded; everything else is counted"
    );
    assert!(!measured
        .files
        .iter()
        .any(|file| file.relative_path == Path::new("catalog.json")));
    assert!(!measured
        .files
        .iter()
        .any(|file| file.relative_path.starts_with("locks")));
    assert_eq!(
        measured.files.len(),
        6,
        "two captures of two files each, one temporary file, one residue"
    );
}

#[test]
fn a_temporary_file_is_metered_from_the_moment_it_is_written() {
    let fixture = Fixture::new("measure-tmp");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let before = measure(layout.root()).expect("measure empty");
    assert_eq!(before.total_bytes, 0);

    fs::write(layout.root().join("captures/tmp-s3-0.tmp"), b"12345").expect("write");
    let during = measure(layout.root()).expect("measure with a temporary file");
    assert_eq!(
        during.total_bytes, 5,
        "a temporary file's bytes are metered while it is still temporary"
    );
    assert!(matches!(
        during
            .files
            .iter()
            .find(|file| file.relative_path.ends_with("tmp-s3-0.tmp"))
            .map(|file| &file.status),
        Some(Ownership::Unverified)
    ));
}

#[test]
fn renaming_a_temporary_file_into_a_managed_name_keeps_the_same_byte_total() {
    let fixture = Fixture::new("measure-rename");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let temporary = layout.root().join("captures/tmp-s5-0.tmp");
    fs::write(&temporary, b"twelve-bytes").expect("write the temporary archive");
    let before = measure(layout.root()).expect("measure before the rename");
    assert_eq!(before.total_bytes, 12);

    fs::rename(&temporary, layout.archive_path("cap-r")).expect("rename into the managed name");
    let after = measure(layout.root()).expect("measure after the rename");
    assert_eq!(
        after.total_bytes, before.total_bytes,
        "a rename moves a path, not bytes"
    );
}

#[test]
fn a_quarantined_receipt_and_unknown_residue_are_still_metered() {
    let fixture = Fixture::new("measure-residue");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    fs::write(
        layout.root().join("captures/cap-x.revoked.json"),
        b"revoked-record",
    )
    .expect("write a revocation record");
    fs::write(layout.root().join("stray-sentinel.bin"), b"sentinel").expect("write a sentinel");

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.total_bytes,
        14 + 8,
        "a receipt and unknown residue are kept on disk, so they are metered"
    );
    assert_eq!(measured.files.len(), 2);
}

// ---------------------------------------------- namespace unit accounting

#[test]
fn two_captures_of_one_namespace_count_as_a_single_identity() {
    let fixture = Fixture::new("ns-shared");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // Same namespace, two different captures, different bytes.
    let identity = sample_identity("ns-shared");
    land_capture(&layout, "cap-1", identity.clone(), b"first-archive");
    land_capture(&layout, "cap-2", identity.clone(), b"second-archive");

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.files.len(),
        4,
        "the positive case exists: four real files are on disk"
    );
    assert_eq!(
        measured.namespace_units, 1,
        "two verified captures of one namespace are one identity"
    );
}

#[test]
fn one_capture_contributes_exactly_one_identity_however_its_files_are_named() {
    let fixture = Fixture::new("ns-one-per-capture");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let identity = sample_identity("ns-one");
    land_capture(&layout, "cap-only", identity.clone(), b"archive");
    // A receipt and a revocation for the same capture are extra files on disk
    // that are not archives; they must not turn one capture into three units.
    fs::write(
        layout.root().join("captures/cap-only.published.json"),
        b"{}",
    )
    .expect("write receipt");
    fs::write(layout.root().join("captures/cap-only.revoked.json"), b"{}")
        .expect("write revocation");

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(measured.files.len(), 4);

    // The capture's own two files deduplicate to its one verified identity.
    let archive = measured
        .files
        .iter()
        .find(|file| file.relative_path == Path::new("captures/cap-only.archive"))
        .expect("the archive is metered");
    let record = measured
        .files
        .iter()
        .find(|file| file.relative_path == Path::new("captures/cap-only.meta.json"))
        .expect("the record is metered");
    assert_eq!(archive.status, Ownership::Verified(identity.clone()));
    assert_eq!(record.status, Ownership::Verified(identity));

    // The receipt and the revocation are separate managed files that T7 cannot
    // bind: their evidence is the publication receipt, which is T10's work.
    // Each therefore counts as one conservative unit of its own, which is the
    // deliberately expensive direction.
    assert_eq!(
        measured.namespace_units, 3,
        "one verified identity plus one conservative unit per unbound receipt file"
    );
}

#[test]
fn an_absent_ownership_record_counts_as_one_conservative_unit_of_its_own() {
    let fixture = Fixture::new("ns-no-record");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // P0: an archive temporary file with no metadata record anywhere for it.
    fs::write(layout.root().join("captures/tmp-s1-0.tmp"), b"orphan").expect("write");
    fs::write(layout.root().join("captures/other.tmp"), b"orphan2").expect("write");

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.namespace_units, 2,
        "each unbound file is its own unit"
    );
    assert_eq!(
        measured.total_bytes,
        (b"orphan".len() + b"orphan2".len()) as u64,
        "unknown files are still metered"
    );
}

/// Build a real, complete ownership record for `id`, then rewrite **only** its
/// schema version.
///
/// The record is built through the real constructor with a real
/// [`NamespaceIdentity`], so its namespace, paths, digest and byte size are
/// exactly the ones a writer would have produced. Changing nothing but the
/// version is what makes the pair a genuine unknown-schema case: every other
/// binding predicate still holds, so a record that binds after this rewrite is
/// binding on the schema version alone.
fn record_with_schema_version(
    layout: &CacheLayout,
    id: &str,
    identity: &NamespaceIdentity,
    bytes: &[u8],
    version: u32,
) -> String {
    let record = OwnershipRecord::for_capture(
        id,
        identity.clone(),
        &layout.archive_path(id),
        &layout.root().join(format!("captures/tmp-{id}-0.tmp")),
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    record.to_json().expect("encode").replace(
        &format!("\"schema_version\":{OWNERSHIP_SCHEMA_VERSION}"),
        &format!("\"schema_version\":{version}"),
    )
}

#[test]
fn ownership_metadata_of_an_unknown_schema_version_counts_conservatively() {
    let fixture = Fixture::new("ns-unknown-version");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // The positive control runs first and has to hold, or the negative below
    // would pass for the wrong reason. The record is complete and real, and
    // only its schema version is moved.
    let identity = sample_identity("ns-unknown-version");
    let bytes = b"abc";
    let known = record_with_schema_version(
        &layout,
        "cap-future",
        &identity,
        bytes,
        OWNERSHIP_SCHEMA_VERSION,
    );
    fs::write(layout.ownership_path("cap-future"), &known).expect("write the record");
    fs::write(layout.archive_path("cap-future"), bytes).expect("write the archive");
    assert_eq!(
        measure(layout.root())
            .expect("measure known")
            .namespace_units,
        1,
        "the same record at the supported version binds, so the case below is \
         about the version and nothing else"
    );

    // Exactly one field differs from the record that just bound: the schema
    // version. Every other predicate still holds.
    let future = record_with_schema_version(&layout, "cap-future", &identity, bytes, 4242);
    fs::write(layout.ownership_path("cap-future"), &future).expect("rewrite the record");

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.total_bytes,
        bytes.len() as u64
            + fs::metadata(layout.ownership_path("cap-future"))
                .unwrap()
                .len(),
        "unknown files are kept and metered"
    );
    assert_eq!(
        measured.namespace_units, 2,
        "a schema version this crate does not know binds nothing, so neither \
         the record nor the archive is verifiable and each is its own unit"
    );
    assert!(
        measured
            .files
            .iter()
            .all(|file| matches!(file.status, Ownership::Unverified)),
        "the archive's bytes still match: only the schema version refuses it"
    );
}

#[test]
fn a_temporary_record_of_an_unknown_schema_version_binds_nothing() {
    let fixture = Fixture::new("ns-unknown-version-tmp");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // The same case on the X1 shape, where the record is still temporary. A
    // record discovered by content rather than by name is exactly the case
    // where a missing schema-version gate would silently bind: the archive sits
    // at its managed name with matching bytes, and the only thing that should
    // stop the pair binding is that the record speaks a version this crate does
    // not know.
    let identity = sample_identity("ns-unknown-version-tmp");
    let bytes = b"x1-bytes";
    let archive = layout.archive_path("cap-x1v");
    let temporary = layout.root().join("captures/tmp-s4-7.tmp");

    fs::write(&archive, bytes).expect("write the archive");
    fs::write(
        &temporary,
        record_with_schema_version(
            &layout,
            "cap-x1v",
            &identity,
            bytes,
            OWNERSHIP_SCHEMA_VERSION,
        ),
    )
    .expect("write the record");
    assert_eq!(
        measure(layout.root())
            .expect("measure known")
            .namespace_units,
        1,
        "at the supported version the temporary record binds its landed archive"
    );

    fs::write(
        &temporary,
        record_with_schema_version(&layout, "cap-x1v", &identity, bytes, 4242),
    )
    .expect("rewrite the record");

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.namespace_units, 2,
        "an unknown schema version binds nothing even on the temporary path"
    );
    assert!(
        measured
            .files
            .iter()
            .all(|file| matches!(file.status, Ownership::Unverified)),
        "neither the temporary record nor the landed archive is verifiable"
    );
}

#[test]
fn a_digest_match_alone_never_binds_a_file_to_a_capture() {
    let fixture = Fixture::new("ns-content-identity");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // A legitimate capture lands, so a record exists with a real digest.
    let identity = sample_identity("ns-content");
    let bytes = b"identical-bytes";
    land_capture(&layout, "cap-real", identity, bytes);

    // An unrelated file whose bytes happen to equal that archive. Content
    // identity is not ownership: it sits at a path the record never claimed.
    let impostor = layout.root().join("captures/unrelated.bin");
    fs::write(&impostor, bytes).expect("write the impostor");

    let measured = measure(layout.root()).expect("measure");
    let status = measured
        .files
        .iter()
        .find(|file| file.relative_path == Path::new("captures/unrelated.bin"))
        .map(|file| &file.status)
        .expect("the impostor is a managed file");
    assert!(
        matches!(status, Ownership::Unverified),
        "equal bytes at an unclaimed path bind nothing"
    );
    assert_eq!(
        measured.namespace_units, 2,
        "the verified capture is one unit and the unbound impostor is its own"
    );
}

#[test]
fn an_archive_at_a_legal_path_whose_bytes_were_tampered_with_binds_nothing() {
    let fixture = Fixture::new("ns-tampered");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    let identity = sample_identity("ns-tampered");
    land_capture(&layout, "cap-t", identity, b"original-bytes");
    assert_eq!(
        measure(layout.root())
            .expect("measure clean")
            .namespace_units,
        1,
        "the positive case exists before tampering"
    );

    // One byte changes. The path is still legal; the bytes no longer match.
    fs::write(layout.archive_path("cap-t"), b"0riginal-bytes").expect("tamper");

    let measured = measure(layout.root()).expect("measure tampered");
    assert!(
        measured
            .files
            .iter()
            .filter(|file| file.relative_path == Path::new("captures/cap-t.archive"))
            .all(|file| matches!(file.status, Ownership::Unverified)),
        "a legal path is a claim about identity, not proof of it"
    );
    assert!(
        measured.total_bytes > 0,
        "a tampered file is kept on disk, so it is still metered"
    );
}

#[test]
fn a_tampered_managed_path_is_not_bound_by_a_record_naming_only_the_temporary_path() {
    let fixture = Fixture::new("ns-x2");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // X2: the metadata landed, the archive is still temporary. The record names
    // the temporary path, so that path is the one the bytes may be claimed at.
    let identity = sample_identity("ns-x2");
    let bytes = b"x2-archive-bytes";
    let temporary_rel = "captures/tmp-s5-1.tmp";
    let digest = metal::identity::sha256_hex(bytes);
    fs::write(layout.root().join(temporary_rel), bytes).expect("write the archive");
    let record = OwnershipRecord::for_capture(
        "cap-x2",
        identity,
        &layout.archive_path("cap-x2"),
        &layout.root().join(temporary_rel),
        digest,
        bytes.len() as u64,
    );
    fs::write(
        layout.ownership_path("cap-x2"),
        record.to_json().expect("encode"),
    )
    .expect("write");

    let measured = measure(layout.root()).expect("measure X2");
    assert_eq!(measured.files.len(), 2);
    assert_eq!(
        measured.namespace_units, 1,
        "the record names the temporary path, so the pair binds as one identity"
    );
    assert!(measured
        .files
        .iter()
        .all(|file| matches!(file.status, Ownership::Verified(_))));
}

// ------------------------------------- the two mixed states, X1 and X2

/// Write the split half of a pair S5 left behind.
///
/// The record is written wherever the caller asks, so the same helper lays out
/// X1 (the archive has landed, the record is still temporary) and X2 (the
/// record has landed, the archive is still temporary).
fn write_record_at(path: &Path, record: &OwnershipRecord) {
    fs::write(path, record.to_json().expect("encode the record")).expect("write the record");
}

#[test]
fn x1_a_temporary_record_binds_its_landed_archive_as_one_namespace() {
    let fixture = Fixture::new("x1-bound");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // X1: the archive rename finished and the metadata rename did not. The
    // archive sits at its managed name; the record still exists as a temporary
    // file, and it names that managed path together with the digest and size
    // the landed bytes have. The lookup the spec describes finds it there, so
    // the pair is P1 and both files deduplicate to the one verified identity.
    let identity = sample_identity("ns-x1");
    let bytes = b"x1-archive-bytes";
    let archive = layout.archive_path("cap-x1");
    fs::write(&archive, bytes).expect("write the landed archive");
    let record = OwnershipRecord::for_capture(
        "cap-x1",
        identity.clone(),
        &archive,
        // The temporary path the writer serialized the archive to before the
        // rename. Nothing sits there any more; the record carries the path
        // relationship, not a live file.
        &layout.root().join("captures/tmp-cap-x1-0.tmp"),
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    let temporary_record = layout.root().join("captures/tmp-s4-1.tmp");
    write_record_at(&temporary_record, &record);

    let measured = measure(layout.root()).expect("measure X1");
    assert_eq!(
        measured.files.len(),
        2,
        "the archive and the temporary record"
    );

    let archive_status = measured
        .files
        .iter()
        .find(|file| file.relative_path == Path::new("captures/cap-x1.archive"))
        .map(|file| file.status.clone())
        .expect("the landed archive is metered");
    let record_status = measured
        .files
        .iter()
        .find(|file| file.relative_path == Path::new("captures/tmp-s4-1.tmp"))
        .map(|file| file.status.clone())
        .expect("the temporary record is metered");

    assert_eq!(
        archive_status,
        Ownership::Verified(identity.clone()),
        "the landed archive binds through the temporary record that names its path"
    );
    assert_eq!(
        record_status,
        Ownership::Verified(identity.clone()),
        "the record is attributed to the identity its own binding proves, \
         wherever the record itself currently sits"
    );
    assert_eq!(
        measured.namespace_units, 1,
        "after the complete binding holds the pair is one verified namespace, \
         not one identity plus a second conservative unit"
    );

    // Every byte stays on disk through the mixed state: a count taken before the
    // pair is unlinked is a count of files that are really there.
    assert!(archive.exists(), "the landed archive is kept");
    assert!(temporary_record.exists(), "the temporary record is kept");
    assert_eq!(
        measured.total_bytes,
        bytes.len() as u64 + fs::metadata(&temporary_record).unwrap().len(),
        "both files stay metered until they are actually unlinked"
    );
}

#[test]
fn x1_counts_two_conservative_units_while_the_binding_is_incomplete() {
    let fixture = Fixture::new("x1-incomplete");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // The same X1 shape, but the temporary record describes bytes that are not
    // the bytes sitting at the archive's path. A legal path is a claim about
    // identity rather than proof of it, so the pair stays unbound.
    let bytes = b"x1-archive-bytes";
    let archive = layout.archive_path("cap-x1b");
    fs::write(&archive, bytes).expect("write the landed archive");
    let record = OwnershipRecord::for_capture(
        "cap-x1b",
        sample_identity("ns-x1b"),
        &archive,
        &layout.root().join("captures/tmp-cap-x1b-0.tmp"),
        metal::identity::sha256_hex(b"some-other-bytes"),
        bytes.len() as u64,
    );
    write_record_at(&layout.root().join("captures/tmp-s4-2.tmp"), &record);

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.namespace_units, 2,
        "until the binding is verified the pair is two conservative units"
    );
    assert!(
        measured
            .files
            .iter()
            .all(|file| matches!(file.status, Ownership::Unverified)),
        "neither the archive nor the record binds on a digest that does not match"
    );
    assert_eq!(
        measured.total_bytes,
        bytes.len() as u64
            + fs::metadata(layout.root().join("captures/tmp-s4-2.tmp"))
                .unwrap()
                .len(),
        "an unbound pair is still kept and still metered"
    );
}

#[test]
fn x2_counts_two_conservative_units_when_the_temporary_archive_does_not_match() {
    let fixture = Fixture::new("x2-incomplete");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // X2, the reverse direction: the record has landed and names the temporary
    // archive path, but the bytes at that path are not the recorded ones, so
    // the complete binding does not hold in this direction either.
    let archive = layout.root().join("captures/tmp-s5-1.tmp");
    fs::write(&archive, b"x2-archive-bytes").expect("write the archive");
    let record = OwnershipRecord::for_capture(
        "cap-x2b",
        sample_identity("ns-x2b"),
        &layout.archive_path("cap-x2b"),
        &archive,
        metal::identity::sha256_hex(b"not-these-bytes"),
        b"x2-archive-bytes".len() as u64,
    );
    write_record_at(&layout.ownership_path("cap-x2b"), &record);

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.namespace_units, 2,
        "an incomplete split pair binds nothing in the X2 direction either, \
         so the pair is still two units"
    );
    assert!(
        measured
            .files
            .iter()
            .find(|file| file.relative_path == Path::new("captures/tmp-s5-1.tmp"))
            .is_some_and(|file| matches!(file.status, Ownership::Unverified)),
        "the archive whose bytes do not match the record binds no identity"
    );
}

#[test]
fn a_record_naming_an_archives_path_under_a_different_capture_id_binds_nothing() {
    let fixture = Fixture::new("wrong-capture-id");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // The record sits at capture A's managed metadata name and names capture
    // A's archive path, and its digest and size are exactly right for the bytes
    // at that path. What it does not do is record capture A's id: it carries
    // capture B's. The complete binding requires a record *for that capture*
    // that records *that capture id*, so none of the remaining checks may carry
    // it. A name is not an identity.
    let bytes = b"right-digest-wrong-id";
    fs::write(layout.archive_path("cap-a"), bytes).expect("write the archive");
    let record = OwnershipRecord::for_capture(
        "cap-b",
        sample_identity("ns-wrong-id"),
        &layout.archive_path("cap-a"),
        &layout.root().join("captures/tmp-cap-b-0.tmp"),
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    write_record_at(&layout.ownership_path("cap-a"), &record);

    let measured = measure(layout.root()).expect("measure");
    assert!(
        measured
            .files
            .iter()
            .find(|file| file.relative_path == Path::new("captures/cap-a.archive"))
            .is_some_and(|file| matches!(file.status, Ownership::Unverified)),
        "a record that never records this capture's id does not own these bytes"
    );
    assert!(
        measured
            .files
            .iter()
            .find(|file| file.relative_path == Path::new("captures/cap-a.meta.json"))
            .is_some_and(|file| matches!(file.status, Ownership::Unverified)),
        "and it does not own its own managed name either"
    );
    assert_eq!(
        measured.namespace_units, 2,
        "two conservative units, one per file, because nothing binds the pair"
    );
}

#[test]
fn binding_a_split_pair_never_pulls_in_equal_bytes_at_an_unclaimed_path() {
    let fixture = Fixture::new("x1-impostor");
    let layout = CacheLayout::new(fixture.root().join("root"));
    layout.create().expect("create the cache tree");

    // The X1 pair binds as one identity. A third file holding byte-identical
    // content sits at a path no record named, and it must stay outside the
    // binding: content identity is not ownership, and an over-broad fix would
    // silently absorb unrelated residue into a verified namespace.
    let identity = sample_identity("ns-x1-impostor");
    let bytes = b"shared-bytes";
    let archive = layout.archive_path("cap-x1c");
    fs::write(&archive, bytes).expect("write the landed archive");
    let record = OwnershipRecord::for_capture(
        "cap-x1c",
        identity.clone(),
        &archive,
        &layout.root().join("captures/tmp-cap-x1c-0.tmp"),
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    write_record_at(&layout.root().join("captures/tmp-s4-3.tmp"), &record);
    fs::write(layout.root().join("captures/unrelated.bin"), bytes).expect("write impostor");

    let measured = measure(layout.root()).expect("measure");
    assert_eq!(
        measured.namespace_units, 2,
        "the bound pair is one identity and the impostor is its own conservative unit"
    );
    assert!(
        measured
            .files
            .iter()
            .find(|file| file.relative_path == Path::new("captures/unrelated.bin"))
            .is_some_and(|file| matches!(file.status, Ownership::Unverified)),
        "equal bytes at an unclaimed path bind nothing"
    );
}

// -------------------------------------------------------------- helpers

fn sample_identity(tag: &str) -> NamespaceIdentity {
    NamespaceIdentity::new(
        metal::identity::digest_hex(&[tag.len() as u8; 32]),
        "25A123",
        "Apple M4",
        0x1234,
        "apple9",
    )
}

/// Land a complete, verifiable capture: archive bytes plus its ownership
/// record naming the managed path and the temporary path it came from.
fn land_capture(layout: &CacheLayout, id: &str, identity: NamespaceIdentity, bytes: &[u8]) {
    fs::write(layout.archive_path(id), bytes).expect("write the archive");
    let temporary = layout.root().join(format!("captures/tmp-{id}-0.tmp"));
    let record = OwnershipRecord::for_capture(
        id,
        identity,
        &layout.archive_path(id),
        &temporary,
        metal::identity::sha256_hex(bytes),
        bytes.len() as u64,
    );
    fs::write(
        layout.ownership_path(id),
        record.to_json().expect("encode the record"),
    )
    .expect("write the record");
}

fn read_dir_names(path: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(path)
        .expect("read directory")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

fn relative_regular_files(root: &Path) -> Vec<String> {
    relative_all_files(root)
        .into_iter()
        .filter(|relative| {
            !relative.ends_with('/')
                && fs::metadata(root.join(relative))
                    .map(|meta| meta.is_file())
                    .unwrap_or(false)
        })
        .collect()
}

/// Every entry below `root`, as root-relative paths, with a trailing slash on
/// directories so a directory and a same-named file cannot collide.
fn relative_all_files(root: &Path) -> Vec<String> {
    let mut found = Vec::new();
    walk(root, root, &mut found);
    found.sort();
    found
}

fn walk(root: &Path, current: &Path, found: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let relative = path
            .strip_prefix(root)
            .expect("below the root")
            .to_string_lossy()
            .into_owned();
        if path.is_dir() {
            found.push(format!("{relative}/"));
            walk(root, &path, found);
        } else {
            found.push(relative);
        }
    }
}

/// A minimal catalog JSON carrying the given schema version.
fn serde_json_lite_catalog(version: u32) -> String {
    format!(r#"{{"schema_version":{version},"generation":0,"namespaces":[]}}"#)
}
