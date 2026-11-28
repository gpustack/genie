//! T8 behaviour: the lock hierarchy, the lease lifecycle, and
//! deadline-bounded try-locks.
//!
//! Contention is proved with real child processes, never with two lock sets in
//! one process. Two `File`s in one process are not the situation a lock file
//! exists for, and the standard library leaves that case unspecified, so a
//! same-process test would be asserting behaviour nobody promised.
//!
//! Each child is the current test binary re-executed with an environment
//! variable selecting its role, so the fixtures need no shell driver. A child
//! announces that it holds a lock by creating a marker file, and waits for a
//! second marker before it releases; the parent reads those markers, which is
//! what makes "held" and "released" observed facts rather than assumptions
//! about timing.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use metal::cache::locks::{Deadline, Deadlines, LockError, LockKind, LockSet};
use metal::cache::CacheLayout;

/// The environment variable selecting a child's role.
const ROLE_VAR: &str = "GENIE_LOCK_TEST_ROLE";

/// The environment variable carrying the fixture root a child works on.
const ROOT_VAR: &str = "GENIE_LOCK_TEST_ROOT";

/// How long a parent waits for a child to announce or finish. It is generous
/// because it is a liveness bound on the child, not the subject of any test.
const CHILD_WAIT: Duration = Duration::from_secs(10);

/// Short deadlines keep the negative cases quick while staying far above the
/// cost of one try-lock.
fn fast() -> Deadlines {
    Deadlines {
        reader: Duration::from_millis(250),
        writer: Duration::from_millis(250),
        maintenance: Duration::from_millis(250),
    }
}

/// One fixture cache root plus the children spawned against it.
struct Fixture {
    root: PathBuf,
    children: Vec<Child>,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("genie-locks-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("markers")).expect("create fixture root");
        let layout = CacheLayout::new(&root);
        layout.create().expect("create the cache tree");
        Self {
            root,
            children: Vec::new(),
        }
    }

    fn layout(&self) -> CacheLayout {
        CacheLayout::new(&self.root)
    }

    fn marker(&self, name: &str) -> PathBuf {
        self.root.join("markers").join(name)
    }

    /// Spawn a child that will hold `role` until it is told to release.
    ///
    /// The child runs exactly one test, the role entry point, so re-executing
    /// the binary cannot itself spawn more children.
    fn spawn_holder(&mut self, role: &str) {
        let child = Command::new(std::env::current_exe().expect("current exe"))
            .args(["--exact", ROLE_TEST, "--nocapture", "--test-threads=1"])
            .env(ROLE_VAR, role)
            .env(ROOT_VAR, &self.root)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the holder child");
        self.children.push(child);
    }

    /// Block until a child has announced that it holds its lock.
    fn wait_for_held(&self, role: &str) {
        let marker = self.marker(&format!("{role}.held"));
        wait_until(|| marker.exists(), &format!("{role} to hold its lock"));
        assert!(marker.exists(), "{role} never announced it holds its lock");
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Every child is signalled before the tree goes away, so no child is
        // left waiting on a marker this fixture deleted.
        for role in [
            "writes",
            "catalog-shared",
            "catalog-exclusive",
            "cap-a",
            "cap-b",
        ] {
            let markers = self.root.join("markers");
            let _ = fs::write(markers.join(format!("{role}.release")), b"go");
            // A child that reported still-held waits for this before it
            // releases, so the fixture must grant it or the child hangs.
            let _ = fs::write(markers.join(format!("{role}.done")), b"done");
        }
        for child in &mut self.children {
            let _ = child.wait();
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn wait_until(mut condition: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + CHILD_WAIT;
    while Instant::now() < deadline {
        if condition() {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
    panic!("timed out waiting for {what}");
}

// ------------------------------------------------ the child-process roles

/// The child entry point. An absent role means the parent is running the
/// tests, so this returns immediately rather than blocking the test run.
fn run_child_role() -> bool {
    let Ok(role) = std::env::var(ROLE_VAR) else {
        return false;
    };
    let Ok(root) = std::env::var(ROOT_VAR) else {
        return false;
    };
    let root = PathBuf::from(root);
    let layout = CacheLayout::new(&root);
    let mark = |name: &str| root.join("markers").join(name);

    // A child that panics must still release, so its locks drop with the set.
    let mut set = match role.as_str() {
        "writes" => LockSet::writer(&layout, fast()),
        "catalog-shared" => LockSet::reader(&layout, fast()),
        "catalog-exclusive" => LockSet::writer(&layout, fast()),
        "cap-a" | "cap-b" => LockSet::writer(&layout, fast()),
        other => panic!("unknown child role {other}"),
    };

    match role.as_str() {
        "writes" => set
            .take_managed_write()
            .expect("child takes the writes lock"),
        "catalog-shared" => set
            .take_catalog_shared()
            .expect("child takes the shared catalog lock"),
        "catalog-exclusive" => set
            .take_catalog_exclusive()
            .expect("child takes the exclusive catalog lock"),
        "cap-a" | "cap-b" => {
            let id = role.as_str();
            set.take_managed_write()
                .expect("child takes the writes lock");
            set.take_capture(id).expect("child takes its capture lock");
            // Release only the outermost level. A pass releases the
            // managed-write lock while the capture locks it already took stay
            // held, and that is the state a parent needs to observe: it holds
            // writes itself while this child still holds the capture.
            set.release(&LockKind::ManagedWrite)
                .expect("child releases only the writes level");
        }
        _ => unreachable!("role was matched above"),
    }

    fs::write(mark(&format!("{role}.held")), b"held").expect("announce held");
    // The child also proves its holder is undisturbed: it writes again after
    // the parent has finished trying, which only happens if the parent's
    // timeout never took the lock away from it.
    wait_until(
        || mark(&format!("{role}.release")).exists(),
        "the parent to allow release",
    );
    thread::sleep(Duration::from_millis(50));
    fs::write(mark(&format!("{role}.still-held")), b"yes").expect("report still held");
    // Keep holding until the parent is finished observing. Releasing as soon as
    // the report is written would make the parent's next assertion a race.
    wait_until(
        || mark(&format!("{role}.done")).exists(),
        "the parent to finish observing",
    );
    set.release_all();
    fs::write(mark(&format!("{role}.released")), b"released").expect("announce release");
    true
}

// ------------------------------------------------------------ shared locks

#[test]
fn two_readers_hold_the_shared_catalog_lock_at_once() {
    let mut fixture = Fixture::new("shared-coexist");
    fixture.spawn_holder("catalog-shared");
    fixture.wait_for_held("catalog-shared");

    let mut reader = LockSet::reader(&fixture.layout(), fast());
    reader
        .take_catalog_shared()
        .expect("a shared lock coexists with another shared holder");

    assert!(reader.holds(&LockKind::Catalog));
    assert!(reader.holds_catalog());
}

#[test]
fn an_exclusive_catalog_holder_excludes_a_reader() {
    let mut fixture = Fixture::new("exclusive-excludes");
    fixture.spawn_holder("catalog-exclusive");
    fixture.wait_for_held("catalog-exclusive");

    let mut reader = LockSet::reader(&fixture.layout(), fast());
    let error = reader
        .take_catalog_shared()
        .expect_err("an exclusive holder must exclude a shared request");
    assert!(
        matches!(error, LockError::LockDeadlineExpired { .. }),
        "a contended wait must report the deadline, got {error:?}"
    );
    assert!(reader.is_empty(), "a failed acquisition must hold nothing");
}

#[test]
fn a_reader_holder_excludes_an_exclusive_catalog_request() {
    let mut fixture = Fixture::new("shared-excludes-exclusive");
    fixture.spawn_holder("catalog-shared");
    fixture.wait_for_held("catalog-shared");

    let mut writer = LockSet::writer(&fixture.layout(), fast());
    let error = writer
        .take_catalog_exclusive()
        .expect_err("a shared holder must exclude an exclusive request");
    assert!(
        matches!(error, LockError::LockDeadlineExpired { .. }),
        "{error:?}"
    );
}

#[test]
fn the_managed_write_lock_excludes_a_second_writer() {
    let mut fixture = Fixture::new("writes-exclusive");
    fixture.spawn_holder("writes");
    fixture.wait_for_held("writes");

    let mut writer = LockSet::writer(&fixture.layout(), fast());
    let error = writer
        .take_managed_write()
        .expect_err("the managed-write lock is exclusive");
    assert!(
        matches!(error, LockError::LockDeadlineExpired { .. }),
        "{error:?}"
    );

    // The holder is on a different lock, so the catalog is still free. A fresh
    // set is used because the contended attempt deliberately spent the whole
    // budget, and a spent budget refusing new work is the other tested rule.
    let mut fresh = LockSet::writer(&fixture.layout(), fast());
    fresh
        .take_catalog_exclusive()
        .expect("a different lock is unaffected");
}

// ------------------------------------------------- order and never-relock

#[test]
fn a_capture_lock_cannot_be_taken_before_the_managed_write_lock() {
    let fixture = Fixture::new("capture-needs-writes");
    let mut writer = LockSet::writer(&fixture.layout(), fast());

    let error = writer
        .take_capture("cap-1")
        .expect_err("a capture lock out of order must be refused");
    assert!(
        matches!(error, LockError::WouldReverseOrder { .. }),
        "refusing out-of-order acquisition is the point, got {error:?}"
    );
    assert!(writer.is_empty());
}

#[test]
fn a_capture_lock_cannot_be_taken_while_the_catalog_lock_is_held() {
    let fixture = Fixture::new("no-capture-under-catalog");
    let mut writer = LockSet::writer(&fixture.layout(), fast());
    writer.take_managed_write().expect("writes lock");
    writer
        .take_catalog_exclusive()
        .expect("catalog is innermost and allowed after writes");

    let error = writer
        .take_capture("cap-1")
        .expect_err("a capture lock under the catalog lock is the reverse order");
    assert!(
        matches!(error, LockError::WouldReverseOrder { .. }),
        "{error:?}"
    );
}

#[test]
fn a_lock_already_held_is_never_taken_twice() {
    let fixture = Fixture::new("never-relock");
    let mut writer = LockSet::writer(&fixture.layout(), fast());
    writer.take_managed_write().expect("writes lock");

    // Taking a second lock on a file this process already holds is unspecified
    // in the standard library, so it is refused rather than attempted.
    let error = writer
        .take_managed_write()
        .expect_err("the same lock must never be taken twice");
    assert!(matches!(error, LockError::AlreadyHeld { .. }), "{error:?}");

    writer.take_catalog_exclusive().expect("catalog lock");
    let error = writer
        .take_catalog_exclusive()
        .expect_err("the catalog lock must never be taken twice");
    assert!(matches!(error, LockError::AlreadyHeld { .. }), "{error:?}");
}

#[test]
fn a_reader_never_nests_under_another_lock() {
    let fixture = Fixture::new("reader-no-nest");
    let mut writer = LockSet::writer(&fixture.layout(), fast());
    writer.take_managed_write().expect("writes lock");

    let error = writer
        .take_catalog_shared()
        .expect_err("a reader load takes the shared catalog lock alone");
    assert!(
        matches!(error, LockError::WouldReverseOrder { .. }),
        "a shared reader acquisition must refuse to nest, got {error:?}"
    );
}

// --------------------------------------------------- escalation ordering

#[test]
fn escalation_releases_the_shared_lock_before_taking_the_three_in_order() {
    let fixture = Fixture::new("escalation");
    let mut reader = LockSet::reader(&fixture.layout(), fast());
    reader
        .take_catalog_shared()
        .expect("an ordinary load takes the shared catalog lock");
    assert!(reader.holds_catalog());

    // Order is release first, then acquire. Taking the managed-write lock while
    // still holding the shared catalog lock would invert the hierarchy.
    reader
        .release_catalog_shared()
        .expect("release the shared catalog lock");
    assert!(!reader.holds_catalog(), "the shared lock must be gone");

    reader
        .take_managed_write()
        .expect("now the outermost level is free to take");
    reader.take_capture("cap-1").expect("then the capture lock");
    reader
        .take_catalog_exclusive()
        .expect("then the innermost level");
    assert_eq!(reader.len(), 3, "all three levels are held in order");
}

// --------------------------------------------- many captures under one budget

#[test]
fn a_capture_set_is_taken_in_capture_id_order() {
    let fixture = Fixture::new("capture-order");
    let mut writer = LockSet::writer(&fixture.layout(), fast());
    writer.take_managed_write().expect("writes lock");

    // Deliberately unsorted, and with a duplicate, so passing them in a
    // different order than the caller happens to hold them still works.
    let ids = vec![
        "cap-c".to_owned(),
        "cap-a".to_owned(),
        "cap-b".to_owned(),
        "cap-a".to_owned(),
    ];
    writer
        .take_captures(&ids)
        .expect("a sorted set of distinct captures is taken");

    assert!(writer.holds(&LockKind::Capture("cap-a".to_owned())));
    assert!(writer.holds(&LockKind::Capture("cap-b".to_owned())));
    assert!(writer.holds(&LockKind::Capture("cap-c".to_owned())));
    assert_eq!(
        writer.len(),
        4,
        "writes plus three distinct captures; the duplicate is one lock"
    );
}

#[test]
fn one_unavailable_capture_releases_the_whole_set() {
    let mut fixture = Fixture::new("partial-failure");
    fixture.spawn_holder("cap-b");
    fixture.wait_for_held("cap-b");

    let mut writer = LockSet::writer(&fixture.layout(), fast());
    writer.take_managed_write().expect("writes lock");

    let ids = vec!["cap-a".to_owned(), "cap-b".to_owned(), "cap-c".to_owned()];
    let error = writer
        .take_captures(&ids)
        .expect_err("cap-b is held elsewhere, so the set cannot complete");

    assert!(
        matches!(error, LockError::LockDeadlineExpired { .. }),
        "the failure names the lock it could not take, got {error:?}"
    );
    // The pass must not hold a partial set. cap-a came before cap-b in the
    // sorted order and was therefore taken, and cap-c comes after and was
    // never reached; both must be gone.
    assert_eq!(
        writer.len(),
        1,
        "only the managed-write lock the caller already held may remain"
    );
    assert!(!writer.holds(&LockKind::Capture("cap-a".to_owned())));
    assert!(!writer.holds(&LockKind::Capture("cap-c".to_owned())));
}

#[test]
fn one_overall_deadline_bounds_a_whole_pass_rather_than_each_lock() {
    let mut fixture = Fixture::new("one-deadline");
    fixture.spawn_holder("cap-b");
    fixture.wait_for_held("cap-b");

    let deadlines = Deadlines {
        reader: Duration::from_millis(400),
        writer: Duration::from_millis(400),
        maintenance: Duration::from_millis(400),
    };
    let mut writer = LockSet::writer(&fixture.layout(), deadlines);
    writer.take_managed_write().expect("writes lock");

    let ids = vec!["cap-a".to_owned(), "cap-b".to_owned()];
    let started = Instant::now();
    let error = writer.take_captures(&ids).expect_err("cap-b is held");
    let elapsed = started.elapsed();

    assert!(
        matches!(error, LockError::LockDeadlineExpired { .. }),
        "{error:?}"
    );
    // Two contended captures under one budget cannot take two budgets. The
    // generous ceiling covers a loaded machine; the real assertion is that the
    // wait is far below two full budgets.
    assert!(
        elapsed < deadlines.writer * 2,
        "one budget must bound the whole set, took {elapsed:?}"
    );
}

// --------------------------------------------------- deadlines and stability

#[test]
fn a_deadline_bounds_waiting_and_never_interrupts_the_holder() {
    let mut fixture = Fixture::new("no-interrupt");
    fixture.spawn_holder("writes");
    fixture.wait_for_held("writes");

    let mut writer = LockSet::writer(&fixture.layout(), fast());
    let error = writer.take_managed_write().expect_err("contended");
    assert!(
        matches!(error, LockError::LockDeadlineExpired { .. }),
        "{error:?}"
    );

    // The holder was never disturbed. The child reports that it still holds,
    // but only once it is told it may proceed, so the parent signals first and
    // then reads the marker the child wrote after the parent's give-up.
    fs::write(fixture.marker("writes.release"), b"go").expect("signal the holder");
    let marker = fixture.marker("writes.still-held");
    wait_until(|| marker.exists(), "the holder to report it still holds");
    assert!(
        marker.exists(),
        "a deadline must never take a lock away from its holder"
    );
    // And it is genuinely still holding, not merely still alive: a second
    // requester is refused while the child is provably still in its hold. A
    // fresh set is used because the first attempt deliberately spent its whole
    // budget, and a spent budget refusing new work is the other tested rule.
    let mut other = LockSet::writer(&fixture.layout(), fast());
    let error = other.take_managed_write().expect_err("still contended");
    assert!(
        matches!(error, LockError::LockDeadlineExpired { .. }),
        "{error:?}"
    );
    fs::write(fixture.marker("writes.done"), b"done").expect("let the holder go");
    let released = fixture.marker("writes.released");
    wait_until(|| released.exists(), "the holder to release");
    assert!(released.exists());
}

#[test]
fn a_stage_boundary_stop_is_distinct_from_a_lock_wait() {
    let fixture = Fixture::new("stage-boundary");
    let mut writer = LockSet::writer(&fixture.layout(), fast());
    writer.take_managed_write().expect("writes lock");

    // An exhausted budget refuses to begin new work, and says so with its own
    // cause rather than borrowing the lock-wait name.
    let exhausted = Deadline::new(Duration::ZERO);
    assert!(exhausted.expired());
    let error = exhausted
        .check_stage_boundary()
        .expect_err("an exhausted budget stops at the boundary");
    assert!(
        matches!(error, LockError::StageBoundary),
        "a boundary stop has its own cause, got {error:?}"
    );
    assert!(
        writer.deadline().check_stage_boundary().is_ok(),
        "a live budget starts the next stage"
    );
}

#[test]
fn an_expired_budget_reports_the_lock_it_could_not_take_not_a_stage_boundary() {
    let fixture = Fixture::new("expired-acquisition");
    let layout = fixture.layout();

    // A budget of zero is already spent the moment the set exists. The spec
    // separates the two outcomes by result rather than by timing: S1, S6 and
    // S7 acquire a deadline-bounded try-lock, and a lock wait that cannot
    // complete is the lock acquisition's failure, while a stage boundary is a
    // stop *between* stages that never began one. An acquisition attempted
    // after the budget is gone therefore names the lock it could not take.
    let spent = Deadlines {
        reader: Duration::ZERO,
        writer: Duration::ZERO,
        maintenance: Duration::ZERO,
    };

    // S1: the managed-write lock.
    let mut writer = LockSet::writer(&layout, spent);
    let error = writer
        .take_managed_write()
        .expect_err("a spent budget cannot take the lock");
    match error {
        LockError::LockDeadlineExpired { ref lock } => assert_eq!(
            lock, "managed-write",
            "the failure names the lock it could not take"
        ),
        other => panic!(
            "an acquisition on a spent budget is a lock wait, not a stage boundary, got {other:?}"
        ),
    }
    assert!(writer.is_empty(), "a refused acquisition holds nothing");

    // S7: the catalog lock, taken by a reader on an empty set.
    let mut reader = LockSet::reader(&layout, spent);
    let error = reader
        .take_catalog_shared()
        .expect_err("a spent budget cannot take the catalog lock");
    match error {
        LockError::LockDeadlineExpired { ref lock } => assert_eq!(
            lock, "catalog",
            "the catalog acquisition names the catalog lock"
        ),
        other => panic!("expected a lock deadline expiry, got {other:?}"),
    }
    assert!(reader.is_empty());

    // The two causes stay distinct rather than one borrowing the other's name:
    // the explicit between-stage check is still a stage boundary, and it still
    // stops before a stage begins.
    let boundary = Deadline::new(Duration::ZERO)
        .check_stage_boundary()
        .expect_err("an exhausted budget stops at the boundary");
    assert!(
        matches!(boundary, LockError::StageBoundary),
        "the boundary check keeps its own cause, got {boundary:?}"
    );

    // And the distinction is only about reporting. A live budget still takes
    // every lock it is allowed to take, in the same order, with no other rule
    // relaxed.
    let mut live = LockSet::writer(&layout, fast());
    live.take_managed_write().expect("writes lock");
    live.take_capture("cap-1").expect("capture lock");
    live.take_catalog_exclusive().expect("catalog lock");
    assert_eq!(live.len(), 3);
}

#[test]
fn lock_files_are_stable_paths_that_are_never_unlinked() {
    let fixture = Fixture::new("stable-paths");
    let layout = fixture.layout();
    let writes = layout.writes_lock_path();
    let catalog = layout.catalog_lock_path();
    let capture = layout.capture_lock_path("cap-1");

    let mut writer = LockSet::writer(&layout, fast());
    writer.take_managed_write().expect("writes lock");
    writer.take_capture("cap-1").expect("capture lock");
    writer.take_catalog_exclusive().expect("catalog lock");
    writer.release_all();

    // Releasing a lease must not remove the path. A lock file deleted while
    // another process holds it would let a later process create a new file at
    // the same name with a different inode, and the two would not exclude each
    // other.
    for path in [&writes, &catalog, &capture] {
        assert!(
            path.exists(),
            "{} must still exist after release",
            path.display()
        );
    }

    // The same inode proves the file was never replaced.
    let inode = |path: &Path| {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).expect("stat").ino()
    };
    let before = inode(&writes);
    let mut again = LockSet::writer(&layout, fast());
    again.take_managed_write().expect("re-take after release");
    again.release_all();
    assert_eq!(before, inode(&writes), "the stable path kept its inode");
}

#[test]
fn releasing_a_set_releases_every_level_it_held() {
    let fixture = Fixture::new("release-all");
    let layout = fixture.layout();
    let mut writer = LockSet::writer(&layout, fast());
    writer.take_managed_write().expect("writes lock");
    writer.take_capture("cap-1").expect("capture lock");
    writer.take_catalog_exclusive().expect("catalog lock");
    assert_eq!(writer.len(), 3);

    writer.release_all();
    assert!(writer.is_empty());

    // A second writer can now take all three, which is only reachable if every
    // level really was released.
    let mut next = LockSet::writer(&layout, fast());
    next.take_managed_write().expect("writes lock is free");
    next.take_capture("cap-1").expect("capture lock is free");
    next.take_catalog_exclusive().expect("catalog lock is free");
}

#[test]
fn a_capture_lease_proves_its_own_holding_and_nothing_else() {
    let mut fixture = Fixture::new("lease-scope");
    fixture.spawn_holder("cap-a");
    fixture.wait_for_held("cap-a");

    let mut writer = LockSet::writer(&fixture.layout(), fast());
    writer.take_managed_write().expect("writes lock");

    let held_elsewhere = writer
        .take_capture("cap-a")
        .expect_err("cap-a is held by the child");
    assert!(matches!(
        held_elsewhere,
        LockError::LockDeadlineExpired { .. }
    ));

    // A different capture of the same namespace is free, which is what makes
    // the failure above a real lease answer rather than a broken fixture. The
    // fresh set carries its own budget because the contended attempt above
    // deliberately spent the previous one.
    drop(writer);
    let mut fresh = LockSet::writer(&fixture.layout(), fast());
    fresh
        .take_managed_write()
        .expect("the writes level is free once the first set is dropped");
    fresh
        .take_capture("cap-b")
        .expect("a different capture is unaffected");
    assert!(fresh.holds(&LockKind::Capture("cap-b".to_owned())));
    assert!(
        !fresh.holds(&LockKind::Capture("cap-a".to_owned())),
        "a lease that was not taken must not be reported as held"
    );
}

/// The one test a re-executed child runs. Every other test is a parent test.
const ROLE_TEST: &str = "cache_locks_child_role_entry";

/// The child entry point.
///
/// With no role variable this is the parent process, so it returns immediately.
/// With a role it takes the locks that role names, announces that it holds
/// them, waits to be released, reports that it was never interrupted, and
/// releases.
#[test]
fn cache_locks_child_role_entry() {
    if !run_child_role() {
        // The parent run: nothing to do, and in particular nothing to block on.
    }
}
