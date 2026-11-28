//! The lock hierarchy, the lease lifecycle, and deadline-bounded try-locks.
//!
//! Three locks form one order, and only that order:
//!
//! 1. the managed-write lock, `locks/writes.lock`, outermost;
//! 2. a capture's own lock, `locks/capture-<id>.lock`;
//! 3. the catalog lock, `locks/catalog.lock`, innermost.
//!
//! No acquisition reverses it, and no process takes a second lock on a file it
//! already holds, because that case is unspecified in the standard library.
//! [`LockSet`] enforces both as it hands locks out rather than leaving each
//! caller to remember.
//!
//! **No acquisition is a blocking call.** Every one goes through
//! [`File::try_lock`] or [`File::try_lock_shared`] on a bounded retry, so a
//! wait is bounded by a deadline and never by the holder. The two are
//! different: a deadline bounds how long a process waits, and it never
//! interrupts a holder, so work already in flight always runs to completion.
//!
//! **Liveness is a lease, nothing more.** Holding a capture lock proves only
//! that no writer holds that capture at this moment. It never establishes
//! ownership, and it never authorises deleting anything; only an ownership
//! record does that. A try-lock attempted under a different lock is not a
//! liveness probe and this module never makes one.
//!
//! **A pass needing many captures.** It takes the managed-write lock first,
//! then sorts the captures by capture id, then takes them under one overall
//! deadline. Capture id is a stable total order that does not depend on
//! directory enumeration, which is what keeps two passes over an overlapping
//! set from holding their shared captures in opposite partial orders. If any
//! one capture cannot be taken, the pass releases every lock it took and
//! abandons that unit rather than holding a partial set.
//!
//! Because the managed-write lock came first, a pass's per-capture acquisition
//! is not a race with a live writer: a writer holds a capture lock only inside
//! a managed-write episode, so the pass has already waited for that episode.
//!
//! **Reader escalation.** A reader doing an ordinary load takes only the shared
//! catalog lock and never nests. A reader that must escalate releases that
//! shared lock *first*, then takes the three locks in order. Releasing after
//! acquiring would invert the order.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use super::CacheLayout;

/// How long a reader waits for catalog work before it reports a miss and
/// proceeds without the persistent cache.
pub const READER_LOCK_DEADLINE: Duration = Duration::from_secs(2);

/// How long a writer waits for the managed-write lock and then for the
/// exclusive catalog lock. It covers another writer's managed-mutation episode
/// as well as its own critical sections.
pub const WRITER_LOCK_DEADLINE: Duration = Duration::from_secs(10);

/// One overall budget for a whole maintenance pass, covering the wait for the
/// managed-write lock as well as the pass's own try-locks.
pub const MAINTENANCE_LOCK_DEADLINE: Duration = Duration::from_secs(30);

/// How long a wait sleeps between try-lock attempts.
///
/// Short enough that a deadline is honoured closely, long enough that a retry
/// loop does not spin. A try-lock that succeeds returns immediately, so this
/// only bounds how coarse the final attempt can be.
const RETRY_INTERVAL: Duration = Duration::from_millis(2);

/// The three deadlines, as configuration.
///
/// These are chosen defaults rather than tuned measurements. Raising one is a
/// configuration change, not a contract change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deadlines {
    /// A reader's budget for the shared catalog lock.
    pub reader: Duration,
    /// A writer's budget for the managed-write lock and the catalog lock.
    pub writer: Duration,
    /// A maintenance pass's overall budget.
    pub maintenance: Duration,
}

impl Default for Deadlines {
    fn default() -> Self {
        Self {
            reader: READER_LOCK_DEADLINE,
            writer: WRITER_LOCK_DEADLINE,
            maintenance: MAINTENANCE_LOCK_DEADLINE,
        }
    }
}

/// One budget shared by every acquisition of one pass.
///
/// The budget is spent across the whole set rather than reset per lock, so a
/// pass over many captures cannot multiply its waiting time by the size of its
/// set.
#[derive(Debug)]
pub struct Deadline {
    start: Instant,
    budget: Duration,
}

impl Deadline {
    /// A budget of `budget` starting now.
    pub fn new(budget: Duration) -> Self {
        Self {
            start: Instant::now(),
            budget,
        }
    }

    /// How much of the budget is left, never negative.
    pub fn remaining(&self) -> Duration {
        self.budget.saturating_sub(self.start.elapsed())
    }

    /// Whether the budget has run out.
    pub fn expired(&self) -> bool {
        self.remaining().is_zero()
    }

    /// Stop at a stage boundary rather than begin new work.
    ///
    /// A stage already started runs to completion; a deadline never interrupts
    /// work in flight. This is therefore a different outcome from a lock wait
    /// failing, and the two never share a name.
    pub fn check_stage_boundary(&self) -> Result<(), LockError> {
        if self.expired() {
            return Err(LockError::StageBoundary);
        }
        Ok(())
    }
}

/// Which lock a request names.
///
/// The order of the variants is the acquisition order, and the numeric rank is
/// what makes "never reverse the order" a check rather than a convention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockKind {
    /// The outermost level: the managed-write lock.
    ManagedWrite,
    /// The middle level: one capture's own lock.
    Capture(String),
    /// The innermost level: the catalog lock.
    Catalog,
}

impl LockKind {
    /// The acquisition rank: larger is more deeply nested.
    fn rank(&self) -> u8 {
        match self {
            Self::ManagedWrite => 0,
            Self::Capture(_) => 1,
            Self::Catalog => 2,
        }
    }

    fn label(&self) -> String {
        match self {
            Self::ManagedWrite => "managed-write".to_owned(),
            Self::Capture(id) => format!("capture-{id}"),
            Self::Catalog => "catalog".to_owned(),
        }
    }
}

/// Why a lock was not taken.
///
/// The three deadline-shaped outcomes are deliberately distinct. A budget or
/// budget-adjacent answer names a completed stage; a lock wait names the lock
/// it could not take; a stage-boundary stop names a stage it chose not to
/// begin.
#[derive(Debug)]
pub enum LockError {
    /// A try-lock could not be taken inside the deadline.
    ///
    /// The holder is untouched: a deadline bounds waiting, never interrupts.
    LockDeadlineExpired { lock: String },
    /// The lock was never available, reported before the deadline ran out.
    ///
    /// This is the same underlying contention as [`Self::LockDeadlineExpired`]
    /// and exists so a caller can tell "gave up waiting" from "refused to wait".
    Contended { lock: String },
    /// The pass stopped at a stage boundary instead of starting the next one.
    StageBoundary,
    /// The acquisition would have reversed the lock order.
    WouldReverseOrder { requested: String, held: String },
    /// The lock is already held by this set.
    ///
    /// Taking a second lock on a file this process already holds is
    /// unspecified in the standard library, so it is refused outright.
    AlreadyHeld { lock: String },
    /// The lock file could not be opened or locked.
    Io { lock: String, error: io::Error },
}

impl std::fmt::Display for LockError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LockDeadlineExpired { lock } => {
                write!(formatter, "the {lock} lock could not be taken in time")
            }
            Self::Contended { lock } => write!(formatter, "the {lock} lock is held elsewhere"),
            Self::StageBoundary => formatter.write_str("the deadline ran out at a stage boundary"),
            Self::WouldReverseOrder { requested, held } => write!(
                formatter,
                "taking the {requested} lock while holding {held} would reverse the order"
            ),
            Self::AlreadyHeld { lock } => {
                write!(formatter, "the {lock} lock is already held by this set")
            }
            Self::Io { lock, error } => write!(formatter, "the {lock} lock failed: {error}"),
        }
    }
}

impl std::error::Error for LockError {}

/// One lock this set holds, and the file it holds it on.
#[derive(Debug)]
struct Held {
    kind: LockKind,
    path: PathBuf,
    file: File,
}

/// The locks one pass holds, and the budget they share.
///
/// Dropping the set releases every lock it holds, in reverse acquisition order.
/// That is what makes "release everything it took" the safe default on every
/// error path without each caller writing an unwind by hand.
#[derive(Debug)]
pub struct LockSet {
    layout: CacheLayout,
    held: Vec<Held>,
    deadline: Deadline,
}

impl LockSet {
    /// A set for a reader, on the reader's deadline.
    ///
    /// A reader doing an ordinary load takes only the shared catalog lock, so
    /// this is the set that load uses.
    pub fn reader(layout: &CacheLayout, deadlines: Deadlines) -> Self {
        Self::new(layout.clone(), deadlines.reader)
    }

    /// A set for a writer, on the writer's deadline.
    pub fn writer(layout: &CacheLayout, deadlines: Deadlines) -> Self {
        Self::new(layout.clone(), deadlines.writer)
    }

    /// A set for a maintenance pass, on the maintenance deadline.
    ///
    /// The managed-write lock reuses this budget rather than adding one of its
    /// own, so the wait for the episode is inside the same deadline as the
    /// rest of the pass.
    pub fn maintenance(layout: &CacheLayout, deadlines: Deadlines) -> Self {
        Self::new(layout.clone(), deadlines.maintenance)
    }

    fn new(layout: CacheLayout, budget: Duration) -> Self {
        Self {
            layout,
            held: Vec::new(),
            deadline: Deadline::new(budget),
        }
    }

    /// The budget this set shares.
    pub fn deadline(&self) -> &Deadline {
        &self.deadline
    }

    /// Whether this set holds the lock `kind` names.
    pub fn holds(&self, kind: &LockKind) -> bool {
        self.held.iter().any(|held| &held.kind == kind)
    }

    /// Whether this set holds any catalog lock.
    ///
    /// A capture lock must never be taken while this is true, because that is
    /// the reverse order.
    pub fn holds_catalog(&self) -> bool {
        self.holds(&LockKind::Catalog)
    }

    /// The number of locks this set holds.
    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// Whether this set holds nothing.
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// Take the managed-write lock, the outermost level.
    pub fn take_managed_write(&mut self) -> Result<(), LockError> {
        self.take(
            &LockKind::ManagedWrite,
            &self.layout.writes_lock_path(),
            true,
        )
    }

    /// Take one capture's own lock.
    ///
    /// This requires the managed-write lock to be held already, which is what
    /// makes the acquisition ordered rather than a race with a live writer.
    pub fn take_capture(&mut self, capture_id: &str) -> Result<(), LockError> {
        if !self.holds(&LockKind::ManagedWrite) {
            return Err(LockError::WouldReverseOrder {
                requested: format!("capture-{capture_id}"),
                held: "no managed-write lock".to_owned(),
            });
        }
        self.take(
            &LockKind::Capture(capture_id.to_owned()),
            &self.layout.capture_lock_path(capture_id),
            true,
        )
    }

    /// Take the catalog lock shared, which is what an ordinary reader load does.
    ///
    /// A reader takes this alone and never nests, so this refuses to run in a
    /// set that already holds anything.
    pub fn take_catalog_shared(&mut self) -> Result<(), LockError> {
        if !self.is_empty() {
            let held = self.held[0].kind.label();
            return Err(LockError::WouldReverseOrder {
                requested: "catalog (shared)".to_owned(),
                held,
            });
        }
        self.take(&LockKind::Catalog, &self.layout.catalog_lock_path(), false)
    }

    /// Take the catalog lock exclusively.
    pub fn take_catalog_exclusive(&mut self) -> Result<(), LockError> {
        self.take(&LockKind::Catalog, &self.layout.catalog_lock_path(), true)
    }

    /// Release the shared catalog lock, which is the first step of an
    /// escalation.
    ///
    /// The order is to release *then* acquire. Acquiring the managed-write lock
    /// while still holding the shared catalog lock would invert the hierarchy,
    /// and a writer may be holding that very capture lock while waiting for the
    /// catalog lock.
    pub fn release_catalog_shared(&mut self) -> Result<(), LockError> {
        let index = self
            .held
            .iter()
            .rposition(|held| matches!(held.kind, LockKind::Catalog))
            .ok_or(LockError::StageBoundary)?;
        let held = self.held.remove(index);
        held.file.unlock().map_err(|error| LockError::Io {
            lock: held.kind.label(),
            error,
        })
    }

    /// Release one specific held lock, leaving the rest of the set intact.
    ///
    /// The levels are released outermost first, so releasing the managed-write
    /// lock leaves the capture and catalog locks still held. That is the shape
    /// a pass is in between taking the captures and taking the catalog lock.
    pub fn release(&mut self, kind: &LockKind) -> Result<(), LockError> {
        let index = self
            .held
            .iter()
            .position(|held| &held.kind == kind)
            .ok_or(LockError::StageBoundary)?;
        let held = self.held.remove(index);
        held.file.unlock().map_err(|error| LockError::Io {
            lock: held.kind.label(),
            error,
        })
    }

    /// Take every capture lock in `capture_ids`, under one shared deadline.
    ///
    /// The set is sorted by capture id first, which is a stable total order
    /// that does not depend on directory enumeration. If any one cannot be
    /// taken, every lock this call took is released and the error is returned,
    /// so a caller never holds a partial set.
    pub fn take_captures(&mut self, capture_ids: &[String]) -> Result<(), LockError> {
        let mut ordered: Vec<&String> = capture_ids.iter().collect();
        ordered.sort();
        ordered.dedup();

        let taken_before = self.held.len();
        for capture_id in ordered {
            if let Err(error) = self.take_capture(capture_id) {
                self.release_from(taken_before);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Release every lock this set holds, in reverse acquisition order.
    pub fn release_all(&mut self) {
        self.release_from(0);
    }

    fn release_from(&mut self, index: usize) {
        while self.held.len() > index {
            let held = self.held.pop().expect("held is non-empty");
            // An unlock failure leaves the file to be closed with the set,
            // which releases the same lock; there is nothing better to do here
            // and no caller can act on it from a drop path.
            let _ = held.file.unlock();
        }
    }

    /// Take one lock, enforcing the order and the never-relock rule first.
    fn take(&mut self, kind: &LockKind, path: &Path, exclusive: bool) -> Result<(), LockError> {
        if self.held.iter().any(|held| held.path == path) {
            return Err(LockError::AlreadyHeld { lock: kind.label() });
        }
        if let Some(held) = self
            .held
            .iter()
            .map(|held| &held.kind)
            .max_by_key(|kind| kind.rank())
        {
            if kind.rank() < held.rank() {
                return Err(LockError::WouldReverseOrder {
                    requested: kind.label(),
                    held: held.label(),
                });
            }
        }

        // This is an acquisition, not a stage boundary. The spec separates the two by
        // result: S1, S6 and S7 each acquire a deadline-bounded try-lock, and a
        // wait that cannot finish inside the budget fails that acquisition and
        // names the lock it could not take. A stage boundary is the separate,
        // explicit check between stages, reached through
        // [`Deadline::check_stage_boundary`], and it still reports its own
        // cause. Borrowing that name here would tell a caller a stage began
        // when in fact the lock was never taken.
        if self.deadline.expired() {
            return Err(LockError::LockDeadlineExpired { lock: kind.label() });
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|error| LockError::Io {
                lock: kind.label(),
                error,
            })?;

        // Bounded retry, never a blocking call. The holder is never disturbed:
        // every attempt that fails simply waits and tries again.
        loop {
            let attempt = if exclusive {
                file.try_lock()
            } else {
                file.try_lock_shared()
            };
            match attempt {
                Ok(()) => break,
                Err(error) if is_would_block(&error) => {}
                Err(error) => {
                    return Err(LockError::Io {
                        lock: kind.label(),
                        error: to_io_error(error),
                    })
                }
            }
            if self.deadline.expired() {
                return Err(LockError::LockDeadlineExpired { lock: kind.label() });
            }
            thread::sleep(RETRY_INTERVAL.min(self.deadline.remaining()));
        }

        self.held.push(Held {
            kind: kind.clone(),
            path: path.to_path_buf(),
            file,
        });
        Ok(())
    }
}

impl Drop for LockSet {
    fn drop(&mut self) {
        // Every lock is released on the way out, so no error path has to
        // remember to unwind by hand and no lock outlives its set.
        self.release_all();
    }
}

/// Whether a try-lock failed because another holder has it.
fn is_would_block(error: &std::fs::TryLockError) -> bool {
    matches!(error, std::fs::TryLockError::WouldBlock)
}

fn to_io_error(error: std::fs::TryLockError) -> io::Error {
    match error {
        std::fs::TryLockError::WouldBlock => io::Error::from(io::ErrorKind::WouldBlock),
        std::fs::TryLockError::Error(error) => error,
    }
}
