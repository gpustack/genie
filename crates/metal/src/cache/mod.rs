//! The pipeline disk cache.
//!
//! This module owns the cache root, the on-disk layout, and the reserved
//! capture identity. Three things live here because every later cache task
//! reads them rather than because they are this module's private business.
//!
//! **The root.** [`resolve_cache_root`] applies one fixed priority order, and
//! [`resolve_cache_root_with`] is the same rule behind an injected variable
//! lookup. The injected form exists because the process environment is shared
//! state: a test that set a variable would otherwise be visible to every other
//! test running in the same binary.
//!
//! **The layout.** [`CacheLayout`] creates exactly the contract tree plus one
//! added entry, `locks/writes.lock`. The lock directory holds stable paths
//! that no pass ever unlinks, which is why those bytes sit outside the byte
//! budget, and why reserving a capture name adds no managed bytes.
//!
//! **The reserved identity.** A capture id is derived and claimed before any
//! archive byte is written, by creating that capture's own lock file
//! exclusively. The claim therefore cannot depend on a publication generation
//! that is only fixed later, inside the catalog lock. A name already in use
//! yields a different id; it never yields an overwrite, a quarantine, or a
//! deletion.
//!
//! The submodules below carry the behaviour later tasks read:
//! [`schema`] the catalog and ownership records, and [`measure`] the managed
//! set. The remaining eight are placeholders that the task naming them replaces
//! wholesale.

pub mod capacity;
pub mod clear;
pub mod evidence;
pub mod landing;
pub mod locks;
pub mod measure;
pub mod reader;
pub mod reclaim;
pub mod recovery;
pub mod schema;

use std::env;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};

use crate::identity::sha256_hex;

/// The directory the pipeline cache keeps its managed files under, below
/// whichever base the resolution order chose.
const PRODUCT_DIRECTORY: [&str; 2] = ["genie", "pipelines"];

/// The published view, replaced by atomic rename and never renamed away.
const CATALOG_FILE: &str = "catalog.json";

/// The directory holding immutable per-capture files.
const CAPTURES_DIRECTORY: &str = "captures";

/// The directory holding stable lock paths.
const LOCKS_DIRECTORY: &str = "locks";

/// The one entry this crate adds to the contract's layout tree: the
/// managed-write lock, which is the outermost of the three lock levels.
const WRITES_LOCK_FILE: &str = "writes.lock";

/// The innermost of the three lock levels.
const CATALOG_LOCK_FILE: &str = "catalog.lock";

/// How many derived ids to try before a reservation reports failure.
///
/// The bound exists so a pathological cache reports a failure instead of
/// spinning. Reaching it means every derived name in the range is claimed,
/// which no real cache does.
const MAX_RESERVATION_ATTEMPTS: u32 = 1024;

/// Which home-derived root the cache uses when no explicit cache directory is
/// set.
///
/// The two forms are the same directory on one platform and different
/// directories on another, so the choice is an input rather than a `cfg!`
/// buried in the resolver. That keeps both rules executable in one test run
/// instead of only the host's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HomeCacheStyle {
    /// `$HOME/Library/Caches/genie/pipelines`.
    MacOs,
    /// `$HOME/.cache/genie/pipelines`.
    Portable,
}

impl HomeCacheStyle {
    /// The style this host uses.
    pub fn for_host() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Portable
        }
    }

    /// The home-derived root for this style.
    fn root(self, home: &Path) -> PathBuf {
        let mut root = home.to_path_buf();
        match self {
            Self::MacOs => {
                root.push("Library");
                root.push("Caches");
            }
            Self::Portable => root.push(".cache"),
        }
        root.extend(PRODUCT_DIRECTORY);
        root
    }
}

/// Why a cache root could not be resolved.
#[derive(Debug)]
pub enum RootError {
    /// No variable in the priority order named a usable directory.
    NoCacheRootConfigured,
}

impl fmt::Display for RootError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("no cache root: set GENIE_CACHE_DIR, XDG_CACHE_HOME, or HOME")
    }
}

impl std::error::Error for RootError {}

/// Resolve the cache root from this process's environment.
pub fn resolve_cache_root() -> Result<PathBuf, RootError> {
    resolve_cache_root_with(|key| env::var(key).ok(), HomeCacheStyle::for_host())
}

/// Resolve the cache root by one fixed priority order.
///
/// The order is `$GENIE_CACHE_DIR`, then `$XDG_CACHE_HOME`, then the home
/// path this style names. A variable that is present but empty names nothing,
/// so it is skipped rather than built into a path relative to the working
/// directory.
pub fn resolve_cache_root_with<F>(variable: F, style: HomeCacheStyle) -> Result<PathBuf, RootError>
where
    F: Fn(&str) -> Option<String>,
{
    let usable = |key: &str| variable(key).filter(|value| !value.is_empty());

    if let Some(explicit) = usable("GENIE_CACHE_DIR") {
        return Ok(PathBuf::from(explicit));
    }
    if let Some(xdg) = usable("XDG_CACHE_HOME") {
        let mut root = PathBuf::from(xdg);
        root.extend(PRODUCT_DIRECTORY);
        return Ok(root);
    }
    if let Some(home) = usable("HOME") {
        return Ok(style.root(Path::new(&home)));
    }
    Err(RootError::NoCacheRootConfigured)
}

/// The stable paths of one cache root.
///
/// A layout is a cheap value: it names paths and creates the tree. It holds no
/// lock, and taking one does not imply the caller holds any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLayout {
    root: PathBuf,
}

impl CacheLayout {
    /// A layout over `root`. The tree is not created until [`create`] runs.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The cache root this layout names.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The published view.
    pub fn catalog_path(&self) -> PathBuf {
        self.root.join(CATALOG_FILE)
    }

    /// The directory holding immutable per-capture files.
    pub fn captures_path(&self) -> PathBuf {
        self.root.join(CAPTURES_DIRECTORY)
    }

    /// The directory holding stable lock paths.
    pub fn locks_path(&self) -> PathBuf {
        self.root.join(LOCKS_DIRECTORY)
    }

    /// The managed-write lock, the outermost of the three levels.
    pub fn writes_lock_path(&self) -> PathBuf {
        self.locks_path().join(WRITES_LOCK_FILE)
    }

    /// The catalog lock, the innermost of the three levels.
    pub fn catalog_lock_path(&self) -> PathBuf {
        self.locks_path().join(CATALOG_LOCK_FILE)
    }

    /// One capture's own lock, whose stable path is also that capture's name
    /// claim.
    pub fn capture_lock_path(&self, capture_id: &str) -> PathBuf {
        self.locks_path().join(format!("capture-{capture_id}.lock"))
    }

    /// The managed archive path for one capture.
    pub fn archive_path(&self, capture_id: &str) -> PathBuf {
        self.captures_path().join(format!("{capture_id}.archive"))
    }

    /// The ownership record for one capture.
    pub fn ownership_path(&self, capture_id: &str) -> PathBuf {
        self.captures_path().join(format!("{capture_id}.meta.json"))
    }

    /// The publication receipt for one capture.
    pub fn receipt_path(&self, capture_id: &str) -> PathBuf {
        self.captures_path()
            .join(format!("{capture_id}.published.json"))
    }

    /// The revocation record for one capture.
    pub fn revocation_path(&self, capture_id: &str) -> PathBuf {
        self.captures_path()
            .join(format!("{capture_id}.revoked.json"))
    }

    /// Create the cache tree: `captures/`, `locks/`, and the two stable lock
    /// files.
    ///
    /// `locks/writes.lock` is the one entry this crate adds to the contract's
    /// layout tree; `locks/catalog.lock` is the contract's own. Both are
    /// created empty, because they are stable paths that no pass ever unlinks.
    ///
    /// No managed file kind beyond the contract's is written, and in particular
    /// no capacity reservation file exists: there is no pending quota anywhere
    /// in this protocol, so no byte is ever counted as an allowance and again
    /// as a landed file.
    ///
    /// `catalog.json` is not created here. It is the view the cache actually
    /// published, so it appears when a first publish renames it into place;
    /// writing an empty one at creation time would claim a view nothing ever
    /// published.
    pub fn create(&self) -> io::Result<()> {
        fs::create_dir_all(self.captures_path())?;
        fs::create_dir_all(self.locks_path())?;
        // Two holders of one lock name at two different inodes would not
        // exclude each other, so these paths are never unlinked.
        for path in [self.writes_lock_path(), self.catalog_lock_path()] {
            if !path.exists() {
                File::create(&path)?;
            }
        }
        Ok(())
    }

    /// Derive a capture id from `seed` and claim it before any archive byte is
    /// written.
    ///
    /// The claim is the exclusive creation of that capture's own lock file.
    /// A name already claimed yields a different id rather than an overwrite,
    /// a quarantine, or a deletion, and the existing claim is left byte for
    /// byte as it was.
    ///
    /// The returned reservation holds the created file's path and nothing
    /// else. Taking this reservation is a name claim, not a capacity claim:
    /// the file lives under `locks/`, which the budget excludes, so reserving
    /// a name adds no managed bytes.
    pub fn reserve_capture_id(&self, seed: &str) -> io::Result<CaptureReservation> {
        fs::create_dir_all(self.locks_path())?;
        let base = derive_capture_id(seed);

        for attempt in 0..MAX_RESERVATION_ATTEMPTS {
            let id = capture_id_attempt(&base, attempt);
            let path = self.capture_lock_path(&id);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    file.write_all(id.as_bytes())?;
                    file.sync_all()?;
                    return Ok(CaptureReservation { id, path });
                }
                // The name is taken. The existing file is left exactly as it
                // is; only the derived name changes.
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            ErrorKind::AlreadyExists,
            format!("every derived capture id for {seed:?} is already claimed"),
        ))
    }
}

/// One claimed capture id.
///
/// Dropping the reservation releases the name by closing the file; it never
/// unlinks it, because a stable lock path is not a file any pass removes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureReservation {
    id: String,
    path: PathBuf,
}

impl CaptureReservation {
    /// The reserved capture id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The lock file that claims this id.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// A temporary file name, which matches no managed capture name.
///
/// The `tmp-` prefix is the whole point: a recovery scan and a reclaim pass
/// never read a half-written file as a managed capture. The suffix carries the
/// session and the counter, so two concurrent writers never collide on one
/// temporary name.
pub fn temporary_file_name(session: &str, counter: u32) -> String {
    format!("tmp-{session}-{counter}.tmp")
}

/// The base id a seed derives to.
///
/// The seed names what the capture is for, not how many captures exist: the
/// id is fixed before any archive byte is written, so it cannot carry a
/// publication generation that a later catalog lock still has to decide.
fn derive_capture_id(seed: &str) -> String {
    sha256_hex(seed.as_bytes())
}

/// The `attempt`-th name derived from `base`.
///
/// Attempt zero is the base itself. Later attempts extend it, which keeps the
/// ids a stable total order rather than something derived from directory
/// enumeration.
fn capture_id_attempt(base: &str, attempt: u32) -> String {
    if attempt == 0 {
        base.to_owned()
    } else {
        format!("{base}-{attempt}")
    }
}
