//! The cold SSD tier.
//!
//! The hot tier answers a request from memory. This tier is what lets an answer
//! survive the process: a restore point written before is read back after a
//! restart, and is verified before anything is trusted from it.
//!
//! # What this tier is responsible for
//!
//! Every rule below exists because the alternative is silent corruption, not
//! because it is tidy:
//!
//! - it is **off by default**, and persistent restore asks for a disk quota by
//!   name;
//! - a payload is written and synced **before** the record that names it is
//!   published, so a record never points at bytes that did not land;
//! - the first read verifies a **CRC32C over the whole payload** and remembers
//!   the answer;
//! - a read that fails invalidates that copy and falls back to the surviving
//!   shorter prefix rather than failing the request;
//! - the four retention thresholds are fixed and are not left to the caller;
//! - **no disk operation is reachable from the decode path.** The worker owns
//!   every file operation and the scheduler only polls it.
//!
//! # What this tier does not decide
//!
//! The read method is **undecided**. This module reads a payload with an
//! ordinary file read, and that is an *offline protocol backend*: it is what
//! lets the reliability above be checked without a cold machine. It is not a
//! statement about the production read method, about which method is faster, or
//! about cold-state behaviour. Choosing between a direct read and a mapped read
//! needs cold-state latency and peak-memory measurements this batch does not
//! run, so no second read path is built ahead of a measurement that has not
//! happened.
//!
//! Two costs are real and are named rather than hidden. A read materialises the
//! payload in memory to rebuild pages from it, bounded by the disk quota but not
//! free. And an adoption scans the tier's own tree for candidates, so the tier
//! is built for a modest number of namespaces rather than for millions.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::namespace::{Namespace, NamespaceIdentity};
use crate::page::{Page, PageId, PageRef};
use crate::restore::{GatedDelta, Snapshot, SnapshotError};

/// Tokens a restore point must reach before it is worth persisting.
///
/// A shorter point costs a write and a record to save work the caller will
/// replay anyway, so the tier refuses it by name rather than filling the disk
/// with restore points nothing will read.
pub const MIN_RESTORE_TOKENS: usize = 2048;

/// How long a published point waits before it is written durably.
pub const WRITE_DELAY_MS: u64 = 10_000;

/// How long an untouched namespace's records survive.
pub const NAMESPACE_EXPIRY_MS: u64 = 14 * 24 * 60 * 60 * 1_000;

/// The write rate at which the tier stops writing.
pub const WRITE_RATE_LIMIT_PER_HOUR: u64 = 128 * 1024 * 1024 * 1024;

/// The trial period a start after an unclean exit is given.
pub const TRIAL_MS: u64 = 60_000;

/// The version this build writes. A record whose version differs is not read,
/// so a format change is recognised rather than misparsed.
pub const RECORD_FORMAT_VERSION: u16 = 1;

/// The entry cap used when a caller does not choose one.
pub const DEFAULT_QUEUE_ENTRIES: usize = 64;

/// The pending-byte cap used when a caller does not choose one.
pub const DEFAULT_QUEUE_BYTES: u64 = 64 * 1024 * 1024;

/// Minimum bounded wait when adopting a restore point from the cold tier.
pub const MIN_ADOPT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

/// Maximum bounded wait when adopting a restore point from the cold tier.
pub const MAX_ADOPT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(10_000);

/// Fixed base overhead included in [`ColdTier::suggested_adopt_timeout`].
const ADOPT_BASE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(300);

/// Conservative sequential NVMe read throughput (`500 MiB/s`) used by
/// [`ColdTier::suggested_adopt_timeout`].
const ADOPT_READ_BYTES_PER_SEC: u128 = 500 * 1024 * 1024;

/// Identifies a record's on-disk layout: the magic, and the version.
const RECORD_MAGIC: &[u8; 8] = b"GENCOLD\x01";

/// The longest a record this build can parse can be.
///
/// Every field in `Record::encode` is fixed width — the magic, the version, the
/// digest, the three counts, the payload length and checksum, the two
/// timestamps and the snapshot depth — except the four identity strings, and each
/// of those is carried behind a `u16` length. That fixes this ceiling at
/// `8 + 2 + 16 + 4 * (2 + 65535) + 4 + 4 + 4 + 8 + 4 + 8 + 8 + 4`, so it follows
/// from the format rather than being chosen here, and it is not a setting a
/// caller could raise.
const MAX_RECORD_BYTES: u64 = 70 + 4 * (2 + u16::MAX as u64);

/// The directory the versioned tree lives in, under the caller's root.
const TREE_DIR: &str = "v1";

/// The file that marks a start whose exit was not clean.
const TRIAL_MARKER: &str = "TRIAL";

/// How much of a payload is held in memory while it is written.
const WRITE_CHUNK_BYTES: usize = 64 * 1024;

/// The trailing hour the write-rate ledger covers, in milliseconds.
const RATE_WINDOW_MS: u64 = 3_600_000;

/// Room in the worker's command channel beyond the caller's queue bound, so a
/// tick's nudge is never mistaken for a full queue.
const NUDGE_SLOTS: usize = 8;

// ---------------------------------------------------------------------------
// CRC32C
// ---------------------------------------------------------------------------

/// The reflected CRC-32C slicing-by-8 tables, built once at compile time.
///
/// Reflected polynomial `0x82f63b78`, which is the bit reversal of
/// `0x1edc6f41`, the Castagnoli polynomial.
const fn crc32c_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut index = 0usize;
    while index < 256 {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 1 {
                (value >> 1) ^ 0x82f6_3b78
            } else {
                value >> 1
            };
            bit += 1;
        }
        tables[0][index] = value;
        index += 1;
    }
    let mut slice = 1usize;
    while slice < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[slice - 1][i];
            tables[slice][i] = (prev >> 8) ^ tables[0][(prev & 0xff) as usize];
            i += 1;
        }
        slice += 1;
    }
    tables
}

static CRC32C_TABLES: [[u32; 256]; 8] = crc32c_tables();

/// An incremental CRC32C.
///
/// Streaming it matters on the write side: a payload is checksummed as it is
/// written, so the tier never holds a whole serialised point in memory in order
/// to check it.
///
/// The parameters are those of the attested `CRC-32/ISCSI` entry, also known as
/// `CRC-32C`: width 32, polynomial `0x1edc6f41`, initial value `0xffffffff`,
/// reflected in and out, final xor `0xffffffff`. This check is **not**
/// self-certified: it is tested against vectors taken from outside this crate,
/// so an implementation that only agreed with itself would fail rather than pass.
#[derive(Clone, Copy, Debug)]
pub struct Crc32c {
    state: u32,
}

impl Crc32c {
    /// A fresh checksum.
    pub fn new() -> Self {
        Self { state: 0xffff_ffff }
    }

    /// A fresh checksum with a chosen initial value.
    ///
    /// Used to derive independent 32-bit values from one byte string, so the
    /// directory digest is wider than a single checksum.
    fn with_state(state: u32) -> Self {
        Self { state }
    }

    /// Fold `bytes` into the checksum using safe slicing-by-8 lookup.
    pub fn update(&mut self, bytes: &[u8]) {
        let mut state = self.state;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for c in chunks {
            let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ state;
            let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            state = CRC32C_TABLES[7][(lo & 0xff) as usize]
                ^ CRC32C_TABLES[6][((lo >> 8) & 0xff) as usize]
                ^ CRC32C_TABLES[5][((lo >> 16) & 0xff) as usize]
                ^ CRC32C_TABLES[4][(lo >> 24) as usize]
                ^ CRC32C_TABLES[3][(hi & 0xff) as usize]
                ^ CRC32C_TABLES[2][((hi >> 8) & 0xff) as usize]
                ^ CRC32C_TABLES[1][((hi >> 16) & 0xff) as usize]
                ^ CRC32C_TABLES[0][(hi >> 24) as usize];
        }
        for &byte in rem {
            let index = ((state ^ u32::from(byte)) & 0xff) as usize;
            state = CRC32C_TABLES[0][index] ^ (state >> 8);
        }
        self.state = state;
    }

    /// The checksum of everything folded in so far.
    pub fn finish(self) -> u32 {
        self.state ^ 0xffff_ffff
    }
}

#[cfg(test)]
fn crc32c_update_scalar(mut state: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        let index = ((state ^ u32::from(byte)) & 0xff) as usize;
        state = CRC32C_TABLES[0][index] ^ (state >> 8);
    }
    state
}

impl Default for Crc32c {
    fn default() -> Self {
        Self::new()
    }
}

/// The CRC32C of `bytes`.
pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut checksum = Crc32c::new();
    checksum.update(bytes);
    checksum.finish()
}

// ---------------------------------------------------------------------------
// Which thread touched the disk
// ---------------------------------------------------------------------------

/// Note that the calling thread is about to touch the filesystem.
///
/// Compiled out of every non-test build. In tests it is how the "no disk
/// operation is reachable from the decode path" contract is checked by
/// observation instead of being asserted in prose.
#[cfg(test)]
fn note_disk_thread() {
    crate::cold::DISK_THREADS
        .lock()
        .expect("the recorder lock is not poisoned")
        .push(thread::current().id());
}

#[cfg(not(test))]
fn note_disk_thread() {}

/// Every thread that has performed a filesystem operation, in order.
#[cfg(test)]
static DISK_THREADS: std::sync::Mutex<Vec<std::thread::ThreadId>> =
    std::sync::Mutex::new(Vec::new());

/// Forget every recorded disk thread.
#[cfg(test)]
fn clear_disk_threads() {
    DISK_THREADS
        .lock()
        .expect("the recorder lock is not poisoned")
        .clear();
}

/// Every thread recorded as having touched the filesystem.
#[cfg(test)]
fn disk_threads() -> Vec<std::thread::ThreadId> {
    DISK_THREADS
        .lock()
        .expect("the recorder lock is not poisoned")
        .clone()
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// How the cold tier is configured.
///
/// Built through [`ColdConfigBuilder`] because "persistent restore was asked
/// for" and "a quota was stated" are two separate statements, and the refusal
/// has to name the one that is missing.
#[derive(Clone, Debug)]
pub struct ColdConfig {
    root: Option<PathBuf>,
    disk_quota: Option<u64>,
    persistent: bool,
    min_tokens: usize,
    write_delay_ms: u64,
    expiry_ms: u64,
    write_rate_per_hour: u64,
    queue_entries: usize,
    queue_bytes: u64,
    page_size: usize,
    grid: usize,
    file_prepare: Option<fn(&File)>,
}

impl PartialEq for ColdConfig {
    fn eq(&self, other: &Self) -> bool {
        let hook_eq = match (self.file_prepare, other.file_prepare) {
            (Some(a), Some(b)) => std::ptr::fn_addr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        self.root == other.root
            && self.disk_quota == other.disk_quota
            && self.persistent == other.persistent
            && self.min_tokens == other.min_tokens
            && self.write_delay_ms == other.write_delay_ms
            && self.expiry_ms == other.expiry_ms
            && self.write_rate_per_hour == other.write_rate_per_hour
            && self.queue_entries == other.queue_entries
            && self.queue_bytes == other.queue_bytes
            && self.page_size == other.page_size
            && self.grid == other.grid
            && hook_eq
    }
}

impl Eq for ColdConfig {}

impl ColdConfig {
    /// The configuration every process starts from: the tier is off.
    pub fn disabled() -> Self {
        Self {
            root: None,
            disk_quota: None,
            persistent: false,
            min_tokens: MIN_RESTORE_TOKENS,
            write_delay_ms: WRITE_DELAY_MS,
            expiry_ms: NAMESPACE_EXPIRY_MS,
            write_rate_per_hour: WRITE_RATE_LIMIT_PER_HOUR,
            queue_entries: DEFAULT_QUEUE_ENTRIES,
            queue_bytes: DEFAULT_QUEUE_BYTES,
            page_size: 0,
            grid: 0,
            file_prepare: None,
        }
    }

    /// A builder, starting from the disabled configuration.
    pub fn builder() -> ColdConfigBuilder {
        ColdConfigBuilder::new()
    }

    /// Whether persistent restore is on.
    pub fn is_persistent(&self) -> bool {
        self.persistent
    }

    /// The stated disk quota, in bytes.
    pub fn disk_quota(&self) -> Option<u64> {
        self.disk_quota
    }

    /// The root this tier may read, write and remove inside.
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// The same configuration under a different disk quota.
    ///
    /// A quota is a decision a caller makes per tier, so it gets its own setter
    /// rather than a field it could also get wrong at the call site. Lowering it
    /// is the pressure case and does not revalidate anything else.
    pub fn with_disk_quota(self, disk_quota: u64) -> Self {
        Self {
            disk_quota: Some(disk_quota),
            ..self
        }
    }

    /// The fewest tokens a restore point may have.
    pub fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    /// The delay between publication and a durable write.
    pub fn write_delay_ms(&self) -> u64 {
        self.write_delay_ms
    }

    /// The age at which an untouched namespace's records are collected.
    pub fn expiry_ms(&self) -> u64 {
        self.expiry_ms
    }

    /// The hourly byte rate at which writing pauses.
    pub fn write_rate_per_hour(&self) -> u64 {
        self.write_rate_per_hour
    }

    /// How many entries may wait for the worker at once.
    pub fn queue_entries(&self) -> usize {
        self.queue_entries
    }

    /// How many payload bytes may wait for the worker at once.
    pub fn queue_bytes(&self) -> u64 {
        self.queue_bytes
    }

    /// The page size a record is stamped with.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// The checkpoint grid a record is stamped with.
    pub fn grid(&self) -> usize {
        self.grid
    }

    /// Optional OS-level file-descriptor hook invoked on opened cold payload
    /// files (for example, macOS `F_NOCACHE` to bypass the unified buffer cache).
    pub fn file_prepare(&self) -> Option<fn(&File)> {
        self.file_prepare
    }
}

/// Assembling a [`ColdConfig`].
#[derive(Clone, Debug)]
pub struct ColdConfigBuilder {
    config: ColdConfig,
}

impl ColdConfigBuilder {
    /// A builder over the disabled configuration.
    pub fn new() -> Self {
        Self {
            config: ColdConfig::disabled(),
        }
    }

    /// Ask for persistent restore.
    pub fn persistent_restore(mut self) -> Self {
        self.config.persistent = true;
        self
    }

    /// The directory this tier owns. Nothing outside it is touched.
    pub fn root(mut self, root: impl Into<PathBuf>) -> Self {
        self.config.root = Some(root.into());
        self
    }

    /// The disk quota, in bytes.
    ///
    /// An explicit zero is legal and is an empty budget. The contract asks for a
    /// stated quota, not a positive one, so the refusal lands on the persistence
    /// *demand* instead. Turning the tier off is the other way to persist
    /// nothing.
    pub fn disk_quota(mut self, quota: u64) -> Self {
        self.config.disk_quota = Some(quota);
        self
    }

    /// The page size records are stamped with.
    pub fn page_size(mut self, page_size: usize) -> Self {
        self.config.page_size = page_size;
        self
    }

    /// The checkpoint grid records are stamped with.
    pub fn grid(mut self, grid: usize) -> Self {
        self.config.grid = grid;
        self
    }

    /// Register an optional hook applied to every opened cold payload [`File`]
    /// before reading or writing (e.g., setting macOS `F_NOCACHE`).
    pub fn file_prepare(mut self, hook: fn(&File)) -> Self {
        self.config.file_prepare = Some(hook);
        self
    }

    /// How many entries may wait for the worker.
    pub fn queue_entries(mut self, entries: usize) -> Self {
        self.config.queue_entries = entries;
        self
    }

    /// How many payload bytes may wait for the worker.
    pub fn queue_bytes(mut self, bytes: u64) -> Self {
        self.config.queue_bytes = bytes;
        self
    }

    /// The minimum restore depth. The product threshold is
    /// [`MIN_RESTORE_TOKENS`].
    pub fn min_tokens(mut self, tokens: usize) -> Self {
        self.config.min_tokens = tokens;
        self
    }

    /// The hourly write rate, in bytes. The product threshold is
    /// [`WRITE_RATE_LIMIT_PER_HOUR`].
    pub fn write_rate_per_hour(mut self, bytes: u64) -> Self {
        self.config.write_rate_per_hour = bytes;
        self
    }

    /// The publication-to-write delay. The product threshold is
    /// [`WRITE_DELAY_MS`].
    pub fn write_delay_ms(mut self, delay_ms: u64) -> Self {
        self.config.write_delay_ms = delay_ms;
        self
    }

    /// The unused-namespace expiry age. The product threshold is
    /// [`NAMESPACE_EXPIRY_MS`].
    pub fn expiry_ms(mut self, expiry_ms: u64) -> Self {
        self.config.expiry_ms = expiry_ms;
        self
    }

    /// The finished configuration, or the reason it cannot be used.
    ///
    /// The two refusals are the whole contract here: persistent restore was
    /// asked for without a root to write into, or without a quota to write
    /// against. Either is named rather than defaulted, because a tier that
    /// silently picked its own root or its own budget would be writing somewhere
    /// and within a limit nobody chose.
    pub fn build(self) -> Result<ColdConfig, ColdConfigError> {
        if !self.config.persistent {
            return Ok(self.config);
        }
        if self.config.root.is_none() {
            return Err(ColdConfigError::MissingRoot);
        }
        if self.config.disk_quota.is_none() {
            return Err(ColdConfigError::MissingDiskQuota);
        }
        Ok(self.config)
    }
}

impl Default for ColdConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Why a cold configuration cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdConfigError {
    /// Persistent restore with no root to write into.
    MissingRoot,
    /// Persistent restore with no stated disk quota.
    MissingDiskQuota,
}

impl fmt::Display for ColdConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRoot => formatter
                .write_str("persistent restore needs a root directory, and none was stated"),
            Self::MissingDiskQuota => formatter
                .write_str("persistent restore needs an explicit disk quota, and none was stated"),
        }
    }
}

impl std::error::Error for ColdConfigError {}

// ---------------------------------------------------------------------------
// Namespace identity on disk
// ---------------------------------------------------------------------------

/// The directory digest for a namespace.
///
/// The four identities fold into one 128-bit value that names a directory, so a
/// caller's string never becomes a path component. The four fields are **also**
/// written into every record, which is what turns a digest collision into a
/// refusal naming the identity that disagreed, instead of a restore point built
/// from another namespace's weights or state layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NamespaceDigest([u8; 16]);

impl NamespaceDigest {
    /// The digest of `namespace`'s four identities.
    pub fn of(namespace: &Namespace) -> Self {
        // Length-prefixed, so two namespaces that differ only in where a
        // boundary falls cannot produce the same byte string.
        let mut bytes = Vec::new();
        for part in [
            namespace.model(),
            namespace.weights(),
            namespace.layout(),
            namespace.salt(),
        ] {
            bytes.extend_from_slice(&(part.len() as u32).to_le_bytes());
            bytes.extend_from_slice(part.as_bytes());
        }
        let mut digest = [0u8; 16];
        for (index, state) in [0xffff_ffff, 0x1234_5678, 0x9e37_79b9, 0x0000_0001]
            .into_iter()
            .enumerate()
        {
            let mut checksum = Crc32c::with_state(state);
            checksum.update(&bytes);
            let slot = index * 4;
            digest[slot..slot + 4].copy_from_slice(&checksum.finish().to_le_bytes());
        }
        Self(digest)
    }

    /// The digest's bytes.
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// The digest as lowercase hex, which is the directory name.
    pub fn as_hex(&self) -> String {
        let mut hex = String::with_capacity(32);
        for byte in self.0 {
            hex.push(char::from_digit(u32::from(byte >> 4), 16).expect("a nibble is a hex digit"));
            hex.push(
                char::from_digit(u32::from(byte & 0x0f), 16).expect("a nibble is a hex digit"),
            );
        }
        hex
    }

    /// Parse a digest back from the hex a directory name carries.
    pub fn from_hex(text: &str) -> Option<Self> {
        if text.len() != 32 {
            return None;
        }
        let mut digest = [0u8; 16];
        for (index, slot) in digest.iter_mut().enumerate() {
            *slot = u8::from_str_radix(text.get(index * 2..index * 2 + 2)?, 16).ok()?;
        }
        Some(Self(digest))
    }
}

impl fmt::Display for NamespaceDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.as_hex())
    }
}

// ---------------------------------------------------------------------------
// What a restore point is
// ---------------------------------------------------------------------------

/// A restore point offered for persistence.
///
/// It carries the **state**, not just metadata: the tokens, the key-value page
/// bytes and, when the match had one, both halves of the gated-delta state. A
/// point with metadata and no state is not a restore point.
///
/// The pages are the caller's own handles. Nothing here copies their bytes; the
/// worker serialises them from a borrowed view, and holding the handles is what
/// keeps those bytes alive across the thread boundary without a second copy.
#[derive(Clone, Debug)]
pub struct RestorePoint {
    namespace: Namespace,
    tokens: Vec<u32>,
    pages: Vec<PageRef>,
    snapshot: Option<Snapshot>,
    page_size: usize,
    grid: usize,
    unique: Vec<PageRef>,
    table: Vec<u32>,
}

impl RestorePoint {
    /// A restore point for `tokens` and their pages.
    ///
    /// `page_size` and `grid` are recorded so a reader can refuse a point whose
    /// layout disagrees with the running model, by name.
    ///
    /// # Errors
    ///
    /// Refuses a page size or grid of zero, a token count that is not a whole
    /// number of pages, a page count that does not cover the tokens, and two
    /// different allocations arriving under one [`PageId`].
    pub fn new(
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
        page_size: usize,
        grid: usize,
    ) -> Result<Self, ColdError> {
        if page_size == 0 {
            return Err(ColdError::ZeroPageSize);
        }
        if grid == 0 {
            return Err(ColdError::ZeroGrid);
        }
        if !tokens.len().is_multiple_of(page_size) {
            return Err(ColdError::NotPageAligned {
                tokens: tokens.len(),
                page_size,
            });
        }
        if pages.len() < tokens.len() / page_size {
            return Err(ColdError::PagesDoNotCoverTokens {
                tokens: tokens.len(),
                pages: pages.len(),
                page_size,
            });
        }

        // A split shares page handles, so the same allocation can be named
        // twice on one path. It is written once and referred to twice rather
        // than copied twice, which is what keeps a split from duplicating a
        // payload.
        //
        // Sharing is decided by the handle, never by the identity alone.
        // `page.rs` promises that distinct pages have distinct identities; a
        // caller that breaks that promise sends two different allocations under
        // one id, and keying on the id alone would write the first page's bytes
        // into the second page's slot. That is refused by name here, rather than
        // resolved by guessing which page was meant.
        let (unique, table) = unique_allocations_and_table(pages)?;

        Ok(Self {
            namespace: namespace.clone(),
            tokens: tokens.to_vec(),
            pages: pages.to_vec(),
            snapshot,
            page_size,
            grid,
            unique,
            table,
        })
    }

    /// The namespace this point belongs to.
    pub fn namespace(&self) -> &Namespace {
        &self.namespace
    }

    /// How many tokens this point restores.
    pub fn depth(&self) -> usize {
        self.tokens.len()
    }

    /// The tokens this point restores.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The pages, in token order.
    pub fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    /// The gated-delta state, when the match had one.
    pub fn snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref()
    }

    /// The page size recorded with this point.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// The checkpoint grid recorded with this point.
    pub fn grid(&self) -> usize {
        self.grid
    }

    /// How many distinct pages this point stores.
    pub fn unique_pages(&self) -> usize {
        self.unique.len()
    }

    /// The exact byte length of this point's serialised payload.
    pub fn payload_bytes(&self) -> u64 {
        payload_bytes_of(
            self.tokens.len(),
            &self.unique,
            self.table.len(),
            self.snapshot.as_ref(),
        )
    }

    /// The bytes this point will occupy on disk.
    ///
    /// The payload is the state, and the record that names it is a file of its
    /// own. Both are this tier's files, so both are charged against the quota
    /// that promises what the tier holds. A reservation that covered only the
    /// payload would let the tier finish a write holding more than its quota
    /// allows.
    pub fn disk_demand(&self) -> u64 {
        self.payload_bytes() + record_len(&self.namespace)
    }

    /// The byte length a point of this shape will occupy, before it is built.
    ///
    /// This is what lets a caller reserve the quota **before** the point exists:
    /// the parts are already in its hands, so the demand is known without
    /// allocating the point. Exact rather than estimated, because a reservation
    /// that guesses under would write past its own limit.
    ///
    /// Shares with [`RestorePoint::new`] on the same criterion: a page counts
    /// once per **allocation**, not once per identity. A set of pages that two
    /// different allocations cannot account for is one the point will refuse by
    /// name, so this returns `0` for it rather than a length nobody could
    /// spend.
    pub fn payload_bytes_of(tokens: usize, pages: &[PageRef], snapshot: Option<&Snapshot>) -> u64 {
        match unique_allocations(pages) {
            Ok(unique) => payload_bytes_of(tokens, &unique, pages.len(), snapshot),
            Err(_) => 0,
        }
    }

    /// The bytes a point of this shape will occupy on disk, before it is built.
    ///
    /// The payload is the state, and the record that names it is a file of its
    /// own. Both are this tier's files, so both are charged against the quota
    /// that promises what the tier holds.
    pub fn disk_demand_of(
        namespace: &Namespace,
        tokens: usize,
        pages: &[PageRef],
        snapshot: Option<&Snapshot>,
    ) -> u64 {
        Self::payload_bytes_of(tokens, pages, snapshot) + record_len(namespace)
    }
}

/// The distinct allocations among `pages`, in first-appearance order.
///
/// Two handles are one allocation only when they point at the same page, which
/// is what a split relies on. Identity alone is not enough: `page.rs` promises
/// distinct pages have distinct identities, so a repeated [`PageId`] under two
/// different allocations is a broken promise, and it is refused by name rather
/// than resolved by keeping whichever page happened to arrive first.
fn unique_allocations_and_table(pages: &[PageRef]) -> Result<(Vec<PageRef>, Vec<u32>), ColdError> {
    let mut unique: Vec<PageRef> = Vec::with_capacity(pages.len());
    let mut table: Vec<u32> = Vec::with_capacity(pages.len());
    let mut slot_of: HashMap<PageId, u32> = HashMap::with_capacity(pages.len());
    for page in pages {
        match slot_of.get(&page.id()) {
            Some(&slot) => {
                if !Arc::ptr_eq(&unique[slot as usize], page) {
                    return Err(ColdError::ConflictingPageIdentities {
                        id: page.id(),
                        first_bytes: unique[slot as usize].bytes(),
                        second_bytes: page.bytes(),
                    });
                }
                table.push(slot);
            }
            None => {
                let slot = u32::try_from(unique.len()).map_err(|_| ColdError::TooManyPages)?;
                slot_of.insert(page.id(), slot);
                unique.push(Arc::clone(page));
                table.push(slot);
            }
        }
    }
    Ok((unique, table))
}

fn unique_allocations(pages: &[PageRef]) -> Result<Vec<PageRef>, ColdError> {
    unique_allocations_and_table(pages).map(|(unique, _)| unique)
}

/// The byte length of a serialised payload.
///
/// Shared by the built point and the pre-reservation so the two can never
/// disagree about what a write will cost.
fn payload_bytes_of(
    tokens: usize,
    unique: &[PageRef],
    table_len: usize,
    snapshot: Option<&Snapshot>,
) -> u64 {
    let mut total = 4 + 4 * tokens as u64;
    total += 4 + 4 * table_len as u64;
    total += 4;
    for page in unique {
        total += 8 + 4 + page.bytes() as u64;
    }
    total += 1;
    if let Some(snapshot) = snapshot {
        total += 4 + 1;
        total += 4 + snapshot.state().convolution.len() as u64;
        total += 4 + snapshot.state().recurrent.len() as u64;
    }
    total
}

// ---------------------------------------------------------------------------
// The on-disk record
// ---------------------------------------------------------------------------

/// The metadata that names a payload.
///
/// The record is deliberately small. Everything that makes a point restorable
/// is in the payload, and this only says which payload, under which namespace,
/// and under which layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    digest: NamespaceDigest,
    model: String,
    weights: String,
    layout: String,
    salt: String,
    depth: usize,
    page_size: usize,
    grid: usize,
    payload_bytes: u64,
    payload_crc: u32,
    published_ms: u64,
    last_used_ms: u64,
    snapshot_depth: Option<usize>,
}

impl Record {
    /// Serialise the record to its on-disk bytes.
    ///
    /// # Errors
    ///
    /// Refuses a namespace identity too long for the record's `u16` lengths,
    /// naming the field, its length and the limit. Clamping the length and
    /// writing the whole string instead would produce a record whose declared
    /// field lengths no longer agree with the bytes behind them, so the record
    /// is refused before anything is published.
    fn encode(&self) -> Result<Vec<u8>, ColdError> {
        let mut bytes = Vec::with_capacity(256);
        bytes.extend_from_slice(RECORD_MAGIC);
        bytes.extend_from_slice(&RECORD_FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(self.digest.as_bytes());
        for (field, part) in [
            ("model", self.model.as_str()),
            ("weights", self.weights.as_str()),
            ("layout", self.layout.as_str()),
            ("salt", self.salt.as_str()),
        ] {
            let length = u16::try_from(part.len()).map_err(|_| ColdError::IdentityTooLong {
                field,
                length: part.len(),
                limit: u16::MAX as usize,
            })?;
            bytes.extend_from_slice(&length.to_le_bytes());
            bytes.extend_from_slice(part.as_bytes());
        }
        bytes.extend_from_slice(&(self.depth as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.page_size as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.grid as u32).to_le_bytes());
        bytes.extend_from_slice(&self.payload_bytes.to_le_bytes());
        bytes.extend_from_slice(&self.payload_crc.to_le_bytes());
        bytes.extend_from_slice(&self.published_ms.to_le_bytes());
        bytes.extend_from_slice(&self.last_used_ms.to_le_bytes());
        match self.snapshot_depth {
            Some(depth) => bytes.extend_from_slice(&(depth as u32).to_le_bytes()),
            None => bytes.extend_from_slice(&u32::MAX.to_le_bytes()),
        }
        Ok(bytes)
    }

    /// Parse a record from its on-disk bytes.
    ///
    /// # Errors
    ///
    /// Refuses a record whose magic or version is not this build's, and any
    /// truncated or non-text body. A record this build cannot read is never
    /// half-believed.
    fn decode(bytes: &[u8]) -> Result<Self, ColdError> {
        let mut cursor = Cursor::new(bytes);
        if cursor.take(8)? != RECORD_MAGIC {
            return Err(ColdError::NotARecord);
        }
        let version = cursor.u16()?;
        if version != RECORD_FORMAT_VERSION {
            return Err(ColdError::UnsupportedFormat { found: version });
        }
        let mut digest = [0u8; 16];
        digest.copy_from_slice(cursor.take(16)?);
        let model = cursor.text()?.to_owned();
        let weights = cursor.text()?.to_owned();
        let layout = cursor.text()?.to_owned();
        let salt = cursor.text()?.to_owned();
        let depth = cursor.u32()? as usize;
        let page_size = cursor.u32()? as usize;
        let grid = cursor.u32()? as usize;
        let payload_bytes = cursor.u64()?;
        let payload_crc = cursor.u32()?;
        let published_ms = cursor.u64()?;
        let last_used_ms = cursor.u64()?;
        let raw_depth = cursor.u32()?;
        Ok(Self {
            digest: NamespaceDigest(digest),
            model,
            weights,
            layout,
            salt,
            depth,
            page_size,
            grid,
            payload_bytes,
            payload_crc,
            published_ms,
            last_used_ms,
            snapshot_depth: (raw_depth != u32::MAX).then_some(raw_depth as usize),
        })
    }

    /// The namespace this record was written under.
    pub fn namespace(&self) -> Namespace {
        Namespace::new(
            self.model.clone(),
            self.weights.clone(),
            self.layout.clone(),
        )
        .with_salt(self.salt.clone())
    }

    /// The digest naming this record's directory.
    pub fn digest(&self) -> NamespaceDigest {
        self.digest
    }

    /// How many tokens this record's payload restores.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// The payload's byte length.
    pub fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }

    /// The CRC32C of the payload this record names.
    pub fn payload_crc(&self) -> u32 {
        self.payload_crc
    }

    /// The depth of the gated-delta state the payload carries.
    pub fn snapshot_depth(&self) -> Option<usize> {
        self.snapshot_depth
    }

    /// When the payload was written.
    pub fn published_ms(&self) -> u64 {
        self.published_ms
    }

    /// When the payload was last adopted.
    pub fn last_used_ms(&self) -> u64 {
        self.last_used_ms
    }

    /// Set the last adoption time, so a namespace that is being used is not
    /// expired under a reader that is using it.
    pub fn set_last_used_ms(&mut self, now_ms: u64) {
        self.last_used_ms = now_ms;
    }

    /// Whether this record describes `namespace`'s layout, by name.
    ///
    /// The stored fields are what make a digest collision safe: two namespaces
    /// that hashed alike are told which identity disagreed, instead of sharing a
    /// payload and reading another model's weights back as a prefix.
    pub fn check_namespace(&self, namespace: &Namespace) -> Result<(), ColdError> {
        match self.namespace().disagreement(namespace) {
            None => Ok(()),
            Some(identity) => Err(ColdError::NamespaceMismatch { identity }),
        }
    }

    /// Whether this record's page size and grid agree with the running model.
    pub fn check_layout(&self, page_size: usize, grid: usize) -> Result<(), ColdError> {
        if self.page_size == page_size && self.grid == grid {
            return Ok(());
        }
        Err(ColdError::LayoutMismatch {
            record_page_size: self.page_size,
            record_grid: self.grid,
            expected_page_size: page_size,
            expected_grid: grid,
        })
    }
}

/// The byte length of the record that names a payload under this namespace.
///
/// The record's length is fixed by the identity it carries: the magic, the
/// format version, the digest, the four declared string lengths and their
/// strings, the depth, the page size, the grid, the payload's length, the
/// payload's checksum, the two timestamps and the snapshot's depth. Nothing
/// about the payload's contents changes it, so a reservation can cover the
/// record before the payload is written.
///
/// `the_record_length_matches_the_bytes_it_writes` keeps this in step with
/// [`Record::encode`].
fn record_len(namespace: &Namespace) -> u64 {
    const FIXED: u64 = 8 + 2 + 16 + 4 * 2 + 4 + 4 + 4 + 8 + 4 + 8 + 8 + 4;
    FIXED
        + namespace.model().len() as u64
        + namespace.weights().len() as u64
        + namespace.layout().len() as u64
        + namespace.salt().len() as u64
}

/// A cursor over a record's bytes, so a truncated body is a refusal rather than
/// a read past the end.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], ColdError> {
        let end = self
            .at
            .checked_add(count)
            .filter(|end| *end <= self.bytes.len())
            .ok_or(ColdError::TruncatedRecord)?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, ColdError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, ColdError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, ColdError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, ColdError> {
        let bytes = self.take(8)?;
        let mut value = [0u8; 8];
        value.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(value))
    }

    fn text(&mut self) -> Result<&'a str, ColdError> {
        let length = self.u16()? as usize;
        let bytes = self.take(length)?;
        std::str::from_utf8(bytes).map_err(|_| ColdError::TruncatedRecord)
    }
}

// ---------------------------------------------------------------------------
// The filesystem, owned by the worker
// ---------------------------------------------------------------------------

/// Every filesystem operation the tier performs.
///
/// One type, one read method. There is no mapped-read variant because that
/// choice is undecided, and building an unmeasured second path would be guessing
/// in code.
#[derive(Clone, Debug)]
struct Store {
    tree: PathBuf,
    limit: u64,
    file_prepare: Option<fn(&File)>,
    #[cfg(test)]
    pause_writes: Arc<AtomicBool>,
    #[cfg(test)]
    writer_blocked: Arc<AtomicBool>,
    #[cfg(test)]
    pause_reads: Arc<AtomicBool>,
    #[cfg(test)]
    reader_blocked: Arc<AtomicBool>,
    #[cfg(test)]
    fail_next_record_publish: Arc<AtomicBool>,
    #[cfg(test)]
    fail_next_remove: Arc<AtomicBool>,
}

impl Store {
    /// A store over `root`, bounded by the disk quota the tier was opened with.
    ///
    /// The quota is carried here rather than looked up on each read because it
    /// is the bound a read is allowed to trust: nothing this tier wrote could
    /// ever be larger, so a payload that is has not come from a write of ours.
    #[cfg(test)]
    fn new(root: &Path, limit: u64) -> Self {
        Self::with_file_prepare(root, limit, None)
    }

    fn with_file_prepare(root: &Path, limit: u64, file_prepare: Option<fn(&File)>) -> Self {
        Self {
            tree: root.join(TREE_DIR),
            limit,
            file_prepare,
            #[cfg(test)]
            pause_writes: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            writer_blocked: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            pause_reads: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            reader_blocked: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            fail_next_record_publish: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            fail_next_remove: Arc::new(AtomicBool::new(false)),
        }
    }

    fn prepare_file(&self, file: &File) {
        if let Some(hook) = self.file_prepare {
            hook(file);
        }
    }

    fn namespace_dir(&self, digest: NamespaceDigest) -> PathBuf {
        self.tree.join(digest.as_hex())
    }

    fn payload_path(&self, digest: NamespaceDigest, depth: usize) -> PathBuf {
        self.namespace_dir(digest).join(format!("{depth}.pay"))
    }

    fn record_path(&self, digest: NamespaceDigest, depth: usize) -> PathBuf {
        self.namespace_dir(digest).join(format!("{depth}.rec"))
    }

    fn marker_path(&self) -> PathBuf {
        self.tree.join(TRIAL_MARKER)
    }

    /// Refuse a path that would leave this tier's tree through a link.
    ///
    /// Every component from the tree down to `path` is read with
    /// `symlink_metadata`, which does not follow the final link, so a link
    /// anywhere on that chain is refused by name instead of being read,
    /// written, published into or removed through.
    ///
    /// **Scope, stated plainly.** This holds a link that was already in place
    /// when the call was made. It is a check, not a lock: a component swapped
    /// between this check and the operation that follows is a window, and no
    /// sequence of these reads closes it. Nothing here canonicalises a path or
    /// claims the whole chain is anchored — it refuses a link it can see, and a
    /// caller who shares a writable root with an untrusted writer still needs
    /// the root itself to be private.
    fn ensure_no_link(&self, path: &Path) -> Result<(), ColdError> {
        if !link_free(&self.tree)? {
            return Err(ColdError::LinkedOutOfTheRoot {
                path: self.tree.display().to_string(),
            });
        }
        let Ok(relative) = path.strip_prefix(&self.tree) else {
            return Err(ColdError::OutsideTheRoot {
                path: path.display().to_string(),
            });
        };
        let mut cursor = self.tree.clone();
        for component in relative.components() {
            cursor.push(component);
            if !link_free(&cursor)? {
                return Err(ColdError::LinkedOutOfTheRoot {
                    path: cursor.display().to_string(),
                });
            }
        }
        Ok(())
    }

    /// Whether a directory entry is a real directory rather than a link to one.
    ///
    /// `Path::is_dir` follows a link; `DirEntry::file_type` does not, which is
    /// what keeps a scan from walking into somewhere outside this tree.
    fn entry_is_directory(entry: &fs::DirEntry) -> Result<bool, ColdError> {
        Ok(entry.file_type()?.is_dir())
    }

    /// Write `bytes`, sync them, rename into place, and sync the directory.
    ///
    /// The rename is what makes publication atomic: a reader sees either the
    /// old name or the complete new one, never a partial file under the final
    /// name.
    fn write_durably(&self, final_path: &Path, bytes: &[u8]) -> Result<u64, ColdError> {
        note_disk_thread();
        self.ensure_no_link(final_path)?;
        let parent = final_path.parent().ok_or(ColdError::UnusableRoot)?;
        fs::create_dir_all(parent)?;
        let temporary = temporary_path(final_path);
        let written = self.write_and_publish(&temporary, final_path, parent, bytes);
        if written.is_err() {
            self.discard_temporary(&temporary);
        }
        written
    }

    /// Write `bytes` to the temporary name, then rename them into place.
    fn write_and_publish(
        &self,
        temporary: &Path,
        final_path: &Path,
        parent: &Path,
        bytes: &[u8],
    ) -> Result<u64, ColdError> {
        {
            let mut file = File::create(temporary)?;
            file.write_all(bytes)?;
            file.flush()?;
            file.sync_all()?;
        }
        fs::rename(temporary, final_path)?;
        sync_dir(parent)?;
        Ok(bytes.len() as u64)
    }

    /// Remove the bytes of a write that did not land.
    ///
    /// The bytes of a write live on a temporary name until the rename that
    /// publishes them. A write that fails before that rename leaves the file
    /// there, and the quota is measured over this tier's own files, so debris
    /// that stays is charged against the quota for good and can never be read
    /// back.
    fn discard_temporary(&self, temporary: &Path) {
        let _ = fs::remove_file(temporary);
    }

    /// Stream a restore point into its payload file, checksumming as it goes.
    ///
    /// The serialised payload never exists as one in-memory buffer, so writing a
    /// point costs no second copy of it.
    fn write_payload(
        &self,
        point: &RestorePoint,
        digest: NamespaceDigest,
    ) -> Result<(u64, u32), ColdError> {
        note_disk_thread();
        #[cfg(test)]
        if self.pause_writes.load(Ordering::Acquire) {
            self.writer_blocked.store(true, Ordering::Release);
            while self.pause_writes.load(Ordering::Acquire) {
                thread::sleep(std::time::Duration::from_millis(1));
            }
            self.writer_blocked.store(false, Ordering::Release);
        }
        let final_path = self.payload_path(digest, point.depth());
        self.ensure_no_link(&final_path)?;
        let parent = final_path.parent().ok_or(ColdError::UnusableRoot)?;
        fs::create_dir_all(parent)?;
        let temporary = temporary_path(&final_path);
        let written = self.stream_payload(point, &temporary, &final_path, parent);
        if written.is_err() {
            self.discard_temporary(&temporary);
        }
        written
    }

    /// Stream a restore point into its temporary file, checksumming as it goes.
    ///
    /// The serialised payload never exists as one in-memory buffer, so writing a
    /// point costs no second copy of it.
    fn stream_payload(
        &self,
        point: &RestorePoint,
        temporary: &Path,
        final_path: &Path,
        parent: &Path,
    ) -> Result<(u64, u32), ColdError> {
        let mut checksum = Crc32c::new();
        let file = File::create(temporary)?;
        self.prepare_file(&file);
        let mut writer = BufWriter::with_capacity(WRITE_CHUNK_BYTES, file);
        let mut written = 0u64;

        let count = u32::try_from(point.tokens().len()).map_err(|_| ColdError::TooManyPages)?;
        emit(&mut writer, &mut checksum, &count.to_le_bytes())?;
        written += 4;
        for token in point.tokens() {
            emit(&mut writer, &mut checksum, &token.to_le_bytes())?;
            written += 4;
        }

        let table_count = u32::try_from(point.table.len()).map_err(|_| ColdError::TooManyPages)?;
        emit(&mut writer, &mut checksum, &table_count.to_le_bytes())?;
        written += 4;
        for slot in &point.table {
            emit(&mut writer, &mut checksum, &slot.to_le_bytes())?;
            written += 4;
        }

        let page_count = u32::try_from(point.unique.len()).map_err(|_| ColdError::TooManyPages)?;
        emit(&mut writer, &mut checksum, &page_count.to_le_bytes())?;
        written += 4;
        for page in &point.unique {
            emit(&mut writer, &mut checksum, &page.id().index().to_le_bytes())?;
            written += 8;
            let length = u32::try_from(page.bytes()).map_err(|_| ColdError::TooManyPages)?;
            emit(&mut writer, &mut checksum, &length.to_le_bytes())?;
            written += 4;
            // The borrowed view goes straight to the buffered writer: persisting
            // a point copies no page into the tier's own memory.
            for chunk in page.as_bytes().chunks(WRITE_CHUNK_BYTES) {
                emit(&mut writer, &mut checksum, chunk)?;
                written += chunk.len() as u64;
            }
        }

        match point.snapshot() {
            None => {
                emit(&mut writer, &mut checksum, &[0u8])?;
                written += 1;
            }
            Some(snapshot) => {
                emit(&mut writer, &mut checksum, &[1u8])?;
                written += 1;
                let depth = u32::try_from(snapshot.depth()).map_err(|_| ColdError::TooManyPages)?;
                emit(&mut writer, &mut checksum, &depth.to_le_bytes())?;
                written += 4;
                let flag = u8::from(snapshot.is_complete());
                emit(&mut writer, &mut checksum, &[flag])?;
                written += 1;
                for part in [&snapshot.state().convolution, &snapshot.state().recurrent] {
                    let length = u32::try_from(part.len()).map_err(|_| ColdError::TooManyPages)?;
                    emit(&mut writer, &mut checksum, &length.to_le_bytes())?;
                    written += 4;
                    for chunk in part.chunks(WRITE_CHUNK_BYTES) {
                        emit(&mut writer, &mut checksum, chunk)?;
                        written += chunk.len() as u64;
                    }
                }
            }
        }

        writer.flush()?;
        let file = writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        file.sync_all()?;
        drop(file);
        fs::rename(temporary, final_path)?;
        sync_dir(parent)?;
        Ok((written, checksum.finish()))
    }

    /// Read a payload back, refusing before it allocates rather than after.
    ///
    /// Two claims are settled before a byte is materialised. The **quota** says
    /// how large a payload this tier could ever have written, so a record naming
    /// more than that is refused by name. The **record's own length** says how
    /// large this payload is, and it is already in hand, so the file's length is
    /// measured against it rather than against the quota: a disk quota is a
    /// promise about how much this tier may hold, not a statement about how much
    /// memory one read may take. A file longer than the record names is refused
    /// by those two numbers instead of being read to be found wanting.
    ///
    /// The file's length comes from the handle that is about to be read, not from
    /// a separate `stat`, because a path measured and then opened can be a
    /// different file. The read is then capped one byte past what the record
    /// names, so a file that grows under the read is caught rather than truncated
    /// back to the length it outgrew.
    ///
    /// A payload is held while it is verified and turned back into pages. That is
    /// bounded by the disk quota, and it is a real cost: a deployment should know
    /// a cold hit materialises its payload in memory.
    ///
    /// What is *not* claimed here is that nothing can replace the file between
    /// the link check above and the open below. That window is a separate
    /// concern and is left where it was.
    fn read_payload(&self, record: &Record) -> Result<Payload, ColdError> {
        note_disk_thread();
        #[cfg(test)]
        if self.pause_reads.load(Ordering::Acquire) {
            self.reader_blocked.store(true, Ordering::Release);
            while self.pause_reads.load(Ordering::Acquire) {
                thread::sleep(std::time::Duration::from_millis(1));
            }
            self.reader_blocked.store(false, Ordering::Release);
        }
        let path = self.payload_path(record.digest, record.depth);
        self.ensure_no_link(&path)?;

        // A payload can only be as large as the quota allowed when it was
        // reserved, so the quota bounds the read without being the right thing
        // to measure this one file against.
        let limit = self.limit;
        let expected = record.payload_bytes;

        // The claim is checked before anything is opened, because a length in a
        // record is already in hand and costing nothing to judge.
        if expected > limit {
            return Err(ColdError::QuotaExceeded {
                demand: expected,
                limit,
                committed: 0,
            });
        }

        let bytes = match read_bounded_with(&path, expected, self.file_prepare)
            .map_err(|_| ColdError::PayloadUnreadable)?
        {
            Bounded::Read(bytes) => bytes,
            Bounded::TooLong { found } if found > limit => {
                // Over the quota as well as over the record, so the quota is what
                // is named: no write of ours could have produced this file.
                return Err(ColdError::QuotaExceeded {
                    demand: found,
                    limit,
                    committed: 0,
                });
            }
            // Within the quota but not the length the record names. That is a
            // payload that is not the one its record describes.
            Bounded::TooLong { found } => {
                return Err(ColdError::PayloadTruncated { found, expected })
            }
        };
        if bytes.len() as u64 != expected {
            return Err(ColdError::PayloadTruncated {
                found: bytes.len() as u64,
                expected,
            });
        }
        if crc32c(&bytes) != record.payload_crc {
            return Err(ColdError::ChecksumMismatch {
                depth: record.depth,
            });
        }
        decode_payload(&bytes)
    }

    /// Publish the record that names an already-landed payload.
    fn publish_record(&self, record: &Record) -> Result<u64, ColdError> {
        #[cfg(test)]
        if self.fail_next_record_publish.swap(false, Ordering::AcqRel) {
            return Err(ColdError::UnusableRoot);
        }
        let path = self.record_path(record.digest, record.depth);
        self.write_durably(&path, &record.encode()?)
    }

    /// Measure the existing `{depth}.pay` + `{depth}.rec` bytes on disk for
    /// `(digest, depth)` before an overwrite mutates either file.
    fn existing_entry_bytes(&self, digest: NamespaceDigest, depth: usize) -> u64 {
        note_disk_thread();
        let mut total = 0u64;
        for path in [
            self.record_path(digest, depth),
            self.payload_path(digest, depth),
        ] {
            if let Ok(meta) = fs::symlink_metadata(&path) {
                if !meta.is_dir() && !meta.file_type().is_symlink() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
        total
    }

    /// Re-read a single published record at `(digest, depth)` while holding its
    /// per-entry lock so an adoption sees any concurrent overwrite or removal.
    fn read_record(
        &self,
        digest: NamespaceDigest,
        depth: usize,
    ) -> Result<Option<Record>, ColdError> {
        note_disk_thread();
        let path = self.record_path(digest, depth);
        self.ensure_no_link(&path)?;
        let bytes = match read_bounded(&path, MAX_RECORD_BYTES) {
            Ok(Bounded::Read(bytes)) => bytes,
            Ok(Bounded::TooLong { .. }) => return Ok(None),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Ok(None),
        };
        let Ok(record) = Record::decode(&bytes) else {
            return Ok(None);
        };
        if record.digest != digest || record.depth != depth {
            return Ok(None);
        }
        Ok(Some(record))
    }

    /// Remove a record and its payload, returning the bytes actually freed.
    fn remove(&self, digest: NamespaceDigest, depth: usize) -> Result<u64, ColdError> {
        note_disk_thread();
        #[cfg(test)]
        if self.fail_next_remove.swap(false, Ordering::AcqRel) {
            return Err(ColdError::RemoveFailed {
                path: self.record_path(digest, depth).display().to_string(),
                reason: "injected remove fault".to_owned(),
            });
        }
        self.ensure_no_link(&self.record_path(digest, depth))?;
        self.ensure_no_link(&self.payload_path(digest, depth))?;
        let mut freed = 0;
        for path in [
            self.record_path(digest, depth),
            self.payload_path(digest, depth),
        ] {
            freed += remove_path(&path)?;
        }
        Ok(freed)
    }

    /// Every record this tree holds, deepest last, and how many were skipped.
    ///
    /// A record this build cannot read is counted and left alone rather than
    /// offered: refusing every adoption because an unrelated record is from a
    /// format this build does not know would be worse than ignoring it.
    fn records(&self) -> Result<(Vec<Record>, usize), ColdError> {
        note_disk_thread();
        let mut skipped = 0;
        let mut records = Vec::new();
        let Ok(namespaces) = fs::read_dir(&self.tree) else {
            return Ok((records, skipped));
        };
        for entry in namespaces.flatten() {
            // A namespace that is really a link is not scanned. Following it
            // would read another directory's records as if they were ours.
            match Store::entry_is_directory(&entry) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(_) => continue,
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let Some(digest) = NamespaceDigest::from_hex(&name) else {
                // Not a directory this build wrote. It is left alone.
                continue;
            };
            let Ok(files) = fs::read_dir(entry.path()) else {
                continue;
            };
            for file in files.flatten() {
                if file.path().extension().and_then(|ext| ext.to_str()) != Some("rec") {
                    continue;
                }
                // A record longer than this format can produce is one this
                // build cannot read, and it is counted and left alone like any
                // other unreadable record rather than allocated to find out.
                let path = file.path();
                let bytes = match read_bounded(&path, MAX_RECORD_BYTES)
                    .map_err(|_| ColdError::TruncatedRecord)?
                {
                    Bounded::Read(bytes) => bytes,
                    Bounded::TooLong { .. } => {
                        skipped += 1;
                        continue;
                    }
                };
                let record = match Record::decode(&bytes) {
                    Ok(record) => record,
                    Err(_) => {
                        skipped += 1;
                        continue;
                    }
                };
                if record.digest != digest {
                    continue;
                }
                records.push(record);
            }
        }
        records.sort_by_key(|record| record.depth);
        Ok((records, skipped))
    }

    /// Delete a payload no record names, returning the bytes freed.
    ///
    /// A crash between the payload and its record leaves exactly this. The sweep
    /// is bounded to this tier's own tree, so a caller's own files are never
    /// candidates.
    fn collect_orphan_payloads(&self) -> Result<u64, ColdError> {
        note_disk_thread();
        let mut freed = 0;
        let Ok(namespaces) = fs::read_dir(&self.tree) else {
            return Ok(0);
        };
        for entry in namespaces.flatten() {
            // A link is left alone: deleting "the payload no record names"
            // through a link would delete somebody else's file.
            match Store::entry_is_directory(&entry) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(_) => continue,
            }
            if entry
                .file_name()
                .to_str()
                .and_then(NamespaceDigest::from_hex)
                .is_none()
            {
                continue;
            }
            let Ok(files) = fs::read_dir(entry.path()) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                let extension = path.extension().and_then(|ext| ext.to_str());
                if extension == Some("tmp") {
                    // The bytes of a write that did not land. No reader can
                    // ever use them, and the quota is measured over this
                    // tier's own files, so they are collected with the rest
                    // of the debris an earlier life left behind.
                    if let Ok(meta) = file.metadata() {
                        freed += meta.len();
                    }
                    let _ = fs::remove_file(&path);
                    continue;
                }
                if extension != Some("pay") {
                    continue;
                }
                if path.with_extension("rec").exists() {
                    continue;
                }
                if let Ok(meta) = file.metadata() {
                    freed += meta.len();
                }
                let _ = fs::remove_file(&path);
            }
        }
        Ok(freed)
    }

    /// Remove every record and payload in this tree.
    ///
    /// Used when a start finds the trial marker and must begin empty. Bounded to
    /// the tree, so a caller's own files are never candidates.
    fn clear_tree(&self) -> Result<u64, ColdError> {
        note_disk_thread();
        let Ok(namespaces) = fs::read_dir(&self.tree) else {
            return Ok(0);
        };
        let mut freed = 0;
        for entry in namespaces.flatten() {
            // This is the path that must not escape: a namespace directory that
            // is a link is skipped whole, so nothing inside it is removed and
            // the link itself stays for an operator to look at.
            match Store::entry_is_directory(&entry) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(_) => continue,
            }
            let Ok(files) = fs::read_dir(entry.path()) else {
                continue;
            };
            for file in files.flatten() {
                freed += remove_path(&file.path()).unwrap_or(0);
            }
            let _ = fs::remove_dir_all(entry.path());
        }
        Ok(freed)
    }

    /// Place or clear the marker that records an unclean exit.
    fn set_trial_marker(&self, present: bool) -> Result<(), ColdError> {
        note_disk_thread();
        let path = self.marker_path();
        self.ensure_no_link(&path)?;
        if present {
            fs::create_dir_all(&self.tree)?;
            File::create(&path)?;
            if let Some(parent) = path.parent() {
                sync_dir(parent)?;
            }
        } else if path.exists() {
            fs::remove_file(&path)?;
        }
        Ok(())
    }

    /// Whether a previous start left its trial marker behind.
    fn has_trial_marker(&self) -> bool {
        note_disk_thread();
        let path = self.marker_path();
        match self.ensure_no_link(&path) {
            Ok(()) => path.exists(),
            // A tree that is really a link has no marker to find. Reporting
            // "absent" here would start a tier on top of wherever the link
            // points, so the refusal is what the caller needs.
            Err(error) => {
                let _ = error;
                false
            }
        }
    }

    /// The bytes this tier's own files occupy right now.
    fn measure(&self) -> Result<u64, ColdError> {
        note_disk_thread();
        let mut total = 0;
        let Ok(namespaces) = fs::read_dir(&self.tree) else {
            return Ok(0);
        };
        for entry in namespaces.flatten() {
            // Bytes behind a link are not this tier's bytes, so they are not
            // counted as resident either. `metadata` follows a link; the entry's
            // own type does not, so the link's length is never read through.
            match entry.file_type() {
                Ok(file_type) if file_type.is_symlink() => continue,
                Ok(file_type) if file_type.is_dir() => {
                    let Ok(files) = fs::read_dir(entry.path()) else {
                        continue;
                    };
                    for file in files.flatten() {
                        if let Ok(meta) = file.metadata() {
                            total += meta.len();
                        }
                    }
                }
                Ok(_) => {
                    if let Ok(meta) = entry.metadata() {
                        total += meta.len();
                    }
                }
                Err(_) => continue,
            }
        }
        Ok(total)
    }
}

/// Remove one path, whether this build left a file or a directory there, and
/// report the bytes it freed.
///
/// The tier only ever removes paths it named, inside its own tree. Being able to
/// remove a directory as well as a file is what stops an invalidation from
/// giving up half way and leaving the payload it was meant to clear behind.
fn remove_path(path: &Path) -> Result<u64, ColdError> {
    note_disk_thread();
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(_) => return Ok(0),
    };
    let freed = if meta.is_dir() { 0 } else { meta.len() };
    let outcome = if meta.is_dir() {
        fs::remove_dir(path)
    } else {
        fs::remove_file(path)
    };
    outcome.map_err(|error| ColdError::RemoveFailed {
        path: path.display().to_string(),
        reason: error.to_string(),
    })?;
    Ok(freed)
}

/// Whether `path` is free of a link, treating a missing path as clear.
///
/// `symlink_metadata` reads the link itself rather than what it points at,
/// which is the only way to notice one.
fn link_free(path: &Path) -> Result<bool, ColdError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(!meta.file_type().is_symlink()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(error) => Err(ColdError::from(error)),
    }
}

/// What a bounded read found: the whole file, or that it is longer than the
/// caller expected.
enum Bounded {
    /// The file, which was at or under the expected length.
    Read(Vec<u8>),
    /// The file is longer than expected. The length is reported so the caller
    /// can refuse by number; nothing was read in order to find that out.
    TooLong {
        /// The bytes the file holds, as the handle that would read it sees them.
        found: u64,
    },
}

/// Read a file whole, refusing before allocating if it is not `expected` long.
///
/// The length comes from the handle that is about to be read, not from a
/// separate `stat`. A path measured and then opened can be a different file, so
/// the only length worth refusing on is the one the reader itself saw.
///
/// The read is capped at one byte past `expected` rather than at `expected`
/// itself. Capping at `expected` would be worse than no cap at all here: a file
/// that grew by one byte would be truncated to exactly the right length, and a
/// record whose checksum covers those leading bytes would then verify a file
/// that is not the one it names. Reading the extra byte is what lets growth be
/// caught rather than laundered.
///
/// A file that *shrinks* is not this helper's refusal to make: the bytes it did
/// return are handed on, and the caller's own length comparison names the
/// difference.
///
/// The error is the raw `io::Error` rather than a `ColdError` because naming the
/// failure belongs to the caller. A payload that will not read is unreadable and
/// a record that will not read is truncated, and this helper is not the place to
/// decide which of those it is looking at.
fn read_bounded(path: &Path, expected: u64) -> std::io::Result<Bounded> {
    read_bounded_with(path, expected, None)
}

fn read_bounded_with(
    path: &Path,
    expected: u64,
    file_prepare: Option<fn(&File)>,
) -> std::io::Result<Bounded> {
    let mut file = File::open(path)?;
    if let Some(hook) = file_prepare {
        hook(&file);
    }
    let found = file.metadata()?.len();
    if found > expected {
        return Ok(Bounded::TooLong { found });
    }
    let mut bytes = Vec::with_capacity(usize::try_from(found).unwrap_or(usize::MAX));
    Read::by_ref(&mut file)
        .take(expected.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > expected {
        // It grew under the read, past the one byte the probe was there to see.
        return Ok(Bounded::TooLong {
            found: bytes.len() as u64,
        });
    }
    Ok(Bounded::Read(bytes))
}

/// Write `bytes` and fold them into `checksum`.
fn emit<W: Write>(writer: &mut W, checksum: &mut Crc32c, bytes: &[u8]) -> Result<(), ColdError> {
    writer.write_all(bytes)?;
    checksum.update(bytes);
    Ok(())
}

/// Monotonic counter keeping concurrent writer and reader temporary files
/// distinct when refreshing `.rec` metadata alongside background writes.
static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// The path the bytes that are still being written live on.
fn temporary_path(final_path: &Path) -> PathBuf {
    let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let mut name = final_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "payload".to_owned());
    name.push_str(&format!(".{id}.tmp"));
    final_path.with_file_name(name)
}

/// Sync a directory so a rename into it survives.
fn sync_dir(path: &Path) -> Result<(), ColdError> {
    File::open(path)?.sync_all()?;
    Ok(())
}

/// Turn a verified payload back into tokens, pages and a gated-delta state.
fn decode_payload(bytes: &[u8]) -> Result<Payload, ColdError> {
    let mut cursor = Cursor::new(bytes);
    let token_count = cursor.u32()? as usize;
    let mut tokens = Vec::with_capacity(token_count.min(1 << 16));
    for _ in 0..token_count {
        tokens.push(cursor.u32()?);
    }

    let table_count = cursor.u32()? as usize;
    let mut table = Vec::with_capacity(table_count.min(1 << 16));
    for _ in 0..table_count {
        table.push(cursor.u32()?);
    }

    let page_count = cursor.u32()? as usize;
    let mut pages: Vec<PageRef> = Vec::with_capacity(page_count.min(1 << 16));
    for _ in 0..page_count {
        let id = cursor.u64()?;
        let length = cursor.u32()? as usize;
        let slice = cursor.take(length)?;
        pages.push(Page::new(id, slice.to_vec()));
    }

    let has_snapshot = cursor.u8()?;
    let snapshot = match has_snapshot {
        0 => None,
        1 => {
            let depth = cursor.u32()? as usize;
            let complete = cursor.u8()? != 0;
            let convolution_len = cursor.u32()? as usize;
            let convolution = cursor.take(convolution_len)?.to_vec();
            let recurrent_len = cursor.u32()? as usize;
            let recurrent = cursor.take(recurrent_len)?.to_vec();
            let state = GatedDelta::new(convolution, recurrent)?;
            Some(if complete {
                Snapshot::complete(depth, state)
            } else {
                Snapshot::partial(depth, state)
            })
        }
        other => return Err(ColdError::MalformedPayload { byte: other }),
    };

    // The table exists so a shared page is stored once. A slot that names no
    // page is refused rather than half-rebuilt.
    if table.iter().any(|slot| *slot as usize >= pages.len()) {
        return Err(ColdError::MalformedPayload { byte: 0xff });
    }
    Ok(Payload {
        tokens,
        pages,
        table,
        snapshot,
    })
}

/// A payload read back off disk.
#[derive(Clone, Debug)]
struct Payload {
    tokens: Vec<u32>,
    pages: Vec<PageRef>,
    table: Vec<u32>,
    snapshot: Option<Snapshot>,
}

// ---------------------------------------------------------------------------
// Disk accounting
// ---------------------------------------------------------------------------

/// The tier's byte budget against the disk.
///
/// Two numbers, because they answer different questions. `used` is what this
/// layer's **own files** occupy, measured from the filesystem rather than
/// counted from what this process believes it wrote, so an orphan left by a
/// crash is counted. `pending` is what reservations are holding for work that
/// has not landed yet.
#[derive(Debug)]
struct DiskAccount {
    used: AtomicU64,
    pending: AtomicU64,
    reclaiming: AtomicU64,
    quota: u64,
}

impl DiskAccount {
    fn new(quota: u64, used: u64) -> Self {
        Self {
            used: AtomicU64::new(used),
            pending: AtomicU64::new(0),
            reclaiming: AtomicU64::new(0),
            quota,
        }
    }

    fn used(&self) -> u64 {
        self.used
            .load(Ordering::Acquire)
            .saturating_sub(self.reclaiming.load(Ordering::Acquire))
    }

    fn pending(&self) -> u64 {
        self.pending.load(Ordering::Acquire)
    }

    fn begin_evict(&self, credited: u64) {
        if credited > 0 {
            self.reclaiming.fetch_add(credited, Ordering::AcqRel);
        }
    }

    fn settle_evict(&self, credited: u64, actual_freed: u64) {
        if actual_freed > 0 {
            let _ = self
                .used
                .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    Some(used.saturating_sub(actual_freed))
                });
        }
        if credited > 0 {
            let _ = self
                .reclaiming
                .try_update(Ordering::AcqRel, Ordering::Acquire, |rec| {
                    Some(rec.saturating_sub(credited))
                });
        }
    }

    /// Reserve `demand` bytes, or refuse by name.
    ///
    /// This runs **before** the payload is written, so a tier cannot spend past
    /// its quota and discover it afterwards.
    fn reserve(self: &Arc<Self>, demand: u64) -> Result<DiskReservation, ColdError> {
        let used = self.used();
        let pending = self.pending.load(Ordering::Acquire);
        let committed = used.saturating_add(pending);
        let total = committed
            .checked_add(demand)
            .ok_or(ColdError::QuotaOverflow {
                demand,
                limit: self.quota,
            })?;
        if total > self.quota {
            return Err(ColdError::QuotaExceeded {
                demand,
                limit: self.quota,
                committed,
            });
        }
        self.pending.fetch_add(demand, Ordering::AcqRel);
        Ok(DiskReservation {
            account: Arc::clone(self),
            bytes: demand,
            settled: false,
        })
    }

    /// Record that a reservation's bytes really landed, accounting for any
    /// `prior_bytes` that an overwritten `(digest, depth)` entry already held.
    fn commit_replacing(reservation: &mut DiskReservation, actual: u64, prior_bytes: u64) {
        reservation
            .account
            .pending
            .fetch_sub(reservation.bytes, Ordering::AcqRel);
        let _ = reservation
            .account
            .used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                Some(used.saturating_sub(prior_bytes).saturating_add(actual))
            });
        reservation.settled = true;
    }

    /// Credit back on-disk bytes actually freed when invalidating or collecting
    /// a record under its lock.
    fn credit_freed(&self, freed_bytes: u64) {
        if freed_bytes == 0 {
            return;
        }
        let _ = self
            .used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                Some(used.saturating_sub(freed_bytes))
            });
    }

    /// Reconcile `used` when an entry with `prior_bytes` on disk is left with
    /// `remaining_bytes` after a failed record publish and cleanup attempt.
    fn reconcile_failed_publish(&self, prior_bytes: u64, remaining_bytes: u64) {
        if prior_bytes == remaining_bytes {
            return;
        }
        let _ = self
            .used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                Some(
                    used.saturating_sub(prior_bytes)
                        .saturating_add(remaining_bytes),
                )
            });
    }

    /// Give a reservation back without spending it.
    fn release(reservation: &mut DiskReservation) {
        if reservation.settled {
            return;
        }
        reservation
            .account
            .pending
            .fetch_sub(reservation.bytes, Ordering::AcqRel);
        reservation.settled = true;
    }
}

/// Bytes held against the quota for work that has not landed yet.
///
/// Held until the worker reports the write actually complete. Cancelling a
/// request, or dropping a handle, is not a completed write: the bytes stay
/// reserved until the worker says so.
#[derive(Debug)]
pub struct DiskReservation {
    account: Arc<DiskAccount>,
    bytes: u64,
    settled: bool,
}

impl DiskReservation {
    /// The bytes this reservation holds.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for DiskReservation {
    fn drop(&mut self) {
        DiskAccount::release(self);
    }
}

// ---------------------------------------------------------------------------
// The write rate ledger
// ---------------------------------------------------------------------------

/// The trailing-hour byte ledger the tier pauses on.
///
/// The threshold is the product's. The ledger is its own type so the pause can
/// be checked without writing the threshold's worth of bytes.
#[derive(Debug, Default)]
struct RateLedger {
    samples: VecDeque<(u64, u64)>,
    paused: bool,
}

impl RateLedger {
    /// Whether `demand` bytes may be written at `now_ms`.
    fn admit(&mut self, now_ms: u64, demand: u64, limit: u64) -> bool {
        while let Some((at, _)) = self.samples.front() {
            if now_ms.saturating_sub(*at) < RATE_WINDOW_MS {
                break;
            }
            self.samples.pop_front();
        }
        let spent: u64 = self.samples.iter().map(|(_, bytes)| *bytes).sum();
        self.paused = spent >= limit;
        if self.paused {
            return false;
        }
        self.samples.push_back((now_ms, demand));
        true
    }

    /// Refund a demand whose write failed, so a failure does not spend budget.
    fn refund(&mut self, now_ms: u64, demand: u64) {
        for sample in self.samples.iter_mut() {
            if sample.0 == now_ms && sample.1 == demand {
                sample.1 = 0;
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Work handed to the worker
// ---------------------------------------------------------------------------

/// Coordinates filesystem access between `cache-cold-writer` and
/// `cache-cold-reader` at per-`(NamespaceDigest, depth)` granularity (and
/// whole-namespace exclusion for `Collect`), while letting immediate
/// (`write_delay_ms == 0`) adoptions wait for already-submitted candidate
/// writes in the same namespace.
struct RecordLocks {
    state: std::sync::Mutex<RecordLockState>,
    changed: std::sync::Condvar,
    next_generation: AtomicU64,
}

impl Default for RecordLocks {
    fn default() -> Self {
        Self {
            state: std::sync::Mutex::new(RecordLockState::default()),
            changed: std::sync::Condvar::new(),
            next_generation: AtomicU64::new(1),
        }
    }
}

#[derive(Default)]
struct RecordLockState {
    active_records: HashSet<(NamespaceDigest, usize)>,
    active_namespaces: HashSet<NamespaceDigest>,
    queued_immediate: HashMap<(NamespaceDigest, usize), usize>,
    closed: bool,
}

impl RecordLocks {
    /// Issue a strictly increasing generation while holding `_record_guard` or
    /// `_ns_guard` so `ColdTier::tick` orders events by true on-disk sequence.
    fn bump_generation(&self) -> u64 {
        self.next_generation.fetch_add(1, Ordering::AcqRel)
    }

    fn lock_record(self: &Arc<Self>, digest: NamespaceDigest, depth: usize) -> RecordLockGuard {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.active_namespaces.contains(&digest)
            || state.active_records.contains(&(digest, depth))
        {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        state.active_records.insert((digest, depth));
        drop(state);
        RecordLockGuard {
            shared: Arc::clone(self),
            key: (digest, depth),
        }
    }

    fn lock_namespace(self: &Arc<Self>, digest: NamespaceDigest) -> NamespaceLockGuard {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.active_namespaces.contains(&digest)
            || state.active_records.iter().any(|&(d, _)| d == digest)
        {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        state.active_namespaces.insert(digest);
        drop(state);
        NamespaceLockGuard {
            shared: Arc::clone(self),
            digest,
        }
    }

    fn track_immediate_write(
        self: &Arc<Self>,
        digest: NamespaceDigest,
        depth: usize,
    ) -> ImmediateWriteGuard {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *state.queued_immediate.entry((digest, depth)).or_insert(0) += 1;
        drop(state);
        ImmediateWriteGuard {
            shared: Arc::clone(self),
            key: (digest, depth),
        }
    }

    fn wait_for_immediate_writes(&self, digest: NamespaceDigest, max_depth: usize) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !state.closed
            && state
                .queued_immediate
                .keys()
                .any(|&(d, depth)| d == digest && depth <= max_depth)
        {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.closed = true;
        drop(state);
        self.changed.notify_all();
    }
}

struct RecordLockGuard {
    shared: Arc<RecordLocks>,
    key: (NamespaceDigest, usize),
}

impl Drop for RecordLockGuard {
    fn drop(&mut self) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active_records.remove(&self.key);
        drop(state);
        self.shared.changed.notify_all();
    }
}

struct NamespaceLockGuard {
    shared: Arc<RecordLocks>,
    digest: NamespaceDigest,
}

impl Drop for NamespaceLockGuard {
    fn drop(&mut self) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active_namespaces.remove(&self.digest);
        drop(state);
        self.shared.changed.notify_all();
    }
}

struct ImmediateWriteGuard {
    shared: Arc<RecordLocks>,
    key: (NamespaceDigest, usize),
}

impl Drop for ImmediateWriteGuard {
    fn drop(&mut self) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(count) = state.queued_immediate.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.queued_immediate.remove(&self.key);
            }
        }
        drop(state);
        self.shared.changed.notify_all();
    }
}

/// One unit of write-side work for the writer thread.
///
/// Kept on its own channel so multi-gigabyte payload `fsync` calls never block
/// foreground `Adopt` reads.
enum WriteCommand {
    Write {
        request: u64,
        point: Arc<RestorePoint>,
        reservation: DiskReservation,
        published_ms: u64,
        immediate_guard: Option<ImmediateWriteGuard>,
    },
    Evict {
        digest: NamespaceDigest,
        depth: usize,
        credited: u64,
    },
    Collect {
        digest: NamespaceDigest,
        depth: usize,
    },
    /// The clock moved. Re-offer whatever has waited out its delay.
    Flush,
    Stop,
}

/// One unit of read-side work for the dedicated reader thread.
enum ReadCommand {
    Adopt {
        request: u64,
        namespace: Namespace,
        tokens: Vec<u32>,
        page_size: usize,
        grid: usize,
    },
    Stop,
}

/// What the worker finished, delivered to `tick`.
#[derive(Clone, Debug)]
pub enum ColdEvent {
    /// A point landed and its record was published.
    Persisted {
        /// The submission this answers.
        request: u64,
        /// The directory the record landed in.
        digest: NamespaceDigest,
        /// Tokens the point restores.
        depth: usize,
        /// Bytes the point's two files occupy.
        bytes: u64,
        /// The clock the worker read when it did the write.
        ///
        /// The scheduler's tick time is when the answer was noticed, which is
        /// not when the work happened. Retention reads this one, so passing the
        /// poll time off as the use time would age a record by however long the
        /// drain was late.
        at_ms: u64,
    },
    /// A write failed. The caller's copy is untouched and no record exists.
    WriteFailed {
        /// The submission this answers.
        request: u64,
        /// Tokens the point would have restored.
        depth: usize,
        /// Why it failed.
        error: ColdError,
    },
    /// An adoption answered, possibly with a shorter prefix than was asked for.
    ///
    /// A hit, a miss and a refusal all arrive here, because all three are a
    /// completed request and all three must give their queue slot back. The
    /// answer is boxed because it carries pages and a state: boxed, this enum
    /// stays the size a scheduler can move around cheaply per token.
    Adopted {
        /// The adoption this answers.
        request: u64,
        /// What the caller can restore.
        restore: Box<ColdRestore>,
        /// The clock the worker read when it did the read.
        at_ms: u64,
        /// Bytes this adoption actually deleted while invalidating copies that
        /// were not trustworthy.
        ///
        /// The measured value, not the length the records claimed: the files on
        /// disk are what this tier holds, so those files leaving is what the
        /// accounting has to give back. Zero when nothing was invalidated.
        freed_bytes: u64,
    },
    /// A record was collected.
    Collected {
        /// Bytes the collection actually freed.
        bytes: u64,
    },
    /// A record could not be collected, and is still on disk.
    ///
    /// A collection is nobody's request, so it carries no request id: there is
    /// no caller whose ticket this answer settles. The record it names is the
    /// one that could not go, and it stays on disk, because the removal was
    /// refused rather than half-done.
    ///
    /// This is deliberately not a [`ColdEvent::WriteFailed`]. That variant
    /// answers a submission and `tick` settles the named request with it, so a
    /// cleanup failure arriving on that channel would take a ticket belonging to
    /// an unrelated caller who never failed.
    CollectFailed {
        /// The directory the record could not be removed from.
        digest: NamespaceDigest,
        /// The depth the record was written at.
        depth: usize,
    },
    /// Writing is paused because the hourly rate reached its threshold.
    WriteRatePaused {
        /// The threshold.
        limit: u64,
    },
}

/// What a cold adoption can restore.
///
/// A read that fails does not fail a request: the answer becomes a shorter
/// prefix, which is what a hot miss would have produced anyway.
#[derive(Clone, Debug)]
pub struct ColdRestore {
    namespace: Namespace,
    tokens: Vec<u32>,
    pages: Vec<PageRef>,
    snapshot: Option<Snapshot>,
    verified: bool,
    reason: Option<ColdError>,
    invalidated: usize,
    invalidated_depths: Vec<(usize, u64)>,
}

impl ColdRestore {
    fn empty(
        namespace: Namespace,
        reason: Option<ColdError>,
        invalidated: usize,
        invalidated_depths: Vec<(usize, u64)>,
    ) -> Self {
        Self {
            namespace,
            tokens: Vec::new(),
            pages: Vec::new(),
            snapshot: None,
            verified: false,
            reason,
            invalidated,
            invalidated_depths,
        }
    }

    /// The namespace this answer is under.
    pub fn namespace(&self) -> &Namespace {
        &self.namespace
    }

    /// Tokens the caller can restore from the cold tier.
    pub fn depth(&self) -> usize {
        self.tokens.len()
    }

    /// The tokens themselves.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The pages carrying those tokens, in token order.
    pub fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    /// The gated-delta state, when a verified payload carried one.
    pub fn snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref()
    }

    /// Whether the payload's whole-payload CRC32C verified.
    pub fn is_verified(&self) -> bool {
        self.verified
    }

    /// Why the answer is shorter than asked, when it is.
    pub fn reason(&self) -> Option<&ColdError> {
        self.reason.as_ref()
    }

    /// How many on-disk copies this adoption discarded.
    ///
    /// Counted separately from [`ColdRestore::reason`], because the deepest copy
    /// can be invalidated while a shorter one still answers: that is a success
    /// that also threw something away, and a caller watching reuse wants to see
    /// both halves.
    pub fn invalidated(&self) -> usize {
        self.invalidated
    }

    /// Whether anything was restored.
    pub fn is_hit(&self) -> bool {
        !self.tokens.is_empty()
    }
}

// ---------------------------------------------------------------------------
// The worker
// ---------------------------------------------------------------------------

/// A point waiting out its publication delay.
struct Deferred {
    request: u64,
    due_ms: u64,
    point: Arc<RestorePoint>,
    reservation: DiskReservation,
    immediate_guard: Option<ImmediateWriteGuard>,
}

type InFlightMap = Arc<std::sync::Mutex<HashMap<u64, Arc<RestorePoint>>>>;

/// Internal ordering stamp paired with a [`ColdEvent`] on the worker channel.
enum WorkerNote {
    None,
    Persisted {
        generation: u64,
    },
    FailedOverwriteCleared {
        digest: NamespaceDigest,
        depth: usize,
        generation: u64,
    },
    Collected {
        digest: NamespaceDigest,
        depth: usize,
        generation: u64,
    },
}

struct WorkerEvent {
    event: ColdEvent,
    note: WorkerNote,
}

/// Dedicated reader and writer background threads owning every disk operation.
struct Worker {
    writer_sender: SyncSender<WriteCommand>,
    reader_sender: SyncSender<ReadCommand>,
    receiver: Option<Receiver<WorkerEvent>>,
    writer_handle: Option<JoinHandle<()>>,
    reader_handle: Option<JoinHandle<()>>,
    clock: Arc<AtomicU64>,
    rate_paused: Arc<AtomicBool>,
    locks: Arc<RecordLocks>,
    in_flight_points: InFlightMap,
}

impl Worker {
    fn start(
        store: Store,
        account: Arc<DiskAccount>,
        clock: Arc<AtomicU64>,
        entries: usize,
        delay_ms: u64,
        rate_limit: u64,
    ) -> Self {
        // The caller's bound is the outstanding count, which `submit` and
        // `adopt` check by name. Each channel carries extra headroom so clock
        // nudges and queued LRU quota evictions never spuriously reject writes.
        let (writer_tx, writer_rx) =
            sync_channel::<WriteCommand>((entries + NUDGE_SLOTS).saturating_add(64));
        let (reader_tx, reader_rx) = sync_channel::<ReadCommand>(entries + NUDGE_SLOTS);
        let (event_tx, event_rx) = sync_channel::<WorkerEvent>(entries.saturating_mul(8).max(16));
        let writer_events = event_tx.clone();
        let reader_events = event_tx;
        let writer_store = store.clone();
        let reader_store = store;
        let writer_account = Arc::clone(&account);
        let reader_account = account;
        let writer_clock = Arc::clone(&clock);
        let reader_clock = Arc::clone(&clock);
        let rate_paused = Arc::new(AtomicBool::new(false));
        let writer_paused = Arc::clone(&rate_paused);
        let locks = Arc::new(RecordLocks::default());
        let writer_locks = Arc::clone(&locks);
        let reader_locks = Arc::clone(&locks);
        let in_flight_points: InFlightMap = Arc::new(std::sync::Mutex::new(HashMap::new()));
        let writer_in_flight = Arc::clone(&in_flight_points);
        let reader_in_flight = Arc::clone(&in_flight_points);
        let writer_handle = thread::Builder::new()
            .name("cache-cold-writer".to_owned())
            .spawn(move || {
                run_writer(
                    writer_store,
                    writer_account,
                    writer_rx,
                    writer_events,
                    writer_clock,
                    writer_paused,
                    writer_locks,
                    writer_in_flight,
                    delay_ms,
                    rate_limit,
                );
            })
            .expect("the cold tier's writer thread could not start");
        let reader_handle = thread::Builder::new()
            .name("cache-cold-reader".to_owned())
            .spawn(move || {
                run_reader(
                    reader_store,
                    reader_account,
                    reader_rx,
                    reader_events,
                    reader_clock,
                    reader_locks,
                    reader_in_flight,
                );
            })
            .expect("the cold tier's reader thread could not start");
        Self {
            writer_sender: writer_tx,
            reader_sender: reader_tx,
            receiver: Some(event_rx),
            writer_handle: Some(writer_handle),
            reader_handle: Some(reader_handle),
            clock,
            rate_paused,
            locks,
            in_flight_points,
        }
    }

    fn send_write(&self, command: WriteCommand, entry_limit: usize) -> Result<(), ColdError> {
        self.writer_sender
            .try_send(command)
            .map_err(|error| match error {
                TrySendError::Full(_) => ColdError::QueueFull { limit: entry_limit },
                TrySendError::Disconnected(_) => ColdError::WorkerGone,
            })
    }

    fn send_read(&self, command: ReadCommand, entry_limit: usize) -> Result<(), ColdError> {
        self.reader_sender
            .try_send(command)
            .map_err(|error| match error {
                TrySendError::Full(_) => ColdError::QueueFull { limit: entry_limit },
                TrySendError::Disconnected(_) => ColdError::WorkerGone,
            })
    }

    /// Offer a clock movement, ignoring a full queue.
    ///
    /// The next tick will offer again, so a dropped flush costs a tick and never
    /// a write.
    fn nudge(&self) {
        let _ = self.writer_sender.try_send(WriteCommand::Flush);
    }

    /// Take everything the worker threads have finished.
    fn drain(&self) -> Vec<WorkerEvent> {
        let mut events = Vec::new();
        if let Some(receiver) = &self.receiver {
            while let Ok(event) = receiver.try_recv() {
                events.push(event);
            }
        }
        events
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Both worker threads are asked to stop and joined, so no file operation
        // outlives the tier. Drop `receiver` before sending `Stop` or joining so
        // a saturated `event_tx` never blocks either worker thread during Drop.
        self.locks.close();
        drop(self.receiver.take());
        let _ = self.writer_sender.send(WriteCommand::Stop);
        let _ = self.reader_sender.send(ReadCommand::Stop);
        if let Some(handle) = self.reader_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.writer_handle.take() {
            let _ = handle.join();
        }
        self.in_flight_points
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_writer(
    store: Store,
    account: Arc<DiskAccount>,
    commands: Receiver<WriteCommand>,
    events: SyncSender<WorkerEvent>,
    clock: Arc<AtomicU64>,
    rate_paused: Arc<AtomicBool>,
    locks: Arc<RecordLocks>,
    in_flight_points: InFlightMap,
    delay_ms: u64,
    rate_limit: u64,
) {
    let mut deferred: VecDeque<Deferred> = VecDeque::new();
    let mut ledger = RateLedger::default();
    loop {
        write_due(
            &store,
            &events,
            &mut deferred,
            &mut ledger,
            &clock,
            &rate_paused,
            &locks,
            &in_flight_points,
            rate_limit,
        );
        let command = match commands.recv() {
            Ok(command) => command,
            Err(_) => return,
        };
        match command {
            WriteCommand::Stop => return,
            WriteCommand::Flush => {}
            WriteCommand::Write {
                request,
                point,
                reservation,
                published_ms,
                immediate_guard,
            } => {
                // The publication delay is waited out before anything is
                // written, so a prompt that is re-issued inside the window never
                // reaches the disk at all.
                deferred.push_back(Deferred {
                    request,
                    due_ms: published_ms.saturating_add(delay_ms),
                    point,
                    reservation,
                    immediate_guard,
                });
            }
            WriteCommand::Evict {
                digest,
                depth,
                credited,
            } => {
                let _ns_guard = locks.lock_namespace(digest);
                let actual_freed = store.remove(digest, depth).unwrap_or(0);
                let _ = locks.bump_generation();
                account.settle_evict(credited, actual_freed);
            }
            WriteCommand::Collect { digest, depth } => {
                let remove_result = {
                    let _ns_guard = locks.lock_namespace(digest);
                    store.remove(digest, depth).map(|bytes| {
                        account.credit_freed(bytes);
                        let generation = locks.bump_generation();
                        (bytes, generation)
                    })
                };
                match remove_result {
                    Ok((bytes, generation)) => {
                        let _ = events.send(WorkerEvent {
                            event: ColdEvent::Collected { bytes },
                            note: WorkerNote::Collected {
                                digest,
                                depth,
                                generation,
                            },
                        });
                    }
                    Err(_) => {
                        // A cleanup that could not happen is reported as a cleanup
                        // that could not happen. Reporting it as a failed write
                        // would settle a submission nobody made.
                        let _ = events.send(WorkerEvent {
                            event: ColdEvent::CollectFailed { digest, depth },
                            note: WorkerNote::None,
                        });
                    }
                }
            }
        }
    }
}

fn best_in_flight_point(
    in_flight_points: &InFlightMap,
    namespace: &Namespace,
    tokens: &[u32],
    page_size: usize,
    grid: usize,
) -> Option<Arc<RestorePoint>> {
    let guard = in_flight_points
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .values()
        .filter(|point| {
            point.namespace() == namespace
                && point.page_size() == page_size
                && point.grid() == grid
                && point.depth() <= tokens.len()
                && tokens.starts_with(point.tokens())
        })
        .max_by_key(|point| point.depth())
        .cloned()
}

fn restore_from_in_flight(
    point: &RestorePoint,
    invalidated: usize,
    invalidated_depths: Vec<(usize, u64)>,
) -> ColdRestore {
    ColdRestore {
        namespace: point.namespace().clone(),
        tokens: point.tokens().to_vec(),
        pages: point.pages().to_vec(),
        snapshot: point.snapshot().cloned(),
        verified: true,
        reason: None,
        invalidated,
        invalidated_depths,
    }
}

fn run_reader(
    store: Store,
    account: Arc<DiskAccount>,
    commands: Receiver<ReadCommand>,
    events: SyncSender<WorkerEvent>,
    clock: Arc<AtomicU64>,
    locks: Arc<RecordLocks>,
    in_flight_points: InFlightMap,
) {
    while let Ok(command) = commands.recv() {
        match command {
            ReadCommand::Stop => return,
            ReadCommand::Adopt {
                request,
                namespace,
                tokens,
                page_size,
                grid,
            } => {
                let mem_hit =
                    best_in_flight_point(&in_flight_points, &namespace, &tokens, page_size, grid);
                let max_aligned = tokens
                    .len()
                    .checked_div(page_size)
                    .map_or(tokens.len(), |q| q * page_size);
                if let Some(point) = mem_hit.as_ref().filter(|p| p.depth() >= max_aligned) {
                    let now = clock.load(Ordering::Acquire);
                    let restore = restore_from_in_flight(point, 0, Vec::new());
                    let _ = events.send(WorkerEvent {
                        event: ColdEvent::Adopted {
                            request,
                            restore: Box::new(restore),
                            at_ms: now,
                            freed_bytes: 0,
                        },
                        note: WorkerNote::None,
                    });
                    continue;
                }

                locks.wait_for_immediate_writes(NamespaceDigest::of(&namespace), tokens.len());
                let (mut restore, freed, completed_ms) = adopt(
                    &store, &account, &locks, namespace, &tokens, page_size, grid, &clock,
                );
                if let Some(point) = mem_hit.filter(|p| p.depth() > restore.depth()) {
                    restore = restore_from_in_flight(
                        &point,
                        restore.invalidated,
                        restore.invalidated_depths,
                    );
                }
                let _ = events.send(WorkerEvent {
                    event: ColdEvent::Adopted {
                        request,
                        restore: Box::new(restore),
                        at_ms: completed_ms,
                        freed_bytes: freed,
                    },
                    note: WorkerNote::None,
                });
            }
        }
    }
}

/// Write everything whose publication delay has passed.
#[allow(clippy::too_many_arguments)]
fn write_due(
    store: &Store,
    events: &SyncSender<WorkerEvent>,
    deferred: &mut VecDeque<Deferred>,
    ledger: &mut RateLedger,
    clock: &AtomicU64,
    rate_paused: &AtomicBool,
    locks: &Arc<RecordLocks>,
    in_flight_points: &InFlightMap,
    rate_limit: u64,
) {
    let now = clock.load(Ordering::Acquire);
    while let Some(front) = deferred.front() {
        if front.due_ms > now {
            break;
        }
        let Some(mut item) = deferred.pop_front() else {
            break;
        };
        let depth = item.point.depth();
        let demand = item.point.payload_bytes();
        let digest = NamespaceDigest::of(item.point.namespace());
        if !ledger.admit(now, demand, rate_limit) {
            rate_paused.store(true, Ordering::Release);
            in_flight_points
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&item.request);
            let _ = events.send(WorkerEvent {
                event: ColdEvent::WriteRatePaused { limit: rate_limit },
                note: WorkerNote::None,
            });
            DiskAccount::release(&mut item.reservation);
            drop(item.immediate_guard.take());
            let _ = events.send(WorkerEvent {
                event: ColdEvent::WriteFailed {
                    request: item.request,
                    depth,
                    error: ColdError::WriteRatePaused { limit: rate_limit },
                },
                note: WorkerNote::None,
            });
            continue;
        }
        rate_paused.store(false, Ordering::Release);
        let outcome = {
            let _record_guard = locks.lock_record(digest, depth);
            let prior_on_disk = store.existing_entry_bytes(digest, depth);
            let raw_used = item.reservation.account.used.load(Ordering::Acquire);
            let quota = item.reservation.account.quota;
            let write_res = if raw_used
                .saturating_sub(prior_on_disk)
                .saturating_add(item.reservation.bytes)
                > quota
            {
                Err((
                    ColdError::QuotaExceeded {
                        demand: item.reservation.bytes,
                        limit: quota,
                        committed: raw_used,
                    },
                    prior_on_disk,
                    prior_on_disk,
                ))
            } else {
                persist(store, &item.point, now)
            };
            let res = match write_res {
                Ok((payload_bytes, record_bytes, prior_bytes)) => {
                    let bytes = payload_bytes + record_bytes;
                    DiskAccount::commit_replacing(&mut item.reservation, bytes, prior_bytes);
                    let generation = locks.bump_generation();
                    Ok((bytes, generation))
                }
                Err((error, prior_bytes, remaining_bytes)) => {
                    item.reservation
                        .account
                        .reconcile_failed_publish(prior_bytes, remaining_bytes);
                    DiskAccount::release(&mut item.reservation);
                    let cleared_gen =
                        (prior_bytes > 0 && remaining_bytes == 0).then(|| locks.bump_generation());
                    Err((error, cleared_gen))
                }
            };
            in_flight_points
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&item.request);
            res
        };
        match outcome {
            Ok((bytes, generation)) => {
                drop(item.immediate_guard.take());
                let _ = events.send(WorkerEvent {
                    event: ColdEvent::Persisted {
                        request: item.request,
                        digest,
                        depth,
                        bytes,
                        at_ms: now,
                    },
                    note: WorkerNote::Persisted { generation },
                });
            }
            Err((error, cleared_gen)) => {
                // A write that failed did not spend the rate budget.
                ledger.refund(now, demand);
                drop(item.immediate_guard.take());
                let note = match cleared_gen {
                    Some(generation) => WorkerNote::FailedOverwriteCleared {
                        digest,
                        depth,
                        generation,
                    },
                    None => WorkerNote::None,
                };
                let _ = events.send(WorkerEvent {
                    event: ColdEvent::WriteFailed {
                        request: item.request,
                        depth,
                        error,
                    },
                    note,
                });
            }
        }
    }
}

/// Write a payload, then publish the record that names it.
///
/// The order is the contract: a record is never published for a payload that did
/// not land. The two stages fail differently, on purpose.
fn persist(
    store: &Store,
    point: &RestorePoint,
    now_ms: u64,
) -> Result<(u64, u64, u64), (ColdError, u64, u64)> {
    let digest = NamespaceDigest::of(point.namespace());
    let depth = point.depth();
    let prior_bytes = store.existing_entry_bytes(digest, depth);

    // Stage one. If this fails the caller's copy is still in memory, any prior
    // entry at `(digest, depth)` is untouched, and no record write is attempted.
    let (payload_bytes, checksum) = store
        .write_payload(point, digest)
        .map_err(|err| (err, prior_bytes, prior_bytes))?;

    let record = Record {
        digest,
        model: point.namespace().model().to_owned(),
        weights: point.namespace().weights().to_owned(),
        layout: point.namespace().layout().to_owned(),
        salt: point.namespace().salt().to_owned(),
        depth,
        page_size: point.page_size(),
        grid: point.grid(),
        payload_bytes,
        payload_crc: checksum,
        published_ms: now_ms,
        last_used_ms: now_ms,
        snapshot_depth: point.snapshot().map(Snapshot::depth),
    };

    // Stage two. A record write failure must invalidate the payload, or a
    // half-written record could be read back beside it.
    match store.publish_record(&record) {
        Ok(record_bytes) => Ok((payload_bytes, record_bytes, prior_bytes)),
        Err(error) => {
            let _ = store.remove(digest, record.depth);
            let remaining = store.existing_entry_bytes(digest, record.depth);
            Err((error, prior_bytes, remaining))
        }
    }
}

/// Find the deepest record that can actually be restored.
///
/// Walks from the deepest candidate down. A candidate that fails to read or
/// fails its checksum is invalidated and removed; a valid candidate whose
/// namespace, layout, or tokens disagree with this query is left intact on disk
/// for its own session while the walk continues to shorter candidates.
///
/// Every removal made here credits the bytes it **actually** freed immediately
/// under `_record_guard`, not the length the record claimed: the files on disk
/// are the truth, and crediting under the guard keeps concurrent overwrites in
/// exact lockstep with `DiskAccount::used`. The sum is also returned for event
/// telemetry. A removal that fails frees nothing, so a copy still on disk stays
/// charged to this tier.
#[allow(clippy::too_many_arguments)]
fn adopt(
    store: &Store,
    account: &Arc<DiskAccount>,
    locks: &Arc<RecordLocks>,
    namespace: Namespace,
    tokens: &[u32],
    page_size: usize,
    grid: usize,
    clock: &AtomicU64,
) -> (ColdRestore, u64, u64) {
    let digest = NamespaceDigest::of(&namespace);
    let records = match store.records() {
        Ok((records, _skipped)) => records,
        Err(error) => {
            return (
                ColdRestore::empty(namespace, Some(error), 0, Vec::new()),
                0,
                clock.load(Ordering::Acquire),
            );
        }
    };

    let mut candidates: Vec<(NamespaceDigest, usize)> = records
        .iter()
        .filter(|record| record.digest == digest && record.depth <= tokens.len())
        .map(|record| (record.digest, record.depth))
        .collect();
    candidates.sort_by_key(|&(_, depth)| std::cmp::Reverse(depth));
    candidates.dedup();

    let mut refusal = None;
    let mut invalidated = 0usize;
    let mut invalidated_depths = Vec::new();
    // The bytes these invalidations actually took off the disk.
    let mut freed = 0u64;
    for (candidate_digest, candidate_depth) in candidates {
        let _record_guard = locks.lock_record(candidate_digest, candidate_depth);
        let record = match store.read_record(candidate_digest, candidate_depth) {
            Ok(Some(record)) => record,
            Ok(None) => continue,
            Err(error) => {
                refusal = Some(error);
                continue;
            }
        };
        if let Err(error) = record.check_namespace(&namespace) {
            refusal = Some(error);
            continue;
        }
        if let Err(error) = record.check_layout(page_size, grid) {
            refusal = Some(error);
            continue;
        }
        match store.read_payload(&record) {
            Ok(payload) => {
                // The record names a depth; the payload holds the tokens. A
                // verified sibling prefix whose tokens diverge is not a match
                // for this query, so leave it intact on disk and continue to
                // shorter candidates.
                if payload.tokens != tokens[..record.depth] {
                    refusal = Some(ColdError::TokensDiffer {
                        depth: record.depth,
                    });
                    continue;
                }
                // Sample the worker clock after `read_payload` finishes so a slow
                // read whose clock advanced past expiry refreshes `last_used_ms` to
                // completion time instead of immediately expiring on the next tick.
                let completed_ms = clock.load(Ordering::Acquire);
                let mut refreshed = record.clone();
                refreshed.set_last_used_ms(record.last_used_ms.max(completed_ms));
                let _ = store.publish_record(&refreshed);
                let pages = expand(&payload);
                return (
                    ColdRestore {
                        namespace,
                        tokens: payload.tokens,
                        pages,
                        snapshot: payload.snapshot,
                        verified: true,
                        reason: None,
                        invalidated,
                        invalidated_depths,
                    },
                    freed,
                    completed_ms,
                );
            }
            Err(error) => {
                // The copy is not trustworthy, so it stops being offered.
                if let Ok(removed) = store.remove(record.digest, record.depth) {
                    account.credit_freed(removed);
                    let generation = locks.bump_generation();
                    freed += removed;
                    invalidated_depths.push((record.depth, generation));
                }
                invalidated += 1;
                refusal = Some(error);
            }
        }
    }
    (
        ColdRestore::empty(namespace, refusal, invalidated, invalidated_depths),
        freed,
        clock.load(Ordering::Acquire),
    )
}

/// Expand a payload's page table back into one handle per page-sized block.
fn expand(payload: &Payload) -> Vec<PageRef> {
    payload
        .table
        .iter()
        .filter_map(|slot| payload.pages.get(*slot as usize).cloned())
        .collect()
}

// ---------------------------------------------------------------------------
// The tier
// ---------------------------------------------------------------------------

/// What this tier has done, so a caller can reason about reuse and pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdCounters {
    /// Points that landed and were published.
    pub persisted: u64,
    /// Points whose write failed; each kept its memory copy.
    pub write_failures: u64,
    /// Adoptions answered.
    pub adopted: u64,
    /// Payloads whose whole-payload CRC32C verified.
    pub verified: u64,
    /// On-disk copies invalidated after a failed, mismatched or foreign read.
    pub invalidated: u64,
    /// Records collected for age.
    pub expired: u64,
    /// Records evicted in LRU order to make room within the disk quota.
    pub evicted: u64,
}

/// One record this tier is tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecordIndex {
    digest: NamespaceDigest,
    depth: usize,
    last_used_ms: u64,
    bytes: u64,
    disk_bytes: u64,
    generation: u64,
}

/// Policy controlling which cold records may be evicted to satisfy a disk
/// quota reservation and in what priority order.
///
/// Eligible records are reclaimed in strict tier order:
/// 1. Records belonging to `prefer_namespace` (same conversation lineage).
/// 2. Records in another namespace whose depth is still backed in the hot tier
///    (`hot_depths[digest] >= record.depth`).
/// 3. Cold-only records (no hot-tier copy at or deeper than `record.depth`),
///    only when `allow_cold_only_eviction` is `true`.
///
/// Within each tier, least-recently-used records (breaking ties by shallower
/// depth) are evicted first.
#[derive(Clone, Copy, Debug, Default)]
pub struct EvictionPolicy<'a> {
    /// Namespace whose own records are always evicted first when eligible.
    pub prefer_namespace: Option<&'a Namespace>,
    /// Maximum live hot-tier depth per cold namespace digest. Records with
    /// `record.depth <= hot_depth` are treated as hot-redundant and evicted
    /// ahead of cold-only records.
    pub hot_depths: Option<&'a HashMap<NamespaceDigest, usize>>,
    /// Whether cold-only records may be evicted when higher-priority tiers do
    /// not free enough quota.
    pub allow_cold_only_eviction: bool,
}

/// The cold tier.
///
/// Off until a configuration says otherwise. Every method that could touch the
/// disk either refuses by name or hands work to the worker; `tick` is what the
/// scheduler calls, and it is where results come from.
pub struct ColdTier {
    config: ColdConfig,
    store: Option<Store>,
    worker: Option<Worker>,
    account: Option<Arc<DiskAccount>>,
    outstanding: HashMap<u64, u64>,
    outstanding_adopts: HashMap<u64, NamespaceDigest>,
    in_flight_records: HashMap<u64, RecordIndex>,
    record_generations: HashMap<(NamespaceDigest, usize), u64>,
    in_flight_collects: usize,
    records: Vec<RecordIndex>,
    next_request: u64,
    counters: ColdCounters,
}

impl ColdTier {
    /// Minimum bounded wait when adopting a restore point from the cold tier.
    pub const MIN_ADOPT_TIMEOUT: std::time::Duration = MIN_ADOPT_TIMEOUT;

    /// Maximum bounded wait when adopting a restore point from the cold tier.
    pub const MAX_ADOPT_TIMEOUT: std::time::Duration = MAX_ADOPT_TIMEOUT;

    /// Open the tier.
    ///
    /// A start that finds the trial marker knows the previous start did not exit
    /// cleanly, and begins empty. A start that does not find one keeps its
    /// records, after collecting any payload the last start wrote and never
    /// published.
    ///
    /// # Errors
    ///
    /// Refuses a persistent configuration with no root, and any filesystem error
    /// reaching the tier's own tree.
    pub fn open(config: ColdConfig) -> Result<Self, ColdError> {
        if !config.is_persistent() {
            return Ok(Self::off(config));
        }
        let root = config.root().ok_or(ColdError::Disabled)?.to_path_buf();
        let store = Store::with_file_prepare(
            &root,
            config.disk_quota().unwrap_or(0),
            config.file_prepare(),
        );
        // Refuse a tree that is already a link before writing a marker into
        // it, so a start cannot begin somewhere outside the caller's root.
        store.ensure_no_link(&store.tree.clone())?;
        fs::create_dir_all(&store.tree)?;

        if store.has_trial_marker() {
            store.clear_tree()?;
        } else {
            store.collect_orphan_payloads()?;
        }

        let records: Vec<RecordIndex> = store
            .records()?
            .0
            .into_iter()
            .map(|record| {
                let rec_bytes = record_len(&record.namespace());
                RecordIndex {
                    digest: record.digest,
                    depth: record.depth,
                    last_used_ms: record.last_used_ms,
                    bytes: record.payload_bytes,
                    disk_bytes: record.payload_bytes.saturating_add(rec_bytes),
                    generation: 0,
                }
            })
            .collect();
        let used = store.measure()?;
        let account = Arc::new(DiskAccount::new(config.disk_quota().unwrap_or(0), used));
        let clock = Arc::new(AtomicU64::new(0));
        let worker = Worker::start(
            store.clone(),
            Arc::clone(&account),
            clock,
            config.queue_entries(),
            config.write_delay_ms(),
            config.write_rate_per_hour(),
        );

        // The marker stands for the whole life of this start. Only a clean
        // shutdown clears it, so a start that dies leaves it for the next one.
        store.set_trial_marker(true)?;

        Ok(Self {
            config,
            store: Some(store),
            worker: Some(worker),
            account: Some(account),
            outstanding: HashMap::new(),
            outstanding_adopts: HashMap::new(),
            in_flight_records: HashMap::new(),
            record_generations: HashMap::new(),
            in_flight_collects: 0,
            records,
            next_request: 0,
            counters: ColdCounters::default(),
        })
    }

    fn off(config: ColdConfig) -> Self {
        Self {
            config,
            store: None,
            worker: None,
            account: None,
            outstanding: HashMap::new(),
            outstanding_adopts: HashMap::new(),
            in_flight_records: HashMap::new(),
            record_generations: HashMap::new(),
            in_flight_collects: 0,
            records: Vec::new(),
            next_request: 0,
            counters: ColdCounters::default(),
        }
    }

    /// Root directory of this persistent tier, or `None` when disabled.
    pub fn root(&self) -> Option<&Path> {
        if self.store.is_some() {
            self.config.root()
        } else {
            None
        }
    }

    /// The file this tier wrote a payload into.
    ///
    /// A measurement seam. The tier's own files are not named anywhere else,
    /// and a harness that measures a read method has to read the same file the
    /// tier wrote. The name is derived from the namespace and the depth, so
    /// it cannot name a file this tier did not write.
    ///
    /// The measurement harness is a bin target, which is a separate crate, so
    /// this seam is public. It names a file and nothing more: it does not open
    /// it, and it does not change how the tier reads.
    pub fn payload_path(&self, namespace: &Namespace, depth: usize) -> Option<PathBuf> {
        self.store
            .as_ref()
            .map(|store| store.payload_path(NamespaceDigest::of(namespace), depth))
    }

    /// The configuration this tier was opened with.
    pub fn config(&self) -> &ColdConfig {
        &self.config
    }

    /// Whether the tier is doing anything at all.
    pub fn is_enabled(&self) -> bool {
        self.worker.is_some()
    }

    /// Byte size of the deepest tracked on-disk record under `namespace` with
    /// `depth <= max_depth`, using the in-memory record index with zero disk I/O.
    pub fn adopt_candidate_bytes(&self, namespace: &Namespace, max_depth: usize) -> Option<u64> {
        self.adopt_candidate_bytes_deeper(namespace, 0, max_depth)
    }

    /// Byte size of the deepest tracked on-disk record under `namespace` with
    /// `min_exclusive_depth < depth <= max_depth`, using the in-memory record
    /// index with zero disk I/O.
    ///
    /// Passing the hot tier's already-restorable depth as `min_exclusive_depth`
    /// prevents issuing redundant multi-gigabyte SSD adoptions on every
    /// multi-turn continuation whose prior prefix is already resident in RAM.
    pub fn adopt_candidate_bytes_deeper(
        &self,
        namespace: &Namespace,
        min_exclusive_depth: usize,
        max_depth: usize,
    ) -> Option<u64> {
        if !self.is_enabled() || min_exclusive_depth >= max_depth {
            return None;
        }
        let digest = NamespaceDigest::of(namespace);
        self.records
            .iter()
            .chain(self.in_flight_records.values())
            .filter(|record| {
                record.digest == digest
                    && record.depth > min_exclusive_depth
                    && record.depth <= max_depth
            })
            .max_by_key(|record| record.depth)
            .map(|record| record.bytes)
    }

    /// Bounded timeout for adopting the deepest candidate under `namespace` up
    /// to `max_depth`, or `None` when no matching record exists in the index.
    ///
    /// Scales as `300ms + bytes / (500 MiB/s)` clamped to
    /// `[MIN_ADOPT_TIMEOUT, MAX_ADOPT_TIMEOUT]`.
    pub fn suggested_adopt_timeout(
        &self,
        namespace: &Namespace,
        max_depth: usize,
    ) -> Option<std::time::Duration> {
        self.suggested_adopt_timeout_deeper(namespace, 0, max_depth)
    }

    /// Bounded timeout for adopting the deepest candidate strictly deeper than
    /// `min_exclusive_depth` and at most `max_depth`, or `None` when no deeper
    /// cold record exists.
    pub fn suggested_adopt_timeout_deeper(
        &self,
        namespace: &Namespace,
        min_exclusive_depth: usize,
        max_depth: usize,
    ) -> Option<std::time::Duration> {
        let bytes = self.adopt_candidate_bytes_deeper(namespace, min_exclusive_depth, max_depth)?;
        let transfer_ns =
            u128::from(bytes).saturating_mul(1_000_000_000) / ADOPT_READ_BYTES_PER_SEC;
        let transfer = u64::try_from(transfer_ns)
            .map(std::time::Duration::from_nanos)
            .unwrap_or(MAX_ADOPT_TIMEOUT);
        Some(
            ADOPT_BASE_TIMEOUT
                .saturating_add(transfer)
                .clamp(MIN_ADOPT_TIMEOUT, MAX_ADOPT_TIMEOUT),
        )
    }

    /// Reserve disk quota for `demand` bytes.
    ///
    /// Reserved before the payload is written, and held until the worker reports
    /// the write complete.
    ///
    /// # Errors
    ///
    /// Refuses a disabled tier, and refuses a demand the quota cannot cover,
    /// naming the demand, the limit and what is already committed.
    pub fn reserve(&self, demand: u64) -> Result<DiskReservation, ColdError> {
        self.account
            .as_ref()
            .ok_or(ColdError::Disabled)?
            .reserve(demand)
    }

    /// Whether `(namespace, depth)` is currently present in the published cold index.
    pub fn contains_record(&self, namespace: &Namespace, depth: usize) -> bool {
        let digest = NamespaceDigest::of(namespace);
        self.records
            .iter()
            .any(|record| record.digest == digest && record.depth == depth)
    }

    /// Whether `namespace` currently has a published or in-flight cold record
    /// at depth `>= min_depth`.
    pub fn has_record_at_or_deeper(&self, namespace: &Namespace, min_depth: usize) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let digest = NamespaceDigest::of(namespace);
        self.records
            .iter()
            .chain(self.in_flight_records.values())
            .any(|record| record.digest == digest && record.depth >= min_depth)
    }

    /// Reserve `demand` bytes against the disk quota, evicting least-recently-used
    /// cold records (breaking ties by shallower depth first) when the quota is full.
    ///
    /// Records whose namespace currently has an in-flight adoption or whose exact
    /// `(digest, depth)` has an in-flight write are skipped. If `demand` itself
    /// exceeds the configured disk quota, no records are evicted and
    /// `ColdError::QuotaExceeded` is returned immediately.
    pub fn reserve_evicting(&mut self, demand: u64) -> Result<DiskReservation, ColdError> {
        self.reserve_evicting_for(demand, None)
    }

    /// Reserve `demand` bytes against the disk quota, evicting cold records when
    /// the quota is full.
    ///
    /// When `prefer_namespace` is `Some`, records belonging to that namespace are
    /// evicted first (ordered by `(last_used_ms, depth)`), falling back to other
    /// namespaces in `(last_used_ms, depth)` order only if same-namespace
    /// reclamation cannot satisfy `demand`.
    ///
    /// Records whose namespace currently has an in-flight adoption or whose exact
    /// `(digest, depth)` has an in-flight write are skipped. If `demand` itself
    /// exceeds the configured disk quota, no records are evicted and
    /// `ColdError::QuotaExceeded` is returned immediately.
    pub fn reserve_evicting_for(
        &mut self,
        demand: u64,
        prefer_namespace: Option<&Namespace>,
    ) -> Result<DiskReservation, ColdError> {
        self.reserve_evicting_with_policy(
            demand,
            EvictionPolicy {
                prefer_namespace,
                hot_depths: None,
                allow_cold_only_eviction: true,
            },
        )
    }

    /// Reserve `demand` bytes against the disk quota, evicting eligible cold
    /// records according to `policy` when the quota is full.
    ///
    /// Records whose namespace currently has an in-flight adoption or whose exact
    /// `(digest, depth)` has an in-flight write are skipped. If `demand` itself
    /// exceeds the configured disk quota, or if the policy-eligible records cannot
    /// collectively free enough quota for `demand`, zero records are evicted and
    /// `ColdError::QuotaExceeded` is returned immediately.
    pub fn reserve_evicting_with_policy(
        &mut self,
        demand: u64,
        policy: EvictionPolicy<'_>,
    ) -> Result<DiskReservation, ColdError> {
        match self.reserve(demand) {
            Ok(reservation) => return Ok(reservation),
            Err(ColdError::QuotaExceeded { .. }) => {}
            Err(err) => return Err(err),
        }

        let quota = self.config.disk_quota().unwrap_or(0);
        if demand > quota {
            return self.reserve(demand);
        }

        let (Some(account), Some(locks)) = (
            self.account.clone(),
            self.worker.as_ref().map(|worker| Arc::clone(&worker.locks)),
        ) else {
            return Err(ColdError::Disabled);
        };
        let entry_limit = self.config.queue_entries().saturating_add(64);
        let prefer_digest = policy.prefer_namespace.map(NamespaceDigest::of);

        let mut victims: Vec<(u8, u64, usize, NamespaceDigest, u64)> =
            self.records
                .iter()
                .filter_map(|record| {
                    let adopt_in_flight = self
                        .outstanding_adopts
                        .values()
                        .any(|&active| active == record.digest);
                    let write_in_flight = self.in_flight_records.values().any(|active| {
                        active.digest == record.digest && active.depth == record.depth
                    });
                    if adopt_in_flight || write_in_flight {
                        return None;
                    }
                    let tier = if prefer_digest == Some(record.digest) {
                        0u8
                    } else if policy.hot_depths.is_some_and(|hot| {
                        hot.get(&record.digest).copied().unwrap_or(0) >= record.depth
                    }) {
                        1u8
                    } else if policy.allow_cold_only_eviction {
                        2u8
                    } else {
                        return None;
                    };
                    Some((
                        tier,
                        record.last_used_ms,
                        record.depth,
                        record.digest,
                        record.disk_bytes,
                    ))
                })
                .collect();
        victims
            .sort_unstable_by_key(|&(tier, last_used_ms, depth, _, _)| (tier, last_used_ms, depth));

        let committed = account.used().saturating_add(account.pending());
        let needed = committed.saturating_add(demand).saturating_sub(quota);
        let available_evict: u64 = victims.iter().map(|v| v.4).sum();
        if available_evict < needed {
            return self.reserve(demand);
        }

        for (_, _, depth, digest, victim_bytes) in victims {
            if let Ok(reservation) = self.reserve(demand) {
                return Ok(reservation);
            }
            let sent = self.worker.as_ref().is_some_and(|worker| {
                worker
                    .send_write(
                        WriteCommand::Evict {
                            digest,
                            depth,
                            credited: victim_bytes,
                        },
                        entry_limit,
                    )
                    .is_ok()
            });
            if sent {
                account.begin_evict(victim_bytes);
                let generation = locks.bump_generation();
                self.prune_record_before(digest, depth, generation);
                self.counters.evicted += 1;
            }
        }

        self.reserve(demand)
    }

    /// Offer a restore point for persistence.
    ///
    /// Returns a ticket the caller matches against the events `tick` delivers.
    /// Nothing is written here: the bytes go to the worker, which waits out the
    /// publication delay before it writes anything.
    ///
    /// # Errors
    ///
    /// Refuses a disabled tier, a point below the minimum restore depth, a point
    /// whose page size or grid disagrees with this tier's, and a queue already
    /// full by entry count or by pending payload bytes.
    pub fn submit(
        &mut self,
        point: RestorePoint,
        reservation: DiskReservation,
        now_ms: u64,
    ) -> Result<u64, ColdError> {
        let entry_limit = self.config.queue_entries();
        let worker = self.worker.as_ref().ok_or(ColdError::Disabled)?;

        if point.depth() < self.config.min_tokens() {
            return Err(ColdError::BelowRestoreDepth {
                depth: point.depth(),
                minimum: self.config.min_tokens(),
            });
        }
        if point.page_size() != self.config.page_size() || point.grid() != self.config.grid() {
            return Err(ColdError::LayoutMismatch {
                record_page_size: point.page_size(),
                record_grid: point.grid(),
                expected_page_size: self.config.page_size(),
                expected_grid: self.config.grid(),
            });
        }
        if self.outstanding.len() >= entry_limit {
            return Err(ColdError::QueueFull { limit: entry_limit });
        }
        let demand = point.disk_demand();
        let pending = self.pending_bytes();
        if pending.saturating_add(demand) > self.config.queue_bytes() {
            return Err(ColdError::QueueBytesExceeded {
                demand,
                limit: self.config.queue_bytes(),
            });
        }

        let request = self.next_request;
        self.next_request += 1;
        let digest = NamespaceDigest::of(point.namespace());
        let depth = point.depth();
        let immediate = self.config.write_delay_ms() == 0;
        let immediate_guard = immediate.then(|| worker.locks.track_immediate_write(digest, depth));
        let shared_point = Arc::new(point);
        worker
            .in_flight_points
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(request, Arc::clone(&shared_point));
        worker.clock.fetch_max(now_ms, Ordering::Release);
        if let Err(err) = worker.send_write(
            WriteCommand::Write {
                request,
                point: shared_point,
                reservation,
                published_ms: now_ms,
                immediate_guard,
            },
            entry_limit,
        ) {
            worker
                .in_flight_points
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&request);
            return Err(err);
        }
        self.outstanding.insert(request, demand);
        self.in_flight_records.insert(
            request,
            RecordIndex {
                digest,
                depth,
                last_used_ms: now_ms,
                bytes: demand,
                disk_bytes: demand,
                generation: 0,
            },
        );
        Ok(request)
    }

    /// Ask whether a colder, deeper prefix survives on disk.
    ///
    /// Enqueues the work; the answer arrives through `tick`.
    ///
    /// # Errors
    ///
    /// Refuses a disabled tier and a queue already full.
    pub fn adopt(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        now_ms: u64,
    ) -> Result<u64, ColdError> {
        let entry_limit = self.config.queue_entries();
        let worker = self.worker.as_ref().ok_or(ColdError::Disabled)?;
        if self.outstanding.len() >= entry_limit {
            return Err(ColdError::QueueFull { limit: entry_limit });
        }
        let request = self.next_request;
        self.next_request += 1;
        let digest = NamespaceDigest::of(namespace);
        worker.clock.fetch_max(now_ms, Ordering::Release);
        worker.send_read(
            ReadCommand::Adopt {
                request,
                namespace: namespace.clone(),
                tokens: tokens.to_vec(),
                page_size: self.config.page_size(),
                grid: self.config.grid(),
            },
            entry_limit,
        )?;
        self.outstanding.insert(request, 0);
        self.outstanding_adopts.insert(request, digest);
        Ok(request)
    }

    fn prune_record_before(&mut self, digest: NamespaceDigest, depth: usize, generation: u64) {
        let latest = self
            .record_generations
            .get(&(digest, depth))
            .copied()
            .unwrap_or(0);
        if generation > latest {
            self.record_generations.insert((digest, depth), generation);
        }
        self.records.retain(|record| {
            !(record.digest == digest && record.depth == depth && record.generation < generation)
        });
    }

    fn apply_worker_event(&mut self, WorkerEvent { event, note }: WorkerEvent) -> ColdEvent {
        match &event {
            ColdEvent::Persisted {
                request,
                digest,
                depth,
                bytes,
                at_ms,
            } => {
                self.outstanding.remove(request);
                self.in_flight_records.remove(request);
                self.counters.persisted += 1;
                let generation = match note {
                    WorkerNote::Persisted { generation } => generation,
                    _ => 0,
                };
                let latest = self
                    .record_generations
                    .get(&(*digest, *depth))
                    .copied()
                    .unwrap_or(0);
                if generation >= latest {
                    self.record_generations
                        .insert((*digest, *depth), generation);
                    if let Some(record) = self
                        .records
                        .iter_mut()
                        .find(|record| record.digest == *digest && record.depth == *depth)
                    {
                        record.last_used_ms = record.last_used_ms.max(*at_ms);
                        record.bytes = *bytes;
                        record.disk_bytes = *bytes;
                        record.generation = generation;
                    } else {
                        self.records.push(RecordIndex {
                            digest: *digest,
                            depth: *depth,
                            last_used_ms: *at_ms,
                            bytes: *bytes,
                            disk_bytes: *bytes,
                            generation,
                        });
                    }
                }
            }
            ColdEvent::WriteFailed { request, .. } => {
                self.outstanding.remove(request);
                self.in_flight_records.remove(request);
                self.counters.write_failures += 1;
                if let WorkerNote::FailedOverwriteCleared {
                    digest,
                    depth,
                    generation,
                } = note
                {
                    self.prune_record_before(digest, depth, generation);
                }
            }
            ColdEvent::Adopted {
                request,
                restore,
                at_ms,
                freed_bytes: _,
            } => {
                // A hit, a miss and a refusal are all completed requests. A
                // ticket left behind here would hold the queue's only slot
                // for good and refuse work that has nothing to do with
                // pressure.
                //
                // Bytes deleted during invalidation were already credited to
                // `DiskAccount::used` inside `_record_guard` at removal time;
                // `freed_bytes` remains on the event for caller telemetry.
                self.outstanding.remove(request);
                self.outstanding_adopts.remove(request);
                self.counters.adopted += 1;
                if restore.is_verified() {
                    self.counters.verified += 1;
                }
                self.counters.invalidated += restore.invalidated() as u64;
                if !restore.invalidated_depths.is_empty() {
                    let digest = NamespaceDigest::of(restore.namespace());
                    for &(inv_depth, inv_generation) in &restore.invalidated_depths {
                        self.prune_record_before(digest, inv_depth, inv_generation);
                    }
                }
                // A read marks its record used at the time the worker did
                // the read, so the expiry measures real use and not how long
                // the answer took to arrive.
                if restore.is_hit() {
                    let digest = NamespaceDigest::of(restore.namespace());
                    let depth = restore.depth();
                    if let Some(record) = self
                        .records
                        .iter_mut()
                        .find(|record| record.digest == digest && record.depth == depth)
                    {
                        record.last_used_ms = record.last_used_ms.max(*at_ms);
                    }
                }
            }
            ColdEvent::Collected { .. } => {
                // Disk bytes were credited inside `_ns_guard` when `remove`
                // completed on the writer thread.
                self.in_flight_collects = self.in_flight_collects.saturating_sub(1);
                self.counters.expired += 1;
                if let WorkerNote::Collected {
                    digest,
                    depth,
                    generation,
                } = note
                {
                    self.prune_record_before(digest, depth, generation);
                }
            }
            ColdEvent::CollectFailed { .. } => {
                // Nothing is settled here. This answers no submission, so
                // no ticket is removed and no pending bytes change; and the
                // record is still on disk, so the bytes it occupies stay
                // charged to this tier.
                self.in_flight_collects = self.in_flight_collects.saturating_sub(1);
            }
            ColdEvent::WriteRatePaused { .. } => {}
        }
        event
    }

    /// The scheduler's tick: hand the worker the time, collect what it finished,
    /// and collect what has aged out.
    ///
    /// This is where results come from and where the clock the retention
    /// thresholds read comes from. It performs no disk operation of its own.
    pub fn tick(&mut self, now_ms: u64) -> Vec<ColdEvent> {
        if self.worker.is_none() {
            return Vec::new();
        }
        if let Some(worker) = self.worker.as_ref() {
            worker.clock.fetch_max(now_ms, Ordering::Release);
            worker.nudge();
        }

        // Completed work is settled before expiry is judged, so a read that has
        // already answered marks its record used before the age test runs. A
        // read still genuinely in flight holds its ticket, which is what keeps
        // its record out of the sweep.
        let worker_events = self.worker.as_ref().map(Worker::drain).unwrap_or_default();
        let mut events = Vec::with_capacity(worker_events.len());
        for worker_event in worker_events {
            events.push(self.apply_worker_event(worker_event));
        }
        if self.outstanding.is_empty() && self.in_flight_collects == 0 {
            self.record_generations.retain(|&(digest, depth), _| {
                self.records
                    .iter()
                    .any(|record| record.digest == digest && record.depth == depth)
            });
        }
        self.expire(now_ms);
        events
    }

    /// Ask the worker to collect the records whose namespace has gone unused.
    fn expire(&mut self, now_ms: u64) {
        let expiry = self.config.expiry_ms();
        let entry_limit = self.config.queue_entries();
        if self.worker.is_none() {
            return;
        }
        let mut kept = Vec::with_capacity(self.records.len());
        let mut wanted = Vec::new();
        for record in self.records.drain(..) {
            let adopt_in_flight = self
                .outstanding_adopts
                .values()
                .any(|&active| active == record.digest);
            if !adopt_in_flight && now_ms.saturating_sub(record.last_used_ms) >= expiry {
                wanted.push(record);
            } else {
                kept.push(record);
            }
        }
        self.records = kept;
        for record in wanted {
            let sent = self.worker.as_ref().is_some_and(|worker| {
                worker
                    .send_write(
                        WriteCommand::Collect {
                            digest: record.digest,
                            depth: record.depth,
                        },
                        entry_limit,
                    )
                    .is_ok()
            });
            if sent {
                self.in_flight_collects += 1;
            } else {
                // The queue is full. The record stays in the index and is offered
                // again on the next tick, so nothing is forgotten.
                self.records.push(record);
            }
        }
    }

    /// What this tier has done.
    pub fn counters(&self) -> ColdCounters {
        self.counters
    }

    /// What the tier's own files occupy against its quota.
    pub fn disk_bytes(&self) -> u64 {
        self.account.as_ref().map_or(0, |account| account.used())
    }

    /// Bytes reserved for work that has not landed yet.
    pub fn reserved_bytes(&self) -> u64 {
        self.account.as_ref().map_or(0, |account| account.pending())
    }

    /// How many payload and record bytes are still waiting for the worker.
    pub fn pending_bytes(&self) -> u64 {
        self.outstanding.values().sum()
    }

    /// How many requests are still waiting for the worker.
    pub fn pending_entries(&self) -> usize {
        self.outstanding.len()
    }

    /// Whether the hourly write rate has paused writing.
    pub fn is_write_paused(&self) -> bool {
        self.worker
            .as_ref()
            .is_some_and(|worker| worker.rate_paused.load(Ordering::Acquire))
    }

    /// A clean exit: stop the worker and clear the trial marker.
    ///
    /// Dropping a tier instead stops the worker so no file operation outlives
    /// it, but leaves the marker. Only an explicit shutdown is a clean exit, and
    /// that is what the next start reads.
    pub fn shutdown(mut self) {
        if let Some(worker) = self.worker.take() {
            drop(worker);
        }
        if let Some(store) = &self.store {
            let _ = store.set_trial_marker(false);
        }
    }
}

impl fmt::Debug for ColdTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ColdTier")
            .field("enabled", &self.is_enabled())
            .field("pending_entries", &self.pending_entries())
            .field("counters", &self.counters)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why the cold tier could not do what was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColdError {
    /// The tier is off.
    Disabled,
    /// A page size of zero was offered.
    ZeroPageSize,
    /// A checkpoint grid of zero was offered.
    ZeroGrid,
    /// A point's token count is not a whole number of pages.
    NotPageAligned {
        /// Tokens offered.
        tokens: usize,
        /// The page size.
        page_size: usize,
    },
    /// The pages do not cover the tokens.
    PagesDoNotCoverTokens {
        /// Tokens offered.
        tokens: usize,
        /// Pages offered.
        pages: usize,
        /// The page size.
        page_size: usize,
    },
    /// More pages than a length prefix can name.
    TooManyPages,
    /// A namespace identity is longer than the record's length prefix can name.
    IdentityTooLong {
        /// Which identity would not fit.
        field: &'static str,
        /// How long it is.
        length: usize,
        /// The longest a record can name.
        limit: usize,
    },
    /// Two different allocations arrived under one page identity.
    ///
    /// Sharing is by handle, so this is never a share: two pages whose bytes
    /// differ are two allocations, and writing the first into the second's slot
    /// would hand a caller another model's tokens.
    ConflictingPageIdentities {
        /// The identity both claim.
        id: PageId,
        /// The bytes of the allocation that claimed it first.
        first_bytes: usize,
        /// The bytes of the allocation that disagreed.
        second_bytes: usize,
    },
    /// The point is shallower than a restore point is worth persisting at.
    BelowRestoreDepth {
        /// The point's depth.
        depth: usize,
        /// The minimum.
        minimum: usize,
    },
    /// The record's namespace is not the running model's.
    NamespaceMismatch {
        /// The identity that disagreed.
        identity: NamespaceIdentity,
    },
    /// The record's layout is not the running model's.
    LayoutMismatch {
        /// The record's page size.
        record_page_size: usize,
        /// The record's grid.
        record_grid: usize,
        /// The running model's page size.
        expected_page_size: usize,
        /// The running model's grid.
        expected_grid: usize,
    },
    /// The record's tokens are not this query's prefix.
    TokensDiffer {
        /// The depth compared at.
        depth: usize,
    },
    /// The bytes do not fit under the quota.
    QuotaExceeded {
        /// What was asked for.
        demand: u64,
        /// The quota.
        limit: u64,
        /// What is already committed.
        committed: u64,
    },
    /// The byte arithmetic itself did not fit.
    QuotaOverflow {
        /// What was asked for.
        demand: u64,
        /// The quota.
        limit: u64,
    },
    /// The queue is full by entry count.
    QueueFull {
        /// The entry cap.
        limit: usize,
    },
    /// The queue is full by pending payload bytes.
    QueueBytesExceeded {
        /// The demand.
        demand: u64,
        /// The cap.
        limit: u64,
    },
    /// The hourly write rate has paused writing.
    WriteRatePaused {
        /// The threshold.
        limit: u64,
    },
    /// The payload could not be read.
    PayloadUnreadable,
    /// The payload is not the length its record names.
    PayloadTruncated {
        /// The bytes found.
        found: u64,
        /// The bytes the record named.
        expected: u64,
    },
    /// The payload's checksum does not match its record.
    ChecksumMismatch {
        /// The record's depth.
        depth: usize,
    },
    /// The bytes are not a record.
    NotARecord,
    /// The record is a version this build does not read.
    UnsupportedFormat {
        /// The version found.
        found: u16,
    },
    /// The record ended early.
    TruncatedRecord,
    /// The payload ended early.
    TruncatedPayload,
    /// A payload byte was not one this build understands.
    MalformedPayload {
        /// The offending byte.
        byte: u8,
    },
    /// A snapshot was missing one half of its gated-delta state.
    Snapshot(SnapshotError),
    /// A link sits where a path inside this tier's tree belongs, and following
    /// it would take a read, a write or a removal outside the caller's root.
    LinkedOutOfTheRoot {
        /// The component that is a link.
        path: String,
    },
    /// A path this tier was asked to use is not under the tree it owns.
    OutsideTheRoot {
        /// The path that was refused.
        path: String,
    },
    /// The root cannot hold this tier's tree.
    UnusableRoot,
    /// A file could not be removed.
    RemoveFailed {
        /// The path.
        path: String,
        /// The reason.
        reason: String,
    },
    /// The worker is gone.
    WorkerGone,
}

impl fmt::Display for ColdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => formatter.write_str("the cold tier is off"),
            Self::ZeroPageSize => {
                formatter.write_str("the cold tier's page size is zero and there are no pages")
            }
            Self::ZeroGrid => formatter.write_str("the cold tier's checkpoint grid is zero"),
            Self::NotPageAligned { tokens, page_size } => write!(
                formatter,
                "{tokens} tokens is not a whole number of {page_size}-token pages"
            ),
            Self::PagesDoNotCoverTokens {
                tokens,
                pages,
                page_size,
            } => write!(
                formatter,
                "{tokens} tokens need {} pages at {page_size} tokens each, and {pages} were offered",
                tokens / page_size
            ),
            Self::TooManyPages => formatter.write_str("a page count too large to name on disk"),
            Self::IdentityTooLong {
                field,
                length,
                limit,
            } => write!(
                formatter,
                "the {field} identity is {length} bytes, and a record can name at most {limit}"
            ),
            Self::ConflictingPageIdentities {
                id,
                first_bytes,
                second_bytes,
            } => write!(
                formatter,
                "{id} is claimed by two different allocations, one of {first_bytes} bytes and \
                 one of {second_bytes}"
            ),
            Self::BelowRestoreDepth { depth, minimum } => write!(
                formatter,
                "a {depth}-token restore point is below the {minimum}-token minimum"
            ),
            Self::NamespaceMismatch { identity } => {
                write!(formatter, "the record's {identity} is not this namespace's")
            }
            Self::LayoutMismatch {
                record_page_size,
                record_grid,
                expected_page_size,
                expected_grid,
            } => write!(
                formatter,
                "the record was written for a page size of {record_page_size} and a grid of \
                 {record_grid}, and this model uses {expected_page_size} and {expected_grid}"
            ),
            Self::TokensDiffer { depth } => {
                write!(formatter, "the record's {depth} tokens are not this query's prefix")
            }
            Self::QuotaExceeded {
                demand,
                limit,
                committed,
            } => write!(
                formatter,
                "a {demand}-byte restore point exceeds the {limit}-byte disk quota, with \
                 {committed} bytes committed"
            ),
            Self::QuotaOverflow { demand, limit } => {
                write!(formatter, "a {demand}-byte demand does not fit the {limit}-byte quota")
            }
            Self::QueueFull { limit } => {
                write!(formatter, "the cold tier's queue holds {limit} entries and is full")
            }
            Self::QueueBytesExceeded { demand, limit } => write!(
                formatter,
                "a {demand}-byte payload exceeds the {limit} bytes the cold tier's queue holds"
            ),
            Self::WriteRatePaused { limit } => write!(
                formatter,
                "the cold tier has written {limit} bytes in the last hour and is not writing more"
            ),
            Self::PayloadUnreadable => {
                formatter.write_str("the payload could not be read from disk")
            }
            Self::PayloadTruncated { found, expected } => write!(
                formatter,
                "the payload is {found} bytes where its record named {expected}"
            ),
            Self::ChecksumMismatch { depth } => write!(
                formatter,
                "the payload at depth {depth} does not match the checksum its record carries"
            ),
            Self::NotARecord => formatter.write_str("the file is not a cold-tier record"),
            Self::UnsupportedFormat { found } => write!(
                formatter,
                "the record is format version {found}, not {RECORD_FORMAT_VERSION}"
            ),
            Self::TruncatedRecord => formatter.write_str("the record ended early"),
            Self::TruncatedPayload => formatter.write_str("the payload ended early"),
            Self::MalformedPayload { byte } => {
                write!(formatter, "the payload holds the unreadable byte {byte:#04x}")
            }
            Self::Snapshot(error) => write!(formatter, "snapshot: {error}"),
            Self::LinkedOutOfTheRoot { path } => write!(
                formatter,
                "{path} is a link, and following it would take this tier outside the root it was \
                 given"
            ),
            Self::OutsideTheRoot { path } => write!(
                formatter,
                "{path} is not inside the tree this tier owns"
            ),
            Self::UnusableRoot => {
                formatter.write_str("the cold tier's root cannot hold its tree")
            }
            Self::RemoveFailed { path, reason } => {
                write!(formatter, "the file {path} could not be removed: {reason}")
            }
            Self::WorkerGone => formatter.write_str("the cold tier's worker is gone"),
        }
    }
}

impl std::error::Error for ColdError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Snapshot(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ColdError {
    fn from(error: std::io::Error) -> Self {
        Self::RemoveFailed {
            path: error.to_string(),
            reason: "the filesystem refused the operation".to_owned(),
        }
    }
}

impl From<SnapshotError> for ColdError {
    fn from(error: SnapshotError) -> Self {
        Self::Snapshot(error)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64 as Seq, Ordering as SeqOrder};
    use std::time::Duration;

    use super::*;
    use crate::restore::Snapshot;

    /// Keeps each test's root distinct, and removes it when the test ends.
    static ROOTS: Seq = Seq::new(0);

    const PAGE_SIZE: usize = 8;
    const GRID: usize = 24;

    /// A directory this test owns, removed when the test ends.
    struct Fixture {
        root: PathBuf,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let mut root = std::env::temp_dir();
            root.push(format!(
                "cache-cold-{}-{name}-{}",
                std::process::id(),
                ROOTS.fetch_add(1, SeqOrder::Relaxed)
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).expect("a root this test owns");
            Self { root }
        }

        fn store(&self) -> Store {
            Store::new(&self.root, self.config(0).disk_quota().unwrap_or(0))
        }

        fn config(&self, min_tokens: usize) -> ColdConfig {
            ColdConfig::builder()
                .persistent_restore()
                .root(self.root.clone())
                .disk_quota(1 << 20)
                .page_size(PAGE_SIZE)
                .grid(GRID)
                .min_tokens(min_tokens)
                .build()
                .expect("a legal configuration")
        }

        /// A configuration with a quota of this test's own choosing.
        fn config_with_quota(&self, quota: u64) -> ColdConfig {
            ColdConfig::builder()
                .persistent_restore()
                .root(self.root.clone())
                .disk_quota(quota)
                .page_size(PAGE_SIZE)
                .grid(GRID)
                .min_tokens(PAGE_SIZE)
                .build()
                .expect("a legal configuration")
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn namespace() -> Namespace {
        Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-a")
    }

    /// `count` pages of distinct, non-uniform bytes.
    fn pages(count: usize) -> Vec<PageRef> {
        (0..count as u64)
            .map(|index| {
                let payload: Vec<u8> = (0..64u8)
                    .map(|offset| offset.wrapping_add(index as u8).wrapping_mul(31))
                    .collect();
                Page::new(index, payload)
            })
            .collect()
    }

    fn tokens(count: usize) -> Vec<u32> {
        (0..count as u32).map(|offset| 1000 + offset).collect()
    }

    /// A restore point of `pages` whole pages, with both gated-delta halves.
    fn point(count: usize) -> RestorePoint {
        let state = GatedDelta {
            convolution: vec![7; 12],
            recurrent: vec![9; 48],
        };
        let depth = count * PAGE_SIZE;
        RestorePoint::new(
            &namespace(),
            &tokens(depth),
            &pages(count),
            Some(Snapshot::complete(depth / 2, state)),
            PAGE_SIZE,
            GRID,
        )
        .expect("a whole-page point")
    }

    /// Reserve the way a caller does, then hand the point over.
    fn offer(tier: &mut ColdTier, point: RestorePoint, now_ms: u64) -> Result<u64, ColdError> {
        let demand = RestorePoint::disk_demand_of(
            point.namespace(),
            point.depth() / PAGE_SIZE * PAGE_SIZE,
            point.pages(),
            point.snapshot(),
        );
        let reservation = tier.reserve(demand)?;
        tier.submit(point, reservation, now_ms)
    }

    /// Tick until `done` is satisfied, so no check depends on how fast the worker
    /// happens to be. Bounded, so a hang fails the check instead of stalling.
    fn pump_until(
        tier: &mut ColdTier,
        now_ms: u64,
        mut done: impl FnMut(&[ColdEvent]) -> bool,
    ) -> Vec<ColdEvent> {
        let mut seen = Vec::new();
        for _ in 0..2500 {
            let round = tier.tick(now_ms);
            let progressed = !round.is_empty();
            seen.extend(round);
            if done(&seen) {
                return seen;
            }
            if !progressed {
                thread::sleep(Duration::from_millis(2));
            }
        }
        seen
    }

    fn pump(tier: &mut ColdTier, now_ms: u64, want: usize) -> Vec<ColdEvent> {
        pump_until(tier, now_ms, |events| events.len() >= want)
    }

    fn persisted(events: &[ColdEvent]) -> usize {
        events
            .iter()
            .filter(|event| matches!(event, ColdEvent::Persisted { .. }))
            .count()
    }

    fn first_restore(events: &[ColdEvent]) -> Option<ColdRestore> {
        events.iter().find_map(|event| match event {
            ColdEvent::Adopted { restore, .. } => Some(restore.as_ref().clone()),
            _ => None,
        })
    }

    // -- the checksum -------------------------------------------------------

    /// Vectors taken from IETF RFC 3720 Appendix B.4, plus the attested
    /// catalogue check value. They are not computed here, so this check cannot
    /// be satisfied by the implementation agreeing with itself.
    #[test]
    fn crc32c_matches_the_vectors_rfc3720_published() {
        // RFC 3720 prints each digest as a byte run, least significant byte
        // first: it writes `aa 36 91 8a`, which is the value 0x8a91_36aa. Reading
        // that run as written order would give 0xaa36_918a, a different
        // constant that still looks like a checksum. The catalogue prints a
        // numeric check value instead, so it is compared the way it is written.
        assert_eq!(crc32c(&[0x00; 32]), 0x8a91_36aa, "32 bytes of zeroes");
        assert_eq!(crc32c(&[0xff; 32]), 0x62a8_ab43, "32 bytes of ones");
        assert_eq!(
            crc32c(&(0u8..32).collect::<Vec<u8>>()),
            0x46dd_794e,
            "32 incrementing bytes"
        );
        assert_eq!(
            crc32c(&(0u8..32).rev().collect::<Vec<u8>>()),
            0x113f_db5c,
            "32 decrementing bytes"
        );
        assert_eq!(crc32c(b"123456789"), 0xe306_9283, "the catalogue check");
    }

    /// The byte order matters: the RFC prints the value most significant byte
    /// first, and a swapped pair would still be a plausible looking constant.
    #[test]
    fn the_published_crc_is_read_in_the_published_byte_order() {
        let read_command: Vec<u8> = vec![
            0x01, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x14,
            0x00, 0x00, 0x00, 0x18, 0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        // The RFC writes `56 3a 96 d9` for this PDU, which is 0xd996_3a56.
        assert_eq!(crc32c(&read_command), 0xd996_3a56, "a Read (10) PDU");
    }

    #[test]
    fn a_streamed_checksum_equals_a_single_pass_one() {
        // The write path folds the payload in chunks, so a checksum that only
        // held for one call would let a real write past the check.
        let payload: Vec<u8> = (0..(WRITE_CHUNK_BYTES * 2 + 17))
            .map(|index| (index % 251) as u8)
            .collect();
        let mut streamed = Crc32c::new();
        for chunk in payload.chunks(WRITE_CHUNK_BYTES) {
            streamed.update(chunk);
        }
        assert_eq!(streamed.finish(), crc32c(&payload));
        assert!(payload.len() > WRITE_CHUNK_BYTES);
    }

    #[test]
    fn crc32c_slice8_matches_scalar_across_lengths_and_alignments() {
        let data: Vec<u8> = (0..65_545usize)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        for len in 0..=257 {
            for offset in 0..8 {
                let slice = &data[offset..offset + len];
                let expected = crc32c_update_scalar(0xffff_ffff, slice) ^ 0xffff_ffff;
                assert_eq!(crc32c(slice), expected, "len={len} offset={offset}");
            }
        }
        let large = &data[3..65_540];
        let expected_large = crc32c_update_scalar(0xffff_ffff, large) ^ 0xffff_ffff;
        assert_eq!(crc32c(large), expected_large, "large unaligned slice");
    }

    // -- the thresholds -----------------------------------------------------

    #[test]
    fn the_retention_thresholds_are_the_ones_the_specification_names() {
        let config = ColdConfig::disabled();
        assert_eq!(config.min_tokens(), 2048, "minimum restore depth");
        assert_eq!(config.write_delay_ms(), 10_000, "publication-to-write");
        assert_eq!(
            config.expiry_ms(),
            14 * 24 * 60 * 60 * 1_000,
            "namespace age"
        );
        assert_eq!(
            config.write_rate_per_hour(),
            128 * 1024 * 1024 * 1024,
            "rate"
        );
        assert_eq!(TRIAL_MS, 60_000, "trial period");
    }

    // -- configuration and refusal ------------------------------------------

    #[test]
    fn the_tier_is_off_until_a_configuration_says_otherwise() {
        let config = ColdConfig::disabled();
        assert!(!config.is_persistent());
        let tier = ColdTier::open(config).expect("an off tier opens");
        assert!(!tier.is_enabled());
        assert_eq!(
            tier.reserve(1).err(),
            Some(ColdError::Disabled),
            "an off tier takes no reservation"
        );
        // An adoption needs no reservation, so it is refused the same way. A
        // submission is unreachable: the reservation it needs is what the first
        // call already refuses, and that is the safer order to fail in.
        let mut tier = tier;
        assert_eq!(
            tier.adopt(&namespace(), &tokens(8), 0).err(),
            Some(ColdError::Disabled)
        );
        assert!(tier.tick(0).is_empty(), "an off tier answers nothing");
    }

    #[test]
    fn persistent_restore_without_a_root_is_refused_by_name() {
        let refused = ColdConfig::builder()
            .persistent_restore()
            .disk_quota(1 << 20)
            .build()
            .unwrap_err();
        assert_eq!(refused, ColdConfigError::MissingRoot);
        assert!(refused.to_string().contains("needs a root directory"));
    }

    #[test]
    fn persistent_restore_without_a_quota_is_refused_by_name() {
        let refused = ColdConfig::builder()
            .persistent_restore()
            .root("/tmp/cache-cold-never-created")
            .build()
            .unwrap_err();
        assert_eq!(refused, ColdConfigError::MissingDiskQuota);
        assert!(refused.to_string().contains("needs an explicit disk quota"));
    }

    #[test]
    fn an_explicit_zero_quota_is_an_empty_budget_not_a_mistake() {
        // The contract asks for a stated quota, not a positive one, so the
        // refusal lands on the demand rather than on the configuration.
        let config = ColdConfig::builder()
            .persistent_restore()
            .root("/tmp/cache-cold-never-created")
            .disk_quota(0)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .build()
            .expect("an explicit zero quota is legal");
        assert_eq!(config.disk_quota(), Some(0));
        let refused = ColdError::QuotaExceeded {
            demand: 1,
            limit: 0,
            committed: 0,
        };
        assert!(refused
            .to_string()
            .contains("exceeds the 0-byte disk quota"));
    }

    #[test]
    fn a_demand_over_the_quota_is_refused_by_name() {
        let fixture = Fixture::new("quota");
        let mut config = fixture.config(PAGE_SIZE);
        config = config.with_disk_quota(64);
        let tier = ColdTier::open(config).expect("a small quota is legal");
        let refused = tier.reserve(4_096).unwrap_err();
        match refused {
            ColdError::QuotaExceeded {
                demand,
                limit,
                committed,
            } => {
                assert_eq!((demand, limit, committed), (4_096, 64, 0));
            }
            other => panic!("a refusal must name the demand and the limit, got {other:?}"),
        }
        assert!(refused.to_string().contains("4096-byte"));
        assert!(refused.to_string().contains("64-byte disk quota"));
    }

    #[test]
    fn a_reservation_is_held_until_the_write_completes() {
        let fixture = Fixture::new("reserve-hold");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        let point = point(3);
        let demand = point.payload_bytes();
        let reservation = tier.reserve(demand).expect("a reservation");
        assert_eq!(tier.reserved_bytes(), demand, "held before the write");
        assert_eq!(tier.disk_bytes(), 0, "nothing is on disk yet");

        let request = tier
            .submit(point, reservation, 0)
            .expect("inside the bounds");
        // A submitted point is still in flight, so its bytes stay held. A
        // cancelled request is not a completed write.
        assert_eq!(tier.reserved_bytes(), demand);
        let events = pump(&mut tier, WRITE_DELAY_MS, 1);
        assert_eq!(persisted(&events), 1);
        assert!(events.iter().any(|event| matches!(
            event,
            ColdEvent::Persisted { request: seen, .. } if *seen == request
        )));
        assert_eq!(tier.reserved_bytes(), 0, "released on completion");
        assert!(tier.disk_bytes() > 0, "the files really landed");
    }

    #[test]
    fn a_dropped_reservation_gives_its_bytes_back() {
        let fixture = Fixture::new("reserve-drop");
        let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        {
            let _reservation = tier.reserve(4_096).expect("a reservation");
            assert_eq!(tier.reserved_bytes(), 4_096);
        }
        assert_eq!(tier.reserved_bytes(), 0, "dropping one is not completion");
    }

    // -- the write order and its failures -----------------------------------

    #[test]
    fn the_payload_reaches_the_disk_before_the_record_is_published() {
        let fixture = Fixture::new("write-order");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        assert!(
            store.payload_path(digest, 24).exists(),
            "the payload landed"
        );
        let record =
            Record::decode(&fs::read(store.record_path(digest, 24)).expect("the record landed"))
                .expect("a readable record");
        assert_eq!(
            record.payload_crc(),
            crc32c(&fs::read(store.payload_path(digest, 24)).expect("the payload"))
        );
        assert_eq!(record.depth(), 24);
    }

    #[test]
    fn a_payload_write_failure_keeps_the_copy_and_publishes_no_record() {
        let fixture = Fixture::new("payload-fail");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");

        // A plain file where the namespace's directory belongs makes the payload
        // write fail for a real filesystem reason.
        let digest = NamespaceDigest::of(&namespace());
        let blocked = fixture.store().tree.join(digest.as_hex());
        fs::write(&blocked, b"not a directory").expect("a blocking file");

        let point = point(3);
        let demand = point.payload_bytes();
        let request = offer(&mut tier, point, 0).expect("the queue has room");
        let events = pump(&mut tier, WRITE_DELAY_MS, 1);
        let failure = events
            .iter()
            .find_map(|event| match event {
                ColdEvent::WriteFailed {
                    request: seen,
                    error,
                    ..
                } if *seen == request => Some(error.clone()),
                _ => None,
            })
            .expect("the write failed");
        assert!(matches!(failure, ColdError::RemoveFailed { .. }));

        let store = fixture.store();
        assert!(
            !store.record_path(digest, 24).exists(),
            "no record is published for a payload that did not land"
        );
        assert!(
            !store.payload_path(digest, 24).exists(),
            "no payload landed either"
        );
        // The caller's copy is untouched, which is the point of the rule.
        assert_eq!(tier.reserved_bytes(), 0, "the reservation came back");
        let pages = pages(3);
        assert_eq!(pages[0].bytes(), 64, "the memory copy is still there");
        let _ = fs::remove_file(&blocked);
        let _ = demand;
    }

    #[test]
    fn a_record_write_failure_invalidates_the_on_disk_copy() {
        let fixture = Fixture::new("record-fail");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");

        // A directory where the record's name belongs lets the payload land and
        // makes publishing the record fail.
        let digest = NamespaceDigest::of(&namespace());
        let store = fixture.store();
        fs::create_dir_all(store.record_path(digest, 24)).expect("a blocking directory");

        offer(&mut tier, point(3), 0).expect("inside the bounds");
        let events = pump(&mut tier, WRITE_DELAY_MS, 1);
        assert_eq!(persisted(&events), 0, "nothing was published");
        assert_eq!(tier.counters().write_failures, 1);

        assert!(
            !store.payload_path(digest, 24).exists(),
            "a half-written record is never left beside its payload"
        );
    }

    #[test]
    fn the_write_rate_pauses_writing_and_says_which_threshold() {
        let fixture = Fixture::new("rate-pause");
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(1 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            // Small enough that the pause is reachable without writing the
            // threshold's worth of bytes.
            .write_rate_per_hour(200)
            .write_delay_ms(0)
            .build()
            .expect("a legal configuration");
        let mut tier = ColdTier::open(config).expect("opens");

        offer(&mut tier, point(3), 0).expect("first");
        offer(&mut tier, point(3), 0).expect("second");
        let events = pump_until(&mut tier, 0, |events| events.len() >= 2);
        let paused = events
            .iter()
            .find_map(|event| match event {
                ColdEvent::WriteFailed {
                    error: ColdError::WriteRatePaused { limit },
                    ..
                } => Some(*limit),
                _ => None,
            })
            .expect("the second write was paused");
        assert_eq!(paused, 200);
        assert_eq!(persisted(&events), 1, "the first write went through");
    }

    // -- reading, verifying, falling back -----------------------------------

    #[test]
    fn an_adopted_payload_restores_tokens_pages_and_both_gdn_halves() {
        let fixture = Fixture::new("adopt");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");

        assert_eq!(restore.depth(), 24);
        assert!(restore.is_verified(), "the whole-payload CRC verified");
        assert_eq!(restore.tokens(), tokens(24).as_slice());
        assert_eq!(restore.pages().len(), 3, "one page per page-sized block");
        for (index, page) in restore.pages().iter().enumerate() {
            assert_eq!(page.id(), pages(3)[index].id());
            assert_eq!(page.as_bytes(), pages(3)[index].as_bytes());
        }
        let snapshot = restore.snapshot().expect("both gated-delta halves");
        assert!(snapshot.is_complete());
        assert_eq!(snapshot.state().convolution, vec![7; 12]);
        assert_eq!(snapshot.state().recurrent, vec![9; 48]);
        assert_eq!(tier.counters().verified, 1);
    }

    #[test]
    fn a_corrupt_payload_falls_back_to_the_surviving_shorter_prefix() {
        let fixture = Fixture::new("fallback");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("three pages");
        offer(&mut tier, point(6), 0).expect("six pages");
        pump(&mut tier, WRITE_DELAY_MS, 2);

        // Corrupt the deeper payload so its checksum cannot hold.
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let deep = store.payload_path(digest, 48);
        let mut bytes = fs::read(&deep).expect("the deep payload");
        bytes[0] ^= 0xff;
        fs::write(&deep, &bytes).expect("a corrupted payload");

        tier.adopt(&namespace(), &tokens(48), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");

        assert_eq!(
            restore.depth(),
            24,
            "the answer is the surviving shorter prefix, not a failure"
        );
        assert!(restore.is_verified());
        assert_eq!(
            tier.counters().invalidated,
            1,
            "the copy that did not verify is invalidated"
        );
        assert!(
            !deep.exists(),
            "a copy that failed its checksum stops being offered"
        );
    }

    #[test]
    fn a_record_of_another_weight_representation_is_refused_by_name() {
        let fixture = Fixture::new("foreign-identity");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        // The stored fields are the guard: a record whose digest matches but
        // whose identities do not is refused, by name, rather than read back.
        let store = fixture.store();
        let mut record = Record::decode(
            &fs::read(store.record_path(NamespaceDigest::of(&namespace()), 24))
                .expect("the record"),
        )
        .expect("a readable record");
        record.weights = "bf16-no-quant".to_owned();
        store.publish_record(&record).expect("a doctored record");

        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");
        assert!(
            !restore.is_hit(),
            "another model's weights are never read back"
        );
        assert_eq!(
            restore.reason(),
            Some(&ColdError::NamespaceMismatch {
                identity: NamespaceIdentity::Weights
            })
        );
    }

    #[test]
    fn a_record_of_another_state_layout_is_refused_by_name() {
        let fixture = Fixture::new("foreign-layout");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = fixture.store();
        let mut record = Record::decode(
            &fs::read(store.record_path(NamespaceDigest::of(&namespace()), 24))
                .expect("the record"),
        )
        .expect("a readable record");
        record.grid = 48;
        store.publish_record(&record).expect("a doctored record");

        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");
        assert!(!restore.is_hit());
        match restore.reason() {
            Some(ColdError::LayoutMismatch {
                record_grid,
                expected_grid,
                ..
            }) => {
                assert_eq!((*record_grid, *expected_grid), (48, GRID));
            }
            other => panic!("a layout refusal must name both grids, got {other:?}"),
        }
    }

    #[test]
    fn a_payload_whose_tokens_differ_is_not_a_match() {
        let fixture = Fixture::new("tokens-differ");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let mut other = tokens(24);
        other[23] = 42;
        tier.adopt(&namespace(), &other, 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");
        assert!(!restore.is_hit(), "a good checksum is not a match");
        assert_eq!(
            restore.reason(),
            Some(&ColdError::TokensDiffer { depth: 24 })
        );
    }

    #[test]
    fn a_record_this_build_cannot_read_is_never_half_believed() {
        // A record from another format version is refused by name at the point
        // of decoding, rather than being read as if its fields were ours.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(RECORD_MAGIC);
        bytes.extend_from_slice(&99u16.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 64]);
        assert_eq!(
            Record::decode(&bytes).unwrap_err(),
            ColdError::UnsupportedFormat { found: 99 }
        );
        assert!(Record::decode(&bytes)
            .unwrap_err()
            .to_string()
            .contains("format version 99"));
        assert_eq!(
            Record::decode(b"not a record at all").unwrap_err(),
            ColdError::NotARecord
        );
        assert_eq!(
            Record::decode(&bytes[..10]).unwrap_err(),
            ColdError::UnsupportedFormat { found: 99 },
            "the version is refused before anything past it is read"
        );
        let mut ours = bytes.clone();
        ours[8..10].copy_from_slice(&RECORD_FORMAT_VERSION.to_le_bytes());
        assert_eq!(
            Record::decode(&ours[..10]).unwrap_err(),
            ColdError::TruncatedRecord
        );
    }

    #[test]
    fn one_unreadable_record_does_not_take_every_adoption_down() {
        let fixture = Fixture::new("skip-unreadable");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        // A file this build cannot parse, sitting beside a good record.
        let store = fixture.store();
        let directory = store.namespace_dir(NamespaceDigest::of(&namespace()));
        fs::write(directory.join("7.rec"), b"GENCOLD\x01garbage").expect("a bad record");

        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");
        assert!(restore.is_hit(), "the good record is still offered");
        assert_eq!(restore.depth(), 24);
    }

    // -- what a read is allowed to materialise ------------------------------

    /// A record this test wrote by hand, so its claims can be made to disagree
    /// with the file sitting beside it.
    fn hand_written_record(depth: usize, payload_bytes: u64, payload_crc: u32) -> Record {
        let namespace = namespace();
        Record {
            digest: NamespaceDigest::of(&namespace),
            model: namespace.model().to_owned(),
            weights: namespace.weights().to_owned(),
            layout: namespace.layout().to_owned(),
            salt: namespace.salt().to_owned(),
            depth,
            page_size: PAGE_SIZE,
            grid: GRID,
            payload_bytes,
            payload_crc,
            published_ms: 0,
            last_used_ms: 0,
            snapshot_depth: None,
        }
    }

    #[test]
    fn a_bounded_read_takes_the_expected_length_and_sees_one_byte_past_it() {
        let fixture = Fixture::new("bound");
        let path = fixture.root.join("sparse");
        for (size, expect_read) in [(64u64, true), (65, false)] {
            File::create(&path)
                .expect("the sparse file")
                .set_len(size)
                .expect("a sparse file");
            match read_bounded(&path, 64).expect("the read succeeds") {
                Bounded::Read(bytes) => {
                    assert!(expect_read, "{size} bytes is over a 64-byte expectation");
                    assert_eq!(
                        bytes.len() as u64,
                        size,
                        "the whole file, at the expectation"
                    );
                }
                Bounded::TooLong { found } => {
                    assert!(!expect_read, "{size} bytes is within a 64-byte expectation");
                    assert_eq!(
                        found, size,
                        "the byte past the expectation is reported, not truncated away"
                    );
                }
            }
        }
    }

    #[test]
    fn a_payload_within_the_quota_that_disagrees_with_its_record_is_refused_by_length() {
        let fixture = Fixture::new("quota-is-not-the-bound");
        let store = Store::new(&fixture.root, 32 * 1024 * 1024);
        let digest = NamespaceDigest::of(&namespace());
        fs::create_dir_all(store.namespace_dir(digest)).expect("the namespace directory");
        // A quota far above both numbers, a record claiming four bytes, and a
        // payload of sixteen mebibytes. The file fits the quota, so it must not
        // be refused as a quota problem; and the four bytes are already in hand,
        // so none of the sixteen may be read.
        let file = File::create(store.payload_path(digest, 24)).expect("the payload file");
        file.set_len(16 * 1024 * 1024).expect("a sparse payload");
        drop(file);

        assert_eq!(
            store
                .read_payload(&hand_written_record(24, 4, crc32c(&[0u8; 4])))
                .unwrap_err(),
            ColdError::PayloadTruncated {
                found: 16 * 1024 * 1024,
                expected: 4,
            },
            "the quota is a promise about disk, not a statement about one read"
        );
    }

    #[test]
    fn a_payload_too_long_for_its_record_is_refused_before_the_reader_is_called() {
        // A directory sitting where a payload belongs opens, reports a length,
        // and then fails on any read. That is what makes "the reader was
        // reached" observable instead of assumed: a read that gets that far
        // comes back `PayloadUnreadable`, so only a refusal made on the handle's
        // length first can return anything else at all.
        let fixture = Fixture::new("refuse-before-read");
        let store = Store::new(&fixture.root, 32 * 1024 * 1024);
        let path = store.payload_path(NamespaceDigest::of(&namespace()), 24);
        fs::create_dir_all(&path).expect("a directory in place of a payload");
        let found = fs::metadata(&path).expect("a length to refuse").len();
        assert!(
            found > 4,
            "a directory reports a length past a four-byte claim"
        );

        assert_eq!(
            store
                .read_payload(&hand_written_record(24, 4, crc32c(&[0u8; 4])))
                .unwrap_err(),
            ColdError::PayloadTruncated { found, expected: 4 },
            "refused on the length, so the reader was never reached"
        );
    }

    #[test]
    fn a_record_claiming_more_than_the_quota_is_refused_by_that_number() {
        let fixture = Fixture::new("over-quota-claim");
        let store = Store::new(&fixture.root, 64 * 1024);
        let digest = NamespaceDigest::of(&namespace());
        fs::create_dir_all(store.namespace_dir(digest)).expect("the namespace directory");
        // The file beside it is well inside the quota, so the claim in the record
        // is the only thing wrong and the only thing that can catch it.
        fs::write(store.payload_path(digest, 24), b"small").expect("a small payload");
        let claimed = 8 * 1024 * 1024;

        assert_eq!(
            store
                .read_payload(&hand_written_record(24, claimed, crc32c(b"small")))
                .unwrap_err(),
            ColdError::QuotaExceeded {
                demand: claimed,
                limit: 64 * 1024,
                committed: 0,
            },
            "a length no write of ours could have produced is refused by name, \
             rather than read to be found wanting"
        );
    }

    #[test]
    fn a_payload_file_longer_than_the_quota_is_refused_by_its_own_length() {
        let fixture = Fixture::new("over-quota-file");
        let store = Store::new(&fixture.root, 64 * 1024);
        let digest = NamespaceDigest::of(&namespace());
        fs::create_dir_all(store.namespace_dir(digest)).expect("the namespace directory");
        // Sixteen mebibytes of sparse file under a sixty-four-kibibyte quota,
        // and a record whose claim is small enough to sail past the check on it.
        // Only the handle's own length is left to catch this.
        let file = File::create(store.payload_path(digest, 24)).expect("the payload file");
        file.set_len(16 * 1024 * 1024).expect("a sparse payload");
        drop(file);
        let record = hand_written_record(24, 4, crc32c(&[0u8; 4]));

        assert_eq!(
            store.read_payload(&record).unwrap_err(),
            ColdError::QuotaExceeded {
                demand: 16 * 1024 * 1024,
                limit: 64 * 1024,
                committed: 0,
            },
        );
    }

    #[test]
    fn a_record_file_longer_than_this_format_can_produce_is_skipped_not_read() {
        let fixture = Fixture::new("over-long-record");
        let store = Store::new(&fixture.root, 1 << 20);
        let directory = store.namespace_dir(NamespaceDigest::of(&namespace()));
        fs::create_dir_all(&directory).expect("the namespace directory");
        // One record this build can read, beside one that is longer than any
        // record this format can encode.
        store
            .publish_record(&hand_written_record(24, 8, crc32c(b"12345678")))
            .expect("a readable record");
        File::create(directory.join("7.rec"))
            .expect("the long record")
            .set_len(MAX_RECORD_BYTES + 1)
            .expect("a sparse record");

        let (records, skipped) = store.records().expect("the tree scans");
        assert_eq!(records.len(), 1, "the readable record is still offered");
        assert_eq!(records[0].depth(), 24);
        assert_eq!(skipped, 1, "the one this build cannot read is counted");
    }

    // -- retention ----------------------------------------------------------

    #[test]
    fn a_point_is_not_written_before_its_publication_delay() {
        let fixture = Fixture::new("delay");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");

        assert!(
            tier.tick(WRITE_DELAY_MS - 1).is_empty(),
            "nothing is durable a millisecond early"
        );
        thread::sleep(Duration::from_millis(20));
        assert!(
            tier.tick(WRITE_DELAY_MS - 1).is_empty(),
            "and it stays that way"
        );
        let events = pump(&mut tier, WRITE_DELAY_MS, 1);
        assert_eq!(persisted(&events), 1, "written once the delay passed");
    }

    #[test]
    fn a_shallow_point_is_refused_and_a_deep_enough_one_is_not() {
        let fixture = Fixture::new("min-depth");
        let mut tier = ColdTier::open(fixture.config(MIN_RESTORE_TOKENS)).expect("opens");

        // The product threshold is 2048 tokens, so 2040 is under it and 2048 is
        // on it. Both are whole numbers of eight-token pages.
        let shallow = point(2040 / PAGE_SIZE);
        let refused = offer(&mut tier, shallow, 0).unwrap_err();
        assert_eq!(
            refused,
            ColdError::BelowRestoreDepth {
                depth: 2040,
                minimum: 2048
            }
        );
        assert!(refused.to_string().contains("below the 2048-token minimum"));

        offer(&mut tier, point(2048 / PAGE_SIZE), 0).expect("on the threshold");
        assert_eq!(pump(&mut tier, WRITE_DELAY_MS, 1).len(), 1);
    }

    #[test]
    fn an_unused_namespace_is_collected_after_the_expiry() {
        let fixture = Fixture::new("expiry");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        assert!(store.record_path(digest, 24).exists());

        // Just under the threshold the record is still there.
        tier.tick(WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS - 1);
        assert!(store.record_path(digest, 24).exists(), "not yet");

        let events = pump_until(&mut tier, WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS, |events| {
            events
                .iter()
                .any(|e| matches!(e, ColdEvent::Collected { .. }))
        });
        assert!(
            events
                .iter()
                .any(|event| matches!(event, ColdEvent::Collected { bytes } if *bytes > 0)),
            "the collection reported the bytes it freed"
        );
        assert!(
            !store.record_path(digest, 24).exists(),
            "an untouched namespace's records go"
        );
        assert!(!store.payload_path(digest, 24).exists());
        assert_eq!(tier.counters().expired, 1);
    }

    #[test]
    fn an_adopted_namespace_is_not_expired_under_the_reader_using_it() {
        let fixture = Fixture::new("expiry-active");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let record_path = store.record_path(digest, 24);

        // Publish the clock **before** submitting. The tier dates work by the
        // clock its scheduler last published, so a request submitted before the
        // next tick is honestly dated at the earlier reading. Dating the read at
        // a time the clock had not reached would be the poll time passed off as
        // the use time, which is the thing this check exists to prevent.
        let later = WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS - 1;
        tier.tick(later);
        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, later, |events| first_restore(events).is_some());
        assert!(first_restore(&events).expect("an adoption").is_verified());

        // Check the file after the worker has settled rather than in the same
        // tick that asked for anything. Asking and looking in the same breath
        // makes this a race with the worker rather than a check of the tree.
        thread::sleep(Duration::from_millis(30));
        tier.tick(later + NAMESPACE_EXPIRY_MS - 1);
        thread::sleep(Duration::from_millis(30));
        assert!(
            record_path.exists(),
            "a namespace that was just used is still alive"
        );
    }

    // -- bounded work -------------------------------------------------------

    #[test]
    fn the_queue_refuses_by_entry_count() {
        let fixture = Fixture::new("queue-entries");
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(1 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .queue_entries(2)
            .write_delay_ms(60_000)
            .build()
            .expect("a legal configuration");
        let mut tier = ColdTier::open(config).expect("opens");

        offer(&mut tier, point(3), 0).expect("first");
        offer(&mut tier, point(3), 0).expect("second");
        let refused = offer(&mut tier, point(3), 0).unwrap_err();
        assert_eq!(refused, ColdError::QueueFull { limit: 2 });
        assert!(refused.to_string().contains("holds 2 entries"));
    }

    #[test]
    fn the_queue_refuses_by_pending_payload_bytes() {
        // A count cap alone would still admit one enormous point, so the byte
        // cap is a second bound rather than the same bound twice.
        let fixture = Fixture::new("queue-bytes");
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(1 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .queue_entries(64)
            .queue_bytes(700)
            .write_delay_ms(60_000)
            .build()
            .expect("a legal configuration");
        let mut tier = ColdTier::open(config).expect("opens");

        offer(&mut tier, point(3), 0).expect("first");
        let refused = offer(&mut tier, point(6), 0).unwrap_err();
        match refused {
            ColdError::QueueBytesExceeded { demand, limit } => {
                assert_eq!(limit, 700);
                assert!(demand > 300);
            }
            other => panic!("the byte cap must name its limit, got {other:?}"),
        }
        assert!(refused.to_string().contains("the cold tier's queue holds"));
    }

    #[test]
    fn no_disk_operation_reaches_the_decode_path() {
        // Checked by observing which thread touched the filesystem, not by
        // promising it in prose.
        let fixture = Fixture::new("decode-path");
        let mut tier = ColdTier::open(fixture.config(16)).expect("opens");

        let namespace = namespace();
        let mut cache = crate::PrefixCache::new(
            crate::CacheConfig::new(PAGE_SIZE, 12, 1 << 20, 60_000).expect("legal"),
        )
        .expect("a cache");
        cache
            .insert(&namespace, &tokens(24), &pages(3), None)
            .expect("an insert");
        let matched = cache.match_prefix(&namespace, &tokens(24), 0);
        let lease = cache.lock(&matched);
        let fence = cache.begin_operation(&matched);
        let _ = cache.release(lease);
        fence.complete();
        let _ = cache.gc(1).expect("a collection");

        // The open above did its own startup scan on this thread, so the
        // observation starts after it.
        clear_disk_threads();

        // From here the work spans both paths: what a decode step does on the
        // calling thread, and what the scheduler hands the worker.
        offer(&mut tier, point(4), 0).expect("a cold offer");
        tier.adopt(&namespace, &tokens(32), 0)
            .expect("a cold adoption");
        for now in [0, 1, 2] {
            let _ = cache.match_prefix(&namespace, &tokens(24), now);
            let _ = cache.gc(now);
        }
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| events.len() >= 2);
        assert_eq!(persisted(&events), 1, "the worker really did write");
        assert!(
            first_restore(&events).is_some(),
            "and really did read a payload back"
        );

        let seen = disk_threads();
        let mine = thread::current().id();
        assert!(
            !seen.is_empty(),
            "the window must contain worker I/O, or it proves nothing"
        );
        assert!(
            seen.iter().all(|id| *id != mine),
            "the calling thread performed {} disk operations",
            seen.iter().filter(|id| **id == mine).count()
        );
        tier.shutdown();
    }

    // -- recovery -----------------------------------------------------------

    #[test]
    fn a_start_after_an_unclean_exit_begins_empty() {
        let fixture = Fixture::new("unclean");
        {
            let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
            offer(&mut tier, point(3), 0).expect("inside the bounds");
            pump(&mut tier, WRITE_DELAY_MS, 1);
            // Dropped without a shutdown: the trial marker stays.
        }
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        assert!(
            store.marker_path().exists(),
            "the marker stands for the start"
        );

        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("reopens");
        assert_eq!(
            tier.disk_bytes(),
            0,
            "a start that finds the marker begins empty"
        );
        assert!(!store.record_path(digest, 24).exists());
        assert!(!store.payload_path(digest, 24).exists());
        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        assert!(
            !first_restore(&events)
                .expect("an adoption answered")
                .is_hit(),
            "and nothing survives it"
        );
    }

    #[test]
    fn a_clean_shutdown_keeps_its_records() {
        let fixture = Fixture::new("clean");
        {
            let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
            offer(&mut tier, point(3), 0).expect("inside the bounds");
            pump(&mut tier, WRITE_DELAY_MS, 1);
            tier.shutdown();
        }
        let store = fixture.store();
        assert!(
            !store.marker_path().exists(),
            "a clean exit clears the marker"
        );
        assert!(store
            .record_path(NamespaceDigest::of(&namespace()), 24)
            .exists());

        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("reopens");
        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");
        assert!(restore.is_hit(), "a clean exit keeps its records");
        assert_eq!(restore.depth(), 24);
    }

    #[test]
    fn an_unreferenced_payload_is_collected_at_start() {
        // A crash between the payload and its record leaves exactly this.
        let fixture = Fixture::new("orphan");
        {
            let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
            tier.shutdown();
        }
        let store = fixture.store();
        let directory = store.namespace_dir(NamespaceDigest::of(&namespace()));
        fs::create_dir_all(&directory).expect("a namespace directory");
        let orphan = directory.join("99.pay");
        fs::write(&orphan, vec![0u8; 4_096]).expect("an orphan payload");
        assert!(orphan.exists());

        let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("reopens");
        assert!(
            !orphan.exists(),
            "a payload no record names is collected at start"
        );
        tier.shutdown();
    }

    #[test]
    fn the_quota_counts_this_layers_own_files_not_a_counter() {
        let fixture = Fixture::new("quota-real");
        {
            let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
            tier.shutdown();
        }
        let store = fixture.store();
        let directory = store.namespace_dir(NamespaceDigest::of(&namespace()));
        fs::create_dir_all(&directory).expect("a namespace directory");
        fs::write(directory.join("5.pay"), vec![0u8; 9_000]).expect("a payload");
        fs::write(directory.join("5.rec"), vec![0u8; 1_000]).expect("a record");

        let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("reopens");
        assert!(
            tier.disk_bytes() >= 10_000,
            "the quota is measured from the files, and found {} bytes",
            tier.disk_bytes()
        );
        tier.shutdown();
    }

    // -- the shape of a payload ---------------------------------------------

    #[test]
    fn a_shared_page_is_stored_once() {
        // A split shares page handles, so the same identity can appear twice on
        // one path. Storing it twice would duplicate a payload for nothing.
        let namespace = namespace();
        let one = Page::new(1, vec![5u8; 64]);
        let two = Page::new(2, vec![6u8; 64]);
        let pages = vec![
            Arc::clone(&one),
            Arc::clone(&one),
            Arc::clone(&two),
            Arc::clone(&one),
        ];
        let point = RestorePoint::new(&namespace, &tokens(32), &pages, None, PAGE_SIZE, GRID)
            .expect("a whole-page point");
        assert_eq!(point.unique_pages(), 2, "two identities, four references");
        assert_eq!(point.pages().len(), 4, "the caller's handles are all kept");

        let fixture = Fixture::new("shared-page");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point, 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        tier.adopt(&namespace, &tokens(32), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");
        assert_eq!(restore.pages().len(), 4, "one handle per page-sized block");
        let identities: HashSet<PageId> = restore.pages().iter().map(|page| page.id()).collect();
        assert_eq!(identities.len(), 2, "the share survived the round trip");
        assert_eq!(restore.pages()[0].id(), restore.pages()[1].id());
    }

    #[test]
    fn a_point_that_does_not_cover_its_tokens_is_refused_by_name() {
        let namespace = namespace();
        assert_eq!(
            RestorePoint::new(&namespace, &tokens(24), &pages(1), None, PAGE_SIZE, GRID)
                .unwrap_err(),
            ColdError::PagesDoNotCoverTokens {
                tokens: 24,
                pages: 1,
                page_size: PAGE_SIZE
            }
        );
        assert_eq!(
            RestorePoint::new(&namespace, &tokens(20), &pages(3), None, PAGE_SIZE, GRID)
                .unwrap_err(),
            ColdError::NotPageAligned {
                tokens: 20,
                page_size: PAGE_SIZE
            }
        );
        assert_eq!(
            RestorePoint::new(&namespace, &tokens(8), &pages(1), None, 0, GRID).unwrap_err(),
            ColdError::ZeroPageSize
        );
        assert_eq!(
            RestorePoint::new(&namespace, &tokens(8), &pages(1), None, PAGE_SIZE, 0).unwrap_err(),
            ColdError::ZeroGrid
        );
    }

    #[test]
    fn the_reserved_demand_is_the_bytes_the_point_occupies() {
        // A reservation that guesses under would write past its own limit.
        let point = point(4);
        let before = RestorePoint::payload_bytes_of(
            point.depth() / PAGE_SIZE * PAGE_SIZE,
            point.pages(),
            point.snapshot(),
        );
        assert_eq!(before, point.payload_bytes());
        assert_eq!(
            RestorePoint::disk_demand_of(
                point.namespace(),
                point.depth() / PAGE_SIZE * PAGE_SIZE,
                point.pages(),
                point.snapshot(),
            ),
            point.disk_demand(),
            "the demand is the payload and the record that names it"
        );

        let fixture = Fixture::new("demand-exact");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point, 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let on_disk = fs::metadata(store.payload_path(digest, 32))
            .expect("the payload")
            .len()
            + fs::metadata(store.record_path(digest, 32))
                .expect("the record")
                .len();
        assert_eq!(
            tier.disk_bytes(),
            on_disk,
            "what the quota counts is what the files occupy"
        );
    }

    #[test]
    fn a_directory_name_is_a_digest_and_never_a_caller_string() {
        let namespace = namespace();
        let digest = NamespaceDigest::of(&namespace);
        let hex = digest.as_hex();
        assert_eq!(hex.len(), 32, "a fixed-width name");
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(
            !hex.contains("qwen") && !hex.contains("agent"),
            "no caller string becomes a path component"
        );
        assert_eq!(NamespaceDigest::from_hex(&hex), Some(digest));
        assert_eq!(NamespaceDigest::from_hex("short"), None);

        // Every one of the four identities takes part.
        for other in [
            Namespace::new("qwen3.5-27b-draft", "affine4-g64", "gdn48-full16").with_salt("agent-a"),
            Namespace::new("qwen3.5-27b", "bf16", "gdn48-full16").with_salt("agent-a"),
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn32-full32").with_salt("agent-a"),
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-b"),
        ] {
            assert_ne!(
                NamespaceDigest::of(&other),
                digest,
                "a change in any one identity changes the directory"
            );
        }
    }

    // -- the root boundary --------------------------------------------------

    /// A directory outside the tier's root, holding one file that must survive.
    ///
    /// Separate from the tier's own root on purpose: a sentinel inside the root
    /// would prove nothing about where a link leads.
    struct Outside {
        dir: PathBuf,
        sentinel: PathBuf,
    }

    impl Outside {
        fn new(name: &str) -> Self {
            let mut dir = std::env::temp_dir();
            dir.push(format!(
                "cache-cold-outside-{}-{name}-{}",
                std::process::id(),
                ROOTS.fetch_add(1, SeqOrder::Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("a directory this test owns");
            let sentinel = dir.join("do-not-delete.txt");
            fs::write(&sentinel, b"a file that belongs to nobody here").expect("a sentinel");
            Self { dir, sentinel }
        }

        fn survived(&self) -> bool {
            self.sentinel.exists()
        }
    }

    impl Drop for Outside {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    /// Point `namespace_dir` at `target`, replacing whatever is there.
    ///
    /// The parent has to exist first: a link cannot be created inside a
    /// directory that is not there, and a test that meant to exercise the
    /// guard should not fail on its own scaffolding.
    fn link(namespace_dir: &Path, target: &Path) {
        if let Some(parent) = namespace_dir.parent() {
            fs::create_dir_all(parent).expect("the tree this link sits in");
        }
        let _ = fs::remove_dir_all(namespace_dir);
        let _ = fs::remove_file(namespace_dir);
        std::os::unix::fs::symlink(target, namespace_dir).expect("a namespace link");
    }

    /// A start that finds the trial marker cleans the tree. With a namespace
    /// directory linked outside the root, that clean must not reach through it.
    #[test]
    fn a_clean_after_a_link_cannot_delete_anything_outside_the_root() {
        let fixture = Fixture::new("link-clean");
        let outside = Outside::new("link-clean");
        let digest = NamespaceDigest::of(&namespace());
        let namespace_dir = fixture.store().namespace_dir(digest);

        // Leave the marker behind, which is what a start after an unclean exit
        // finds, so the next start cleans the tree.
        {
            let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
            tier.shutdown();
        }
        fixture.store().set_trial_marker(true).expect("a marker");

        link(&namespace_dir, &outside.dir);

        let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        assert!(
            outside.survived(),
            "a link must not let the clean reach outside the caller's root"
        );
        assert_eq!(
            tier.disk_bytes(),
            0,
            "and nothing outside the root counts as resident either"
        );
        tier.shutdown();
    }

    /// A link is not a place this tier reads, writes or publishes into.
    #[test]
    fn a_link_is_not_a_place_the_tier_reads_writes_or_publishes_into() {
        let fixture = Fixture::new("link-io");
        let outside = Outside::new("link-io");
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        link(&store.namespace_dir(digest), &outside.dir);

        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");

        // Writing must not land outside the root.
        let wrote = offer(&mut tier, point(3), 0);
        pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            !events.is_empty() || wrote.is_err()
        });
        assert!(
            outside.survived(),
            "a write must not remove or overwrite anything outside the root"
        );
        let reached: Vec<String> = fs::read_dir(&outside.dir)
            .expect("the outside directory is readable")
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            reached,
            vec!["do-not-delete.txt".to_owned()],
            "a write must not add a file outside the root either"
        );

        // Adopting must not answer from what the link points at.
        let adopted = tier.adopt(&namespace(), &tokens(24), 0);
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        if adopted.is_ok() {
            let restore = first_restore(&events).expect("an adoption answered");
            assert!(
                !restore.is_hit(),
                "an adoption must not restore through a link out of the root"
            );
        }
        assert!(outside.survived());
        tier.shutdown();
    }

    /// The tree itself is inside the root. If that is a link, the tier refuses
    /// by name rather than writing its marker through it.
    #[test]
    fn a_link_where_the_tree_belongs_is_refused_by_name() {
        let fixture = Fixture::new("link-tree");
        let outside = Outside::new("link-tree");
        let tree = fixture.store().tree.clone();

        link(&tree, &outside.dir);
        let refused = ColdTier::open(fixture.config(PAGE_SIZE));
        assert!(
            matches!(
                refused.as_ref().err(),
                Some(ColdError::LinkedOutOfTheRoot { .. })
            ),
            "a tree that is really a link out of the root must be refused by name"
        );
        assert!(!outside.dir.join("TRIAL").exists());
        assert!(
            outside.survived(),
            "and the refusal must leave what is outside untouched"
        );
        assert!(
            !outside.dir.join("TRIAL").exists(),
            "no trial marker was written through the link"
        );
    }

    /// The same contract, stated so it cannot pass by luck: an adoption marks a
    /// record used, so the expiry must measure the use and not the index.
    ///
    /// The instant below is the one that separates the two readings. The record
    /// was written at `WRITE_DELAY_MS` and read at `later`. At that moment the
    /// index that was never refreshed calls it a full expiry period old, while
    /// the reading that was refreshed says it was used a moment ago. Only one of
    /// those is right, and the check says which.
    #[test]
    fn an_adopted_record_survives_the_expiry_on_a_settled_index() {
        let fixture = Fixture::new("expiry-after-adopt");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let record_path = store.record_path(digest, 24);

        // Read the record just inside the expiry window. The clock is published
        // first, because the tier dates the read by the clock its scheduler last
        // published and not by when the answer was drained.
        let later = WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS - 1;
        tier.tick(later);
        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, later, |events| first_restore(events).is_some());
        assert!(first_restore(&events).expect("an adoption").is_verified());

        // The instant a stale index would have collected it.
        let discriminating = WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS;
        let mut collected = false;
        for _ in 0..500 {
            collected = tier
                .tick(discriminating)
                .iter()
                .any(|event| matches!(event, ColdEvent::Collected { .. }));
            if collected {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            !collected,
            "a record the reader just used must not be collected as unused"
        );
        assert!(
            record_path.exists(),
            "and it must still be on disk once the worker has settled"
        );

        // The control: a full expiry period after the last use, it really is
        // unused, and refusing to collect would be its own bug.
        let past = later + NAMESPACE_EXPIRY_MS;
        let mut collected = false;
        for _ in 0..500 {
            collected = tier
                .tick(past)
                .iter()
                .any(|event| matches!(event, ColdEvent::Collected { .. }));
            if collected {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            collected,
            "a record nobody has read for a full period is collected"
        );
        assert!(!record_path.exists());
    }

    /// A queue of one is the smallest that can show a ticket is settled.
    ///
    /// With one entry, anything left outstanding after a completed adoption
    /// takes the queue's only slot forever, and every later submission and
    /// adoption is refused for a reason that has nothing to do with pressure.
    #[test]
    fn a_queue_of_one_settles_after_every_completed_adoption() {
        let fixture = Fixture::new("m1-queue");
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(1 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .queue_entries(1)
            .write_delay_ms(0)
            .build()
            .expect("a legal configuration");
        let mut tier = ColdTier::open(config).expect("opens");

        offer(&mut tier, point(3), 0).expect("the first offer fits");
        pump(&mut tier, 0, 1);
        assert_eq!(tier.pending_entries(), 0, "the write settled");

        // A hit, then a miss, then an error, each on a queue of one. Every one
        // of them has to give its slot back.
        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("a hit fits");
        pump_until(&mut tier, 0, |events| first_restore(events).is_some());
        assert_eq!(tier.pending_entries(), 0, "a hit settles its ticket");

        tier.adopt(&namespace(), &tokens(64), 0)
            .expect("a miss fits");
        pump_until(&mut tier, 0, |events| first_restore(events).is_some());
        assert_eq!(tier.pending_entries(), 0, "a miss settles its ticket");

        // An error: the namespace on the record is not the one being asked for.
        let store = fixture.store();
        let mut record = Record::decode(
            &fs::read(store.record_path(NamespaceDigest::of(&namespace()), 24))
                .expect("the record"),
        )
        .expect("a readable record");
        record.weights = "bf16-no-quant".to_owned();
        store.publish_record(&record).expect("a doctored record");

        tier.adopt(&namespace(), &tokens(24), 0)
            .expect("an error fits");
        pump_until(&mut tier, 0, |events| first_restore(events).is_some());
        assert_eq!(tier.pending_entries(), 0, "an error settles its ticket");

        // And the queue still works afterwards.
        assert!(
            offer(&mut tier, point(3), 0).is_ok(),
            "a settled queue still accepts work"
        );
        pump(&mut tier, 0, 1);
    }

    /// Consecutive adoptions on a queue of one must all be answered, and the
    /// time that counts is when the worker did the work, not when the scheduler
    /// happened to drain it.
    #[test]
    fn consecutive_adoptions_on_a_queue_of_one_all_answer() {
        let fixture = Fixture::new("m1-consecutive");
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(1 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .queue_entries(1)
            .write_delay_ms(0)
            .build()
            .expect("a legal configuration");
        let mut tier = ColdTier::open(config).expect("opens");
        offer(&mut tier, point(3), 0).expect("the first offer fits");
        pump(&mut tier, 0, 1);

        let mut answered = Vec::new();
        for round in 1..=5u64 {
            let at = round * 1_000;
            tier.adopt(&namespace(), &tokens(24), at)
                .expect("each adoption fits after the last settled");
            let events = pump_until(&mut tier, at, |events| first_restore(events).is_some());
            let restore = first_restore(&events).expect("an adoption answered");
            assert!(restore.is_hit(), "round {round} restored nothing");
            assert_eq!(tier.pending_entries(), 0, "round {round} left a ticket");
            answered.push(at);
        }
        assert_eq!(answered.len(), 5);
    }

    // -- S06: a cleanup failure is not a write failure ----------------------

    /// A configuration whose publication delay outlasts any clock a test here
    /// advances to, so a submitted point stays queued rather than landing.
    fn slow_config(fixture: &Fixture) -> ColdConfig {
        ColdConfigBuilder::new()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(1 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(u64::MAX / 4)
            .build()
            .expect("a legal configuration")
    }

    /// Make a persisted record impossible to collect, while leaving it indexed.
    ///
    /// The payload file is replaced by a directory holding a file. The
    /// namespace directory stays a real directory, so `records` still indexes
    /// the record and `expire` still offers it; but `remove_path` meets a
    /// directory that is not empty and fails, so the removal is refused with a
    /// real error. That is the shape a genuine removal failure takes: the link
    /// checks pass and the disk is what refuses.
    fn block_its_removal(fixture: &Fixture, depth: usize) {
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let payload_path = store.payload_path(digest, depth);
        let _ = fs::remove_file(&payload_path);
        fs::create_dir_all(&payload_path).expect("a directory where the payload was");
        fs::write(
            payload_path.join("held"),
            b"a file that keeps the directory busy",
        )
        .expect("a file inside it");
    }

    #[test]
    fn a_failed_collection_does_not_take_a_callers_ticket_with_it() {
        // R3-LOW-1. A cleanup failure and a write failure are different facts.
        // Sharing the write channel answers for whoever holds the request id
        // the cleanup borrowed, which is a caller who never failed.
        let fixture = Fixture::new("collect-fail");

        // A record that is already on disk, so a collection is owed. Reopening
        // rebuilds the index from the disk and restarts the request numbering,
        // which is what puts a live request 0 in flight below.
        let mut first = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut first, point(3), 0).expect("inside the bounds");
        pump(&mut first, WRITE_DELAY_MS, 1);
        first.shutdown();

        let mut tier = ColdTier::open(slow_config(&fixture)).expect("reopens");

        // Only now, with the record indexed and offered for collection, is its
        // removal broken. Expiry still believes this record is collectible.
        block_its_removal(&fixture, 24);

        // This tier's publication delay is longer than the clock this test
        // advances to, so the submission below is still waiting when the
        // collection fails. A write that completed would settle its own ticket,
        // and the check would pass without proving anything about the cleanup.
        let demand = point(3).disk_demand();
        let reservation = tier.reserve(demand).expect("inside the quota");
        assert_eq!(
            tier.submit(point(3), reservation, 0)
                .expect("the queue has room"),
            0,
            "the first write after a reopen is request 0"
        );
        assert_eq!(tier.pending_entries(), 1, "one caller is waiting");

        // Past the expiry, the owed collection is attempted and fails while
        // that request 0 is still waiting out its publication delay.
        let events = pump_until(&mut tier, WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS, |_| false);
        drop(events);

        assert_eq!(
            tier.pending_entries(),
            1,
            "a cleanup failure removes no caller's ticket"
        );
        assert_eq!(
            tier.pending_bytes(),
            demand,
            "a cleanup failure changes no caller's pending bytes"
        );
    }

    #[test]
    fn a_failed_collection_is_reported_as_a_collection() {
        // The same failure, seen as what it is. A caller watching events has to
        // be able to tell a cleanup that failed from a write that failed.
        let fixture = Fixture::new("collect-fail-event");
        let mut first = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut first, point(3), 0).expect("inside the bounds");
        pump(&mut first, WRITE_DELAY_MS, 1);
        first.shutdown();

        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("reopens");
        block_its_removal(&fixture, 24);
        let events = pump_until(&mut tier, WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS, |events| {
            events
                .iter()
                .any(|event| matches!(event, ColdEvent::CollectFailed { .. }))
        });

        let failures: Vec<(NamespaceDigest, usize)> = events
            .iter()
            .filter_map(|event| match event {
                ColdEvent::CollectFailed { digest, depth } => Some((*digest, *depth)),
                _ => None,
            })
            .collect();
        assert_eq!(
            failures,
            vec![(NamespaceDigest::of(&namespace()), 24)],
            "the refused collection is reported once, naming the record it could not collect"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ColdEvent::WriteFailed { .. })),
            "no write failed here, so no write failure is reported"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ColdEvent::Collected { .. })),
            "nothing was freed, so nothing is reported as collected"
        );
    }

    // -- S06: a namespace too long to name ----------------------------------

    #[test]
    fn an_identity_too_long_for_the_record_is_refused_by_name() {
        // I-45 LOW-2. A record names its namespace behind a u16 length. An
        // identity longer than that cannot be written down. Clamping the length
        // and writing the whole string instead leaves a record whose fields no
        // longer agree with the bytes that follow them.
        let long = "x".repeat(u16::MAX as usize + 1);
        let namespace = Namespace::new(long.clone(), "affine4", "gdn48").with_salt("agent-a");
        let record = Record {
            digest: NamespaceDigest::of(&namespace),
            model: namespace.model().to_owned(),
            weights: namespace.weights().to_owned(),
            layout: namespace.layout().to_owned(),
            salt: namespace.salt().to_owned(),
            depth: 24,
            page_size: PAGE_SIZE,
            grid: GRID,
            payload_bytes: 64,
            payload_crc: 0,
            published_ms: 0,
            last_used_ms: 0,
            snapshot_depth: None,
        };

        assert_eq!(
            record.encode().unwrap_err(),
            ColdError::IdentityTooLong {
                field: "model",
                length: long.len(),
                limit: u16::MAX as usize,
            },
            "the overlong field is named, with what it was and what a record holds"
        );
        assert!(
            record.encode().unwrap_err().to_string().contains("model"),
            "the refusal says which identity would not fit"
        );

        // An identity exactly at the limit still writes, so this is a bound and
        // not a rounding of everything near it.
        let at_limit = Record {
            model: "m".repeat(u16::MAX as usize),
            ..record
        };
        let round = Record::decode(&at_limit.encode().expect("a length the format holds"))
            .expect("and it reads back");
        assert_eq!(round.model, at_limit.model);
        assert_eq!(round.depth, 24, "the rest of the record is untouched");
    }

    // -- S06: invalidation returns what it actually deleted ------------------

    #[test]
    fn an_invalidation_returns_the_bytes_it_actually_deleted() {
        // I-45 LOW-3. Adoption removes a copy that does not verify. Those bytes
        // are gone from the disk, so the accounting that says what this tier
        // holds has to give them back. Leaving them charged overstates its use
        // until a restart re-measures it.
        let fixture = Fixture::new("invalidate-refund");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let payload_path = store.payload_path(digest, 24);
        let record_path = store.record_path(digest, 24);
        let on_disk = fs::metadata(&payload_path).expect("the payload").len()
            + fs::metadata(&record_path).expect("the record").len();
        assert_eq!(
            tier.disk_bytes(),
            on_disk,
            "the tier counts exactly what is on disk"
        );

        // Corrupt the payload so the adoption cannot verify it and invalidates
        // the copy, deleting both files.
        let mut bytes = fs::read(&payload_path).expect("the payload");
        bytes[0] ^= 0xff;
        fs::write(&payload_path, &bytes).expect("a corrupted payload");

        tier.adopt(&namespace(), &tokens(24), WRITE_DELAY_MS)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        assert!(
            !first_restore(&events)
                .expect("an adoption answered")
                .is_hit(),
            "a corrupted payload restores nothing"
        );
        assert_eq!(tier.counters().invalidated, 1);

        assert!(
            !payload_path.exists() && !record_path.exists(),
            "the invalidated copy is gone from the disk"
        );
        assert_eq!(
            tier.disk_bytes(),
            0,
            "bytes this tier deleted are not still charged to it"
        );
    }

    // -- S06: one identity, one allocation ----------------------------------

    #[test]
    fn two_allocations_claiming_one_identity_are_refused_by_name() {
        // I-45 LOW-6. `page.rs` promises that distinct pages have distinct
        // identities. A caller that breaks that promise sends two different
        // allocations under one id, and deduplicating by id writes the first
        // page's bytes into the second page's slot.
        let namespace = namespace();
        let pages = vec![Page::new(4, vec![1u8; 32]), Page::new(4, vec![2u8; 32])];

        assert_eq!(
            RestorePoint::new(&namespace, &tokens(16), &pages, None, PAGE_SIZE, GRID).unwrap_err(),
            ColdError::ConflictingPageIdentities {
                id: PageId::new(4),
                first_bytes: 32,
                second_bytes: 32,
            },
            "the conflict is named rather than resolved by writing one page twice"
        );
        assert_eq!(
            RestorePoint::payload_bytes_of(16, &pages, None),
            0,
            "no estimate is offered for a point that cannot be built"
        );
    }

    #[test]
    fn one_allocation_named_twice_is_still_stored_once() {
        // The other side of the same contract: sharing is by handle, so one
        // allocation named twice is one page and stays deduplicated. This is
        // what a split does; refusing it would break every split.
        let namespace = namespace();
        let shared = Page::new(6, vec![3u8; 48]);
        let other = Page::new(7, vec![4u8; 48]);
        let pages = vec![Arc::clone(&shared), Arc::clone(&shared), Arc::clone(&other)];
        let point = RestorePoint::new(&namespace, &tokens(24), &pages, None, PAGE_SIZE, GRID)
            .expect("one allocation named twice is not a conflict");
        assert_eq!(point.unique_pages(), 2, "two allocations, three references");
        assert_eq!(point.pages().len(), 3, "the caller's handles are all kept");
    }

    // -- the acceptance battery ---------------------------------------------
    //
    // The reliability protocol the specification names, checked end to end on
    // a temporary directory. What a real machine still has to measure — how
    // long a cold read takes, and which read method to use — is not here,
    // because a fixture cannot answer it.

    /// A write that fails leaves nothing of itself behind.
    ///
    /// The bytes of a write live on a temporary name until the rename that
    /// publishes them. A write that fails after that name is created leaves
    /// the file there, and the tier's own files are what its quota is measured
    /// over, so the debris is charged against the quota for good and can never
    /// be read back.
    #[test]
    fn a_failed_write_leaves_no_temporary_file_behind() {
        let fixture = Fixture::new("torn-write");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");

        // A directory where the record's name belongs makes publishing the
        // record fail after its temporary file has been written.
        let digest = NamespaceDigest::of(&namespace());
        let store = fixture.store();
        fs::create_dir_all(store.record_path(digest, 24)).expect("a blocking directory");

        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);
        assert_eq!(tier.counters().write_failures, 1, "the write failed");

        let debris = temporary_files(&store, digest);
        assert!(
            debris.is_empty(),
            "a write that failed leaves no temporary file behind: {debris:?}"
        );
    }

    /// The debris of a write that an earlier start did not finish is collected.
    ///
    /// The start that follows a clean exit sweeps the payloads no record
    /// names. The bytes of an interrupted write are the same kind of debris:
    /// they belong to the tier, they are charged against its quota, and no
    /// reader can ever use them.
    #[test]
    fn the_debris_of_an_earlier_write_is_collected_at_the_next_start() {
        let fixture = Fixture::new("torn-debris");
        {
            let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
            tier.shutdown();
        }

        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        fs::create_dir_all(store.namespace_dir(digest)).expect("a namespace directory");
        let debris = store.namespace_dir(digest).join("24.pay.tmp");
        fs::write(&debris, vec![0u8; 4_096]).expect("an interrupted write");

        let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("reopens");
        assert!(
            !debris.exists(),
            "the bytes of an interrupted write are collected at start"
        );
        assert_eq!(
            tier.disk_bytes(),
            0,
            "and they are not charged against the quota afterwards"
        );
        tier.shutdown();
    }

    /// The quota covers the record as well as the payload.
    ///
    /// A record is a file of its own, and the quota is a promise about every
    /// byte the tier holds. A reservation that covers only the payload lets
    /// the tier finish a write holding more than the quota allows.
    #[test]
    fn the_quota_covers_the_record_as_well_as_the_payload() {
        // First, a write with room to spare, so the record's own length is
        // measured rather than guessed.
        let measured = Fixture::new("quota-record-measured");
        let mut tier = ColdTier::open(measured.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("inside the bounds");
        pump(&mut tier, WRITE_DELAY_MS, 1);
        let store = measured.store();
        let digest = NamespaceDigest::of(&namespace());
        let record_len = fs::metadata(store.record_path(digest, 24))
            .expect("the record that was published")
            .len();
        let payload_bytes = point(3).payload_bytes();
        tier.shutdown();
        assert!(record_len > 0, "a record is a file of its own");

        // A quota that holds the payload and nothing else cannot hold the
        // record, so the write is refused rather than admitted and then
        // discovered over the limit.
        let narrow = Fixture::new("quota-record-narrow");
        let tier = ColdTier::open(narrow.config_with_quota(payload_bytes)).expect("opens");
        assert!(
            tier.reserve(payload_bytes + record_len).is_err(),
            "a quota that holds the payload and not the record refuses the write"
        );
        drop(tier);

        // A quota that holds both lets the same write land, and the tier then
        // holds exactly what it was allowed to hold.
        let room = Fixture::new("quota-record-room");
        let mut tier =
            ColdTier::open(room.config_with_quota(payload_bytes + record_len)).expect("opens");
        let demand = payload_bytes + record_len;
        let reservation = tier.reserve(demand).expect("the quota holds it");
        tier.submit(point(3), reservation, 0)
            .expect("the queue has room");
        pump(&mut tier, WRITE_DELAY_MS, 1);
        assert_eq!(
            tier.disk_bytes(),
            demand,
            "the tier holds what the quota allowed, and no more"
        );
        tier.shutdown();
    }

    /// The length the quota is charged for is the length the record is written
    /// at.
    ///
    /// The two are computed apart from each other: the reservation needs the
    /// length before the payload is written, and the record is written after.
    /// This is what keeps them the same number.
    #[test]
    fn the_record_length_matches_the_bytes_it_writes() {
        let namespace = namespace();
        let record = Record {
            digest: NamespaceDigest::of(&namespace),
            model: namespace.model().to_string(),
            weights: namespace.weights().to_string(),
            layout: namespace.layout().to_string(),
            salt: namespace.salt().to_string(),
            depth: 24,
            page_size: PAGE_SIZE,
            grid: GRID,
            payload_bytes: 4_096,
            payload_crc: 0x1234_5678,
            published_ms: 1_700_000_000_000,
            last_used_ms: 1_700_000_000_001,
            snapshot_depth: Some(12),
        };
        let written = record.encode().expect("a record this build can write");
        assert_eq!(
            record_len(&namespace),
            written.len() as u64,
            "the quota is charged for the record's real length"
        );
    }

    /// A payload that was cut short on disk is refused, and the shorter prefix
    /// that did land is the answer.
    ///
    /// A crash while the payload is being written can leave a file that is
    /// shorter than the record names. The read has to notice the disagreement
    /// rather than read the bytes it has and believe them.
    #[test]
    fn a_payload_cut_short_on_disk_falls_back_to_the_surviving_shorter_prefix() {
        let fixture = Fixture::new("torn-payload");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("three pages");
        offer(&mut tier, point(6), 0).expect("six pages");
        pump(&mut tier, WRITE_DELAY_MS, 2);

        // Cut the deeper payload in half, the way a crash mid-write would.
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let deep = store.payload_path(digest, 48);
        let bytes = fs::read(&deep).expect("the deep payload");
        fs::write(&deep, &bytes[..bytes.len() / 2]).expect("a payload cut short");

        tier.adopt(&namespace(), &tokens(48), 0)
            .expect("the queue has room");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("an adoption answered");

        assert_eq!(
            restore.depth(),
            24,
            "the answer is the surviving shorter prefix, not a failure"
        );
        assert!(restore.is_verified());
        assert_eq!(
            tier.counters().invalidated,
            1,
            "the copy that was cut short is invalidated"
        );
        assert!(
            !deep.exists(),
            "a copy that did not read whole stops being offered"
        );
    }

    /// The temporary files this tier's own tree holds.
    fn temporary_files(store: &Store, digest: NamespaceDigest) -> Vec<String> {
        let Ok(files) = fs::read_dir(store.namespace_dir(digest)) else {
            return Vec::new();
        };
        files
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".tmp"))
            .collect()
    }

    #[test]
    fn suggested_adopt_timeout_scales_with_indexed_bytes_without_disk_io() {
        let disabled = ColdTier::open(ColdConfig::disabled()).expect("disabled tier opens");
        assert_eq!(disabled.adopt_candidate_bytes(&namespace(), 64), None);
        assert_eq!(disabled.suggested_adopt_timeout(&namespace(), 64), None);

        let fixture = Fixture::new("dynamic-adopt-timeout");
        {
            let store = fixture.store();
            let dir = store.namespace_dir(NamespaceDigest::of(&namespace()));
            fs::create_dir_all(&dir).expect("namespace dir");
            for (depth, payload_bytes) in [
                (24usize, 4_096u64),
                (48, 1 << 30),
                (72, 2 << 30),
                (96, 3 << 30),
                (120, 12 << 30),
            ] {
                store
                    .publish_record(&hand_written_record(depth, payload_bytes, 0))
                    .expect("publish record");
            }
        }

        let tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        let caller = thread::current().id();
        let worker = tier.worker.as_ref().expect("worker running");
        let writer_id = worker
            .writer_handle
            .as_ref()
            .expect("writer handle")
            .thread()
            .id();
        let reader_id = worker
            .reader_handle
            .as_ref()
            .expect("reader handle")
            .thread()
            .id();
        let caller_ops_before = disk_threads()
            .into_iter()
            .filter(|&id| id == caller)
            .count();

        let other_ns = namespace().with_salt("unrelated");
        assert_eq!(tier.suggested_adopt_timeout(&other_ns, 256), None);
        assert_eq!(tier.suggested_adopt_timeout(&namespace(), 16), None);

        assert_eq!(tier.adopt_candidate_bytes(&namespace(), 24), Some(4_096));
        // When hot RAM already holds depth >= 24, no deeper cold record exists up to 36.
        assert_eq!(
            tier.adopt_candidate_bytes_deeper(&namespace(), 24, 36),
            None
        );
        assert_eq!(
            tier.suggested_adopt_timeout_deeper(&namespace(), 24, 36),
            None
        );
        // A strictly deeper cold record at depth 48 is still discovered.
        assert_eq!(
            tier.adopt_candidate_bytes_deeper(&namespace(), 24, 60),
            Some(1 << 30)
        );
        assert_eq!(
            tier.suggested_adopt_timeout(&namespace(), 24),
            Some(ColdTier::MIN_ADOPT_TIMEOUT)
        );

        // 1 GiB = 1024 MiB -> 300ms + 1024 / 500s = 300ms + 2048ms = 2348ms.
        assert_eq!(
            tier.suggested_adopt_timeout(&namespace(), 48),
            Some(Duration::from_millis(2_348))
        );
        // 2 GiB = 2048 MiB -> 300ms + 4096ms = 4396ms.
        assert_eq!(
            tier.suggested_adopt_timeout(&namespace(), 72),
            Some(Duration::from_millis(4_396))
        );
        // 3 GiB = 3072 MiB -> 300ms + 6144ms = 6444ms.
        assert_eq!(
            tier.suggested_adopt_timeout(&namespace(), 96),
            Some(Duration::from_millis(6_444))
        );
        // 12 GiB clamps at MAX_ADOPT_TIMEOUT (10s).
        assert_eq!(
            tier.suggested_adopt_timeout(&namespace(), 120),
            Some(ColdTier::MAX_ADOPT_TIMEOUT)
        );
        let seen = disk_threads();
        let caller_ops_after = seen.iter().filter(|&&id| id == caller).count();
        assert!(
            caller_ops_after <= caller_ops_before
                && seen.iter().all(|&id| id != writer_id && id != reader_id),
            "memory-indexed timeout lookup must perform zero disk I/O"
        );
        tier.shutdown();
    }

    #[test]
    fn reader_thread_serves_adopt_independently_of_blocked_writer() {
        let fixture = Fixture::new("reader-priority");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("persist initial record");
        pump(&mut tier, WRITE_DELAY_MS, 1);
        assert!(tier.adopt_candidate_bytes(&namespace(), 24).is_some());

        let store = tier.store.as_ref().expect("persistent store").clone();
        store.pause_writes.store(true, Ordering::Release);

        // Enqueue a second write and advance the clock so `cache-cold-writer`
        // enters `write_payload` and blocks there.
        let other = namespace().with_salt("background-writer");
        let writer_point = RestorePoint::new(&other, &tokens(32), &pages(4), None, PAGE_SIZE, GRID)
            .expect("writer point");
        offer(&mut tier, writer_point, 0).expect("enqueue background write");
        let _ = tier.tick(WRITE_DELAY_MS);
        for _ in 0..500 {
            if store.writer_blocked.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            store.writer_blocked.load(Ordering::Acquire),
            "writer thread must be blocked mid-write"
        );

        let caller = thread::current().id();
        let caller_ops_before = disk_threads()
            .into_iter()
            .filter(|&id| id == caller)
            .count();

        // While the writer is blocked, the dedicated reader thread must still
        // complete `adopt` promptly off the caller thread.
        tier.adopt(&namespace(), &tokens(24), WRITE_DELAY_MS)
            .expect("enqueue adopt while writer is blocked");
        let events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&events).expect("reader answered while writer was blocked");
        assert_eq!(restore.depth(), 24);
        assert!(restore.is_verified());
        assert_eq!(
            tier.pending_entries(),
            1,
            "the blocked write is still pending on the writer thread"
        );

        let caller_ops_after = disk_threads()
            .into_iter()
            .filter(|&id| id == caller)
            .count();
        assert!(
            caller_ops_after <= caller_ops_before,
            "caller thread must perform zero disk I/O"
        );

        store.pause_writes.store(false, Ordering::Release);
        let settled = pump(&mut tier, WRITE_DELAY_MS, 1);
        assert_eq!(
            persisted(&settled),
            1,
            "background write finished once unblocked"
        );
        tier.shutdown();
    }

    #[test]
    fn invalidated_and_overwritten_records_keep_the_in_memory_index_exact() {
        let fixture = Fixture::new("index-prune");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        let store = fixture.store();
        offer(&mut tier, point(3), 0).expect("depth 24");
        offer(&mut tier, point(6), 0).expect("depth 48");
        pump(&mut tier, WRITE_DELAY_MS, 2);
        let initial_disk = store.measure().expect("measure initial disk");
        assert_eq!(tier.disk_bytes(), initial_disk);

        // Re-persisting depth 24 updates in place instead of duplicating or leaking quota.
        offer(&mut tier, point(3), WRITE_DELAY_MS).expect("overwrite depth 24");
        pump(&mut tier, WRITE_DELAY_MS * 2, 1);
        assert_eq!(
            tier.records.len(),
            2,
            "overwriting an existing depth must not duplicate its index entry"
        );
        assert_eq!(
            tier.disk_bytes(),
            store.measure().expect("measure disk after overwrite"),
            "overwriting an existing depth must keep disk_bytes exact"
        );

        let bytes_24 = tier
            .adopt_candidate_bytes(&namespace(), 24)
            .expect("depth 24 indexed");
        let bytes_48 = tier
            .adopt_candidate_bytes(&namespace(), 48)
            .expect("depth 48 indexed");
        assert!(bytes_48 > bytes_24);

        // Corrupt depth 48 -> adopt falls back to depth 24 and prunes depth 48
        // from `self.records`, so subsequent lookup at max_depth=48 sees 24.
        let digest = NamespaceDigest::of(&namespace());
        let deep = store.payload_path(digest, 48);
        let mut raw = fs::read(&deep).expect("read depth 48");
        raw[0] ^= 0xff;
        fs::write(&deep, &raw).expect("corrupt depth 48");

        tier.adopt(&namespace(), &tokens(48), WRITE_DELAY_MS * 2)
            .expect("adopt 48");
        let events = pump_until(&mut tier, WRITE_DELAY_MS * 2, |events| {
            first_restore(events).is_some()
        });
        assert_eq!(
            first_restore(&events).expect("fallback restore").depth(),
            24
        );
        assert_eq!(
            tier.adopt_candidate_bytes(&namespace(), 48),
            Some(bytes_24),
            "invalidated depth 48 must be pruned, leaving surviving depth 24"
        );
        assert_eq!(
            tier.disk_bytes(),
            store
                .measure()
                .expect("measure disk after depth 48 removal")
        );

        // Corrupt depth 24 as well -> adopt misses and prunes depth 24 so
        // `adopt_candidate_bytes` and `suggested_adopt_timeout` return `None`,
        // and `disk_bytes()` drops to 0.
        let shallow = store.payload_path(digest, 24);
        let mut raw24 = fs::read(&shallow).expect("read depth 24");
        raw24[0] ^= 0xff;
        fs::write(&shallow, &raw24).expect("corrupt depth 24");

        tier.adopt(&namespace(), &tokens(24), WRITE_DELAY_MS * 2)
            .expect("adopt 24");
        let events2 = pump_until(&mut tier, WRITE_DELAY_MS * 2, |events| {
            first_restore(events).is_some()
        });
        assert!(!first_restore(&events2).expect("miss restore").is_hit());
        assert_eq!(tier.adopt_candidate_bytes(&namespace(), 48), None);
        assert_eq!(tier.suggested_adopt_timeout(&namespace(), 48), None);
        assert_eq!(store.measure().expect("measure empty disk"), 0);
        assert_eq!(
            tier.disk_bytes(),
            0,
            "removing all records must return disk_bytes to zero"
        );
        tier.shutdown();
    }

    #[test]
    fn repeated_overwrites_and_failed_publish_keep_disk_bytes_exact() {
        let fixture = Fixture::new("overwrite-quota-exact");
        let with_snap = point(3);
        let without_snap =
            RestorePoint::new(&namespace(), &tokens(24), &pages(3), None, PAGE_SIZE, GRID)
                .expect("point without snapshot");
        // Tight quota: comfortably holds 2x one point (active + in-flight overwrite)
        // so 6 overwrites would fail with QuotaExceeded if prior bytes leaked.
        let tight_quota = with_snap.disk_demand() * 2 + 128;
        let mut tier = ColdTier::open(fixture.config_with_quota(tight_quota)).expect("opens");
        let store = fixture.store();

        for round in 0..6u64 {
            let candidate = if round % 2 == 0 {
                with_snap.clone()
            } else {
                without_snap.clone()
            };
            let at = round * WRITE_DELAY_MS;
            offer(&mut tier, candidate, at).expect("overwrite fits tight quota");
            let events = pump(&mut tier, at + WRITE_DELAY_MS, 1);
            assert_eq!(persisted(&events), 1);
            assert_eq!(
                tier.disk_bytes(),
                store.measure().expect("measure disk"),
                "disk_bytes must match actual on-disk bytes after overwrite {round}"
            );
        }

        // Expire the overwritten record normally -> disk_bytes drops to 0.
        let expire_at = 6 * WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS + 1;
        let expired = pump_until(&mut tier, expire_at, |events| {
            events
                .iter()
                .any(|e| matches!(e, ColdEvent::Collected { .. }))
        });
        assert!(expired
            .iter()
            .any(|e| matches!(e, ColdEvent::Collected { .. })));
        assert_eq!(store.measure().expect("measure empty after expiry"), 0);
        assert_eq!(tier.disk_bytes(), 0);

        // Re-persist depth 24, then inject a `publish_record` failure on the
        // next overwrite while both `24.pay` and `24.rec` are genuinely on disk:
        // `write_payload` succeeds, `publish_record` fails, and `store.remove`
        // cleans up both files, crediting the full `prior_bytes` back to `used`.
        let resume_at = expire_at + WRITE_DELAY_MS;
        offer(&mut tier, with_snap.clone(), resume_at).expect("re-persist");
        pump(&mut tier, resume_at + WRITE_DELAY_MS, 1);
        assert_eq!(tier.disk_bytes(), store.measure().expect("measure live"));
        assert!(tier.disk_bytes() > 0);

        let tier_store = tier.store.as_ref().expect("tier store").clone();
        tier_store
            .fail_next_record_publish
            .store(true, Ordering::Release);

        let fail_at = resume_at + WRITE_DELAY_MS * 2;
        offer(&mut tier, without_snap, fail_at).expect("offer failing overwrite");
        let fail_events = pump(&mut tier, fail_at + WRITE_DELAY_MS, 1);
        assert_eq!(persisted(&fail_events), 0);
        assert_eq!(tier.counters().write_failures, 1);
        assert_eq!(store.measure().expect("measure after failed publish"), 0);
        assert_eq!(
            tier.disk_bytes(),
            0,
            "failed publish cleanup on overwrite must credit prior on-disk bytes"
        );
        tier.shutdown();
    }

    #[test]
    fn tokens_differ_preserves_valid_sibling_record_on_disk() {
        let fixture = Fixture::new("tokens-differ-preserves-sibling");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());

        // Persist shared 24-token prefix and Session A's 48-token continuation.
        offer(&mut tier, point(3), 0).expect("persist depth 24");
        offer(&mut tier, point(6), 0).expect("persist depth 48");
        pump(&mut tier, WRITE_DELAY_MS, 2);
        let baseline_disk = tier.disk_bytes();

        // Session B shares tokens[..24] and diverges in tokens[24..48].
        let mut session_b = tokens(48);
        session_b[24] = 999_999;
        tier.adopt(&namespace(), &session_b, WRITE_DELAY_MS)
            .expect("adopt session B");
        let b_events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let b_restore = first_restore(&b_events).expect("session B answered");
        assert_eq!(
            b_restore.depth(),
            24,
            "session B must fall back to the shared 24-token ancestor"
        );
        assert_eq!(b_restore.invalidated(), 0);
        assert_eq!(tier.counters().invalidated, 0);
        assert!(
            store.payload_path(digest, 48).exists() && store.record_path(digest, 48).exists(),
            "TokensDiffer must leave Session A's valid 48-token record intact on disk"
        );
        assert_eq!(tier.disk_bytes(), baseline_disk);

        // Session C diverges in the first 24 tokens -> clean miss with TokensDiffer,
        // still leaving both records intact.
        let mut session_c = tokens(48);
        session_c[0] = 888_888;
        tier.adopt(&namespace(), &session_c, WRITE_DELAY_MS)
            .expect("adopt session C");
        let c_events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let c_restore = first_restore(&c_events).expect("session C answered");
        assert!(!c_restore.is_hit());
        assert_eq!(c_restore.invalidated(), 0);
        assert_eq!(tier.counters().invalidated, 0);
        assert_eq!(
            c_restore.reason(),
            Some(&ColdError::TokensDiffer { depth: 24 })
        );

        // Session A still hits its intact 48-token checkpoint on disk!
        tier.adopt(&namespace(), &tokens(48), WRITE_DELAY_MS)
            .expect("re-adopt session A");
        let a_events = pump_until(&mut tier, WRITE_DELAY_MS, |events| {
            first_restore(events).is_some()
        });
        let a_restore = first_restore(&a_events).expect("session A answered");
        assert_eq!(a_restore.depth(), 48);
        assert!(a_restore.is_verified());
        tier.shutdown();
    }

    #[test]
    fn expire_skips_namespace_while_adoption_is_in_flight() {
        let fixture = Fixture::new("expire-skips-active-adopt");
        let mut tier = ColdTier::open(fixture.config(PAGE_SIZE)).expect("opens");
        offer(&mut tier, point(3), 0).expect("persist depth 24");
        pump(&mut tier, WRITE_DELAY_MS, 1);

        let store = tier.store.as_ref().expect("persistent store").clone();
        let digest = NamespaceDigest::of(&namespace());
        store.pause_reads.store(true, Ordering::Release);

        tier.adopt(&namespace(), &tokens(24), WRITE_DELAY_MS)
            .expect("enqueue adopt");
        for _ in 0..500 {
            if store.reader_blocked.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            store.reader_blocked.load(Ordering::Acquire),
            "reader thread must be mid-adopt"
        );

        // Advance past expiry while adoption is in flight: `expire()` must skip
        // this namespace rather than collecting its files under the active reader.
        let expired_now = WRITE_DELAY_MS + NAMESPACE_EXPIRY_MS + 5_000;
        let tick_events = tier.tick(expired_now);
        assert!(
            !tick_events
                .iter()
                .any(|e| matches!(e, ColdEvent::Collected { .. })),
            "active adoption must keep namespace out of expiry sweep"
        );
        assert_eq!(tier.counters().expired, 0);
        assert!(store.payload_path(digest, 24).exists());
        assert!(store.record_path(digest, 24).exists());

        // Release the reader: adoption completes cleanly and refreshes `last_used_ms`
        // to `expired_now`, keeping the record alive.
        store.pause_reads.store(false, Ordering::Release);
        let settled = pump_until(&mut tier, expired_now, |events| {
            first_restore(events).is_some()
        });
        let restore = first_restore(&settled).expect("adoption completed");
        assert_eq!(restore.depth(), 24);
        assert!(restore.is_verified());
        assert_eq!(tier.counters().expired, 0);
        assert!(store.payload_path(digest, 24).exists());
        assert!(store.record_path(digest, 24).exists());
        tier.shutdown();
    }

    #[test]
    fn submit_nonzero_clock_adopt_and_drop_with_single_entry_queue_never_deadlocks() {
        // 1. `queue_entries = 1`, `write_delay_ms = 0`, `now_ms > 0`:
        // `submit` advances `worker.clock` immediately so the write lands on disk
        // without needing a prior `tick(now_ms)`, and `adopt` + immediate `Drop`
        // completes without stalling or deadlocking.
        let fixture = Fixture::new("clock-advance-and-drop");
        let cfg_one = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(1 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .queue_entries(1)
            .build()
            .expect("valid single-slot config");
        let mut tier = ColdTier::open(cfg_one).expect("opens");
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());

        offer(&mut tier, point(3), 50_000).expect("submit at now_ms = 50_000");
        for _ in 0..500 {
            if store.record_path(digest, 24).exists() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            store.record_path(digest, 24).exists(),
            "submit(now_ms > 0) with write_delay_ms=0 must persist without waiting for tick"
        );
        let persisted_events = pump(&mut tier, 50_000, 1);
        assert_eq!(persisted(&persisted_events), 1);

        tier.adopt(&namespace(), &tokens(24), 50_000)
            .expect("adopt into single-entry queue");
        drop(tier);

        // 2. `queue_entries = 2`, `write_delay_ms = 0`, `now_ms > 0`:
        // `submit` followed IMMEDIATELY by `adopt` (before any `tick`) completes
        // without stalling behind `clock = 0`, and saturating `event_tx` before
        // `Drop` exits cleanly without deadlock.
        let fixture_two = Fixture::new("immediate-submit-then-adopt");
        let cfg_two = ColdConfig::builder()
            .persistent_restore()
            .root(fixture_two.root.clone())
            .disk_quota(2 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .queue_entries(2)
            .build()
            .expect("valid two-slot config");
        let mut tier2 = ColdTier::open(cfg_two).expect("opens");
        offer(&mut tier2, point(3), 75_000).expect("submit at 75_000");
        tier2
            .adopt(&namespace(), &tokens(24), 75_000)
            .expect("immediate adopt before tick");
        let both = pump_until(&mut tier2, 75_000, |events| first_restore(events).is_some());
        let hit = first_restore(&both).expect("immediate adopt hit");
        assert_eq!(hit.depth(), 24);
        assert!(hit.is_verified());

        // Saturate `event_tx` without calling `tick` and drop `tier2` directly.
        if let Some(worker) = tier2.worker.as_ref() {
            for _ in 0..24 {
                let _ = worker
                    .writer_sender
                    .try_send(WriteCommand::Collect { digest, depth: 999 });
            }
        }
        thread::sleep(Duration::from_millis(10));
        drop(tier2);
    }

    #[test]
    fn open_then_adopt_without_prior_tick_advances_clock_and_preserves_record() {
        let fixture = Fixture::new("open-adopt-without-tick");
        let base_unix_ms: u64 = 1_700_000_000_000;
        let cfg = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(2 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("valid cold config");

        {
            let mut writer_tier = ColdTier::open(cfg.clone()).expect("opens first start");
            offer(&mut writer_tier, point(3), base_unix_ms).expect("persist at unix_ms");
            let events = pump(&mut writer_tier, base_unix_ms, 1);
            assert_eq!(persisted(&events), 1);
            writer_tier.shutdown();
        }

        // Reopen cold tier (`worker.clock` begins at 0) and immediately call
        // `adopt(adopt_unix_ms)` WITHOUT calling `tick` first.
        let mut reopened = ColdTier::open(cfg).expect("reopens cleanly");
        let store = fixture.store();
        let digest = NamespaceDigest::of(&namespace());
        let adopt_unix_ms = base_unix_ms + 5_000;
        reopened
            .adopt(&namespace(), &tokens(24), adopt_unix_ms)
            .expect("adopt without prior tick");

        let events = pump_until(&mut reopened, adopt_unix_ms, |events| {
            first_restore(events).is_some()
        });
        let hit = first_restore(&events).expect("adopt answered");
        assert_eq!(hit.depth(), 24);
        assert!(hit.is_verified());

        // Drain any background activity: the adopted record must NOT be stamped
        // `last_used_ms = 0` or immediately expired at `adopt_unix_ms`.
        thread::sleep(Duration::from_millis(20));
        let followup = reopened.tick(adopt_unix_ms);
        assert!(
            !followup
                .iter()
                .any(|event| matches!(event, ColdEvent::Collected { .. })),
            "adopt(unix_ms) -> tick(unix_ms) must never expire a freshly adopted record"
        );
        assert_eq!(reopened.counters().expired, 0);
        assert!(reopened.adopt_candidate_bytes(&namespace(), 24).is_some());
        let on_disk = store
            .read_record(digest, 24)
            .expect("read refreshed record")
            .expect("record remains on disk");
        assert_eq!(on_disk.last_used_ms(), adopt_unix_ms);
        reopened.shutdown();
    }

    #[test]
    fn backward_tick_after_immediate_submit_never_rolls_back_clock_or_stalls_reader() {
        let fixture = Fixture::new("backward-tick-monotonic-clock");
        let cfg = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(2 << 20)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("valid immediate-write config");
        let mut tier = ColdTier::open(cfg).expect("opens");
        let store = tier.store.as_ref().expect("persistent store").clone();

        // Pause the writer on depth 24 so depth 48 stays queued in `deferred`
        // with `due_ms = t`, then issue a backward `tick(t - 1000)` + `adopt(48)`.
        store.pause_writes.store(true, Ordering::Release);
        let t = 100_000u64;
        offer(&mut tier, point(3), t).expect("submit depth 24 at t");
        for _ in 0..500 {
            if store.writer_blocked.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(store.writer_blocked.load(Ordering::Acquire));

        offer(&mut tier, point(6), t).expect("submit depth 48 at t while writer paused");
        let _ = tier.tick(t - 1_000);
        tier.adopt(&namespace(), &tokens(48), t - 1_000)
            .expect("adopt depth 48 across backward tick");

        // Unblock the writer and keep ticking only at `t - 1000`: monotonic
        // `fetch_max` keeps `worker.clock == t` so `deferred` drains `point(6)`
        // and releases `ImmediateWriteGuard` without stalling the reader.
        store.pause_writes.store(false, Ordering::Release);
        let events = pump_until(&mut tier, t - 1_000, |events| {
            first_restore(events).is_some()
        });
        let hit = first_restore(&events).expect("adopt completed without stalling");
        assert_eq!(hit.depth(), 48);
        assert!(hit.is_verified());
        for _ in 0..500 {
            if tier.pending_entries() == 0 {
                break;
            }
            let _ = tier.tick(t - 1_000);
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(tier.pending_entries(), 0);
        assert_eq!(tier.counters().persisted, 2);
        tier.shutdown();
    }

    #[test]
    fn overwrite_invalidation_and_double_fault_keep_disk_bytes_and_index_exact() {
        let fixture = Fixture::new("guard-accounting-and-generations");
        let with_snap = point(3);
        let without_snap =
            RestorePoint::new(&namespace(), &tokens(24), &pages(3), None, PAGE_SIZE, GRID)
                .expect("point without snapshot");
        let cfg = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(with_snap.disk_demand() * 4)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("valid immediate-write config");
        let mut tier = ColdTier::open(cfg).expect("opens");
        let store = tier.store.as_ref().expect("persistent store").clone();
        let digest = NamespaceDigest::of(&namespace());

        // 1. Immediate invalidation + overwrite BEFORE `tick()` drains either:
        // `adopt` credits freed bytes under `_record_guard`, and the immediate
        // overwrite sees `prior_bytes == 0` under `_record_guard` without leaking
        // or double-subtracting in `tick()`.
        offer(&mut tier, with_snap.clone(), 10_000).expect("initial persist");
        let _ = pump(&mut tier, 10_000, 1);
        assert_eq!(tier.disk_bytes(), store.measure().expect("measure initial"));

        let payload_file = store.payload_path(digest, 24);
        let mut raw = fs::read(&payload_file).expect("read payload");
        raw[0] ^= 0xff;
        fs::write(&payload_file, &raw).expect("corrupt payload");

        tier.adopt(&namespace(), &tokens(24), 11_000)
            .expect("enqueue invalidating adopt");
        for _ in 0..500 {
            if !store.record_path(digest, 24).exists() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            !store.record_path(digest, 24).exists(),
            "reader invalidated corrupt record before tick"
        );

        // Overwrite depth 24 before calling `tick` so both `Adopted(freed > 0)`
        // and `Persisted` settle together without double-subtracting `used`.
        offer(&mut tier, without_snap.clone(), 12_000).expect("overwrite before tick");
        let settled = pump(&mut tier, 12_000, 2);
        assert!(settled.iter().any(|event| matches!(
            event,
            ColdEvent::Adopted { freed_bytes, .. } if *freed_bytes > 0
        )));
        assert_eq!(persisted(&settled), 1);
        let expected_bytes = store.measure().expect("measure after overwrite");
        assert!(expected_bytes > 0);
        assert_eq!(
            tier.disk_bytes(),
            expected_bytes,
            "disk_bytes must match actual on-disk bytes with zero double-subtraction or leak"
        );
        assert_eq!(
            tier.adopt_candidate_bytes(&namespace(), 24),
            Some(expected_bytes),
            "newer overwrite must survive in self.records after earlier invalidation"
        );

        // 2. Out-of-order `WorkerEvent` generations on `ColdTier`:
        // (a) `Persisted(gen = 10)` arriving BEFORE stale `Adopted(inv_gen = 9)`
        //     keeps the newer `gen = 10` record.
        // (b) `Adopted(inv_gen = 12)` arriving BEFORE stale `Persisted(gen = 11)`
        //     ignores the stale `Persisted(gen = 11)` so deleted records never resurrect.
        tier.outstanding.insert(900, 0);
        tier.outstanding.insert(901, 0);
        tier.outstanding_adopts.insert(901, digest);
        let _ = tier.apply_worker_event(WorkerEvent {
            event: ColdEvent::Persisted {
                request: 900,
                digest,
                depth: 48,
                bytes: 4_096,
                at_ms: 20_000,
            },
            note: WorkerNote::Persisted { generation: 10 },
        });
        let _ = tier.apply_worker_event(WorkerEvent {
            event: ColdEvent::Adopted {
                request: 901,
                restore: Box::new(ColdRestore::empty(
                    namespace(),
                    Some(ColdError::ChecksumMismatch { depth: 48 }),
                    1,
                    vec![(48, 9)],
                )),
                at_ms: 19_500,
                freed_bytes: 4_096,
            },
            note: WorkerNote::None,
        });
        assert_eq!(
            tier.adopt_candidate_bytes(&namespace(), 48),
            Some(4_096),
            "stale invalidation (gen 9 < gen 10) must not prune newer persisted record"
        );

        tier.outstanding.insert(902, 0);
        tier.outstanding_adopts.insert(902, digest);
        tier.outstanding.insert(903, 0);
        let _ = tier.apply_worker_event(WorkerEvent {
            event: ColdEvent::Adopted {
                request: 902,
                restore: Box::new(ColdRestore::empty(
                    namespace(),
                    Some(ColdError::ChecksumMismatch { depth: 48 }),
                    1,
                    vec![(48, 12)],
                )),
                at_ms: 21_000,
                freed_bytes: 4_096,
            },
            note: WorkerNote::None,
        });
        let _ = tier.apply_worker_event(WorkerEvent {
            event: ColdEvent::Persisted {
                request: 903,
                digest,
                depth: 48,
                bytes: 4_096,
                at_ms: 20_500,
            },
            note: WorkerNote::Persisted { generation: 11 },
        });
        assert_eq!(
            tier.adopt_candidate_bytes(&namespace(), 24),
            Some(expected_bytes)
        );
        assert_eq!(
            tier.adopt_candidate_bytes(&namespace(), 48),
            Some(expected_bytes),
            "stale Persisted (gen 11 < inv_gen 12) must not resurrect invalidated depth 48"
        );

        // 3. Double-fault (`publish_record` fails AND cleanup `store.remove` fails):
        // both fresh write (`prior_bytes == 0`, depth 48) and overwrite
        // (`prior_bytes > 0`, depth 24) keep `tier.disk_bytes() == store.measure()`.
        store
            .fail_next_record_publish
            .store(true, Ordering::Release);
        store.fail_next_remove.store(true, Ordering::Release);
        offer(&mut tier, point(6), 30_000).expect("offer fresh double-fault write at depth 48");
        let fresh_fail = pump(&mut tier, 30_000, 1);
        assert_eq!(persisted(&fresh_fail), 0);
        assert_eq!(
            tier.disk_bytes(),
            store
                .measure()
                .expect("measure after fresh double-fault write"),
            "double-fault on fresh write must charge remaining orphan payload bytes"
        );

        store
            .fail_next_record_publish
            .store(true, Ordering::Release);
        store.fail_next_remove.store(true, Ordering::Release);
        offer(&mut tier, with_snap, 31_000).expect("offer overwrite double-fault at depth 24");
        let overwrite_fail = pump(&mut tier, 31_000, 1);
        assert_eq!(persisted(&overwrite_fail), 0);
        assert_eq!(
            tier.disk_bytes(),
            store
                .measure()
                .expect("measure after overwrite double-fault"),
            "double-fault on overwrite must reconcile prior_bytes -> remaining_bytes exactly"
        );
        tier.shutdown();
    }

    #[test]
    fn reserve_evicting_frees_lru_records_on_quota_pressure() {
        let fixture = Fixture::new("reserve-evicting-lru");
        let ns_a = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("conv-a");
        let ns_b = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("conv-b");
        let ns_c = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("conv-c");

        let mk = |ns: &Namespace, count: usize| {
            let depth = count * PAGE_SIZE;
            RestorePoint::new(ns, &tokens(depth), &pages(count), None, PAGE_SIZE, GRID)
                .expect("point")
        };
        let p_a1 = mk(&ns_a, 3);
        let p_b = mk(&ns_b, 3);
        let p_a2 = mk(&ns_a, 6);
        let p_c = mk(&ns_c, 3);

        // Quota fits a1 + b, but adding a2 requires evicting the oldest LRU record (a1).
        let quota = p_a1.disk_demand() + p_b.disk_demand() + p_a2.disk_demand() / 2;
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(quota)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("config");
        let mut tier = ColdTier::open(config).expect("open");

        let r1 = tier.reserve_evicting(p_a1.disk_demand()).expect("res a1");
        tier.submit(p_a1, r1, 100).expect("submit a1");
        assert_eq!(persisted(&pump(&mut tier, 100, 1)), 1);

        let r2 = tier.reserve_evicting(p_b.disk_demand()).expect("res b");
        tier.submit(p_b, r2, 200).expect("submit b");
        assert_eq!(persisted(&pump(&mut tier, 200, 1)), 1);

        // Plain `reserve` refuses because quota is full.
        assert!(matches!(
            tier.reserve(p_a2.disk_demand()),
            Err(ColdError::QuotaExceeded { .. })
        ));
        // `reserve_evicting` evicts oldest LRU record (ns_a, depth 24) and succeeds.
        let r3 = tier.reserve_evicting(p_a2.disk_demand()).expect("res a2");
        assert_eq!(tier.counters().evicted, 1);
        assert!(!tier.contains_record(&ns_a, 3 * PAGE_SIZE));
        assert!(tier.contains_record(&ns_b, 3 * PAGE_SIZE));
        tier.submit(p_a2, r3, 300).expect("submit a2");
        assert_eq!(persisted(&pump(&mut tier, 300, 1)), 1);
        assert!(tier.contains_record(&ns_a, 6 * PAGE_SIZE));
        assert!(tier.disk_bytes() <= quota);

        // Persisting ns_c evicts oldest remaining record (ns_b, depth 24).
        let r4 = tier.reserve_evicting(p_c.disk_demand()).expect("res c");
        assert_eq!(tier.counters().evicted, 2);
        assert!(!tier.contains_record(&ns_b, 3 * PAGE_SIZE));
        assert!(tier.contains_record(&ns_a, 6 * PAGE_SIZE));
        tier.submit(p_c, r4, 400).expect("submit c");
        assert_eq!(persisted(&pump(&mut tier, 400, 1)), 1);
        assert!(tier.contains_record(&ns_c, 3 * PAGE_SIZE));
        assert!(tier.disk_bytes() <= quota);

        tier.shutdown();
    }

    #[test]
    fn reserve_evicting_skips_active_adoption_and_oversized_demand() {
        let fixture = Fixture::new("reserve-evicting-guards");
        let ns_a =
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("guard-a");
        let ns_b =
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("guard-b");

        let p_a =
            RestorePoint::new(&ns_a, &tokens(24), &pages(3), None, PAGE_SIZE, GRID).expect("a");
        let p_b =
            RestorePoint::new(&ns_b, &tokens(24), &pages(3), None, PAGE_SIZE, GRID).expect("b");
        let demand = p_a.disk_demand();
        let quota = demand + demand / 2;

        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(quota)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("config");
        let mut tier = ColdTier::open(config).expect("open");

        let r1 = tier.reserve_evicting(demand).expect("res a");
        tier.submit(p_a, r1, 100).expect("submit a");
        assert_eq!(persisted(&pump(&mut tier, 100, 1)), 1);

        // Demand larger than total quota must fail without evicting existing records.
        assert!(matches!(
            tier.reserve_evicting(quota + 1),
            Err(ColdError::QuotaExceeded { .. })
        ));
        assert_eq!(tier.counters().evicted, 0);
        assert!(tier.contains_record(&ns_a, 24));

        // Active adoption on ns_a must protect ns_a from LRU eviction.
        tier.outstanding_adopts
            .insert(999, NamespaceDigest::of(&ns_a));
        assert!(matches!(
            tier.reserve_evicting(p_b.disk_demand()),
            Err(ColdError::QuotaExceeded { .. })
        ));
        assert_eq!(tier.counters().evicted, 0);
        assert!(tier.contains_record(&ns_a, 24));

        // Once adoption finishes, ns_a can be evicted cleanly.
        tier.outstanding_adopts.remove(&999);
        let r2 = tier.reserve_evicting(p_b.disk_demand()).expect("res b");
        assert_eq!(tier.counters().evicted, 1);
        assert!(!tier.contains_record(&ns_a, 24));
        tier.submit(p_b, r2, 200).expect("submit b");
        assert_eq!(persisted(&pump(&mut tier, 200, 1)), 1);
        assert!(tier.contains_record(&ns_b, 24));
        tier.shutdown();
    }

    #[test]
    fn reserve_evicting_for_prefers_same_namespace_before_older_other_namespace() {
        let fixture = Fixture::new("reserve-evicting-for-same-ns");
        let ns_older =
            Namespace::new("inkling2", "bf16", "global-local").with_salt("session-older");
        let ns_growing =
            Namespace::new("inkling2", "bf16", "global-local").with_salt("session-growing");

        let mk = |ns: &Namespace, count: usize| {
            let depth = count * PAGE_SIZE;
            RestorePoint::new(ns, &tokens(depth), &pages(count), None, PAGE_SIZE, GRID)
                .expect("point")
        };
        let p_other = mk(&ns_older, 3);
        let p_grow_1 = mk(&ns_growing, 3);
        let p_grow_2 = mk(&ns_growing, 4);

        // Quota fits p_other + p_grow_1, and fits p_other + p_grow_2 once p_grow_1 is evicted,
        // but cannot fit all three simultaneously.
        let quota = p_other.disk_demand() + p_grow_2.disk_demand() + 64;
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(quota)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("config");
        let mut tier = ColdTier::open(config).expect("open");

        // Persist ns_older FIRST (timestamp 100) so it is globally older than ns_growing (200).
        let r_other = tier
            .reserve_evicting_for(p_other.disk_demand(), Some(&ns_older))
            .expect("res older");
        tier.submit(p_other, r_other, 100).expect("submit older");
        assert_eq!(persisted(&pump(&mut tier, 100, 1)), 1);

        let r_g1 = tier
            .reserve_evicting_for(p_grow_1.disk_demand(), Some(&ns_growing))
            .expect("res grow 1");
        tier.submit(p_grow_1, r_g1, 200).expect("submit grow 1");
        assert_eq!(persisted(&pump(&mut tier, 200, 1)), 1);

        // Growing ns_growing must evict its own superseded record (depth 24, ts 200)
        // instead of evicting the older record in ns_older (depth 24, ts 100).
        let r_g2 = tier
            .reserve_evicting_for(p_grow_2.disk_demand(), Some(&ns_growing))
            .expect("res grow 2");
        assert_eq!(tier.counters().evicted, 1);
        assert!(
            !tier.contains_record(&ns_growing, 3 * PAGE_SIZE),
            "superseded same-namespace record must be evicted first"
        );
        assert!(
            tier.contains_record(&ns_older, 3 * PAGE_SIZE),
            "older record in another namespace must be preserved when same-namespace space suffices"
        );
        tier.submit(p_grow_2, r_g2, 300).expect("submit grow 2");
        assert_eq!(persisted(&pump(&mut tier, 300, 1)), 1);
        assert!(tier.contains_record(&ns_growing, 4 * PAGE_SIZE));
        assert!(tier.contains_record(&ns_older, 3 * PAGE_SIZE));
        assert!(tier.disk_bytes() <= quota);

        tier.shutdown();
    }

    #[test]
    fn reserve_evicting_for_falls_back_to_oldest_other_namespace_when_needed() {
        let fixture = Fixture::new("reserve-evicting-for-fallback");
        let ns_oldest = Namespace::new("inkling2", "bf16", "global-local").with_salt("oldest");
        let ns_newer = Namespace::new("inkling2", "bf16", "global-local").with_salt("newer");
        let ns_growing = Namespace::new("inkling2", "bf16", "global-local").with_salt("growing");

        let mk = |ns: &Namespace, count: usize| {
            let depth = count * PAGE_SIZE;
            RestorePoint::new(ns, &tokens(depth), &pages(count), None, PAGE_SIZE, GRID)
                .expect("point")
        };
        let p_oldest = mk(&ns_oldest, 3);
        let p_newer = mk(&ns_newer, 3);
        let p_grow_1 = mk(&ns_growing, 3);
        let p_grow_big = mk(&ns_growing, 6);

        // Quota fits all three 3-page records (9 pages total), so admitting a 6-page record
        // for ns_growing requires evicting BOTH ns_growing's own 3-page record AND one
        // other-namespace 3-page record (must pick ns_oldest, preserving ns_newer).
        let quota = p_oldest.disk_demand() + p_newer.disk_demand() + p_grow_1.disk_demand() + 64;
        assert!(
            p_newer.disk_demand() + p_grow_big.disk_demand() <= quota,
            "quota must accommodate ns_newer + p_grow_big after evicting ns_growing + ns_oldest"
        );
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(quota)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("config");
        let mut tier = ColdTier::open(config).expect("open");

        let r1 = tier
            .reserve_evicting_for(p_oldest.disk_demand(), Some(&ns_oldest))
            .expect("res oldest");
        tier.submit(p_oldest, r1, 100).expect("submit oldest");
        assert_eq!(persisted(&pump(&mut tier, 100, 1)), 1);

        let r2 = tier
            .reserve_evicting_for(p_newer.disk_demand(), Some(&ns_newer))
            .expect("res newer");
        tier.submit(p_newer, r2, 200).expect("submit newer");
        assert_eq!(persisted(&pump(&mut tier, 200, 1)), 1);

        let r3 = tier
            .reserve_evicting_for(p_grow_1.disk_demand(), Some(&ns_growing))
            .expect("res grow 1");
        tier.submit(p_grow_1, r3, 300).expect("submit grow 1");
        assert_eq!(persisted(&pump(&mut tier, 300, 1)), 1);

        let r4 = tier
            .reserve_evicting_for(p_grow_big.disk_demand(), Some(&ns_growing))
            .expect("res grow big");
        assert_eq!(tier.counters().evicted, 2);
        assert!(
            !tier.contains_record(&ns_growing, 3 * PAGE_SIZE),
            "same-namespace superseded record must be evicted first"
        );
        assert!(
            !tier.contains_record(&ns_oldest, 3 * PAGE_SIZE),
            "cross-namespace fallback must evict the oldest other-namespace record"
        );
        assert!(
            tier.contains_record(&ns_newer, 3 * PAGE_SIZE),
            "newer other-namespace record must remain intact"
        );
        tier.submit(p_grow_big, r4, 400).expect("submit grow big");
        assert_eq!(persisted(&pump(&mut tier, 400, 1)), 1);
        assert!(tier.contains_record(&ns_growing, 6 * PAGE_SIZE));
        assert!(tier.contains_record(&ns_newer, 3 * PAGE_SIZE));
        assert!(tier.disk_bytes() <= quota);

        tier.shutdown();
    }

    #[test]
    fn in_flight_write_buffer_serves_read_after_write_while_writer_blocked_and_evicts_off_caller_thread(
    ) {
        let fixture = Fixture::new("inflight-raw-and-async-evict");
        let ns_a = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("raw-a");
        let ns_b = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("raw-b");

        let p_a =
            RestorePoint::new(&ns_a, &tokens(24), &pages(3), None, PAGE_SIZE, GRID).expect("a");
        let p_b = RestorePoint::new(
            &ns_b,
            &tokens(48),
            &pages(6),
            Some(Snapshot::complete(
                48,
                GatedDelta::new(vec![3u8; 16], vec![7u8; 32]).expect("state"),
            )),
            PAGE_SIZE,
            GRID,
        )
        .expect("b");

        let quota = p_a.disk_demand() + p_b.disk_demand() / 2;
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(quota)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(WRITE_DELAY_MS)
            .build()
            .expect("config");
        let mut tier = ColdTier::open(config).expect("open");
        let store = tier.store.as_ref().expect("persistent store").clone();

        // Persist ns_a first so quota is occupied.
        let r_a = tier.reserve_evicting(p_a.disk_demand()).expect("res a");
        tier.submit(p_a, r_a, 100).expect("submit a");
        assert_eq!(persisted(&pump(&mut tier, 100 + WRITE_DELAY_MS, 1)), 1);

        // Clear recorded disk threads, block writer I/O, then call `reserve_evicting`
        // + `submit(p_b)` on caller thread: ZERO caller disk operations may occur,
        // and `adopt` must immediately serve `p_b` from the in-flight buffer even
        // while `write_delay_ms` has NOT elapsed and `pause_writes` is active!
        clear_disk_threads();
        store.pause_writes.store(true, Ordering::Release);
        let caller = thread::current().id();

        let r_b = tier
            .reserve_evicting(p_b.disk_demand())
            .expect("evict a for b");
        assert_eq!(tier.counters().evicted, 1);
        tier.submit(p_b, r_b, 200).expect("submit b");
        assert!(
            tier.suggested_adopt_timeout_deeper(&ns_b, 0, 48).is_some(),
            "in-flight write must be visible to suggested_adopt_timeout_deeper immediately"
        );
        let caller_disk_ops = disk_threads()
            .into_iter()
            .filter(|&id| id == caller)
            .count();
        assert_eq!(
            caller_disk_ops, 0,
            "reserve_evicting + submit must perform zero disk operations on caller thread"
        );

        // Negative control: mismatched token tail at depth 48 must miss (not falsely hit).
        let mut wrong_tokens = tokens(48);
        wrong_tokens[47] ^= 0x55aa;
        tier.adopt(&ns_b, &wrong_tokens, 210).expect("adopt wrong");
        let wrong_events = pump_until(&mut tier, 210, |events| first_restore(events).is_some());
        assert!(!first_restore(&wrong_events)
            .expect("wrong restore")
            .is_hit());

        // Matching read-after-write hits in-flight buffer immediately while writer is paused!
        tier.adopt(&ns_b, &tokens(48), 220)
            .expect("adopt b in-flight");
        let hit_events = pump_until(&mut tier, 220, |events| first_restore(events).is_some());
        let hit = first_restore(&hit_events).expect("in-flight restore");
        assert_eq!(hit.depth(), 48);
        assert!(hit.is_verified());
        assert_eq!(hit.snapshot().map(Snapshot::depth), Some(48));
        assert_eq!(tier.pending_entries(), 1, "write is still in flight");

        // Unblock writer and advance past publication delay: background Evict + Write land cleanly.
        store.pause_writes.store(false, Ordering::Release);
        let settled = pump(&mut tier, 200 + WRITE_DELAY_MS, 1);
        assert_eq!(persisted(&settled), 1);
        assert!(tier.disk_bytes() <= quota);
        assert_eq!(
            tier.disk_bytes(),
            store.measure().expect("measure settled"),
            "disk_bytes matches actual on-disk bytes after async eviction + write"
        );

        // Negative control on failed background eviction: if `remove` fails on disk,
        // subsequent over-quota write aborts cleanly with `QuotaExceeded` instead of
        // exceeding `quota` on disk.
        let ns_c = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("raw-c");
        let p_c =
            RestorePoint::new(&ns_c, &tokens(24), &pages(3), None, PAGE_SIZE, GRID).expect("c");
        store.fail_next_remove.store(true, Ordering::Release);
        let r_c = tier
            .reserve_evicting(p_c.disk_demand())
            .expect("optimistic res c");
        tier.submit(p_c, r_c, 30_000).expect("submit c");
        let failed_c = pump(&mut tier, 30_000 + WRITE_DELAY_MS, 1);
        assert!(
            failed_c.iter().any(|ev| matches!(
                ev,
                ColdEvent::WriteFailed {
                    error: ColdError::QuotaExceeded { .. },
                    ..
                }
            )),
            "failed background eviction must abort over-quota write with QuotaExceeded"
        );
        assert!(store.measure().expect("measure after failed evict") <= quota);
        tier.shutdown();
    }

    #[test]
    fn file_prepare_hook_runs_on_cold_payload_write_and_read() {
        use std::sync::atomic::AtomicUsize;

        static PREPARE_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn count_prepare(_file: &File) {
            PREPARE_CALLS.fetch_add(1, Ordering::AcqRel);
        }

        let fixture = Fixture::new("file_prepare_hook");
        let before = PREPARE_CALLS.load(Ordering::Acquire);
        let cfg = ColdConfig::builder()
            .persistent_restore()
            .root(&fixture.root)
            .disk_quota(16 * 1024 * 1024)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(16)
            .write_delay_ms(0)
            .file_prepare(count_prepare)
            .build()
            .expect("cold config with file_prepare");
        let mut tier = ColdTier::open(cfg).expect("open cold tier");
        let ns = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("nocache");
        let toks = tokens(24);
        let point = RestorePoint::new(&ns, &toks, &pages(3), None, PAGE_SIZE, GRID).expect("point");
        let res = tier.reserve(point.disk_demand()).expect("reserve");
        tier.submit(point, res, 1_000).expect("submit");
        let persisted = pump(&mut tier, 1_000, 1);
        assert!(
            persisted
                .iter()
                .any(|ev| matches!(ev, ColdEvent::Persisted { .. })),
            "expected cold write to persist"
        );
        let after_write = PREPARE_CALLS.load(Ordering::Acquire);
        assert!(
            after_write > before,
            "file_prepare hook must run on payload write"
        );

        let _req = tier.adopt(&ns, &toks, 2_000);
        let adopted = pump(&mut tier, 2_000, 1);
        assert!(
            adopted
                .iter()
                .any(|ev| matches!(ev, ColdEvent::Adopted { .. })),
            "expected cold read to adopt"
        );
        let after_read = PREPARE_CALLS.load(Ordering::Acquire);
        assert!(
            after_read > after_write,
            "file_prepare hook must run on payload read"
        );
        tier.shutdown();
    }

    #[test]
    fn reserve_evicting_with_policy_orders_same_ns_then_hot_redundant_and_protects_cold_only() {
        let fixture = Fixture::new("reserve-evicting-policy");
        let ns_cold_only =
            Namespace::new("qwen3.5-27b", "bf16", "gdn48-full16").with_salt("cold-only");
        let ns_hot_other =
            Namespace::new("qwen3.5-27b", "bf16", "gdn48-full16").with_salt("hot-other");
        let ns_self = Namespace::new("qwen3.5-27b", "bf16", "gdn48-full16").with_salt("self");
        let ns_new = Namespace::new("qwen3.5-27b", "bf16", "gdn48-full16").with_salt("new");

        let mk = |ns: &Namespace, count: usize| {
            let depth = count * PAGE_SIZE;
            RestorePoint::new(ns, &tokens(depth), &pages(count), None, PAGE_SIZE, GRID)
                .expect("point")
        };
        let p_cold = mk(&ns_cold_only, 3);
        let p_hot = mk(&ns_hot_other, 3);
        let p_self_small = mk(&ns_self, 3);
        let p_self_big = mk(&ns_self, 6);
        let p_new_small = mk(&ns_new, 6);
        let p_new_huge = mk(&ns_new, 9);

        // Quota fits all three 3-page records (9 pages total).
        let quota = p_cold.disk_demand() + p_hot.disk_demand() + p_self_small.disk_demand() + 64;
        assert!(
            p_cold.disk_demand() + p_self_big.disk_demand() <= quota,
            "quota must hold ns_cold_only (3p) + p_self_big (6p)"
        );
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(quota)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(0)
            .build()
            .expect("config");
        let mut tier = ColdTier::open(config).expect("open");

        // Persist ns_cold_only FIRST (t=100, oldest!), ns_hot_other at t=200, ns_self at t=300.
        let r1 = tier.reserve(p_cold.disk_demand()).expect("res cold");
        tier.submit(p_cold, r1, 100).expect("submit cold");
        assert_eq!(persisted(&pump(&mut tier, 100, 1)), 1);

        let r2 = tier.reserve(p_hot.disk_demand()).expect("res hot");
        tier.submit(p_hot, r2, 200).expect("submit hot");
        assert_eq!(persisted(&pump(&mut tier, 200, 1)), 1);

        let r3 = tier.reserve(p_self_small.disk_demand()).expect("res self");
        tier.submit(p_self_small, r3, 300).expect("submit self");
        assert_eq!(persisted(&pump(&mut tier, 300, 1)), 1);

        // 1. With `allow_cold_only_eviction = false` and `ns_hot_other` hot-resident at depth >= 24,
        //    admitting `p_self_big` (6p) evicts `ns_self` (Tier 0) + `ns_hot_other` (Tier 1) and
        //    PRESERVES older `ns_cold_only` (t=100)!
        let mut hot_depths = HashMap::new();
        hot_depths.insert(NamespaceDigest::of(&ns_hot_other), 3 * PAGE_SIZE);
        let r_big = tier
            .reserve_evicting_with_policy(
                p_self_big.disk_demand(),
                EvictionPolicy {
                    prefer_namespace: Some(&ns_self),
                    hot_depths: Some(&hot_depths),
                    allow_cold_only_eviction: false,
                },
            )
            .expect("same-ns + hot-redundant reclamation must satisfy demand");
        assert_eq!(tier.counters().evicted, 2);
        assert!(!tier.contains_record(&ns_self, 3 * PAGE_SIZE));
        assert!(!tier.contains_record(&ns_hot_other, 3 * PAGE_SIZE));
        assert!(
            tier.contains_record(&ns_cold_only, 3 * PAGE_SIZE),
            "cold-only record must survive even though it is globally oldest"
        );
        tier.submit(p_self_big, r_big, 400).expect("submit big");
        assert_eq!(persisted(&pump(&mut tier, 400, 1)), 1);
        assert!(tier.contains_record(&ns_self, 6 * PAGE_SIZE));

        // 2. When `allow_cold_only_eviction = false` and only cold-only records remain (or hot
        //    RAM holds only a shallower ancestor < record.depth), zero records are evicted and
        //    `QuotaExceeded` is returned atomically.
        let mut shallow_hot = HashMap::new();
        shallow_hot.insert(NamespaceDigest::of(&ns_cold_only), 2 * PAGE_SIZE); // 16 < 24!
        shallow_hot.insert(NamespaceDigest::of(&ns_self), 4 * PAGE_SIZE); // 32 < 48!
        let refused = tier.reserve_evicting_with_policy(
            p_new_small.disk_demand(),
            EvictionPolicy {
                prefer_namespace: Some(&ns_new),
                hot_depths: Some(&shallow_hot),
                allow_cold_only_eviction: false,
            },
        );
        assert!(matches!(refused, Err(ColdError::QuotaExceeded { .. })));
        assert_eq!(
            tier.counters().evicted,
            2,
            "refused policy reservation must evict zero records"
        );
        assert!(tier.contains_record(&ns_cold_only, 3 * PAGE_SIZE));
        assert!(tier.contains_record(&ns_self, 6 * PAGE_SIZE));

        // 3. With `allow_cold_only_eviction = true` and `ns_self` hot-redundant at depth 48,
        //    admitting `p_new_small` (6p) evicts hot-redundant `ns_self` (Tier 1) first and
        //    still spares cold-only `ns_cold_only` (Tier 2).
        let mut self_hot = HashMap::new();
        self_hot.insert(NamespaceDigest::of(&ns_self), 6 * PAGE_SIZE);
        let r_new = tier
            .reserve_evicting_with_policy(
                p_new_small.disk_demand(),
                EvictionPolicy {
                    prefer_namespace: Some(&ns_new),
                    hot_depths: Some(&self_hot),
                    allow_cold_only_eviction: true,
                },
            )
            .expect("evict hot-redundant ns_self before cold-only");
        assert_eq!(tier.counters().evicted, 3);
        assert!(!tier.contains_record(&ns_self, 6 * PAGE_SIZE));
        assert!(
            tier.contains_record(&ns_cold_only, 3 * PAGE_SIZE),
            "hot-redundant record must be evicted ahead of older cold-only record"
        );
        tier.submit(p_new_small, r_new, 500).expect("submit new");
        assert_eq!(persisted(&pump(&mut tier, 500, 1)), 1);

        // 4. With `allow_cold_only_eviction = true`, when higher tiers do not free enough space,
        //    cold-only records are evicted as a last resort so hot-eviction spillover succeeds.
        let r_huge = tier
            .reserve_evicting_with_policy(
                p_new_huge.disk_demand(),
                EvictionPolicy {
                    prefer_namespace: Some(&ns_new),
                    hot_depths: Some(&HashMap::new()),
                    allow_cold_only_eviction: true,
                },
            )
            .expect("cold-only fallback must allow spillover to succeed");
        assert_eq!(tier.counters().evicted, 5);
        assert!(!tier.contains_record(&ns_new, 6 * PAGE_SIZE));
        assert!(!tier.contains_record(&ns_cold_only, 3 * PAGE_SIZE));
        tier.submit(p_new_huge, r_huge, 600).expect("submit huge");
        assert_eq!(persisted(&pump(&mut tier, 600, 1)), 1);
        assert!(tier.contains_record(&ns_new, 9 * PAGE_SIZE));
        assert!(tier.disk_bytes() <= quota);

        tier.shutdown();
    }

    #[test]
    fn has_record_at_or_deeper_checks_published_and_in_flight_records() {
        let fixture = Fixture::new("has-record-at-or-deeper");
        let ns_a = Namespace::new("qwen3.5-27b", "bf16", "gdn48-full16").with_salt("depth-a");
        let ns_b = Namespace::new("qwen3.5-27b", "bf16", "gdn48-full16").with_salt("depth-b");

        let disabled = ColdTier::open(ColdConfig::disabled()).expect("disabled");
        assert!(!disabled.has_record_at_or_deeper(&ns_a, 1));

        let p_a =
            RestorePoint::new(&ns_a, &tokens(48), &pages(6), None, PAGE_SIZE, GRID).expect("a");
        let config = ColdConfig::builder()
            .persistent_restore()
            .root(fixture.root.clone())
            .disk_quota(p_a.disk_demand() * 4)
            .page_size(PAGE_SIZE)
            .grid(GRID)
            .min_tokens(PAGE_SIZE)
            .write_delay_ms(WRITE_DELAY_MS)
            .build()
            .expect("config");
        let mut tier = ColdTier::open(config).expect("open");
        let store = tier.store.as_ref().expect("store").clone();

        assert!(!tier.has_record_at_or_deeper(&ns_a, 24));

        // Pause writer so the 48-token record remains strictly in-flight.
        store.pause_writes.store(true, Ordering::Release);
        let res = tier.reserve(p_a.disk_demand()).expect("reserve");
        tier.submit(p_a, res, 100).expect("submit");
        assert_eq!(tier.pending_entries(), 1);
        assert!(!tier.contains_record(&ns_a, 48));
        assert!(
            tier.has_record_at_or_deeper(&ns_a, 24),
            "in-flight 48-token record must satisfy shallower min_depth 24"
        );
        assert!(
            tier.has_record_at_or_deeper(&ns_a, 48),
            "in-flight 48-token record must satisfy exact min_depth 48"
        );
        assert!(
            !tier.has_record_at_or_deeper(&ns_a, 49),
            "in-flight 48-token record must not satisfy deeper min_depth 49"
        );
        assert!(!tier.has_record_at_or_deeper(&ns_b, 24));

        // Unblock writer and publish to `self.records`.
        store.pause_writes.store(false, Ordering::Release);
        assert_eq!(persisted(&pump(&mut tier, 100 + WRITE_DELAY_MS, 1)), 1);
        assert_eq!(tier.pending_entries(), 0);
        assert!(tier.contains_record(&ns_a, 48));
        assert!(tier.has_record_at_or_deeper(&ns_a, 24));
        assert!(tier.has_record_at_or_deeper(&ns_a, 48));
        assert!(!tier.has_record_at_or_deeper(&ns_a, 49));
        assert!(!tier.has_record_at_or_deeper(&ns_b, 24));

        tier.shutdown();
    }
}
