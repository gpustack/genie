#![forbid(unsafe_code)]

//! NVMe-streamed BF16 Engram table reader (`O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0`
//! + `pread`), bounded host-RAM LRU cache, and async prefetch helper.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::config::{EngramStoreManifest, Hy4ConfigError};

/// Errors returned by Engram table opening, `pread` slicing, caching, or prefetching.
#[derive(Debug)]
pub enum EngramError {
    /// Manifest validation failure.
    Config(Hy4ConfigError),
    /// Filesystem or `pread` failure.
    Io { path: PathBuf, reason: String },
    /// Referenced Engram layer is absent from `engram-store.json`.
    UnknownLayer { layer: usize },
    /// Table index is out of bounds for the configured source.
    InvalidTableIndex { index: usize, count: usize },
    /// Requested row index exceeds table height.
    RowOutOfBounds {
        layer: usize,
        row: u64,
        num_rows: u64,
    },
    /// Backing file is shorter than `offset + num_rows * row_bytes`.
    FileTooShort {
        path: PathBuf,
        expected_end: u64,
        file_len: u64,
    },
    /// Caller buffer length disagrees with row byte width (`dim * 2`).
    LengthMismatch { expected: usize, actual: usize },
    /// Background prefetcher worker has shut down.
    PrefetchClosed,
}

impl From<Hy4ConfigError> for EngramError {
    fn from(err: Hy4ConfigError) -> Self {
        Self::Config(err)
    }
}

impl fmt::Display for EngramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => fmt::Display::fmt(err, formatter),
            Self::Io { path, reason } => write!(formatter, "{}: {reason}", path.display()),
            Self::UnknownLayer { layer } => write!(formatter, "unknown engram layer {layer}"),
            Self::InvalidTableIndex { index, count } => {
                write!(
                    formatter,
                    "engram table index {index} out of bounds 0..{count}"
                )
            }
            Self::RowOutOfBounds {
                layer,
                row,
                num_rows,
            } => write!(
                formatter,
                "engram row {row} out of bounds 0..{num_rows} for layer {layer}"
            ),
            Self::FileTooShort {
                path,
                expected_end,
                file_len,
            } => write!(
                formatter,
                "{}: file length {file_len} is smaller than required end offset {expected_end}",
                path.display()
            ),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "engram buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::PrefetchClosed => formatter.write_str("engram prefetcher worker has stopped"),
        }
    }
}

impl std::error::Error for EngramError {}

/// Abstract row-level reader for external Engram embedding tables.
///
/// Direct BF16 safetensors `pread` ([`NvmeEngramSource`]) implements this trait
/// now while keeping optional future quantized Engram formats additive.
pub trait EngramRowSource: Send + Sync {
    /// Number of declared Engram tables.
    fn table_count(&self) -> usize;

    /// Transformer layer ID bound to `table_index`.
    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Embedding vector width (`dim`, e.g. `96`) for `table_index`.
    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Total row count in `table_index`.
    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError>;

    /// Encoded byte width per row (`192` bytes for BF16 `dim = 96`).
    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Read one row into `dst` (which must have length `row_bytes(table_index)`).
    fn read_row_raw(&self, table_index: usize, row: u64, dst: &mut [u8])
        -> Result<(), EngramError>;
}

struct OpenedEngramTable {
    layer: usize,
    dim: usize,
    num_rows: u64,
    row_bytes: usize,
    base_offset: u64,
    path: PathBuf,
    file: File,
}

/// Page-cache-bypassing NVMe `pread` reader for `engrams/*.safetensors` BF16 slices.
pub struct NvmeEngramSource {
    tables: Vec<OpenedEngramTable>,
}

impl NvmeEngramSource {
    /// Open all tables declared in `manifest` under `checkpoint_dir` with
    /// `O_RDONLY`, `F_NOCACHE`, and `F_RDAHEAD = 0` on macOS.
    pub fn open(
        checkpoint_dir: &Path,
        manifest: &EngramStoreManifest,
    ) -> Result<Self, EngramError> {
        manifest.validate()?;
        let root = checkpoint_dir.join(&manifest.source_root);
        let mut tables = Vec::with_capacity(manifest.tables.len());
        for entry in &manifest.tables {
            let path = root.join(&entry.weight.file);
            let meta = std::fs::metadata(&path).map_err(|err| EngramError::Io {
                path: path.clone(),
                reason: err.to_string(),
            })?;
            if !meta.is_file() {
                return Err(EngramError::Io {
                    path,
                    reason: "engram table path is not a regular file".to_string(),
                });
            }
            let file_len = meta.len();
            let num_rows = u64::try_from(entry.weight.shape[0]).map_err(|_| EngramError::Io {
                path: path.clone(),
                reason: "row count overflows u64".to_string(),
            })?;
            let row_bytes = entry.dim.checked_mul(2).ok_or_else(|| EngramError::Io {
                path: path.clone(),
                reason: "row_bytes overflows usize".to_string(),
            })?;
            let payload_bytes =
                num_rows
                    .checked_mul(row_bytes as u64)
                    .ok_or_else(|| EngramError::Io {
                        path: path.clone(),
                        reason: "engram payload bytes overflow u64".to_string(),
                    })?;
            let expected_end = entry
                .weight
                .offset
                .checked_add(payload_bytes)
                .ok_or_else(|| EngramError::Io {
                    path: path.clone(),
                    reason: "engram end offset overflows u64".to_string(),
                })?;
            if file_len < expected_end {
                return Err(EngramError::FileTooShort {
                    path,
                    expected_end,
                    file_len,
                });
            }
            let file =
                crate::mmap::open_nocache_readonly(&path).map_err(|err| EngramError::Io {
                    path: path.clone(),
                    reason: err.to_string(),
                })?;
            tables.push(OpenedEngramTable {
                layer: entry.layer,
                dim: entry.dim,
                num_rows,
                row_bytes,
                base_offset: entry.weight.offset,
                path,
                file,
            });
        }
        Ok(Self { tables })
    }

    fn table(&self, table_index: usize) -> Result<&OpenedEngramTable, EngramError> {
        self.tables
            .get(table_index)
            .ok_or(EngramError::InvalidTableIndex {
                index: table_index,
                count: self.tables.len(),
            })
    }
}

impl EngramRowSource for NvmeEngramSource {
    fn table_count(&self) -> usize {
        self.tables.len()
    }

    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.layer)
    }

    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.dim)
    }

    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError> {
        Ok(self.table(table_index)?.num_rows)
    }

    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.row_bytes)
    }

    fn read_row_raw(
        &self,
        table_index: usize,
        row: u64,
        dst: &mut [u8],
    ) -> Result<(), EngramError> {
        let table = self.table(table_index)?;
        if dst.len() != table.row_bytes {
            return Err(EngramError::LengthMismatch {
                expected: table.row_bytes,
                actual: dst.len(),
            });
        }
        if row >= table.num_rows {
            return Err(EngramError::RowOutOfBounds {
                layer: table.layer,
                row,
                num_rows: table.num_rows,
            });
        }
        let rel = row
            .checked_mul(table.row_bytes as u64)
            .and_then(|off| table.base_offset.checked_add(off))
            .ok_or(EngramError::RowOutOfBounds {
                layer: table.layer,
                row,
                num_rows: table.num_rows,
            })?;
        #[cfg(unix)]
        table
            .file
            .read_exact_at(dst, rel)
            .map_err(|err| EngramError::Io {
                path: table.path.clone(),
                reason: err.to_string(),
            })?;
        #[cfg(not(unix))]
        {
            let _ = rel;
            return Err(EngramError::Io {
                path: table.path.clone(),
                reason: "NvmeEngramSource requires Unix FileExt::read_exact_at".to_string(),
            });
        }
        Ok(())
    }
}

/// Statistics from a batch Engram lookup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngramBatchStats {
    pub hits: usize,
    pub misses: usize,
}

/// Cumulative LRU cache telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub len: usize,
    pub capacity: usize,
}

#[derive(Debug)]
struct LruNode {
    key: (usize, u64),
    value: Arc<[u8]>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Pure safe Rust `O(1)` doubly-linked LRU cache keyed by `(table_index, row)`.
struct EngramLruCache {
    capacity: usize,
    nodes: Vec<Option<LruNode>>,
    free_slots: Vec<usize>,
    index: HashMap<(usize, u64), usize>,
    head: Option<usize>,
    tail: Option<usize>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl EngramLruCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            nodes: Vec::with_capacity(capacity.min(4096)),
            free_slots: Vec::new(),
            index: HashMap::with_capacity(capacity.min(4096)),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn contains(&self, key: (usize, u64)) -> bool {
        self.index.contains_key(&key)
    }

    fn get(&mut self, key: (usize, u64)) -> Option<Arc<[u8]>> {
        let Some(&slot) = self.index.get(&key) else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        self.move_to_front(slot);
        Some(Arc::clone(
            &self.nodes[slot].as_ref().expect("valid slot").value,
        ))
    }

    fn insert(&mut self, key: (usize, u64), value: Arc<[u8]>) {
        if self.capacity == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            if let Some(node) = self.nodes[slot].as_mut() {
                node.value = value;
            }
            self.move_to_front(slot);
            return;
        }
        if self.index.len() >= self.capacity {
            self.evict_tail();
        }
        let slot = if let Some(reused) = self.free_slots.pop() {
            reused
        } else {
            self.nodes.push(None);
            self.nodes.len() - 1
        };
        self.nodes[slot] = Some(LruNode {
            key,
            value,
            prev: None,
            next: self.head,
        });
        if let Some(old_head) = self.head {
            if let Some(node) = self.nodes[old_head].as_mut() {
                node.prev = Some(slot);
            }
        }
        self.head = Some(slot);
        if self.tail.is_none() {
            self.tail = Some(slot);
        }
        self.index.insert(key, slot);
    }

    fn move_to_front(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        let (prev, next) = {
            let node = self.nodes[slot].as_ref().expect("valid slot");
            (node.prev, node.next)
        };
        if let Some(p) = prev {
            if let Some(p_node) = self.nodes[p].as_mut() {
                p_node.next = next;
            }
        }
        if let Some(n) = next {
            if let Some(n_node) = self.nodes[n].as_mut() {
                n_node.prev = prev;
            }
        }
        if self.tail == Some(slot) {
            self.tail = prev;
        }
        if let Some(old_head) = self.head {
            if let Some(h_node) = self.nodes[old_head].as_mut() {
                h_node.prev = Some(slot);
            }
        }
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = None;
            node.next = self.head;
        }
        self.head = Some(slot);
        if self.tail.is_none() {
            self.tail = Some(slot);
        }
    }

    fn evict_tail(&mut self) {
        let Some(tail_slot) = self.tail else {
            return;
        };
        let removed = self.nodes[tail_slot].take().expect("valid tail slot");
        self.index.remove(&removed.key);
        self.tail = removed.prev;
        if let Some(new_tail) = self.tail {
            if let Some(t_node) = self.nodes[new_tail].as_mut() {
                t_node.next = None;
            }
        } else {
            self.head = None;
        }
        self.free_slots.push(tail_slot);
        self.evictions += 1;
    }

    fn stats(&self) -> EngramCacheStats {
        EngramCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            len: self.index.len(),
            capacity: self.capacity,
        }
    }
}

/// Thread-safe Engram row store backed by an [`EngramRowSource`] and a bounded host-RAM LRU cache.
pub struct EngramStore {
    source: Arc<dyn EngramRowSource>,
    layer_to_table: BTreeMap<usize, usize>,
    cache: Mutex<EngramLruCache>,
}

impl EngramStore {
    /// Open an NVMe-backed [`EngramStore`] from `checkpoint_dir` + `manifest`.
    pub fn open(
        checkpoint_dir: &Path,
        manifest: &EngramStoreManifest,
        cache_capacity_rows: usize,
    ) -> Result<Self, EngramError> {
        let source = Arc::new(NvmeEngramSource::open(checkpoint_dir, manifest)?);
        Self::with_source(source, cache_capacity_rows)
    }

    /// Construct an [`EngramStore`] around any [`EngramRowSource`] implementation.
    pub fn with_source(
        source: Arc<dyn EngramRowSource>,
        cache_capacity_rows: usize,
    ) -> Result<Self, EngramError> {
        let mut layer_to_table = BTreeMap::new();
        for idx in 0..source.table_count() {
            let layer = source.table_layer(idx)?;
            layer_to_table.insert(layer, idx);
        }
        Ok(Self {
            source,
            layer_to_table,
            cache: Mutex::new(EngramLruCache::new(cache_capacity_rows)),
        })
    }

    fn table_index_for_layer(&self, layer: usize) -> Result<usize, EngramError> {
        self.layer_to_table
            .get(&layer)
            .copied()
            .ok_or(EngramError::UnknownLayer { layer })
    }

    /// Embedding width (`dim`) for `layer`.
    pub fn layer_dim(&self, layer: usize) -> Result<usize, EngramError> {
        let idx = self.table_index_for_layer(layer)?;
        self.source.table_dim(idx)
    }

    /// Encoded byte width per row (`192` bytes for BF16 `dim = 96`) for `layer`.
    pub fn layer_row_bytes(&self, layer: usize) -> Result<usize, EngramError> {
        let idx = self.table_index_for_layer(layer)?;
        self.source.row_bytes(idx)
    }

    /// Total rows stored for `layer`.
    pub fn layer_num_rows(&self, layer: usize) -> Result<u64, EngramError> {
        let idx = self.table_index_for_layer(layer)?;
        self.source.table_rows(idx)
    }

    /// Check whether `(layer, row)` is currently resident in the host-RAM LRU cache.
    pub fn contains_cached(&self, layer: usize, row: u64) -> bool {
        let Ok(idx) = self.table_index_for_layer(layer) else {
            return false;
        };
        self.cache
            .lock()
            .map(|guard| guard.contains((idx, row)))
            .unwrap_or(false)
    }

    /// Snapshot cumulative LRU cache metrics.
    pub fn cache_stats(&self) -> EngramCacheStats {
        self.cache
            .lock()
            .map(|guard| guard.stats())
            .unwrap_or_default()
    }

    /// Fetch raw encoded row bytes (`dim * 2` for BF16) for `(layer, row)`,
    /// checking the bounded LRU cache before issuing `pread`.
    pub fn fetch_row_bytes(&self, layer: usize, row: u64) -> Result<Vec<u8>, EngramError> {
        let table_idx = self.table_index_for_layer(layer)?;
        let row_bytes = self.source.row_bytes(table_idx)?;
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(hit) = guard.get((table_idx, row)) {
                return Ok(hit.to_vec());
            }
        }
        let mut buf = vec![0u8; row_bytes];
        self.source.read_row_raw(table_idx, row, &mut buf)?;
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert((table_idx, row), Arc::from(buf.as_slice()));
        }
        Ok(buf)
    }

    /// Fetch a batch of rows for `layer` tightly packed into `dst`
    /// (`dst.len() == rows.len() * layer_row_bytes(layer)`).
    pub fn fetch_rows_into(
        &self,
        layer: usize,
        rows: &[u64],
        dst: &mut [u8],
    ) -> Result<EngramBatchStats, EngramError> {
        let table_idx = self.table_index_for_layer(layer)?;
        let row_bytes = self.source.row_bytes(table_idx)?;
        let expected = rows
            .len()
            .checked_mul(row_bytes)
            .ok_or(EngramError::LengthMismatch {
                expected: usize::MAX,
                actual: dst.len(),
            })?;
        if dst.len() != expected {
            return Err(EngramError::LengthMismatch {
                expected,
                actual: dst.len(),
            });
        }

        let mut stats = EngramBatchStats::default();
        for (i, &row) in rows.iter().enumerate() {
            let slot = &mut dst[i * row_bytes..(i + 1) * row_bytes];
            let cached = self
                .cache
                .lock()
                .ok()
                .and_then(|mut guard| guard.get((table_idx, row)));
            if let Some(hit) = cached {
                slot.copy_from_slice(&hit);
                stats.hits += 1;
            } else {
                self.source.read_row_raw(table_idx, row, slot)?;
                if let Ok(mut guard) = self.cache.lock() {
                    guard.insert((table_idx, row), Arc::from(slot));
                }
                stats.misses += 1;
            }
        }
        Ok(stats)
    }

    /// Fetch one row for `(layer, row)` and decode its BF16 payload into `dst` (`f32`).
    pub fn fetch_row_f32(
        &self,
        layer: usize,
        row: u64,
        dst: &mut [f32],
    ) -> Result<(), EngramError> {
        let dim = self.layer_dim(layer)?;
        if dst.len() != dim {
            return Err(EngramError::LengthMismatch {
                expected: dim,
                actual: dst.len(),
            });
        }
        let raw = self.fetch_row_bytes(layer, row)?;
        for (out, chunk) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
            let bits = u16::from_le_bytes(*chunk);
            *out = f32::from_bits(u32::from(bits) << 16);
        }
        Ok(())
    }

    /// Warm `(layer, row)` entries into the bounded LRU cache without copying out.
    pub fn warm_rows(&self, layer: usize, rows: &[u64]) -> Result<EngramBatchStats, EngramError> {
        let table_idx = self.table_index_for_layer(layer)?;
        let row_bytes = self.source.row_bytes(table_idx)?;
        let mut scratch = vec![0u8; row_bytes];
        let mut stats = EngramBatchStats::default();
        for &row in rows {
            let is_hit = self
                .cache
                .lock()
                .ok()
                .is_some_and(|mut guard| guard.get((table_idx, row)).is_some());
            if is_hit {
                stats.hits += 1;
                continue;
            }
            self.source.read_row_raw(table_idx, row, &mut scratch)?;
            if let Ok(mut guard) = self.cache.lock() {
                guard.insert((table_idx, row), Arc::from(scratch.as_slice()));
            }
            stats.misses += 1;
        }
        Ok(stats)
    }
}

enum PrefetchCommand {
    Batch { layer: usize, rows: Vec<u64> },
    Flush(mpsc::SyncSender<()>),
}

/// Asynchronous background prefetcher warming [`EngramStore`]'s LRU cache ahead
/// of Engram layers.
pub struct EngramPrefetcher {
    sender: Option<mpsc::SyncSender<PrefetchCommand>>,
    worker: Option<JoinHandle<()>>,
}

impl EngramPrefetcher {
    /// Spawn a background prefetch worker bound to `store`.
    pub fn new(store: Arc<EngramStore>, queue_depth: usize) -> Self {
        let (sender, receiver) = mpsc::sync_channel::<PrefetchCommand>(queue_depth.max(1));
        let worker = std::thread::Builder::new()
            .name("hy4-engram-prefetch".to_string())
            .spawn(move || {
                while let Ok(cmd) = receiver.recv() {
                    match cmd {
                        PrefetchCommand::Batch { layer, rows } => {
                            let _ = store.warm_rows(layer, &rows);
                        }
                        PrefetchCommand::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .ok();
        Self {
            sender: Some(sender),
            worker,
        }
    }

    /// Enqueue a prefetch batch for `layer`.
    pub fn prefetch_rows(&self, layer: usize, rows: Vec<u64>) -> Result<(), EngramError> {
        let sender = self.sender.as_ref().ok_or(EngramError::PrefetchClosed)?;
        sender
            .send(PrefetchCommand::Batch { layer, rows })
            .map_err(|_| EngramError::PrefetchClosed)
    }

    /// Block until all previously queued prefetch batches have finished warming.
    pub fn flush(&self) -> Result<(), EngramError> {
        let sender = self.sender.as_ref().ok_or(EngramError::PrefetchClosed)?;
        let (tx, rx) = mpsc::sync_channel(1);
        sender
            .send(PrefetchCommand::Flush(tx))
            .map_err(|_| EngramError::PrefetchClosed)?;
        rx.recv().map_err(|_| EngramError::PrefetchClosed)
    }
}

impl Drop for EngramPrefetcher {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn build_engram_fixture(
        dir: &Path,
        rows: usize,
        dim: usize,
        offset: u64,
    ) -> EngramStoreManifest {
        let engrams_dir = dir.join("engrams");
        std::fs::create_dir_all(&engrams_dir).unwrap();
        let file_path = engrams_dir.join("table-01.safetensors");
        let mut bytes = vec![0xAAu8; offset as usize];
        for r in 0..rows {
            for c in 0..dim {
                let val = ((r * 131 + c) & 0xffff) as u16;
                bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
        std::fs::write(&file_path, bytes).unwrap();
        EngramStoreManifest::from_json(
            &json!({
                "version": 1,
                "source_root": "engrams",
                "cache_rows": 4,
                "tables": [{
                    "layer": 1,
                    "dim": dim,
                    "weight": {
                        "file": "table-01.safetensors",
                        "offset": offset,
                        "dtype": "BF16",
                        "shape": [rows, dim]
                    }
                }]
            })
            .to_string(),
        )
        .unwrap()
    }

    #[test]
    fn pread_reads_exact_192_byte_rows_and_rejects_oob() {
        let dir = std::env::temp_dir().join(format!("genie-hy4-engram-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manifest = build_engram_fixture(&dir, 8, 96, 195);

        let store = EngramStore::open(&dir, &manifest, 2).expect("EngramStore opens");
        assert_eq!(store.layer_dim(1).unwrap(), 96);
        assert_eq!(store.layer_row_bytes(1).unwrap(), 192);
        assert_eq!(store.layer_num_rows(1).unwrap(), 8);

        let row5 = store.fetch_row_bytes(1, 5).unwrap();
        assert_eq!(row5.len(), 192);
        for c in 0..96 {
            let got = u16::from_le_bytes([row5[2 * c], row5[2 * c + 1]]);
            assert_eq!(got, ((5 * 131 + c) & 0xffff) as u16);
        }

        // Row 5 hit on second lookup, then capacity=2 eviction check.
        let mut batch = vec![0u8; 192 * 2];
        let stats = store.fetch_rows_into(1, &[5, 2], &mut batch).unwrap();
        assert_eq!(stats, EngramBatchStats { hits: 1, misses: 1 });
        assert!(store.contains_cached(1, 5));
        assert!(store.contains_cached(1, 2));

        // Insert row 7 -> evicts LRU row 5.
        let _ = store.fetch_row_bytes(1, 7).unwrap();
        assert!(!store.contains_cached(1, 5));
        assert!(store.contains_cached(1, 2));
        assert!(store.contains_cached(1, 7));

        // OOB row and unknown layer rejections.
        assert!(matches!(
            store.fetch_row_bytes(1, 8),
            Err(EngramError::RowOutOfBounds {
                layer: 1,
                row: 8,
                num_rows: 8
            })
        ));
        assert!(matches!(
            store.fetch_row_bytes(99, 0),
            Err(EngramError::UnknownLayer { layer: 99 })
        ));
        let mut bad_buf = vec![0u8; 100];
        assert!(matches!(
            store.fetch_rows_into(1, &[0], &mut bad_buf),
            Err(EngramError::LengthMismatch {
                expected: 192,
                actual: 100
            })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_truncated_engram_file_and_supports_async_prefetch() {
        let dir = std::env::temp_dir().join(format!("genie-hy4-engram-pf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manifest = build_engram_fixture(&dir, 6, 96, 196);

        let store = Arc::new(EngramStore::open(&dir, &manifest, 4).unwrap());
        let prefetcher = EngramPrefetcher::new(Arc::clone(&store), 4);
        prefetcher.prefetch_rows(1, vec![0, 3, 4]).unwrap();
        prefetcher.flush().unwrap();
        assert!(store.contains_cached(1, 0));
        assert!(store.contains_cached(1, 3));
        assert!(store.contains_cached(1, 4));

        // Truncate backing file -> open must fail with FileTooShort.
        let table_path = dir.join("engrams/table-01.safetensors");
        let truncated = std::fs::read(&table_path).unwrap();
        std::fs::write(&table_path, &truncated[..truncated.len() - 10]).unwrap();
        assert!(matches!(
            EngramStore::open(&dir, &manifest, 4),
            Err(EngramError::FileTooShort { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
